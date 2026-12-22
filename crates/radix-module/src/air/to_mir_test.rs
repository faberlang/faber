//! AIR to MIR lowering for lane-annotated functions: scalars, calls, and tensor ops.

use crate::air::{AirBinOp, AirExpr, AirTensorOp, lower_program};
use crate::codegen::Target;
use crate::mir::{
    MirBinOp, MirCollectionOp, MirConstant, MirIntrinsic, MirLocalId, MirOperand, MirPlaceBase, MirStatementKind,
    MirTerminatorKind, MirValidationContext, MirValueKind, dump_program, validate_program,
};
use crate::semantic::{self, PassConfig};
use radix_air_bridge::{AirToMirContext, to_mir_program};

fn lower_air_program(source: &str) -> (crate::air::AirProgram, crate::semantic::TypeTable) {
    let la_pack = crate::locale::latin_locale_pack();
    let lex = crate::lexer::lex_with_locale_pack(source, &la_pack);
    let mut parse = crate::parser::parse(lex);
    let program = parse.program.expect("parse succeeds");
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(la_pack.clone());
    let result = semantic::analyze(&program, &config, &mut parse.interner);
    assert!(result.success(), "semantic analysis failed: {:?}", result.diagnostics);

    let air = lower_program(
        result.hir.as_ref().expect("HIR is available"),
        &result.radix_lanes,
        &parse.interner,
        &result.types,
    )
    .expect("AIR lowering succeeds");
    (air, result.types)
}

fn lower_air_to_mir(source: &str) -> (crate::mir::MirProgram, crate::semantic::TypeTable) {
    let (air, types) = lower_air_program(source);
    let mir = to_mir_program(&air, &AirToMirContext::new()).expect("AIR to MIR succeeds");
    validate_program(&mir, &MirValidationContext::new(&types)).expect("AIR MIR validates");
    (mir, types)
}

#[test]
fn air_to_mir_relowers_pure_scalar_function() {
    let (mir, _) = lower_air_to_mir(
        r#"
@ radix lane "air"
functio loss(i32 x, i32 y) → signatus {
    redde x + y
}
"#,
    );

    let function = &mir.functions[0];
    assert_eq!(function.params.len(), 2);
    let MirStatementKind::Assign { value, .. } = &function.blocks[0].statements[0].kind else {
        panic!("expected scalar AIR binding to become MIR assignment");
    };
    assert!(matches!(value.kind, MirValueKind::Binary { .. }));

    let dump = dump_program(&mir);
    assert!(dump.contains("return _2"), "{dump}");
}

#[test]
fn air_to_mir_preserves_parameter_modes() {
    let (mut air, _) = lower_air_program(
        r#"
@ radix lane "air"
functio modes(de lista<signatus> shared, varia signatus mutable, signatus moved, signatus owned) → signatus {
    redde mutable
}
"#,
    );
    // `Ex` remains a HIR/artifact mode even though the current source parser
    // derives callable modes from type-position markers.
    air.functions[0].params[2].mode = radix_hir::HirParamMode::From;

    let mir = to_mir_program(&air, &AirToMirContext::new()).expect("AIR to MIR succeeds");
    let modes = mir.functions[0]
        .params
        .iter()
        .map(|param| param.mode)
        .collect::<Vec<_>>();
    assert_eq!(
        modes,
        vec![
            crate::mir::MirParamMode::Ref,
            crate::mir::MirParamMode::MutRef,
            crate::mir::MirParamMode::Move,
            crate::mir::MirParamMode::Owned,
        ]
    );
}

#[test]
fn air_to_mir_relowers_call_to_air_lane_function() {
    let (mir, _) = lower_air_to_mir(
        r#"
@ radix lane "air"
functio square(i32 x) → signatus {
    redde x * x
}

@ radix lane "air"
functio loss(i32 x) → signatus {
    redde square(x)
}
"#,
    );

    let call = mir.functions[1]
        .blocks
        .first()
        .and_then(|block| block.statements.last())
        .expect("call statement");
    assert!(matches!(call.kind, MirStatementKind::Call { .. }));
}

#[test]
fn air_to_mir_relowers_tensor_intrinsic_method_call() {
    let (mir, _) = lower_air_to_mir(
        r#"
@ radix lane "air"
functio combine(tf32[2, 2] x, tf32[2, 2] y) → tf32[2, 2] {
    redde x + y
}
"#,
    );

    let call = mir.functions[0]
        .blocks
        .first()
        .and_then(|block| block.statements.last())
        .expect("tensor runtime call");
    let MirStatementKind::RuntimeCall { call, .. } = &call.kind else {
        panic!("expected tensor AIR binding to become MIR runtime call");
    };
    assert!(matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::TensorAdd)));
}

/// Scalar-first broadcast `2.0 + x` / `2.0 * x`: the AIR nodes carry the
/// tensor operand first, so the bridge forwards the tensor operand first and
/// the scalar constant second — the operand shape the tensor collection ops
/// and their device spellings expect.
#[test]
fn air_to_mir_lowers_scalar_first_broadcast_with_tensor_operand_first() {
    let cases = [
        (
            r#"
@ radix lane "air"
functio combine(tf32[2, 2] x) → tf32[2, 2] {
    redde 2.0 + x
}
"#,
            MirCollectionOp::TensorAdd,
        ),
        (
            r#"
@ radix lane "air"
functio scale(tf32[2, 2] x) → tf32[2, 2] {
    redde 2.0 * x
}
"#,
            MirCollectionOp::TensorMul,
        ),
    ];
    for (source, intrinsic) in cases {
        let (mir, _) = lower_air_to_mir(source);
        let call = mir.functions[0]
            .blocks
            .first()
            .and_then(|block| block.statements.last())
            .expect("tensor runtime call");
        let MirStatementKind::RuntimeCall { call, .. } = &call.kind else {
            panic!("expected a tensor runtime call for {intrinsic:?}");
        };
        assert_eq!(call.intrinsic, MirIntrinsic::Collection(intrinsic));
        assert_eq!(call.args.len(), 2);
        // The tensor parameter leads the MIR call; the scalar peer trails it
        // (a materialized literal local).
        let tensor_param_local = mir.functions[0].params[0].local;
        let [tensor_arg, scalar_arg] = &call.args[..] else {
            panic!("expected exactly two MIR operands for {intrinsic:?}");
        };
        let MirOperand::Place(tensor_place) = tensor_arg else {
            panic!("the tensor operand leads the MIR call: {tensor_arg:?}");
        };
        assert_eq!(
            tensor_place.base,
            MirPlaceBase::Local(tensor_param_local),
            "the tensor parameter leads the MIR call"
        );
        let MirOperand::Place(scalar_place) = scalar_arg else {
            panic!("the scalar operand trails the MIR call: {scalar_arg:?}");
        };
        assert_ne!(
            scalar_place.base, tensor_place.base,
            "the scalar peer trails, never the same operand twice"
        );
    }
}

/// LayerNorm both-affine: the canonical AIR layout [x, gamma, beta] must lower
/// to the MIR layout [x, axis, eps, gamma, beta] with axis/eps from the node
/// fields (D-PRP-020 U3 — no arg-count layout inference).
#[test]
fn air_to_mir_layernorm_both_affine_inserts_axis_and_epsilon_from_node_fields() {
    let (mir, _) = lower_air_to_mir(
        r#"
@ radix lane "air"
functio norm(tf32[2, 3] x, tf32[3] gamma, tf32[3] beta) → tf32[2, 3] {
    redde x.layer_norm(axis 1, 1e-4, gamma, beta)
}
"#,
    );

    let call = mir.functions[0]
        .blocks
        .first()
        .and_then(|block| block.statements.last())
        .expect("layernorm runtime call");
    let MirStatementKind::RuntimeCall { call, .. } = &call.kind else {
        panic!("expected tensor AIR binding to become MIR runtime call");
    };
    assert!(matches!(
        call.intrinsic,
        MirIntrinsic::Collection(MirCollectionOp::TensorLayerNorm)
    ));
    assert_eq!(call.args.len(), 5, "MIR layout must be [x, axis, eps, gamma, beta]");
    let MirOperand::Constant(MirConstant::Int(axis)) = &call.args[1] else {
        panic!("expected axis constant at args[1], got {:?}", call.args[1]);
    };
    assert_eq!(*axis, 1, "axis must come from the node field");
    let MirOperand::Constant(MirConstant::Float(eps)) = &call.args[2] else {
        panic!("expected epsilon constant at args[2], got {:?}", call.args[2]);
    };
    assert_eq!(eps.to_bits(), 1e-4_f64.to_bits(), "epsilon must come from the node field");
}

/// LayerNorm no-affine: [x] must lower to the MIR layout [x, axis, eps].
#[test]
fn air_to_mir_layernorm_no_affine_inserts_axis_and_epsilon() {
    let (mir, _) = lower_air_to_mir(
        r#"
@ radix lane "air"
functio norm(tf32[2, 3] x) → tf32[2, 3] {
    redde x.layer_norm(axis 0, 1e-5)
}
"#,
    );

    let call = mir.functions[0]
        .blocks
        .first()
        .and_then(|block| block.statements.last())
        .expect("layernorm runtime call");
    let MirStatementKind::RuntimeCall { call, .. } = &call.kind else {
        panic!("expected tensor AIR binding to become MIR runtime call");
    };
    assert!(matches!(
        call.intrinsic,
        MirIntrinsic::Collection(MirCollectionOp::TensorLayerNorm)
    ));
    assert_eq!(call.args.len(), 3, "MIR layout must be [x, axis, eps]");
    let MirOperand::Constant(MirConstant::Int(axis)) = &call.args[1] else {
        panic!("expected axis constant at args[1], got {:?}", call.args[1]);
    };
    assert_eq!(*axis, 0);
    let MirOperand::Constant(MirConstant::Float(eps)) = &call.args[2] else {
        panic!("expected epsilon constant at args[2], got {:?}", call.args[2]);
    };
    assert_eq!(eps.to_bits(), 1e-5_f64.to_bits());
}

// ── LayerNorm end-to-end contract regression (D-PRP-020 U4) ────────────

/// Assert the forward TensorLayerNorm runtime call in a lowered MIR program.
fn layernorm_runtime_call(mir: &crate::mir::MirProgram) -> &crate::mir::MirRuntimeCall {
    let statement = mir.functions[0]
        .blocks
        .first()
        .and_then(|block| block.statements.last())
        .expect("layernorm runtime call");
    let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
        panic!("expected tensor AIR binding to become MIR runtime call");
    };
    assert!(matches!(
        call.intrinsic,
        MirIntrinsic::Collection(MirCollectionOp::TensorLayerNorm)
    ));
    call
}

/// Full pipeline (both-affine): source → AIR → reverse-AD → MIR. The
/// construction site finalizes the node fields, the VJP reads them
/// (epsilon constant matches the node field), and the forward MIR carries
/// the fixed `[x, axis, eps, gamma, beta]` layout (C5 gate evidence).
#[test]
fn air_to_mir_layernorm_end_to_end_contract_both_affine() {
    let source = r#"
@ radix lane "air"
functio norm(tf32[2, 3] x, tf32[3] gamma, tf32[3] beta) → tf32[2, 3] {
    redde x.layer_norm(axis 1, 1e-4, gamma, beta)
}
"#;
    let (air, mut types) = lower_air_program(source);
    let primal = &air.functions[0];

    // Construction-site contract: node fields finalized from call-site args.
    let binding = primal.body.bindings.last().expect("layernorm binding");
    let AirExpr::TensorOp { op, args } = &binding.expr else {
        panic!("expected tensor op, got {:?}", binding.expr);
    };
    let AirTensorOp::LayerNorm { axis, epsilon_bits, has_gamma, has_beta } = *op else {
        panic!("expected LayerNorm, got {op:?}");
    };
    assert_eq!(axis, 1);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "test epsilon literal matches f32 epsilon storage"
    )]
    let expected_epsilon_bits = 1e-4_f64.to_bits();
    assert_eq!(epsilon_bits, expected_epsilon_bits);
    assert!(has_gamma && has_beta);
    assert_eq!(args.len(), 3, "canonical AIR args [x, gamma, beta]");

    // Forward MIR: fixed layout [x, axis, eps, gamma, beta].
    let forward_mir = to_mir_program(
        &crate::air::AirProgram { functions: vec![primal.clone()] },
        &AirToMirContext::new(),
    )
    .expect("forward lowers to MIR");
    let call = layernorm_runtime_call(&forward_mir);
    assert_eq!(call.args.len(), 5);
    let MirOperand::Constant(MirConstant::Int(axis_const)) = &call.args[1] else {
        panic!("expected axis constant at args[1], got {:?}", call.args[1]);
    };
    assert_eq!(*axis_const, 1);
    let MirOperand::Constant(MirConstant::Float(eps)) = &call.args[2] else {
        panic!("expected epsilon constant at args[2], got {:?}", call.args[2]);
    };
    assert_eq!(eps.to_bits(), 1e-4_f64.to_bits());

    // Reverse-AD: VJP reads the node fields — epsilon constant equals the
    // node-field epsilon (divergence fix locked).
    let input_types: Vec<_> = primal.params.iter().map(|p| p.ty).collect();
    types.tuple(input_types);
    let mut names = crate::air::AirNameAllocator::new();
    let companion = crate::air::reverse_ad::transform_reverse_ad(
        primal,
        &mut names,
        &types,
        &handroll::FxHashMap::default(),
        crate::hir::DefId(9001),
        crate::lexer::Symbol(9001),
        &handroll::FxHashMap::default(),
    )
    .expect("reverse AD succeeds for both-affine laminatio");
    let replay_count = primal.body.bindings.len();
    let expected_eps_bits = 1e-4_f64.to_bits();
    assert!(
        companion.body.bindings[replay_count..].iter().any(|b| {
            matches!(&b.expr, crate::air::AirExpr::Literal(crate::air::AirLiteral::Float(f)) if f.to_bits() == expected_eps_bits)
        }),
        "VJP must carry the node-field epsilon 1e-4"
    );

    // Companion re-lowers to MIR (AIR validation + lowering success; the
    // scalar-unary MIR validator applies to fused programs in the driver).
    let companion_program = crate::air::AirProgram { functions: vec![companion] };
    crate::air::validate_program(&companion_program).expect("companion AIR validates");
    to_mir_program(&companion_program, &AirToMirContext::new()).expect("companion lowers to MIR");
}

/// Full pipeline (no-affine): `x.layer_norm(axis 0, 1e-5)` → node fields from
/// call site, VJP epsilon 1e-5, forward MIR layout [x, axis, eps].
#[test]
fn air_to_mir_layernorm_end_to_end_contract_no_affine() {
    let source = r#"
@ radix lane "air"
functio norm(tf32[2, 3] x) → tf32[2, 3] {
    redde x.layer_norm(axis 0, 1e-5)
}
"#;
    let (air, mut types) = lower_air_program(source);
    let primal = &air.functions[0];

    let binding = primal.body.bindings.last().expect("layernorm binding");
    let AirExpr::TensorOp { op, args } = &binding.expr else {
        panic!("expected tensor op, got {:?}", binding.expr);
    };
    let AirTensorOp::LayerNorm { axis, epsilon_bits, has_gamma, has_beta } = *op else {
        panic!("expected LayerNorm, got {op:?}");
    };
    assert_eq!(axis, 0);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "test epsilon literal matches f32 epsilon storage"
    )]
    let expected_epsilon_bits = 1e-5_f64.to_bits();
    assert_eq!(epsilon_bits, expected_epsilon_bits);
    assert!(!has_gamma && !has_beta);
    assert_eq!(args.len(), 1, "canonical AIR args [x]");

    let forward_mir = to_mir_program(
        &crate::air::AirProgram { functions: vec![primal.clone()] },
        &AirToMirContext::new(),
    )
    .expect("forward lowers to MIR");
    let call = layernorm_runtime_call(&forward_mir);
    assert_eq!(call.args.len(), 3, "MIR layout [x, axis, eps]");
    let MirOperand::Constant(MirConstant::Int(0)) = &call.args[1] else {
        panic!("expected axis constant at args[1], got {:?}", call.args[1]);
    };
    let MirOperand::Constant(MirConstant::Float(eps)) = &call.args[2] else {
        panic!("expected epsilon constant at args[2], got {:?}", call.args[2]);
    };
    assert_eq!(eps.to_bits(), 1e-5_f64.to_bits());

    let input_types: Vec<_> = primal.params.iter().map(|p| p.ty).collect();
    types.tuple(input_types);
    let mut names = crate::air::AirNameAllocator::new();
    let companion = crate::air::reverse_ad::transform_reverse_ad(
        primal,
        &mut names,
        &types,
        &handroll::FxHashMap::default(),
        crate::hir::DefId(9002),
        crate::lexer::Symbol(9002),
        &handroll::FxHashMap::default(),
    )
    .expect("reverse AD succeeds for no-affine laminatio");
    let replay_count = primal.body.bindings.len();
    let expected_eps_bits = 1e-5_f64.to_bits();
    assert!(
        companion.body.bindings[replay_count..].iter().any(|b| {
            matches!(&b.expr, crate::air::AirExpr::Literal(crate::air::AirLiteral::Float(f)) if f.to_bits() == expected_eps_bits)
        }),
        "VJP must carry the node-field epsilon 1e-5"
    );

    let companion_program = crate::air::AirProgram { functions: vec![companion] };
    crate::air::validate_program(&companion_program).expect("companion AIR validates");
    to_mir_program(&companion_program, &AirToMirContext::new()).expect("companion lowers to MIR");
}

/// Full pipeline (gamma-only): `x.layer_norm(axis 1, 1e-5, gamma)` → node flags
/// (true, false), forward MIR layout [x, axis, eps, gamma].
#[test]
fn air_to_mir_layernorm_end_to_end_contract_gamma_only() {
    let source = r#"
@ radix lane "air"
functio norm(tf32[2, 3] x, tf32[3] gamma) → tf32[2, 3] {
    redde x.layer_norm(axis 1, 1e-5, gamma)
}
"#;
    let (air, mut types) = lower_air_program(source);
    let primal = &air.functions[0];

    let binding = primal.body.bindings.last().expect("layernorm binding");
    let AirExpr::TensorOp { op, args } = &binding.expr else {
        panic!("expected tensor op, got {:?}", binding.expr);
    };
    let AirTensorOp::LayerNorm { axis, has_gamma, has_beta, .. } = *op else {
        panic!("expected LayerNorm, got {op:?}");
    };
    assert_eq!(axis, 1);
    assert!(has_gamma && !has_beta);
    assert_eq!(args.len(), 2, "canonical AIR args [x, gamma]");

    let forward_mir = to_mir_program(
        &crate::air::AirProgram { functions: vec![primal.clone()] },
        &AirToMirContext::new(),
    )
    .expect("forward lowers to MIR");
    let call = layernorm_runtime_call(&forward_mir);
    assert_eq!(call.args.len(), 4, "MIR layout [x, axis, eps, gamma]");
    let MirOperand::Constant(MirConstant::Int(1)) = &call.args[1] else {
        panic!("expected axis constant at args[1], got {:?}", call.args[1]);
    };
    let MirOperand::Constant(MirConstant::Float(eps)) = &call.args[2] else {
        panic!("expected epsilon constant at args[2], got {:?}", call.args[2]);
    };
    assert_eq!(eps.to_bits(), 1e-5_f64.to_bits());

    let input_types: Vec<_> = primal.params.iter().map(|p| p.ty).collect();
    types.tuple(input_types);
    let mut names = crate::air::AirNameAllocator::new();
    let companion = crate::air::reverse_ad::transform_reverse_ad(
        primal,
        &mut names,
        &types,
        &handroll::FxHashMap::default(),
        crate::hir::DefId(9003),
        crate::lexer::Symbol(9003),
        &handroll::FxHashMap::default(),
    )
    .expect("reverse AD succeeds for gamma-only laminatio");

    let companion_program = crate::air::AirProgram { functions: vec![companion] };
    crate::air::validate_program(&companion_program).expect("companion AIR validates");
    to_mir_program(&companion_program, &AirToMirContext::new()).expect("companion lowers to MIR");
}

// ── CCI-1: AIR→MIR resolution of the three common-case intrinsic ops ───

/// The single `MirIntrinsic::Collection` runtime call of `mir.functions[0]`,
/// asserting it is the expected op.
fn collection_runtime_call(mir: &crate::mir::MirProgram, op: MirCollectionOp) -> &crate::mir::MirRuntimeCall {
    let statement = mir.functions[0]
        .blocks
        .first()
        .and_then(|block| block.statements.last())
        .expect("collection runtime call");
    let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
        panic!("expected tensor AIR binding to become MIR runtime call");
    };
    assert!(
        matches!(call.intrinsic, MirIntrinsic::Collection(actual) if actual == op),
        "expected {op:?}, got {:?}",
        call.intrinsic
    );
    call
}

/// CCI-1: `rms_norm(axis, epsilon, gamma)` resolves through AIR to
/// `TensorRmsNorm` with the fixed MIR layout `[x, axis, eps, gamma]`.
#[test]
fn air_to_mir_rms_norm_resolves_to_tensor_rms_norm() {
    let source = r#"
@ radix lane "air"
functio norm(tf32[2, 8] x, tf32[8] gamma) → tf32[2, 8] {
    redde x.rms_norm(axis 1, 1e-5, gamma)
}
"#;
    let (air, _) = lower_air_program(source);
    let primal = &air.functions[0];

    // Construction-site contract: node fields finalized from call-site args.
    let binding = primal.body.bindings.last().expect("rms_norm binding");
    let AirExpr::TensorOp { op, args } = &binding.expr else {
        panic!("expected tensor op, got {:?}", binding.expr);
    };
    let AirTensorOp::RmsNorm { axis, epsilon_bits } = *op else {
        panic!("expected RmsNorm, got {op:?}");
    };
    assert_eq!(axis, 1);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "test epsilon literal matches f32 epsilon storage"
    )]
    let expected_epsilon_bits = 1e-5_f64.to_bits();
    assert_eq!(epsilon_bits, Some(expected_epsilon_bits));
    assert_eq!(args.len(), 2, "canonical AIR args [x, gamma]");

    let mir = to_mir_program(
        &crate::air::AirProgram { functions: vec![primal.clone()] },
        &AirToMirContext::new(),
    )
    .expect("forward lowers to MIR");
    let call = collection_runtime_call(&mir, MirCollectionOp::TensorRmsNorm);
    assert_eq!(call.args.len(), 4, "MIR layout [x, axis, eps, gamma]");
    let MirOperand::Constant(MirConstant::Int(1)) = &call.args[1] else {
        panic!("expected axis constant at args[1], got {:?}", call.args[1]);
    };
    let MirOperand::Constant(MirConstant::Float(eps)) = &call.args[2] else {
        panic!("expected epsilon constant at args[2], got {:?}", call.args[2]);
    };
    assert_eq!(eps.to_bits(), 1e-5_f64.to_bits());
}

/// CCI-1: `rope_norm<dim>(pos)` resolves through AIR to `TensorRope` with
/// the fixed MIR layout `[x, pos, dim]`.
#[test]
fn air_to_mir_rope_norm_resolves_to_tensor_rope() {
    let source = r#"
@ radix lane "air"
functio rotate(tf32[2, 8] x, tf32[2, 4, 3] table) → tf32[2, 8] {
    redde x.rope<magnitudo 8>(5, table)
}
"#;
    let (air, _) = lower_air_program(source);
    let primal = &air.functions[0];

    let binding = primal.body.bindings.last().expect("rope binding");
    let AirExpr::TensorOp { op, args } = &binding.expr else {
        panic!("expected tensor op, got {:?}", binding.expr);
    };
    let AirTensorOp::Rope { pos, dim } = *op else {
        panic!("expected Rope, got {op:?}");
    };
    assert_eq!(pos, 5);
    assert_eq!(dim, 8);
    assert_eq!(args.len(), 2, "canonical AIR args [x, table]");

    let mir = to_mir_program(
        &crate::air::AirProgram { functions: vec![primal.clone()] },
        &AirToMirContext::new(),
    )
    .expect("forward lowers to MIR");
    let call = collection_runtime_call(&mir, MirCollectionOp::TensorRope);
    assert_eq!(call.args.len(), 4, "MIR layout [x, pos, dim, table]");
    let MirOperand::Constant(MirConstant::Int(5)) = &call.args[1] else {
        panic!("expected pos constant at args[1], got {:?}", call.args[1]);
    };
    let MirOperand::Constant(MirConstant::Int(8)) = &call.args[2] else {
        panic!("expected dim constant at args[2], got {:?}", call.args[2]);
    };
    assert!(
        matches!(call.args[3], MirOperand::Place(_)),
        "table remains an explicit MIR operand"
    );
}

/// K7c: a gather whose ids do not resolve to AIR literal integer ids cannot
/// be handed to MIR as the `tensor<u32, [n]>` ids operand, so AIR-to-MIR fails
/// closed instead of emitting MIR the validator rejects. (No source form
/// reaches AIR gather any more, so the op is set on a lowered binding.) Since
/// a6bf12059a the bridge lowers resolvable literal ids to `TensorGather`, and
/// the unresolvable case reports `air_to_mir_gather_ids_unresolved`.
#[test]
fn air_to_mir_gather_fails_closed_for_literal_ids() {
    let (mut air, _) = lower_air_program(
        r#"
@ radix lane "air"
functio pick(tf32[4, 3] table) → tf32[4, 3] {
    redde table + table
}
"#,
    );
    let binding = air.functions[0]
        .body
        .bindings
        .last_mut()
        .expect("tensor binding");
    let AirExpr::TensorOp { op, .. } = &mut binding.expr else {
        panic!("expected tensor op, got {:?}", binding.expr);
    };
    *op = AirTensorOp::Gather;

    let errors = to_mir_program(&air, &AirToMirContext::new()).expect_err("literal-id gather must fail closed");
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "air_to_mir_gather_ids_unresolved"),
        "expected the gather ids-unresolved fail-closed issue, got {errors:?}"
    );
}

#[test]
fn air_indexed_methods_map_to_mir_collection_ops() {
    for (body, result, op) in [
        ("table.gather(axis 1, ids)", "tf32[2, 4]", MirCollectionOp::TensorIndexedGather),
        (
            "table.scatter(axis 1, ids, updates)",
            "tf32[2, 3]",
            MirCollectionOp::TensorIndexedScatter,
        ),
    ] {
        let source = format!(
            r#"@ radix lane "air"
functio f(tf32[2, 3] table, tensor<u32, [4]> ids, tf32[2, 4] updates) → {result} {{
 redde {body}
}}"#
        );
        let (mir, _) = lower_air_to_mir(&source);
        let dump = dump_program(&mir);
        let expected = match op {
            MirCollectionOp::TensorIndexedGather => "tensor-indexed-gather",
            _ => "tensor-indexed-scatter",
        };
        assert!(dump.contains(expected), "{dump}");
    }
}

#[test]
fn air_to_mir_attention_source_fused_and_refusals() {
    let source = |policy: &str, scale: &str| {
        format!(
            r#"
@ radix lane "air"
functio attend(tensor<f32, [2, 2, 4, 8]> q, tensor<f32, [2, 4, 8]> k, tensor<f32, [2, 4, 8]> v, f32 scale) → tensor<f32, [4, 32]> {{
    redde q.attention{policy}(k, v, {scale})
}}
"#
        )
    };
    let (mir, _) = lower_air_to_mir(&source("<via causal>", "0.5"));
    let call = mir.functions[0]
        .blocks
        .iter()
        .flat_map(|b| &b.statements)
        .find_map(|s| {
            if let MirStatementKind::RuntimeCall { call, .. } = &s.kind
                && call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorBatchedAttention)
            {
                Some(call)
            } else {
                None
            }
        })
        .expect("fused attention call");
    assert_eq!(call.args.len(), 10);
    for (operand, param) in call.args.iter().take(3).zip(&mir.functions[0].params) {
        assert!(
            matches!(operand, MirOperand::Place(place) if place.base == MirPlaceBase::Local(param.local) && place.projections.is_empty())
        );
    }
    assert!(matches!(call.args[3], MirOperand::Constant(MirConstant::Float(v)) if v == 0.5));
    for (operand, value) in call.args[4..].iter().zip([5, 2, 2, 4, 8, 32]) {
        assert!(matches!(operand, MirOperand::Constant(MirConstant::Int(v)) if *v == value));
    }
    for (policy, scale, expected) in [
        ("", "0.5", "attention_policy_full_unsupported"),
        ("<via full>", "0.5", "attention_policy_full_unsupported"),
    ] {
        let (air, _) = lower_air_program(&source(policy, scale));
        let errors = to_mir_program(&air, &AirToMirContext::new()).expect_err("unsupported attention must fail closed");
        assert!(errors.iter().any(|e| e.issue == expected), "{errors:?}");
    }
    // A scale the caller supplies at run time stays the fourth operand as the
    // scalar place of the parameter; the fused consumer binds it.
    let (mir, _) = lower_air_to_mir(&source("<via causal>", "scale"));
    let call = mir.functions[0]
        .blocks
        .iter()
        .flat_map(|b| &b.statements)
        .find_map(|s| {
            if let MirStatementKind::RuntimeCall { call, .. } = &s.kind
                && call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorBatchedAttention)
            {
                Some(call)
            } else {
                None
            }
        })
        .expect("fused attention call");
    let scale_local = mir.functions[0].params[3].local;
    assert!(
        matches!(&call.args[3], MirOperand::Place(place) if place.base == MirPlaceBase::Local(scale_local) && place.projections.is_empty()),
        "the run-time scale is the fourth operand, got {:?}",
        call.args[3]
    );
}

#[test]
fn air_to_mir_attention_forwarded_policy_matches_direct() {
    for policy in ["causal", "full"] {
        let source = format!(
            r#"
@ radix {{ lane = "air" }}
functio attend<via Mask ∈ [full, causal]>(tensor<f32, [2, 2, 4, 8]> q, tensor<f32, [2, 4, 8]> k, tensor<f32, [2, 4, 8]> v) → tensor<f32, [4, 32]> {{
    redde q.attention<via Mask>(k, v, 0.5)
}}
@ radix {{ lane = "air" }}
functio relay<via Outer ∈ [full, causal]>(tensor<f32, [2, 2, 4, 8]> q, tensor<f32, [2, 4, 8]> k, tensor<f32, [2, 4, 8]> v) → tensor<f32, [4, 32]> {{
    redde attend<via Outer>(q, k, v)
}}
incipit {{
    sit tensor<f32, [2, 2, 4, 8]> q ← vacua
    sit tensor<f32, [2, 4, 8]> k ← vacua
    sit tensor<f32, [2, 4, 8]> v ← vacua
    sit tensor<f32, [4, 32]> result ← relay<via {policy}>(q, k, v)
}}
"#
        );
        let (air, _) = lower_air_program(&source);
        let result = to_mir_program(&air, &AirToMirContext::new());
        if policy == "full" {
            let errors = result.expect_err("forwarded full must fail closed");
            assert!(
                errors
                    .iter()
                    .any(|e| e.issue == "attention_policy_full_unsupported"),
                "{errors:?}"
            );
        } else {
            let mir = result.expect("forwarded causal must lower");
            assert!(mir.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.statements).any(|s| matches!(&s.kind, MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorBatchedAttention))));
        }
    }
}

#[test]
fn air_to_mir_attention_english_source_uses_fused_call() {
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap();
    let source = r#"
@ radix lane "air"
fn attend(tensor<f32, [2, 2, 4, 8]> q, tensor<f32, [2, 4, 8]> k, tensor<f32, [2, 4, 8]> v) → tensor<f32, [4, 32]> {
    return q.attention<via causal>(k, v, 0.5)
}
"#;
    let mut parse = crate::parser::parse(crate::lexer::lex_with_locale_pack(source, &pack));
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(pack);
    let analysis = semantic::analyze(parse.program.as_ref().expect("parse"), &config, &mut parse.interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let air = lower_program(
        analysis.hir.as_ref().unwrap(),
        &analysis.radix_lanes,
        &parse.interner,
        &analysis.types,
    )
    .expect("AIR");
    let mir = to_mir_program(&air, &AirToMirContext::new()).expect("MIR");
    assert!(mir.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.statements).any(|s| matches!(&s.kind, MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorBatchedAttention))));
}

#[test]
fn air_to_mir_materialize_exact_dec_matches_folded_float_bits() {
    // Fold-on path collapses 0.1 into f32 bits before AIR; fold-off preserves
    // ExactDec + Materialize. Both must land on the same MirConstant::Float.
    let folded_source = r#"
@ radix lane "air"
functio value() → f32 {
    sit f32 x ← 0.1
    redde x
}
"#;
    let exact_source = folded_source;
    let la_pack = crate::locale::latin_locale_pack();

    let folded_mir = {
        let lex = crate::lexer::lex_with_locale_pack(folded_source, &la_pack);
        let mut parse = crate::parser::parse(lex);
        let mut config = PassConfig::for_target(Target::MirWasm);
        config.locale_pack = Some(la_pack.clone());
        let result = semantic::analyze(parse.program.as_ref().expect("parse"), &config, &mut parse.interner);
        assert!(result.success(), "{:?}", result.diagnostics);
        let air = lower_program(
            result.hir.as_ref().expect("hir"),
            &result.radix_lanes,
            &parse.interner,
            &result.types,
        )
        .expect("air");
        to_mir_program(&air, &AirToMirContext::with_interner_and_types(&parse.interner, &result.types)).expect("mir")
    };

    let exact_mir = {
        let lex = crate::lexer::lex_with_locale_pack(exact_source, &la_pack);
        let mut parse = crate::parser::parse(lex);
        let mut config = PassConfig::for_target(Target::MirWasm);
        config.locale_pack = Some(la_pack.clone());
        config.fold_literal_floats = false;
        let result = semantic::analyze(parse.program.as_ref().expect("parse"), &config, &mut parse.interner);
        assert!(result.success(), "{:?}", result.diagnostics);
        let air = lower_program(
            result.hir.as_ref().expect("hir"),
            &result.radix_lanes,
            &parse.interner,
            &result.types,
        )
        .expect("air");
        assert!(
            air.functions[0]
                .body
                .bindings
                .iter()
                .any(|b| matches!(b.expr, AirExpr::Materialize { .. })),
            "fold-off path must carry Materialize into AIR"
        );
        to_mir_program(&air, &AirToMirContext::with_interner_and_types(&parse.interner, &result.types)).expect("mir")
    };

    let expected = f64::from(0.1_f32).to_bits();
    let folded = float_consts(&folded_mir);
    let exact = float_consts(&exact_mir);
    assert_eq!(folded, vec![expected], "fold-on path emits the once-rounded f32 payload only");
    // Fold-off may emit the pre-materialize host approximation plus the
    // Materialize result; the store result (last float) must match fold-on.
    assert_eq!(
        exact.last().copied(),
        Some(expected),
        "Materialize must land on the same MIR float bits as the folded path: {exact:?}"
    );
}

/// Float-constant payload bits assigned in the program's first function, in statement order.
fn float_consts(mir: &crate::mir::MirProgram) -> Vec<u64> {
    mir.functions[0]
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter_map(|stmt| match &stmt.kind {
            MirStatementKind::Assign { value, .. } => match &value.kind {
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(bits))) => Some(bits.to_bits()),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

fn returned_float_bits(mir: &crate::mir::MirProgram) -> u32 {
    use crate::mir::MirTerminatorKind;
    let block = &mir.functions[0].blocks[0];
    let MirTerminatorKind::Return(Some(MirOperand::Place(place))) = &block.terminator.kind else {
        panic!("expected returned local")
    };
    let mut local = place.base.clone();
    let mut negative = false;
    loop {
        let value = block
            .statements
            .iter()
            .rev()
            .find_map(|s| match &s.kind {
                MirStatementKind::Assign { place, value } if place.base == local && place.projections.is_empty() => {
                    Some(&value.kind)
                }
                _ => None,
            })
            .expect("assignment to returned local");
        match value {
            MirValueKind::Operand(MirOperand::Place(place)) => local = place.base.clone(),
            MirValueKind::Unary { op: crate::mir::MirUnOp::Neg, operand: MirOperand::Place(place) } => {
                negative = !negative;
                local = place.base.clone();
            }
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(value))) => {
                return (if negative { -*value } else { *value } as f32).to_bits();
            }
            other => panic!("unexpected returned assignment: {other:?}"),
        }
    }
}

#[test]
fn air_to_mir_materialize_compound_matches_folded_float_bits() {
    let compound_source = r#"
@ radix lane "air"
functio tau_approx() → f32 {
    sit f32 x ← 2.0 * π
    redde x
}
"#;
    let exact_source = compound_source;
    let la_pack = crate::locale::latin_locale_pack();

    let folded_mir = {
        let lex = crate::lexer::lex_with_locale_pack(compound_source, &la_pack);
        let mut parse = crate::parser::parse(lex);
        let mut config = PassConfig::for_target(Target::MirWasm);
        config.locale_pack = Some(la_pack.clone());
        let result = semantic::analyze(parse.program.as_ref().expect("parse"), &config, &mut parse.interner);
        assert!(result.success(), "{:?}", result.diagnostics);
        let air = lower_program(
            result.hir.as_ref().expect("hir"),
            &result.radix_lanes,
            &parse.interner,
            &result.types,
        )
        .expect("air");
        to_mir_program(&air, &AirToMirContext::with_interner_and_types(&parse.interner, &result.types)).expect("mir")
    };

    let exact_mir = {
        let lex = crate::lexer::lex_with_locale_pack(exact_source, &la_pack);
        let mut parse = crate::parser::parse(lex);
        let mut config = PassConfig::for_target(Target::MirWasm);
        config.locale_pack = Some(la_pack.clone());
        config.fold_literal_floats = false;
        let result = semantic::analyze(parse.program.as_ref().expect("parse"), &config, &mut parse.interner);
        assert!(result.success(), "{:?}", result.diagnostics);
        let air = lower_program(
            result.hir.as_ref().expect("hir"),
            &result.radix_lanes,
            &parse.interner,
            &result.types,
        )
        .expect("air");
        assert!(
            air.functions[0]
                .body
                .bindings
                .iter()
                .any(|b| matches!(b.expr, AirExpr::Materialize { .. })),
            "fold-off path must carry the compound's Materialize into AIR"
        );
        to_mir_program(&air, &AirToMirContext::with_interner_and_types(&parse.interner, &result.types)).expect("mir")
    };

    let expected = f64::from((2.0_f64 * std::f64::consts::PI) as f32).to_bits();
    let folded = float_consts(&folded_mir);
    assert_eq!(folded, vec![expected], "fold-on path emits the once-rounded f32 payload only");
    assert_eq!(returned_float_bits(&exact_mir), (2.0_f32 * std::f32::consts::PI).to_bits());
}

/// Numeric contract §4: a comparison is not a store. With literal folding off, a Boolean
/// comparison of exact leaves keeps its checked `bool` type through AIR, the MIR
/// assignment and the returned local, while an arithmetic control still Materializes.
#[test]
fn air_exact_comparison_keeps_bool_through_mir() {
    let source = r#"
@ radix lane "air"
functio minor() → bivalens {
    redde 0.1 ≺ 0.2
}

@ radix lane "air"
functio additio() → f32 {
    sit f32 x ← 0.1 + 0.2
    redde x
}
"#;
    let la_pack = crate::locale::latin_locale_pack();
    let lex = crate::lexer::lex_with_locale_pack(source, &la_pack);
    let mut parse = crate::parser::parse(lex);
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(la_pack.clone());
    config.fold_literal_floats = false;
    let result = semantic::analyze(parse.program.as_ref().expect("parse"), &config, &mut parse.interner);
    assert!(result.success(), "{:?}", result.diagnostics);
    let types = &result.types;
    let air = lower_program(result.hir.as_ref().expect("hir"), &result.radix_lanes, &parse.interner, types)
        .expect("AIR lowering succeeds");
    let mir = to_mir_program(&air, &AirToMirContext::with_interner_and_types(&parse.interner, types))
        .expect("AIR to MIR succeeds");
    validate_program(&mir, &MirValidationContext::new(types)).expect("AIR MIR validates");

    let bool_ty = types.primitive(semantic::Primitive::Bool);
    let find = |air: &crate::air::AirProgram, name: &str| {
        air.functions
            .iter()
            .position(|f| parse.interner.resolve(f.name).ends_with(name))
            .unwrap()
    };
    let minor = &air.functions[find(&air, "minor")];
    assert_eq!(minor.return_ty, bool_ty, "comparison function returns bool in AIR");
    let comparison = minor
        .body
        .bindings
        .iter()
        .find(|b| matches!(b.expr, AirExpr::Binary { op: AirBinOp::Lt, .. }))
        .expect("AIR comparison binding");
    assert_eq!(comparison.ty, bool_ty, "comparison binding keeps bool in AIR");
    assert!(
        !minor
            .body
            .bindings
            .iter()
            .any(|b| matches!(b.expr, AirExpr::Materialize { .. })),
        "a bool destination inserts no Materialize"
    );

    let additio = &air.functions[find(&air, "additio")];
    assert!(
        additio
            .body
            .bindings
            .iter()
            .any(|b| matches!(b.expr, AirExpr::Materialize { width: semantic::NumericWidth::F32, .. })),
        "arithmetic control still receives Materialize(F32)"
    );

    let mir_minor = &mir.functions[find(&air, "minor")];
    assert_eq!(mir_minor.return_ty.semantic_id(), bool_ty, "MIR function returns bool");
    let dump = dump_program(&mir);
    let MirTerminatorKind::Return(Some(MirOperand::Place(place))) = &mir_minor.blocks[0].terminator.kind else {
        panic!("returned local: {dump}");
    };
    let MirPlaceBase::Local(local_id) = place.base else {
        panic!("returned local: {dump}");
    };
    let local = &mir_minor.locals[local_id.0 as usize];
    assert_eq!(local.ty.semantic_id(), bool_ty, "returned local is bool");
    let assigns = mir_minor
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .filter_map(|s| match &s.kind {
            MirStatementKind::Assign { place, value } => Some((place, value)),
            _ => None,
        });
    let (place, value) = assigns
        .into_iter()
        .find(|(_, value)| matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Lt, .. }))
        .expect("MIR assignment of the comparison");
    assert_eq!(
        place_local_ty(&mir_minor.locals, place),
        Some(bool_ty),
        "MIR assignment of the comparison is bool-typed"
    );
    assert!(
        matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Lt, .. }),
        "{:?}",
        value.kind
    );
}

fn place_local_ty(locals: &[crate::mir::MirLocal], place: &crate::mir::MirPlace) -> Option<radix_types::TypeId> {
    match place.base {
        MirPlaceBase::Local(id) => locals.get(id.0 as usize).map(|l| l.ty.semantic_id()),
        _ => None,
    }
}

#[test]
fn air_to_mir_decimal_leaf_uses_scaled_carrier() {
    use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
    use crate::mir::MirTerminatorKind;

    fn consumed(function: &crate::mir::MirFunction) -> MirConstant {
        let block = &function.blocks[0];
        let MirTerminatorKind::Return(Some(mut operand)) = block.terminator.kind.clone() else {
            panic!("expected return: {:?}", block.terminator);
        };
        loop {
            match operand {
                MirOperand::Constant(c) => return c,
                MirOperand::Place(ref place) => {
                    let statement = block
                        .statements
                        .iter()
                        .rev()
                        .find(|statement| {
                            matches!(
                                &statement.kind, MirStatementKind::Assign { place: dest, .. } if dest == place
                            )
                        })
                        .expect("return value assignment");
                    let MirStatementKind::Assign { value, .. } = &statement.kind else {
                        unreachable!()
                    };
                    let MirValueKind::Operand(next) = &value.kind else {
                        panic!("not a constant: {value:?}")
                    };
                    operand = next.clone();
                }
                MirOperand::Temp(id) => {
                    operand = MirOperand::Place(crate::mir::MirPlace::temp(id));
                }
                _ => panic!("unexpected return operand: {operand:?}"),
            }
        }
    }

    for (ty, literal, expected) in [
        ("d64", "0.1", MirConstant::Int(10_000_000)),
        ("d64", "2", MirConstant::Int(200_000_000)),
        ("d64", "π", MirConstant::Int(314_159_265)),
        (
            "decimalis[32, 2]",
            "1.23",
            MirConstant::Decimal { carrier: 123, bits: 32, scale: 2 },
        ),
    ] {
        let source = format!("@ radix lane \"air\"\nfunctio value() → {ty} {{ redde {literal} }}\n");
        let config = Config::default()
            .with_latin_locale()
            .with_target(Target::MirWasm);
        let analysis =
            analyze_source(&Session::new(config), "decimal.fab", &source, AnalyzeRequest::default()).expect("analysis");
        let air =
            lower_program(&analysis.hir, &analysis.radix_lanes, &analysis.interner, &analysis.types).expect("air");
        let widths: Vec<_> = air.functions[0]
            .body
            .bindings
            .iter()
            .filter_map(|binding| match binding.expr {
                AirExpr::Materialize { width, .. } if width.is_decimal() => Some(width),
                _ => None,
            })
            .collect();
        assert_eq!(widths.len(), 1, "{ty} {literal}: {air:?}");
        assert_eq!(widths[0].decimal_scale(), Some(if ty == "d64" { 8 } else { 2 }));
        let mir = to_mir_program(
            &air,
            &AirToMirContext::with_interner_and_types(&analysis.interner, &analysis.types),
        )
        .expect("bridge");
        let ordinary =
            crate::mir::lower_analyzed_unit(analysis.application_view(), crate::mir::MirLoweringOptions::default())
                .expect("ordinary MIR");
        let ordinary_function = ordinary
            .validated
            .program()
            .functions
            .iter()
            .find(|f| f.name == mir.functions[0].name)
            .expect("ordinary function");
        assert_eq!(consumed(&mir.functions[0]), expected, "{ty} {literal}");
        assert_eq!(consumed(ordinary_function), expected, "ordinary {ty} {literal}");
    }
}

#[test]
fn air_to_mir_decimal_rounding_and_unsupported_forms() {
    let pack = crate::locale::latin_locale_pack();
    let source = "@ radix lane \"air\"\nfunctio value() → d64 { redde 0.1 }";
    let mut parse = crate::parser::parse(crate::lexer::lex_with_locale_pack(source, &pack));
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(pack);
    let analysis = semantic::analyze(parse.program.as_ref().unwrap(), &config, &mut parse.interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let air = lower_program(
        analysis.hir.as_ref().unwrap(),
        &analysis.radix_lanes,
        &parse.interner,
        &analysis.types,
    )
    .unwrap();
    assert!(
        to_mir_program(&air, &AirToMirContext::new()).is_err(),
        "missing digits must fail"
    );
    // The ordinary helper rounds exact digits half-even, without going through f64.
    for (text, expected) in [("2.000000005", 200_000_000), ("2.000000015", 200_000_002)] {
        let mut rounded = air.clone();
        let symbol = parse.interner.intern(text);
        let leaf = rounded.functions[0]
            .body
            .bindings
            .iter_mut()
            .find(|b| matches!(b.expr, AirExpr::Literal(_)))
            .unwrap();
        leaf.expr = AirExpr::Literal(crate::air::AirLiteral::ExactDec(symbol));
        let mir = to_mir_program(&rounded, &AirToMirContext::with_interner(&parse.interner)).unwrap();
        let return_local = match &mir.functions[0].blocks[0].terminator.kind {
            crate::mir::MirTerminatorKind::Return(Some(MirOperand::Place(place))) => &place.base,
            other => panic!("unexpected return: {other:?}"),
        };
        assert!(
            mir.functions[0].blocks[0]
                .statements
                .iter()
                .any(|s| matches!(
                    &s.kind, MirStatementKind::Assign { place, value } if &place.base == return_local && matches!(
                        value.kind, MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(v))) if v == expected
                    )
                )),
            "{text}: {mir:?}"
        );
    }
    // A decimal result must never be reused as an unscaled float constant by
    // a later Materialize, even when its input was an exact float leaf.
    let mut chained = air.clone();
    let materialize = chained.functions[0].body.bindings.last().unwrap().clone();
    let next_id = crate::air::AirValueId(materialize.value.0 + 1);
    let mut next = materialize.clone();
    next.value = next_id;
    next.expr = AirExpr::Materialize { width: crate::semantic::NumericWidth::F64, value: materialize.value };
    chained.functions[0].body.bindings.push(next);
    let mir = to_mir_program(&chained, &AirToMirContext::with_interner(&parse.interner)).unwrap();
    let statements = &mir.functions[0].blocks[0].statements;
    assert!(
        matches!(
            statements.last().unwrap().kind,
            MirStatementKind::Assign {
                value: crate::mir::MirValue { kind: MirValueKind::Operand(MirOperand::Place(_)), .. },
                ..
            }
        ),
        "decimal materialization must not populate the float cache: {statements:?}"
    );
    let mut unsupported = air.clone();
    let leaf = unsupported.functions[0]
        .body
        .bindings
        .iter_mut()
        .find(|b| matches!(b.expr, AirExpr::Literal(_)))
        .unwrap();
    leaf.expr = AirExpr::Literal(crate::air::AirLiteral::SymConst(crate::air::AirSymConst::PosInf));
    assert!(
        to_mir_program(&unsupported, &AirToMirContext::with_interner(&parse.interner)).is_err(),
        "infinity must fail"
    );
    let mut overflow = air;
    let text = parse.interner.intern("9999999999999999999.0");
    let leaf = overflow.functions[0]
        .body
        .bindings
        .iter_mut()
        .find(|b| matches!(b.expr, AirExpr::Literal(_)))
        .unwrap();
    leaf.expr = AirExpr::Literal(crate::air::AirLiteral::ExactDec(text));
    assert!(
        to_mir_program(&overflow, &AirToMirContext::with_interner(&parse.interner)).is_err(),
        "overflow must fail"
    );
}

#[test]
fn air_to_mir_exact_leaf_rounds_directly_to_f32() {
    use crate::mir::MirTerminatorKind;

    let witness = "1.00000017881393421514957253748434595763683319091796875";
    for fold in [true, false] {
        for (literal, bits) in [
            (witness.to_owned(), 0x3f800001),
            (format!("-{witness}"), 0xbf800001),
            ("-0.0".to_owned(), 0x80000000),
        ] {
            let source = format!("@ radix lane \"air\"\nfunctio value() → f32 {{ sit f32 x ← {literal} redde x }}");
            let pack = crate::locale::latin_locale_pack();
            let lex = crate::lexer::lex_with_locale_pack(&source, &pack);
            let mut parse = crate::parser::parse(lex);
            let mut config = PassConfig::for_target(Target::MirWasm);
            config.locale_pack = Some(pack);
            config.fold_literal_floats = fold;
            let result = semantic::analyze(parse.program.as_ref().expect("parse"), &config, &mut parse.interner);
            assert!(result.success(), "{:?}", result.diagnostics);
            let air = lower_program(
                result.hir.as_ref().expect("hir"),
                &result.radix_lanes,
                &parse.interner,
                &result.types,
            )
            .expect("air");
            let mir = to_mir_program(&air, &AirToMirContext::with_interner_and_types(&parse.interner, &result.types))
                .expect("mir");
            let block = &mir.functions[0].blocks[0];
            let MirTerminatorKind::Return(Some(MirOperand::Place(place))) = &block.terminator.kind else {
                panic!("expected returned local")
            };
            let mut local = place.base.clone();
            let mut negative = false;
            let actual = loop {
                let value = block
                    .statements
                    .iter()
                    .rev()
                    .find_map(|s| match &s.kind {
                        MirStatementKind::Assign { place, value }
                            if place.base == local && place.projections.is_empty() =>
                        {
                            Some(&value.kind)
                        }
                        _ => None,
                    })
                    .expect("assignment to returned local");
                match value {
                    MirValueKind::Operand(MirOperand::Place(place)) => local = place.base.clone(),
                    MirValueKind::Unary { op: crate::mir::MirUnOp::Neg, operand: MirOperand::Place(place) } => {
                        negative = !negative;
                        local = place.base.clone();
                    }
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(value))) => {
                        break if negative { (-value).to_bits() } else { value.to_bits() };
                    }
                    other => panic!("unexpected returned assignment: {other:?}"),
                }
            };
            assert_eq!(
                actual,
                f64::from(f32::from_bits(bits)).to_bits(),
                "fold={fold}, literal={literal}"
            );
        }
    }
}

#[test]
fn air_to_mir_symbolic_subtraction_preserves_f32_residual() {
    for fold in [true, false] {
        let source = "@ radix lane \"air\"\nfunctio value() → f32 { sit f32 x ← π - 3.141592653589793 redde x }";
        let pack = crate::locale::latin_locale_pack();
        let lex = crate::lexer::lex_with_locale_pack(source, &pack);
        let mut parse = crate::parser::parse(lex);
        let mut config = PassConfig::for_target(Target::MirWasm);
        config.locale_pack = Some(pack);
        config.fold_literal_floats = fold;
        let result = semantic::analyze(parse.program.as_ref().expect("parse"), &config, &mut parse.interner);
        assert!(result.success(), "{:?}", result.diagnostics);
        let air = lower_program(
            result.hir.as_ref().expect("hir"),
            &result.radix_lanes,
            &parse.interner,
            &result.types,
        )
        .expect("air");
        let mir = to_mir_program(&air, &AirToMirContext::with_interner_and_types(&parse.interner, &result.types))
            .expect("mir");
        let actual = returned_float_bits(&mir);
        assert_eq!(actual, 0x258976e0, "fold={fold}");
    }
}

#[test]
fn air_to_mir_exact_compounds_and_runtime_fallback() {
    for (expr, expected) in [
        ("(0.1 + 0.2) * 10.0", 3.0_f32),
        ("1.0 / 4.0", 0.25),
        ("-7.5 % 2.0", 0.5),
        ("-(0.1 + 0.2)", -0.3),
        ("1e-100 * -1.0", -0.0),
        ("0.3 % 0.1", 0.0),
    ] {
        let source = format!("@ radix lane \"air\"\nfunctio value() → f32 {{ sit f32 x ← {expr} redde x }}");
        for fold in [true, false] {
            let pack = crate::locale::latin_locale_pack();
            let lex = crate::lexer::lex_with_locale_pack(&source, &pack);
            let mut parse = crate::parser::parse(lex);
            let mut config = PassConfig::for_target(Target::MirWasm);
            config.locale_pack = Some(pack);
            config.fold_literal_floats = fold;
            let result = semantic::analyze(parse.program.as_ref().expect("parse"), &config, &mut parse.interner);
            assert!(result.success(), "{:?}", result.diagnostics);
            let air = lower_program(
                result.hir.as_ref().expect("hir"),
                &result.radix_lanes,
                &parse.interner,
                &result.types,
            )
            .expect("air");
            let mir = to_mir_program(&air, &AirToMirContext::with_interner_and_types(&parse.interner, &result.types))
                .expect("mir");
            assert_eq!(returned_float_bits(&mir), expected.to_bits(), "{expr}, fold={fold}");
        }
    }
    for (params, expr, op) in [
        ("", "1.0 / 0.0", MirBinOp::Div),
        ("", "1e30 * 1e30", MirBinOp::Mul),
        ("f32 y", "y + 1.0", MirBinOp::Add),
    ] {
        let source = format!("@ radix lane \"air\"\nfunctio value({params}) → f32 {{ sit f32 x ← {expr} redde x }}");
        let pack = crate::locale::latin_locale_pack();
        let lex = crate::lexer::lex_with_locale_pack(&source, &pack);
        let mut parse = crate::parser::parse(lex);
        let mut config = PassConfig::for_target(Target::MirWasm);
        config.locale_pack = Some(pack);
        config.fold_literal_floats = false;
        let result = semantic::analyze(parse.program.as_ref().expect("parse"), &config, &mut parse.interner);
        assert!(result.success(), "{:?}", result.diagnostics);
        let air = lower_program(
            result.hir.as_ref().expect("hir"),
            &result.radix_lanes,
            &parse.interner,
            &result.types,
        )
        .expect("air");
        let mir = to_mir_program(&air, &AirToMirContext::with_interner_and_types(&parse.interner, &result.types))
            .expect("mir");
        assert!(mir.functions[0].blocks[0].statements.iter().any(|s| matches!(&s.kind, MirStatementKind::Assign { value, .. } if matches!(&value.kind, MirValueKind::Binary { op: actual, .. } if *actual == op))), "{expr}");
    }
}

#[test]
fn air_to_mir_materialized_compound_tensor_peer_uses_rounded_payload() {
    let source = r#"
@ radix lane "air"
functio scale(tf32[2, 2] t) → tf32[2, 2] {
    sit f32 x ← π - 3.141592653589793
    redde x * t
}
"#;
    let pack = crate::locale::latin_locale_pack();
    let mut parse = crate::parser::parse(crate::lexer::lex_with_locale_pack(source, &pack));
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(pack);
    config.fold_literal_floats = false;
    let result = semantic::analyze(parse.program.as_ref().expect("parse"), &config, &mut parse.interner);
    assert!(result.success(), "{:?}", result.diagnostics);
    let air = lower_program(
        result.hir.as_ref().expect("hir"),
        &result.radix_lanes,
        &parse.interner,
        &result.types,
    )
    .expect("air");
    let mir =
        to_mir_program(&air, &AirToMirContext::with_interner_and_types(&parse.interner, &result.types)).expect("mir");
    let call = mir.functions[0].blocks[0]
        .statements
        .iter()
        .find_map(|s| match &s.kind {
            MirStatementKind::RuntimeCall { call, .. }
                if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorMul) =>
            {
                Some(call)
            }
            _ => None,
        })
        .expect("tensor multiply");
    assert!(call.args.iter().any(|arg| matches!(arg, MirOperand::Constant(MirConstant::Float(v)) if v.to_bits() == f64::from(f32::from_bits(0x258976e0)).to_bits())), "{:?}", call.args);
}
