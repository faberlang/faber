//! HIR to AIR lowering: lane filtering, expression translation, and error diagnostics.

use super::{
    AirLowerError, concrete_generic_integer, lower_program, lower_program_with_origins, resolved_norm_epsilon,
};
use crate::air::{AirExpr, AirLiteral, AirOriginRole, AirTensorOp, AirValueId};
use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::semantic::{self, PassConfig};

fn lower(source: &str) -> crate::air::AirProgram {
    let la_pack = crate::locale::latin_locale_pack();
    let lex = crate::lexer::lex_with_locale_pack(source, &la_pack);
    let mut parse = crate::parser::parse(lex);
    let program = parse.program.expect("parse");
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(la_pack.clone());
    let result = semantic::analyze(&program, &config, &mut parse.interner);
    assert!(result.success(), "semantic analysis failed: {:?}", result.diagnostics);
    lower_program_with_origins(
        result.hir.as_ref().expect("hir"),
        &result.radix_lanes,
        &parse.interner,
        &result.types,
        &result.air_forward_origins,
    )
    .expect("air lowering")
}

fn lower_result(source: &str) -> Result<crate::air::AirProgram, Vec<AirLowerError>> {
    let la_pack = crate::locale::latin_locale_pack();
    let lex = crate::lexer::lex_with_locale_pack(source, &la_pack);
    let mut parse = crate::parser::parse(lex);
    let program = parse.program.expect("parse");
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(la_pack.clone());
    let result = semantic::analyze(&program, &config, &mut parse.interner);
    lower_program_with_origins(
        result.hir.as_ref().expect("hir"),
        &result.radix_lanes,
        &parse.interner,
        &result.types,
        &result.air_forward_origins,
    )
}

#[test]
fn air_lower_reports_or_pattern_rejection() {
    let errors = lower_result(
        r#"
@ radix lane "air"
functio classify(bivalens value) → signatus {
    discerne value {
        casu verum aut falsum { redde 7 }
        casu _ { redde 0 }
    }
}
"#,
    )
    .expect_err("AIR lowering must reject unsupported or-patterns");

    assert!(
        errors
            .iter()
            .any(|error| error.issue == "unsupported_air_lowering_or_patterns_before_air_lowering"),
        "expected the named AIR or-pattern rejection, got {errors:?}"
    );
}

#[test]
fn air_lower_negates_an_authored_negated_binary_pattern_spelling() {
    // Pattern lowering keeps `casu -0b1` as `HirLiteral::IntText`; AIR
    // lowering must negate the carried magnitude into the arm literal rather
    // than refuse the authored spelling as a non-number pattern.
    let air = lower(
        r#"
@ radix lane "air"
functio classify(i32 value) → signatus {
    elige value {
        casu -0b1 { redde 2 }
        ceterum { redde 0 }
    }
}
"#,
    );

    let binding = drill_value(&air, air.functions[0].body.result.expect("function result"));
    let AirExpr::Match { arms, .. } = &binding.expr else {
        panic!("expected Match for elige, got {:?}", binding.expr);
    };
    assert_eq!(arms.len(), 2);
    assert!(
        matches!(
            arms[0].patterns.as_slice(),
            [crate::air::AirPattern::Literal(crate::air::AirLiteral::Int(-1))]
        ),
        "`casu -0b1` lowers to the negated magnitude: {:?}",
        arms[0].patterns
    );
    assert!(
        matches!(arms[1].patterns.as_slice(), [crate::air::AirPattern::Wildcard]),
        "`ceterum` lowers to the wildcard catch-all: {:?}",
        arms[1].patterns
    );
}

#[test]
fn air_lower_lowers_pure_scalar_air_function() {
    let air = lower(
        r#"
@ radix lane "air"
functio loss(i32 x, i32 y) → signatus {
    redde x + y
}
"#,
    );

    assert_eq!(air.functions.len(), 1);
    assert_eq!(air.functions[0].params.len(), 2);
    let binding = air.functions[0]
        .body
        .bindings
        .last()
        .expect("result binding");
    assert!(matches!(binding.expr, AirExpr::Binary { .. }));
    assert_eq!(air.functions[0].body.result, Some(binding.value));
}

#[test]
fn air_lower_preserves_parameter_modes() {
    let air = lower(
        r#"
@ radix lane "air"
functio modes(de lista<signatus> shared, varia signatus mutable, signatus owned) → signatus {
    redde mutable
}
"#,
    );

    let params = &air.functions[0].params;
    assert_eq!(params[0].mode, crate::hir::HirParamMode::Ref);
    assert_eq!(params[1].mode, crate::hir::HirParamMode::Mut);
    assert_eq!(params[2].mode, crate::hir::HirParamMode::Owned);
}

#[test]
fn air_param_mode_serde_labels_remain_unchanged() {
    for (mode, wire) in [
        (crate::hir::HirParamMode::Owned, "Owned"),
        (crate::hir::HirParamMode::Ref, "De"),
        (crate::hir::HirParamMode::Mut, "In"),
        (crate::hir::HirParamMode::From, "Ex"),
    ] {
        assert_eq!(serde_json::to_string(&mode).expect("serialize mode"), format!("\"{wire}\""));
    }
}

#[test]
fn air_lower_lowers_call_to_air_lane_function() {
    let air = lower(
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

    assert_eq!(air.functions.len(), 2);
    let call_binding = air.functions[1].body.bindings.last().expect("call binding");
    assert!(matches!(call_binding.expr, AirExpr::Call { .. }));
}

#[test]
fn air_lower_lowers_tensor_addition_glyph() {
    let air = lower(
        r#"
@ radix lane "air"
functio combine(tf32[2, 2] x, tf32[2, 2] y) → tf32[2, 2] {
    redde x + y
}
"#,
    );

    let binding = air.functions[0]
        .body
        .bindings
        .last()
        .expect("tensor op binding");
    let AirExpr::TensorOp { op, args } = &binding.expr else {
        panic!("expected tensor op, got {:?}", binding.expr);
    };
    assert_eq!(*op, AirTensorOp::Add);
    assert_eq!(args.len(), 2, "addita keeps exactly two operands");
    assert_eq!(air.functions[0].body.result, Some(binding.value));
}

#[test]
fn air_lower_expands_silu_into_existing_tensor_ops() {
    let air = lower(
        r#"
@ radix lane "air"
functio silu_op(tf32[2, 2] x) → tf32[2, 2] {
    redde x.silu()
}
"#,
    );

    let bindings = &air.functions[0].body.bindings;
    assert_eq!(bindings.len(), 5, "silu composition should bind neg, exp, one, add, div");
    assert!(matches!(bindings[0].expr, AirExpr::TensorOp { op: AirTensorOp::Neg, .. }));
    assert!(matches!(bindings[1].expr, AirExpr::TensorOp { op: AirTensorOp::Exp, .. }));
    assert!(matches!(bindings[2].expr, AirExpr::Literal(AirLiteral::Float(value)) if value == 1.0));
    assert!(matches!(bindings[3].expr, AirExpr::TensorOp { op: AirTensorOp::Add, .. }));
    assert!(matches!(bindings[4].expr, AirExpr::TensorOp { op: AirTensorOp::Div, .. }));
    assert_eq!(air.functions[0].body.result, Some(bindings[4].value));
}

/// Tensor infix `+` is the live addita path: same AIR node as `x.addita(y)`.
#[test]
fn air_lower_lowers_tensor_infix_plus_to_tensor_add() {
    let air = lower(
        r#"
@ radix lane "air"
functio combine(tf32[2, 2] x, tf32[2, 2] y) → tf32[2, 2] {
    redde x + y
}
"#,
    );

    let binding = air.functions[0]
        .body
        .bindings
        .last()
        .expect("tensor op binding");
    let AirExpr::TensorOp { op, args } = &binding.expr else {
        panic!("expected tensor op for infix +, got {:?}", binding.expr);
    };
    assert_eq!(*op, AirTensorOp::Add);
    assert_eq!(args.len(), 2, "tensor + keeps exactly two operands");
    assert_eq!(air.functions[0].body.result, Some(binding.value));
}

/// Tensor infix `-` is the live subtrahe path: same AIR node as `x.subtrahe(y)`.
#[test]
fn air_lower_lowers_tensor_infix_minus_to_tensor_sub() {
    let air = lower(
        r#"
@ radix lane "air"
functio combine(tf32[2, 2] x, tf32[2, 2] y) → tf32[2, 2] {
    redde x - y
}
"#,
    );

    let binding = air.functions[0]
        .body
        .bindings
        .last()
        .expect("tensor op binding");
    let AirExpr::TensorOp { op, args } = &binding.expr else {
        panic!("expected tensor op for infix -, got {:?}", binding.expr);
    };
    assert_eq!(*op, AirTensorOp::Sub);
    assert_eq!(args.len(), 2, "tensor - keeps exactly two operands");
    assert_eq!(air.functions[0].body.result, Some(binding.value));
}

/// Tensor infix `⊙` is the live multiplica path: same AIR node as `x.multiplica(y)`.
#[test]
fn air_lower_lowers_tensor_infix_hadamard_to_tensor_mul() {
    let air = lower(
        r#"
@ radix lane "air"
functio combine(tf32[2, 2] x, tf32[2, 2] y) → tf32[2, 2] {
    redde x ⊙ y
}
"#,
    );

    let binding = air.functions[0]
        .body
        .bindings
        .last()
        .expect("tensor op binding");
    let AirExpr::TensorOp { op, args } = &binding.expr else {
        panic!("expected tensor op for infix ⊙, got {:?}", binding.expr);
    };
    assert_eq!(*op, AirTensorOp::Mul);
    assert_eq!(args.len(), 2, "tensor ⊙ keeps exactly two operands");
    assert_eq!(air.functions[0].body.result, Some(binding.value));
}

/// Tensor infix `⋅` is the live matmul path: same AIR node as `x.matmul(y)`.
#[test]
fn air_lower_lowers_tensor_infix_dot_to_tensor_matmul() {
    let air = lower(
        r#"
@ radix lane "air"
functio combine(tf32[2, 2] x, tf32[2, 2] y) → tf32[2, 2] {
    redde x ⋅ y
}
"#,
    );

    let binding = air.functions[0]
        .body
        .bindings
        .last()
        .expect("tensor op binding");
    let AirExpr::TensorOp { op, args } = &binding.expr else {
        panic!("expected tensor op for infix ⋅, got {:?}", binding.expr);
    };
    assert_eq!(*op, AirTensorOp::MatMul);
    assert_eq!(args.len(), 2, "tensor ⋅ keeps exactly two operands");
    assert_eq!(air.functions[0].body.result, Some(binding.value));
}

/// Scalar-first broadcast `a + x`: `+` commutes, so the AIR node carries the
/// tensor operand first — the operand order the AIR→MIR bridge forwards to
/// the tensor collection ops and their device spellings.
#[test]
fn air_lower_lowers_scalar_first_plus_with_tensor_operand_first() {
    let air = lower(
        r#"
@ radix lane "air"
functio combine(f32 a, tf32[2, 2] x) → tf32[2, 2] {
    redde a + x
}
"#,
    );

    let binding = air.functions[0]
        .body
        .bindings
        .last()
        .expect("tensor op binding");
    let AirExpr::TensorOp { op, args } = &binding.expr else {
        panic!("expected tensor op for scalar-first +, got {:?}", binding.expr);
    };
    assert_eq!(*op, AirTensorOp::Add);
    let (tensor_param, scalar_param) = (&air.functions[0].params[1], &air.functions[0].params[0]);
    assert_eq!(args[0], tensor_param.value, "the tensor operand leads the AIR node");
    assert_eq!(args[1], scalar_param.value, "the scalar peer trails");
    assert_eq!(air.functions[0].body.result, Some(binding.value));
}

/// Scalar-first broadcast `a * x`: `*` commutes, so the AIR node carries the
/// tensor operand first like the scalar-first `+` spelling.
#[test]
fn air_lower_lowers_scalar_first_mul_with_tensor_operand_first() {
    let air = lower(
        r#"
@ radix lane "air"
functio combine(f32 a, tf32[2, 2] x) → tf32[2, 2] {
    redde a * x
}
"#,
    );

    let binding = air.functions[0]
        .body
        .bindings
        .last()
        .expect("tensor op binding");
    let AirExpr::TensorOp { op, args } = &binding.expr else {
        panic!("expected tensor op for scalar-first *, got {:?}", binding.expr);
    };
    assert_eq!(*op, AirTensorOp::Mul);
    let (tensor_param, scalar_param) = (&air.functions[0].params[1], &air.functions[0].params[0]);
    assert_eq!(args[0], tensor_param.value, "the tensor operand leads the AIR node");
    assert_eq!(args[1], scalar_param.value, "the scalar peer trails");
    assert_eq!(air.functions[0].body.result, Some(binding.value));
}

/// Scalar-first broadcast `a - x`: `-` does not commute and the AIR
/// tensor-op family carries the tensor operand first, so the spelling
/// refuses by name instead of emitting a swapped (wrong-valued) node.
#[test]
fn air_lower_refuses_scalar_first_minus_by_name() {
    let errors = lower_result(
        r#"
@ radix lane "air"
functio combine(f32 a, tf32[2, 2] x) → tf32[2, 2] {
    redde a - x
}
"#,
    )
    .expect_err("scalar-first `-` must refuse by name");

    assert!(
        errors
            .iter()
            .any(|error| error.issue == "unsupported_air_lowering_scalar_first_subtraction"),
        "expected the named scalar-first subtraction refusal, got {errors:?}"
    );
}

/// Scalar-first broadcast `a / x`: `/` does not commute and the AIR
/// tensor-op family carries the tensor operand first, so the spelling
/// refuses by name instead of emitting a swapped (wrong-valued) node.
#[test]
fn air_lower_refuses_scalar_first_split_by_name() {
    let errors = lower_result(
        r#"
@ radix lane "air"
functio combine(f32 a, tf32[2, 2] x) → tf32[2, 2] {
    redde a / x
}
"#,
    )
    .expect_err("scalar-first `/` must refuse by name");

    assert!(
        errors
            .iter()
            .any(|error| error.issue == "unsupported_air_lowering_scalar_first_division"),
        "expected the named scalar-first division refusal, got {errors:?}"
    );
}

/// Tensor-first `-` and `/` keep the source order (no swap): the tensor
/// operand already leads, and the named scalar-first refusal must not fire
/// for the tensor-first spellings the AIR node can carry.
#[test]
fn air_lower_keeps_tensor_first_minus_and_split_in_source_order() {
    let air = lower(
        r#"
@ radix lane "air"
functio combine(tf32[2, 2] x, f32 a) → tf32[2, 2] {
    sit tf32[2, 2] minus ← x - a
    redde minus / a
}
"#,
    );

    let mut tensor_ops = air.functions[0]
        .body
        .bindings
        .iter()
        .filter_map(|binding| match &binding.expr {
            AirExpr::TensorOp { op, args } => Some((binding.value, *op, args.clone())),
            _ => None,
        });
    let (sub_value, sub_op, sub_args) = tensor_ops.next().expect("tensor sub binding");
    assert_eq!(sub_op, AirTensorOp::Sub);
    assert_eq!(sub_args[0], air.functions[0].params[0].value, "the tensor operand stays first");
    assert_eq!(sub_args[1], air.functions[0].params[1].value);
    let (div_value, div_op, div_args) = tensor_ops.next().expect("tensor div binding");
    assert_eq!(div_op, AirTensorOp::Div);
    assert_eq!(div_args[0], sub_value, "div consumes the sub result (tensor first)");
    assert_eq!(div_args[1], air.functions[0].params[1].value);
    assert_eq!(air.functions[0].body.result, Some(div_value));
}

/// S6-C2: `x.addita_bias(b)` with the admitted `[B,D]` + `[D]` rank-extension
/// pair lowers to the target-neutral `Add` node with both operands.
#[test]
fn air_lower_admits_added_bias_rank_extension_pair() {
    let air = lower(
        r#"
@ radix lane "air"
functio bias(tf32[2, 8] x, tf32[8] b) → tf32[2, 8] {
    redde x.addita_bias(b)
}
"#,
    );

    let binding = air.functions[0]
        .body
        .bindings
        .last()
        .expect("tensor op binding");
    let AirExpr::TensorOp { op, args } = &binding.expr else {
        panic!("expected tensor op, got {:?}", binding.expr);
    };
    assert_eq!(*op, AirTensorOp::Add, "addita_bias lowers to AIR Add");
    assert_eq!(args.len(), 2, "addita_bias keeps exactly two operands");
    assert_eq!(air.functions[0].body.result, Some(binding.value));
}

/// S6-C2: a same-shape pair is NOT a rank extension — `addita_bias` fails
/// closed with the typed contract diagnostic.
#[test]
fn air_lower_rejects_added_bias_same_shape_pair() {
    let result = lower_result(
        r#"
@ radix lane "air"
functio not_bias(tf32[2, 8] x, tf32[2, 8] b) → tf32[2, 8] {
    redde x.addita_bias(b)
}
"#,
    );

    let errors = result.expect_err("same-shape addita_bias must fail closed");
    assert_eq!(errors.len(), 1, "one typed diagnostic: {errors:?}");
    assert!(
        errors[0].issue.contains("invalid_addita_bias_contract"),
        "typed issue expected, got {:?}",
        errors[0].issue
    );
    assert!(
        errors[0].issue.contains("rank"),
        "diagnostic names the rank rule: {}",
        errors[0].issue
    );
}

/// S6-C2: a bias whose dims are not the receiver's trailing dims fails closed.
#[test]
fn air_lower_rejects_added_bias_wrong_trailing_dims() {
    let result = lower_result(
        r#"
@ radix lane "air"
functio wrong_bias(tf32[2, 8] x, tf32[4] b) → tf32[2, 8] {
    redde x.addita_bias(b)
}
"#,
    );

    let errors = result.expect_err("wrong-trailing-dims addita_bias must fail closed");
    assert_eq!(errors.len(), 1, "one typed diagnostic: {errors:?}");
    assert!(
        errors[0].issue.contains("trailing"),
        "diagnostic names the trailing rule: {}",
        errors[0].issue
    );
}

/// Tensor `+` requires exact shapes: a rank-extension pair is rejected at
/// the semantic boundary, before AIR lowering (use explicit expansion).
#[test]
fn air_lane_rejects_tensor_plus_rank_extension_pair_before_lowering() {
    let la_pack = crate::locale::latin_locale_pack();
    let lex = crate::lexer::lex_with_locale_pack(
        r#"
@ radix lane "air"
functio sneaky_bias(tf32[2, 8] x, tf32[8] b) → tf32[2, 8] {
    redde x + b
}
"#,
        &la_pack,
    );
    let mut parse = crate::parser::parse(lex);
    let program = parse.program.expect("parse");
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(la_pack.clone());
    let result = semantic::analyze(&program, &config, &mut parse.interner);

    assert!(!result.success(), "rank-extension tensor + must fail before AIR");
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|error| error.is_error())
        .collect();
    // The shape rejection also invalidates the binary expression and return.
    // Pin the semantic diagnostics rather than the old single AIR-method error.
    let ids: Vec<_> = errors.iter().map(|error| error.diagnostic_id).collect();
    assert_eq!(
        ids,
        [
            Some(DiagnosticId::IncompatibleTensorIndex),
            Some(DiagnosticId::ExpressionTypeMismatch),
            Some(DiagnosticId::ReturnTypeMismatch),
        ],
        "rank extension must fail with the exact semantic shape diagnostics: {errors:?}"
    );
}

#[test]
fn air_lower_scalar_numeric_twin_is_its_operator() {
    // ss1: `x.addita(y)` on a scalar is exactly `x + y`.
    let program = lower_result(
        r#"
@ radix lane "air"
functio combine(fractus x, fractus y) → fractus {
    redde x.addita(y)
}
"#,
    )
    .expect("scalar numeric twin lowers as its operator");
    assert!(
        format!("{program:?}").contains("Binary { op: Add"),
        "expected a binary add, got {program:?}"
    );
}

#[test]
fn air_lower_rejects_tensor_method_on_scalar_receiver() {
    let errors = lower_result(
        r#"
@ radix lane "air"
functio combine(fractus x) → fractus {
    redde x.gelu()
}
"#,
    )
    .expect_err("scalar receiver must not lower to tensor AIR");

    assert!(
        errors
            .iter()
            .any(|error| error.issue == "unsupported_air_lowering_tensor_air_method_receiver_is_not_a_tensor"),
        "expected tensor receiver lowering error, got {errors:?}"
    );
}

// ── LayerNorm explicit-contract construction (D-PRP-020 U1) ────────────

/// Find the LayerNorm tensor-op binding in a lowered AIR function body.
fn layernorm_binding(air: &crate::air::AirProgram) -> (AirTensorOp, Vec<AirValueId>) {
    let binding = air.functions[0]
        .body
        .bindings
        .last()
        .expect("layernorm binding");
    let AirExpr::TensorOp { op, args } = &binding.expr else {
        panic!("expected tensor op, got {:?}", binding.expr);
    };
    assert!(matches!(op, AirTensorOp::LayerNorm { .. }), "expected LayerNorm, got {op:?}");
    (*op, args.clone())
}

#[test]
fn air_lower_layernorm_no_affine_finalizes_explicit_contract() {
    let air = lower(
        r#"
@ radix lane "air"
functio norm(tf32[2, 3] x) → tf32[2, 3] {
    redde x.layer_norm(axis 0, 1e-5)
}
"#,
    );

    let (op, args) = layernorm_binding(&air);
    let AirTensorOp::LayerNorm { axis, epsilon_bits, has_gamma, has_beta } = op else {
        unreachable!()
    };
    assert_eq!(axis, 0);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "test epsilon literal matches f32 epsilon storage"
    )]
    let expected_epsilon_bits = 1e-5_f64.to_bits();
    assert_eq!(epsilon_bits, expected_epsilon_bits);
    assert!(!has_gamma);
    assert!(!has_beta);
    assert_eq!(args, vec![air.functions[0].params[0].value], "canonical args are [x]");
}

#[test]
fn air_lower_layernorm_gamma_only_finalizes_contract_and_args() {
    let air = lower(
        r#"
@ radix lane "air"
functio norm(tf32[2, 3] x, tf32[3] gamma) → tf32[2, 3] {
    redde x.layer_norm(axis 1, 1e-5, gamma)
}
"#,
    );

    let (op, args) = layernorm_binding(&air);
    let AirTensorOp::LayerNorm { axis, has_gamma, has_beta, .. } = op else {
        unreachable!()
    };
    assert_eq!(axis, 1);
    assert!(has_gamma);
    assert!(!has_beta);
    assert_eq!(
        args,
        vec![air.functions[0].params[0].value, air.functions[0].params[1].value],
        "canonical args are [x, gamma]"
    );
}

#[test]
fn air_lower_layernorm_both_affine_finalizes_contract_and_args() {
    let air = lower(
        r#"
@ radix lane "air"
functio norm(tf32[2, 3] x, tf32[3] gamma, tf32[3] beta) → tf32[2, 3] {
    redde x.layer_norm(axis 1, 1e-5, gamma, beta)
}
"#,
    );

    let (op, args) = layernorm_binding(&air);
    let AirTensorOp::LayerNorm { axis, has_gamma, has_beta, .. } = op else {
        unreachable!()
    };
    assert_eq!(axis, 1);
    assert!(has_gamma);
    assert!(has_beta);
    assert_eq!(
        args,
        vec![
            air.functions[0].params[0].value,
            air.functions[0].params[1].value,
            air.functions[0].params[2].value,
        ],
        "canonical args are [x, gamma, beta]"
    );
}

#[test]
fn air_lower_layernorm_uses_call_site_axis_and_epsilon_not_seed() {
    let air = lower(
        r#"
@ radix lane "air"
functio norm(tf32[2, 3] x, tf32[3] gamma, tf32[3] beta) → tf32[2, 3] {
    redde x.layer_norm(axis 1, 1e-4, gamma, beta)
}
"#,
    );

    let (op, _) = layernorm_binding(&air);
    let AirTensorOp::LayerNorm { axis, epsilon_bits, .. } = op else {
        unreachable!()
    };
    assert_eq!(axis, 1, "axis must come from the call site, not the 0 seed");
    #[expect(
        clippy::cast_possible_truncation,
        reason = "test epsilon literal matches f32 epsilon storage"
    )]
    let expected_epsilon_bits = 1e-4_f64.to_bits();
    assert_eq!(
        epsilon_bits, expected_epsilon_bits,
        "epsilon must come from the call site, not the 1e-5 seed"
    );
}

#[test]
fn air_lower_layernorm_rejects_non_literal_axis_fail_closed() {
    let errors = lower_result(
        r#"
@ radix lane "air"
functio norm(tf32[2, 3] x, signatus axis) → tf32[2, 3] {
    redde x.layer_norm(axis axis, 1e-5)
}
"#,
    )
    .expect_err("non-literal axis must fail closed");

    assert!(
        errors
            .iter()
            .any(|error| error.issue.starts_with("invalid_laminatio_contract")),
        "expected fail-closed laminatio contract error, got {errors:?}"
    );
}

#[test]
fn air_lower_layernorm_rejects_non_literal_epsilon_fail_closed() {
    let errors = lower_result(
        r#"
@ radix lane "air"
functio norm(tf32[2, 3] x, fractus epsilon) → tf32[2, 3] {
    redde x.layer_norm(axis 0, epsilon)
}
"#,
    )
    .expect_err("non-literal epsilon must fail closed");

    assert!(
        errors
            .iter()
            .any(|error| error.issue.starts_with("invalid_laminatio_contract")),
        "expected fail-closed laminatio contract error, got {errors:?}"
    );
}

// ── CCI-1: the three common-case intrinsics lower with typed diagnostics ─

/// CCI-1: the admitted `[B,D]` + axis 1 + `[D]` gamma pair lowers to
/// `RmsNorm` with the canonical AIR args `[x, gamma]` (axis/epsilon carried
/// in the node payload).
#[test]
fn air_lower_admits_rms_norm_affine_contract() {
    let air = lower(
        r#"
@ radix lane "air"
functio norm(tf32[2, 8] x, tf32[8] gamma) → tf32[2, 8] {
    redde x.rms_norm(axis 1, 1e-5, gamma)
}
"#,
    );

    let binding = air.functions[0]
        .body
        .bindings
        .last()
        .expect("rms_norm binding");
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
}

/// CCI-1: bad axis fails closed with the typed rms_norm diagnostic.
#[test]
fn air_lower_rejects_rms_norm_bad_axis() {
    let errors = lower_result(
        r#"
@ radix lane "air"
functio norm(tf32[2, 8] x, tf32[8] gamma) → tf32[2, 8] {
    redde x.rms_norm(axis 2, 1e-5, gamma)
}
"#,
    )
    .expect_err("bad axis must fail closed");

    assert!(
        errors.iter().any(|error| {
            error.issue.starts_with("invalid_rms_norm_contract") && error.issue.contains("out_of_range")
        }),
        "expected typed rms_norm axis diagnostic, got {errors:?}"
    );
}

/// CCI-1: wrong gamma width fails closed with the typed rms_norm diagnostic.
#[test]
fn air_lower_rejects_rms_norm_wrong_gamma_width() {
    let errors = lower_result(
        r#"
@ radix lane "air"
functio norm(tf32[2, 8] x, tf32[3] gamma) → tf32[2, 8] {
    redde x.rms_norm(axis 1, 1e-5, gamma)
}
"#,
    )
    .expect_err("wrong gamma width must fail closed");

    assert!(
        errors
            .iter()
            .any(|error| { error.issue.starts_with("invalid_rms_norm_contract") && error.issue.contains("width") }),
        "expected typed rms_norm gamma-width diagnostic, got {errors:?}"
    );
}

/// CCI-1: the admitted `rope_norm<dim>(pos)` call lowers to `Rope` with the
/// consts carried in the node payload.
#[test]
fn air_lower_admits_rope_norm_contract() {
    let air = lower(
        r#"
@ radix lane "air"
functio rotate(tf32[2, 8] x, tf32[2, 4, 3] table) → tf32[2, 8] {
    redde x.rope<magnitudo 8>(5, table)
}
"#,
    );

    let binding = air.functions[0].body.bindings.last().expect("rope binding");
    let AirExpr::TensorOp { op, args } = &binding.expr else {
        panic!("expected tensor op, got {:?}", binding.expr);
    };
    let AirTensorOp::Rope { pos, dim } = *op else {
        panic!("expected Rope, got {op:?}");
    };
    assert_eq!(pos, 5);
    assert_eq!(dim, 8);
    assert_eq!(args.len(), 2, "canonical AIR args [x, table]");
}

#[test]
fn air_lower_rejects_signed_size_spelling() {
    let mut interner = crate::lexer::Interner::new();
    let signed = interner.intern_raw("magnitudo +16");
    let natural = interner.intern_raw("magnitudo 16");
    let mut types = crate::semantic::TypeTable::new();
    let signed_type = types.intern(crate::semantic::Type::Param(signed));
    let natural_type = types.intern(crate::semantic::Type::Param(natural));

    assert_eq!(concrete_generic_integer(signed_type, &types, &interner), None);
    assert_eq!(concrete_generic_integer(natural_type, &types, &interner), Some(16));
}

#[test]
fn air_lower_specializes_generic_rope_dimension_before_construction() {
    let air = lower(
        r#"
@ radix lane "air"
functio generic_rope<magnitudo D>(tf32[2, D] x, tf32[2, 4, 3] table) → tf32[2, D] {
    redde x.rope<magnitudo D>(0, table)
}

incipit {
    sit tf32[2, 8] x ← vacua
    sit tf32[2, 4, 3] table ← vacua
    sit tf32[2, 8] y ← generic_rope(x, table)
}
"#,
    );

    assert_eq!(air.functions.len(), 1, "the generic template is not executable AIR");
    let binding = air.functions[0].body.bindings.last().expect("rope binding");
    let AirExpr::TensorOp { op, args } = &binding.expr else {
        panic!("expected tensor op, got {:?}", binding.expr);
    };
    assert!(matches!(op, AirTensorOp::Rope { pos: 0, dim: 8 }));
    assert_eq!(args.len(), 2, "the concrete AIR instance keeps [receiver, table]");
}

/// CCI-1: odd `dim` fails closed with the typed rope_norm diagnostic.
#[test]
fn air_lower_rejects_rope_norm_odd_dim() {
    let errors = lower_result(
        r#"
@ radix lane "air"
functio rotate(tf32[2, 8] x, tf32[2, 4, 3] table) → tf32[2, 8] {
    redde x.rope<magnitudo 3>(5, table)
}
"#,
    )
    .expect_err("odd dim must fail closed");

    assert!(
        errors
            .iter()
            .any(|error| { error.issue.starts_with("invalid_rope_norm_contract") && error.issue.contains("even") }),
        "expected typed rope_norm parity diagnostic, got {errors:?}"
    );
}

/// CCI-1: overlarge `dim` (> last-axis extent) fails closed with the typed
/// rope_norm diagnostic.
#[test]
fn air_lower_rejects_rope_norm_overlarge_dim() {
    let errors = lower_result(
        r#"
@ radix lane "air"
functio rotate(tf32[2, 8] x, tf32[2, 4, 3] table) → tf32[2, 8] {
    redde x.rope<magnitudo 10>(5, table)
}
"#,
    )
    .expect_err("overlarge dim must fail closed");

    assert!(
        errors
            .iter()
            .any(|error| { error.issue.starts_with("invalid_rope_norm_contract") && error.issue.contains("exceeds") }),
        "expected typed rope_norm extent diagnostic, got {errors:?}"
    );
}

// K7c: source `gather(ids)` takes a runtime `tensor<u32, [n]>`. The AIR lane
// admits it by type and rank (see `air_lower_admits_gather_runtime_tensor_ids`
// and `air_lower_rejects_gather_non_u32_runtime_ids`), so there is no literal
// id to range-check here; the literal range / negative / empty id contract
// stays covered at the validator
// (`gather_contract_validates_ids_against_the_first_axis_extent` in
// `radix-air-nodes`), and the runtime (the runner bounds every id against the
// table rows) owns the runtime range check.

// ── ATH-2: locally-resolved handlers as If/Match dataflow ──────────────

/// Find the binding that defines `value`, searching nested arm/block scopes.
fn binding_for(air: &crate::air::AirProgram, value: crate::air::AirValueId) -> &crate::air::AirBinding {
    fn find(block: &crate::air::AirBlock, value: crate::air::AirValueId) -> Option<&crate::air::AirBinding> {
        block
            .bindings
            .iter()
            .find(|b| b.value == value)
            .or_else(|| {
                block.bindings.iter().find_map(|b| match &b.expr {
                    AirExpr::Block(inner) => find(inner, value),
                    AirExpr::If { then_block, else_block, .. } => {
                        find(then_block, value).or_else(|| else_block.as_ref().and_then(|e| find(e, value)))
                    }
                    AirExpr::Match { arms, .. } => arms.iter().find_map(|arm| find(&arm.body, value)),
                    _ => None,
                })
            })
    }
    find(&air.functions[0].body, value).expect("binding for value")
}

/// Follow Block wrappers down to the binding that carries the final value.
fn drill_value(air: &crate::air::AirProgram, value: crate::air::AirValueId) -> &crate::air::AirBinding {
    let mut binding = binding_for(air, value);
    while let AirExpr::Block(inner) = &binding.expr {
        let Some(next) = inner.result else { break };
        binding = binding_for(air, next);
    }
    binding
}

#[test]
fn air_lower_per_arm_if_catch_lowers_recovery_to_if_arm() {
    let air = lower(
        r#"
@ radix lane "air"
functio pick(bivalens bad) → signatus {
    si bad { iace "x" } cape err { redde 0 } secus { redde 2 }
}
"#,
    );

    let binding = drill_value(&air, air.functions[0].body.result.expect("function result"));
    let AirExpr::If { cond, then_block, else_block } = &binding.expr else {
        panic!("expected If for per-arm cape, got {:?}", binding.expr);
    };
    assert_eq!(*cond, air.functions[0].params[0].value, "condition is the si guard");
    // The throwing then arm IS the recovery arm: its value comes from the
    // catch body (0), carried by a Block node over the catch bindings.
    let then_value = then_block.result.expect("recovered then-arm value");
    let recovery = drill_value(&air, then_value);
    assert!(
        matches!(recovery.expr, AirExpr::Literal(crate::air::AirLiteral::Int(0))),
        "recovery arm carries the catch value: {:?}",
        recovery.expr
    );
    let else_value = else_block
        .as_ref()
        .expect("else arm")
        .result
        .expect("else value");
    let kept = drill_value(&air, else_value);
    assert!(
        matches!(kept.expr, AirExpr::Literal(crate::air::AirLiteral::Int(2))),
        "non-throwing arm keeps its own value: {:?}",
        kept.expr
    );
}

#[test]
fn air_lower_do_catch_floats_guarded_throw_into_if() {
    let air = lower(
        r#"
@ radix lane "air"
functio guarded(bivalens bad) → signatus {
    fac {
        si bad { iace "x" }
        redde 1
    } cape err { redde 0 }
}
"#,
    );

    let binding = drill_value(&air, air.functions[0].body.result.expect("function result"));
    let AirExpr::If { cond, then_block, else_block } = &binding.expr else {
        panic!("expected floated If, got {:?}", binding.expr);
    };
    assert_eq!(*cond, air.functions[0].params[0].value, "guard becomes the branch condition");
    // Taken (throwing) side selects the recovery; the fall-through side
    // continues into the rest of the handled block (redde 1).
    let then_value = then_block.result.expect("recovery value");
    let recovery = drill_value(&air, then_value);
    assert!(
        matches!(recovery.expr, AirExpr::Literal(crate::air::AirLiteral::Int(0))),
        "recovery arm carries the catch value: {:?}",
        recovery.expr
    );
    let continuation = else_block
        .as_ref()
        .expect("continuation arm")
        .result
        .expect("continuation value");
    let kept = drill_value(&air, continuation);
    assert!(
        matches!(kept.expr, AirExpr::Literal(crate::air::AirLiteral::Int(1))),
        "continuation keeps the rest of the block: {:?}",
        kept.expr
    );
}

#[test]
fn air_lower_switch_catch_lowers_throwing_arm_to_recovery_arm() {
    let air = lower(
        r#"
@ radix lane "air"
functio choose(bivalens bad) → signatus {
    elige bad {
        casu verum { iace "x" }
        ceterum { redde 2 }
    } cape err { redde 0 }
}
"#,
    );

    let binding = drill_value(&air, air.functions[0].body.result.expect("function result"));
    let AirExpr::Match { arms, .. } = &binding.expr else {
        panic!("expected Match for elige cape, got {:?}", binding.expr);
    };
    assert_eq!(arms.len(), 2);
    let recovered_value = arms[0].body.result.expect("recovered arm value");
    let recovered = drill_value(&air, recovered_value);
    assert!(
        matches!(recovered.expr, AirExpr::Literal(crate::air::AirLiteral::Int(0))),
        "throwing casu arm becomes the recovery arm: {:?}",
        recovered.expr
    );
    let kept_value = arms[1].body.result.expect("kept arm value");
    let kept = drill_value(&air, kept_value);
    assert!(
        matches!(kept.expr, AirExpr::Literal(crate::air::AirLiteral::Int(2))),
        "non-throwing arm keeps its own value: {:?}",
        kept.expr
    );
}

#[test]
fn air_lower_catch_binding_resolves_to_thrown_payload() {
    let air = lower(
        r#"
@ radix lane "air"
functio named(bivalens bad) → signatus {
    si bad { iace "x" } cape err {
        si err ≡ "x" { redde 0 } secus { redde 3 }
    } secus { redde 2 }
}
"#,
    );

    // The catch body names `err`; the payload binding must resolve through
    // to the thrown literal, so the catch lowers to real If/Binary dataflow
    // instead of a path-scope error.
    let has_if = air.functions[0]
        .body
        .bindings
        .iter()
        .any(|binding| matches!(binding.expr, AirExpr::If { .. }));
    let recovery_forks_binary = air.functions[0]
        .body
        .bindings
        .iter()
        .any(|binding| matches!(binding.expr, AirExpr::Binary { .. }));
    assert!(has_if, "recovery si lowers to If dataflow");
    assert!(
        recovery_forks_binary || arms_carry_binary(&air),
        "the catch's `err` comparison lowers to a Binary over the payload binding"
    );
}

/// Does any nested If/Match/Block arm of the function body carry a Binary?
fn arms_carry_binary(air: &crate::air::AirProgram) -> bool {
    fn block_carries(block: &crate::air::AirBlock) -> bool {
        block
            .bindings
            .iter()
            .any(|b| matches!(b.expr, AirExpr::Binary { .. }))
            || block.result.is_some_and(|value| {
                block
                    .bindings
                    .iter()
                    .any(|b| b.value == value && carries(&b.expr))
            })
    }
    fn carries(expr: &AirExpr) -> bool {
        match expr {
            AirExpr::Binary { .. } => true,
            AirExpr::Block(block) => block_carries(block),
            AirExpr::If { then_block, else_block, .. } => {
                block_carries(then_block) || else_block.as_ref().is_some_and(|b| block_carries(b))
            }
            AirExpr::Match { arms, .. } => arms.iter().any(|arm| block_carries(&arm.body)),
            _ => false,
        }
    }
    air.functions[0]
        .body
        .bindings
        .iter()
        .any(|b| carries(&b.expr))
}

#[test]
fn air_lower_throw_free_handler_elides_dead_catch() {
    let air = lower(
        r#"
@ radix lane "air"
functio dead(bivalens bad) → signatus {
    fac {
        redde 1
    } cape err { redde 0 }
}
"#,
    );

    // Nothing can throw: the catch is statically unreachable and elides; the
    // body keeps its own value with no recovery fork.
    let value = air.functions[0].body.result.expect("function result");
    let kept = drill_value(&air, value);
    assert!(
        matches!(kept.expr, AirExpr::Literal(crate::air::AirLiteral::Int(1))),
        "throw-free handler keeps the body value: {:?}",
        kept.expr
    );
}

/// ATH-2 node-kind inventory pin: exhaustive matches over `AirExpr` and
/// `AirPattern` fail to compile if a variant is added without updating this
/// inventory, which is enforced at compile time rather than by convention.
#[test]
fn ath2_air_node_kind_inventory_unchanged() {
    fn expr_kind(expr: &AirExpr) -> &'static str {
        match expr {
            AirExpr::Copy(_) => "copy",
            AirExpr::Literal(_) => "literal",
            AirExpr::Unit => "unit",
            AirExpr::Unary { .. } => "unary",
            AirExpr::Binary { .. } => "binary",
            AirExpr::Field { .. } => "field",
            AirExpr::Index { .. } => "index",
            AirExpr::Range { .. } => "range",
            AirExpr::Array(_) => "array",
            AirExpr::Struct { .. } => "struct",
            AirExpr::Record { .. } => "record",
            AirExpr::Tuple(_) => "tuple",
            AirExpr::Block(_) => "block",
            AirExpr::If { .. } => "if",
            AirExpr::Match { .. } => "match",
            AirExpr::Call { .. } => "call",
            AirExpr::TensorOp { .. } => "tensor_op",
            AirExpr::ShapeSize { .. } => "shape_size",
            AirExpr::ScaledContraction { .. } => "scaled_contraction",
            AirExpr::RoutedContraction { .. } => "routed_contraction",
            AirExpr::Materialize { .. } => "materialize",
        }
    }
    fn pattern_kind(pattern: &crate::air::AirPattern) -> &'static str {
        match pattern {
            crate::air::AirPattern::Wildcard => "wildcard",
            crate::air::AirPattern::Binding(..) => "binding",
            crate::air::AirPattern::Alias(..) => "alias",
            crate::air::AirPattern::Variant(..) => "variant",
            crate::air::AirPattern::Literal(_) => "literal",
        }
    }
    assert_eq!(expr_kind(&AirExpr::Unit), "unit");
    assert_eq!(expr_kind(&AirExpr::Record { fields: Vec::new() }), "record");
    assert_eq!(pattern_kind(&crate::air::AirPattern::Wildcard), "wildcard");
}

/// CCI-1 / K7c: a runtime id tensor is admitted on the AIR lane — the
/// contract is proven by type and rank (`Gather` keeps its canonical
/// `[table, ids]` operands, and the runtime owns the id range check).
#[test]
fn air_lower_admits_gather_runtime_tensor_ids() {
    let air = lower(
        r#"
@ radix lane "air"
functio select(tf32[4, 3] table, tensor<u32, [4]> ids) → tf32[4, 3] {
    redde table.gather(ids)
}
"#,
    );

    let function = &air.functions[0];
    let ids_param = function.params[1].value;
    let gathered = function
        .body
        .bindings
        .iter()
        .find_map(|binding| match &binding.expr {
            AirExpr::TensorOp { op: AirTensorOp::Gather, args } => Some(args),
            _ => None,
        })
        .expect("runtime tensor ids must lower to a Gather node");
    assert_eq!(gathered.len(), 2, "canonical [table, ids] operands");
    assert_eq!(gathered[1], ids_param, "the ids operand stays the runtime parameter");
}

/// The runtime ids branch is type-proven, not value-proven: a non-u32 ids
/// tensor still fails closed at construction.
#[test]
fn air_lower_rejects_gather_non_u32_runtime_ids() {
    let errors = lower_result(
        r#"
@ radix lane "air"
functio select(tf32[4, 3] table, tensor<fractus, [4]> ids) → tf32[4, 3] {
    redde table.gather(ids)
}
"#,
    )
    .expect_err("a non-u32 runtime ids operand must fail closed");

    assert!(
        errors
            .iter()
            .any(|error| error.issue.starts_with("invalid_gather_contract")),
        "expected typed gather contract diagnostic, got {errors:?}"
    );
}

// ── First-reduction reverse-AD posture (AFM-4) ────────────────────────

#[test]
fn air_lower_declines_first_reduction_fail_closed_forward_only() {
    // Forward-only v1 (CCI-1 precedent, air-first-match OQ1): the `prima`
    // reduction admits on the AIR lane for FORWARD execution (the MIR
    // dataflow lowering), but the device/∇ path fails closed here — it never
    // becomes an AIR tensor op, so reverse AD can never silently admit it. A
    // proven companion is the upgrade path.
    let errors = lower_result(
        r#"
@ radix lane "air"
functio pick(tf32[2, 2] x) → fractus ∪ nihil {
    redde reducta via prima ex x apud [i, j] sit v { redde v ≻ 0.0 }
}
"#,
    )
    .expect_err("first reduction must fail closed on the HIR→AIR path");
    assert!(
        errors
            .iter()
            .any(|error| error.issue.starts_with("unsupported_air_lowering")),
        "expected a deterministic fail-closed lowering decline, got {errors:?}"
    );
}

#[test]
fn air_lower_refuses_grouped_arg_extremum_fail_closed() {
    let errors = lower_result(
        r#"
@ radix lane "air"
functio pick_group(tensor<signatus, [3]> values, tensor<signatus, [3]> keys) → tensor<signatus ∪ nihil, [2]> {
    redde reducta via argmaxima ex values apud [i] pro [keys[i]]
}
"#,
    )
    .expect_err("grouped arg-extremum must fail closed on the HIR→AIR path");
    assert!(
        errors
            .iter()
            .any(|error| error.issue.starts_with("unsupported_air_lowering")),
        "expected a deterministic fail-closed lowering decline, got {errors:?}"
    );
}

// ── ATH-3: recovery-arm conversion as union/branch dataflow ─────────────

#[test]
fn air_lower_inline_recovery_conversion_lowers_to_union_fork() {
    let air = lower(
        r#"
@ radix lane "air"
functio parse_or_zero(textus s) → signatus {
    sit signatus v ← s ↦ signatus ⊥ 0
    redde v
}
"#,
    );

    let binding = drill_value(&air, air.functions[0].body.result.expect("function result"));
    let AirExpr::If { cond, then_block, else_block } = &binding.expr else {
        panic!("expected recovery fork If, got {:?}", binding.expr);
    };
    assert_eq!(
        *cond, air.functions[0].params[0].value,
        "the fork is decided by the converted source"
    );
    // Taken branch: the success arm carries the conversion's value arm.
    let success = drill_value(&air, then_block.result.expect("success arm value"));
    assert!(
        matches!(success.expr, AirExpr::Copy(value) if value == air.functions[0].params[0].value),
        "success arm carries the conversion value over the source: {:?}",
        success.expr
    );
    // Not-taken throw branch: the inline recovery arm carries the fallback.
    let fallback = drill_value(
        &air,
        else_block
            .as_ref()
            .expect("recovery arm")
            .result
            .expect("recovery value"),
    );
    assert!(
        matches!(fallback.expr, AirExpr::Literal(crate::air::AirLiteral::Int(0))),
        "recovery arm carries the inline fallback: {:?}",
        fallback.expr
    );
}

#[test]
fn air_lower_bare_conversion_declines_inside_and_outside_handler_regions() {
    let outside = lower_result(
        r#"
@ radix lane "air"
functio bare(textus s) → signatus ⇥ textus {
    sit signatus v ← s ↦ signatus
    redde v
}
"#,
    )
    .expect_err("bare conversio must not lower on the AIR lane");
    assert!(
        outside.iter().any(|error| error
            .issue
            .starts_with("unsupported_air_lowering_conversio_without_inline_recovery")),
        "expected the named bare-conversio decline, got {outside:?}"
    );

    let inside = lower_result(
        r#"
@ radix lane "air"
functio in_region(textus s, bivalens bad) → signatus {
    fac {
        si bad { iace "x" }
        sit signatus v ← s ↦ signatus
        redde v
    } cape err { redde 1 }
}
"#,
    )
    .expect_err("bare conversio must not lower inside a handler region either");
    assert!(
        inside.iter().any(|error| error
            .issue
            .starts_with("unsupported_air_lowering_conversio_without_inline_recovery")),
        "expected the named bare-conversio decline in-region, got {inside:?}"
    );
}

#[test]
fn air_lower_finalizes_cumulate_call_site() {
    let air = lower(
        r#"
@ radix lane "air"
functio comb(fractus a, fractus b) → fractus {
    redde a + b
}

@ radix lane "air"
functio scan(tf32[4] x) → tf32[4] {
    redde x.cumulata(comb, 0.0)
}
"#,
    );

    let binding = air.functions[1]
        .body
        .bindings
        .last()
        .expect("cumulata tensor op binding");
    let AirExpr::TensorOp { op, args } = &binding.expr else {
        panic!("expected cumulata tensor op, got {:?}", binding.expr);
    };
    let AirTensorOp::Scan { combine } = op else {
        panic!("expected finalized cumulata op, got {op:?}");
    };
    assert_eq!(
        *combine, air.functions[0].source,
        "call-site finalizer must resolve the named combine"
    );
    assert_eq!(args.len(), 2, "cumulata keeps canonical args [x, init]");
}

#[test]
fn air_lower_finalizes_reduce_call_site_over_cumulate_last_element() {
    let air = lower(
        r#"
@ radix lane "air"
functio comb(fractus a, fractus b) → fractus {
    redde a + b
}

@ radix lane "air"
functio loss(tf32[4] x) → fractus {
    redde x.reducta(comb, 0.0)
}
"#,
    );

    let body = &air.functions[1].body;
    let scan = body
        .bindings
        .iter()
        .find(|binding| matches!(binding.expr, AirExpr::TensorOp { op: AirTensorOp::Scan { .. }, .. }))
        .expect("reducta must synthesize a cumulata scan");
    let AirExpr::TensorOp { op: AirTensorOp::Scan { combine }, .. } = &scan.expr else {
        unreachable!("scan binding was selected by the Cumulata predicate");
    };
    assert_eq!(*combine, air.functions[0].source, "reducta must preserve the named combine");
    let result = body.bindings.last().expect("reducta index binding");
    let AirExpr::Index { object, index } = result.expr else {
        panic!("expected reducta to read the scan's last element, got {:?}", result.expr);
    };
    assert_eq!(object, scan.value);
    let index_binding = body
        .bindings
        .iter()
        .find(|binding| binding.value == index)
        .expect("reducta index literal binding");
    assert_eq!(index_binding.expr, AirExpr::Literal(crate::air::AirLiteral::Int(3)));
}

#[test]
fn air_lower_uncovered_lane_filter_keeps_only_concrete_air_functions() {
    let source = r#"
@ radix lane "air"
functio template<T>(T value) → T { redde value }

@ radix lane "mir"
functio host(signatus value) → signatus { redde value }

@ radix lane "air"
functio concrete(signatus value) → signatus { redde value }
"#;
    let la_pack = crate::locale::latin_locale_pack();
    let lex = crate::lexer::lex_with_locale_pack(source, &la_pack);
    let mut parse = crate::parser::parse(lex);
    let program = parse.program.expect("parse");
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(la_pack.clone());
    let result = semantic::analyze(&program, &config, &mut parse.interner);
    assert!(result.success(), "semantic analysis failed: {:?}", result.diagnostics);
    let air = lower_program(
        result.hir.as_ref().expect("hir"),
        &result.radix_lanes,
        &parse.interner,
        &result.types,
    )
    .expect("air lowering");

    assert_eq!(air.functions.len(), 1);
    assert_eq!(parse.interner.resolve(air.functions[0].name), "concrete");
}

#[test]
fn air_lower_uncovered_composites_preserve_array_and_field_values() {
    let air = lower(
        r#"
genus Point { signatus x }

@ radix lane "air"
functio read(Point point) → signatus { redde point.x }

@ radix lane "air"
functio values() → lista<signatus> { redde [1, 2] }
"#,
    );

    assert!(matches!(
        air.functions[0].body.bindings.last().unwrap().expr,
        AirExpr::Field { .. }
    ));
    assert!(matches!(air.functions[1].body.bindings.last().unwrap().expr, AirExpr::Array(_)));
}

#[test]
fn air_lower_uncovered_class_literal_lowers_to_a_struct() {
    let air = lower(
        r#"
genus Point { signatus x }

@ radix lane "air"
functio make(signatus x) → Point { redde Point { x = x } }
"#,
    );

    let binding = air.functions[0]
        .body
        .bindings
        .last()
        .expect("constructed result binding");
    let AirExpr::Struct { fields, .. } = &binding.expr else {
        panic!("expected a struct constructor, got {:?}", binding.expr);
    };
    assert_eq!(fields.len(), 1);
    assert_eq!(fields[0].value, air.functions[0].params[0].value);
}

#[test]
fn air_lower_uncovered_rejects_call_to_non_air_lane() {
    let errors = lower_result(
        r#"
@ radix lane "mir"
functio host(signatus value) → signatus { redde value }

@ radix lane "air"
functio caller(signatus value) → signatus { redde host(value) }
"#,
    )
    .expect_err("an AIR function must not call a MIR-lane function");

    assert!(
        errors
            .iter()
            .any(|error| { error.issue == "unsupported_air_lowering_non_air_lane_call_callee_not_yet" })
    );
}

#[test]
fn air_lower_uncovered_reduce_requires_a_static_nonempty_vector() {
    // A tensor extent is a compile-time value today, so the receivers the last-element
    // read cannot serve are the empty vector and any rank other than one.
    for receiver in ["tf32[0]", "tf32[2, 2]"] {
        let source = format!(
            r#"
@ radix lane "air"
functio combine(fractus left, fractus right) → fractus {{ redde left + right }}

@ radix lane "air"
functio last({receiver} values) → fractus {{ redde values.reducta(combine, 0.0) }}
"#
        );
        let errors = lower_result(&source).expect_err("reducta needs a statically known non-empty rank-1 receiver");

        assert!(
            errors.iter().any(|error| {
                error.issue
                    == "unsupported_air_lowering_reducta_requires_a_statically_known_non_empty_rank_1_tensor_receiver_not_yet"
            }),
            "{receiver}: {errors:?}"
        );
    }
}

#[test]
fn air_lower_uncovered_tensor_index_is_an_air_index() {
    let air = lower(
        r#"
@ radix lane "air"
functio first(tf32[4] values) → fractus { redde values[0] }
"#,
    );

    let binding = air.functions[0]
        .body
        .bindings
        .last()
        .expect("index binding");
    assert!(matches!(binding.expr, AirExpr::Index { .. }));
    assert_eq!(air.functions[0].body.result, Some(binding.value));
}

#[test]
fn air_lower_uncovered_rejects_glyph_product_with_its_issue_code() {
    let errors = lower_result(
        r#"
@ radix lane "air"
functio cross(tf32[3] left, tf32[3] right) → tf32[3] {
    redde left × right
}
"#,
    )
    .expect_err("cross product is outside the AIR binary operator subset");

    assert!(errors.iter().any(|error| {
        error.issue
            == "unsupported_air_lowering_glyph_product_binary_operator_is_not_supported_on_the_air_target_phase_3_parity_not_yet"
    }), "expected the named glyph-product refusal, got {errors:?}");
}

#[test]
fn air_lower_uncovered_rejects_unrecognized_tensor_method() {
    let errors = lower_result(
        r#"
@ radix lane "air"
functio unknown(tf32[2] value) → tf32[2] { redde value.mystery() }
"#,
    )
    .expect_err("unrecognized tensor methods are not AIR operations");

    assert!(
        errors
            .iter()
            .any(|error| { error.issue == "unsupported_air_lowering_non_tensor_air_method_call_not_yet" }),
        "expected the named method refusal, got {errors:?}"
    );
}

#[test]
fn air_lower_uncovered_rejects_non_air_higher_order_combine() {
    let errors = lower_result(
        r#"
@ radix lane "mir"
functio combine(fractus left, fractus right) → fractus { redde left + right }

@ radix lane "air"
functio scan(tf32[4] values) → tf32[4] { redde values.cumulata(combine, 0.0) }
"#,
    )
    .expect_err("cumulata combine must be an AIR function");

    assert!(
        errors.iter().any(|error| {
            error.issue == "unsupported_air_lowering_cumulata_combine_is_not_an_air_lane_function_not_yet"
        }),
        "expected the named combine-lane refusal, got {errors:?}"
    );
}

#[test]
fn air_lower_uncovered_rejects_wrong_higher_order_arity() {
    let errors = lower_result(
        r#"
@ radix lane "air"
functio combine(fractus left, fractus right) → fractus { redde left + right }

@ radix lane "air"
functio scan(tf32[4] values) → tf32[4] { redde values.cumulata(combine) }
"#,
    )
    .expect_err("cumulata needs both combine and init");

    assert!(
        errors.iter().any(|error| {
            error.issue == "unsupported_air_lowering_cumulata_requires_exactly_two_arguments_combine_and_init"
        }),
        "expected the named arity refusal, got {errors:?}"
    );
}

#[test]
fn air_lower_uncovered_rejects_a_spread_call_argument() {
    let errors = lower_result(
        r#"
@ radix lane "air"
functio identity(signatus value) → signatus { redde value }

@ radix lane "air"
functio caller(signatus value) → signatus { redde identity(sparge value) }
"#,
    )
    .expect_err("AIR positional calls do not admit spread arguments");

    assert!(
        errors
            .iter()
            .any(|error| { error.issue == "unsupported_air_lowering_named_or_spread_air_call_argument_not_yet" }),
        "expected the named call-argument refusal, got {errors:?}"
    );
}

#[test]
fn air_lower_uncovered_rejects_non_value_statement() {
    let errors = lower_result(
        r#"
@ radix lane "air"
functio log_value(signatus value) → vacuum { tacet }
"#,
    )
    .expect_err("effect-only statements are outside the AIR function subset");

    assert!(
        errors.iter().any(|error| {
            error.issue == "unsupported_air_lowering_statement_outside_the_accepted_air_subset_not_yet"
        }),
        "expected the named statement refusal, got {errors:?}"
    );
}

/// The shared constructor slugifies the detail into the machine issue under
/// the variant's prefix and keeps the span it was given.
#[test]
fn air_lower_error_slugs_detail_into_issue() {
    let span = crate::lexer::Span::default();
    let error = AirLowerError::unsupported(span, "foo bar");
    assert_eq!(error.issue, "unsupported_air_lowering_foo_bar");
    assert_eq!(error.span, span);
}

/// Table guard: the not-yet constructor ends its issue with the shared suffix,
/// while its unsupported sibling keeps the unsuffixed slug.
#[test]
fn air_lower_not_yet_issues_carry_the_not_yet_suffix() {
    let span = crate::lexer::Span::default();
    for (error, suffix) in [
        (AirLowerError::not_yet(span, "foo bar"), true),
        (AirLowerError::unsupported(span, "foo bar"), false),
    ] {
        assert_eq!(
            error
                .issue
                .ends_with(radix_codegen_shared::NOT_YET_ISSUE_SUFFIX),
            suffix,
            "{}",
            error.issue
        );
    }
    assert_eq!(
        AirLowerError::not_yet(span, "foo bar").issue,
        "unsupported_air_lowering_foo_bar_not_yet"
    );
}

/// A carried-state reduction has no AIR node yet, so device lowering must
/// refuse it by name rather than as an unnamed expression outside the subset.
#[test]
fn air_lower_refuses_carried_reduce_by_name() {
    let errors = lower_result(
        r#"
@ radix lane "air"
functio summa(lista<signatus> xs) → signatus ∪ nihil {
    redde reducta ex xs fer 0 ut acc sit x {
        redde acc + x
    }
}
"#,
    )
    .expect_err("carried-state reductions have no AIR node yet");

    assert!(
        errors
            .iter()
            .any(|error| { error.issue == "unsupported_air_lowering_carried_reduce_device_not_lowered_not_yet" }),
        "expected the named carried-reduction refusal, got {errors:?}"
    );
}

#[test]
fn air_lower_indexed_methods_reject_nonliteral_axes() {
    for source in [
        r#"@ radix lane "air"
functio select(tf32[4, 3] table, tensor<u32, [4]> ids, signatus k) → tf32[4, 3] {
    redde table.gather(axis k, ids)
}"#,
        r#"@ radix lane "air"
functio update(tf32[4, 3] table, tensor<u32, [4]> ids, tf32[4, 3] values, signatus k) → tf32[4, 3] {
    redde table.scatter(axis k, ids, values)
}"#,
    ] {
        let errors = lower_result(source).expect_err("dynamic indexed axes must fail closed");
        assert!(
            errors.iter().any(|error| error.issue
                == "invalid_indexed_contract_indexed_axis_must_be_a_nonnegative_u32_integer_literal"),
            "{errors:?}"
        );
    }
}

#[test]
fn air_lower_indexed_rejects_unknown_policy() {
    let errors = lower_result(
        r#"@ radix lane "air"
functio update(tf32[4, 3] table, tensor<u32, [4]> ids, tf32[4, 3] values) → tf32[4, 3] {
    redde table.scatter<via bogus>(axis 0, ids, values)
}"#,
    )
    .expect_err("unknown scatter policies must fail closed");
    assert!(
        errors
            .iter()
            .any(|error| error.issue.contains("invalid_indexed_scatter_policy")),
        "{errors:?}"
    );
}

#[test]
fn air_lower_indexed_gather_and_scatter() {
    let air = lower(
        r#"
@ radix lane "air"
functio select(tf32[2, 3] table, tensor<i32, [4]> ids) → tf32[2, 4] {
    redde table.gather(axis 1, ids)
}
@ radix lane "air"
functio update(tf32[2, 3] dst, tensor<u32, [4]> ids, tf32[2, 4] src) → tf32[2, 3] {
    redde dst.scatter<via summa>(axis 1, ids, src)
}
"#,
    );
    assert!(
        air.functions[0]
            .body
            .bindings
            .iter()
            .any(|b| matches!(b.expr, AirExpr::TensorOp { op: AirTensorOp::IndexedGather { axis: 1 }, .. }))
    );
    assert!(air.functions[1].body.bindings.iter().any(|b| matches!(
        b.expr,
        AirExpr::TensorOp { op: AirTensorOp::IndexedScatter { axis: 1, .. }, .. }
    )));
}

#[test]
fn air_lower_indexed_scatter_rejects_wrong_update_shape() {
    let source = r#"
@ radix lane "air"
functio update(tf32[2, 3] dst, tensor<u32, [4]> ids, tf32[3, 4] src) → tf32[2, 3] {
    redde dst.scatter(axis 1, ids, src)
}
"#;
    let pack = crate::locale::latin_locale_pack();
    let mut parsed = crate::parser::parse(crate::lexer::lex_with_locale_pack(source, &pack));
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(pack);
    let checked = semantic::analyze(parsed.program.as_ref().expect("parse"), &config, &mut parsed.interner);
    assert!(
        checked
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::IncompatibleTensorIndex)),
        "{:?}",
        checked.diagnostics
    );
}

#[test]
fn air_lower_indexed_scatter_all_policies_and_overwrite() {
    use crate::air::IndexedScatterPolicy;
    for (generic, expected) in [
        ("", IndexedScatterPolicy::Overwrite),
        ("<via summa>", IndexedScatterPolicy::Sum),
        ("<via factum>", IndexedScatterPolicy::Product),
        ("<via maxima>", IndexedScatterPolicy::Max),
        ("<via minima>", IndexedScatterPolicy::Min),
    ] {
        let source = format!(
            r#"@ radix lane "air"
functio f(tf32[2, 3] x, tensor<i32, [4]> ids, tf32[2, 4] updates) → tf32[2, 3] {{
 redde x.scatter{generic}(axis 1, ids, updates)
}}"#
        );
        let air = lower(&source);
        assert!(air.functions[0].body.bindings.iter().any(|b| matches!(b.expr, AirExpr::TensorOp { op: AirTensorOp::IndexedScatter { axis: 1, policy }, .. } if policy == expected)), "{generic}");
    }
}

#[test]
fn air_lower_indexed_scatter_shape_corpus_rejected_semantically() {
    use crate::driver::{Config, ModuleCompileRequest, Session, compile};

    for (locale, fixture) in [
        (
            "en",
            include_str!("../../../../corpus/behavior/indexed-tensor/en-scatter-shape/main.fab"),
        ),
        (
            "la",
            include_str!("../../../../corpus/behavior/indexed-tensor/la-scatter-shape/main.fab"),
        ),
    ] {
        let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
            .expect("locale pack");
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_resolved_locale_pack(pack),
        );
        let source = fixture.split_once("+++ faber\n").expect("faber section").1;
        let result = compile(&session, "shape.fab", source, ModuleCompileRequest::default());
        assert!(
            result.diagnostics.iter().any(|d| d.code == Some("E0899")),
            "{locale}: {:?}",
            result.diagnostics
        );
        let valid_shape = source.replace("tf32[3, 4] src", "tf32[2, 4] src");
        let valid = compile(&session, "shape.fab", &valid_shape, ModuleCompileRequest::default());
        // The shape gate is satisfied and the MIR bridge no longer refuses the
        // call (`air_indexed_methods_map_to_mir_collection_ops`): the remaining
        // refusal is the `@ radix backward` companion gate.
        assert!(
            valid
                .diagnostics
                .iter()
                .all(|d| d.code != Some("E0899") && d.code != Some("E1765")),
            "{locale}: {:?}",
            valid.diagnostics
        );
        assert!(
            valid.diagnostics.iter().any(|d| d.code == Some("E0002")
                && d.args
                    .iter()
                    .any(|arg| arg.name == "issue" && arg.value == "air_companion_generation_failed")),
            "{locale}: {:?}",
            valid.diagnostics
        );
    }
}

#[test]
fn indexed_axis_range_corpus_rejected_semantically() {
    use crate::driver::{Config, ModuleCompileRequest, Session, compile};
    for (locale, fixture) in [
        (
            "en",
            include_str!("../../../../corpus/behavior/indexed-tensor/en-axis-out-of-range/main.fab"),
        ),
        (
            "la",
            include_str!("../../../../corpus/behavior/indexed-tensor/la-axis-out-of-range/main.fab"),
        ),
    ] {
        let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
            .expect("locale pack");
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_resolved_locale_pack(pack),
        );
        let source = fixture.split_once("+++ faber\n").unwrap().1;
        let result = compile(&session, "axis.fab", source, ModuleCompileRequest::default());
        assert!(
            result.diagnostics.iter().any(|d| d.code == Some("E0840")),
            "{locale}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn air_lower_indexed_english_reduction_policy() {
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap();
    for (word, policy) in [
        ("sum", crate::air::IndexedScatterPolicy::Sum),
        ("product", crate::air::IndexedScatterPolicy::Product),
        ("max", crate::air::IndexedScatterPolicy::Max),
        ("min", crate::air::IndexedScatterPolicy::Min),
    ] {
        let source = format!(
            r#"@ radix {{ lane = "air" }}
fn update(tf32[2, 3] dst, tensor<i32, [2]> ids, tf32[2, 2] values) → tf32[2, 3] {{
    return dst.scatter<via {word}>(axis 1, ids, values)
}}"#
        );
        let mut parsed = crate::parser::parse(crate::lexer::lex_with_locale_pack(&source, &pack));
        let mut config = PassConfig::for_target(Target::MirWasm);
        config.locale_pack = Some(pack.clone());
        let result = semantic::analyze(parsed.program.as_ref().expect("parse"), &config, &mut parsed.interner);
        assert!(result.success(), "{:?}", result.diagnostics);
        let air = lower_program(
            result.hir.as_ref().unwrap(),
            &result.radix_lanes,
            &parsed.interner,
            &result.types,
        )
        .unwrap();
        assert!(air.functions[0].body.bindings.iter().any(|b| matches!(b.expr, AirExpr::TensorOp { op: AirTensorOp::IndexedScatter { policy: p, .. }, .. } if p == policy)), "{word}");
    }
}

#[test]
fn air_lower_indexed_forwarded_policy() {
    let air = lower(
        r#"
@ radix { lane = "air" }
functio update<via V ∈ [summa, factum]>(tf32[2, 3] x, tensor<i32, [2]> ids, tf32[2, 2] values) → tf32[2, 3] {
    redde x.scatter<via V>(axis 1, ids, values)
}
incipit {
    sit tf32[2, 3] x ← vacua
    sit tensor<i32, [2]> ids ← vacua
    sit tf32[2, 2] values ← vacua
    sit tf32[2, 3] y ← update<via summa>(x, ids, values)
}
"#,
    );
    assert!(
        air.functions
            .iter()
            .flat_map(|f| &f.body.bindings)
            .any(|b| matches!(
                b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::IndexedScatter { policy: crate::air::IndexedScatterPolicy::Sum, .. },
                    ..
                }
            ))
    );
}

#[test]
fn air_lower_indexed_english_default_policy_matches_explicit() {
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap();
    for (word, expected) in [
        ("sum", crate::air::IndexedScatterPolicy::Sum),
        ("product", crate::air::IndexedScatterPolicy::Product),
    ] {
        for arg in [String::new(), format!("<via {word}>")] {
            let source = format!(
                r#"
@ radix {{ lane = "air" }}
fn update<via V ∈ [{word}] = {word}>(tf32[2, 3] x, tensor<i32, [2]> ids, tf32[2, 2] values) → tf32[2, 3] {{
    return x.scatter<via V>(axis 1, ids, values)
}}
main {{
    let tf32[2, 3] x ← empty
    let tensor<i32, [2]> ids ← empty
    let tf32[2, 2] values ← empty
    let tf32[2, 3] y ← update{arg}(x, ids, values)
}}
"#
            );
            let mut parsed = crate::parser::parse(crate::lexer::lex_with_locale_pack(&source, &pack));
            let mut config = PassConfig::for_target(Target::MirWasm);
            config.locale_pack = Some(pack.clone());
            let result = semantic::analyze(parsed.program.as_ref().expect("parse"), &config, &mut parsed.interner);
            assert!(result.success(), "{word} {arg}: {:?}", result.diagnostics);
            let air = lower_program(
                result.hir.as_ref().unwrap(),
                &result.radix_lanes,
                &parsed.interner,
                &result.types,
            )
            .expect("default and explicit policy must lower");
            let policies: Vec<_> = air
                .functions
                .iter()
                .flat_map(|f| &f.body.bindings)
                .filter_map(|b| {
                    if let AirExpr::TensorOp { op: AirTensorOp::IndexedScatter { policy, .. }, .. } = b.expr {
                        Some(policy)
                    } else {
                        None
                    }
                })
                .collect();
            assert_eq!(policies, [expected], "{word} {arg}");
        }
    }
}

#[test]
fn air_lower_indexed_localized_corpus_sources() {
    for (locale, fixture) in [
        (
            "la",
            include_str!("../../../../corpus/behavior/indexed-tensor/la-direct-interpreter/main.fab"),
        ),
        (
            "la",
            include_str!("../../../../corpus/behavior/indexed-tensor/la-forwarded-interpreter/main.fab"),
        ),
    ] {
        let source = fixture
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout")
            .unwrap()
            .0;
        let pack =
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale)).unwrap();
        let mut parsed = crate::parser::parse(crate::lexer::lex_with_locale_pack(source, &pack));
        let mut config = PassConfig::for_target(Target::MirWasm);
        config.locale_pack = Some(pack);
        let result = semantic::analyze(parsed.program.as_ref().expect("parse"), &config, &mut parsed.interner);
        assert!(result.success(), "{locale}: {:?}", result.diagnostics);
        let air = lower_program(
            result.hir.as_ref().unwrap(),
            &result.radix_lanes,
            &parsed.interner,
            &result.types,
        )
        .unwrap();
        assert!(
            air.functions
                .iter()
                .flat_map(|f| &f.body.bindings)
                .any(|b| matches!(
                    b.expr,
                    AirExpr::TensorOp {
                        op: AirTensorOp::IndexedScatter { policy: crate::air::IndexedScatterPolicy::Sum, .. },
                        ..
                    }
                )),
            "{locale}"
        );
    }
}

#[test]
fn air_lower_attention_finalizes_source_contract() {
    let air = lower(
        r#"
@ radix lane "air"
functio attend(tensor<f32, [2, 2, 4, 8]> q, tensor<f32, [2, 4, 8]> k, tensor<f32, [2, 4, 8]> v) → tensor<f32, [4, 32]> {
    redde q.attention<via causal>(k, v, 0.5)
}
"#,
    );
    let binding = air.functions[0]
        .body
        .bindings
        .last()
        .expect("attention binding");
    let AirExpr::TensorOp {
        op: AirTensorOp::BatchedAttention { policy, kv_heads, q_per_kv, seq, head_dim, hidden },
        args,
    } = &binding.expr
    else {
        panic!("expected attention: {:?}", binding.expr)
    };
    assert_eq!(*policy, radix_types::BuiltinAttentionPolicy::Causal);
    assert_eq!((*kv_heads, *q_per_kv, *seq, *head_dim, *hidden), (2, 2, 4, 8, 32));
    assert_eq!(args.len(), 4);
}

#[test]
fn air_lower_attention_rejects_unequal_sequence() {
    let source = r#"
@ radix lane "air"
functio attend(tensor<f32, [2, 2, 3, 8]> q, tensor<f32, [2, 4, 8]> k, tensor<f32, [2, 4, 8]> v) → tensor<f32, [3, 32]> {
    redde q.attention<via causal>(k, v, 0.5)
}
"#;
    let pack = crate::locale::latin_locale_pack();
    let mut parse = crate::parser::parse(crate::lexer::lex_with_locale_pack(source, &pack));
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(pack);
    let analysis = semantic::analyze(parse.program.as_ref().expect("parse"), &config, &mut parse.interner);
    assert!(analysis.success(), "typecheck: {:?}", analysis.diagnostics);
    let errors = lower_program(
        analysis.hir.as_ref().unwrap(),
        &analysis.radix_lanes,
        &parse.interner,
        &analysis.types,
    )
    .expect_err("unequal sequence lengths cannot be represented");
    assert!(
        errors
            .iter()
            .any(|e| e.issue == "attention_shape_unsupported"),
        "{errors:?}"
    );
}

#[test]
fn air_lower_preserves_direct_binding_as_primal_origin() {
    let air = lower(
        r#"
@ radix lane "air"
functio loss(i32 x, i32 y) → signatus {
    redde x + y
}
"#,
    );
    let function = &air.functions[0];
    assert_eq!(function.role, AirOriginRole::Primal);
    assert!(
        !function.body.bindings.is_empty(),
        "expression lowering must produce at least one binding"
    );
    assert!(
        function
            .body
            .bindings
            .iter()
            .all(|binding| binding.role == AirOriginRole::Primal),
        "direct authored bindings must stay primal: {:?}",
        function
            .body
            .bindings
            .iter()
            .map(|binding| binding.role)
            .collect::<Vec<_>>()
    );
}

#[test]
fn air_lower_preserves_lifted_closure_function_origin() {
    let air = lower(
        r#"
@ radix lane "air"
functio loss(tf32[4] x) → fractus {
    redde x.reducta(functio (fractus a, fractus b) ∴ a + b, 0.0)
}
"#,
    );
    let lifted = air
        .functions
        .iter()
        .find(|function| function.role.is_lifted())
        .expect("lifted closure must lower as an AIR function with Lifted role");
    assert!(
        matches!(
            lifted.role,
            AirOriginRole::Lifted {
                closure_span_start: start
            } if start == lifted.span.start
        ),
        "lifted role must carry the closure span start: {:?}",
        lifted.role
    );
    assert!(
        lifted.source.is_closure_lift(),
        "lifted function DefId must sit in the closure-lift band"
    );
}

#[test]
fn air_lower_preserves_distinct_unroll_iteration_origins() {
    let air = lower(
        r#"
@ radix lane "air"
functio loop_count() → f32 {
    varia f32 total ← 0.0
    itera ab 0‥3 sit i {
        sit f32 s ← total
        total ← total + s
    }
    redde total
}
"#,
    );
    let function = &air.functions[0];
    let unroll_roles: Vec<_> = function
        .body
        .bindings
        .iter()
        .filter_map(|binding| match binding.role {
            AirOriginRole::Unroll { loop_span_start, iter } => Some((loop_span_start, iter)),
            _ => None,
        })
        .collect();
    assert!(
        !unroll_roles.is_empty(),
        "unrolled loop must mint at least one Unroll-origin binding"
    );
    let iters: std::collections::BTreeSet<_> = unroll_roles.iter().map(|(_, iter)| *iter).collect();
    assert!(
        iters.contains(&0) && iters.contains(&1) && iters.contains(&2),
        "distinct iterations 0..3 must appear in binding origins, got {iters:?}"
    );
    let loop_starts: std::collections::BTreeSet<_> = unroll_roles.iter().map(|(start, _)| *start).collect();
    assert_eq!(
        loop_starts.len(),
        1,
        "one loop contributes one span start across iterations: {loop_starts:?}"
    );
    // Path-init synthetics (`sit s ← total`) must not re-role earlier
    // bindings: the first binding — the authored pre-loop `0.0` literal —
    // stays primal while lanes keep distinct Unroll iters.
    assert!(!function.body.bindings.is_empty(), "lowering must produce at least one binding");
    let first = &function.body.bindings[0];
    assert!(
        matches!(first.expr, AirExpr::Literal(_)),
        "first binding must be the authored pre-loop literal: {:?}",
        first.expr
    );
    assert!(
        first.role.is_primal(),
        "pre-loop literal must remain primal after unroll aliasing: {:?}",
        first.role
    );
}

fn lower_preserving_exact(source: &str) -> (crate::air::AirProgram, crate::lexer::Interner) {
    let la_pack = crate::locale::latin_locale_pack();
    let lex = crate::lexer::lex_with_locale_pack(source, &la_pack);
    let mut parse = crate::parser::parse(lex);
    let program = parse.program.expect("parse");
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(la_pack.clone());
    // Keep authored FloatText / compounds so AIR sees exact leaves.
    config.fold_literal_floats = false;
    let result = semantic::analyze(&program, &config, &mut parse.interner);
    assert!(result.success(), "semantic analysis failed: {:?}", result.diagnostics);
    let air = lower_program_with_origins(
        result.hir.as_ref().expect("hir"),
        &result.radix_lanes,
        &parse.interner,
        &result.types,
        &result.air_forward_origins,
    )
    .expect("air lowering");
    (air, parse.interner)
}

#[test]
fn air_lower_preserves_exact_dec_and_materializes_f32_store() {
    let (air, interner) = lower_preserving_exact(
        r#"
@ radix lane "air"
functio value() → f32 {
    sit f32 x ← 0.1
    redde x
}
"#,
    );
    let function = &air.functions[0];
    let exact = function
        .body
        .bindings
        .iter()
        .find(|binding| matches!(binding.expr, AirExpr::Literal(AirLiteral::ExactDec(_))))
        .expect("exact_dec leaf for authored 0.1");
    let AirExpr::Literal(AirLiteral::ExactDec(text)) = &exact.expr else {
        unreachable!()
    };
    assert_eq!(interner.resolve(*text), "0.1");
    let materialize = function
        .body
        .bindings
        .iter()
        .find(|binding| matches!(binding.expr, AirExpr::Materialize { .. }))
        .expect("materialize into the f32 store");
    let AirExpr::Materialize { width, value } = materialize.expr else {
        unreachable!()
    };
    assert_eq!(width, crate::semantic::NumericWidth::F32);
    assert_eq!(value, exact.value);
    // Must not reconstruct the leaf from rounded f32 bits.
    assert!(
        !function.body.bindings.iter().any(|binding| {
            matches!(
                binding.expr,
                AirExpr::Literal(AirLiteral::Float(bits)) if bits.to_bits() == f64::from(0.1_f32).to_bits()
            )
        }),
        "exact leaf must not be replaced by post-materialize Float bits"
    );
}

#[test]
fn air_lower_preserves_sym_const_leaves_for_pi_inf_nan() {
    let (air, _) = lower_preserving_exact(
        r#"
@ radix lane "air"
functio constants() → f64 {
    sit f64 p ← π
    sit f64 i ← ∞
    sit f64 n ← NaN
    redde p
}
"#,
    );
    let function = &air.functions[0];
    let symbols: Vec<_> = function
        .body
        .bindings
        .iter()
        .filter_map(|binding| match binding.expr {
            AirExpr::Literal(AirLiteral::SymConst(symbol)) => Some(symbol),
            _ => None,
        })
        .collect();
    assert!(
        symbols.contains(&crate::air::AirSymConst::Pi),
        "π must lower as sym_const pi, got {symbols:?}"
    );
    assert!(
        symbols.contains(&crate::air::AirSymConst::PosInf),
        "∞ must lower as sym_const pos_inf, got {symbols:?}"
    );
    assert!(
        symbols.contains(&crate::air::AirSymConst::Nan),
        "NaN must lower as sym_const nan, got {symbols:?}"
    );
    assert!(
        function
            .body
            .bindings
            .iter()
            .any(|binding| matches!(binding.expr, AirExpr::Materialize { .. })),
        "float stores must materialize the widthless symbols"
    );
}

#[test]
fn air_integer_coefficient_times_pi_materializes_once() {
    let (air, interner) = lower_preserving_exact(
        r#"
@ radix lane "air"
functio integer_coefficient() → f64 {
    sit f64 x ← 2 * π
    redde x
}
@ radix lane "air"
functio float_coefficient() → f64 {
    sit f64 x ← 2.0 * π
    redde x
}
"#,
    );
    assert_eq!(air.functions.len(), 2);
    for (function, digits) in air.functions.iter().zip(["2", "2.0"]) {
        let bindings = &function.body.bindings;
        let find = |id| {
            bindings
                .iter()
                .find(|binding| binding.value == id)
                .expect("value edge")
        };
        assert_eq!(
            bindings
                .iter()
                .filter(|b| matches!(b.expr, AirExpr::Materialize { .. }))
                .count(),
            1
        );
        let result = find(function.body.result.expect("return value"));
        let AirExpr::Materialize { width: crate::semantic::NumericWidth::F64, value } = result.expr else {
            panic!("result must be f64 materialize: {:?}", result.expr);
        };
        let AirExpr::Binary { op: crate::air::AirBinOp::Mul, lhs, rhs } = find(value).expr else {
            panic!("materialize must consume mul");
        };
        assert!(
            matches!(find(lhs).expr, AirExpr::Literal(AirLiteral::ExactDec(text)) if interner.resolve(text) == digits)
        );
        assert!(matches!(
            find(rhs).expr,
            AirExpr::Literal(AirLiteral::SymConst(crate::air::AirSymConst::Pi))
        ));
    }
}

#[test]
fn air_float_shaped_integer_digits_are_canonical_and_integer_arithmetic_stays_integer() {
    let (air, interner) = lower_preserving_exact(
        r#"
@ radix lane "air"
functio hex_coefficient() → f64 {
    sit f64 x ← 0x10 * π
    redde x
}
@ radix lane "air"
functio big_coefficient() → f64 {
    sit f64 x ← 18446744073709551616 * π
    redde x
}
@ radix lane "air"
functio integer_product() → i64 {
    redde 3 * 2
}
@ radix lane "air"
functio reversed() → f64 {
    sit f64 x ← π * 2
    redde x
}
"#,
    );
    for (function, digits) in air
        .functions
        .iter()
        .take(2)
        .zip(["16", "18446744073709551616"])
    {
        assert!(
            function
                .body
                .bindings
                .iter()
                .any(|binding| matches!(binding.expr,
            AirExpr::Literal(AirLiteral::ExactDec(text)) if interner.resolve(text) == digits))
        );
        assert!(function.body.bindings.iter().any(|binding| matches!(
            binding.expr,
            AirExpr::Materialize { width: crate::semantic::NumericWidth::F64, .. }
        )));
    }
    let bindings = &air.functions[2].body.bindings;
    assert!(
        bindings
            .iter()
            .any(|binding| matches!(binding.expr, AirExpr::Literal(AirLiteral::Int(2))))
    );
    assert!(
        bindings
            .iter()
            .any(|binding| matches!(binding.expr, AirExpr::Binary { op: crate::air::AirBinOp::Mul, .. }))
    );
    assert!(
        !bindings
            .iter()
            .any(|binding| matches!(binding.expr, AirExpr::Materialize { .. }))
    );
    let bindings = &air.functions[3].body.bindings;
    let find = |id| {
        bindings
            .iter()
            .find(|binding| binding.value == id)
            .expect("value edge")
    };
    let AirExpr::Materialize { value, .. } = find(air.functions[3].body.result.unwrap()).expr else {
        panic!("materialize")
    };
    let AirExpr::Binary { op: crate::air::AirBinOp::Mul, lhs, rhs } = find(value).expr else {
        panic!("multiply")
    };
    assert!(matches!(
        find(lhs).expr,
        AirExpr::Literal(AirLiteral::SymConst(crate::air::AirSymConst::Pi))
    ));
    assert!(matches!(find(rhs).expr, AirExpr::Literal(AirLiteral::ExactDec(text)) if interner.resolve(text) == "2"));
}

#[test]
fn air_lower_preserves_exact_compound_two_times_pi_then_materializes() {
    let (air, interner) = lower_preserving_exact(
        r#"
@ radix lane "air"
functio tau_approx() → f32 {
    sit f32 x ← 2.0 * π
    redde x
}
"#,
    );
    let function = &air.functions[0];
    let has_two = function.body.bindings.iter().any(|binding| {
        matches!(
            &binding.expr,
            AirExpr::Literal(AirLiteral::ExactDec(text)) if interner.resolve(*text) == "2.0"
        )
    });
    let has_pi = function.body.bindings.iter().any(|binding| {
        matches!(
            binding.expr,
            AirExpr::Literal(AirLiteral::SymConst(crate::air::AirSymConst::Pi))
        )
    });
    let has_mul = function
        .body
        .bindings
        .iter()
        .any(|binding| matches!(binding.expr, AirExpr::Binary { op: crate::air::AirBinOp::Mul, .. }));
    let has_materialize = function.body.bindings.iter().any(|binding| {
        matches!(
            binding.expr,
            AirExpr::Materialize { width: crate::semantic::NumericWidth::F32, .. }
        )
    });
    assert!(has_two, "compound must keep exact_dec 2.0");
    assert!(has_pi, "compound must keep sym_const pi");
    assert!(has_mul, "compound must keep exact Binary mul");
    assert!(has_materialize, "f32 store must materialize the compound");
}

#[test]
fn air_lower_host_and_device_share_materialize_shape_for_exact_leaf() {
    // Numeric contract §4/§5.3: host and device may share identical Materialize
    // wire shape; rounding interpretation is execution-side. AIR lane refuses
    // `@ nucleum`, so the device twin is hand-built independently (fresh value
    // ids) and compared against the host lower plus the expected heads.
    let (host_air, _) = lower_preserving_exact(
        r#"
@ radix lane "air"
functio host_leaf() → f32 {
    sit f32 x ← 0.1
    redde x
}
"#,
    );
    let host = &host_air.functions[0].body.bindings;
    let expected_heads = ["exact_dec", "materialize_f32"];
    let host_heads = expr_heads(host);
    assert_eq!(host_heads, expected_heads, "host lowered shape: {host:?}");

    let AirExpr::Literal(AirLiteral::ExactDec(text)) = &host[0].expr else {
        panic!("host leaf must be ExactDec: {:?}", host[0].expr);
    };
    let AirExpr::Materialize { width: crate::semantic::NumericWidth::F32, value: host_exact_id } = host[1].expr else {
        panic!("host store must Materialize f32: {:?}", host[1].expr);
    };
    assert_eq!(host_exact_id, host[0].value);

    // Independent device twin — not derived by mapping the host bindings.
    let device_exact = crate::air::AirValueId(100);
    let device_store = crate::air::AirValueId(101);
    let device_twin = vec![
        crate::air::AirBinding {
            value: device_exact,
            expr: AirExpr::Literal(AirLiteral::ExactDec(*text)),
            ty: host[0].ty,
            span: host[0].span,
            role: crate::air::AirOriginRole::Primal,
        },
        crate::air::AirBinding {
            value: device_store,
            expr: AirExpr::Materialize { width: crate::semantic::NumericWidth::F32, value: device_exact },
            ty: host[1].ty,
            span: host[1].span,
            role: crate::air::AirOriginRole::Primal,
        },
    ];
    let device_heads = expr_heads(&device_twin);
    assert_eq!(device_heads, expected_heads, "device twin shape: {device_twin:?}");
    assert_eq!(host_heads, device_heads, "host and device share Materialize wire heads");
}

fn expr_heads(bindings: &[crate::air::AirBinding]) -> Vec<&'static str> {
    bindings
        .iter()
        .map(|binding| match &binding.expr {
            AirExpr::Literal(AirLiteral::ExactDec(_)) => "exact_dec",
            AirExpr::Materialize { width: crate::semantic::NumericWidth::F32, .. } => "materialize_f32",
            other => panic!("unexpected binding head for host/device shape: {other:?}"),
        })
        .collect()
}

/// The f32 Materialize fed by `exact`, if the function binds one.
fn f32_materialize_of<'a>(
    bindings: &'a [crate::air::AirBinding],
    exact: AirValueId,
) -> Option<&'a crate::air::AirBinding> {
    bindings.iter().find(|binding| {
        matches!(
            binding.expr,
            AirExpr::Materialize { width: crate::semantic::NumericWidth::F32, value } if value == exact
        )
    })
}

/// The ExactDec leaf carrying `text`, if the function binds one.
fn exact_dec_leaf<'a>(
    bindings: &'a [crate::air::AirBinding],
    interner: &crate::lexer::Interner,
    text: &str,
) -> Option<&'a crate::air::AirBinding> {
    bindings.iter().find(|binding| {
        matches!(
            binding.expr,
            AirExpr::Literal(AirLiteral::ExactDec(leaf)) if interner.resolve(leaf) == text
        )
    })
}

#[test]
fn air_lower_materializes_exact_dec_at_a_call_argument_store() {
    // Contract §4 lists argument passing as a host store: an exact argument
    // into a concrete-width parameter must Materialize at the call site.
    let (air, interner) = lower_preserving_exact(
        r#"
@ radix lane "air"
functio sink(p: f32) → f32 { redde p }

@ radix lane "air"
functio pass() → f32 { redde sink(0.1) }
"#,
    );
    let caller = &air.functions[1];
    let exact =
        exact_dec_leaf(&caller.body.bindings, &interner, "0.1").expect("exact_dec leaf for the authored 0.1 argument");
    let materialize = f32_materialize_of(&caller.body.bindings, exact.value)
        .expect("the f32 parameter store must materialize the exact argument");
    let call_arg = caller
        .body
        .bindings
        .iter()
        .find_map(|binding| match &binding.expr {
            AirExpr::Call { args, .. } if args.len() == 1 => Some(args[0]),
            _ => None,
        });
    assert_eq!(
        call_arg,
        Some(materialize.value),
        "the call must consume the materialized value, not the exact leaf"
    );
}

#[test]
fn air_lower_materializes_exact_dec_at_a_struct_field_store() {
    // Contract §4 lists construction fields as host stores: an exact field
    // value into a concrete-width genus field must Materialize at the literal.
    let (air, interner) = lower_preserving_exact(
        r#"
genus Spot { f32 x }

@ radix lane "air"
functio make() → f32 {
    sit Spot s ← Spot { x = 0.1 }
    redde s.x
}
"#,
    );
    let function = &air.functions[0];
    let exact = exact_dec_leaf(&function.body.bindings, &interner, "0.1")
        .expect("exact_dec leaf for the authored 0.1 field value");
    let materialize = f32_materialize_of(&function.body.bindings, exact.value)
        .expect("the f32 field store must materialize the exact value");
    let field_value = function
        .body
        .bindings
        .iter()
        .find_map(|binding| match &binding.expr {
            AirExpr::Struct { fields, .. } if fields.len() == 1 => Some(fields[0].value),
            _ => None,
        });
    assert_eq!(
        field_value,
        Some(materialize.value),
        "the field store must take the materialized value, not the exact leaf"
    );
}

#[test]
fn air_lower_materializes_resolved_constructor_fields() {
    let (air, interner) = lower_preserving_exact(
        r#"
genus Spot<T> { T x }

@ radix lane "air"
functio make32() → f32 {
    sit Spot<f32> s ← Spot { x = 0.1 }
    redde s.x
}

@ radix lane "air"
functio make64() → f64 {
    sit Spot<f64> s ← Spot { x = 0.1 }
    redde s.x
}
"#,
    );
    for (function, width) in air
        .functions
        .iter()
        .zip([crate::semantic::NumericWidth::F32, crate::semantic::NumericWidth::F64])
    {
        let bindings = &function.body.bindings;
        let exact = exact_dec_leaf(bindings, &interner, "0.1").expect("exact field initializer");
        let materializations: Vec<_> = bindings
            .iter()
            .filter(|binding| matches!(binding.expr, AirExpr::Materialize { .. }))
            .collect();
        assert_eq!(
            materializations.len(),
            1,
            "one materialization at construction, none at projection: {bindings:?}"
        );
        let materialize = materializations[0];
        assert!(
            matches!(materialize.expr, AirExpr::Materialize { width: actual, value } if actual == width && value == exact.value)
        );
        assert!(bindings.iter().any(|binding| matches!(&binding.expr, AirExpr::Struct { fields, .. } if fields.len() == 1 && fields[0].value == materialize.value)));
        assert!(
            bindings
                .iter()
                .any(|binding| matches!(binding.expr, AirExpr::Field { .. }))
        );
    }
}

#[test]
fn air_lower_materializes_exact_leaves_at_element_stores() {
    // Contract §4 lists container elements as host stores: exact leaves inside
    // a lista / iuncta literal of concrete float elements must Materialize.
    let (air, interner) = lower_preserving_exact(
        r#"
@ radix lane "air"
functio elements() → lista<f32> {
    sit lista<f32> xs ← [0.1]
    sit iuncta<f32, f32> pair ← iuncta<f32, f32> [π, 2.0]
    redde [xs[0], pair[0], pair[1]]
}
"#,
    );
    let function = &air.functions[0];
    let materialized = |text: &str| {
        let exact = exact_dec_leaf(&function.body.bindings, &interner, text)
            .unwrap_or_else(|| panic!("exact_dec leaf for {text}"));
        f32_materialize_of(&function.body.bindings, exact.value)
            .unwrap_or_else(|| panic!("the {text} element store must materialize the exact leaf"))
            .value
    };
    let pi_materialized = {
        let exact = function
            .body
            .bindings
            .iter()
            .find(|binding| {
                matches!(
                    binding.expr,
                    AirExpr::Literal(AirLiteral::SymConst(crate::air::AirSymConst::Pi))
                )
            })
            .expect("sym_const pi leaf");
        f32_materialize_of(&function.body.bindings, exact.value)
            .expect("the π element store must materialize the symbol")
            .value
    };
    let expected = vec![materialized("0.1"), pi_materialized, materialized("2.0")];
    // The lista literal's element and both iuncta members are the stores; the
    // returned array reads them back through Index bindings.
    let list_element = function
        .body
        .bindings
        .iter()
        .find_map(|binding| match &binding.expr {
            AirExpr::Array(values) if values.len() == 1 => Some(values[0]),
            _ => None,
        });
    let tuple_members = function
        .body
        .bindings
        .iter()
        .find_map(|binding| match &binding.expr {
            AirExpr::Tuple(values) if values.len() == 2 => Some(values.clone()),
            _ => None,
        });
    assert_eq!(
        (list_element, tuple_members),
        (Some(expected[0]), Some(vec![expected[1], expected[2]])),
        "the lista element and iuncta member stores must take the materialized values"
    );
}

#[test]
fn air_lower_materializes_exact_arm_bodies_at_the_match_result_store() {
    // The match result is a store (contract §4): an exact arm body value must
    // Materialize into the match's concrete float width at the arm boundary.
    let (air, interner) = lower_preserving_exact(
        r#"
@ radix lane "air"
functio pick(flag: bivalens) → f32 {
    elige flag {
        casu verum { redde 0.1 }
        ceterum { redde 2.0 }
    }
}
"#,
    );
    let function = &air.functions[0];
    let match_result = function.body.result.expect("function result");
    let AirExpr::Match { arms, .. } = &drill_value(&air, match_result).expr else {
        panic!("expected a Match for elige, got {:?}", drill_value(&air, match_result).expr);
    };
    assert_eq!(arms.len(), 2);
    for (arm, text) in arms.iter().zip(["0.1", "2.0"]) {
        let result = arm.body.result.expect("each arm body produces a value");
        let AirExpr::Materialize { width: crate::semantic::NumericWidth::F32, value } = &drill_value(&air, result).expr
        else {
            panic!(
                "each arm result must be an f32 Materialize, got {:?}",
                drill_value(&air, result).expr
            );
        };
        let exact = exact_dec_leaf(&arm.body.bindings, &interner, text);
        let leaf = binding_for(&air, *value);
        assert!(
            exact.is_some_and(|exact| exact.value == *value)
                || matches!(leaf.expr, AirExpr::Literal(AirLiteral::ExactDec(_))),
            "the arm materialize must reference its exact_dec leaf {text}, got {:?}",
            leaf.expr
        );
    }
}

#[test]
fn air_lower_materializes_exact_arm_bodies_in_a_handled_region_match() {
    // A handled region walks match-arm bodies through recover_stmts instead of
    // lower_stmt; its return store follows the same numeric contract §4
    // policy: an exact arm body value Materializes into its authored width
    // instead of escaping the arm unrounded.
    let (air, interner) = lower_preserving_exact(
        r#"
@ radix lane "air"
functio pick(bivalens bad) → f32 {
    elige bad {
        casu verum { iace "x" }
        ceterum { redde 0.1 }
    } cape err { redde 2.0 }
}
"#,
    );
    let function = &air.functions[0];
    let match_result = function.body.result.expect("function result");
    let AirExpr::Match { arms, .. } = &drill_value(&air, match_result).expr else {
        panic!(
            "expected a Match for the handled elige, got {:?}",
            drill_value(&air, match_result).expr
        );
    };
    assert_eq!(arms.len(), 2);
    // The throwing casu arm carries the catch body (2.0); the kept ceterum arm
    // keeps its own 0.1: both arm stores must round into f32.
    for (arm, text) in arms.iter().zip(["2.0", "0.1"]) {
        let result = arm.body.result.expect("each arm body produces a value");
        let AirExpr::Materialize { width: crate::semantic::NumericWidth::F32, value } = &drill_value(&air, result).expr
        else {
            panic!(
                "each arm result must drill to an f32 Materialize, got {:?}",
                drill_value(&air, result).expr
            );
        };
        let exact = exact_dec_leaf(&arm.body.bindings, &interner, text);
        let leaf = binding_for(&air, *value);
        assert!(
            exact.is_some_and(|exact| exact.value == *value)
                || matches!(leaf.expr, AirExpr::Literal(AirLiteral::ExactDec(_))),
            "the arm materialize must reference its exact_dec leaf {text}, got {:?}",
            leaf.expr
        );
    }
}

#[test]
fn air_lower_source_concat_preserves_axis_order_and_repeated_peers() {
    let air = lower(
        r#"importa ex "norma:tensor" sit tensors
@ radix lane "air"
functio joined(tf32[2, 2] a, tf32[2, 1] b) → tf32[2, 5] {
    redde tensors.concat(axis 2 - 1, [a, b, a])
}
incipit { }
"#,
    );
    let function = &air.functions[0];
    let binding = function
        .body
        .bindings
        .iter()
        .find(|binding| matches!(binding.expr, AirExpr::TensorOp { op: AirTensorOp::Concat { .. }, .. }))
        .expect("concat binding");
    let AirExpr::TensorOp { op: AirTensorOp::Concat { axis }, args } = &binding.expr else {
        unreachable!()
    };
    assert_eq!(*axis, 1);
    assert_eq!(
        args,
        &[
            function.params[0].value,
            function.params[1].value,
            function.params[0].value
        ]
    );
}

#[test]
fn resolved_norm_epsilon_handles_exact_materialize_duplicates_and_repeated_norms() {
    use crate::air::{AirBinding, AirOriginRole};
    use crate::semantic::{NumericWidth, Primitive, TypeTable};

    let mut interner = crate::lexer::Interner::new();
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let span = crate::lexer::Span::default();
    let eps_sym = interner.intern("1e-5");
    let dup_sym = interner.intern("1e-6");
    let bad_sym = interner.intern("not-a-float");
    let make = |id: u32, expr, ty| AirBinding { value: AirValueId(id), expr, ty, span, role: AirOriginRole::Primal };

    #[expect(
        clippy::cast_possible_truncation,
        reason = "intentional f64 -> f32 rounding check for f32 norm epsilon bits"
    )]
    let expected_f32 = f64::from(1e-5_f64 as f32);
    let bindings = vec![
        make(1, AirExpr::Literal(AirLiteral::ExactDec(eps_sym)), f32_ty),
        make(2, AirExpr::Literal(AirLiteral::ExactDec(eps_sym)), f64_ty),
        make(
            3,
            AirExpr::Materialize { width: NumericWidth::F32, value: AirValueId(1) },
            f32_ty,
        ),
        make(
            4,
            AirExpr::Materialize { width: NumericWidth::F64, value: AirValueId(2) },
            f64_ty,
        ),
        make(5, AirExpr::Literal(AirLiteral::ExactDec(bad_sym)), f64_ty),
        make(6, AirExpr::Literal(AirLiteral::Float(1e-3)), f64_ty),
        make(6, AirExpr::Literal(AirLiteral::ExactDec(dup_sym)), f64_ty),
        make(7, AirExpr::Copy(AirValueId(2)), f64_ty),
        make(
            8,
            AirExpr::Materialize { width: NumericWidth::F32, value: AirValueId(7) },
            f32_ty,
        ),
        make(
            9,
            AirExpr::Materialize { width: NumericWidth::F32, value: AirValueId(999) },
            f32_ty,
        ),
    ];
    let snapshot = bindings.clone();

    assert_eq!(resolved_norm_epsilon(&bindings, None, &interner, &types), None);
    assert_eq!(
        resolved_norm_epsilon(&bindings, Some(&AirValueId(999)), &interner, &types),
        None
    );
    assert_eq!(
        resolved_norm_epsilon(&bindings, Some(&AirValueId(1)), &interner, &types).map(f64::to_bits),
        Some(expected_f32.to_bits())
    );
    assert_eq!(
        resolved_norm_epsilon(&bindings, Some(&AirValueId(2)), &interner, &types).map(f64::to_bits),
        Some(1e-5_f64.to_bits())
    );
    assert_eq!(
        resolved_norm_epsilon(&bindings, Some(&AirValueId(3)), &interner, &types).map(f64::to_bits),
        Some(expected_f32.to_bits())
    );
    assert_eq!(
        resolved_norm_epsilon(&bindings, Some(&AirValueId(4)), &interner, &types).map(f64::to_bits),
        Some(1e-5_f64.to_bits())
    );
    assert_eq!(resolved_norm_epsilon(&bindings, Some(&AirValueId(5)), &interner, &types), None);
    // Duplicate AirValueId: forward-find reads id 6's first Float(1e-3), so override stays None.
    assert_eq!(resolved_norm_epsilon(&bindings, Some(&AirValueId(6)), &interner, &types), None);
    assert_eq!(resolved_norm_epsilon(&bindings, Some(&AirValueId(7)), &interner, &types), None);
    assert_eq!(resolved_norm_epsilon(&bindings, Some(&AirValueId(8)), &interner, &types), None);
    assert_eq!(resolved_norm_epsilon(&bindings, Some(&AirValueId(9)), &interner, &types), None);
    assert_eq!(bindings, snapshot, "epsilon resolution must leave bindings untouched");

    // Repeated layer_norm + rms_norm lowering at N and 2N keeps identical epsilon contracts.
    for count in [4_usize, 8_usize] {
        let mut body = String::from("    sit tf32[2, 3] h0 ← x\n");
        for i in 0..count {
            let prev = format!("h{i}");
            let next = format!("h{}", i + 1);
            let eps = if i % 2 == 0 { "1e-4" } else { "1e-5" };
            body.push_str(&format!(
                "    sit tf32[2, 3] {next} ← {prev}.layer_norm(axis 1, {eps}, gamma, beta)\n"
            ));
        }
        body.push_str(&format!("    redde h{count}.rms_norm(axis 1, 1e-4, gamma)\n"));
        let source = format!(
            "@ radix lane \"air\"\nfunctio stack(tf32[2, 3] x, tf32[3] gamma, tf32[3] beta) → tf32[2, 3] {{\n{body}}}\n"
        );
        let air = lower(&source);
        let ops: Vec<&AirTensorOp> = air.functions[0]
            .body
            .bindings
            .iter()
            .filter_map(|binding| match &binding.expr {
                AirExpr::TensorOp { op, .. }
                    if matches!(op, AirTensorOp::LayerNorm { .. } | AirTensorOp::RmsNorm { .. }) =>
                {
                    Some(op)
                }
                _ => None,
            })
            .collect();
        assert_eq!(ops.len(), count + 1);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "tf32 norm epsilons preserve binary32 rounding in f64 bits"
        )]
        for (i, op) in ops[..count].iter().enumerate() {
            let raw = if i % 2 == 0 { 1e-4_f64 } else { 1e-5_f64 };
            let expected = f64::from(raw as f32);
            let AirTensorOp::LayerNorm { axis, epsilon_bits, has_gamma, has_beta } = op else {
                unreachable!()
            };
            assert_eq!(*axis, 1);
            assert_eq!(*epsilon_bits, expected.to_bits());
            assert!(*has_gamma);
            assert!(*has_beta);
        }
        let AirTensorOp::RmsNorm { axis, epsilon_bits } = ops[count] else {
            unreachable!()
        };
        assert_eq!(*axis, 1);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "tf32 norm epsilons preserve binary32 rounding in f64 bits"
        )]
        let expected_rms = f64::from(1e-4_f64 as f32);
        assert_eq!(*epsilon_bits, Some(expected_rms.to_bits()));
    }
}
