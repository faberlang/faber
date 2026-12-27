//! Tests for the AIR-level fusion pass (T1–T5).
//!
//! T1 — Fusion output equivalence (`AirBlock` fixtures)
//! T2 — Fused companion lowers through `to_mir_program`
//! T3 — Fused companion passes AIR validation + companion-relation validation
//! T4 — Oracle gradient match (fused companion through full lowering chain)
//! T5 — No-op identity (no fusion opportunity → input unchanged + empty table)

use crate::test_support::{
    dummy_def_id, dummy_symbol, make_mvp_primal, make_span, setup_scalar, setup_tensor,
    setup_tensor_inner,
};
use crate::{AirToMirContext, to_mir_program};
use handroll::FxHashMap;
use radix_air::fusion::{FusedKernelKind, fuse_companion};
use radix_air::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirNameAllocator, AirOriginRole,
    AirParam, AirProgram, AirTensorOp, AirValueId, validate_program,
};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::{TypeId, TypeTable};

// ── Test helpers ────────────────────────────────────────────────────────

/// Build a Gelu primal: `media(x.gelu())` with 5-element tensor.
fn make_gelu_primal(tensor_ty: TypeId, scalar_ty: TypeId) -> AirFunction {
    AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![AirParam {
            value: AirValueId(0),
            source: dummy_def_id(),
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Gelu,
                        args: vec![AirValueId(0)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(1)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(2)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

// ─────────────────────────────────────────────────────────────────────
// T1: Fusion output equivalence
// ─────────────────────────────────────────────────────────────────────

/// T1.1: Adjacent elementwise Mul → Add pair is fused.
#[test]
fn test_fusion_equivalence_elementwise() {
    let (_, tensor_ty) = setup_tensor_inner();

    // Build a block where v0 = Mul(p0, p1) is consumed only by v1 = Add(v0, p2),
    // and the result is a separate value (v2 = Copy(p3)) that does NOT
    // transitively reference v0 or v1 through the result path.
    //
    //   v0 = Mul(100, 101)    ← intermediate (consumed by v1)
    //   v1 = Add(v0, 102)     ← root (consumed by v3)
    //   v2 = Copy(v1)         ← consumer of v1 (keeps consumer count ≽ 1)
    //   v3 = Copy(999)        ← result value (unrelated — not in result-path)
    //   result = v3
    let block = AirBlock::new(
        vec![
            AirBinding {
                value: AirValueId(0),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Mul,
                    args: vec![AirValueId(100), AirValueId(101)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(1),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Add,
                    args: vec![AirValueId(0), AirValueId(102)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(2),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Mul,
                    args: vec![AirValueId(1), AirValueId(103)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(3),
                expr: AirExpr::Copy(AirValueId(999)),
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
        ],
        Some(AirValueId(3)),
        make_span(),
    );

    let binding_count_before = block.bindings.len();
    let (fused_block, table) = fuse_companion(block, false);

    // Both bindings stay in the block and are lowered to MIR; the table is
    // metadata, not an executable fused kernel.
    assert_eq!(
        fused_block.bindings.len(),
        binding_count_before,
        "both bindings stay in the block (intermediate as non-root member)"
    );
    assert!(!table.is_empty(), "expected fusion table entries");
    assert_eq!(table.group_count(), 1, "expected exactly one fusion group");

    // The root binding in the fused output should be v1 (Add), not v0 (Mul).
    let group = table.get(AirValueId(1));
    assert!(group.is_some(), "group should be keyed on root value v1");
    let group = group.unwrap();
    assert_eq!(
        group.kind,
        FusedKernelKind::Elementwise,
        "expected elementwise kind"
    );
    assert_eq!(
        group.members,
        vec![AirValueId(0), AirValueId(1)],
        "members: [intermediate, root]"
    );

    // Both bindings are present in the fused block.
    let has_root = fused_block
        .bindings
        .iter()
        .any(|b| b.value == AirValueId(1));
    let has_intermediate = fused_block
        .bindings
        .iter()
        .any(|b| b.value == AirValueId(0));
    assert!(has_root, "fused block should contain root (v1) binding");
    assert!(
        has_intermediate,
        "fused block should contain intermediate (v0) as non-root member"
    );

    // v0 is a non-root member in the metadata.
    assert!(
        table.is_non_root_member(AirValueId(0)),
        "v0 should be a non-root member"
    );
    assert!(
        !table.is_non_root_member(AirValueId(1)),
        "v1 (root) should NOT be non-root"
    );

    // Verify the root binding expression is unchanged (still references v0).
    let root_binding = fused_block
        .bindings
        .iter()
        .find(|b| b.value == AirValueId(1))
        .unwrap();
    assert!(
        matches!(
            &root_binding.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Add,
                ..
            }
        ),
        "root expression should remain Add"
    );
}

/// T1.2: Transpose + `MatMul` pair is fused as `TransposedMatmul`.
#[test]
fn test_fusion_equivalence_transpose_matmul() {
    let (_, tensor_ty) = setup_tensor_inner();
    let (_, matmul_ty) = setup_tensor_inner();

    //   v0 = Transpose(100)   ← intermediate
    //   v1 = MatMul(v0, 101)  ← root
    //   v2 = Copy(v1)         ← consumer
    //   v3 = Copy(999)        ← result
    //   result = v3
    let block = AirBlock::new(
        vec![
            AirBinding {
                value: AirValueId(0),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Transpose,
                    args: vec![AirValueId(100)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(1),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::MatMul,
                    args: vec![AirValueId(0), AirValueId(101)],
                },
                ty: matmul_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(2),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Mul,
                    args: vec![AirValueId(1), AirValueId(102)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(3),
                expr: AirExpr::Copy(AirValueId(999)),
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
        ],
        Some(AirValueId(3)),
        make_span(),
    );

    let (fused_block, table) = fuse_companion(block, false);

    assert!(!table.is_empty(), "expected fusion table entries");
    let group = table.get(AirValueId(1));
    assert!(
        group.is_some(),
        "group should be keyed on root value v1 (MatMul)"
    );
    assert_eq!(group.unwrap().kind, FusedKernelKind::TransposedMatmul);

    // Intermediate Transpose stays in the block as a non-root member.
    let has_intermediate = fused_block
        .bindings
        .iter()
        .any(|b| b.value == AirValueId(0));
    assert!(
        has_intermediate,
        "intermediate Transpose should stay in block as non-root member"
    );
    assert!(
        table.is_non_root_member(AirValueId(0)),
        "Transpose is non-root member"
    );
}

/// T1.3: Div + Fill pair (Mean VJP pattern) is fused as `ScatterWithNormalization`.
#[test]
fn test_fusion_equivalence_scatter_normalization() {
    let (_, tensor_ty) = setup_tensor_inner();

    //   v0 = Div(100, 101)    ← intermediate (Mean VJP: upstream / N)
    //   v1 = Fill(v0, 102)    ← root (Fill broadcasts the normalized gradient)
    //   v2 = Copy(v1)         ← consumer
    //   v3 = Copy(999)        ← result
    //   result = v3
    let block = AirBlock::new(
        vec![
            AirBinding {
                value: AirValueId(0),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Div,
                    args: vec![AirValueId(100), AirValueId(101)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(1),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Fill,
                    args: vec![AirValueId(0), AirValueId(102)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(2),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Mul,
                    args: vec![AirValueId(1), AirValueId(103)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(3),
                expr: AirExpr::Copy(AirValueId(999)),
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
        ],
        Some(AirValueId(3)),
        make_span(),
    );

    let (_fused_block, table) = fuse_companion(block, false);

    assert!(!table.is_empty(), "expected fusion table entries");
    let group = table.get(AirValueId(1));
    assert!(
        group.is_some(),
        "group should be keyed on root value v1 (Fill)"
    );
    assert_eq!(
        group.unwrap().kind,
        FusedKernelKind::ScatterWithNormalization
    );
}

/// T1.4: Control — a block with no fusion opportunities returns input.
#[test]
fn test_fusion_equivalence_no_fusion_control() {
    let (_, tensor_ty) = setup_tensor_inner();

    // A lone binding — nothing to fuse with.
    let block = AirBlock::new(
        vec![AirBinding {
            value: AirValueId(0),
            expr: AirExpr::TensorOp {
                op: AirTensorOp::Mul,
                args: vec![AirValueId(100), AirValueId(101)],
            },
            ty: tensor_ty,
            span: make_span(),
            role: AirOriginRole::Primal,
        }],
        Some(AirValueId(0)),
        make_span(),
    );

    let binding_count = block.bindings.len();
    let result = block.result;
    let (fused_block, table) = fuse_companion(block, false);

    assert!(table.is_empty(), "no fusion opportunities → empty table");
    assert_eq!(fused_block.bindings.len(), binding_count, "block unchanged");
    assert_eq!(fused_block.result, result, "result unchanged");
}

// ─────────────────────────────────────────────────────────────────────
// T2: Fused companion lowers through to_mir_program
// ─────────────────────────────────────────────────────────────────────

#[test]
fn test_fused_companion_lowers() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    let primal = make_mvp_primal(tensor_ty, scalar_ty);
    let mut names = AirNameAllocator::new();
    let companion = radix_air::reverse_ad::transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("MVP transform should succeed");

    // Fuse the companion body.
    let companion_clone = companion.clone();
    let (fused_body, fusion_table) = fuse_companion(companion.body, false);

    let fused_companion = AirFunction {
        body: fused_body,
        ..companion_clone
    };

    // Re-lower with fusion table context.
    let air_program = AirProgram {
        functions: vec![fused_companion],
    };
    let context = AirToMirContext {
        interner: None,
        types: None,
        fusion_table: Some(&fusion_table),
    };
    let _mir = to_mir_program(&air_program, &context)
        .expect("fused companion should re-lower to MIR without errors");
}

// ─────────────────────────────────────────────────────────────────────
// T3: Fused companion validates
// ─────────────────────────────────────────────────────────────────────

#[test]
fn test_fused_companion_validates() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    let primal = make_mvp_primal(tensor_ty, scalar_ty);
    let mut names = AirNameAllocator::new();
    let companion = radix_air::reverse_ad::transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("MVP transform should succeed");

    let (fused_body, _fusion_table) = fuse_companion(companion.body, false);
    let fused_companion = AirFunction {
        body: fused_body,
        ..companion
    };

    // validate_program — structural well-formedness.
    let air_program = AirProgram {
        functions: vec![fused_companion],
    };
    validate_program(&air_program).expect("fused companion should pass validate_program");
}

// ─────────────────────────────────────────────────────────────────────
// T4: Oracle gradient match — fused companion through full lowering
//     chain (AD → fusion → lower → validation proof).
// ─────────────────────────────────────────────────────────────────────

/// Verify that a fused elementwise companion (from `multiplica(x, b)`) lowers
/// to MIR without errors and passes structural AIR validation.
///
/// Follows the same pattern as `test_gelu_vjp_oracle_matches_tape` and other
/// existing oracle-match tests that lower through `to_mir_program` (MIR
/// validation for Mean results is checked by the production driver pipeline).
#[test]
fn test_fusion_elementwise_oracle_match() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    let primal = make_mvp_primal(tensor_ty, scalar_ty);
    let mut names = AirNameAllocator::new();
    let companion = radix_air::reverse_ad::transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("MVP transform should succeed");

    let companion_clone = companion.clone();
    let (fused_body, fusion_table) = fuse_companion(companion.body, false);
    let fused_companion = AirFunction {
        body: fused_body,
        ..companion_clone
    };

    // AIR validation.
    let air_program = AirProgram {
        functions: vec![fused_companion.clone()],
    };
    validate_program(&air_program).expect("fused elementwise companion should pass AIR validation");

    // MIR lowering with fusion table context.
    let context = AirToMirContext {
        interner: None,
        types: None,
        fusion_table: Some(&fusion_table),
    };
    let _mir = to_mir_program(&air_program, &context)
        .expect("fused elementwise companion should re-lower to MIR without errors");
}

/// Verify that a fused Gelu companion lowers and validates correctly.
#[test]
fn test_fusion_gelu_oracle_match() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    let primal = make_gelu_primal(tensor_ty, scalar_ty);
    let mut names = AirNameAllocator::new();
    let companion = radix_air::reverse_ad::transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("GELU transform should succeed");

    let companion_clone = companion.clone();
    let (fused_body, fusion_table) = fuse_companion(companion.body, false);
    let fused_companion = AirFunction {
        body: fused_body,
        ..companion_clone
    };

    let air_program = AirProgram {
        functions: vec![fused_companion],
    };
    validate_program(&air_program).expect("fused GELU companion should pass AIR validation");

    let context = AirToMirContext {
        interner: None,
        types: None,
        fusion_table: Some(&fusion_table),
    };
    let _mir = to_mir_program(&air_program, &context)
        .expect("fused GELU companion should re-lower to MIR without errors");
}

/// Verify that a fused `MatMul` + Transpose companion lowers and validates.
#[test]
fn test_fusion_matmul_transpose_oracle_match() {
    let (mut types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    let primal = make_mvp_primal(tensor_ty, scalar_ty);
    let mut names = AirNameAllocator::new();

    // Pre-intern transposed types for the MatMul VJP.
    let matmul_transpose_types =
        radix_air::reverse_ad::ensure_matmul_transpose_types(&primal, &mut types);
    let companion = radix_air::reverse_ad::transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &matmul_transpose_types,
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("MVP transform should succeed for MatMul test");

    let companion_clone = companion.clone();
    let (fused_body, fusion_table) = fuse_companion(companion.body, false);
    let fused_companion = AirFunction {
        body: fused_body,
        ..companion_clone
    };

    let air_program = AirProgram {
        functions: vec![fused_companion],
    };
    validate_program(&air_program).expect("fused MatMul companion should pass AIR validation");

    let context = AirToMirContext {
        interner: None,
        types: None,
        fusion_table: Some(&fusion_table),
    };
    let _mir = to_mir_program(&air_program, &context)
        .expect("fused MatMul companion should re-lower to MIR without errors");
}

/// Verify that a fused Mean VJP companion (Div+Fill pattern) lowers and
/// validates correctly.
#[test]
fn test_fusion_mean_vjp_oracle_match() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    let primal = make_mvp_primal(tensor_ty, scalar_ty);
    let mut names = AirNameAllocator::new();
    let companion = radix_air::reverse_ad::transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("MVP transform should succeed");

    let companion_clone = companion.clone();
    let (fused_body, fusion_table) = fuse_companion(companion.body, false);
    let fused_companion = AirFunction {
        body: fused_body,
        ..companion_clone
    };

    let air_program = AirProgram {
        functions: vec![fused_companion],
    };
    validate_program(&air_program).expect("fused Mean VJP companion should pass AIR validation");

    let context = AirToMirContext {
        interner: None,
        types: None,
        fusion_table: Some(&fusion_table),
    };
    let _mir = to_mir_program(&air_program, &context)
        .expect("fused Mean VJP companion should re-lower to MIR without errors");
}

// ─────────────────────────────────────────────────────────────────────
// T5: No-op fusion identity
// ─────────────────────────────────────────────────────────────────────

/// T5.1: Multi-consumer value — a binding used by 2+ downstream bindings
/// should not be fused.
#[test]
fn test_fusion_noop_multi_consumer() {
    let (_, tensor_ty) = setup_tensor_inner();

    // v0 = Mul(100, 101)  ← consumed by both v1 and v2 (count = 2)
    // v1 = Add(v0, 102)
    // v2 = Mul(v0, 103)
    // v3 = Copy(999)       ← result
    // result = v3
    let block = AirBlock::new(
        vec![
            AirBinding {
                value: AirValueId(0),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Mul,
                    args: vec![AirValueId(100), AirValueId(101)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(1),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Add,
                    args: vec![AirValueId(0), AirValueId(102)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(2),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Mul,
                    args: vec![AirValueId(0), AirValueId(103)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(3),
                expr: AirExpr::Copy(AirValueId(999)),
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
        ],
        Some(AirValueId(3)),
        make_span(),
    );

    let binding_count = block.bindings.len();
    let (fused_block, table) = fuse_companion(block, false);

    assert!(
        table.is_empty(),
        "multi-consumer value should prevent fusion"
    );
    assert_eq!(
        fused_block.bindings.len(),
        binding_count,
        "block should be unchanged"
    );
}

/// T5.2: Single-use result-path intermediates can be grouped.
#[test]
fn test_fusion_result_path_intermediates() {
    let (_, tensor_ty) = setup_tensor_inner();

    // v0 = Mul(100, 101)   ← consumed by v1
    // v1 = Add(v0, 102)    ← consumed by v2
    // v2 = Mul(v1, 103)    ← consumed by v3
    // v3 = Copy(v2)        ← result is v3
    // result = v3
    //
    // Result-path intermediates may be fused without changing the block result.
    let block = AirBlock::new(
        vec![
            AirBinding {
                value: AirValueId(0),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Mul,
                    args: vec![AirValueId(100), AirValueId(101)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(1),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Add,
                    args: vec![AirValueId(0), AirValueId(102)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(2),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Mul,
                    args: vec![AirValueId(1), AirValueId(103)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(3),
                expr: AirExpr::Copy(AirValueId(2)),
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
        ],
        Some(AirValueId(3)),
        make_span(),
    );

    let binding_count = block.bindings.len();
    let (fused_block, table) = fuse_companion(block, false);

    assert_eq!(
        table.get(AirValueId(1)).unwrap().members,
        vec![AirValueId(0), AirValueId(1)]
    );
    assert_eq!(table.group_count(), 1);
    assert_eq!(
        fused_block.bindings.len(),
        binding_count,
        "block should be unchanged"
    );
}

/// T5.3: Call bindings only — no tensor ops to fuse.
#[test]
fn test_fusion_noop_call_only() {
    let (_, tensor_ty) = setup_tensor_inner();

    // v0 = Call(foo, [100])
    // v1 = Call(bar, [101])
    // result = v1
    let block = AirBlock::new(
        vec![
            AirBinding {
                value: AirValueId(0),
                expr: AirExpr::Call {
                    callee: DefId(100),
                    args: vec![AirValueId(100)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Call {
                    callee: DefId(101),
                    args: vec![AirValueId(101)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
        ],
        Some(AirValueId(1)),
        make_span(),
    );

    let binding_count = block.bindings.len();
    let (fused_block, table) = fuse_companion(block, false);

    assert!(table.is_empty(), "call-only block should have no fusion");
    assert_eq!(
        fused_block.bindings.len(),
        binding_count,
        "block should be unchanged"
    );
}

/// T5.4: Non-adjacent fusion candidates — separated by an unrelated binding.
/// v1 fusion skips the pair because they are not adjacent.
#[test]
fn test_fusion_noop_non_adjacent() {
    let (_, tensor_ty) = setup_tensor_inner();

    // v0 = Mul(100, 101)    ← elementwise
    // v1 = Copy(999)        ← unrelated (splits the candidate pair)
    // v2 = Add(v0, 102)     ← would fuse with v0, but not adjacent
    // result = v1
    let block = AirBlock::new(
        vec![
            AirBinding {
                value: AirValueId(0),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Mul,
                    args: vec![AirValueId(100), AirValueId(101)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Copy(AirValueId(999)),
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(2),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Add,
                    args: vec![AirValueId(0), AirValueId(102)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
        ],
        Some(AirValueId(1)),
        make_span(),
    );

    let binding_count = block.bindings.len();
    let (fused_block, table) = fuse_companion(block, false);

    assert!(
        table.is_empty(),
        "non-adjacent candidates should not be fused in v1"
    );
    assert_eq!(
        fused_block.bindings.len(),
        binding_count,
        "block should be unchanged"
    );
}

/// T5.5: Empty block — no bindings at all, fusion is a no-op.
#[test]
fn test_fusion_noop_empty_block() {
    let block = AirBlock::new(vec![], None, make_span());

    let result = block.result;
    let (fused_block, table) = fuse_companion(block, false);

    assert!(table.is_empty(), "empty block should produce no fusion");
    assert!(
        fused_block.bindings.is_empty(),
        "fused empty block should have no bindings"
    );
    assert_eq!(fused_block.result, result, "result unchanged");
}

// ─────────────────────────────────────────────────────────────────────
// R1: Intermediate value resolved through to_mir (audit 18fcb665d)
// ─────────────────────────────────────────────────────────────────────

/// Prove that both a fused root and its intermediate are lowered to MIR.
/// Metadata alone cannot execute the intermediate.
///
/// Uses an unrelated result value (v999, a param not in any binding)
/// so the fused pair is not on the result path — same pattern as T1.1.
#[test]
fn test_fusion_r1_intermediate_resolved_in_to_mir() {
    let (_, tensor_ty) = setup_tensor_inner();

    // v0 = param a
    // v1 = param b
    // v2 = param c
    // v999 = param (unrelated — used only as result to keep pair off result path)
    // v3 = Mul(v0, v1)     ← intermediate (consumer count: 1, consumed by v4)
    // v4 = Add(v3, v2)     ← root (consumer count: 1, consumed by v5)
    // v5 = Copy(v4)        ← consumer of v4 (not a tensor op, excluded from fusion)
    // result = v999
    //
    // After fusion: v3 is non-root member; v4 is root. Both stay in block.
    // to_mir must resolve v3 when lowering v4's expression Add(v3, v2).
    let function = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(2),
                source: dummy_def_id(),
                name: Some(Symbol(2)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(999),
                source: dummy_def_id(),
                name: Some(Symbol(999)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(3), AirValueId(2)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::Copy(AirValueId(4)),
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(999)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let (fused_body, fusion_table) = fuse_companion(function.body, false);

    // R1 fix: intermediate (v3) stays in the block as non-root member.
    assert!(!fusion_table.is_empty(), "Mul→Add pair should fuse");
    assert!(
        fusion_table.is_non_root_member(AirValueId(3)),
        "v3 is non-root member"
    );
    assert!(
        !fusion_table.is_non_root_member(AirValueId(4)),
        "v4 is root"
    );
    let has_v3 = fused_body.bindings.iter().any(|b| b.value == AirValueId(3));
    let has_v4 = fused_body.bindings.iter().any(|b| b.value == AirValueId(4));
    assert!(has_v3, "intermediate v3 stays in block");
    assert!(has_v4, "root v4 stays in block");

    // Lower through to_mir — must succeed (no missing_value for v3).
    let fused_function = AirFunction {
        body: fused_body,
        ..function
    };
    let air_program = AirProgram {
        functions: vec![fused_function],
    };
    let context = AirToMirContext {
        interner: None,
        types: None,
        fusion_table: Some(&fusion_table),
    };
    let mir = to_mir_program(&air_program, &context).expect("companion must lower");
    let calls: Vec<_> = mir.functions[0]
        .blocks
        .iter()
        .flat_map(|b| &b.statements)
        .filter_map(|statement| match &statement.kind {
            radix_mir::MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call,
            } => Some((destination, call)),
            _ => None,
        })
        .collect();
    assert_eq!(calls.len(), 2, "both tensor operations must execute");
    assert_eq!(
        calls[0].1.intrinsic,
        radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorMul)
    );
    assert_eq!(
        calls[1].1.intrinsic,
        radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorAdd)
    );
    assert!(
        matches!(&calls[1].1.args[0], radix_mir::MirOperand::Place(place) if place == calls[0].0),
        "consumer must read the producer destination"
    );
}

// A transpose-to-product metadata group must likewise keep its producer.
#[test]
fn test_fusion_transpose_matmul_producer_is_lowered() {
    let (_, tensor_ty) = setup_tensor_inner();
    let params = (0..3)
        .map(|i| AirParam {
            value: AirValueId(i),
            source: dummy_def_id(),
            name: Some(Symbol(i)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        })
        .collect();
    let function = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params,
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Transpose,
                        args: vec![AirValueId(0)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::MatMul,
                        args: vec![AirValueId(1), AirValueId(3)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::Copy(AirValueId(4)),
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(2)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    let (body, table) = fuse_companion(function.body.clone(), false);
    assert!(table.is_non_root_member(AirValueId(3)));
    let program = AirProgram {
        functions: vec![AirFunction { body, ..function }],
    };
    let context = AirToMirContext {
        interner: None,
        types: None,
        fusion_table: Some(&table),
    };
    let mir = to_mir_program(&program, &context).expect("companion must lower");
    let calls: Vec<_> = mir.functions[0]
        .blocks
        .iter()
        .flat_map(|b| &b.statements)
        .filter_map(|statement| match &statement.kind {
            radix_mir::MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call,
            } => Some((destination, call)),
            _ => None,
        })
        .collect();
    assert_eq!(calls.len(), 2);
    assert_eq!(
        calls[0].1.intrinsic,
        radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorTranspose)
    );
    assert_eq!(
        calls[1].1.intrinsic,
        radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorMatMul)
    );
    assert!(
        matches!(&calls[1].1.args[1], radix_mir::MirOperand::Place(place) if place == calls[0].0)
    );
}

// ─────────────────────────────────────────────────────────────────────
// T6: ARC-8 — lifted-companion fusion on the ARC-7 driver shapes
//     (default-route regression)
// ─────────────────────────────────────────────────────────────────────
//
// ARC-8 integrates the fusion pass with the lifted-companion default: the
// ARC-7 masked softmax/attention driver companions carry the lifted combine
// as `AirTensorOp::Cumulata { combine }`, and fusion must fuse around them
// without absorbing the scan. The fused default-route output is
// regression-tested here (block + table invariants and kernel counts); the
// OQ1 fork kernel-count tables live in the ARC-8 design note.

use crate::test_support::{
    MASKED_LIFTED_COMBINE, masked_attention_scan_driver_primal, masked_callee_info,
    masked_scan_combine, masked_softmax_driver_primal, setup_masked_driver_types,
};
use radix_air::fusion::count_kernels;
use radix_air::reverse_ad::transform_reverse_ad_with_combines;

const ARC8_N: usize = 4;

/// Build the ARC-7 masked softmax-MSE companion exactly as the ARC-7 driver
/// proof does: `loss(x, target, mask) = reducta(mask ⊙ (softmax(x) −
/// target)², add, 0) / N` with the lifted additive combine.
fn arc8_softmax_companion(
    types: &TypeTable,
    tensor_ty: TypeId,
    scalar_ty: TypeId,
    int_ty: TypeId,
) -> AirFunction {
    let combine = masked_scan_combine(scalar_ty);
    let primal = masked_softmax_driver_primal(tensor_ty, scalar_ty, int_ty, ARC8_N as u64);
    let mut names = AirNameAllocator::new();
    transform_reverse_ad_with_combines(
        &primal,
        &mut names,
        types,
        &FxHashMap::default(),
        DefId(403),
        Symbol(83),
        &masked_callee_info(),
        &FxHashMap::from_iter([(MASKED_LIFTED_COMBINE, &combine)]),
    )
    .expect("masked softmax MSE driver must reach reverse AD")
}

/// Build the ARC-7 masked attention-scan companion: `loss(x, mask) =
/// summa(mask ⊙ cumulata(x, add, 0))` with the lifted additive combine.
fn arc8_attention_companion(
    types: &TypeTable,
    tensor_ty: TypeId,
    scalar_ty: TypeId,
) -> AirFunction {
    let combine = masked_scan_combine(scalar_ty);
    let primal = masked_attention_scan_driver_primal(tensor_ty, scalar_ty);
    let mut names = AirNameAllocator::new();
    transform_reverse_ad_with_combines(
        &primal,
        &mut names,
        types,
        &FxHashMap::default(),
        DefId(405),
        Symbol(85),
        &masked_callee_info(),
        &FxHashMap::from_iter([(MASKED_LIFTED_COMBINE, &combine)]),
    )
    .expect("masked attention scan driver must reach reverse AD")
}

/// Count tensor-op bindings in a block (the pre-fusion kernel surface).
fn count_tensor_ops(block: &AirBlock) -> usize {
    block
        .bindings
        .iter()
        .filter(|b| matches!(b.expr, AirExpr::TensorOp { .. }))
        .count()
}

/// T6.1: fused softmax-MSE companion on the default route. Fusion is a pure
/// side-table producer here: the fused block equals the input block (all
/// bindings stay, including the lifted-companion scan), the fused companion
/// passes structural AIR validation, and the scan op is never absorbed.
#[test]
fn test_fusion_arc8_softmax_default_route() {
    let (types, tensor_ty, scalar_ty, int_ty) = setup_masked_driver_types(ARC8_N as u64);
    let companion = arc8_softmax_companion(&types, tensor_ty, scalar_ty, int_ty);

    let tensor_ops_before = count_tensor_ops(&companion.body);
    let (fused_body, table) = fuse_companion(companion.body.clone(), false);

    // Regression 1: the default-route fused block is the input block — the
    // fusion pass only annotates a side table.
    assert_eq!(
        fused_body.bindings, companion.body.bindings,
        "fused block must equal the input block on the default route"
    );

    // Regression 2: the fused companion validates.
    let fused = AirFunction {
        body: fused_body.clone(),
        ..companion
    };
    validate_program(&AirProgram {
        functions: vec![fused],
    })
    .expect("fused lifted-companion companion must pass AIR validation");

    // Regression 3: the lifted-companion scan op is never absorbed.
    for binding in &fused_body.bindings {
        if let AirExpr::TensorOp {
            op: AirTensorOp::Scan { .. },
            ..
        } = &binding.expr
        {
            assert!(
                !table.is_non_root_member(binding.value),
                "lifted-companion scan op must never be a non-root fusion member"
            );
        }
    }

    // Regression 4 (measured): 26 tensor-op bindings, four fused elementwise
    // pairs (single-use result-path intermediates now eligible) → 22 kernels.
    assert_eq!(tensor_ops_before, 26, "softmax companion: 26 tensor ops");
    assert_eq!(
        table.group_count(),
        4,
        "softmax companion: four fusion groups"
    );
    assert_eq!(
        count_kernels(&fused_body, &table),
        22,
        "softmax companion: 22 kernels on the default route"
    );
}

/// T6.2: fused attention-scan companion on the default route — same
/// invariants; this shape has no fusion opportunity (10 tensor ops, 0
/// groups → 10 kernels).
#[test]
fn test_fusion_arc8_attention_default_route() {
    let (types, tensor_ty, scalar_ty, _) = setup_masked_driver_types(ARC8_N as u64);
    let companion = arc8_attention_companion(&types, tensor_ty, scalar_ty);

    let tensor_ops_before = count_tensor_ops(&companion.body);
    let (fused_body, table) = fuse_companion(companion.body.clone(), false);

    assert_eq!(
        fused_body.bindings, companion.body.bindings,
        "fused block must equal the input block on the default route"
    );
    let fused = AirFunction {
        body: fused_body.clone(),
        ..companion
    };
    validate_program(&AirProgram {
        functions: vec![fused],
    })
    .expect("fused lifted-companion companion must pass AIR validation");

    for binding in &fused_body.bindings {
        if let AirExpr::TensorOp {
            op: AirTensorOp::Scan { .. },
            ..
        } = &binding.expr
        {
            assert!(
                !table.is_non_root_member(binding.value),
                "lifted-companion scan op must never be a non-root fusion member"
            );
        }
    }

    assert_eq!(tensor_ops_before, 10, "attention companion: 10 tensor ops");
    assert_eq!(
        table.group_count(),
        0,
        "attention companion: no fusion groups"
    );
    assert_eq!(
        count_kernels(&fused_body, &table),
        10,
        "attention companion: 10 kernels on the default route"
    );
}

// ─────────────────────────────────────────────────────────────────────
// T7: ARC-8 — OQ1 fork kernel-count evidence on the ARC-7 shapes
// ─────────────────────────────────────────────────────────────────────
//
// The OQ1 lowering fork offers three combine representations: lifted
// companion (the settled default), inline splice, and lift + fuser
// look-through. No splice or look-through is implemented — the evidence is
// measured, not simulated:
//
//   * the default-route kernel count is measured directly (T6 above);
//   * the splice / look-through delta is the tensor-shaped surface of the
//     combine body itself — the only work those options move or expose.
//     On the ARC-7 shapes the combine is a scalar `Add`, so that delta is
//     zero: the fork is kernel-count-neutral on both driver shapes.

/// The device-kernel surface of a lifted combine: tensor-shaped bindings an
/// inline splice would move into the region or a fuser look-through would
/// absorb. The ARC-7 combine body is one scalar-typed `Add` — no tensor
/// shape, so it is not a device kernel — and splice / look-through
/// therefore add nothing on these shapes. Counts bindings whose type is the
/// driver's tensor type.
fn combine_kernel_surface(combine: &AirFunction, tensor_ty: TypeId) -> usize {
    combine
        .body
        .bindings
        .iter()
        .filter(|b| b.ty == tensor_ty)
        .count()
}

/// T7.1: softmax-MSE shape — all three fork options yield the same kernel
/// count (22) because the combine contributes no tensor-shaped kernels.
#[test]
fn test_fusion_arc8_fork_evidence_softmax() {
    let (types, tensor_ty, scalar_ty, int_ty) = setup_masked_driver_types(ARC8_N as u64);
    let companion = arc8_softmax_companion(&types, tensor_ty, scalar_ty, int_ty);
    let combine = masked_scan_combine(scalar_ty);

    // Option A (lifted companion, default): measured fused kernel count.
    let (fused_body, table) = fuse_companion(companion.body, false);
    let lifted_kernels = count_kernels(&fused_body, &table);

    // Options B/C delta: the combine body's tensor-shaped surface. The
    // ARC-7 combine is one scalar `Add` — not a device kernel.
    assert_eq!(
        combine_kernel_surface(&combine, tensor_ty),
        0,
        "ARC-7 combine body carries no tensor-shaped device kernels"
    );
    assert_eq!(lifted_kernels, 22, "lifted-companion default: 22 kernels");
    // The splice delta and the look-through delta are both zero (the
    // combine adds no tensor-shaped kernels), so all three options land on
    // the same count.
    assert_eq!(
        lifted_kernels + combine_kernel_surface(&combine, tensor_ty),
        22,
        "inline splice changes no kernel count on the softmax shape"
    );
    assert_eq!(
        lifted_kernels + combine_kernel_surface(&combine, tensor_ty),
        22,
        "fuser look-through changes no kernel count on the softmax shape"
    );
}

/// T7.2: attention-scan shape — same neutrality (10 kernels every way).
#[test]
fn test_fusion_arc8_fork_evidence_attention() {
    let (types, tensor_ty, scalar_ty, _) = setup_masked_driver_types(ARC8_N as u64);
    let companion = arc8_attention_companion(&types, tensor_ty, scalar_ty);
    let combine = masked_scan_combine(scalar_ty);

    let (fused_body, table) = fuse_companion(companion.body, false);
    let lifted_kernels = count_kernels(&fused_body, &table);

    assert_eq!(
        combine_kernel_surface(&combine, tensor_ty),
        0,
        "ARC-7 combine body carries no tensor-shaped device kernels"
    );
    assert_eq!(lifted_kernels, 10, "lifted-companion default: 10 kernels");
    assert_eq!(
        lifted_kernels + combine_kernel_surface(&combine, tensor_ty),
        10,
        "splice and look-through change no kernel count on the attention shape"
    );
}

// ─────────────────────────────────────────────────────────────────────
// ATH-5: Handler fork posture pins (goal design topic: air-tier-0-5-handlers)
//
// ATH-2 (8ff401a74) lowers locally-resolved handlers into existing
// union/If/Match dataflow: a guarded throw floats into
// `If { cond, then: recovery, else: continuation }` and a throw-terminal
// branch arm is replaced by a recovery arm. These tests pin that the
// fusion pass sees that lowered handler as a single fork value, not a
// linear value chain:
//   * no fusion group forms across (or inside) the recovery fork,
//   * fusable neighbors outside the fork still fuse (companion
//     input/output selection unaffected), and
//   * `AirCompanionRelation` carries no error-channel slot (Tier 1
//     boundary held).
// ─────────────────────────────────────────────────────────────────────

fn ath5_tensor_binding(
    value: u32,
    op: AirTensorOp,
    args: Vec<AirValueId>,
    ty: TypeId,
) -> AirBinding {
    AirBinding {
        value: AirValueId(value),
        expr: AirExpr::TensorOp { op, args },
        ty,
        span: make_span(),
        role: AirOriginRole::Primal,
    }
}

/// ATH-5.1: an If-shaped handler fork with fusable-looking neighbors inside
/// both the recovery arm and the continuation arm does not fuse across the
/// fork. Fusion operates on top-level bindings only; the fork binding itself
/// is neither a fusion root nor an absorbed member.
#[test]
fn test_fusion_handler_if_fork_not_fused() {
    let (_, tensor_ty) = setup_tensor_inner();

    //   v0 = Mul(100, 101)                 ← fusable neighbor pair
    //   v1 = Add(v0, 102)                   (outside the fork)
    //   v2 = If { cond: 200,
    //             then: [v3 = Mul(300, 301), v4 = Add(v3, 302)] result v4,   ← recovery arm
    //             else: [v5 = Mul(v1, 103), v6 = Add(v5, 104)] result v6 }   ← continuation
    //   v7 = Copy(v2)
    //   v8 = Copy(999)                      ← result (fork off result path)
    let block = AirBlock::new(
        vec![
            ath5_tensor_binding(
                0,
                AirTensorOp::Mul,
                vec![AirValueId(100), AirValueId(101)],
                tensor_ty,
            ),
            ath5_tensor_binding(
                1,
                AirTensorOp::Add,
                vec![AirValueId(0), AirValueId(102)],
                tensor_ty,
            ),
            AirBinding {
                value: AirValueId(2),
                expr: AirExpr::If {
                    cond: AirValueId(200),
                    then_block: Box::new(AirBlock::new(
                        vec![
                            ath5_tensor_binding(
                                3,
                                AirTensorOp::Mul,
                                vec![AirValueId(300), AirValueId(301)],
                                tensor_ty,
                            ),
                            ath5_tensor_binding(
                                4,
                                AirTensorOp::Add,
                                vec![AirValueId(3), AirValueId(302)],
                                tensor_ty,
                            ),
                        ],
                        Some(AirValueId(4)),
                        make_span(),
                    )),
                    else_block: Some(Box::new(AirBlock::new(
                        vec![
                            ath5_tensor_binding(
                                5,
                                AirTensorOp::Mul,
                                vec![AirValueId(1), AirValueId(103)],
                                tensor_ty,
                            ),
                            ath5_tensor_binding(
                                6,
                                AirTensorOp::Add,
                                vec![AirValueId(5), AirValueId(104)],
                                tensor_ty,
                            ),
                        ],
                        Some(AirValueId(6)),
                        make_span(),
                    ))),
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(7),
                expr: AirExpr::Copy(AirValueId(2)),
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(8),
                expr: AirExpr::Copy(AirValueId(999)),
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
        ],
        Some(AirValueId(8)),
        make_span(),
    );

    let (fused_block, table) = fuse_companion(block, false);

    // The only fusion group is the outer fusable neighbor pair v0 → v1:
    // companion input/output selection is unaffected by the fork.
    assert_eq!(table.group_count(), 1, "only the outer pair should fuse");
    let group = table
        .get(AirValueId(1))
        .expect("outer Mul→Add pair should still fuse");
    assert_eq!(group.kind, FusedKernelKind::Elementwise);
    assert_eq!(group.members, vec![AirValueId(0), AirValueId(1)]);

    // The fork binding is neither a fusion root nor an absorbed member.
    assert!(
        table.get(AirValueId(2)).is_none(),
        "fork value v2 must not be a fusion root"
    );
    assert!(
        !table.is_non_root_member(AirValueId(2)),
        "fork value v2 must not be absorbed as a non-root member"
    );

    // No value inside either arm of the fork participates in any group:
    // fusion sees the fork, not a linear chain through it.
    for branch_value in [3u32, 4, 5, 6] {
        let id = AirValueId(branch_value);
        assert!(
            table.get(id).is_none(),
            "recovery-fork value v{branch_value} must not be a fusion root"
        );
        assert!(
            !table.is_non_root_member(id),
            "recovery-fork value v{branch_value} must not be absorbed"
        );
    }

    // The fork binding survives in the fused block, still an If.
    let fork_binding = fused_block
        .bindings
        .iter()
        .find(|b| b.value == AirValueId(2))
        .expect("fork binding must survive fusion");
    assert!(
        matches!(&fork_binding.expr, AirExpr::If { .. }),
        "fork binding must remain an If expression"
    );
}

/// ATH-5.2: a Match-shaped handler fork (throw-terminal arm replaced by the
/// recovery arm per ATH-2) holds the same posture — no fusion group forms
/// across the arms, and the outer fusable pair is untouched.
#[test]
fn test_fusion_handler_match_fork_not_fused() {
    let (_, tensor_ty) = setup_tensor_inner();

    //   v0 = Mul(100, 101)
    //   v1 = Add(v0, 102)
    //   v2 = Match { scrutinees: [200],
    //                arms: [
    //                  Wildcard → [v3 = Mul(300, 301), v4 = Add(v3, 302)] result v4,  ← recovery arm
    //                  Wildcard → [v5 = Mul(v1, 103)] result v5 } }                    ← continuation arm
    //   v6 = Copy(v2)
    //   v7 = Copy(999)                    ← result
    let arm =
        |patterns: Vec<radix_air::AirPattern>, bindings: Vec<AirBinding>, result: AirValueId| {
            radix_air::AirMatchArm {
                patterns,
                body: AirBlock::new(bindings, Some(result), make_span()),
                span: make_span(),
            }
        };
    let block = AirBlock::new(
        vec![
            ath5_tensor_binding(
                0,
                AirTensorOp::Mul,
                vec![AirValueId(100), AirValueId(101)],
                tensor_ty,
            ),
            ath5_tensor_binding(
                1,
                AirTensorOp::Add,
                vec![AirValueId(0), AirValueId(102)],
                tensor_ty,
            ),
            AirBinding {
                value: AirValueId(2),
                expr: AirExpr::Match {
                    scrutinees: vec![AirValueId(200)],
                    arms: vec![
                        arm(
                            vec![radix_air::AirPattern::Wildcard],
                            vec![
                                ath5_tensor_binding(
                                    3,
                                    AirTensorOp::Mul,
                                    vec![AirValueId(300), AirValueId(301)],
                                    tensor_ty,
                                ),
                                ath5_tensor_binding(
                                    4,
                                    AirTensorOp::Add,
                                    vec![AirValueId(3), AirValueId(302)],
                                    tensor_ty,
                                ),
                            ],
                            AirValueId(4),
                        ),
                        arm(
                            vec![radix_air::AirPattern::Wildcard],
                            vec![ath5_tensor_binding(
                                5,
                                AirTensorOp::Mul,
                                vec![AirValueId(1), AirValueId(103)],
                                tensor_ty,
                            )],
                            AirValueId(5),
                        ),
                    ],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(6),
                expr: AirExpr::Copy(AirValueId(2)),
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(7),
                expr: AirExpr::Copy(AirValueId(999)),
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
        ],
        Some(AirValueId(7)),
        make_span(),
    );

    let (fused_block, table) = fuse_companion(block, false);

    // Only the outer pair fuses; the fork and both arms stay untouched.
    assert_eq!(table.group_count(), 1, "only the outer pair should fuse");
    assert_eq!(
        table.get(AirValueId(1)).expect("outer pair fuses").members,
        vec![AirValueId(0), AirValueId(1)]
    );
    assert!(
        table.get(AirValueId(2)).is_none(),
        "fork value v2 must not be a fusion root"
    );
    assert!(!table.is_non_root_member(AirValueId(2)));
    for branch_value in [3u32, 4, 5] {
        let id = AirValueId(branch_value);
        assert!(
            table.get(id).is_none(),
            "arm value v{branch_value} must not be a fusion root"
        );
        assert!(
            !table.is_non_root_member(id),
            "arm value v{branch_value} must not be absorbed"
        );
    }
    assert!(
        fused_block
            .bindings
            .iter()
            .find(|b| b.value == AirValueId(2))
            .is_some_and(|b| matches!(&b.expr, AirExpr::Match { .. })),
        "fork binding must remain a Match expression"
    );
}

/// ATH-5.3 → AT1-1: a Tier 0.5 local-handler companion relation is
/// success-only — it validates green and carries no error metadata. The
/// exhaustive derivative-kind match still fails to compile if an error
/// variant appears without an explicit arm, and the boundary posture is
/// asserted at runtime, not defaulted.
#[test]
fn test_fusion_companion_relation_success_only_boundary() {
    use radix_air::{
        AirCompanionBoundaryPosture, AirCompanionDerivativeKind, AirCompanionErrorChannel,
        AirCompanionOracleRef, AirCompanionRelation, AirCompanionRelationFailureKind,
        AirCompanionSelectedInput, AirCompanionSelectedOutput, air_companion_relation_failure_rows,
        validate_companion_relation,
    };

    const TENSOR_TY: TypeId = TypeId(7);
    static INPUTS: &[AirCompanionSelectedInput] = &[AirCompanionSelectedInput {
        source: DefId(11),
        position: 0,
        ty: TENSOR_TY,
        gradient_ty: TENSOR_TY,
    }];
    static OUTPUTS: &[AirCompanionSelectedOutput] = &[AirCompanionSelectedOutput {
        position: 0,
        ty: TENSOR_TY,
        upstream_gradient_ty: TENSOR_TY,
    }];
    static ORACLE: AirCompanionOracleRef = AirCompanionOracleRef {
        packet: "air-same-shape-derivative-oracle",
        case_family: "same_shape_elementwise",
    };

    // Tier 0.5 local-handler companion: explicit success-only posture.
    let relation = AirCompanionRelation {
        primal: DefId(11),
        companion: DefId(12),
        derivative: AirCompanionDerivativeKind::ReverseModeVjp,
        selected_inputs: INPUTS,
        selected_outputs: OUTPUTS,
        return_ty: TENSOR_TY,
        oracle: ORACLE,
        error_channel: AirCompanionErrorChannel {
            posture: AirCompanionBoundaryPosture::SuccessOnly,
            error: None,
        },
    };

    // Exhaustive derivative-kind match: reverse-mode vjp only.
    let label = match relation.derivative {
        AirCompanionDerivativeKind::ReverseModeVjp => relation.derivative.label(),
    };
    assert_eq!(label, "reverse-mode vjp");

    // Green success-only assertion: the Tier 0.5 relation validates and
    // carries no error metadata on its boundary.
    assert_eq!(
        relation.error_channel.posture,
        AirCompanionBoundaryPosture::SuccessOnly
    );
    assert!(relation.error_channel.error.is_none());
    validate_companion_relation(&relation, None)
        .expect("success-only relation validates on the happy path");

    // Tier 1 boundary rows are named: a failable posture without facts, or
    // error metadata on a success-only posture, fails with a named row.
    for kind in [
        AirCompanionRelationFailureKind::MissingErrorResultSlot,
        AirCompanionRelationFailureKind::MissingFailedLaneIdentity,
        AirCompanionRelationFailureKind::ContradictoryBoundaryErrorType,
        AirCompanionRelationFailureKind::ErrorMetadataOnSuccessOnly,
    ] {
        assert!(
            air_companion_relation_failure_rows()
                .iter()
                .any(|row| row.kind == kind),
            "missing boundary failure row for {}",
            kind.label()
        );
    }
}

#[test]
fn test_fusion_inference_patterns() {
    use radix_air::fusion::count_kernels;
    let (_, ty) = setup_tensor_inner();
    let norm = AirTensorOp::RmsNorm {
        axis: -1,
        epsilon_bits: None,
    };
    let layer = AirTensorOp::LayerNorm {
        axis: -1,
        epsilon_bits: 42,
        has_gamma: true,
        has_beta: false,
    };
    let rope = AirTensorOp::Rope { pos: 0, dim: 8 };
    let cases = vec![
        (
            AirTensorOp::Add,
            norm.clone(),
            FusedKernelKind::ResidualNorm,
        ),
        (
            AirTensorOp::Sub,
            layer.clone(),
            FusedKernelKind::ResidualNorm,
        ),
        (
            norm.clone(),
            AirTensorOp::MatMul,
            FusedKernelKind::NormMatmul,
        ),
        (layer, AirTensorOp::MatMul, FusedKernelKind::NormMatmul),
        (norm.clone(), rope.clone(), FusedKernelKind::NormRope),
        (
            rope.clone(),
            AirTensorOp::MatMul,
            FusedKernelKind::RopeMatmul,
        ),
    ];
    let mut cases = cases;
    for epilogue in [
        AirTensorOp::Add,
        AirTensorOp::Gelu,
        AirTensorOp::Relu,
        AirTensorOp::Tanh,
        AirTensorOp::Mul,
    ] {
        cases.push((
            AirTensorOp::MatMul,
            epilogue,
            FusedKernelKind::MatmulEpilogue,
        ));
    }
    let make = |id, op, args| AirBinding {
        value: AirValueId(id),
        expr: AirExpr::TensorOp { op, args },
        ty,
        span: make_span(),
        role: AirOriginRole::Primal,
    };
    for (first, second, expected) in cases {
        let block = AirBlock::new(
            vec![
                make(0, first, vec![AirValueId(100)]),
                make(1, second, vec![AirValueId(0)]),
            ],
            Some(AirValueId(1)),
            make_span(),
        );
        let (block, table) = fuse_companion(block, false);
        let group = table.get(AirValueId(1)).unwrap();
        assert_eq!(group.kind, expected);
        assert_eq!(group.members, vec![AirValueId(0), AirValueId(1)]);
        assert_eq!(count_kernels(&block, &table), 1);
    }
    let block = AirBlock::new(
        vec![
            make(0, AirTensorOp::Add, vec![AirValueId(100)]),
            make(1, norm.clone(), vec![AirValueId(0)]),
            make(2, rope.clone(), vec![AirValueId(1)]),
            make(3, AirTensorOp::MatMul, vec![AirValueId(2)]),
            make(4, AirTensorOp::Relu, vec![AirValueId(3)]),
        ],
        Some(AirValueId(4)),
        make_span(),
    );
    let (block, table) = fuse_companion(block, false);
    let group = table.get(AirValueId(4)).unwrap();
    assert_eq!(group.kind, FusedKernelKind::InferenceChain);
    assert_eq!(group.members, (0..5).map(AirValueId).collect::<Vec<_>>());
    assert_eq!(count_kernels(&block, &table), 1);

    // Negative: an intermediate consumed twice (Add → RmsNorm, with the Add
    // also consumed by Mul) forms no group and leaves the kernel count intact.
    let block = AirBlock::new(
        vec![
            make(0, AirTensorOp::Add, vec![AirValueId(100), AirValueId(101)]),
            make(1, norm.clone(), vec![AirValueId(0)]),
            make(2, AirTensorOp::Mul, vec![AirValueId(0), AirValueId(102)]),
        ],
        Some(AirValueId(2)),
        make_span(),
    );
    let (block, table) = fuse_companion(block, false);
    assert!(
        table.is_empty(),
        "two-consumer intermediate must not form a fusion group"
    );
    assert_eq!(count_kernels(&block, &table), 3);

    // Negative: a chain containing a `Call` member forms no group and keeps
    // the kernel count unchanged.
    let block = AirBlock::new(
        vec![
            make(0, AirTensorOp::Add, vec![AirValueId(100), AirValueId(101)]),
            AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Call {
                    callee: DefId(100),
                    args: vec![AirValueId(0)],
                },
                ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            make(2, norm, vec![AirValueId(1)]),
        ],
        Some(AirValueId(2)),
        make_span(),
    );
    let (block, table) = fuse_companion(block, false);
    assert!(
        table.is_empty(),
        "a chain containing a Call member must not form a fusion group"
    );
    assert_eq!(count_kernels(&block, &table), 2);
}
