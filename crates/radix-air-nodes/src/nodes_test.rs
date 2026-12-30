//! AIR node data structure invariants: function and binding order, tensor op name roundtrip.

// The casts in this module are the f64→f32 epsilon narrowing that
// `finalize_layernorm_contract` performs by design (epsilon stored as f32 bits).
#![expect(clippy::cast_possible_truncation)]

use super::{
    AirBinOp, AirBinding, AirBlock, AirCompanionLink, AirExpr, AirForwardOriginFacts, AirFunction,
    AirFunctionId, AirLiteral, AirOriginRole, AirParam, AirProgram, AirSymConst, AirTensorOp,
    AirValueId, TENSOR_ABS, TENSOR_ACTIVATIO_RELU, TENSOR_ADDITA, TENSOR_ADDITA_BIAS,
    TENSOR_ATTENTION, TENSOR_CRUX_ENTROPIA, TENSOR_DIVISIO, TENSOR_EXPONENTIA, TENSOR_FORMA,
    TENSOR_GATHER, TENSOR_GELU, TENSOR_LAMINATIO, TENSOR_LOGARITHMUS, TENSOR_MATMUL, TENSOR_MAXIMA,
    TENSOR_MEDIA, TENSOR_MINIMA, TENSOR_MULTIPLICA, TENSOR_NEGA, TENSOR_RADIX, TENSOR_RMS_NORM,
    TENSOR_ROPE_NORM, TENSOR_SCATTER_ADD, TENSOR_SUBTRAHE, TENSOR_SUMMA, TENSOR_SUMMA_AXIS,
    TENSOR_TANGENS_HYPERBOLICUS, TENSOR_TRANSPONE, binding_forward_role,
    finalize_layernorm_contract, finalize_rms_norm_contract, finalize_rope_norm_contract,
    function_forward_role, resolve_binding_int_list, resolve_companion_link, resolve_vjp_origin,
    validate_addita_bias_contract, validate_addita_same_shape, validate_gather_contract,
    validate_gather_runtime_contract, validate_rms_norm_contract, validate_rope_norm_contract,
    validate_scatter_add_contract, validate_scatter_add_runtime_contract,
};
use radix_hir::DefId;
use radix_lexer::{Span, Symbol};
use radix_types::{IndexExpr, Primitive, TypeId, TypeTable};

/// Local stand-in for `radix-air`'s `test_support::test_span` (this crate has
/// no dependency path to `radix-air`; the helper is `Span::default()`).
#[must_use]
fn test_span() -> Span {
    Span::default()
}

#[test]
fn origin_role_precedence_is_vjp_then_unroll_then_lifted_then_primal() {
    assert_eq!(
        AirOriginRole::resolve([]),
        AirOriginRole::Primal,
        "empty candidates default to primal"
    );
    assert_eq!(
        AirOriginRole::resolve([
            AirOriginRole::Primal,
            AirOriginRole::Lifted {
                closure_span_start: 10,
            },
        ]),
        AirOriginRole::Lifted {
            closure_span_start: 10,
        }
    );
    assert_eq!(
        AirOriginRole::resolve([
            AirOriginRole::Lifted {
                closure_span_start: 10,
            },
            AirOriginRole::Unroll {
                loop_span_start: 20,
                iter: 0,
            },
            AirOriginRole::Primal,
        ]),
        AirOriginRole::Unroll {
            loop_span_start: 20,
            iter: 0,
        },
        "unroll outranks lifted and primal"
    );
    assert_eq!(
        AirOriginRole::resolve([
            AirOriginRole::Unroll {
                loop_span_start: 20,
                iter: 0,
            },
            AirOriginRole::Unroll {
                loop_span_start: 20,
                iter: 1,
            },
        ]),
        AirOriginRole::Unroll {
            loop_span_start: 20,
            iter: 1,
        },
        "distinct unroll iterations keep the highest iter"
    );
    assert_eq!(
        AirOriginRole::resolve([
            AirOriginRole::Lifted {
                closure_span_start: 40,
            },
            AirOriginRole::Lifted {
                closure_span_start: 12,
            },
        ]),
        AirOriginRole::Lifted {
            closure_span_start: 12,
        },
        "among lifted roles the earliest closure site wins"
    );
    assert_eq!(
        AirOriginRole::resolve([
            AirOriginRole::Unroll {
                loop_span_start: 20,
                iter: 3,
            },
            AirOriginRole::Vjp {
                primal_fn: AirFunctionId(0),
                primal_bind: AirValueId(1),
            },
            AirOriginRole::Lifted {
                closure_span_start: 10,
            },
        ]),
        AirOriginRole::Vjp {
            primal_fn: AirFunctionId(0),
            primal_bind: AirValueId(1),
        },
        "vjp outranks unroll, lifted, and primal"
    );
    assert_eq!(
        AirOriginRole::resolve([
            AirOriginRole::Vjp {
                primal_fn: AirFunctionId(1),
                primal_bind: AirValueId(5),
            },
            AirOriginRole::Vjp {
                primal_fn: AirFunctionId(0),
                primal_bind: AirValueId(2),
            },
        ]),
        AirOriginRole::Vjp {
            primal_fn: AirFunctionId(0),
            primal_bind: AirValueId(2),
        },
        "among vjp roles the smallest (primal_fn, primal_bind) wins"
    );
}

#[test]
fn companion_link_resolves_by_air_handles_not_names() {
    let x = AirValueId(0);
    let y = AirValueId(1);
    let z = AirValueId(2);
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(10),
        name: Symbol(100),
        params: vec![
            AirParam {
                value: x,
                source: DefId(11),
                name: Some(Symbol(1)),
                ty: TypeId(1),
                mode: radix_hir::HirParamMode::Owned,
                span: test_span(),
            },
            AirParam {
                value: y,
                source: DefId(12),
                name: Some(Symbol(2)),
                ty: TypeId(1),
                mode: radix_hir::HirParamMode::Owned,
                span: test_span(),
            },
        ],
        body: AirBlock::new(
            vec![AirBinding {
                value: z,
                expr: AirExpr::Binary {
                    op: AirBinOp::Add,
                    lhs: x,
                    rhs: y,
                },
                ty: TypeId(1),
                span: test_span(),
                role: AirOriginRole::Primal,
            }],
            Some(z),
            test_span(),
        ),
        return_ty: TypeId(1),
        span: test_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    let backward = AirFunction {
        id: AirFunctionId(1),
        source: DefId(20),
        name: Symbol(200),
        params: vec![],
        body: AirBlock::new(vec![], None, test_span()),
        return_ty: TypeId(1),
        span: test_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    let program = AirProgram {
        functions: vec![primal.clone(), backward.clone()],
    };

    // Explicit wrt: written order y then x (sources DefId 12, 11).
    let explicit = AirCompanionLink::from_selected_params(
        &primal,
        &backward,
        &[DefId(12), DefId(11)],
        true,
        false,
    );
    assert!(explicit.explicit_wrt);
    assert!(!explicit.device);
    assert_eq!(explicit.wrt, vec![y, x], "explicit wrt keeps written order");
    let (resolved_primal, resolved_backward) =
        resolve_companion_link(&program, &explicit).expect("explicit link resolves by ids");
    assert_eq!(resolved_primal.id, AirFunctionId(0));
    assert_eq!(resolved_backward.id, AirFunctionId(1));

    // Inferred wrt: declaration order x then y.
    let inferred = AirCompanionLink::from_selected_params(
        &primal,
        &backward,
        &[DefId(11), DefId(12)],
        false,
        true,
    );
    assert!(!inferred.explicit_wrt);
    assert!(inferred.device);
    assert_eq!(
        inferred.wrt,
        vec![x, y],
        "inferred wrt keeps declaration order"
    );
    assert!(resolve_companion_link(&program, &inferred).is_some());

    // Dangling wrt value ID must not resolve via name coincidence.
    let dangling = AirCompanionLink {
        wrt: vec![AirValueId(99)],
        ..explicit
    };
    assert!(
        resolve_companion_link(&program, &dangling).is_none(),
        "dangling wrt must fail without name/span guessing"
    );
}

#[test]
fn vjp_origin_resolves_primal_binding_by_handle() {
    let x = AirValueId(0);
    let sum = AirValueId(1);
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(10),
        name: Symbol(1),
        params: vec![AirParam {
            value: x,
            source: DefId(11),
            name: Some(Symbol(2)),
            ty: TypeId(1),
            mode: radix_hir::HirParamMode::Owned,
            span: test_span(),
        }],
        body: AirBlock::new(
            vec![AirBinding {
                value: sum,
                expr: AirExpr::Binary {
                    op: AirBinOp::Add,
                    lhs: x,
                    rhs: x,
                },
                ty: TypeId(1),
                span: test_span(),
                role: AirOriginRole::Primal,
            }],
            Some(sum),
            test_span(),
        ),
        return_ty: TypeId(1),
        span: test_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    let program = AirProgram {
        functions: vec![primal],
    };
    let role = AirOriginRole::Vjp {
        primal_fn: AirFunctionId(0),
        primal_bind: sum,
    };
    let (resolved, bind) = resolve_vjp_origin(&program, role).expect("vjp binding resolves");
    assert_eq!(resolved.id, AirFunctionId(0));
    assert_eq!(bind, sum);

    // A parameter value is not a primal binding — must refuse.
    assert!(
        resolve_vjp_origin(
            &program,
            AirOriginRole::Vjp {
                primal_fn: AirFunctionId(0),
                primal_bind: x,
            }
        )
        .is_none(),
        "vjp primal_bind must be a binding, not a parameter"
    );
    // Wrong function handle refuses without consulting names.
    assert!(
        resolve_vjp_origin(
            &program,
            AirOriginRole::Vjp {
                primal_fn: AirFunctionId(9),
                primal_bind: sum,
            }
        )
        .is_none()
    );
}

#[test]
fn function_forward_role_marks_closure_lift_band() {
    let span = Span::new(100, 140);
    assert_eq!(
        function_forward_role(DefId(42), span),
        AirOriginRole::Primal
    );
    assert_eq!(
        function_forward_role(DefId(radix_types::CLOSURE_LIFT_DEF_ID_BASE), span),
        AirOriginRole::Lifted {
            closure_span_start: 100,
        }
    );
}

#[test]
fn forward_origin_facts_record_distinct_unroll_iterations() {
    let mut facts = AirForwardOriginFacts::new();
    facts.record_unroll(DefId(1_000_001), 50, 0);
    facts.record_unroll(DefId(1_000_002), 50, 1);
    assert_eq!(
        binding_forward_role(&facts, DefId(1_000_001)),
        Some(AirOriginRole::Unroll {
            loop_span_start: 50,
            iter: 0,
        })
    );
    assert_eq!(
        binding_forward_role(&facts, DefId(1_000_002)),
        Some(AirOriginRole::Unroll {
            loop_span_start: 50,
            iter: 1,
        })
    );
    assert_eq!(binding_forward_role(&facts, DefId(42)), None);
}

#[test]
fn air_program_keeps_function_and_binding_order() {
    let x = AirValueId(0);
    let one = AirValueId(1);
    let sum = AirValueId(2);
    let function = AirFunction {
        id: AirFunctionId(0),
        source: DefId(10),
        name: Symbol(1),
        params: vec![AirParam {
            value: x,
            source: DefId(11),
            name: Some(Symbol(2)),
            ty: TypeId(1),
            mode: radix_hir::HirParamMode::Owned,
            span: test_span(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: one,
                    expr: AirExpr::Literal(AirLiteral::Int(1)),
                    ty: TypeId(1),
                    span: test_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: sum,
                    expr: AirExpr::Binary {
                        op: AirBinOp::Add,
                        lhs: x,
                        rhs: one,
                    },
                    ty: TypeId(1),
                    span: test_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(sum),
            test_span(),
        ),
        return_ty: TypeId(1),
        span: test_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let program = AirProgram {
        functions: vec![function],
    };

    assert_eq!(program.functions[0].body.bindings[0].value, one);
    assert_eq!(program.functions[0].body.bindings[1].value, sum);
    assert_eq!(program.functions[0].body.result, Some(sum));
}

#[test]
fn tensor_op_names_roundtrip() {
    for (name, op) in [
        (TENSOR_ADDITA, AirTensorOp::Add),
        (TENSOR_SUBTRAHE, AirTensorOp::Sub),
        (TENSOR_MULTIPLICA, AirTensorOp::Mul),
        (TENSOR_DIVISIO, AirTensorOp::Div),
        (TENSOR_NEGA, AirTensorOp::Neg),
        (TENSOR_ABS, AirTensorOp::Abs),
        (TENSOR_SUMMA, AirTensorOp::Sum),
        (TENSOR_MEDIA, AirTensorOp::Mean),
        (TENSOR_MAXIMA, AirTensorOp::Max),
        (TENSOR_MINIMA, AirTensorOp::Min),
        (TENSOR_MATMUL, AirTensorOp::MatMul),
        (TENSOR_TRANSPONE, AirTensorOp::Transpose),
        (TENSOR_FORMA, AirTensorOp::Reshape),
        (super::TENSOR_EXPAND, AirTensorOp::Expand),
        (TENSOR_EXPONENTIA, AirTensorOp::Exp),
        (TENSOR_LOGARITHMUS, AirTensorOp::Log),
        (TENSOR_ACTIVATIO_RELU, AirTensorOp::Relu),
        (TENSOR_RADIX, AirTensorOp::Sqrt),
        (TENSOR_GELU, AirTensorOp::Gelu),
        (TENSOR_TANGENS_HYPERBOLICUS, AirTensorOp::Tanh),
        (
            TENSOR_LAMINATIO,
            AirTensorOp::LayerNorm {
                axis: 0,
                epsilon_bits: 1e-5_f64.to_bits(),
                has_gamma: false,
                has_beta: false,
            },
        ),
        (TENSOR_SUMMA_AXIS, AirTensorOp::SumAxis { axis: 0 }),
        (TENSOR_CRUX_ENTROPIA, AirTensorOp::CrossEntropy),
        (
            TENSOR_RMS_NORM,
            AirTensorOp::RmsNorm {
                axis: 0,
                epsilon_bits: Some(1e-5_f64.to_bits()),
            },
        ),
        (TENSOR_ROPE_NORM, AirTensorOp::Rope { pos: 0, dim: 0 }),
        (
            TENSOR_ATTENTION,
            AirTensorOp::BatchedAttention {
                policy: radix_types::BuiltinAttentionPolicy::Full,
                kv_heads: 0,
                q_per_kv: 0,
                seq: 0,
                head_dim: 0,
                hidden: 0,
            },
        ),
        (TENSOR_GATHER, AirTensorOp::Gather),
    ] {
        assert_eq!(AirTensorOp::from_method_name(name), Some(op));
        assert_eq!(op.method_name(), name);
    }

    assert_eq!(AirTensorOp::from_method_name("transponere"), None);
}

/// CCI-1: the three common-case intrinsic source contracts. `[B,D]` +
/// axis 1 + `[D]` gamma is the admitted `rms_norm` pair; wrong axis, wrong
/// gamma width, non-rank-1 gamma, and non-static shapes all fail closed.
#[test]
fn rms_norm_contract_validates_axis_and_gamma_width() {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let dim2 = types.intern_index(IndexExpr::Literal(2));
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let dim8 = types.intern_index(IndexExpr::Literal(8));
    let shape_row = types.intern_index(IndexExpr::Tuple(vec![dim8]));
    let shape_x = types.intern_index(IndexExpr::Tuple(vec![dim2, dim8]));
    let shape_wrong_gamma = types.intern_index(IndexExpr::Tuple(vec![dim3]));
    let tensor_x = types.tensor_with_shape(f32_id, shape_x);
    let tensor_row = types.tensor_with_shape(f32_id, shape_row);
    let tensor_wrong_gamma = types.tensor_with_shape(f32_id, shape_wrong_gamma);

    // Admitted: [B,D], axis 1, gamma [D] (width == axis extent).
    assert!(validate_rms_norm_contract(tensor_x, tensor_row, 1, &types).is_ok());
    // Rank-1 receiver, axis 0.
    let err_ok = validate_rms_norm_contract(tensor_row, tensor_row, 0, &types);
    assert!(
        err_ok.is_ok(),
        "rank-1 axis-0 rms_norm must be admitted: {err_ok:?}"
    );

    // Bad axis: axis 2 on rank 2 → fails closed.
    let err = validate_rms_norm_contract(tensor_x, tensor_row, 2, &types).unwrap_err();
    assert!(
        err.contains("out of range"),
        "typed diagnostic names the axis rule: {err}"
    );
    // Negative axis → fails closed.
    let err = validate_rms_norm_contract(tensor_x, tensor_row, -1, &types).unwrap_err();
    assert!(
        err.contains("out of range"),
        "typed diagnostic names the axis rule: {err}"
    );

    // Wrong gamma width: [3] vs axis-1 extent 8 → fails closed.
    let err = validate_rms_norm_contract(tensor_x, tensor_wrong_gamma, 1, &types).unwrap_err();
    assert!(
        err.contains("width"),
        "typed diagnostic names the gamma-width rule: {err}"
    );

    // Gamma not rank 1: the receiver-shaped [B,D] gamma → fails closed.
    let err = validate_rms_norm_contract(tensor_x, tensor_x, 1, &types).unwrap_err();
    assert!(
        err.contains("rank 1"),
        "typed diagnostic names the gamma-rank rule: {err}"
    );

    // Non-static receiver shape → fails closed (the static contract cannot be proven).
    let shape_hole = types.intern_index(IndexExpr::Unspecified);
    let tensor_hole = types.tensor_with_shape(f32_id, shape_hole);
    let err = validate_rms_norm_contract(tensor_hole, tensor_row, 1, &types).unwrap_err();
    assert!(
        err.contains("statically"),
        "typed diagnostic names the static rule: {err}"
    );
}

/// CCI-1: `rope_norm` dim must be even and within the last-axis extent.
#[test]
fn rope_norm_contract_validates_dim() {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let dim4 = types.intern_index(IndexExpr::Literal(4));
    let _dim6 = types.intern_index(IndexExpr::Literal(6));
    let dim8 = types.intern_index(IndexExpr::Literal(8));
    let shape_row = types.intern_index(IndexExpr::Tuple(vec![dim8]));
    let shape_x = types.intern_index(IndexExpr::Tuple(vec![dim4, dim8]));
    let table_dim2 = types.intern_index(IndexExpr::Literal(2));
    let table_dim3 = types.intern_index(IndexExpr::Literal(3));
    let table_dim1 = types.intern_index(IndexExpr::Literal(1));
    let table_dim4 = types.intern_index(IndexExpr::Literal(4));
    let table_shape_row =
        types.intern_index(IndexExpr::Tuple(vec![table_dim1, table_dim2, table_dim3]));
    let table_shape_x = types.intern_index(IndexExpr::Tuple(vec![dim4, table_dim4, table_dim3]));
    let tensor_row = types.tensor_with_shape(f32_id, shape_row);
    let tensor_x = types.tensor_with_shape(f32_id, shape_x);
    let table_row = types.tensor_with_shape(f32_id, table_shape_row);
    let table_x = types.tensor_with_shape(f32_id, table_shape_x);

    // Admitted: rank-1 [8] with dim 4; rank-2 [4,8] with dim 8.
    assert!(validate_rope_norm_contract(tensor_row, table_row, 4, &types).is_ok());
    assert!(validate_rope_norm_contract(tensor_x, table_x, 8, &types).is_ok());

    // Odd dim → fails closed.
    let err = validate_rope_norm_contract(tensor_row, table_row, 3, &types).unwrap_err();
    assert!(
        err.contains("even"),
        "typed diagnostic names the parity rule: {err}"
    );

    // Overlarge dim (> last-axis extent) → fails closed.
    let err = validate_rope_norm_contract(tensor_row, table_row, 10, &types).unwrap_err();
    assert!(
        err.contains("exceeds"),
        "typed diagnostic names the extent rule: {err}"
    );

    // Non-positive dim → fails closed.
    let err = validate_rope_norm_contract(tensor_row, table_row, 0, &types).unwrap_err();
    assert!(
        err.contains("positive"),
        "typed diagnostic names the positivity rule: {err}"
    );

    // Non-static receiver → fails closed.
    let shape_hole = types.intern_index(IndexExpr::Unspecified);
    let tensor_hole = types.tensor_with_shape(f32_id, shape_hole);
    let err = validate_rope_norm_contract(tensor_hole, table_row, 4, &types).unwrap_err();
    assert!(
        err.contains("statically"),
        "typed diagnostic names the static rule: {err}"
    );
}

/// CCI-1: `gather` ids must be non-negative integers below the receiver's
/// first-axis extent; out-of-range/negative ids fail closed (no clamping).
#[test]
fn gather_contract_validates_ids_against_the_first_axis_extent() {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let dim4 = types.intern_index(IndexExpr::Literal(4));
    let shape_table = types.intern_index(IndexExpr::Tuple(vec![dim4, dim3]));
    let tensor_table = types.tensor_with_shape(f32_id, shape_table);

    // Admitted: ids within [0, 4) — repeated/out-of-order ids are fine.
    assert!(validate_gather_contract(tensor_table, &[3, 0, 2, 0, 3], &types).is_ok());
    // Empty id vector is admitted (empty [0,D] result).
    assert!(validate_gather_contract(tensor_table, &[], &types).is_ok());

    // Out-of-range id (== first-axis extent 4) → fails closed.
    let err = validate_gather_contract(tensor_table, &[3, 4], &types).unwrap_err();
    assert!(
        err.contains("out of range"),
        "typed diagnostic names the range rule: {err}"
    );

    // Negative id → fails closed.
    let err = validate_gather_contract(tensor_table, &[2, -1], &types).unwrap_err();
    assert!(
        err.contains("negative"),
        "typed diagnostic names the negativity rule: {err}"
    );

    // Non-static receiver → fails closed.
    let shape_hole = types.intern_index(IndexExpr::Unspecified);
    let tensor_hole = types.tensor_with_shape(f32_id, shape_hole);
    let err = validate_gather_contract(tensor_hole, &[0], &types).unwrap_err();
    assert!(
        err.contains("statically"),
        "typed diagnostic names the static rule: {err}"
    );
}

/// S6-C2: the `addita_bias` method name resolves to the same target-neutral
/// `Add` node (the shape pair is the carried fact — A3). It is deliberately
/// absent from the round-trip table above because `method_name(Add)` stays
/// the general `addita` spelling; the contract is validated at the
/// HIR→AIR construction site, not by a name-derived op distinction.
#[test]
fn addita_bias_resolves_to_the_add_node() {
    assert_eq!(
        AirTensorOp::from_method_name(TENSOR_ADDITA_BIAS),
        Some(AirTensorOp::Add)
    );
}

#[test]
fn scatter_add_is_compiler_generated_and_keeps_static_rank_contract() {
    assert_eq!(AirTensorOp::from_method_name(TENSOR_SCATTER_ADD), None);
    assert_eq!(AirTensorOp::ScatterAdd.method_name(), TENSOR_SCATTER_ADD);

    let mut types = TypeTable::new();
    let value_ty = types.primitive(Primitive::Float);
    let id_ty = types.primitive(Primitive::Int);
    let ids_ty = types.array(id_ty);
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let dim4 = types.intern_index(IndexExpr::Literal(4));
    let dim2 = types.intern_index(IndexExpr::Literal(2));
    let dim5 = types.intern_index(IndexExpr::Literal(5));
    let table_shape = types.intern_index(IndexExpr::Tuple(vec![dim4, dim3]));
    let updates_shape = types.intern_index(IndexExpr::Tuple(vec![dim5, dim3]));
    let short_updates_shape = types.intern_index(IndexExpr::Tuple(vec![dim2, dim3]));
    let table_ty = types.tensor_with_shape(value_ty, table_shape);
    let updates_ty = types.tensor_with_shape(value_ty, updates_shape);
    let short_updates_ty = types.tensor_with_shape(value_ty, short_updates_shape);
    let destination_ty = table_ty;

    assert!(validate_scatter_add_contract(
        destination_ty,
        ids_ty,
        updates_ty,
        &[3, 0, 2, 0, 3],
        &types,
    )
    .is_ok());
    let err =
        validate_scatter_add_contract(destination_ty, ids_ty, short_updates_ty, &[0, 4], &types)
            .unwrap_err();
    assert!(
        err.contains("out of range"),
        "range rule must fail closed: {err}"
    );

    let wrong_updates_shape = types.intern_index(IndexExpr::Tuple(vec![dim5, dim4]));
    let wrong_updates_ty = types.tensor_with_shape(value_ty, wrong_updates_shape);
    let err = validate_scatter_add_contract(
        destination_ty,
        ids_ty,
        wrong_updates_ty,
        &[0, 1, 2, 3, 0],
        &types,
    )
    .unwrap_err();
    assert!(err.contains("shape"), "width rule must fail closed: {err}");

    let float_ids_ty = types.array(value_ty);
    let err = validate_scatter_add_contract(
        destination_ty,
        float_ids_ty,
        updates_ty,
        &[0, 1, 2, 3, 0],
        &types,
    )
    .unwrap_err();
    assert!(err.contains("integer"), "ID type must fail closed: {err}");

    let shape_hole = types.intern_index(IndexExpr::Unspecified);
    let dynamic_updates_shape = types.intern_index(IndexExpr::Tuple(vec![shape_hole, dim3]));
    let dynamic_updates_ty = types.tensor_with_shape(value_ty, dynamic_updates_shape);
    let err = validate_scatter_add_contract(
        destination_ty,
        ids_ty,
        dynamic_updates_ty,
        &[0, 1, 2, 3, 0],
        &types,
    )
    .unwrap_err();
    assert!(
        err.contains("statically"),
        "dynamic shape must fail closed: {err}"
    );
}

/// S6-C2: the explicit rank-extension contract. `[B,D]` + `[D]` (trailing
/// dims) is the admitted pair; wrong rank, wrong trailing dims, same-shape,
/// and non-static shapes all fail closed.
#[test]
fn addita_bias_contract_validates_the_rank_extension_pair() {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let dim2 = types.intern_index(IndexExpr::Literal(2));
    let dim4 = types.intern_index(IndexExpr::Literal(4));
    let dim8 = types.intern_index(IndexExpr::Literal(8));
    let shape_b = types.intern_index(IndexExpr::Tuple(vec![dim8]));
    let shape_x = types.intern_index(IndexExpr::Tuple(vec![dim2, dim8]));
    let shape_x_wrong_trailing = types.intern_index(IndexExpr::Tuple(vec![dim2, dim4]));
    let shape_x_rank3 = types.intern_index(IndexExpr::Tuple(vec![dim2, dim4, dim8]));
    let shape_b_rank2 = types.intern_index(IndexExpr::Tuple(vec![dim4, dim8]));
    let tensor_b = types.tensor_with_shape(f32_id, shape_b);
    let tensor_x = types.tensor_with_shape(f32_id, shape_x);
    let tensor_x_wrong_trailing = types.tensor_with_shape(f32_id, shape_x_wrong_trailing);
    let tensor_x_rank3 = types.tensor_with_shape(f32_id, shape_x_rank3);
    let tensor_b_rank2 = types.tensor_with_shape(f32_id, shape_b_rank2);

    assert!(validate_addita_bias_contract(tensor_x, tensor_b, &types).is_ok());
    assert!(validate_addita_bias_contract(tensor_x_rank3, tensor_b_rank2, &types).is_ok());

    // Same-shape pair: not a rank extension → fails closed.
    let err = validate_addita_bias_contract(tensor_x, tensor_x, &types).unwrap_err();
    assert!(
        err.contains("rank"),
        "typed diagnostic names the rank rule: {err}"
    );

    // Wrong trailing dims: [2,4] vs [8] → fails closed.
    let err = validate_addita_bias_contract(tensor_x_wrong_trailing, tensor_b, &types).unwrap_err();
    assert!(
        err.contains("trailing"),
        "typed diagnostic names the trailing rule: {err}"
    );

    // Non-tensor receiver → fails closed (not statically known).
    let err = validate_addita_bias_contract(f32_id, tensor_b, &types).unwrap_err();
    assert!(
        err.contains("statically"),
        "typed diagnostic names the static rule: {err}"
    );
}

/// S6-C2: the general `addita` stays same-shape only; a statically-known
/// differing pair fails closed, same-shape pairs pass, and non-static shapes
/// pass through to the runtime shape check.
#[test]
fn addita_same_shape_gate_rejects_rank_extension_pairs() {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let dim2 = types.intern_index(IndexExpr::Literal(2));
    let dim8 = types.intern_index(IndexExpr::Literal(8));
    let shape_b = types.intern_index(IndexExpr::Tuple(vec![dim8]));
    let shape_x = types.intern_index(IndexExpr::Tuple(vec![dim2, dim8]));
    let tensor_b = types.tensor_with_shape(f32_id, shape_b);
    let tensor_x = types.tensor_with_shape(f32_id, shape_x);

    assert!(validate_addita_same_shape(tensor_x, tensor_x, &types).is_ok());
    let err = validate_addita_same_shape(tensor_x, tensor_b, &types).unwrap_err();
    assert!(
        err.contains("same-shape"),
        "typed diagnostic names the same-shape rule: {err}"
    );

    // Non-static receiver shape passes through (runtime check still applies).
    let shape_hole = types.intern_index(IndexExpr::Unspecified);
    let tensor_hole = types.tensor_with_shape(f32_id, shape_hole);
    assert!(validate_addita_same_shape(tensor_hole, tensor_x, &types).is_ok());
}

#[test]
fn empty_program_has_no_functions() {
    let program = AirProgram { functions: vec![] };
    assert!(program.functions.is_empty());
}

#[test]
fn air_function_with_no_body_result_is_none() {
    let function = AirFunction {
        id: AirFunctionId(0),
        source: DefId(1),
        name: Symbol(1),
        params: vec![],
        body: AirBlock::new(vec![], None, test_span()),
        return_ty: TypeId(1),
        span: test_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    assert!(function.body.result.is_none());
    assert!(function.body.bindings.is_empty());
}

// ── LayerNorm explicit-contract finalization (D-PRP-020) ───────────────

fn layernorm_seed() -> AirTensorOp {
    AirTensorOp::LayerNorm {
        axis: 0,
        epsilon_bits: 1e-5_f64.to_bits(),
        has_gamma: false,
        has_beta: false,
    }
}

fn int_binding(value: u32, int: i64) -> AirBinding {
    AirBinding {
        value: AirValueId(value),
        expr: AirExpr::Literal(AirLiteral::Int(int)),
        ty: TypeId(0),
        span: test_span(),
        role: AirOriginRole::Primal,
    }
}

fn float_binding(value: u32, float: f64) -> AirBinding {
    AirBinding {
        value: AirValueId(value),
        expr: AirExpr::Literal(AirLiteral::Float(float)),
        ty: TypeId(0),
        span: test_span(),
        role: AirOriginRole::Primal,
    }
}

fn unit_binding(value: u32) -> AirBinding {
    AirBinding {
        value: AirValueId(value),
        expr: AirExpr::Unit,
        ty: TypeId(0),
        span: test_span(),
        role: AirOriginRole::Primal,
    }
}

fn copy_binding(value: u32, src: u32) -> AirBinding {
    AirBinding {
        value: AirValueId(value),
        expr: AirExpr::Copy(AirValueId(src)),
        ty: TypeId(0),
        span: test_span(),
        role: AirOriginRole::Primal,
    }
}

#[test]
fn finalize_layernorm_no_affine_keeps_call_site_axis_and_epsilon() {
    let bindings = vec![int_binding(1, 0), float_binding(2, 1e-5)];
    let (op, affine_args) = finalize_layernorm_contract(
        &bindings,
        layernorm_seed(),
        &[AirValueId(1), AirValueId(2)],
        None,
    )
    .expect("literal axis/epsilon finalize");
    let AirTensorOp::LayerNorm {
        axis,
        epsilon_bits,
        has_gamma,
        has_beta,
    } = op
    else {
        panic!("expected LayerNorm, got {op:?}");
    };
    assert_eq!(axis, 0);
    assert_eq!(epsilon_bits, 1e-5_f64.to_bits());
    assert!(!has_gamma);
    assert!(!has_beta);
    assert!(affine_args.is_empty());
}

#[test]
fn finalize_layernorm_gamma_only_sets_gamma_flag_and_keeps_gamma_arg() {
    let bindings = vec![
        int_binding(1, 1),
        float_binding(2, 1e-4),
        copy_binding(3, 0),
    ];
    let (op, affine_args) = finalize_layernorm_contract(
        &bindings,
        layernorm_seed(),
        &[AirValueId(1), AirValueId(2), AirValueId(3)],
        None,
    )
    .expect("literal axis/epsilon finalize");
    let AirTensorOp::LayerNorm {
        axis,
        epsilon_bits,
        has_gamma,
        has_beta,
    } = op
    else {
        panic!("expected LayerNorm, got {op:?}");
    };
    assert_eq!(axis, 1, "call-site axis must not stay the 0 seed");
    assert_eq!(
        epsilon_bits,
        1e-4_f64.to_bits(),
        "call-site epsilon must not stay the 1e-5 seed"
    );
    assert!(has_gamma);
    assert!(!has_beta);
    assert_eq!(affine_args, vec![AirValueId(3)]);
}

#[test]
fn finalize_layernorm_both_affine_carries_canonical_two_args() {
    let bindings = vec![
        int_binding(1, 1),
        float_binding(2, 1e-4),
        copy_binding(3, 0),
        copy_binding(4, 0),
    ];
    let (op, affine_args) = finalize_layernorm_contract(
        &bindings,
        layernorm_seed(),
        &[AirValueId(1), AirValueId(2), AirValueId(3), AirValueId(4)],
        None,
    )
    .expect("literal axis/epsilon finalize");
    let AirTensorOp::LayerNorm {
        has_gamma,
        has_beta,
        ..
    } = op
    else {
        panic!("expected LayerNorm, got {op:?}");
    };
    assert!(has_gamma);
    assert!(has_beta);
    assert_eq!(affine_args, vec![AirValueId(3), AirValueId(4)]);
}

#[test]
fn finalize_layernorm_beta_only_shape_is_false_true() {
    // (has_gamma: false, has_beta: true) is not expressible by arity — only
    // value-based None-aware derivation yields it.
    let bindings = vec![
        int_binding(1, 1),
        float_binding(2, 1e-5),
        unit_binding(3), // gamma = None placeholder
        copy_binding(4, 0),
    ];
    let (op, affine_args) = finalize_layernorm_contract(
        &bindings,
        layernorm_seed(),
        &[AirValueId(1), AirValueId(2), AirValueId(3), AirValueId(4)],
        None,
    )
    .expect("literal axis/epsilon finalize");
    let AirTensorOp::LayerNorm {
        has_gamma,
        has_beta,
        ..
    } = op
    else {
        panic!("expected LayerNorm, got {op:?}");
    };
    assert!(!has_gamma, "None gamma placeholder must not set has_gamma");
    assert!(has_beta);
    assert_eq!(
        affine_args,
        vec![AirValueId(4)],
        "beta is the only carried affine arg"
    );
}

#[test]
fn finalize_layernorm_without_args_keeps_seed_contract() {
    let bindings = vec![];
    let (op, affine_args) = finalize_layernorm_contract(&bindings, layernorm_seed(), &[], None)
        .expect("empty args finalize");
    assert_eq!(op, layernorm_seed());
    assert!(affine_args.is_empty());
}

#[test]
fn finalize_layernorm_rejects_non_literal_axis() {
    let bindings = vec![copy_binding(1, 0), float_binding(2, 1e-5)];
    let err = finalize_layernorm_contract(
        &bindings,
        layernorm_seed(),
        &[AirValueId(1), AirValueId(2)],
        None,
    )
    .expect_err("non-literal axis must fail closed");
    assert!(err.contains("axis"), "expected axis failure, got: {err}");
}

#[test]
fn finalize_layernorm_rejects_non_literal_epsilon() {
    let bindings = vec![int_binding(1, 0), copy_binding(2, 0)];
    let err = finalize_layernorm_contract(
        &bindings,
        layernorm_seed(),
        &[AirValueId(1), AirValueId(2)],
        None,
    )
    .expect_err("non-literal epsilon must fail closed");
    assert!(
        err.contains("epsilon"),
        "expected epsilon failure, got: {err}"
    );
}

// ── CCI-1 finalization: rms_norm / rope_norm consts + gather id list ───

fn rms_norm_seed() -> AirTensorOp {
    AirTensorOp::RmsNorm {
        axis: 0,
        epsilon_bits: Some(1e-5_f64.to_bits()),
    }
}

#[test]
fn finalize_rms_norm_resolves_axis_epsilon_and_keeps_gamma() {
    let bindings = vec![
        int_binding(1, 1),
        float_binding(2, 1e-4),
        copy_binding(3, 0),
    ];
    let (op, args) = finalize_rms_norm_contract(
        &bindings,
        rms_norm_seed(),
        &[AirValueId(1), AirValueId(2), AirValueId(3)],
        None,
    )
    .expect("literal axis/epsilon/gamma finalize");
    let AirTensorOp::RmsNorm { axis, epsilon_bits } = op else {
        panic!("expected RmsNorm, got {op:?}");
    };
    assert_eq!(axis, 1);
    assert_eq!(epsilon_bits, Some(1e-4_f64.to_bits()));
    assert_eq!(args, vec![AirValueId(3)], "canonical args keep only gamma");
}

#[test]
fn finalize_rms_norm_rejects_non_literal_axis() {
    let bindings = vec![
        copy_binding(1, 0),
        float_binding(2, 1e-5),
        copy_binding(3, 0),
    ];
    let err = finalize_rms_norm_contract(
        &bindings,
        rms_norm_seed(),
        &[AirValueId(1), AirValueId(2), AirValueId(3)],
        None,
    )
    .expect_err("non-literal axis must fail closed");
    assert!(err.contains("axis"), "expected axis failure, got: {err}");
}

#[test]
fn finalize_rms_norm_accepts_dynamic_epsilon_and_rejects_unbound_epsilon() {
    let bindings = vec![int_binding(1, 0), copy_binding(2, 0), copy_binding(3, 0)];
    let (op, args) = finalize_rms_norm_contract(
        &bindings,
        rms_norm_seed(),
        &[AirValueId(1), AirValueId(2), AirValueId(3)],
        None,
    )
    .expect("caller-supplied epsilon remains an explicit scalar resource");
    let AirTensorOp::RmsNorm { axis, epsilon_bits } = op else {
        panic!("expected RmsNorm, got {op:?}");
    };
    assert_eq!(axis, 0);
    assert_eq!(epsilon_bits, None, "dynamic epsilon must not use the seed");
    assert_eq!(
        args,
        vec![AirValueId(2), AirValueId(3)],
        "dynamic epsilon is retained exactly once as the count-1 scalar resource"
    );

    let err = finalize_rms_norm_contract(
        &bindings,
        rms_norm_seed(),
        &[AirValueId(1), AirValueId(4), AirValueId(3)],
        None,
    )
    .expect_err("an unbound epsilon must fail closed");
    assert_eq!(err, "epsilon operand is not bound");
}

#[test]
fn finalize_norm_contracts_apply_resolved_epsilon_override() {
    let bindings = vec![int_binding(1, 1), copy_binding(2, 0), copy_binding(3, 0)];
    let resolved = 1e-4_f64;

    let (op, args) = finalize_layernorm_contract(
        &bindings,
        layernorm_seed(),
        &[AirValueId(1), AirValueId(2), AirValueId(3)],
        Some(resolved),
    )
    .expect("override resolves exact layernorm epsilon without copying bindings");
    let AirTensorOp::LayerNorm {
        axis,
        epsilon_bits,
        has_gamma,
        has_beta,
    } = op
    else {
        panic!("expected LayerNorm, got {op:?}");
    };
    assert_eq!(axis, 1);
    assert_eq!(epsilon_bits, resolved.to_bits());
    assert!(has_gamma);
    assert!(!has_beta);
    assert_eq!(args, vec![AirValueId(3)]);

    let (op, args) = finalize_rms_norm_contract(
        &bindings,
        rms_norm_seed(),
        &[AirValueId(1), AirValueId(2), AirValueId(3)],
        Some(resolved),
    )
    .expect("override resolves exact rms_norm epsilon without copying bindings");
    let AirTensorOp::RmsNorm { axis, epsilon_bits } = op else {
        panic!("expected RmsNorm, got {op:?}");
    };
    assert_eq!(axis, 1);
    assert_eq!(epsilon_bits, Some(resolved.to_bits()));
    assert_eq!(args, vec![AirValueId(3)]);
}

#[test]
fn finalize_rope_norm_resolves_pos_and_keeps_table() {
    let bindings = vec![int_binding(1, 5), copy_binding(2, 0)];
    let (op, args) = finalize_rope_norm_contract(
        &bindings,
        AirTensorOp::Rope { pos: 0, dim: 0 },
        &[AirValueId(1), AirValueId(2)],
        Some(64),
    )
    .expect("literal pos/dim finalize");
    let AirTensorOp::Rope { pos, dim } = op else {
        panic!("expected Rope, got {op:?}");
    };
    assert_eq!(pos, 5);
    assert_eq!(dim, 64);
    assert_eq!(args, vec![AirValueId(2)], "canonical args keep the table");
}

#[test]
fn finalize_rope_norm_rejects_non_concrete_generic_dim() {
    let bindings = vec![int_binding(1, 5), copy_binding(2, 0)];
    let err = finalize_rope_norm_contract(
        &bindings,
        AirTensorOp::Rope { pos: 0, dim: 0 },
        &[AirValueId(1), AirValueId(2)],
        None,
    )
    .expect_err("non-concrete generic dim must fail closed");
    assert!(err.contains("dim"), "expected dim failure, got: {err}");
}

#[test]
fn resolve_binding_int_list_resolves_literal_and_copy_arrays() {
    let bindings = vec![
        int_binding(1, 3),
        int_binding(2, 0),
        int_binding(3, 2),
        AirBinding {
            value: AirValueId(4),
            expr: AirExpr::Array(vec![AirValueId(1), AirValueId(2), AirValueId(3)]),
            ty: TypeId(0),
            span: test_span(),
            role: AirOriginRole::Primal,
        },
        copy_binding(5, 4),
    ];
    assert_eq!(
        resolve_binding_int_list(&bindings, AirValueId(4)),
        Some(vec![3, 0, 2])
    );
    assert_eq!(
        resolve_binding_int_list(&bindings, AirValueId(5)),
        Some(vec![3, 0, 2]),
        "Copy chains resolve to the underlying literal array"
    );
    // A non-literal element (a Copy of an int is still literal via copy-following).
    let mixed = vec![
        int_binding(1, 1),
        copy_binding(2, 1),
        AirBinding {
            value: AirValueId(3),
            expr: AirExpr::Array(vec![AirValueId(1), AirValueId(2)]),
            ty: TypeId(0),
            span: test_span(),
            role: AirOriginRole::Primal,
        },
    ];
    assert_eq!(
        resolve_binding_int_list(&mixed, AirValueId(3)),
        Some(vec![1, 1])
    );
    // A Float element breaks the literal list (fail-closed signal).
    let broken = vec![
        float_binding(1, 1.0),
        AirBinding {
            value: AirValueId(2),
            expr: AirExpr::Array(vec![AirValueId(1)]),
            ty: TypeId(0),
            span: test_span(),
            role: AirOriginRole::Primal,
        },
    ];
    assert_eq!(resolve_binding_int_list(&broken, AirValueId(2)), None);
    // Unresolvable values return None.
    assert_eq!(resolve_binding_int_list(&bindings, AirValueId(99)), None);
}

#[test]
fn resolve_binding_int_value_fails_closed_on_negation_overflow() {
    let bindings = vec![
        int_binding(1, i64::MIN),
        AirBinding {
            value: AirValueId(2),
            expr: AirExpr::Unary {
                op: super::AirUnOp::Neg,
                operand: AirValueId(1),
            },
            ty: TypeId(0),
            span: test_span(),
            role: AirOriginRole::Primal,
        },
    ];
    assert_eq!(
        super::resolve_binding_int_value(&bindings, AirValueId(2)),
        None
    );
}

/// The run-time-ids contracts beside the literal ones: a rank-1 static
/// `tensor<u32, [n]>` ids operand types the gather/scatter shapes without
/// resolving the id values, so ids computed at run time keep a proven shape.
#[test]
fn runtime_ids_contracts_accept_static_rank_one_u32_ids() {
    use radix_types::NumericWidth;

    let mut types = TypeTable::new();
    let value_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let dim2 = types.intern_index(IndexExpr::Literal(2));
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let dim4 = types.intern_index(IndexExpr::Literal(4));
    let table_shape = types.intern_index(IndexExpr::Tuple(vec![dim4, dim2]));
    let result_shape = types.intern_index(IndexExpr::Tuple(vec![dim3, dim2]));
    let ids_shape = types.intern_index(IndexExpr::Tuple(vec![dim3]));
    let table_ty = types.tensor_with_shape(value_ty, table_shape);
    let result_ty = types.tensor_with_shape(value_ty, result_shape);
    let ids_ty = types.tensor_with_shape(u32_ty, ids_shape);

    assert!(validate_gather_runtime_contract(table_ty, ids_ty, result_ty, &types).is_ok());
    assert!(validate_scatter_add_runtime_contract(table_ty, ids_ty, result_ty, &types).is_ok());

    // A signed ids tensor is not the `tensor<u32, [n]>` operand.
    let i64_ty = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let signed_ids_ty = types.tensor_with_shape(i64_ty, ids_shape);
    let err =
        validate_gather_runtime_contract(table_ty, signed_ids_ty, result_ty, &types).unwrap_err();
    assert!(err.contains("u32"), "ids element type must be u32: {err}");

    // Rank-two ids are not the rank-one operand.
    let rank_two_ids_shape = types.intern_index(IndexExpr::Tuple(vec![dim3, dim2]));
    let rank_two_ids_ty = types.tensor_with_shape(u32_ty, rank_two_ids_shape);
    let err =
        validate_gather_runtime_contract(table_ty, rank_two_ids_ty, result_ty, &types).unwrap_err();
    assert!(err.contains("rank-1"), "ids rank must be one: {err}");

    // A run-time extent `n` is not admitted on the AIR lane yet.
    let dynamic_ids_shape = types.intern_index(IndexExpr::Unspecified);
    let dynamic_ids_ty = types.tensor_with_shape(u32_ty, dynamic_ids_shape);
    let err =
        validate_gather_runtime_contract(table_ty, dynamic_ids_ty, result_ty, &types).unwrap_err();
    assert!(
        err.contains("statically"),
        "ids extent must be static: {err}"
    );

    // A result whose row count disagrees with `n` fails closed.
    let wrong_result_shape = types.intern_index(IndexExpr::Tuple(vec![dim4, dim2]));
    let wrong_result_ty = types.tensor_with_shape(value_ty, wrong_result_shape);
    let err =
        validate_gather_runtime_contract(table_ty, ids_ty, wrong_result_ty, &types).unwrap_err();
    assert!(err.contains("shape"), "result shape must be [n, D]: {err}");
}

#[test]
fn indexed_axis_shape_replaces_only_the_selected_extent() {
    use super::indexed_axis_shape;

    assert_eq!(indexed_axis_shape(&[2, 4, 3], 5, 0), Some(vec![5, 4, 3]));
    assert_eq!(indexed_axis_shape(&[2, 4, 3], 0, 1), Some(vec![2, 0, 3]));
    assert_eq!(indexed_axis_shape(&[2, 4, 3], 5, 2), Some(vec![2, 4, 5]));
    assert_eq!(indexed_axis_shape(&[2, 4, 3], 5, 3), None);
    assert_eq!(indexed_axis_shape(&[], 5, 0), None);
    assert_eq!(indexed_axis_shape(&[2], 5, usize::MAX), None);
}

#[test]
fn indexed_axis_shape_preserves_symbolic_extents() {
    use super::indexed_axis_shape;

    let dims = vec![String::from("batch"), String::from("classes")];
    assert_eq!(
        indexed_axis_shape(&dims, String::from("ids"), 1),
        Some(vec![String::from("batch"), String::from("ids")])
    );
    assert_eq!(dims[1], "classes");
    assert_eq!(indexed_axis_shape(&dims, String::from("ids"), 2), None);
}

#[test]
fn indexed_axis_contract_checks_shapes_and_id_types() {
    use radix_types::NumericWidth;
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let i64_ty = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let d2 = types.intern_index(IndexExpr::Literal(2));
    let d3 = types.intern_index(IndexExpr::Literal(3));
    let d4 = types.intern_index(IndexExpr::Literal(4));
    let source_shape = types.intern_index(IndexExpr::Tuple(vec![d2, d4, d3]));
    let indexed_shape = types.intern_index(IndexExpr::Tuple(vec![d2, d3, d3]));
    let ids_shape = types.intern_index(IndexExpr::Tuple(vec![d3]));
    let rank2_shape = types.intern_index(IndexExpr::Tuple(vec![d3, d2]));
    let source = types.tensor_with_shape(f32_ty, source_shape);
    let indexed = types.tensor_with_shape(f32_ty, indexed_shape);
    let wrong_element = types.tensor_with_shape(f64_ty, indexed_shape);
    let signed = types.tensor_with_shape(i32_ty, ids_shape);
    let unsigned = types.tensor_with_shape(u32_ty, ids_shape);
    let wrong_ids = types.tensor_with_shape(i64_ty, ids_shape);
    let rank2_ids = types.tensor_with_shape(u32_ty, rank2_shape);
    for ids in [signed, unsigned] {
        assert!(super::validate_indexed_axis_contract(source, ids, indexed, 1, &types).is_ok());
    }
    assert!(
        super::validate_indexed_scatter_contract(source, signed, indexed, source, 1, &types)
            .is_ok()
    );
    assert!(
        super::validate_indexed_scatter_contract(source, signed, indexed, indexed, 1, &types)
            .is_err()
    );
    assert!(
        super::validate_indexed_scatter_contract(source, signed, indexed, wrong_element, 1, &types)
            .is_err()
    );
    for (ids, result, axis) in [
        (wrong_ids, indexed, 1),
        (rank2_ids, indexed, 1),
        (signed, indexed, 3),
        (signed, indexed, 0),
        (signed, wrong_element, 1),
    ] {
        assert!(super::validate_indexed_axis_contract(source, ids, result, axis, &types).is_err());
    }
}

#[test]
fn indexed_contract_objects_validate_every_policy() {
    use super::{IndexedGatherContract, IndexedScatterContract, IndexedScatterPolicy};
    use radix_types::NumericWidth;

    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let source_shape = types.intern_index(IndexExpr::Tuple(vec![two, three]));
    let indexed_shape = types.intern_index(IndexExpr::Tuple(vec![two, two]));
    let ids_shape = types.intern_index(IndexExpr::Tuple(vec![two]));
    let source = types.tensor_with_shape(f32_ty, source_shape);
    let indexed = types.tensor_with_shape(f32_ty, indexed_shape);
    for id_element in [i32_ty, u32_ty] {
        let ids = types.tensor_with_shape(id_element, ids_shape);
        let gather = IndexedGatherContract {
            source,
            ids,
            result: indexed,
            axis: 1,
        };
        assert!(gather.validate(&types).is_ok());
        assert!(
            IndexedGatherContract { axis: 2, ..gather }
                .validate(&types)
                .is_err()
        );
        for policy in [
            IndexedScatterPolicy::Overwrite,
            IndexedScatterPolicy::Sum,
            IndexedScatterPolicy::Product,
            IndexedScatterPolicy::Max,
            IndexedScatterPolicy::Min,
        ] {
            let scatter = IndexedScatterContract {
                destination: source,
                ids,
                updates: indexed,
                result: source,
                axis: 1,
                policy,
            };
            assert!(scatter.validate(&types).is_ok());
            assert!(
                IndexedScatterContract {
                    result: indexed,
                    ..scatter
                }
                .validate(&types)
                .is_err()
            );
            assert!(
                IndexedScatterContract { axis: 0, ..scatter }
                    .validate(&types)
                    .is_err()
            );
        }
    }
}

#[test]
fn indexed_scatter_canonical_policy_words_exclude_overwrite_and_other_domains() {
    use super::IndexedScatterPolicy as Policy;

    for (word, expected) in [
        ("summa", Policy::Sum),
        ("factum", Policy::Product),
        ("maxima", Policy::Max),
        ("minima", Policy::Min),
    ] {
        assert_eq!(Policy::from_canonical_word(word), Some(expected));
    }
    for word in [
        "",
        "overwrite",
        "sum",
        "replace",
        "set",
        "asc",
        "المجموع",
        "+",
    ] {
        assert_eq!(Policy::from_canonical_word(word), None, "{word}");
    }
}

#[test]
fn indexed_axis_contract_handles_empty_ids_and_destination_shapes() {
    use radix_types::NumericWidth;
    let mut types = TypeTable::new();
    let value = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let ids_element = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let zero = types.intern_index(IndexExpr::Literal(0));
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let source_shape = types.intern_index(IndexExpr::Tuple(vec![two, three]));
    let ids_shape = types.intern_index(IndexExpr::Tuple(vec![zero]));
    let axis0_shape = types.intern_index(IndexExpr::Tuple(vec![zero, three]));
    let axis1_shape = types.intern_index(IndexExpr::Tuple(vec![two, zero]));
    let source = types.tensor_with_shape(value, source_shape);
    let ids = types.tensor_with_shape(ids_element, ids_shape);
    let axis0 = types.tensor_with_shape(value, axis0_shape);
    let axis1 = types.tensor_with_shape(value, axis1_shape);
    for (axis, updates, wrong_updates) in [(0, axis0, axis1), (1, axis1, axis0)] {
        assert!(super::validate_indexed_axis_contract(source, ids, updates, axis, &types).is_ok());
        assert!(
            super::validate_indexed_scatter_contract(source, ids, updates, source, axis, &types)
                .is_ok()
        );
        assert!(
            super::validate_indexed_axis_contract(source, ids, wrong_updates, axis, &types)
                .is_err()
        );
        assert!(
            super::validate_indexed_scatter_contract(source, ids, updates, updates, axis, &types)
                .is_err()
        );
    }
}

#[test]
fn finalize_indexed_calls_fail_closed() {
    use super::{
        IndexedScatterPolicy, finalize_indexed_gather_contract, finalize_indexed_scatter_contract,
    };
    let bindings = vec![
        int_binding(1, 2),
        int_binding(2, -1),
        int_binding(3, i64::from(u32::MAX) + 1),
        copy_binding(4, 1),
    ];
    let args = [AirValueId(1), AirValueId(5), AirValueId(6)];
    let (op, operands) = finalize_indexed_gather_contract(&bindings, &args[..2]).unwrap();
    assert_eq!(op, AirTensorOp::IndexedGather { axis: 2 });
    assert_eq!(operands, vec![AirValueId(5)]);
    for (word, policy) in [
        (None, IndexedScatterPolicy::Overwrite),
        (Some("summa"), IndexedScatterPolicy::Sum),
        (Some("factum"), IndexedScatterPolicy::Product),
        (Some("maxima"), IndexedScatterPolicy::Max),
        (Some("minima"), IndexedScatterPolicy::Min),
    ] {
        let (op, operands) = finalize_indexed_scatter_contract(&bindings, &args, word).unwrap();
        assert_eq!(op, AirTensorOp::IndexedScatter { axis: 2, policy });
        assert_eq!(operands, vec![AirValueId(5), AirValueId(6)]);
    }
    for axis in [2, 3, 4, 99] {
        assert!(
            finalize_indexed_gather_contract(&bindings, &[AirValueId(axis), AirValueId(5)])
                .is_err()
        );
        assert!(
            finalize_indexed_scatter_contract(
                &bindings,
                &[AirValueId(axis), AirValueId(5), AirValueId(6)],
                None
            )
            .is_err()
        );
    }
    assert!(finalize_indexed_gather_contract(&bindings, &args).is_err());
    assert!(finalize_indexed_scatter_contract(&bindings, &args[..2], None).is_err());
    for word in ["overwrite", "asc", "المجموع", "sum", "unknown"] {
        assert!(finalize_indexed_scatter_contract(&bindings, &args, Some(word)).is_err());
    }
}

#[test]
fn finalize_batched_attention_static_shapes_and_refusals() {
    use super::finalize_batched_attention_contract;
    use radix_types::BuiltinAttentionPolicy;

    let mut types = TypeTable::new();
    let f32_ty = types.primitive(Primitive::Float);
    let make_tensor = |types: &mut TypeTable, dims: &[u64]| {
        let dims = dims
            .iter()
            .map(|&n| types.intern_index(IndexExpr::Literal(n)))
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(dims));
        types.tensor_with_shape(f32_ty, shape)
    };
    let q = make_tensor(&mut types, &[2, 2, 4, 8]);
    let kv = make_tensor(&mut types, &[2, 4, 8]);
    let wrong = make_tensor(&mut types, &[2, 3, 8]);
    let zero = make_tensor(&mut types, &[2, 0, 4, 8]);
    let overflow = make_tensor(&mut types, &[2, u64::try_from(i64::MAX).unwrap(), 4, 8]);
    let dynamic_dim = types.intern_index(IndexExpr::Param(Symbol(99)));
    let two = types.intern_index(IndexExpr::Literal(2));
    let four = types.intern_index(IndexExpr::Literal(4));
    let eight = types.intern_index(IndexExpr::Literal(8));
    let dynamic_shape = types.intern_index(IndexExpr::Tuple(vec![two, dynamic_dim, four, eight]));
    let dynamic = types.tensor_with_shape(f32_ty, dynamic_shape);
    let args = [AirValueId(0), AirValueId(1), AirValueId(2), AirValueId(3)];
    let (op, actual_args) = finalize_batched_attention_contract(
        &types,
        [q, kv, kv],
        args,
        BuiltinAttentionPolicy::Causal,
    )
    .unwrap();
    assert_eq!(
        op,
        AirTensorOp::BatchedAttention {
            policy: BuiltinAttentionPolicy::Causal,
            kv_heads: 2,
            q_per_kv: 2,
            seq: 4,
            head_dim: 8,
            hidden: 32,
        }
    );
    assert_eq!(actual_args, args);
    let (full, _) = finalize_batched_attention_contract(
        &types,
        [q, kv, kv],
        args,
        BuiltinAttentionPolicy::Full,
    )
    .unwrap();
    assert!(matches!(
        full,
        AirTensorOp::BatchedAttention {
            policy: BuiltinAttentionPolicy::Full,
            ..
        }
    ));
    for operands in [
        [q, kv, wrong],
        [q, wrong, wrong],
        [zero, kv, kv],
        [f32_ty, kv, kv],
        [dynamic, kv, kv],
        [overflow, kv, kv],
    ] {
        assert_eq!(
            finalize_batched_attention_contract(
                &types,
                operands,
                args,
                BuiltinAttentionPolicy::Full
            ),
            Err("attention_shape_unsupported")
        );
    }
}

#[test]
fn concrete_attention_policy_decodes_type_ids_without_defaulting_unknowns() {
    use super::concrete_attention_policy;
    use radix_types::{BuiltinAttentionPolicy, Type};

    let mut interner = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    let mut policy = |word: &str| {
        let symbol = interner.intern_raw(word);
        types.intern(Type::Param(symbol))
    };
    let causal = policy(&radix_types::spell_explicit_policy("causal"));
    let full = policy(&radix_types::spell_explicit_policy("full"));
    let symbolic = policy(&radix_types::spell_explicit_policy("Mask"));
    let bare = policy("causal");
    let other = types.primitive(Primitive::Float);
    assert_eq!(
        concrete_attention_policy(&[], &types, &interner),
        Some(BuiltinAttentionPolicy::Full)
    );
    assert_eq!(
        concrete_attention_policy(&[full], &types, &interner),
        Some(BuiltinAttentionPolicy::Full)
    );
    assert_eq!(
        concrete_attention_policy(&[causal], &types, &interner),
        Some(BuiltinAttentionPolicy::Causal)
    );
    for args in [&[symbolic][..], &[bare], &[other], &[full, causal]] {
        assert_eq!(concrete_attention_policy(args, &types, &interner), None);
    }
}

#[test]
fn air_sym_const_closed_vocabulary_round_trips_names() {
    for symbol in [
        AirSymConst::Pi,
        AirSymConst::Tau,
        AirSymConst::E,
        AirSymConst::PosInf,
        AirSymConst::NegInf,
        AirSymConst::Nan,
    ] {
        assert_eq!(AirSymConst::from_name(symbol.name()), Some(symbol));
    }
    assert_eq!(AirSymConst::from_name("PI"), None);
    assert_eq!(AirSymConst::from_name("infinity"), None);
}

#[test]
fn expand_requires_static_aligned_singletons_and_matching_metadata() {
    use super::{expansion_axes, valid_expansion};
    let mut types = TypeTable::new();
    let elem = types.primitive(Primitive::Float);
    let mut tensor = |dims: &[u64]| {
        let axes = dims
            .iter()
            .map(|&d| types.intern_index(IndexExpr::Literal(d)))
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(axes));
        types.tensor_with_shape(elem, shape)
    };
    let source = tensor(&[1, 3, 1]);
    let target = tensor(&[2, 3, 4]);
    let rank_one = tensor(&[3]);
    let mismatch = tensor(&[2, 4, 3]);
    let unknown = types.intern_index(IndexExpr::Unspecified);
    let dynamic = types.tensor_with_shape(elem, unknown);
    assert_eq!(expansion_axes(source, target, &types), Some(vec![0, 2]));
    assert_eq!(expansion_axes(source, source, &types), Some(vec![]));
    assert!(valid_expansion(source, target, &[2, 3, 4], &types));
    assert!(!valid_expansion(source, target, &[2, 3, 5], &types));
    assert!(!valid_expansion(source, target, &[3, 4], &types));
    for (from, to) in [
        (target, source),
        (rank_one, target),
        (source, mismatch),
        (dynamic, target),
        (source, dynamic),
    ] {
        assert_eq!(expansion_axes(from, to, &types), None);
    }
}
