//! Independent-reference fail-closed contract: a malformed or hand-built
//! companion must surface `IndependentReferenceError`, never an index panic.
//! Also covers Abs kernel-unit derivation for the equivalence-gate label table.

use super::{
    ExpectedCollectionOp, KernelUnitShape, OriginFunctionKind, derive_expected_kernel_sequence,
    reference_gradients_f32,
};
use crate::nodes::{
    AirBinOp, AirBinding, AirBlock, AirExpr, AirFieldKey, AirFunction, AirFunctionId, AirLiteral,
    AirOriginRole, AirParam, AirTensorOp, AirValueId,
};
use radix_hir::{DefId, HirParamMode};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{IndexExpr, Primitive, TypeId, TypeTable};

const N: usize = 2;

fn param(value: u32) -> AirParam {
    AirParam {
        value: AirValueId(value),
        source: DefId(value),
        name: None,
        ty: TypeId(1),
        mode: HirParamMode::Owned,
        span: Span::default(),
    }
}

fn binding(value: u32, expr: AirExpr) -> AirBinding {
    AirBinding {
        value: AirValueId(value),
        expr,
        ty: TypeId(1),
        span: Span::default(),
        role: AirOriginRole::Primal,
    }
}

/// A companion with `param_count` parameters (values `0..param_count`) and
/// the given straight-line bindings.
fn companion(param_count: u32, bindings: Vec<AirBinding>) -> AirFunction {
    let result = bindings.last().map(|b| b.value);
    AirFunction {
        id: AirFunctionId(0),
        source: DefId(100),
        name: Symbol(1),
        params: (0..param_count).map(param).collect(),
        body: AirBlock::new(bindings, result, Span::default()),
        return_ty: TypeId(1),
        span: Span::default(),
        role: AirOriginRole::Primal,
        device: false,
    }
}

fn input(base: f64) -> Vec<f64> {
    vec![base; N]
}

#[test]
fn fail_closed_when_input_length_does_not_match_element_count() {
    let function = companion(
        2,
        vec![
            binding(2, AirExpr::Copy(AirValueId(0))),
            binding(3, AirExpr::Tuple(vec![AirValueId(2)])),
        ],
    );

    let result = reference_gradients_f32(&function, &[vec![1.0]], 1.0, N, None);

    assert!(result.is_err(), "short tensor input: {result:?}");
}

#[test]
fn fail_closed_when_inputs_outnumber_companion_params() {
    let function = companion(
        2,
        vec![
            binding(2, AirExpr::Copy(AirValueId(0))),
            binding(3, AirExpr::Copy(AirValueId(1))),
            binding(4, AirExpr::Tuple(vec![AirValueId(2), AirValueId(3)])),
        ],
    );
    let inputs = [input(1.0), input(2.0), input(3.0)];

    let result = reference_gradients_f32(&function, &inputs, 1.0, N, None);

    assert!(
        result.is_err(),
        "three inputs against two params: {result:?}"
    );
}

#[test]
fn fail_closed_when_result_tuple_has_fewer_slots_than_inputs() {
    let function = companion(
        3,
        vec![
            binding(3, AirExpr::Copy(AirValueId(0))),
            binding(4, AirExpr::Copy(AirValueId(1))),
            binding(5, AirExpr::Tuple(vec![AirValueId(3), AirValueId(4)])),
        ],
    );
    let inputs = [input(1.0), input(2.0), input(3.0)];

    let result = reference_gradients_f32(&function, &inputs, 1.0, N, None);

    assert!(
        result.is_err(),
        "two result slots, three inputs: {result:?}"
    );
}

#[test]
fn fail_closed_when_field_position_is_past_tuple_width() {
    let function = companion(
        1,
        vec![
            binding(1, AirExpr::Tuple(vec![AirValueId(0)])),
            binding(
                2,
                AirExpr::Field {
                    object: AirValueId(1),
                    field: AirFieldKey::Position(1),
                },
            ),
        ],
    );

    let result = reference_gradients_f32(&function, &[input(1.0)], 1.0, N, None);

    assert!(result.is_err(), "position 1 of a 1-tuple: {result:?}");
}

#[test]
fn fail_closed_when_field_position_indexes_a_non_tuple() {
    let function = companion(
        1,
        vec![
            binding(1, AirExpr::Copy(AirValueId(0))),
            binding(
                2,
                AirExpr::Field {
                    object: AirValueId(1),
                    field: AirFieldKey::Position(1),
                },
            ),
        ],
    );

    let result = reference_gradients_f32(&function, &[input(1.0)], 1.0, N, None);

    assert!(result.is_err(), "position 1 of a non-tuple: {result:?}");
}

#[test]
fn fail_closed_when_tensor_op_has_no_args() {
    let function = companion(
        1,
        vec![binding(
            1,
            AirExpr::TensorOp {
                op: AirTensorOp::Neg,
                args: Vec::new(),
            },
        )],
    );

    let result = reference_gradients_f32(&function, &[input(1.0)], 1.0, N, None);

    assert!(result.is_err(), "empty-args tensor op: {result:?}");
}

#[test]
fn fail_closed_when_binary_tensor_op_has_one_arg() {
    let function = companion(
        1,
        vec![binding(
            1,
            AirExpr::TensorOp {
                op: AirTensorOp::Add,
                args: vec![AirValueId(0)],
            },
        )],
    );

    let result = reference_gradients_f32(&function, &[input(1.0)], 1.0, N, None);

    assert!(result.is_err(), "single-arg Add: {result:?}");
}

/// Control: a well-formed two-gradient companion still evaluates, so the
/// guards above reject only malformed shapes.
#[test]
fn well_formed_companion_still_evaluates_gradients() {
    let function = companion(
        3,
        vec![
            binding(
                3,
                AirExpr::TensorOp {
                    op: AirTensorOp::Add,
                    args: vec![AirValueId(0), AirValueId(1)],
                },
            ),
            binding(4, AirExpr::Tuple(vec![AirValueId(3), AirValueId(1)])),
            binding(
                5,
                AirExpr::Field {
                    object: AirValueId(4),
                    field: AirFieldKey::Position(1),
                },
            ),
            binding(6, AirExpr::Tuple(vec![AirValueId(5), AirValueId(3)])),
        ],
    );
    let inputs = [input(1.0), input(2.0)];

    let grads = reference_gradients_f32(&function, &inputs, 1.0, N, None)
        .map_err(|e| e.message)
        .unwrap_or_default();

    assert_eq!(grads, vec![vec![2.0_f32; N], vec![3.0_f32; N]]);
}

/// An exact-decimal leaf resolves through the caller-supplied interner and
/// broadcasts like the pre-prior work Float leaf, so fold-off (keep-authored-
/// constants) companions stay reference-checkable (follow-up prior work).
#[test]
fn exact_dec_leaf_evaluates_with_the_supplied_interner() {
    let mut interner = Interner::new();
    let text = interner.intern_raw("2.5");
    let function = companion(
        1,
        vec![
            binding(2, AirExpr::Literal(AirLiteral::ExactDec(text))),
            binding(3, AirExpr::Tuple(vec![AirValueId(2)])),
        ],
    );

    let grads = reference_gradients_f32(&function, &[input(1.0)], 1.0, N, Some(&interner))
        .map_err(|e| e.message)
        .unwrap_or_default();

    assert_eq!(grads, vec![vec![2.5_f32; N]]);
}

/// An exact decimal also feeds companion arithmetic, combined with the
/// upstream-seeded tensor path.
#[test]
fn exact_dec_literal_feeds_companion_arithmetic_with_the_supplied_interner() {
    let mut interner = Interner::new();
    let text = interner.intern_raw("0.5");
    let function = companion(
        2,
        vec![
            binding(
                2,
                AirExpr::TensorOp {
                    op: AirTensorOp::Mul,
                    args: vec![AirValueId(0), AirValueId(1)],
                },
            ),
            binding(3, AirExpr::Literal(AirLiteral::ExactDec(text))),
            binding(
                4,
                AirExpr::Binary {
                    op: AirBinOp::Mul,
                    lhs: AirValueId(2),
                    rhs: AirValueId(3),
                },
            ),
            binding(5, AirExpr::Tuple(vec![AirValueId(4)])),
        ],
    );
    let inputs = [input(3.0)];

    let grads = reference_gradients_f32(&function, &inputs, 1.0, N, Some(&interner))
        .map_err(|e| e.message)
        .unwrap_or_default();

    // grad_x = x * upstream * 0.5.
    assert_eq!(grads, vec![vec![1.5_f32; N]]);
}

/// Without an interner the oracle cannot resolve authored digit text and
/// keeps refusing the leaf: it never silently passes an unresolved form.
#[test]
fn exact_dec_leaf_without_an_interner_fails_closed() {
    let mut interner = Interner::new();
    let text = interner.intern_raw("2.5");
    let function = companion(
        1,
        vec![
            binding(2, AirExpr::Literal(AirLiteral::ExactDec(text))),
            binding(3, AirExpr::Tuple(vec![AirValueId(2)])),
        ],
    );

    let result = reference_gradients_f32(&function, &[input(1.0)], 1.0, N, None);

    assert!(result.is_err(), "exact_dec without an interner: {result:?}");
}

/// Exact-decimal text that does not parse as a decimal number is refused,
/// mirroring the AIR→MIR collapse refusal for the same form.
#[test]
fn exact_dec_leaf_with_non_decimal_text_fails_closed() {
    let mut interner = Interner::new();
    let text = interner.intern_raw("not-authored-digits");
    let function = companion(
        1,
        vec![
            binding(2, AirExpr::Literal(AirLiteral::ExactDec(text))),
            binding(3, AirExpr::Tuple(vec![AirValueId(2)])),
        ],
    );

    let result = reference_gradients_f32(&function, &[input(1.0)], 1.0, N, Some(&interner));

    assert!(result.is_err(), "non-decimal exact_dec text: {result:?}");
}

/// Table guard: a not-yet refusal carries the `_not_yet` identity while an
/// unsupported refusal carries none, and both keep their rendered message.
#[test]
fn not_yet_refusals_carry_the_not_yet_identity() {
    for (error, is_gap) in [
        (super::not_yet("a shape"), true),
        (super::unsupported("a shape"), false),
    ] {
        let reason = error.reason;
        assert_eq!(
            reason.is_some_and(|reason| reason.ends_with("_not_yet")),
            is_gap,
            "{reason:?}"
        );
    }
}

/// Abs is a collection kernel unit: `from_tensor_op` maps it to
/// `TensorMathAbs` with the production Debug label `TensorMath(Abs)`.
#[test]
fn abs_binding_derives_tensor_math_abs_kernel_unit() {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(N as u64));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);

    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(10),
        name: Symbol(1),
        params: vec![AirParam {
            value: AirValueId(0),
            source: DefId(11),
            name: Some(Symbol(2)),
            ty: tensor_ty,
            mode: HirParamMode::Owned,
            span: Span::default(),
        }],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Abs,
                    args: vec![AirValueId(0)],
                },
                ty: tensor_ty,
                span: Span::default(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            Span::default(),
        ),
        return_ty: tensor_ty,
        span: Span::default(),
        device: false,
        role: AirOriginRole::Primal,
    };
    // Empty companion: Abs is forward-only and has no reverse rule.
    let companion = companion(0, Vec::new());

    let sequence = derive_expected_kernel_sequence(&primal, &companion, &types);

    assert_eq!(sequence.forward_units.len(), 1);
    assert!(sequence.companion_units.is_empty());
    let unit = &sequence.forward_units[0];
    assert_eq!(unit.origin, OriginFunctionKind::Primal);
    assert_eq!(unit.binding_index, 0);
    assert_eq!(unit.op, ExpectedCollectionOp::TensorMathAbs);
    assert_eq!(unit.op.shape(), KernelUnitShape::Elementwise);
    assert_eq!(unit.op.label(), "TensorMath(Abs)");
    assert_eq!(unit.element_count, N);
    assert_eq!(
        sequence.expected_collection_op_labels(),
        ["TensorMath(Abs)"]
    );
}

#[test]
fn reference_gradients_f32_rounds_exact_trees_at_materialize() {
    use radix_types::NumericWidth;
    let mut interner = Interner::new();
    let a = interner.intern_raw("16777217.0");
    let b = interner.intern_raw("16777216.0");
    let halfway = interner.intern_raw("1.00000017881393421514957253748434595763683319091796875");
    let half = interner.intern_raw("1.0001");
    let function = companion(
        4,
        vec![
            binding(4, AirExpr::Literal(AirLiteral::ExactDec(a))),
            binding(5, AirExpr::Literal(AirLiteral::ExactDec(b))),
            binding(
                6,
                AirExpr::Binary {
                    op: AirBinOp::Sub,
                    lhs: AirValueId(4),
                    rhs: AirValueId(5),
                },
            ),
            binding(
                7,
                AirExpr::Materialize {
                    width: NumericWidth::F32,
                    value: AirValueId(6),
                },
            ),
            binding(8, AirExpr::Literal(AirLiteral::ExactDec(halfway))),
            binding(
                9,
                AirExpr::Materialize {
                    width: NumericWidth::F32,
                    value: AirValueId(8),
                },
            ),
            binding(10, AirExpr::Literal(AirLiteral::ExactDec(half))),
            binding(
                11,
                AirExpr::Materialize {
                    width: NumericWidth::F16,
                    value: AirValueId(10),
                },
            ),
            binding(
                12,
                AirExpr::Tuple(vec![AirValueId(7), AirValueId(9), AirValueId(11)]),
            ),
        ],
    );
    let result = reference_gradients_f32(
        &function,
        &[input(0.0), input(0.0), input(0.0)],
        1.0,
        N,
        Some(&interner),
    )
    .unwrap();
    assert_eq!(
        result,
        vec![
            vec![1.0; N],
            vec![f32::from_bits(0x3f800001); N],
            vec![1.0; N]
        ]
    );
    assert!(
        reference_gradients_f32(
            &function,
            &[input(0.0), input(0.0), input(0.0)],
            1.0,
            N,
            None
        )
        .is_err()
    );
}

#[test]
fn materialize_rejects_unsupported_widths_and_tensor_operands() {
    use radix_types::NumericWidth;
    let mut interner = Interner::new();
    let text = interner.intern_raw("1.0");
    for (value, width) in [
        (AirValueId(2), NumericWidth::I32),
        (AirValueId(0), NumericWidth::F32),
    ] {
        let function = companion(
            2,
            vec![
                binding(2, AirExpr::Literal(AirLiteral::ExactDec(text))),
                binding(3, AirExpr::Materialize { width, value }),
                binding(4, AirExpr::Tuple(vec![AirValueId(3)])),
            ],
        );
        assert!(
            reference_gradients_f32(&function, &[input(1.0)], 1.0, N, Some(&interner)).is_err()
        );
    }
}

#[test]
fn materialize_exact_arithmetic_and_refuse_unrepresentable_trees() {
    use crate::nodes::{AirSymConst, AirUnOp};
    use radix_types::NumericWidth;
    let mut interner = Interner::new();
    let one = interner.intern_raw("1.0");
    let three = interner.intern_raw("3.0");
    let function = companion(
        2,
        vec![
            binding(2, AirExpr::Literal(AirLiteral::ExactDec(one))),
            binding(3, AirExpr::Literal(AirLiteral::ExactDec(three))),
            binding(
                4,
                AirExpr::Binary {
                    op: AirBinOp::Div,
                    lhs: AirValueId(2),
                    rhs: AirValueId(3),
                },
            ),
            binding(
                5,
                AirExpr::Unary {
                    op: AirUnOp::Neg,
                    operand: AirValueId(4),
                },
            ),
            binding(6, AirExpr::Copy(AirValueId(5))),
            binding(
                7,
                AirExpr::Materialize {
                    width: NumericWidth::BF16,
                    value: AirValueId(6),
                },
            ),
            binding(8, AirExpr::Tuple(vec![AirValueId(7)])),
        ],
    );
    let result =
        reference_gradients_f32(&function, &[input(0.0)], 1.0, N, Some(&interner)).unwrap();
    assert_eq!(result, vec![vec![-0.333984375; N]]);
    for expr in [
        AirExpr::Literal(AirLiteral::SymConst(AirSymConst::Pi)),
        AirExpr::Binary {
            op: AirBinOp::Div,
            lhs: AirValueId(2),
            rhs: AirValueId(3),
        },
    ] {
        let function = companion(
            2,
            vec![
                binding(2, AirExpr::Literal(AirLiteral::Int(1))),
                binding(3, AirExpr::Literal(AirLiteral::Int(0))),
                binding(4, expr),
                binding(
                    5,
                    AirExpr::Materialize {
                        width: NumericWidth::F32,
                        value: AirValueId(4),
                    },
                ),
                binding(6, AirExpr::Tuple(vec![AirValueId(5)])),
            ],
        );
        assert!(
            reference_gradients_f32(&function, &[input(0.0)], 1.0, N, Some(&interner)).is_err()
        );
    }
}
