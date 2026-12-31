//! Companion unit tests for pure tensor operation code and symbol selection tables.

use radix_mir::{
    MirBuiltinEdgePolicy, MirCollectionOp, MirConstant, MirIntrinsic, MirLiftOp, MirOperand,
};
use radix_types::{MirBinaryMathFunction, MirMathFunction};

use crate::abi;

use super::{
    indexed_row_constants, tensor_binary_op_code, tensor_edge_policy_code, tensor_lift_op_code,
    tensor_lift_symbol, tensor_row_op_code, tensor_unary_op_code,
};

#[test]
fn indexed_row_constants_require_valid_axis_and_policy() {
    let c = |n| MirOperand::Constant(MirConstant::Int(n));
    assert_eq!(indexed_row_constants(10, &[c(0), c(0), c(2)]), Some((2, 0)));
    for policy in 0..=4 {
        assert_eq!(
            indexed_row_constants(11, &[c(0), c(0), c(0), c(1), c(policy)]),
            Some((1, policy))
        );
    }
    assert_eq!(indexed_row_constants(10, &[c(0), c(0), c(-1)]), None);
    assert_eq!(
        indexed_row_constants(11, &[c(0), c(0), c(0), c(1), c(5)]),
        None
    );
    assert_eq!(
        indexed_row_constants(11, &[c(0), c(0), c(0), c(1), c(-1)]),
        None
    );
    assert_eq!(
        indexed_row_constants(11, &[c(0), c(0), c(0), c(-1), c(0)]),
        None
    );
    assert_eq!(
        indexed_row_constants(
            10,
            &[c(0), c(0), MirOperand::Constant(MirConstant::Bool(true))]
        ),
        None
    );
    assert_eq!(indexed_row_constants(10, &[c(0), c(0)]), None);
    assert_eq!(indexed_row_constants(9, &[c(0), c(0), c(1)]), None);
}

#[test]
fn tensor_row_op_codes_validate_operation_and_arity() {
    let valid = [
        (MirCollectionOp::TensorSoftmax, 1, 0),
        (MirCollectionOp::TensorCausalMaskedSoftmax, 1, 1),
        (MirCollectionOp::TensorRmsNorm, 4, 2),
        (MirCollectionOp::TensorLayerNorm, 3, 3),
        (MirCollectionOp::TensorLayerNorm, 4, 3),
        (MirCollectionOp::TensorLayerNorm, 5, 3),
        (MirCollectionOp::TensorCruxEntropia, 2, 4),
        (MirCollectionOp::TensorNorm, 1, 5),
        (MirCollectionOp::TensorGather, 2, 6),
        (MirCollectionOp::TensorRope, 4, 7),
        (MirCollectionOp::TensorRopeHalf, 4, 8),
        (MirCollectionOp::TensorSumAxis, 2, 9),
        (MirCollectionOp::TensorIndexedGather, 3, 10),
        (MirCollectionOp::TensorIndexedScatter, 5, 11),
    ];
    for (op, arity, expected) in valid {
        assert_eq!(
            tensor_row_op_code(op, arity),
            Some(expected),
            "{op:?}/{arity}"
        );
    }
    let invalid = [
        (MirCollectionOp::TensorSoftmax, 2),
        (MirCollectionOp::TensorRmsNorm, 3),
        (MirCollectionOp::TensorLayerNorm, 2),
        (MirCollectionOp::TensorLayerNorm, 6),
        (MirCollectionOp::TensorSumAxis, 1),
        (MirCollectionOp::TensorGather, 3),
        (MirCollectionOp::TensorIndexedGather, 2),
        (MirCollectionOp::TensorIndexedGather, 4),
        (MirCollectionOp::TensorIndexedScatter, 4),
        (MirCollectionOp::TensorIndexedScatter, 6),
        (MirCollectionOp::Length, 1),
    ];
    for (op, arity) in invalid {
        assert_eq!(tensor_row_op_code(op, arity), None, "{op:?}/{arity}");
    }
}

#[test]
fn tensor_unary_and_binary_op_codes_cover_all_supported_variants() {
    let unary = [
        (MirCollectionOp::TensorMath(MirMathFunction::Abs), 0),
        (MirCollectionOp::TensorMath(MirMathFunction::Sqrt), 1),
        (MirCollectionOp::TensorMath(MirMathFunction::Cbrt), 2),
        (MirCollectionOp::TensorMath(MirMathFunction::Exp), 3),
        (MirCollectionOp::TensorMath(MirMathFunction::Ln), 4),
        (MirCollectionOp::TensorMath(MirMathFunction::Log10), 5),
        (MirCollectionOp::TensorMath(MirMathFunction::Sin), 6),
        (MirCollectionOp::TensorMath(MirMathFunction::Cos), 7),
        (MirCollectionOp::TensorMath(MirMathFunction::Tan), 8),
        (MirCollectionOp::TensorMath(MirMathFunction::Asin), 9),
        (MirCollectionOp::TensorMath(MirMathFunction::Acos), 10),
        (MirCollectionOp::TensorMath(MirMathFunction::Atan), 11),
        (MirCollectionOp::TensorMath(MirMathFunction::Sinh), 12),
        (MirCollectionOp::TensorMath(MirMathFunction::Cosh), 13),
        (MirCollectionOp::TensorMath(MirMathFunction::Tanh), 14),
        (MirCollectionOp::TensorMath(MirMathFunction::Asinh), 15),
        (MirCollectionOp::TensorMath(MirMathFunction::Acosh), 16),
        (MirCollectionOp::TensorMath(MirMathFunction::Atanh), 17),
        (MirCollectionOp::TensorMath(MirMathFunction::Exp2), 18),
        (MirCollectionOp::TensorMath(MirMathFunction::Log2), 19),
        (MirCollectionOp::TensorMath(MirMathFunction::Expm1), 20),
        (MirCollectionOp::TensorMath(MirMathFunction::Log1p), 21),
        (MirCollectionOp::TensorRelu, 100),
        (MirCollectionOp::TensorGelu, 101),
    ];
    for (op, expected) in unary {
        assert_eq!(tensor_unary_op_code(op), Some(expected), "{op:?}");
    }
    assert_eq!(tensor_unary_op_code(MirCollectionOp::TensorTranspose), None);

    assert_eq!(tensor_binary_op_code(MirBinaryMathFunction::Atan2), 0);
    assert_eq!(tensor_binary_op_code(MirBinaryMathFunction::Hypot), 1);

    assert_eq!(tensor_edge_policy_code(MirBuiltinEdgePolicy::Clamp), 0);
    assert_eq!(tensor_edge_policy_code(MirBuiltinEdgePolicy::Reflect), 1);
    assert_eq!(tensor_edge_policy_code(MirBuiltinEdgePolicy::Wrap), 2);
}

#[test]
fn tensor_lift_codes_and_symbol_routing_preserve_method_vs_lift_boundaries() {
    let lifted = [
        (MirLiftOp::Add, 0),
        (MirLiftOp::Sub, 1),
        (MirLiftOp::Mul, 2),
        (MirLiftOp::Div, 3),
        (MirLiftOp::Mod, 4),
        (MirLiftOp::Neg, 5),
        (MirLiftOp::TrueDiv, 6),
        (MirLiftOp::Max, 7),
        (MirLiftOp::Min, 8),
        (MirLiftOp::Eq, 11),
        (MirLiftOp::NotEq, 12),
        (MirLiftOp::Lt, 13),
        (MirLiftOp::Gt, 14),
        (MirLiftOp::LtEq, 15),
        (MirLiftOp::GtEq, 16),
        (MirLiftOp::Not, 17),
        (MirLiftOp::And, 18),
        (MirLiftOp::Or, 19),
        (MirLiftOp::Coalesce, 20),
    ];
    for (op, code) in lifted {
        assert_eq!(tensor_lift_op_code(op), Some(code), "{op:?}");
    }
    assert_eq!(tensor_lift_op_code(MirLiftOp::WholeEq), None);
    assert_eq!(tensor_lift_op_code(MirLiftOp::WholeNotEq), None);

    for legacy in [
        MirCollectionOp::TensorAdd,
        MirCollectionOp::TensorSub,
        MirCollectionOp::TensorMul,
        MirCollectionOp::TensorDiv,
        MirCollectionOp::TensorNeg,
    ] {
        assert_eq!(
            tensor_lift_symbol(&MirIntrinsic::Collection(legacy), 0).name,
            abi::device::TENSOR_METHOD.name
        );
    }
    assert_eq!(
        tensor_lift_symbol(&MirIntrinsic::TensorLift(MirLiftOp::Add), 0).name,
        abi::device::TENSOR_LIFT.name
    );
    assert_eq!(
        tensor_lift_symbol(&MirIntrinsic::TensorLift(MirLiftOp::Mul), 2).name,
        abi::device::TENSOR_LIFT.name
    );
    assert_eq!(
        tensor_lift_symbol(&MirIntrinsic::TensorLift(MirLiftOp::Div), 3).name,
        abi::device::TENSOR_ARITHMETIC.name
    );
}
