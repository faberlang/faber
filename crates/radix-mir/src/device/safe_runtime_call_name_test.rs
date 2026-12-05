//! The device safe list refuses the math runtime calls by function name, not
//! the variant Debug: a kernel containing one records a
//! `kernel runtime call tensor hypot` / `tensor atan2` / `tensor expm1`
//! gap, and the scalar lifts name their function the same way.

use super::runtime_call_op_name;
use crate::{MirCollectionOp, MirIntrinsic};
use radix_types::{MirBinaryMathFunction, MirMathFunction};

#[test]
fn binary_tensor_lifts_are_refused_by_function_name() {
    for (function, name) in [
        (MirBinaryMathFunction::Hypot, "tensor hypot"),
        (MirBinaryMathFunction::Atan2, "tensor atan2"),
    ] {
        assert_eq!(
            runtime_call_op_name(&MirIntrinsic::Collection(MirCollectionOp::TensorMath2(
                function
            ))),
            name,
        );
    }
}

/// The unary tensor and scalar lifts name their function too: the operation
/// name reaches the source-facing refusal, never the variant Debug.
#[test]
fn the_unary_tensor_and_scalar_lifts_name_their_function() {
    for (function, name) in [
        (MirMathFunction::Sqrt, "tensor sqrt"),
        (MirMathFunction::Exp2, "tensor exp2"),
        (MirMathFunction::Expm1, "tensor expm1"),
    ] {
        assert_eq!(
            runtime_call_op_name(&MirIntrinsic::Collection(MirCollectionOp::TensorMath(
                function
            ))),
            name,
        );
    }
    for (function, name) in [
        (MirMathFunction::Tanh, "scalar tanh"),
        (MirMathFunction::Log1p, "scalar log1p"),
    ] {
        assert_eq!(
            runtime_call_op_name(&MirIntrinsic::Collection(MirCollectionOp::ScalarMath(
                function
            ))),
            name,
        );
    }
}

#[test]
fn binary_scalar_calls_and_unrelated_collection_name() {
    for (op, name) in [
        (MirCollectionOp::Hypot, "scalar hypot"),
        (MirCollectionOp::Atan2, "scalar atan2"),
        (MirCollectionOp::ArrayAdd, "ArrayAdd"),
    ] {
        assert_eq!(runtime_call_op_name(&MirIntrinsic::Collection(op)), name);
    }
}

#[test]
fn permute_recipe_admission_does_not_admit_unrelated_tensor_slices() {
    let map = crate::MirTensorPermute::from_usizes(&[1, 2, 0]).unwrap();
    assert!(super::is_admitted_recipe_intrinsic(
        &MirIntrinsic::TensorPermute(map)
    ));
    assert!(!super::is_admitted_recipe_intrinsic(
        &MirIntrinsic::Collection(MirCollectionOp::TensorSlice)
    ));
}
