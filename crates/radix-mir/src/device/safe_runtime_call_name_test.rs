//! The device safe list refuses the binary tensor lifts by function name, not
//! the variant Debug: a kernel containing one records a
//! `kernel runtime call tensor hypot` / `tensor atan2` gap.

use super::runtime_call_op_name;
use crate::{MirCollectionOp, MirIntrinsic};
use radix_types::MirBinaryMathFunction;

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

/// The neighbouring unary lift keeps its variant-Debug naming: the refusal
/// name change covers only the binary lifts this change introduced.
#[test]
fn the_unary_tensor_math_lift_keeps_the_variant_debug_name() {
    assert_eq!(
        runtime_call_op_name(&MirIntrinsic::Collection(MirCollectionOp::TensorMath(
            radix_types::MirMathFunction::Sqrt
        ))),
        "TensorMath(Sqrt)",
    );
}
