use super::runtime::{rope_layout_op, softmax_mask_op};
use radix_mir::MirCollectionOp;

#[test]
fn rope_policy_op_mapping() {
    assert_eq!(rope_layout_op("interleaved"), MirCollectionOp::TensorRope);
    assert_eq!(rope_layout_op("half"), MirCollectionOp::TensorRopeHalf);
    assert_eq!(
        softmax_mask_op("full", MirCollectionOp::TensorSoftmax),
        MirCollectionOp::TensorSoftmax
    );
    assert_eq!(
        softmax_mask_op("causal", MirCollectionOp::TensorSoftmax),
        MirCollectionOp::TensorCausalMaskedSoftmax
    );
    assert_eq!(
        softmax_mask_op("full", MirCollectionOp::TensorRope),
        MirCollectionOp::TensorRope
    );
}
