use super::RowCall;
use radix_mir::{MirCollectionOp, MirConstant, MirOperand};

fn int(value: i64) -> MirOperand {
    MirOperand::Constant(MirConstant::Int(value))
}

#[test]
fn each_row_operation_names_its_operands_and_refuses_another_arity() {
    let args: Vec<MirOperand> = (0..5).map(int).collect();
    let rms = RowCall::of(MirCollectionOp::TensorRmsNorm, &args[..4]).unwrap();
    assert_eq!(rms.epsilon, Some(&args[2]));
    assert_eq!(rms.gamma, Some(&args[3]));
    assert_eq!(rms.beta, None);
    assert!(RowCall::of(MirCollectionOp::TensorRmsNorm, &args[..3]).is_none());
    let layer = RowCall::of(MirCollectionOp::TensorLayerNorm, &args[..3]).unwrap();
    assert_eq!((layer.gamma, layer.beta), (None, None));
    let affine = RowCall::of(MirCollectionOp::TensorLayerNorm, &args).unwrap();
    assert_eq!(
        (affine.gamma, affine.beta),
        (Some(&args[3]), Some(&args[4]))
    );
    let softmax = RowCall::of(MirCollectionOp::TensorSoftmax, &args[..1]).unwrap();
    assert_eq!(softmax.input, &args[0]);
    assert!(RowCall::of(MirCollectionOp::TensorSoftmax, &args[..2]).is_none());
    assert!(RowCall::of(MirCollectionOp::TensorAdd, &args[..2]).is_none());
}
