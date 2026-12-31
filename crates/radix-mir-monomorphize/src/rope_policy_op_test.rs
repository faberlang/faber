use super::runtime::{rope_layout_op, softmax_mask_op};
use super::tensor_edge::{
    MirTensorPolicyOp, apply_deferred_tensor_policy, resolve_deferred_tensor_policy_op,
};
use radix_lexer::Span;
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirFunction, MirFunctionId, MirIntrinsic, MirPlace,
    MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator,
    MirTerminatorKind, MirType,
};
use radix_types::TypeId;

#[test]
fn rope_policy_op_mapping() {
    assert_eq!(
        rope_layout_op("interleaved"),
        Some(MirCollectionOp::TensorRope)
    );
    assert_eq!(
        rope_layout_op("half"),
        Some(MirCollectionOp::TensorRopeHalf)
    );
    assert_eq!(rope_layout_op("causal"), None);
    assert_eq!(
        softmax_mask_op("full", MirCollectionOp::TensorSoftmax),
        Some(MirCollectionOp::TensorSoftmax)
    );
    assert_eq!(
        softmax_mask_op("causal", MirCollectionOp::TensorSoftmax),
        Some(MirCollectionOp::TensorCausalMaskedSoftmax)
    );
    assert_eq!(
        softmax_mask_op("full", MirCollectionOp::TensorRope),
        Some(MirCollectionOp::TensorRope)
    );
    assert_eq!(
        softmax_mask_op("half", MirCollectionOp::TensorSoftmax),
        None
    );
}

#[test]
fn deferred_tensor_policy_op_resolution_rejects_unknown_words() {
    let span = Span::default();
    assert_eq!(
        resolve_deferred_tensor_policy_op(MirTensorPolicyOp::RopeLayout, "interleaved", span).ok(),
        Some(MirCollectionOp::TensorRope)
    );
    assert_eq!(
        resolve_deferred_tensor_policy_op(MirTensorPolicyOp::RopeLayout, "half", span).ok(),
        Some(MirCollectionOp::TensorRopeHalf)
    );
    assert!(
        resolve_deferred_tensor_policy_op(MirTensorPolicyOp::RopeLayout, "causal", span).is_err()
    );

    assert_eq!(
        resolve_deferred_tensor_policy_op(MirTensorPolicyOp::SoftmaxMask, "full", span).ok(),
        Some(MirCollectionOp::TensorSoftmax)
    );
    assert_eq!(
        resolve_deferred_tensor_policy_op(MirTensorPolicyOp::SoftmaxMask, "causal", span).ok(),
        Some(MirCollectionOp::TensorCausalMaskedSoftmax)
    );
    assert!(
        resolve_deferred_tensor_policy_op(MirTensorPolicyOp::SoftmaxMask, "half", span).is_err()
    );
}

fn stub_function_with_collection_call(destination: MirTempId, op: MirCollectionOp) -> MirFunction {
    let span = Span::default();
    let ty = MirType::semantic(TypeId(0));
    MirFunction {
        id: MirFunctionId(0),
        name: None,
        source: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: vec![MirTemp {
            id: destination,
            ty,
            span,
        }],
        return_ty: ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(destination)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(op),
                        args: Vec::new(),
                        return_ty: ty,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        span,
    }
}

#[test]
fn apply_deferred_tensor_policy_rewrites_rope_and_softmax_placeholders() {
    let span = Span::default();
    let dest = MirTempId(3);

    let mut rope_fn = stub_function_with_collection_call(dest, MirCollectionOp::TensorRope);
    apply_deferred_tensor_policy(
        &mut rope_fn,
        super::MirTensorPolicyDestination::Temp(dest),
        MirTensorPolicyOp::RopeLayout,
        MirCollectionOp::TensorRopeHalf,
        span,
    )
    .expect("rope placeholder rewrites to TensorRopeHalf");
    let MirStatementKind::RuntimeCall { call, .. } = &rope_fn.blocks[0].statements[0].kind else {
        panic!("expected runtime call");
    };
    assert_eq!(
        call.intrinsic,
        MirIntrinsic::Collection(MirCollectionOp::TensorRopeHalf)
    );

    let mut softmax_fn = stub_function_with_collection_call(dest, MirCollectionOp::TensorSoftmax);
    apply_deferred_tensor_policy(
        &mut softmax_fn,
        super::MirTensorPolicyDestination::Temp(dest),
        MirTensorPolicyOp::SoftmaxMask,
        MirCollectionOp::TensorCausalMaskedSoftmax,
        span,
    )
    .expect("softmax placeholder rewrites to TensorCausalMaskedSoftmax");
    let MirStatementKind::RuntimeCall { call, .. } = &softmax_fn.blocks[0].statements[0].kind
    else {
        panic!("expected runtime call");
    };
    assert_eq!(
        call.intrinsic,
        MirIntrinsic::Collection(MirCollectionOp::TensorCausalMaskedSoftmax)
    );

    let mut missing_fn =
        stub_function_with_collection_call(MirTempId(9), MirCollectionOp::TensorRope);
    assert!(
        apply_deferred_tensor_policy(
            &mut missing_fn,
            super::MirTensorPolicyDestination::Temp(dest),
            MirTensorPolicyOp::RopeLayout,
            MirCollectionOp::TensorRopeHalf,
            span,
        )
        .is_err()
    );
}
