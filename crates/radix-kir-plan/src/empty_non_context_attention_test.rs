use super::*;

#[test]
fn empty_projection_contract_reaches_signature_and_valid_plan() {
    let mut types = TypeTable::new();
    let input = rank2_tensor_ty(&mut types, [0, 24]);
    let weights = rank2_tensor_ty(&mut types, [24, 8]);
    let output = rank3_tensor_ty(&mut types, [2, 0, 4]);
    let mut function = matmul_function_over(input, weights, output);
    function.locals.push(MirLocal {
        id: MirLocalId(2),
        name: None,
        ty: output,
        mutable: true,
        span: test_span(),
    });
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    call.intrinsic = MirIntrinsic::Collection(MirCollectionOp::TensorBatchedAttention);
    call.args.extend(
        [6, 2, 2, 3, 0, 4, 24]
            .into_iter()
            .map(|n| MirOperand::Constant(MirConstant::Int(n))),
    );
    let validation = MirValidationContext::new(&types);
    let contract = collection_op_contract(&function, &validation)
        .unwrap()
        .unwrap();
    let signature = contract_shape_signature(&function, &contract, &validation).unwrap();
    assert_eq!(signature.input.element_count, 0);
    assert_eq!(signature.output.element_count, 0);
    let plan = kernel_plan_for_function(&function, &signature, &validation)
        .unwrap()
        .unwrap();
    plan.validate().unwrap();
    let CollectionKernelPlan::BatchedAttention(plan) = plan else {
        panic!("attention plan")
    };
    assert_eq!(plan.output_strides, [4, 4, 1, 1]);
    assert_eq!(plan.seq, 0);
    let mut invalid = plan;
    invalid.head_dim = 0;
    assert!(
        CollectionKernelPlan::BatchedAttention(invalid)
            .validate()
            .is_err()
    );
    invalid = plan;
    invalid.output_strides[0] = 0;
    assert!(
        CollectionKernelPlan::BatchedAttention(invalid)
            .validate()
            .is_err()
    );
    invalid = plan;
    invalid.kv_heads = u64::MAX;
    invalid.q_per_kv = 2;
    assert!(
        CollectionKernelPlan::BatchedAttention(invalid)
            .validate()
            .is_err()
    );
}
