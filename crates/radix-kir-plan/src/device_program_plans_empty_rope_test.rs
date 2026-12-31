use super::*;

#[test]
fn literal_empty_rope_constructs_a_plan() {
    let mut types = TypeTable::new();
    let mut function = rope_function(&mut types, 0, 64);
    let input = rank2_tensor_ty(&mut types, [0, 64]);
    let table = rank3_tensor_ty(&mut types, [0, 32, 3]);
    function.params[0].ty = input;
    function.params[1].ty = table;
    function.locals[0].ty = input;
    function.locals[1].ty = table;
    function.locals[2].ty = input;
    function.return_ty = input;
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    call.return_ty = input;
    let validation = MirValidationContext::new(&types);
    let signature =
        transformer_shape_signature(&function, MirCollectionOp::TensorRope, &validation)
            .expect("literal empty rope signature");
    assert_eq!(signature.input.element_count, 0);
    assert_eq!(signature.extra_inputs[0].element_count, 0);
    assert_eq!(signature.output.element_count, 0);
    let plan = kernel_plan_for_function(&function, &signature, &validation)
        .expect("rope facts")
        .expect("rope plan");
    let CollectionKernelPlan::Rope(rope) = &plan else {
        panic!("expected rope plan")
    };
    assert_eq!(rope.rows, crate::kernel_plan::PlanDim::Literal(0));
    plan.validate().expect("empty rows are admitted");
}
