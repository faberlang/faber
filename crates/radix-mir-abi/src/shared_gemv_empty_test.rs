use super::*;

#[test]
fn literal_empty_shared_gemv_has_an_empty_signature() {
    let mut types = TypeTable::new();
    let mut function = host_owned_shared_gemv_function(&mut types);
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let zero = types.intern_index(IndexExpr::Literal(0));
    let width = types.intern_index(IndexExpr::Literal(16));
    let output_shape = types.intern_index(IndexExpr::Tuple(vec![zero]));
    let weight_shape = types.intern_index(IndexExpr::Tuple(vec![zero, width]));
    let output = MirType::semantic(types.intern(Type::Tensor(element, output_shape)));
    let weight = MirType::semantic(types.intern(Type::Tensor(element, weight_shape)));
    for index in [0, 4] {
        function.params[index].ty = output;
        function.locals[index].ty = output;
    }
    for index in [1, 2] {
        function.params[index].ty = weight;
        function.locals[index].ty = weight;
    }
    for statement in &mut function.blocks[0].statements {
        match &mut statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => call.return_ty = output,
            MirStatementKind::Assign { value, .. } => value.ty = output,
            _ => unreachable!(),
        }
    }
    let validation = MirValidationContext::new(&types);
    let plan = shared_input_gemv_plan(&function, &validation, true)
        .expect("empty products are recognized");
    assert_eq!(plan.tiles(), Some(0));
    let signature = MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
        &function,
        &validation,
        &Interner::new(),
    )
    .expect("empty ABI is admitted");
    assert_eq!(signature.dispatch_size.y, 0);
    assert_eq!(
        signature
            .resources()
            .filter(|resource| resource.element_count == 0)
            .count(),
        4
    );
    let mut mixed = plan.clone();
    mixed.products[0].rows = 1;
    assert!(!mixed.is_valid());
    let mut empty_k = plan;
    empty_k.width = 0;
    assert!(!empty_k.is_valid());
}
