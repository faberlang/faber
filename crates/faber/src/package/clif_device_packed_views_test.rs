use super::*;

#[test]
fn packed_tensor_invoked_shared_views() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let span = Span::default();
    let case = case_types(&mut types, 6, false, &[3, 4]);
    let reshape_ty = tensor_type(&mut types, case.element, &[1, 3, 4]);
    let slice_ty = tensor_type(&mut types, case.element, &[2, 4]);
    let mut b = EntryBuilder {
        locals: (0..2)
            .map(|id| MirLocal {
                id: MirLocalId(id),
                name: None,
                ty: case.tensor_ty,
                mutable: false,
                span,
            })
            .collect(),
        statements: Vec::new(),
        values: 0,
        next_local: 2,
        all: None,
    };
    construct_packed_tensor(
        &mut b,
        &case,
        &[3, 4],
        &[],
        MirLocalId(0),
        MirLocalId(1),
        span,
    );
    let shape = b.constant_list(&[1, 3, 4], case.int_list_ty, span);
    let reshaped = b.fresh_local(reshape_ty, span);
    b.runtime_call(
        Some(reshaped),
        MirIntrinsic::Collection(MirCollectionOp::TensorReshape),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
            MirOperand::Place(MirPlace::local(shape)),
        ],
        reshape_ty,
        span,
    );
    let sliced = b.fresh_local(slice_ty, span);
    b.runtime_call(
        Some(sliced),
        MirIntrinsic::Collection(MirCollectionOp::TensorSlice),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::Int(3)),
        ],
        slice_ty,
        span,
    );
    for (tensor, coords, value) in [
        (MirLocalId(1), vec![1, 0], 21),
        (reshaped, vec![0, 1, 3], 22),
        (sliced, vec![1, 2], 23),
    ] {
        let index = b.constant_list(&coords, case.int_list_ty, span);
        b.runtime_call(
            None,
            MirIntrinsic::Collection(MirCollectionOp::TensorSet),
            vec![
                MirOperand::Place(MirPlace::local(tensor)),
                MirOperand::Place(MirPlace::local(index)),
                MirOperand::Constant(MirConstant::Int(value)),
            ],
            case.vacuum,
            span,
        );
    }
    for (tensor, coords, expected) in [
        (reshaped, vec![0, 1, 0], 21),
        (sliced, vec![0, 0], 21),
        (MirLocalId(1), vec![1, 3], 22),
        (sliced, vec![0, 3], 22),
        (MirLocalId(1), vec![2, 2], 23),
        (reshaped, vec![0, 2, 2], 23),
    ] {
        let index = b.constant_list(&coords, case.int_list_ty, span);
        let read = b.fresh_local(case.element_ty, span);
        b.runtime_call(
            Some(read),
            MirIntrinsic::Collection(MirCollectionOp::TensorGet),
            vec![
                MirOperand::Place(MirPlace::local(tensor)),
                MirOperand::Place(MirPlace::local(index)),
            ],
            case.element_ty,
            span,
        );
        b.equal(
            MirOperand::Place(MirPlace::local(read)),
            expected,
            case.boolean,
            span,
        );
    }
    let program = b.finish(case.number, span);
    let validated = arm_packed_words_image(program, &mut types, &interner);
    let status = unsafe { faber_rt_clif::run_program(Vec::new(), packed_bytes_entry) };
    ARMED_IMAGE.with(|armed| armed.borrow_mut().take());
    let mut host = BufferHost::default();
    let outcome = run_entry_with_stats(&validated, &mut host).expect("interpreter entry");
    assert!(outcome.result.is_ok(), "{:?}", outcome.result);
    assert_eq!(outcome.return_value, Some(Value::Int(0)));
    assert_eq!(status, 0);
}
