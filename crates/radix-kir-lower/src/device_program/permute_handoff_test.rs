use super::*;

#[test]
fn permute_return_before_independent_write_joins_a_host_consumer() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input = rank2_tensor_ty(&mut types, [2, 3]);
    let view = rank2_tensor_ty(&mut types, [3, 2]);
    let mut producer = device_function(
        1,
        &mut interner,
        "producer",
        &[(0, "x", input), (1, "view", view), (2, "out", input)],
        &[0, 2],
        vec![
            permute_swap_statement(&[1, 0], 0, 1, view),
            copy_statement(2, 0, input),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
        vec![],
        view,
        true,
    );
    producer.params[1].mode = MirParamMode::MutRef;
    let consumer = device_function(
        2,
        &mut interner,
        "consumer",
        &[(0, "x", view), (1, "y", view)],
        &[0],
        vec![collection_statement(
            MirCollectionOp::TensorMul,
            &[0, 0],
            1,
            view,
        )],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
        vec![],
        view,
        true,
    );
    let void = vacuum_ty(&mut types);
    let host = device_function(
        3,
        &mut interner,
        "main",
        &[
            (20, "x", input),
            (21, "out", input),
            (22, "view", view),
            (23, "result", view),
        ],
        &[],
        vec![
            host_call_into(1, &[20, 21], 22),
            host_call_into(2, &[22], 23),
        ],
        None,
        vec![],
        void,
        false,
    );
    let validated = validated(&types, vec![producer, consumer, host]);
    let (program, semantics, _) = crate::device_program::build_device_program_with_emissions(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
        &Default::default(),
        None,
    )
    .unwrap();
    program.validate_with_semantics(&semantics).unwrap();
    let permute = program
        .kernels
        .iter()
        .find(|k| matches!(k.plan, CollectionKernelPlan::Permute(_)))
        .unwrap();
    let reader = program
        .kernels
        .iter()
        .find(|k| k.function == MirFunctionId(2))
        .unwrap();
    let produced = permute
        .resources
        .iter()
        .find(|r| r.access == MirKernelResourceAccess::Write)
        .unwrap();
    let consumed = reader
        .resources
        .iter()
        .find(|r| r.access == MirKernelResourceAccess::Read)
        .unwrap();
    assert_eq!(produced.buffer.id, consumed.buffer.id);
    assert!(
        semantics
            .dependencies
            .iter()
            .any(|edge| edge.buffer == produced.buffer.id)
    );
    let independent = program
        .kernels
        .iter()
        .find(|k| {
            k.function == MirFunctionId(1) && matches!(k.plan, CollectionKernelPlan::Elementwise)
        })
        .unwrap();
    let output = independent
        .resources
        .iter()
        .find(|r| r.access == MirKernelResourceAccess::Write)
        .unwrap();
    assert_ne!(output.buffer.id, produced.buffer.id);
    assert!(
        program
            .results
            .iter()
            .any(|result| result.buffer.id == output.buffer.id)
    );
}
