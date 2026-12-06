use super::*;

#[test]
fn shifted_tensor_splits_eight_local_output_slabs() {
    for policy in [
        radix_mir::MirBuiltinEdgePolicy::Clamp,
        radix_mir::MirBuiltinEdgePolicy::Wrap,
    ] {
        for (shape, rows, cols, offset) in [
            (ShiftFixtureShape::Static(&[9, 7]), 9usize, 7usize, [1, -1]),
            (ShiftFixtureShape::Static(&[8, 8]), 8usize, 8usize, [-9, 9]),
            (ShiftFixtureShape::Runtime(2), 9usize, 7usize, [1, -1]),
            (ShiftFixtureShape::Runtime(2), 8usize, 8usize, [-9, 9]),
        ] {
            let (function, signature, types) =
                whole_tensor_shift_diff_fixture(shape, policy, &offset, None);
            let context = MirValidationContext::new(&types);
            let kernel = LaneKernel {
                name: "shift_span",
                function: &function,
                signature: &signature,
                context: &context,
                domain: 0,
                rank: 2,
                nested_workgroup: None,
                functions: &[],
                recoverable: &[],
                checked_slots: &[],
            };
            let target = Target::metal();
            let program = lower_spanned_tensor_kernel_with_provenance(
                &kernel,
                None,
                &CollectionKernelPlan::Elementwise,
                &target,
                KernelTier::Relaxed,
                Determinism::Bounded,
            )
            .unwrap()
            .program;
            assert!(
                matches!(program.stages[0].span, StageSpan::SplitLanes { .. }),
                "{:?}",
                program.stages[0].span
            );
            MetalPrinter.print(&program, &target).unwrap();
            let nvptx = Target::nvptx_sm80();
            let nvptx_program = lower_spanned_tensor_kernel_with_provenance(
                &kernel,
                None,
                &CollectionKernelPlan::Elementwise,
                &nvptx,
                KernelTier::Relaxed,
                Determinism::Bounded,
            )
            .unwrap()
            .program;
            assert!(matches!(
                nvptx_program.stages[0].span,
                StageSpan::SplitLanes { .. }
            ));
            radix_kir_ptx::PtxPrinter
                .print(&nvptx_program, &nvptx)
                .unwrap();
            let input: Vec<f32> = (0..rows * cols).map(|i| i as f32).collect();
            for part in 0..8u32 {
                let first = part * 2;
                let end = first + 2;
                let start_cell = first as usize * 4;
                let end_cell = (end as usize * 4).min(rows * cols);
                let mut memory = Memory::new()
                    .with_buffer("b0", Buffer::from_f32(&input))
                    .with_buffer("b1", Buffer::zeroed(ScalarType::F32, end_cell - start_cell))
                    .with_range(super::super::super::LANE_WINDOW, first, end)
                    .with_slab_origin("b1", u64::from(first) * 4, 0);
                if matches!(shape, ShiftFixtureShape::Runtime(_)) {
                    for buffer in ["b0", "b1"] {
                        memory = memory.with_extent(buffer, 0, rows as u64).with_extent(
                            buffer,
                            1,
                            cols as u64,
                        );
                    }
                }
                let execution = run(&program, &mut memory).unwrap();
                assert_eq!(execution.fault, None);
                let expected: Vec<f32> = (start_cell..end_cell)
                    .map(|i| {
                        let row = shifted_coord(i / cols, rows, offset[0], policy);
                        let col = shifted_coord(i % cols, cols, offset[1], policy);
                        input[row * cols + col]
                    })
                    .collect();
                assert_eq!(
                    memory.buffer("b1").unwrap().f32s(),
                    expected,
                    "partition {part}"
                );
            }
        }
    }
}

#[test]
fn shifted_tensor_reading_its_output_keeps_first_fallback() {
    let (mut function, signature, types) = whole_tensor_shift_diff_fixture(
        ShiftFixtureShape::Static(&[8, 8]),
        radix_mir::MirBuiltinEdgePolicy::Clamp,
        &[1, 0],
        None,
    );
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[1].kind
    else {
        panic!()
    };
    call.args[0] = MirOperand::Place(MirPlace::local(MirLocalId(1)));
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "in_place",
        function: &function,
        signature: &signature,
        context: &context,
        domain: 0,
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let program = lower_spanned_tensor_kernel_with_provenance(
        &kernel,
        None,
        &CollectionKernelPlan::Elementwise,
        &Target::metal(),
        KernelTier::Relaxed,
        Determinism::Bounded,
    )
    .unwrap()
    .program;
    assert!(matches!(program.stages[0].span, StageSpan::First { .. }));
}

#[test]
fn runtime_empty_shift_exits_before_coordinate_arithmetic() {
    let (function, signature, types) = whole_tensor_shift_diff_fixture(
        ShiftFixtureShape::Runtime(2),
        radix_mir::MirBuiltinEdgePolicy::Wrap,
        &[1, -1],
        None,
    );
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "empty",
        function: &function,
        signature: &signature,
        context: &context,
        domain: 0,
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let program = lower_spanned_tensor_kernel_with_provenance(
        &kernel,
        None,
        &CollectionKernelPlan::Elementwise,
        &Target::metal(),
        KernelTier::Relaxed,
        Determinism::Bounded,
    )
    .unwrap()
    .program;
    assert!(matches!(
        program.stages[0].span,
        StageSpan::SplitLanes { .. }
    ));
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 0))
        .with_range(super::super::super::LANE_WINDOW, 0, 0)
        .with_slab_origin("b1", 0, 0)
        .with_extent("b0", 0, 0)
        .with_extent("b0", 1, 3)
        .with_extent("b1", 0, 0)
        .with_extent("b1", 1, 3);
    let run = run(&program, &mut memory).unwrap();
    assert_eq!(run.fault, None);
}
