use super::{lower_device_case, lower_device_case_with_templates};

fn run_space_grid(source: &str, expected_value: impl Fn(&radix_types::space::DecodedSpacePoint) -> u32) {
    run_space_grid_dims(source, [2, 3], 0, expected_value);
}

fn run_space_grid_dims(
    source: &str,
    dims: [u32; 2],
    sentinel: u32,
    expected_value: impl Fn(&radix_types::space::DecodedSpacePoint) -> u32,
) {
    let (program, types, interner, metadata) = lower_device_case(source);
    let validated = radix_mir::ValidatedMir::new(program, radix_mir::MirValidationContext::new(&types)).unwrap();
    let (device, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &validated,
        &interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(device.kernels.len(), 1);
    assert_eq!(emissions.len(), 1);
    let unit = &device.kernels[0];
    let radix_kir_lower::CollectionKernelPlan::LaneGrid { source_resource, rank, nested_workgroup, head_axes, .. } =
        &unit.plan
    else {
        panic!("{:?}", unit.plan)
    };
    assert_eq!(*source_resource, None);
    assert_eq!(
        head_axes,
        &[
            radix_kir_lower::kernel_plan::LaneGridAxis::Literal(dims[0]),
            radix_kir_lower::kernel_plan::LaneGridAxis::Literal(dims[1])
        ]
    );
    let (recoverable, checked_slots) =
        radix_kir_lower::profile::fault_slots(unit, &emissions[0], validated.validation());
    let kernel = radix_kir_lower::lane::LaneKernel {
        name: &unit.entry,
        function: &emissions[0].function,
        signature: &emissions[0].signature,
        context: validated.validation(),
        domain: None,
        rank: *rank,
        nested_workgroup: *nested_workgroup,
        functions: &validated.program().functions,
        recoverable: &recoverable,
        checked_slots: &checked_slots,
    };
    for target in [radix_kir::Target::metal(), radix_kir::Target::nvptx_sm80()] {
        let target_kir = radix_kir_lower::lane::lower_lane_head_kernel(
            &kernel,
            None,
            &target,
            radix_kir::KernelTier::Default,
            radix_kir::Determinism::Bounded,
            1,
            head_axes,
        )
        .unwrap();
        let report = radix_kir::capability::report(&target_kir, &target);
        assert!(report.is_supported(), "{report:?}");
        radix_kir::validate(&target_kir, &target).unwrap();
        if target == radix_kir::Target::metal() {
            use radix_kir::printer::Printer;
            let printed = faber_emit_metal::kir::MetalPrinter
                .print(&target_kir, &target)
                .unwrap();
            let text = printed.artifact.text().expect("Metal source");
            println!("virtual space Metal:\n{text}");
        }
        assert_eq!(
            radix_kir::dump::dump(&target_kir)
                .matches("param buffer")
                .count(),
            1
        );
    }
    let kir = radix_kir_lower::lane::lower_lane_head_kernel(
        &kernel,
        None,
        &radix_kir::Target::cranelift(),
        radix_kir::KernelTier::Default,
        radix_kir::Determinism::Bounded,
        1,
        head_axes,
    )
    .unwrap();
    let text = radix_kir::dump::dump(&kir);
    assert!(text.contains("param buffer b0: u32 read_write"), "{text}");
    assert_eq!(text.matches("param buffer").count(), 1, "{text}");
    let stage = radix_kir_clif::kir::compile_lane_stage(&kir, &radix_kir::Target::cranelift(), 0).unwrap();
    use radix_kir::printer::BindingSource;
    use radix_kir::{Access, BoundParam};
    use radix_kir_clif::abi::PackedArgRepr;
    let count = (dims[0] * dims[1]) as usize;
    let mut output: Vec<u8> = (0..count).flat_map(|_| sentinel.to_le_bytes()).collect();
    let mut fault = [0_u8; 32];
    let rows: Vec<_> = stage
        .stage
        .bindings
        .iter()
        .map(|binding| match &binding.source {
            BindingSource::Param(BoundParam::Buffer { access: Access::ReadWrite, .. }) => {
                PackedArgRepr { read: output.as_ptr(), scratch: output.as_mut_ptr(), len: output.len(), element: 4 }
            }
            BindingSource::FaultRecord => {
                PackedArgRepr { read: fault.as_ptr(), scratch: fault.as_mut_ptr(), len: fault.len(), element: 1 }
            }
            other => panic!("unexpected binding {other:?}"),
        })
        .collect();
    assert!(rows.len() == 1 || rows.len() == 2);
    let mut status = [u32::MAX; 4];
    // SAFETY: the sole binding is the live read/write output buffer.
    unsafe { (stage.entry())(0, (count + 3) as u64, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
    assert_eq!(status[0], radix_kir_clif::abi::STATUS_OK, "{status:?}");
    assert_eq!(fault, [0; 32], "excluded lanes must not fault");
    let actual: Vec<u32> = output
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    if source.contains("space Patch<size Side>") {
        assert_eq!(actual, [4, 12, 16, 16, 99, 64, 64, 192, 256]);
    }
