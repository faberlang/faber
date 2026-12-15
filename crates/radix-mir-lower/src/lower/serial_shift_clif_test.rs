use super::lower_device_case;

#[test]
fn serial_shift_runs_through_cpu_kir() {
    let case =
        include_str!("../../../../corpus/behavior/k8-filum-independence/serial-same-row-shift-runs-per-lane/main.fab");
    // The lowering helper has no imported console registry; remove only the host output call.
    let output = r#"console.out ⇇ "§\n"(scratch[[i, j]])"#;
    assert!(case.contains(output));
    let case = case.replace(output, "let f32 value ← scratch[[i, j]]");
    let (program, types, interner, metadata) = lower_device_case(&case);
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
    let unit = &device.kernels[0];
    let radix_kir_lower::CollectionKernelPlan::LaneGrid { source_resource, rank, nested_workgroup, .. } = &unit.plan
    else {
        panic!("{:?}", unit.plan)
    };
    let lane = radix_kir_lower::lane::LaneKernel {
        name: &unit.entry,
        function: &emissions[0].function,
        signature: &emissions[0].signature,
        context: validated.validation(),
        domain: *source_resource,
        rank: *rank,
        nested_workgroup: *nested_workgroup,
        functions: &validated.program().functions,
        recoverable: &[],
        checked_slots: &[],
    };
    let kir = radix_kir_lower::lane::lower_lane_kernel(
        &lane,
        &radix_kir::Target::cranelift(),
        radix_kir::KernelTier::Default,
        radix_kir::Determinism::Bounded,
    )
    .unwrap();
    use radix_kir::printer::BindingSource;
    use radix_kir::{Access, BoundParam};
    use radix_kir_clif::abi::PackedArgRepr;
    let input: Vec<u8> = [1.0_f32, 2.0, 3.0]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let snapshot = vec![0_u8; 48];
    let mut scratch = snapshot.clone();
    let mut fault = [0_u8; 16];
    let stage = radix_kir_clif::kir::compile_lane_stage(&kir, &radix_kir::Target::cranelift(), 0).unwrap();
    let rows: Vec<_> = stage
        .stage
        .bindings
        .iter()
        .map(|binding| match &binding.source {
            BindingSource::Param(BoundParam::Buffer { access: Access::Read, .. }) => {
                PackedArgRepr { read: input.as_ptr(), scratch: std::ptr::null_mut(), len: input.len(), element: 0 }
            }
            BindingSource::Param(BoundParam::Buffer { .. }) => {
                PackedArgRepr { read: snapshot.as_ptr(), scratch: scratch.as_mut_ptr(), len: scratch.len(), element: 4 }
            }
            BindingSource::FaultRecord => {
                PackedArgRepr { read: fault.as_ptr(), scratch: fault.as_mut_ptr(), len: fault.len(), element: 4 }
            }
            other => panic!("unexpected binding {other:?}"),
        })
        .collect();
    let mut status = [u32::MAX; 4];
    // SAFETY: each binding has valid, live views of the declared lengths.
    unsafe { (stage.entry())(0, 3, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
    assert_eq!(status[0], radix_kir_clif::abi::STATUS_OK, "{status:?}");
    let result: Vec<f32> = scratch
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect();
    assert_eq!(result, [1., 2., 3., 4., 2., 4., 6., 8., 3., 6., 9., 12.]);
}
