use super::lower_device_case;

#[test]
fn widened_fragment_argument_lowers_to_metal_kir() {
    let (program, types, interner, metadata) = lower_device_case(include_str!(
        "../../../../corpus/behavior/kernel-launch/widen-fragment-argument/main.fab"
    ));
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
    let emission = &emissions[0];
    let context = radix_mir::MirValidationContext::new(&types);
    let lane = radix_kir_lower::lane::LaneKernel {
        name: "widen",
        function: &emission.function,
        signature: &emission.signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = radix_kir::Target::metal();
    let kir = radix_kir_lower::lane::lower_lane_kernel(
        &lane,
        &target,
        radix_mir::device::KernelTier::Default,
        radix_kir::Determinism::Bounded,
    )
    .expect("widened call lowers");
    let report = radix_kir::capability::report(&kir, &target);
    assert!(report.is_supported(), "{report:?}");
    radix_kir::validate(&kir, &target).expect("Metal KIR validates");
}

#[test]
fn bounded_color_shift_needs_no_wide_carrier_on_metal() {
    let (program, types, interner, metadata) = lower_device_case(include_str!(
        "../../../../corpus/behavior/kernel-launch/bounded-shift-color/main.fab"
    ));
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
    let emission = &emissions[0];
    let context = radix_mir::MirValidationContext::new(&types);
    let lane = radix_kir_lower::lane::LaneKernel {
        name: "color",
        function: &emission.function,
        signature: &emission.signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = radix_kir::Target::metal();
    let kir = radix_kir_lower::lane::lower_lane_kernel(
        &lane,
        &target,
        radix_mir::device::KernelTier::Default,
        radix_kir::Determinism::Bounded,
    )
    .unwrap();
    let report = radix_kir::capability::report(&kir, &target);
    assert!(report.is_supported(), "{report:?}");
    radix_kir::validate(&kir, &target).expect("Metal KIR validates");
}
