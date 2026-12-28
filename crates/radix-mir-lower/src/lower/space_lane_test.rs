use super::{lower_device_case, lower_device_case_with_templates};

fn run_space_grid(source: &str, expected_value: impl Fn(&radix_types::space::DecodedSpacePoint) -> u32) {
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
            radix_kir_lower::kernel_plan::LaneGridAxis::Literal(2),
            radix_kir_lower::kernel_plan::LaneGridAxis::Literal(3)
        ]
    );
    let kernel = radix_kir_lower::lane::LaneKernel {
        name: &unit.entry,
        function: &emissions[0].function,
        signature: &emissions[0].signature,
        context: validated.validation(),
        domain: None,
        rank: *rank,
        nested_workgroup: *nested_workgroup,
        functions: &validated.program().functions,
        recoverable: &[],
        checked_slots: &[],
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
    let mut output = vec![0_u8; 6 * 4];
    let rows: Vec<_> = stage
        .stage
        .bindings
        .iter()
        .map(|binding| match &binding.source {
            BindingSource::Param(BoundParam::Buffer { access: Access::ReadWrite, .. }) => {
                PackedArgRepr { read: output.as_ptr(), scratch: output.as_mut_ptr(), len: output.len(), element: 4 }
            }
            other => panic!("unexpected binding {other:?}"),
        })
        .collect();
    assert_eq!(rows.len(), 1);
    let mut status = [u32::MAX; 4];
    // SAFETY: the sole binding is the live read/write output buffer.
    unsafe { (stage.entry())(0, 6, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
    assert_eq!(status[0], radix_kir_clif::abi::STATUS_OK, "{status:?}");
    let actual: Vec<u32> = output
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    let domain = (0..types.type_count())
        .filter_map(|index| {
            let id = radix_types::TypeId(u32::try_from(index).ok()?);
            let radix_types::Type::Space(def) = types.get(id) else {
                return None;
            };
            types.space_domain(*def)
        })
        .find(|domain| domain.axes.len() == 2 && radix_types::space::SpaceCoordinateCodec::new(domain, &types).is_ok())
        .unwrap();
    let oracle = radix_types::space::SpaceCoordinateCodec::new(domain, &types).unwrap();
    let expected: Vec<u32> = (0..6)
        .map(|position| {
            let point = oracle
                .decode_position(radix_types::space::DensePosition(position))
                .unwrap();
            expected_value(&point)
        })
        .collect();
    assert_eq!(actual, expected);
}

#[test]
fn output_only_space_grid_lowers_to_device_plan() {
    let source = r#"+++ faber
space Pixels {
    axis u32 row ∈ 0 ‥ 2
    axis u32 col ∈ 0 ‥ 3
}
@ public
kernel pixels(mut tensor<u32, [2, 3]> out) → void {
    for from Pixels at [i, j] thread lane let [row, col] {
        out[[i, j]] ← row
    }
}
"#;
    run_space_grid(source, |point| {
        let radix_types::space::SpaceAxisValue::Int(row) = point.coordinates[0] else {
            panic!("integer coordinate")
        };
        u32::try_from(row).unwrap()
    });
}

#[test]
fn nonconsecutive_space_values_match_host_oracle() {
    let source = r#"+++ faber
space Pixels {
    axis u32 row ∈ [2, 4]
    axis u32 col ∈ [1, 3, 4]
}
@ public
kernel pixels(mut tensor<u32, [2, 3]> out) → void {
    for from Pixels at [i, j] thread lane let [row, col] {
        out[[i, j]] ← row * 10 + col
    }
}
"#;
    run_space_grid(source, |point| {
        let [
            radix_types::space::SpaceAxisValue::Int(row),
            radix_types::space::SpaceAxisValue::Int(col),
        ] = point.coordinates.as_slice()
        else {
            panic!("integer coordinates")
        };
        u32::try_from(row * 10 + col).unwrap()
    });
}

#[test]
fn empty_virtual_space_has_no_user_work() {
    let source = r#"+++ faber
space Empty {
    axis u32 row ∈ 0 ‥ 0
    axis u32 col ∈ 0 ‥ 3
}
@ public
kernel pixels(mut tensor<u32, [2, 3]> out) → void {
    for from Empty at [i, j] thread lane let [row, col] {
        out[[i, j]] ← row
    }
}
"#;
    let (program, types, interner, metadata) = lower_device_case(source);
    let validated = radix_mir::ValidatedMir::new(program, radix_mir::MirValidationContext::new(&types)).unwrap();
    let (device, _, _) = radix_kir_lower::device_program::build_device_program_with_emissions(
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
    let radix_kir_lower::CollectionKernelPlan::LaneGrid { source_resource, head_axes, .. } = &unit.plan else {
        panic!("{:?}", unit.plan)
    };
    assert_eq!(*source_resource, None);
    assert_eq!(
        head_axes,
        &[
            radix_kir_lower::kernel_plan::LaneGridAxis::Literal(0),
            radix_kir_lower::kernel_plan::LaneGridAxis::Literal(3)
        ]
    );
    assert_eq!(unit.launch.dispatch_size.x, 0);
}

#[test]
fn symbolic_range_head_uses_output_shape_as_witness_without_source() {
    let source = r#"+++ faber
@ public
kernel pixels<size N>(mut tensor<i32, [N, 3]> out) → void {
    for exclusive N, exclusive 3 at [i, j] thread lane let row, col {
        out[[i, j]] ← row
    }
}
"#;
    let (_, types, interner, metadata, templates) = lower_device_case_with_templates(source);
    let program = radix_mir::MirProgram { functions: templates };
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
    let radix_kir_lower::CollectionKernelPlan::LaneGrid { source_resource, rank, nested_workgroup, head_axes, .. } =
        &unit.plan
    else {
        panic!("{:?}", unit.plan)
    };
    assert_eq!(*source_resource, None);
    assert_eq!(
        head_axes,
        &[
            radix_kir_lower::kernel_plan::LaneGridAxis::Tensor { resource: 0, axis: 0, inclusive: false },
            radix_kir_lower::kernel_plan::LaneGridAxis::Literal(3)
        ]
    );
    let kernel = radix_kir_lower::lane::LaneKernel {
        name: &unit.entry,
        function: &emissions[0].function,
        signature: &emissions[0].signature,
        context: validated.validation(),
        domain: None,
        rank: *rank,
        nested_workgroup: *nested_workgroup,
        functions: &validated.program().functions,
        recoverable: &[],
        checked_slots: &[],
    };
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
    assert_eq!(text.matches("param buffer").count(), 1, "{text}");
    assert!(text.contains("extent"), "{text}");
    let stage = radix_kir_clif::kir::compile_lane_stage(&kir, &radix_kir::Target::cranelift(), 0).unwrap();
    use radix_kir::printer::BindingSource;
    use radix_kir::{Access, BoundParam, ConstantValue};
    use radix_kir_clif::abi::PackedArgRepr;
    for n in [0_u32, 2, 4] {
        let geometry =
            radix_kir_lower::device_program::launch_geometry::launch_stages_for_call(unit, &[vec![u64::from(n), 3]])
                .unwrap();
        if n == 0 {
            assert!(matches!(
                geometry,
                radix_kir_lower::device_program::launch_geometry::LaunchStages::Empty
            ));
            continue;
        }
        let mut output = vec![0_u8; n as usize * 3 * 4];
        let mut constants = stage
            .stage
            .bindings
            .iter()
            .find_map(|binding| match &binding.source {
                BindingSource::Constants(block) => Some(
                    block
                        .pack(|value| match value {
                            ConstantValue::Extent { buffer, axis } if buffer == "b0" => {
                                Ok::<_, String>((if *axis == 0 { n } else { 3_u32 }).to_le_bytes().to_vec())
                            }
                            other => panic!("unexpected constant {other:?}"),
                        })
                        .unwrap(),
                ),
                _ => None,
            })
            .unwrap();
        let rows: Vec<_> = stage
            .stage
            .bindings
            .iter()
            .map(|binding| match &binding.source {
                BindingSource::Param(BoundParam::Buffer { access: Access::ReadWrite, .. }) => {
                    PackedArgRepr { read: output.as_ptr(), scratch: output.as_mut_ptr(), len: output.len(), element: 4 }
                }
                BindingSource::Constants(_) => PackedArgRepr {
                    read: constants.as_ptr(),
                    scratch: constants.as_mut_ptr(),
                    len: constants.len(),
                    element: 0,
                },
                other => panic!("unexpected binding {other:?}"),
            })
            .collect();
        let mut status = [u32::MAX; 4];
        // SAFETY: the output and constant bindings remain live during this synchronous call.
        unsafe { (stage.entry())(0, u64::from(n) * 3, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
        assert_eq!(status[0], radix_kir_clif::abi::STATUS_OK, "{status:?}");
        let actual: Vec<i32> = output
            .chunks_exact(4)
            .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        let expected: Vec<i32> = (0..n).flat_map(|row| [row as i32; 3]).collect();
        assert_eq!(actual, expected);
    }
}

#[test]
fn explicitly_specialized_space_alias_matches_host_oracle() {
    let source = r#"+++ faber
space Pixels<size Side> {
    axis u32 row ∈ 0 ‥ Side
    axis u32 col ∈ 0 ‥ 3
}
space Screen = Pixels<size 2>
@ public
kernel pixels(mut tensor<u32, [2, 3]> out) → void {
    for from Screen at [i, j] thread lane let [row, col] {
        out[[i, j]] ← row
    }
}
"#;
    run_space_grid(source, |point| {
        let radix_types::space::SpaceAxisValue::Int(row) = point.coordinates[0] else {
            panic!("integer coordinate")
        };
        u32::try_from(row).unwrap()
    });
}

#[test]
fn targeted_continue_skips_only_the_selected_space_lane() {
    let source = r#"+++ faber
space Pixels {
    axis u32 row ∈ 0 ‥ 2
    axis u32 col ∈ 0 ‥ 3
}
@ public
kernel pixels(mut tensor<u32, [2, 3]> out) → void {
    for from Pixels at [i, j] thread lane let [row, col] {
        if i ≡ 1 and j ≡ 1 { continue at [i, j] }
        out[[i, j]] ← row
    }
}
"#;
    run_space_grid(source, |point| {
        if point.axis_indices == [1, 1] {
            0
        } else {
            let radix_types::space::SpaceAxisValue::Int(row) = point.coordinates[0] else {
                panic!("integer coordinate")
            };
            u32::try_from(row).unwrap()
        }
    });
}
