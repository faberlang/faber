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
    let stencil = source.contains("tensor<u32, [4, 5]> input");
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
            if stencil { 2 } else { 1 }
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
    assert!(
        text.contains(if stencil {
            "param buffer b1: u32 read_write"
        } else {
            "param buffer b0: u32 read_write"
        }),
        "{text}"
    );
    assert_eq!(text.matches("param buffer").count(), if stencil { 2 } else { 1 }, "{text}");
    let stage = radix_kir_clif::kir::compile_lane_stage(&kir, &radix_kir::Target::cranelift(), 0).unwrap();
    use radix_kir::printer::BindingSource;
    use radix_kir::{Access, BoundParam};
    use radix_kir_clif::abi::PackedArgRepr;
    let count = (dims[0] * dims[1]) as usize;
    let mut output: Vec<u8> = (0..count).flat_map(|_| sentinel.to_le_bytes()).collect();
    let input: Vec<u8> = (0_u32..20).flat_map(u32::to_le_bytes).collect();
    let mut fault = [0_u8; 32];
    let rows: Vec<_> = stage
        .stage
        .bindings
        .iter()
        .map(|binding| match &binding.source {
            BindingSource::Param(BoundParam::Buffer { access: Access::ReadWrite, .. }) => {
                PackedArgRepr { read: output.as_ptr(), scratch: output.as_mut_ptr(), len: output.len(), element: 4 }
            }
            BindingSource::Param(BoundParam::Buffer { access: Access::Read, .. }) if stencil => {
                PackedArgRepr { read: input.as_ptr(), scratch: std::ptr::null_mut(), len: input.len(), element: 4 }
            }
            BindingSource::FaultRecord => {
                PackedArgRepr { read: fault.as_ptr(), scratch: fault.as_mut_ptr(), len: fault.len(), element: 1 }
            }
            other => panic!("unexpected binding {other:?}"),
        })
        .collect();
    assert!(rows.len() == if stencil { 2 } else { 1 } || rows.len() == if stencil { 3 } else { 2 });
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
    let domain = (0..types.type_count())
        .filter_map(|index| {
            let id = radix_types::TypeId(u32::try_from(index).ok()?);
            let radix_types::Type::Space(def) = types.get(id) else {
                return None;
            };
            types.space_domain(*def)
        })
        .find(|domain| {
            domain.axes.len() == 2
                && radix_types::space::SpaceCoordinateCodec::new(domain, &types).is_ok_and(|codec| {
                    codec
                        .decode_position(radix_types::space::DensePosition(0))
                        .is_ok()
                })
        })
        .unwrap();
    let oracle = radix_types::space::SpaceCoordinateCodec::new(domain, &types).unwrap();
    let expected: Vec<u32> = (0..count)
        .map(|position| {
            let point = oracle
                .decode_position(radix_types::space::DensePosition(position as u128))
                .unwrap();
            if point.is_member {
                expected_value(&point)
            } else {
                sentinel
            }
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
fn inner_space_serially_accumulates_per_lane() {
    let source = r#"+++ faber
space Pixels {
    axis u32 row ∈ 0 ‥ 2
    axis u32 col ∈ 0 ‥ 3
}

space Offsets {
    axis u32 dy ∈ [0, 1, 2]
    axis u32 dx ∈ [0, 1, 2]
    without dy ≡ 1 and dx ≡ 1
}
@ public
kernel pixels(tensor<u32, [4, 5]> input, mut tensor<u32, [2, 3]> out) → void {
    for from Pixels at [i, j] thread lane let pixel {
        mut u32 sum ← pixel.row * 10 + pixel.col
        for from Offsets let [dy, dx] {
            sum ← sum * 2 + input[[pixel.row + dy, pixel.col + dx]]
        }
        out[[i, j]] ← sum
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
        let mut sum = u32::try_from(row * 10 + col).unwrap();
        for dy in [0, 1, 2] {
            for dx in [0, 1, 2] {
                if dy != 1 || dx != 1 {
                    sum = sum * 2 + u32::try_from((row + dy) * 5 + col + dx).unwrap();
                }
            }
        }
        sum
    });
}

#[test]
fn inner_space_rejects_cross_lane_writes() {
    let source = r#"space Pixels {
    axis u32 row ∈ 0 ‥ 2
    axis u32 col ∈ 0 ‥ 3
}
space Offsets { axis u32 offset ∈ [1, 2, 4] }
@ public
kernel pixels(mut tensor<u32, [2, 3]> out) → void {
    for from Pixels at [i, j] thread lane let [row, col] {
        for from Offsets let [offset] { out[[0, 0]] ← offset }
    }
}
"#;
    let pack =
        radix_semantic::locale::LocalePack::from_toml_path(radix_semantic::locale::workspace_locale_pack_path("en"))
            .unwrap();
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let mut config = radix_semantic::PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(pack);
    let result = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)),
        "{:?}",
        result.diagnostics
    );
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
fn inner_space_reuses_size_generic_lane_workspace() {
    let source = r#"+++ faber
space Offsets { axis i32 offset ∈ [1, 2, 4] }
@ public
kernel pixels<size N>(mut tensor<i32, [N, 3]> out) → void {
    for exclusive N, exclusive 3 at [i, j] thread lane let row, col {
        out[[i, j]] ← 0
        for from Offsets let [offset] {
            out[[i, j]] ← out[[i, j]] + offset
        }
    }
}
main {
    mut tensor<i32, [2, 3]> small ← ti32[2, 3] {}
    mut tensor<i32, [4, 3]> large ← ti32[4, 3] {}
    pixels(mut small)
    pixels(mut large)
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
    let metal_target = radix_kir::Target::metal();
    let metal_kir = radix_kir_lower::lane::lower_lane_head_kernel(
        &kernel,
        None,
        &metal_target,
        radix_kir::KernelTier::Default,
        radix_kir::Determinism::Bounded,
        1,
        head_axes,
    )
    .unwrap();
    radix_kir::validate(&metal_kir, &metal_target).unwrap();
    use radix_kir::printer::Printer as _;
    let metal = faber_emit_metal::kir::MetalPrinter
        .print(&metal_kir, &metal_target)
        .unwrap();
    let metal_text = metal.artifact.text().unwrap();
    println!("inner workspace Metal:\n{metal_text}");
    assert_eq!(metal_text.matches("kernel void ").count(), 1);
    assert!(metal_text.contains("while (true)"));
    assert!(metal_text.contains("b_b0["));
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
        let mut fault = [0_u8; 32];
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
                BindingSource::FaultRecord => {
                    PackedArgRepr { read: fault.as_ptr(), scratch: fault.as_mut_ptr(), len: fault.len(), element: 1 }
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
        assert_eq!(fault, [0; 32]);
        let actual: Vec<i32> = output
            .chunks_exact(4)
            .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        let expected: Vec<i32> = vec![7; n as usize * 3];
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

#[test]
fn constrained_space_lane_masks_excluded_before_fault_and_write() {
    let source = r#"+++ faber
space Patches {
    axis u32 edge ∈ [2, 4, 8]
    axis u32 channels ∈ [1, 3, 4]
    without edge ≡ 4 and channels ≡ 3
}
@ public
kernel pixels(mut tensor<u32, [3, 3]> out) → void {
    for from Patches at [i, j] thread lane let [edge, channels] {
        assert edge ≢ 4 or channels ≢ 3 panic "excluded"
        out[[i, j]] ← edge * edge * channels
    }
}
"#;
    run_space_grid_dims(source, [3, 3], 99, |point| {
        let [
            radix_types::space::SpaceAxisValue::Int(edge),
            radix_types::space::SpaceAxisValue::Int(channels),
        ] = point.coordinates.as_slice()
        else {
            panic!("coordinates")
        };
        u32::try_from(edge * edge * channels).unwrap()
    });
}

#[test]
fn size_space_lane_matches_nine_cell_oracle() {
    let source = r#"+++ faber
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]
    with Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 3
}
space Patches = Patch<size 16>
@ public
kernel pixels(mut tensor<u32, [3, 3]> out) → void {
    for from Patches at [i, j] thread lane let [edge, channels] {
        out[[i, j]] ← edge * edge * channels
    }
}
"#;
    run_space_grid_dims(source, [3, 3], 99, |point| {
        let [
            radix_types::space::SpaceAxisValue::Int(edge),
            radix_types::space::SpaceAxisValue::Int(channels),
        ] = point.coordinates.as_slice()
        else {
            panic!("coordinates")
        };
        u32::try_from(edge * edge * channels).unwrap()
    });
}

#[test]
fn point_space_lane_reads_typed_axis_values() {
    let source = r#"+++ faber
space Patches {
    axis u32 edge ∈ [2, 4, 8]
    axis u32 channels ∈ [1, 3, 4]
    without edge ≡ 4 and channels ≡ 3
}
@ public
kernel pixels(mut tensor<u32, [3, 3]> out) → void {
    for from Patches at [i, j] thread lane let p {
        out[[i, j]] ← p.edge * p.edge * p.channels
    }
}
"#;
    run_space_grid_dims(source, [3, 3], 99, |point| {
        let [
            radix_types::space::SpaceAxisValue::Int(edge),
            radix_types::space::SpaceAxisValue::Int(channels),
        ] = point.coordinates.as_slice()
        else {
            panic!("coordinates")
        };
        u32::try_from(edge * edge * channels).unwrap()
    });
}

#[test]
fn fully_excluded_space_lane_executes_no_user_work() {
    let source = r#"+++ faber
space Empty {
    axis u32 edge ∈ [2, 4, 8]
    axis u32 channels ∈ [1, 3, 4]
    without edge ≽ 0
}
@ public
kernel pixels(mut tensor<u32, [3, 3]> out) → void {
    for from Empty at [i, j] thread lane let [edge, channels] {
        assert false panic "excluded"
        out[[i, j]] ← edge
    }
}
"#;
    run_space_grid_dims(source, [3, 3], 99, |_| panic!("excluded lane executed"));
}

#[test]
fn point_space_lane_calls_axis_method() {
    let source = r#"+++ faber
space Patches {
    axis u32 edge ∈ [2, 4, 8]
    axis u32 channels ∈ [1, 3, 4]
    without edge ≡ 4 and channels ≡ 3
    fn selected() → u32 ∴ edge
}
@ public
kernel pixels(mut tensor<u32, [3, 3]> out) → void {
    for from Patches at [i, j] thread lane let p {
        out[[i, j]] ← p.selected()
    }
}
"#;
    run_space_grid_dims(source, [3, 3], 99, |point| {
        let radix_types::space::SpaceAxisValue::Int(edge) = point.coordinates[0] else {
            panic!("coordinate")
        };
        u32::try_from(edge).unwrap()
    });
}

#[test]
fn size_point_method_matches_nine_cell_oracle() {
    let source = r#"+++ faber
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]
    with Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 3
    fn samples() → size ∴ edge * edge * channels
}
space Patches = Patch<size 16>
@ public
kernel pixels(mut tensor<u32, [3, 3]> out) → void {
    for from Patches at [i, j] thread lane let p {
        out[[i, j]] ← p.samples()
    }
}
"#;
    run_space_grid_dims(source, [3, 3], 99, |point| {
        let [
            radix_types::space::SpaceAxisValue::Int(edge),
            radix_types::space::SpaceAxisValue::Int(channels),
        ] = point.coordinates.as_slice()
        else {
            panic!("coordinates")
        };
        u32::try_from(edge * edge * channels).unwrap()
    });
}

#[test]
fn overflowing_point_size_method_remains_refused_by_kir() {
    let source = r#"+++ faber
space Huge {
    axis size edge ∈ [4294967296]
    fn samples() → size ∴ edge * edge
}
@ public
kernel pixels(mut tensor<u64, [1]> out) → void {
    for from Huge at [i] thread lane let p {
        out[[i]] ← p.samples()
    }
}
"#;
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
    let unit = &device.kernels[0];
    let radix_kir_lower::CollectionKernelPlan::LaneGrid { source_resource, rank, nested_workgroup, head_axes, .. } =
        &unit.plan
    else {
        panic!("not a lane grid")
    };
    let kernel = radix_kir_lower::lane::LaneKernel {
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
    let result = radix_kir_lower::lane::lower_lane_head_kernel(
        &kernel,
        None,
        &radix_kir::Target::cranelift(),
        radix_kir::KernelTier::Default,
        radix_kir::Determinism::Bounded,
        1,
        head_axes,
    );
    let error = result.expect_err("overflowing arithmetic must not be narrowed");
    assert!(format!("{error:?}").contains("UnsignedBits(128)"), "{error:?}");
}

#[test]
fn point_method_proven_wide_value_keeps_u64_precision() {
    let source = r#"+++ faber
space Wide {
    axis size edge ∈ [65536, 65537]
    fn samples() → size ∴ edge * edge
}
@ public
kernel pixels(mut tensor<u64, [2]> out) → void {
    for from Wide at [i] thread lane let p {
        out[[i]] ← p.samples()
    }
}
"#;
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
    let unit = &device.kernels[0];
    let radix_kir_lower::CollectionKernelPlan::LaneGrid { source_resource, rank, nested_workgroup, head_axes, .. } =
        &unit.plan
    else {
        panic!("not a lane grid")
    };
    let kernel = radix_kir_lower::lane::LaneKernel {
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
    let metal = radix_kir::Target::metal();
    let metal_kir = radix_kir_lower::lane::lower_lane_head_kernel(
        &kernel,
        None,
        &metal,
        radix_kir::KernelTier::Default,
        radix_kir::Determinism::Bounded,
        1,
        head_axes,
    )
    .unwrap();
    use radix_kir::printer::Printer;
    let metal_source = faber_emit_metal::kir::MetalPrinter
        .print(&metal_kir, &metal)
        .unwrap();
    println!("wide point Metal:\n{}", metal_source.artifact.text().unwrap());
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
    let stage = radix_kir_clif::kir::compile_lane_stage(&kir, &radix_kir::Target::cranelift(), 0).unwrap();
    let mut output = [0_u64; 2];
    let args = [radix_kir_clif::abi::PackedArgRepr {
        read: output.as_ptr().cast(),
        scratch: output.as_mut_ptr().cast(),
        len: 16,
        element: 8,
    }];
    let mut status = [u32::MAX; 4];
    // SAFETY: the only binding is the live, writable eight-byte output.
    unsafe { (stage.entry())(0, 2, args.as_ptr(), args.len(), status.as_mut_ptr()) };
    assert_eq!(status[0], radix_kir_clif::abi::STATUS_OK);
    assert_eq!(output, [1_u64 << 32, 65537_u64 * 65537]);
}

#[test]
fn direct_specialized_concrete_space_lane_matches_oracle() {
    let source = r#"+++ faber
space Pixels<size H, size W> {
    axis size row ∈ 0 ‥ H
    axis size col ∈ 0 ‥ W
}

@ public
kernel pixels(mut tensor<u32, [2, 3]> out) → void {
    for from Pixels<size 2, size 3> at [i, j] thread lane let [row, col] {
        out[[i, j]] ← row * 10 + col
    }
}
"#;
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
            radix_kir_lower::kernel_plan::LaneGridAxis::Literal(3),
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
    let stage = radix_kir_clif::kir::compile_lane_stage(&kir, &radix_kir::Target::cranelift(), 0).unwrap();
    let mut output = [99_u32; 6];
    let args = [radix_kir_clif::abi::PackedArgRepr {
        read: output.as_ptr().cast(),
        scratch: output.as_mut_ptr().cast(),
        len: 24,
        element: 4,
    }];
    let mut status = [u32::MAX; 4];
    // SAFETY: the only binding is the live, writable output buffer.
    unsafe { (stage.entry())(0, 6, args.as_ptr(), args.len(), status.as_mut_ptr()) };
    assert_eq!(status[0], radix_kir_clif::abi::STATUS_OK);
    assert_eq!(output, [0, 1, 2, 10, 11, 12]);
}

#[test]
fn direct_specialized_concrete_patch_predicate_matches_oracle() {
    let source = r#"+++ faber
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]
    with Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 3
}

@ public
kernel pixels(mut tensor<u32, [3, 3]> out) → void {
    for from Patch<size 16> at [i, j] thread lane let [edge, channels] {
        out[[i, j]] ← edge * edge * channels
    }
}
"#;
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
    let unit = &device.kernels[0];
    let radix_kir_lower::CollectionKernelPlan::LaneGrid { source_resource, rank, nested_workgroup, head_axes, .. } =
        &unit.plan
    else {
        panic!("{:?}", unit.plan)
    };
    assert_eq!(*source_resource, None);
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
    let stage = radix_kir_clif::kir::compile_lane_stage(&kir, &radix_kir::Target::cranelift(), 0).unwrap();
    let mut output = [99_u32; 9];
    let args = [radix_kir_clif::abi::PackedArgRepr {
        read: output.as_ptr().cast(),
        scratch: output.as_mut_ptr().cast(),
        len: 36,
        element: 4,
    }];
    let mut status = [u32::MAX; 4];
    // SAFETY: the only binding is the live, writable output buffer.
    unsafe { (stage.entry())(0, 9, args.as_ptr(), args.len(), status.as_mut_ptr()) };
    assert_eq!(status[0], radix_kir_clif::abi::STATUS_OK);
    assert_eq!(output, [4, 12, 16, 16, 99, 64, 64, 192, 256]);
}

#[test]
fn direct_specialized_empty_concrete_space_lane_schedules_no_work() {
    let source = r#"+++ faber
space Pixels<size H, size W> {
    axis size row ∈ 0 ‥ H
    axis size col ∈ 0 ‥ W
}

@ public
kernel pixels(mut tensor<u32, [0, 3]> out) → void {
    for from Pixels<size 0, size 3> at [i, j] thread lane let [row, col] {
        assert false panic "empty domain executed"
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
            radix_kir_lower::kernel_plan::LaneGridAxis::Literal(3),
        ]
    );
    assert_eq!(unit.launch.dispatch_size.x, 0);
}

#[test]
fn direct_specialized_non_square_symbolic_space_lane_executes_output_only() {
    let source = r#"+++ faber
space Pixels<size Side> {
    axis size row ∈ 0 ‥ Side
    axis size col ∈ 0 ‥ 3
}

@ public
kernel pixels<size N>(mut tensor<u32, [N, 3]> out) → void {
    for from Pixels<size N> at [i, j] thread lane let [row, col] {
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
            radix_kir_lower::kernel_plan::LaneGridAxis::Literal(3),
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
        let mut output = vec![99_u8; n as usize * 3 * 4];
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
        let actual: Vec<u32> = output
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        let expected: Vec<u32> = (0..n).flat_map(|row| [row; 3]).collect();
        assert_eq!(actual, expected, "n={n}");
    }
}

#[test]
fn direct_specialized_swapped_symbolic_space_lane_preserves_parameter_identity() {
    let source = r#"+++ faber
space Pixels<size A, size B> {
    axis size row ∈ 0 ‥ A
    axis size col ∈ 0 ‥ B
}

@ public
kernel pixels<size H, size W>(mut tensor<u32, [W, H]> out) → void {
    for from Pixels<size W, size H> at [i, j] thread lane let [row, col] {
        if col ≡ 0 {
            out[[i, j]] ← row
        } else {
            out[[i, j]] ← col
        }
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
            radix_kir_lower::kernel_plan::LaneGridAxis::Tensor { resource: 0, axis: 1, inclusive: false },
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
    let stage = radix_kir_clif::kir::compile_lane_stage(&kir, &radix_kir::Target::cranelift(), 0).unwrap();
    use radix_kir::printer::BindingSource;
    use radix_kir::{Access, BoundParam, ConstantValue};
    use radix_kir_clif::abi::PackedArgRepr;
    let (w, h) = (4_u32, 2_u32);
    let mut output = vec![0_u8; (w * h) as usize * 4];
    let mut constants = stage
        .stage
        .bindings
        .iter()
        .find_map(|binding| match &binding.source {
            BindingSource::Constants(block) => Some(
                block
                    .pack(|value| match value {
                        ConstantValue::Extent { buffer, axis } if buffer == "b0" => {
                            Ok::<_, String>((if *axis == 0 { w } else { h }).to_le_bytes().to_vec())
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
    unsafe { (stage.entry())(0, u64::from(w * h), rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
    assert_eq!(status[0], radix_kir_clif::abi::STATUS_OK, "{status:?}");
    let actual: Vec<u32> = output
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    let expected: Vec<u32> = (0..w)
        .flat_map(|row| (0..h).map(move |col| if col == 0 { row } else { col }))
        .collect();
    assert_eq!(actual, expected);
}

#[test]
fn direct_specialized_inclusive_distinct_name_space_lane_executes_output_only() {
    let source = r#"+++ faber
space Span<size Side> {
    axis size row ∈ 0 … Side
    axis size col ∈ 0 ‥ 3
}

@ public
kernel pixels<size N>(mut tensor<u32, [N + 1, 3]> out) → void {
    for from Span<size N> at [i, j] thread lane let [row, col] {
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
            radix_kir_lower::kernel_plan::LaneGridAxis::Literal(3),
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
    let stage = radix_kir_clif::kir::compile_lane_stage(&kir, &radix_kir::Target::cranelift(), 0).unwrap();
    use radix_kir::printer::BindingSource;
    use radix_kir::{Access, BoundParam, ConstantValue};
    use radix_kir_clif::abi::PackedArgRepr;
    for n in [0_u32, 2, 4] {
        let rows_count = n + 1;
        let mut output = vec![99_u8; rows_count as usize * 3 * 4];
        let mut constants = stage
            .stage
            .bindings
            .iter()
            .find_map(|binding| match &binding.source {
                BindingSource::Constants(block) => Some(
                    block
                        .pack(|value| match value {
                            ConstantValue::Extent { buffer, axis } if buffer == "b0" => Ok::<_, String>(
                                (if *axis == 0 { rows_count } else { 3_u32 })
                                    .to_le_bytes()
                                    .to_vec(),
                            ),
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
        unsafe { (stage.entry())(0, u64::from(rows_count) * 3, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
        assert_eq!(status[0], radix_kir_clif::abi::STATUS_OK, "{status:?}");
        let actual: Vec<u32> = output
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        let expected: Vec<u32> = (0..=n).flat_map(|row| [row; 3]).collect();
        assert_eq!(actual, expected, "n={n}");
    }
}
