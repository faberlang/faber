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

fn try_lower_device_source(source: &str) -> Result<radix_mir::MirProgram, Vec<crate::lower::MirError>> {
    use radix_hir::LibraryRegistry;
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{
        FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
    };
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load English locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed program");
    let mut config = PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic analysis failed: {:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = radix_semantic::analyzed_application::AnalyzedModuleApplicationView {
        stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
        hir,
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &function_facts,
        resolved_uses: &resolved_uses,
        qualified_identities: &qualified_identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &parsed.interner,
    };
    crate::lower::lower_analyzed_unit(view, crate::lower::MirLoweringOptions::default())
        .map(|lowered| lowered.validated.program().clone())
}

fn run_virtual_lane_i32(source: &str, dims: [u32; 2], sentinel: i32) -> (Vec<i32>, String) {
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
    let unit = &device.kernels[0];
    let radix_kir_lower::CollectionKernelPlan::LaneGrid { source_resource, rank, nested_workgroup, head_axes, .. } =
        &unit.plan
    else {
        panic!("expected LaneGrid, got {:?}", unit.plan);
    };
    assert_eq!(*source_resource, None, "must not bind an input population buffer");
    assert_eq!(
        head_axes,
        &[
            radix_kir_lower::kernel_plan::LaneGridAxis::Literal(dims[0]),
            radix_kir_lower::kernel_plan::LaneGridAxis::Literal(dims[1]),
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
    let mut metal_source = String::new();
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
        assert!(report.is_supported(), "{target:?}: {report:?}");
        radix_kir::validate(&target_kir, &target).unwrap();
        let dump = radix_kir::dump::dump(&target_kir);
        assert_eq!(
            dump.matches("param buffer").count(),
            1,
            "{target:?} must have only output buffer:\n{dump}"
        );
        assert!(!dump.contains("virtual_points"), "{dump}");
        if target == radix_kir::Target::metal() {
            use radix_kir::printer::Printer;
            let printed = faber_emit_metal::kir::MetalPrinter
                .print(&target_kir, &target)
                .unwrap();
            metal_source = printed.artifact.text().expect("Metal source").to_owned();
            assert!(!metal_source.contains("virtual_points"), "{metal_source}");
        }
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
    let kir_dump = radix_kir::dump::dump(&kir);
    assert_eq!(kir_dump.matches("param buffer").count(), 1, "{kir_dump}");
    let stage = radix_kir_clif::kir::compile_lane_stage(&kir, &radix_kir::Target::cranelift(), 0).unwrap();
    use radix_kir::printer::BindingSource;
    use radix_kir::{Access, BoundParam};
    use radix_kir_clif::abi::PackedArgRepr;
    let count = (dims[0] as usize) * (dims[1] as usize);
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
    let mut status = [u32::MAX; 4];
    // SAFETY: output and optional fault buffer stay live for the duration of the synchronous call.
    unsafe { (stage.entry())(0, (count + 7) as u64, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
    assert_eq!(status[0], radix_kir_clif::abi::STATUS_OK, "{status:?}");
    assert_eq!(fault, [0; 32], "excluded/admitted lanes must not fault");
    let actual: Vec<i32> = output
        .chunks_exact(4)
        .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    (actual, metal_source)
}

fn run_virtual_reduction_on_cpu_and_check_metal(source: &str) -> u64 {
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
    .expect("virtual reduction device program");
    assert_eq!(device.kernels.len(), 1);
    assert!(matches!(
        &device.kernels[0].plan,
        radix_kir_lower::CollectionKernelPlan::GridReduce { source_resource: None, .. }
    ));
    let metal_target = radix_kir::Target::metal();
    let metal_programs = radix_kir_lower::profile::lower_kernel(
        &validated,
        &metadata,
        &device.kernels[0],
        &emissions[0],
        &metal_target,
        radix_kir::Determinism::Bounded,
    )
    .expect("virtual reduction Metal KIR");
    use radix_kir::printer::Printer as _;
    let printed = faber_emit_metal::kir::MetalPrinter
        .print(&metal_programs[0], &metal_target)
        .expect("Metal emission");
    let metal = printed.artifact.text().expect("Metal text");
    assert!(!metal.contains("virtual_points"), "{metal}");
    assert_eq!(
        radix_kir::dump::dump(&metal_programs[0])
            .matches("param buffer")
            .count(),
        1,
        "virtual reduction must only take the output buffer"
    );
    let cpu_programs = radix_kir_lower::profile::lower_kernel(
        &validated,
        &metadata,
        &device.kernels[0],
        &emissions[0],
        &radix_kir::Target::cranelift(),
        radix_kir::Determinism::Bounded,
    )
    .expect("virtual reduction CPU KIR");
    let program = &cpu_programs[0];
    use radix_kir::{ConstantValue, NamedExtents, Type, printer::BindingSource};
    use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};
    use std::collections::BTreeMap;
    let extents = NamedExtents::new();
    let mut buffers = BTreeMap::from([
        ("b0".to_owned(), 0_u64.to_le_bytes().to_vec()),
        ("virtual_result_presence".to_owned(), u32::MAX.to_le_bytes().to_vec()),
    ]);
    let mut widths = BTreeMap::from([("b0".to_owned(), 8_u32), ("virtual_result_presence".to_owned(), 4_u32)]);
    for scratch in &program.scratch {
        let Type::Scalar(ty) = scratch.elem else {
            panic!("scalar scratch")
        };
        let bytes = scratch.len.eval(&extents).expect("scratch extent") as usize * ty.size_bytes() as usize;
        widths.insert(scratch.name.clone(), ty.size_bytes());
        buffers.insert(scratch.name.clone(), vec![0; bytes.max(4)]);
    }
    for stage in 0..program.stages.len() {
        let compiled = compile_lane_stage(program, &radix_kir::Target::cranelift(), stage).expect("CPU KIR stage");
        let snapshots = buffers.clone();
        let mut inline: Vec<Vec<u8>> = compiled
            .stage
            .bindings
            .iter()
            .map(|binding| match &binding.source {
                BindingSource::Constants(block) => block
                    .pack(|value| match value {
                        ConstantValue::Window(_) => {
                            Ok::<_, String>([0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat())
                        }
                        other => panic!("unexpected constant {other:?}"),
                    })
                    .expect("constants"),
                BindingSource::FaultRecord => vec![0; 32],
                _ => Vec::new(),
            })
            .collect();
        let mut args = Vec::new();
        for (i, binding) in compiled.stage.bindings.iter().enumerate() {
            let name = match &binding.source {
                BindingSource::Param(param) => Some(param.name()),
                BindingSource::Scratch(name) => Some(name.as_str()),
                _ => None,
            };
            if let Some(name) = name {
                let read = snapshots
                    .get(name)
                    .unwrap_or_else(|| panic!("missing buffer {name}"));
                let write = buffers.get_mut(name).expect("writable buffer");
                args.push(PackedArgRepr {
                    read: read.as_ptr(),
                    scratch: write.as_mut_ptr(),
                    len: write.len(),
                    element: widths[name],
                });
            } else {
                let bytes = &mut inline[i];
                args.push(PackedArgRepr {
                    read: bytes.as_mut_ptr(),
                    scratch: std::ptr::null_mut(),
                    len: bytes.len(),
                    element: 4,
                });
            }
        }
        let (workgroup, grid) = compiled.stage.launch.eval(&extents).expect("launch");
        let mut status = [0; 4];
        // SAFETY: all argument buffers remain live and sized for the stage during the call.
        unsafe { (compiled.entry())(0, workgroup[0] * grid[0], args.as_ptr(), args.len(), status.as_mut_ptr()) };
        assert_eq!(status[0], radix_kir_clif::abi::STATUS_OK, "stage {stage}: {status:?}");
        for (binding, bytes) in compiled.stage.bindings.iter().zip(&inline) {
            if matches!(binding.source, BindingSource::FaultRecord) {
                assert_eq!(u32::from_le_bytes(bytes[..4].try_into().unwrap()), 0, "stage {stage} fault");
            }
        }
    }
    u64::from_le_bytes(buffers["b0"][..8].try_into().unwrap())
}

#[test]
fn nested_masked_link_32x32_matches_host_oracle_and_leaves_holes_untouched() {
    let source = r#"+++ faber
space Worker {
    axis i32 team ∈ 0 ‥ 4
    axis i32 slot ∈ 0 ‥ 8
}

space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
    with sender.team ≡ receiver.team
    without sender.slot ≡ receiver.slot
}

@ public
kernel links(mut tensor<i32, [32, 32]> out) → void {
    for from Link at [i, j] thread lane let p {
        out[[i, j]] ← p.sender.team * 1000 + p.sender.slot * 100 + p.receiver.team * 10 + p.receiver.slot
    }
}
"#;
    let (actual, metal) = run_virtual_lane_i32(source, [32, 32], -1);
    assert_eq!(actual.len(), 1024);
    assert!(
        !metal.contains("struct Point"),
        "must not materialize point aggregate:\n{metal}"
    );
    println!("masked 32x32 Link Metal:\n{metal}");
    let mut admitted = 0_usize;
    let mut holes = 0_usize;
    for s in 0..32_i32 {
        let s_team = s / 8;
        let s_slot = s % 8;
        for r in 0..32_i32 {
            let r_team = r / 8;
            let r_slot = r % 8;
            let idx = (s * 32 + r) as usize;
            if s_team == r_team && s_slot != r_slot {
                let expected = s_team * 1000 + s_slot * 100 + r_team * 10 + r_slot;
                assert_eq!(actual[idx], expected, "admitted [{s}, {r}]");
                admitted += 1;
            } else {
                assert_eq!(actual[idx], -1, "hole [{s}, {r}] must remain untouched");
                holes += 1;
            }
        }
    }
    assert_eq!(admitted, 224);
    assert_eq!(holes, 800);
    // Representative rows from docs/design/structured-point-axes.md.
    assert_eq!(actual[0], -1);
    assert_eq!(actual[1], 1);
    assert_eq!(actual[7], 7);
    assert_eq!(actual[8], -1);
    assert_eq!(actual[32], 100);
    assert_eq!(actual[33], -1);
    assert_eq!(actual[34], 102);
    assert_eq!(actual[230], 706);
    assert_eq!(actual[231], -1);
    assert_eq!(actual[265], 1011);
    assert_eq!(actual[1022], 3736);
    assert_eq!(actual[1023], -1);
}

#[test]
fn nested_destructured_link_binder_matches_host_oracle() {
    let source = r#"+++ faber
space Worker {
    axis i32 team ∈ 0 ‥ 4
    axis i32 slot ∈ 0 ‥ 8
}

space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
    with sender.team ≡ receiver.team
    without sender.slot ≡ receiver.slot
}

@ public
kernel links(mut tensor<i32, [32, 32]> out) → void {
    for from Link at [i, j] thread lane let [sender, receiver] {
        out[[i, j]] ← sender.team * 1000 + sender.slot * 100 + receiver.team * 10 + receiver.slot
    }
}
"#;
    let (actual, _) = run_virtual_lane_i32(source, [32, 32], -1);
    let admitted = actual.iter().filter(|&&v| v != -1).count();
    let holes = actual.iter().filter(|&&v| v == -1).count();
    assert_eq!(admitted, 224);
    assert_eq!(holes, 800);
    assert_eq!(actual[1], 1);
    assert_eq!(actual[265], 1011);
    assert_eq!(actual[1022], 3736);
}

#[test]
fn nested_filtered_inner_domain_compacts_without_inheriting_holes() {
    let unconstrained = r#"+++ faber
space FilteredWorker {
    axis i32 id ∈ [0, 1, 2]
    without id ≡ 1
}

space FilteredLink {
    axis point<FilteredWorker> sender ∈ FilteredWorker
    axis point<FilteredWorker> receiver ∈ FilteredWorker
}

@ public
kernel links(mut tensor<i32, [2, 2]> out) → void {
    for from FilteredLink at [i, j] thread lane let p {
        out[[i, j]] ← p.sender.id * 10 + p.receiver.id
    }
}
"#;
    let (actual, _) = run_virtual_lane_i32(unconstrained, [2, 2], -1);
    assert_eq!(actual, vec![0, 2, 20, 22]);
    let (_, metal) = run_virtual_lane_i32(unconstrained, [2, 2], -1);
    assert!(!metal.contains("virtual_points"), "{metal}");
    assert!(!metal.contains("struct Point"), "{metal}");
    println!("filtered inner domain Metal:\n{metal}");

    let constrained = r#"+++ faber
space FilteredWorker {
    axis i32 id ∈ [0, 1, 2]
    without id ≡ 1
}

space FilteredLink {
    axis point<FilteredWorker> sender ∈ FilteredWorker
    axis point<FilteredWorker> receiver ∈ FilteredWorker
    without sender.id ≡ receiver.id
}

@ public
kernel links(mut tensor<i32, [2, 2]> out) → void {
    for from FilteredLink at [i, j] thread lane let p {
        out[[i, j]] ← p.sender.id * 10 + p.receiver.id
    }
}
"#;
    let (actual_masked, _) = run_virtual_lane_i32(constrained, [2, 2], -1);
    assert_eq!(actual_masked, vec![-1, 2, 20, -1]);
}

#[test]
fn nested_masked_link_virtual_reduction_matches_host_sum() {
    let source = r#"+++ faber
space Worker {
    axis u32 team ∈ 0 ‥ 4
    axis u32 slot ∈ 0 ‥ 8
}

space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
    with sender.team ≡ receiver.team
    without sender.slot ≡ receiver.slot
}

@ kernel
@ public
fn link_sum() → u64 {
    return reduce via sum from Link at [i, j] thread lane let p {
        return (p.sender.team * 100 + p.sender.slot * 10 + p.receiver.slot) ↦ u64
    }
}
"#;
    let actual = run_virtual_reduction_on_cpu_and_check_metal(source);
    let mut expected = 0_u64;
    for s in 0..32_u64 {
        let (st, ss) = (s / 8, s % 8);
        for r in 0..32_u64 {
            let (rt, rs) = (r / 8, r % 8);
            if st == rt && ss != rs {
                expected += st * 100 + ss * 10 + rs;
            }
        }
    }
    assert_eq!(actual, expected);
}

#[test]
fn bounded_mapping_rule_board_256x256_matches_host_ordering() {
    let source = r#"+++ faber
space Bit {
    axis u8 value ∈ 0 ‥ 2
}

space Triple {
    axis u8 l ∈ 0 ‥ 2
    axis u8 c ∈ 0 ‥ 2
    axis u8 r ∈ 0 ‥ 2
}

space Rule = Triple → Bit

space Cell8 {
    axis u8 idx ∈ 0 ‥ 8
}

space Board = Cell8 → Bit

space RuleBoard {
    axis point<Rule> rule ∈ Rule
    axis point<Board> board ∈ Board
}

@ public
kernel rule_board(mut tensor<i32, [256, 256]> out) → void {
    for from RuleBoard at [i, j] thread lane let p {
        out[[i, j]] ← ((i * 256 + j) ↦ i32)
    }
}
"#;
    let (actual, _) = run_virtual_lane_i32(source, [256, 256], -1);
    assert_eq!(actual.len(), 65_536);
    for (idx, &val) in actual.iter().enumerate() {
        assert_eq!(val, idx as i32, "RuleBoard position {idx}");
    }

    let destructured = r#"+++ faber
space Bit {
    axis u8 value ∈ 0 ‥ 2
}

space Triple {
    axis u8 l ∈ 0 ‥ 2
    axis u8 c ∈ 0 ‥ 2
    axis u8 r ∈ 0 ‥ 2
}

space Rule = Triple → Bit

space Cell8 {
    axis u8 idx ∈ 0 ‥ 8
}

space Board = Cell8 → Bit

space RuleBoard {
    axis point<Rule> rule ∈ Rule
    axis point<Board> board ∈ Board
}

@ public
kernel rule_board(mut tensor<i32, [256, 256]> out) → void {
    for from RuleBoard at [i, j] thread lane let [rule, board] {
        out[[i, j]] ← ((i * 256 + j) ↦ i32)
    }
}
"#;
    let (actual_dest, _) = run_virtual_lane_i32(destructured, [256, 256], -1);
    assert_eq!(actual_dest.len(), 65_536);
    assert_eq!(actual_dest[0], 0);
    assert_eq!(actual_dest[255], 255);
    assert_eq!(actual_dest[256], 256);
    assert_eq!(actual_dest[65_535], 65_535);
}

#[test]
fn virtual_space_refuses_oversized_and_unrepresentable_digits_before_dispatch() {
    // 1. 224-bit Topology (`Link -> Bit`, 2^224) exceeds 64-bit carrier.
    let topology = r#"
space Bit { axis u8 v ∈ 0 ‥ 2 }
space Worker {
    axis unsigned team ∈ 0 ‥ 4
    axis unsigned slot ∈ 0 ‥ 8
}
space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
    with sender.team ≡ receiver.team
    without sender.slot ≡ receiver.slot
}
space Topology = Link → Bit
space Config {
    axis point<Topology> topo ∈ Topology
}
@ public
kernel bad(mut tensor<i32, [1]> out) → void {
    for from Config at [i] thread lane let p {
        out[[i]] ← 1
    }
}
"#;
    let errs = try_lower_device_source(topology).expect_err("Topology must be refused before dispatch");
    assert!(
        errs.iter()
            .any(|e| e.message.contains("oversized mapping carrier")),
        "expected oversized mapping carrier refusal, got: {errs:?}"
    );

    // 2. Empty x Topology (0 * 2^224 = 0) must still refuse the unrepresentable mapping digit.
    let empty_topology = r#"
space Bit { axis u8 v ∈ 0 ‥ 2 }
space Empty { axis u8 e ∈ 0 ‥ 0 }
space Worker {
    axis unsigned team ∈ 0 ‥ 4
    axis unsigned slot ∈ 0 ‥ 8
}
space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
    with sender.team ≡ receiver.team
    without sender.slot ≡ receiver.slot
}
space Topology = Link → Bit
space EmptyTopo {
    axis point<Empty> empty ∈ Empty
    axis point<Topology> topo ∈ Topology
}
@ public
kernel bad(mut tensor<i32, [1, 1]> out) → void {
    for from EmptyTopo at [i, j] thread lane let p {
        out[[i, j]] ← 1
    }
}
"#;
    let errs = try_lower_device_source(empty_topology).expect_err("Empty x Topology must still refuse Topology");
    assert!(
        errs.iter()
            .any(|e| e.message.contains("oversized mapping carrier")),
        "expected oversized mapping carrier refusal, got: {errs:?}"
    );

    // 3. Oversized nested grid product (> u32::MAX) must refuse before dispatch.
    let oversized_lane = r#"
space Side { axis unsigned x ∈ 0 ‥ 65536 }
space Huge {
    axis point<Side> a ∈ Side
    axis point<Side> b ∈ Side
}
@ public
kernel bad(mut tensor<i32, [65536, 65536]> out) → void {
    for from Huge at [i, j] thread lane let p {
        out[[i, j]] ← 1
    }
}
"#;
    let errs = try_lower_device_source(oversized_lane).expect_err("Huge lane must refuse before dispatch");
    assert!(
        errs.iter()
            .any(|e| e.issue == "space_lane_device_grid_limit"),
        "expected space_lane_device_grid_limit refusal, got: {errs:?}"
    );

    // 4. Oversized nested reduction grid product (> i32::MAX) must refuse before dispatch.
    let oversized_reduce = r#"
space Side { axis unsigned x ∈ 0 ‥ 46341 }
space Huge {
    axis point<Side> a ∈ Side
    axis point<Side> b ∈ Side
}
@ kernel
@ public
fn bad() → u64 {
    return reduce via sum from Huge at [i, j] thread lane let p ∴ 1 ↦ u64
}
"#;
    let errs = try_lower_device_source(oversized_reduce).expect_err("Huge reduction must refuse before dispatch");
    assert!(
        errs.iter()
            .any(|e| e.issue == "space_reduction_device_grid_limit"),
        "expected space_reduction_device_grid_limit refusal, got: {errs:?}"
    );
}

#[test]
fn bounded_mapping_rule_board_virtual_reduction_matches_count() {
    let source = r#"+++ faber
space Bit {
    axis u8 value ∈ 0 ‥ 2
}

space Triple {
    axis u8 l ∈ 0 ‥ 2
    axis u8 c ∈ 0 ‥ 2
    axis u8 r ∈ 0 ‥ 2
}

space Rule = Triple → Bit

space Cell8 {
    axis u8 idx ∈ 0 ‥ 8
}

space Board = Cell8 → Bit

space RuleBoard {
    axis point<Rule> rule ∈ Rule
    axis point<Board> board ∈ Board
}

@ kernel
@ public
fn rule_board_count() → u64 {
    return reduce via sum from RuleBoard at [i, j] thread lane let p ∴ 1 ↦ u64
}
"#;
    assert_eq!(run_virtual_reduction_on_cpu_and_check_metal(source), 65_536);
}

#[test]
fn virtual_space_refuses_mapping_whole_point_escape() {
    let source = r#"
space Bit { axis u8 v ∈ 0 ‥ 2 }
space Triple {
    axis u8 l ∈ 0 ‥ 2
    axis u8 c ∈ 0 ‥ 2
    axis u8 r ∈ 0 ‥ 2
}
space Rule = Triple → Bit
space Rules {
    axis point<Rule> rule ∈ Rule
}
@ public
kernel bad(mut tensor<u32, [256]> out) → void {
    for from Rules at [i] thread lane let p {
        let _ r ← p.rule
        out[[i]] ← 1
    }
}
"#;
    let errs = try_lower_device_source(source).expect_err("mapping value escape must decline cleanly");
    assert!(
        errs.iter()
            .any(|e| e.message.contains("virtual space point binder")),
        "expected virtual space point binder refusal, got: {errs:?}"
    );
}

fn run_virtual_arg_reduction_on_cpu(
    source: &str,
    cells: usize,
) -> (Vec<i64>, Vec<u32>, radix_types::TypeTable, radix_mir::MirProgram) {
    let (mir_program, types, interner, metadata) = lower_device_case(source);
    let validated =
        radix_mir::ValidatedMir::new(mir_program.clone(), radix_mir::MirValidationContext::new(&types)).unwrap();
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
    .expect("virtual arg reduction device program");
    assert_eq!(device.kernels.len(), 1);
    assert!(matches!(
        &device.kernels[0].plan,
        radix_kir_lower::CollectionKernelPlan::GridReduce { source_resource: None, .. }
    ));
    let metal_target = radix_kir::Target::metal();
    let metal_programs = radix_kir_lower::profile::lower_kernel(
        &validated,
        &metadata,
        &device.kernels[0],
        &emissions[0],
        &metal_target,
        radix_kir::Determinism::Deterministic,
    )
    .expect("virtual arg reduction Metal KIR");
    use radix_kir::printer::Printer as _;
    let printed = faber_emit_metal::kir::MetalPrinter
        .print(&metal_programs[0], &metal_target)
        .expect("Metal emission");
    let metal = printed.artifact.text().expect("Metal text");
    assert!(!metal.contains("virtual_points"), "{metal}");

    let cpu_programs = radix_kir_lower::profile::lower_kernel(
        &validated,
        &metadata,
        &device.kernels[0],
        &emissions[0],
        &radix_kir::Target::cranelift(),
        radix_kir::Determinism::Deterministic,
    )
    .expect("virtual arg reduction CPU KIR");
    let program = &cpu_programs[0];
    use radix_kir::{ConstantValue, NamedExtents, Type, printer::BindingSource};
    use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};
    use std::collections::BTreeMap;
    let extents = NamedExtents::new();
    let out_bytes = cells * 8;
    let presence_bytes = cells * 4;
    let mut buffers = BTreeMap::from([
        ("b0".to_owned(), vec![0xaa_u8; out_bytes]),
        ("virtual_result_presence".to_owned(), vec![0xff_u8; presence_bytes]),
    ]);
    let mut widths = BTreeMap::from([("b0".to_owned(), 8_u32), ("virtual_result_presence".to_owned(), 4_u32)]);
    for scratch in &program.scratch {
        let Type::Scalar(ty) = scratch.elem else {
            panic!("scalar scratch")
        };
        let bytes = scratch.len.eval(&extents).expect("scratch extent") as usize * ty.size_bytes() as usize;
        widths.insert(scratch.name.clone(), ty.size_bytes());
        buffers.insert(scratch.name.clone(), vec![0; bytes.max(4)]);
    }
    for stage in 0..program.stages.len() {
        let compiled = compile_lane_stage(program, &radix_kir::Target::cranelift(), stage).expect("CPU KIR stage");
        let snapshots = buffers.clone();
        let mut inline: Vec<Vec<u8>> = compiled
            .stage
            .bindings
            .iter()
            .map(|binding| match &binding.source {
                BindingSource::Constants(block) => block
                    .pack(|value| match value {
                        ConstantValue::Window(_) => {
                            Ok::<_, String>([0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat())
                        }
                        other => panic!("unexpected constant {other:?}"),
                    })
                    .expect("constants"),
                BindingSource::FaultRecord => vec![0; 32],
                _ => Vec::new(),
            })
            .collect();
        let mut args = Vec::new();
        for (i, binding) in compiled.stage.bindings.iter().enumerate() {
            let name = match &binding.source {
                BindingSource::Param(param) => Some(param.name()),
                BindingSource::Scratch(name) => Some(name.as_str()),
                _ => None,
            };
            if let Some(name) = name {
                let read = snapshots
                    .get(name)
                    .unwrap_or_else(|| panic!("missing buffer {name}"));
                let write = buffers.get_mut(name).expect("writable buffer");
                args.push(PackedArgRepr {
                    read: read.as_ptr(),
                    scratch: write.as_mut_ptr(),
                    len: write.len(),
                    element: widths[name],
                });
            } else {
                let bytes = &mut inline[i];
                args.push(PackedArgRepr {
                    read: bytes.as_mut_ptr(),
                    scratch: std::ptr::null_mut(),
                    len: bytes.len(),
                    element: 4,
                });
            }
        }
        let (workgroup, grid) = compiled.stage.launch.eval(&extents).expect("launch");
        let mut status = [0; 4];
        // SAFETY: all argument buffers remain live and sized for the stage during the call.
        unsafe { (compiled.entry())(0, workgroup[0] * grid[0], args.as_ptr(), args.len(), status.as_mut_ptr()) };
        assert_eq!(status[0], radix_kir_clif::abi::STATUS_OK, "stage {stage}: {status:?}");
        for (binding, bytes) in compiled.stage.bindings.iter().zip(&inline) {
            if matches!(binding.source, BindingSource::FaultRecord) {
                assert_eq!(u32::from_le_bytes(bytes[..4].try_into().unwrap()), 0, "stage {stage} fault");
            }
        }
    }
    let out = buffers["b0"]
        .chunks_exact(8)
        .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    let presence = buffers["virtual_result_presence"]
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    (out, presence, types, mir_program)
}

#[test]
fn nested_tied_argmax_with_inner_hole_matches_host_compact_order_on_cpu_kir() {
    let source = r#"+++ faber
space Worker {
    axis u32 id ∈ [0, 1, 2]
    without id ≡ 1
}

space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
    without sender.id ≡ receiver.id
}

@ kernel
@ public
fn best_link() → point<Link> ∪ none {
    return reduce via argmax from Link at [i, j] thread lane let p ∴ 7
}
"#;
    let (out, presence, types, mir_program) = run_virtual_arg_reduction_on_cpu(source, 1);
    assert_eq!(presence, vec![1], "filtered Link has admitted members");
    assert_eq!(
        out,
        vec![1],
        "first admitted link in compact row-major order ([0, 1]) must win tie"
    );
    let func = mir_program
        .functions
        .iter()
        .find(|f| f.name.is_some())
        .expect("best_link function");
    let payload = types
        .nullable_inner(func.return_ty.semantic_id())
        .unwrap_or(func.return_ty.semantic_id());
    let radix_types::Type::Point(link_ref) = types.get(payload) else {
        panic!("expected point<Link> return type");
    };
    let link_spec = types
        .resolve_space_ref_domain_readonly(link_ref)
        .expect("resolve Link")
        .expect("Link spec");
    let codec = link_spec.coordinate_codec(&types).expect("Link host codec");
    assert_eq!(codec.extents(), &[2, 2]);
    let decoded = codec
        .decode_position(radix_types::DensePosition(out[0] as u128))
        .expect("host decode winning position");
    assert!(decoded.is_member);
    assert_eq!(decoded.axis_indices, vec![0, 1]);
    let (radix_types::SpaceAxisValue::Point(sender), radix_types::SpaceAxisValue::Point(receiver)) =
        (&decoded.coordinates[0], &decoded.coordinates[1])
    else {
        panic!("expected nested point coordinates");
    };
    assert_eq!(sender.coordinates, vec![radix_types::SpaceAxisValue::Int(0)]);
    assert_eq!(receiver.coordinates, vec![radix_types::SpaceAxisValue::Int(2)]);
}

#[test]
fn nested_empty_filtered_argmax_reports_absent_on_cpu_kir() {
    let source = r#"+++ faber
space Worker {
    axis u32 id ∈ [0, 1, 2]
    without id ≡ 1
}

space EmptyLink {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
    without sender.id ≡ receiver.id
    with sender.id ≢ receiver.id and sender.id ≡ receiver.id
}

@ kernel
@ public
fn empty_best_link() → point<EmptyLink> ∪ none {
    return reduce via argmax from EmptyLink at [i, j] thread lane let p ∴ 1
}
"#;
    let (_out, presence, _types, _mir_program) = run_virtual_arg_reduction_on_cpu(source, 1);
    assert_eq!(presence, vec![0], "empty filtered nested space must have no winner");
}

#[test]
fn nested_grouped_argmax_with_inner_hole_empty_group_and_ties_on_cpu_kir() {
    let source = r#"+++ faber
space Worker {
    axis u32 id ∈ [0, 1, 2]
    without id ≡ 1
}

space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
    without sender.id ≡ 2
}

@ kernel
@ public
fn best_receiver_per_sender() → tensor<i64 ∪ none, [2]> {
    return reduce via argmax from Link at [i, j] per i thread lane let p ∴ 5
}
"#;
    let (out, presence, _types, _mir_program) = run_virtual_arg_reduction_on_cpu(source, 2);
    // Group i=0 (sender.id=0): both j=0 (receiver.id=0) and j=1 (receiver.id=2) tie at 5 -> compact j=0 wins!
    // Group i=1 (sender.id=2): excluded by outer constraint -> absent!
    assert_eq!(presence, vec![1, 0]);
    assert_eq!(out[0], 0);
}
