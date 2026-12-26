use super::kir_target_for;
use radix_device_core::backend::{DeviceBackend, DeviceClass};
use radix_device_core::discovery::{ComputeCapability, DeviceCapabilities, DtypeSurface};
use radix_device_cuda::ptx_entry_signatures;

fn caps(major: u32, minor: u32, width: u32, shared: u32) -> DeviceCapabilities {
    DeviceCapabilities {
        compute_capability: ComputeCapability { major, minor },
        sm_count: 0,
        dtype_surface: DtypeSurface::empty(),
        max_threads_per_workgroup: 1024,
        workgroup_shared_memory_min_bytes: 0,
        workgroup_shared_memory_max_bytes: shared,
        collective_width: width,
        unified_memory: false,
    }
}

#[test]
fn each_backend_admits_its_table_row() {
    let metal = DeviceClass::Backend(DeviceBackend::Metal);
    let cuda = DeviceClass::Backend(DeviceBackend::Cuda);
    let amd = DeviceClass::Backend(DeviceBackend::Amd);
    assert_eq!(
        kir_target_for(metal, &caps(0, 0, 32, 32 * 1024))
            .unwrap()
            .id
            .0,
        "metal"
    );
    assert_eq!(
        kir_target_for(metal, &caps(4, 0, 32, 32 * 1024))
            .unwrap()
            .id
            .0,
        "metal4"
    );
    let (m4_class, m4_caps) = super::nominal_device(&radix_kir::Target::metal4()).unwrap();
    assert_eq!(
        kir_target_for(m4_class, &m4_caps).unwrap(),
        radix_kir::Target::metal4()
    );
    let (m_class, m_caps) = super::nominal_device(&radix_kir::Target::metal()).unwrap();
    assert_eq!(
        kir_target_for(m_class, &m_caps).unwrap(),
        radix_kir::Target::metal()
    );
    assert_eq!(
        kir_target_for(cuda, &caps(12, 0, 32, 99 * 1024))
            .unwrap()
            .id
            .0,
        "nvptx-sm80"
    );
    assert_eq!(
        kir_target_for(amd, &caps(9, 4, 64, 64 * 1024))
            .unwrap()
            .id
            .0,
        "amdgcn-gfx942"
    );
    // Unreported facts (zero) do not refuse.
    assert!(kir_target_for(metal, &caps(0, 0, 0, 0)).is_ok());
    assert_eq!(
        kir_target_for(DeviceClass::Cpu, &caps(0, 0, 0, 0))
            .unwrap()
            .id
            .0,
        "cranelift"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn metal_discovery_routes_to_metal4_or_falls_back_to_metal() {
    use radix_device_core::runtime::DeviceRuntime;
    use radix_device_metal::{FakeMetalDriver, MetalDeviceInfo, MetalRuntime};

    let make = |macos_major, apple_gpu_family| MetalDeviceInfo {
        name: "Apple GPU".into(),
        registry_id: 7,
        api_total_bytes: 32 * 1024 * 1024 * 1024,
        max_threads_per_workgroup: 1024,
        workgroup_shared_memory_min_bytes: 32 * 1024,
        workgroup_shared_memory_max_bytes: 32 * 1024,
        collective_width: 32,
        unified_memory: true,
        macos_major,
        apple_gpu_family,
    };

    let mut metal4_rt = MetalRuntime::new(FakeMetalDriver::with_devices(vec![make(26, 7)]));
    let m4_snap = metal4_rt.discover().unwrap();
    let m4 = m4_snap.devices().values().next().unwrap();
    assert_eq!(
        kir_target_for(m4.class(), &m4.capabilities).unwrap(),
        radix_kir::Target::metal4()
    );

    let mut fallback_rt = MetalRuntime::new(FakeMetalDriver::with_devices(vec![make(25, 9)]));
    let fb_snap = fallback_rt.discover().unwrap();
    let fb = fb_snap.devices().values().next().unwrap();
    assert_eq!(
        kir_target_for(fb.class(), &fb.capabilities).unwrap(),
        radix_kir::Target::metal()
    );
}

#[test]
fn a_device_outside_every_row_is_refused_by_name() {
    let cuda = DeviceClass::Backend(DeviceBackend::Cuda);
    let amd = DeviceClass::Backend(DeviceBackend::Amd);
    let metal = DeviceClass::Backend(DeviceBackend::Metal);
    let old = kir_target_for(cuda, &caps(7, 5, 32, 64 * 1024)).unwrap_err();
    assert!(old.to_string().contains("below 8.0"), "{old}");
    let rdna = kir_target_for(amd, &caps(11, 0, 32, 64 * 1024)).unwrap_err();
    assert!(rdna.to_string().contains("gfx IP version 11.0"), "{rdna}");
    let narrow = kir_target_for(metal, &caps(0, 0, 16, 32 * 1024)).unwrap_err();
    assert!(narrow.to_string().contains("subgroup width 16"), "{narrow}");
    let small = kir_target_for(metal, &caps(0, 0, 32, 16 * 1024)).unwrap_err();
    assert!(small.to_string().contains("workgroup memory"), "{small}");
}

/// A KIR row program for NVPTX prints as PTX the driver loads as it is: no
/// clang and no libdevice between the printer and the module, and each
/// stage's entry is a `.entry` of the module the record names.
#[cfg(feature = "device")]
#[test]
fn a_kir_rms_program_prints_its_module_as_ptx() {
    let _emitter = crate::device_kernels_cuda::replay::enter();
    use radix_kir::{Determinism, KernelTier, ScalarType, Size, Target};
    use radix_kir_lower::row_stats::{Epsilon, RowKind, RowParam, RowStatSpec, build_classes};
    let spec = RowStatSpec {
        name: "rms".into(),
        kind: RowKind::RmsNorm,
        params: vec![
            RowParam::Input("b0".into(), ScalarType::F32),
            RowParam::Gamma("b1".into(), ScalarType::F32),
            RowParam::Output("b2".into(), ScalarType::F32),
        ],
        rows: Size::lit(8),
        width: Size::lit(4096),
        epsilon: Some(Epsilon::Literal(1e-5)),
        scale: None,
        determinism: Determinism::Bounded,
    };
    let target = Target::nvptx_sm80();
    let programs = build_classes(&spec, &target, KernelTier::Default).unwrap();
    let mut sink = super::ModuleSink::default();
    let records = super::print_programs(&programs, &target, &mut sink, None).unwrap();
    let (modules, isolated) = sink.finish().expect("finish module sink");
    assert!(isolated.is_empty());
    assert_eq!(modules.len(), programs.len(), "one module per class");
    for (record, index) in &records {
        let ptx = std::str::from_utf8(modules[*index].source()).expect("PTX is text");
        assert!(ptx.contains(".version 7.8\n.target sm_80"), "{ptx}");
        assert!(
            !ptx.contains("libdevice") && !ptx.contains("__nv_"),
            "{ptx}"
        );
        let signatures = ptx_entry_signatures(ptx);
        for stage in &record.stages {
            assert!(
                signatures.contains_key(&stage.entry),
                "{}: no entry {}",
                record.program,
                stage.entry
            );
        }
        assert!(
            ptx.contains("bar.sync") || ptx.contains("shfl.sync"),
            "{}",
            record.program
        );
    }
}

/// A user lane kernel launches through KIR on CUDA: lowered from its emitted
/// body and printed as PTX, its own module; the spanned image keeps the old
/// body, named in `not_yet`.
#[cfg(feature = "device")]
#[test]
fn a_lane_kernel_prints_as_ptx_for_a_cuda_device() {
    let _emitter = crate::device_kernels_cuda::replay::enter();
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(
        &entry,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         @ public\n\
         kernel fill(mut tf32[4] out) {\n\
         \x20   for from out at [i] thread lane let ? {\n\
         \x20       out[[i]] ← 2.0\n\
         \x20   }\n}\n\
         main {\n\
         \x20   mut tf32[4] out ← tf32[4] {}\n\
         \x20   fill(mut out)\n\
         \x20   print out\n}\n",
    )
    .unwrap();
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_lowered_package_mir(&config, &entry, |lowered| {
        let (program, _, _, emissions) = super::super::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
            None,
        )
        .expect("device program")
        .expect("device kernels");
        let emissions: std::collections::BTreeMap<String, radix_kir_lower::KernelEmission> =
            program
                .kernels
                .iter()
                .zip(emissions)
                .map(|(unit, emission)| (unit.entry.clone(), emission))
                .collect();
        let cuda = (
            DeviceClass::Backend(DeviceBackend::Cuda),
            caps(12, 0, 32, 99 * 1024),
        );
        let lanes = |spanned: bool| {
            let mut sink = super::ModuleSink::default();
            let mut out = super::super::kir_lane::kir_lane_units(
                &program.kernels,
                &emissions,
                &lowered.validated.program().functions,
                lowered.validated.validation(),
                &lowered.device_function_metadata,
                radix_kir::Determinism::Bounded,
                cuda,
                spanned,
                None,
                &mut sink,
            )
            .expect("lane units");
            (out.modules, out.isolated) = sink.finish().expect("finish module sink");
            out
        };
        let out = lanes(false);
        assert!(out.not_yet.is_empty(), "{:?}", out.not_yet);
        assert!(out.refused.is_empty(), "{:?}", out.refused);
        let [(_, printed)] = out.units.iter().collect::<Vec<_>>()[..] else {
            panic!("one lane unit expected, got {:?}", out.units.keys());
        };
        for (record, index) in &printed.classes {
            assert_eq!(record.target.0, "nvptx-sm80");
            let ptx = std::str::from_utf8(out.modules[*index].source()).expect("PTX is text");
            assert!(ptx.contains(".target sm_80"), "{ptx}");
            let signatures = ptx_entry_signatures(ptx);
            for stage in &record.stages {
                assert!(signatures.contains_key(&stage.entry), "{ptx}");
            }
        }
        // A spanned launch takes the same lane kernel: its program names the partition's lane
        // window.
        let spanned = lanes(true);
        assert!(spanned.not_yet.is_empty(), "{:?}", spanned.not_yet);
        assert!(spanned.refused.is_empty(), "{:?}", spanned.refused);
        let [(_, printed)] = spanned.units.iter().collect::<Vec<_>>()[..] else {
            panic!(
                "one spanned lane unit expected, got {:?}",
                spanned.units.keys()
            );
        };
        for (record, _) in &printed.classes {
            for stage in &record.stages {
                assert!(
                    matches!(stage.span, radix_kir::StageSpan::SplitLanes { .. }),
                    "{:?}",
                    stage.span
                );
            }
        }
    })
    .expect("the package lowers");
}

/// Lower the package at `entry` and hand its kernel units, emissions, type
/// table and metadata to `run`.
#[cfg(feature = "mir-metal")]
fn with_units_of<R>(
    entry: &std::path::Path,
    run: impl FnOnce(
        &[radix_kir_lower::KernelUnit],
        &std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
        &radix::module::semantic::TypeTable,
        &radix_mir::device::MirDeviceFunctionMetadataMap,
    ) -> R,
) -> R {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_lowered_package_mir(&config, entry, |lowered| {
        let (program, _, _, emissions) = super::super::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
            None,
        )
        .expect("device program")
        .expect("device kernels");
        let emissions = program
            .kernels
            .iter()
            .zip(emissions)
            .map(|(unit, emission)| (unit.entry.clone(), emission))
            .collect();
        run(
            &program.kernels,
            &emissions,
            lowered.validated.validation().types.as_table(),
            &lowered.device_function_metadata,
        )
    })
    .expect("the package lowers")
}

/// Lower the row-norm corpus case.
#[cfg(feature = "mir-metal")]
fn with_row_units<R>(
    run: impl FnOnce(
        &[radix_kir_lower::KernelUnit],
        &std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
        &radix::module::semantic::TypeTable,
        &radix_mir::device::MirDeviceFunctionMetadataMap,
    ) -> R,
) -> R {
    let entry = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../corpus/behavior/row-norm-literal-shape/rms-layer-softmax-at-literal-shapes/main.fab",
    );
    with_units_of(&entry, run)
}

/// Whether `unit` is a row kernel.
#[cfg(feature = "mir-metal")]
fn is_row(unit: &radix_kir_lower::KernelUnit) -> bool {
    use radix_kir_lower::CollectionKernelPlan;
    matches!(
        unit.plan,
        CollectionKernelPlan::RowSoftmax(_)
            | CollectionKernelPlan::CausalMaskedSoftmax(_)
            | CollectionKernelPlan::RmsNormalization(_)
            | CollectionKernelPlan::LayerNormalization(_)
    )
}

/// Every row kernel of the case takes its operands from its own body: the
/// output is the signature's, an RMS norm has its gamma, and the epsilon is
/// the call's, a literal or a scalar resource.
#[cfg(feature = "mir-metal")]
#[test]
fn row_operands_come_from_each_kernels_body() {
    use radix_kir_lower::recipes::{RowEpsilon, row_operands};
    with_row_units(|units, emissions, _, _| {
        let mut literal = 0;
        let mut dynamic = 0;
        for unit in units.iter().filter(|unit| is_row(unit)) {
            let emission = &emissions[&unit.entry];
            let operands = row_operands(emission, &unit.plan)
                .unwrap_or_else(|e| panic!("{}: {e}", unit.entry));
            assert_eq!(operands.output, emission.signature.output.binding);
            match &unit.plan {
                radix_kir_lower::CollectionKernelPlan::RmsNormalization(_) => {
                    assert!(operands.gamma.is_some(), "{}", unit.entry);
                }
                radix_kir_lower::CollectionKernelPlan::RowSoftmax(_) => {
                    assert!(operands.epsilon.is_none() && operands.gamma.is_none());
                }
                _ => {}
            }
            match operands.epsilon {
                Some(RowEpsilon::Literal(value)) => {
                    assert_eq!(value, 1e-5, "{}", unit.entry);
                    literal += 1;
                }
                Some(RowEpsilon::Binding(_)) => dynamic += 1,
                None => {}
            }
        }
        assert!(
            literal >= 1 && dynamic >= 1,
            "{literal} literal, {dynamic} dynamic"
        );
    });
}

/// A body that does more than the row operation (here, a second operation
/// after it) is not the row kernel this lowering takes: it is refused as
/// not lowered yet, so its existing body runs, never a KIR program that
/// drops the extra work. So is a result that does not reach the output.
#[cfg(feature = "mir-metal")]
#[test]
fn a_row_body_with_more_work_or_a_lost_result_is_not_taken() {
    use radix_kir_lower::LowerError;
    use radix_kir_lower::recipes::row_operands;
    use radix_mir::{MirCollectionOp, MirIntrinsic, MirPlaceBase, MirStatementKind};
    with_row_units(|units, emissions, _, _| {
        let unit = units
            .iter()
            .find(|unit| {
                matches!(
                    unit.plan,
                    radix_kir_lower::CollectionKernelPlan::RowSoftmax(_)
                )
            })
            .expect("a softmax kernel");
        let emission = &emissions[&unit.entry];
        // A second collection call in the body.
        let mut extra = emission.clone();
        let block = &mut extra.function.blocks[0];
        let mut call = block
            .statements
            .iter()
            .find(|statement| matches!(statement.kind, MirStatementKind::RuntimeCall { .. }))
            .expect("the row call")
            .clone();
        if let MirStatementKind::RuntimeCall { call, .. } = &mut call.kind {
            call.intrinsic = MirIntrinsic::Collection(MirCollectionOp::TensorAdd);
        }
        block.statements.push(call);
        assert!(matches!(
            row_operands(&extra, &unit.plan),
            Err(LowerError::NotYet { .. })
        ));
        // The result moved somewhere other than the output.
        let mut lost = emission.clone();
        for statement in &mut lost.function.blocks[0].statements {
            if let MirStatementKind::Assign { place, .. } = &mut statement.kind
                && let MirPlaceBase::Local(local) = &mut place.base
            {
                local.0 += 100;
            }
        }
        assert!(matches!(
            row_operands(&lost, &unit.plan),
            Err(LowerError::NotYet { .. })
        ));
    });
}

/// A layer norm with a literal zero epsilon keeps it as a literal: the
/// plan's zero bits also mean a dynamic epsilon, and the call says which.
#[cfg(feature = "mir-metal")]
#[test]
fn a_literal_zero_layer_norm_epsilon_stays_literal() {
    use radix_kir_lower::recipes::{RowEpsilon, row_operands};
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(
        &entry,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         @ kernel\n@ public\n\
         fn layer_zero<size R, size C>(tensor<f32, [R, C]> x, tensor<f32, [C]> g, mut tensor<f32, [R, C]> o) → void {\n\
         \x20   o ⇇ x.layer_norm(axis 1, 0.0, g)\n}\n\n\
         main {\n\
         \x20   let tensor<f32, [4]> g ← tf32[4] {}\n\
         \x20   let tensor<f32, [2, 4]> x ← tf32[2, 4] {}\n\
         \x20   mut tensor<f32, [2, 4]> o ← tf32[2, 4] {}\n\
         \x20   layer_zero(x, g, mut o)\n}\n",
    )
    .unwrap();
    with_units_of(&entry, |units, emissions, _, _| {
        let unit = units
            .iter()
            .find(|unit| {
                matches!(
                    unit.plan,
                    radix_kir_lower::CollectionKernelPlan::LayerNormalization(_)
                )
            })
            .expect("a layer norm kernel");
        let operands = row_operands(&emissions[&unit.entry], &unit.plan).unwrap();
        assert_eq!(operands.epsilon, Some(RowEpsilon::Literal(0.0)));
    });
}

/// A kernel with the scalar after its `mut` output keeps a binding layout the
/// CPU launch can resolve. Lane kernels keep `binding == parameter index` in
/// both orders; row kernels canonicalise the operand order (epsilon before the
/// output) whatever the declaration says, so the CPU launch resolves each KIR
/// stage parameter by its binding name rather than by call-site position.
#[cfg(feature = "mir-metal")]
#[test]
fn both_parameter_orders_keep_a_resolvable_binding_layout() {
    use radix_mir::abi::MirKernelResourceKind;
    with_row_units(|units, emissions, _, _| {
        let mut lane_orders = Vec::new();
        let mut row_orders = Vec::new();
        for unit in units {
            let emission = &emissions[&unit.entry];
            let mut storage: Vec<_> = emission
                .signature
                .resources()
                .filter(|resource| matches!(resource.kind, MirKernelResourceKind::StorageBuffer))
                .collect();
            storage.sort_by_key(|resource| resource.binding);
            let mut bindings: Vec<u32> = unit
                .resources
                .iter()
                .map(|resource| resource.binding.binding)
                .collect();
            bindings.sort_unstable();
            assert_eq!(
                bindings,
                (0..bindings.len() as u32).collect::<Vec<_>>(),
                "{}: resource slots are contiguous",
                unit.entry
            );
            let output = emission.signature.output.binding;
            assert!(
                bindings.contains(&output),
                "{}: output binding {output} is a resource",
                unit.entry
            );
            let names: Vec<Option<&str>> = storage
                .iter()
                .map(|resource| resource.source_name.as_deref())
                .collect();
            if names == [Some("a"), Some("s"), Some("o")] {
                // `lane_scalar_before(a, s, mut o)`.
                for resource in &storage {
                    assert_eq!(
                        Some(resource.binding),
                        resource.source_local.map(|local| local.0),
                        "{}: binding is the parameter index",
                        unit.entry
                    );
                }
                assert_eq!(output, 2, "{}: output parameter", unit.entry);
                lane_orders.push("before");
            } else if names == [Some("a"), Some("o"), Some("s")] {
                // `lane_scalar_after(a, mut o, s)`.
                for resource in &storage {
                    assert_eq!(
                        Some(resource.binding),
                        resource.source_local.map(|local| local.0),
                        "{}: binding is the parameter index",
                        unit.entry
                    );
                }
                assert_eq!(output, 1, "{}: output parameter", unit.entry);
                lane_orders.push("after");
            } else if storage.len() == 4 && output == 3 {
                // A scalar-epsilon row kernel in either declaration order binds
                // every parameter and keeps the output in the last slot.
                let mut locals: Vec<u32> = storage
                    .iter()
                    .filter_map(|r| r.source_local.map(|l| l.0))
                    .collect();
                locals.sort_unstable();
                assert_eq!(
                    locals,
                    [0, 1, 2, 3],
                    "{}: every parameter is bound",
                    unit.entry
                );
                let output_local = storage
                    .iter()
                    .find(|resource| resource.binding == output)
                    .and_then(|resource| resource.source_local)
                    .unwrap_or_else(|| panic!("{}: output has a source", unit.entry));
                // The output keeps parameter index 3 when the scalar is
                // declared before it and 2 when the scalar follows it.
                row_orders.push(if output_local.0 == 2 {
                    "after"
                } else {
                    "before"
                });
            }
        }
        assert_eq!(lane_orders, ["before", "after"], "both lane orders lower");
        assert!(
            row_orders.contains(&"before") && row_orders.contains(&"after"),
            "both row orders lower: {row_orders:?}"
        );
    });
}

/// On a device KIR has a target for, every row kernel of the case is
/// printed and none is refused.
#[cfg(feature = "mir-metal")]
#[test]
fn row_kernels_print_for_an_admitted_device() {
    let _metal_emitter = crate::device_kernels_metal::replay::enter();
    with_row_units(|units, emissions, types, metadata| {
        let metal = DeviceClass::Backend(DeviceBackend::Metal);
        let mut sink = super::ModuleSink::default();
        let mut out = super::kir_row_units(
            units,
            emissions,
            types,
            &[],
            metadata,
            radix_kir::Determinism::Bounded,
            (metal, caps(0, 0, 32, 32 * 1024)),
            None,
            &mut sink,
        )
        .unwrap();
        (out.modules, out.isolated) = sink.finish().expect("finish module sink");
        assert!(out.refused.is_empty(), "{:?}", out.refused);
        assert!(out.units.len() >= 5, "{} units", out.units.len());
        assert!(out.units.values().all(|printed| printed.classes.len() == 3));
        assert_eq!(out.modules.len(), 1);
        let text = String::from_utf8(out.modules[0].source().to_vec()).unwrap();
        assert!(text.contains("precise::exp("), "{text}");
        assert!(text.contains("fast::exp("), "{text}");
        assert!(!text.contains("kir_math_exp("), "{text}");
        assert!(!text.contains("KIR_HELPER_MATH_EXP"), "{text}");
    });
}

/// A device no KIR target admits does not fail the session: each row kernel
/// is refused by name, with the target's reason, and nothing is printed.
#[cfg(feature = "mir-metal")]
#[test]
fn row_kernels_on_a_device_without_a_target_are_refused_one_by_one() {
    with_row_units(|units, emissions, types, metadata| {
        let metal = DeviceClass::Backend(DeviceBackend::Metal);
        let mut sink = super::ModuleSink::default();
        let mut out = super::kir_row_units(
            units,
            emissions,
            types,
            &[],
            metadata,
            radix_kir::Determinism::Bounded,
            (metal, caps(0, 0, 16, 32 * 1024)),
            None,
            &mut sink,
        )
        .unwrap();
        (out.modules, out.isolated) = sink.finish().expect("finish module sink");
        assert!(out.units.is_empty());
        assert!(out.refused.len() >= 5, "{:?}", out.refused);
        for (_, reason) in &out.refused {
            assert!(reason.contains("cannot launch through KIR"), "{reason}");
            assert!(reason.contains("subgroup width 16"), "{reason}");
        }
    });
}

fn acceptance(name: &str) -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join(name)
}

/// The row kernels of the `a1-rungs` package with their wire class records
/// and static spans, by entry; the rest of its kernels (a GEMV, a residual
/// add) are not KIR's.
#[cfg(any(feature = "mir-metal", feature = "kir-amdgcn", feature = "device"))]
fn a1_rungs() -> (
    Vec<radix_mir_fmir::schema::WireKirKernel>,
    Vec<(String, Option<super::super::span_plan::StaticSpan>)>,
) {
    let _metal_emitter = crate::device_kernels_metal::replay::enter();
    use super::super::image::{DeviceImageBackend, device_image_for_lowered};
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_check_lowered_package_mir(
        &config,
        &acceptance("a1-rungs"),
        |lowered| {
            let (image, _, _) = device_image_for_lowered(lowered, DeviceImageBackend::Metal, None)
                .expect("device image builds");
            let units: Vec<radix_kir_lower::KernelUnit> =
                image.kernels.iter().map(|(_, unit)| unit.clone()).collect();
            let types = lowered.validated.validation().types.as_table();
            let records = super::row_wire_records(
                &units,
                &image.emissions,
                types,
                &lowered.device_function_metadata,
            )
            .expect("records print");
            let spans = units
                .iter()
                .map(|unit| {
                    (
                        unit.entry.clone(),
                        super::row_static_span(
                            unit,
                            &image.emissions,
                            types,
                            radix_kir::KernelTier::Default,
                        ),
                    )
                })
                .collect();
            (records, spans)
        },
    )
    .expect("package lowers")
}

/// A row kernel carries its class records for every target a printer is
/// built for: the narrow class selected by width, then the standard class,
/// each splitting the rows by workgroup unit.
#[cfg(feature = "mir-metal")]
#[test]
fn a_row_kernel_publishes_its_class_records_per_target() {
    let (records, _) = a1_rungs();
    let [softmax] = records.as_slice() else {
        panic!("one row kernel expected, got {records:?}");
    };
    // The only kernel of the package KIR launches: its entries are `k<n>`.
    assert_eq!(softmax.entry, "k2");
    let targets: Vec<&str> = softmax
        .targets
        .iter()
        .map(|list| list.classes[0].target.0.as_str())
        .collect();
    assert!(targets.contains(&"metal"), "{targets:?}");
    assert!(targets.is_sorted(), "{targets:?}");
    for list in &softmax.targets {
        radix_kir::check_classes(&list.classes).expect("a checked class list");
        // Narrow, the very-wide class on a GPU target, then standard.
        let gpu = list.classes[0].target.0 != "cranelift" && list.classes[0].target.0 != "wgsl";
        assert_eq!(list.classes.len(), if gpu { 3 } else { 2 });
        assert_ne!(list.classes[0].selection, radix_kir::ClassPredicate::Always);
        for class in &list.classes {
            assert!(
                class.stages.iter().all(|stage| matches!(
                    stage.span,
                    radix_kir::StageSpan::SplitWorkgroups { .. }
                )),
                "{class:?}"
            );
        }
    }
}

/// Static advice reads the row kernel's split from its class programs (the
/// GEMV, the residual add and every other kernel KIR does not launch have
/// none).
#[cfg(any(feature = "mir-metal", feature = "kir-amdgcn", feature = "device"))]
#[test]
fn static_advice_reads_a_row_kernels_split_from_kir() {
    use super::super::span_plan::StaticSpan;
    let (records, spans) = a1_rungs();
    let splits: Vec<&str> = spans
        .iter()
        .filter(|(_, span)| *span == Some(StaticSpan::Splits))
        .map(|(entry, _)| entry.as_str())
        .collect();
    assert_eq!(splits, [records[0].entry.as_str()], "{spans:?}");
    assert!(
        spans
            .iter()
            .all(|(_, span)| matches!(span, None | Some(StaticSpan::Splits))),
        "{spans:?}"
    );
}

/// The row-norm case's device image for `backend`, and what it omitted.
#[cfg(any(feature = "mir-metal", feature = "kir-amdgcn", feature = "device"))]
fn row_images(
    backend: super::super::image::DeviceImageBackend,
) -> (
    super::super::image::DeviceImage,
    Vec<super::super::image::Omission>,
) {
    use super::super::image::device_image_for_lowered;
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let entry = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../corpus/behavior/row-norm-literal-shape/rms-layer-softmax-at-literal-shapes/main.fab",
    );
    crate::test_support::with_check_lowered_package_mir(&config, &entry, |lowered| {
        let (image, omitted, _) =
            device_image_for_lowered(lowered, backend, None).expect("the image builds");
        (image, omitted)
    })
    .expect("package lowers")
}

/// An image admits every row kernel KIR owns without its old body, on every
/// GPU backend: every launch image owns its kernels, so nothing carries an
/// emitter text for them.
#[cfg(any(feature = "mir-metal", feature = "kir-amdgcn", feature = "device"))]
#[test]
fn an_image_admits_the_row_kernels_kir_owns_without_their_old_body() {
    use super::super::image::DeviceImageBackend;
    let mut backends = Vec::new();
    #[cfg(feature = "mir-metal")]
    backends.push(DeviceImageBackend::Metal);
    backends.extend([DeviceImageBackend::Cuda, DeviceImageBackend::Amd]);
    for backend in backends {
        let (image, omitted) = row_images(backend);
        assert!(omitted.is_empty(), "{backend:?}: {omitted:?}");
        let rows: Vec<&str> = image
            .kernels
            .iter()
            .filter(|(_, unit)| {
                matches!(
                    unit.plan,
                    radix_kir_lower::CollectionKernelPlan::RowSoftmax(_)
                        | radix_kir_lower::CollectionKernelPlan::CausalMaskedSoftmax(_)
                        | radix_kir_lower::CollectionKernelPlan::RmsNormalization(_)
                        | radix_kir_lower::CollectionKernelPlan::LayerNormalization(_)
                )
            })
            .map(|(_, unit)| unit.entry.as_str())
            .collect();
        assert!(rows.len() >= 10, "{backend:?}: {} row units", rows.len());
        let mut every: Vec<&str> = image
            .kernels
            .iter()
            .map(|(_, unit)| unit.entry.as_str())
            .collect();
        every.sort_unstable();
        every.dedup();
        let owned: Vec<&str> = image.kir_owned.iter().map(String::as_str).collect();
        assert_eq!(owned, every, "{backend:?}: the image owns every kernel");
        assert!(
            image.artifact.is_empty(),
            "{backend:?}: the image carries no text"
        );
    }
}

/// The Metal row kernels of a program print into one library: the module
/// has each helper once and unique entries, every class of every kernel
/// points at it, and it names the entries its kernels launch by.
#[cfg(feature = "mir-metal")]
#[test]
fn metal_row_classes_share_one_library() {
    let _metal_emitter = crate::device_kernels_metal::replay::enter();
    with_row_units(|units, emissions, types, metadata| {
        let metal = DeviceClass::Backend(DeviceBackend::Metal);
        let mut sink = super::ModuleSink::default();
        let mut out = super::kir_row_units(
            units,
            emissions,
            types,
            &[],
            metadata,
            radix_kir::Determinism::Deterministic,
            (metal, caps(0, 0, 32, 32 * 1024)),
            None,
            &mut sink,
        )
        .unwrap();
        (out.modules, out.isolated) = sink.finish().expect("finish module sink");
        assert_eq!(out.modules.len(), 1);
        assert!(
            out.units
                .values()
                .flat_map(|printed| &printed.classes)
                .all(|(_, module)| *module == 0)
        );
        let text = String::from_utf8(out.modules[0].source().to_vec()).unwrap();
        assert_eq!(text.matches("#include <metal_stdlib>").count(), 1);
        // Helpers and entries once; the deterministic pragma only inside kernels.
        let launches: Vec<&str> = out
            .units
            .values()
            .flat_map(|printed| &printed.classes)
            .flat_map(|(record, _)| record.stages.iter().map(|stage| stage.entry.as_str()))
            .collect();
        let mut unique = launches.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), launches.len(), "entries are unique");
        for entry in &launches {
            assert_eq!(text.matches(&format!("kernel void {entry}(")).count(), 1);
        }
        let kernels = text.matches("kernel void ").count();
        let first_kernel = text.find("kernel void ").unwrap();
        // Each deterministic-mode `radix-kir-math` helper carries one
        // body-scoped pragma, and each deterministic kernel carries one.
        let math_helpers = text[..first_kernel]
            .matches("#define KIR_HELPER_MATH_")
            .count();
        assert!(math_helpers >= 1, "softmax emits at least kir_math_exp");
        assert!(text[first_kernel..].contains("kir_math_exp("), "{text}");
        assert!(!text[first_kernel..].contains("precise::exp("), "{text}");
        assert!(!text[first_kernel..].contains("fast::exp("), "{text}");
        assert_eq!(
            text[..first_kernel]
                .matches("#pragma clang fp contract(off)")
                .count(),
            math_helpers
        );
        assert_eq!(
            text[first_kernel..]
                .matches("#pragma clang fp contract(off)")
                .count(),
            kernels
        );
        for guard in [
            "KIR_HELPER_ORDERED_CLASS",
            "KIR_HELPER_OUTRANKS_MAX",
            "KIR_HELPER_MATH_EXP",
        ] {
            assert_eq!(
                text.matches(&format!("#define {guard}")).count(),
                1,
                "{guard}"
            );
        }
    });
}

/// A program whose every kernel is a row kernel KIR owns still builds an
/// image on every GPU backend: the image text holds no kernel, and every unit
/// is KIR's.
#[cfg(any(feature = "mir-metal", feature = "kir-amdgcn", feature = "device"))]
#[test]
fn an_image_of_only_kir_owned_kernels_has_no_kernel_text() {
    use super::super::image::{DeviceImageBackend, device_image_for_lowered};
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(
        &entry,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         @ kernel\n@ public\n\
         fn layer_zero<size R, size C>(tensor<f32, [R, C]> x, tensor<f32, [C]> g, mut tensor<f32, [R, C]> o) → void {\n\
         \x20   o ⇇ x.layer_norm(axis 1, 0.0, g)\n}\n\n\
         main {\n\
         \x20   let tensor<f32, [4]> g ← tf32[4] {}\n\
         \x20   let tensor<f32, [2, 4]> x ← tf32[2, 4] {}\n\
         \x20   mut tensor<f32, [2, 4]> o ← tf32[2, 4] {}\n\
         \x20   layer_zero(x, g, mut o)\n}\n",
    )
    .unwrap();
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let mut backends = Vec::new();
    #[cfg(feature = "mir-metal")]
    backends.push(DeviceImageBackend::Metal);
    backends.extend([DeviceImageBackend::Cuda, DeviceImageBackend::Amd]);
    for backend in backends {
        crate::test_support::with_check_lowered_package_mir(&config, &entry, |lowered| {
            let (image, omitted, _) =
                device_image_for_lowered(lowered, backend, None).expect("the image builds");
            assert!(omitted.is_empty(), "{backend:?}: {omitted:?}");
            assert_eq!(image.kernels.len(), 1, "{backend:?}");
            assert_eq!(image.kir_owned.len(), 1, "{backend:?}");
            assert!(
                image.artifact.is_empty(),
                "{backend:?}: the image carries no text"
            );
        })
        .expect("package lowers");
    }
}

/// The shared-input GEMV fixture (a shared kernel and two separate products).
#[cfg(feature = "mir-metal")]
fn with_gemv_units<R>(
    run: impl FnOnce(
        &[radix_kir_lower::KernelUnit],
        &std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
        &radix::module::semantic::TypeTable,
        &radix_mir::device::MirDeviceFunctionMetadataMap,
    ) -> R,
) -> R {
    let entry = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../faber-device-tests/tests/device/shared_gemv_fixture.fab");
    with_units_of(&entry, run)
}

/// Every direct GEMV of the fixture takes its operands from its own body:
/// the output is the signature's, and the matrix and vector are two other
/// resources.
#[cfg(feature = "mir-metal")]
#[test]
fn gemv_operands_come_from_each_kernels_body() {
    use radix_kir_lower::gemv_recipe::gemv_operands;
    with_gemv_units(|units, emissions, _, _| {
        let mut taken = 0;
        for unit in units {
            if !matches!(
                unit.plan,
                radix_kir_lower::CollectionKernelPlan::TiledMatMul(_)
            ) {
                continue;
            }
            let emission = &emissions[&unit.entry];
            let operands = gemv_operands(emission, &unit.plan)
                .unwrap_or_else(|e| panic!("{}: {e}", unit.entry));
            assert_eq!(operands.output, emission.signature.output.binding);
            assert_eq!(operands.left, emission.signature.input.binding);
            assert_ne!(operands.right, operands.left);
            taken += 1;
        }
        assert!(taken >= 2, "{taken} direct GEMV kernels");
    });
}

/// A body that does more than the product, or whose result does not reach
/// the output, is not the GEMV this lowering takes: it keeps its existing
/// body, listed by form.
#[cfg(feature = "mir-metal")]
#[test]
fn a_gemv_body_with_more_work_or_a_lost_result_is_not_taken() {
    use radix_kir_lower::LowerError;
    use radix_kir_lower::gemv_recipe::gemv_operands;
    use radix_mir::{MirCollectionOp, MirIntrinsic, MirPlaceBase, MirStatementKind};
    with_gemv_units(|units, emissions, _, _| {
        let unit = units
            .iter()
            .find(|unit| {
                matches!(
                    unit.plan,
                    radix_kir_lower::CollectionKernelPlan::TiledMatMul(_)
                )
            })
            .expect("a matrix product kernel");
        let emission = &emissions[&unit.entry];
        let mut extra = emission.clone();
        let block = &mut extra.function.blocks[0];
        let mut call = block
            .statements
            .iter()
            .find(|statement| matches!(statement.kind, MirStatementKind::RuntimeCall { .. }))
            .expect("the product")
            .clone();
        if let MirStatementKind::RuntimeCall { call, .. } = &mut call.kind {
            call.intrinsic = MirIntrinsic::Collection(MirCollectionOp::TensorAdd);
        }
        block.statements.push(call);
        assert!(matches!(
            gemv_operands(&extra, &unit.plan),
            Err(LowerError::NotYet { .. })
        ));
        let mut lost = emission.clone();
        for statement in &mut lost.function.blocks[0].statements {
            if let MirStatementKind::Assign { place, .. } = &mut statement.kind
                && let MirPlaceBase::Local(local) = &mut place.base
            {
                local.0 += 100;
            }
        }
        assert!(matches!(
            gemv_operands(&lost, &unit.plan),
            Err(LowerError::NotYet { .. })
        ));
    });
}

/// Forms the recipe does not take are listed by name, not lowered: a product
/// whose class is chosen per call, a one-row product, a matrix product.
#[cfg(feature = "mir-metal")]
#[test]
fn forms_the_recipe_does_not_take_are_listed_as_not_yet() {
    use radix_kir_lower::CollectionKernelPlan;
    use radix_kir_lower::kernel_plan::{MatMulClass, MatMulDims};
    with_gemv_units(|units, emissions, types, metadata| {
        let unit = units
            .iter()
            .find(|unit| matches!(unit.plan, CollectionKernelPlan::TiledMatMul(_)))
            .expect("a matrix product kernel");
        // product.rs lowers the rank-one outer update; this mutated fixture
        // can check routing, but cannot name a product form for lowering.
        let mut outer = unit.plan.clone();
        let CollectionKernelPlan::TiledMatMul(plan) = &mut outer else {
            unreachable!()
        };
        plan.dims = MatMulDims::Literal { m: 9, k: 1, n: 1 };
        assert_eq!(
            radix_kir_lower::recipes::recipe_of_plan(&outer),
            Ok(radix_kir_lower::recipes::Recipe::Product)
        );
        let metal = DeviceClass::Backend(DeviceBackend::Metal);
        for (change, form) in [
            (
                MatMulDims::Runtime {
                    class: MatMulClass::Gemv,
                },
                "run-time shaped",
            ),
            (MatMulDims::Literal { m: 1, k: 7, n: 1 }, "one-row"),
            (MatMulDims::Literal { m: 9, k: 7, n: 3 }, "matrix product"),
        ] {
            let mut changed = unit.clone();
            let CollectionKernelPlan::TiledMatMul(plan) = &mut changed.plan else {
                unreachable!()
            };
            plan.dims = change;
            if let MatMulDims::Literal { m, k, n } = change {
                (plan.m, plan.k, plan.n) = (m, k, n);
            }
            let out = super::super::kir_gemv_units(
                &[changed],
                emissions,
                types,
                metadata,
                radix_kir::Determinism::Bounded,
                (metal, caps(0, 0, 32, 32 * 1024)),
                None,
                &mut super::super::ModuleSink::default(),
            )
            .unwrap();
            assert!(out.units.is_empty() && out.refused.is_empty());
            assert_eq!(out.not_yet.len(), 1, "{:?}", out.not_yet);
            assert!(out.not_yet[0].1.contains(form), "{form}: {:?}", out.not_yet);
        }
    });
}

/// On a device KIR has a target for, every GEMV kernel of the fixture is
/// printed, one program each, and none is refused; on a device no target
/// admits each is refused by name.
#[cfg(feature = "mir-metal")]
#[test]
fn gemv_kernels_print_for_an_admitted_device_and_are_refused_for_another() {
    let _metal_emitter = crate::device_kernels_metal::replay::enter();
    with_gemv_units(|units, emissions, types, metadata| {
        let metal = DeviceClass::Backend(DeviceBackend::Metal);
        let print = |width| {
            super::super::kir_gemv_units(
                units,
                emissions,
                types,
                metadata,
                radix_kir::Determinism::Bounded,
                (metal, caps(0, 0, width, 32 * 1024)),
                None,
                &mut super::super::ModuleSink::default(),
            )
            .unwrap()
        };
        let out = print(32);
        assert!(out.refused.is_empty(), "{:?}", out.refused);
        assert!(out.not_yet.is_empty(), "{:?}", out.not_yet);
        // The shared kernel and the four direct products.
        assert!(out.units.len() >= 3, "{} units", out.units.len());
        assert!(out.units.values().all(|printed| printed.classes.len() == 1));
        let refused = print(16);
        assert!(refused.units.is_empty());
        assert!(!refused.refused.is_empty());
        for (_, reason) in &refused.refused {
            assert!(reason.contains("subgroup width 16"), "{reason}");
        }
    });
}

/// A program with row, GEMV and scan kernels prints every KIR kernel of the
/// session into one Metal library: a single module, every class pointing at
/// it, entries unique across the kinds.
#[cfg(feature = "mir-metal")]
#[test]
fn row_and_gemv_kernels_of_a_program_share_one_metal_library() {
    let _metal_emitter = crate::device_kernels_metal::replay::enter();
    use super::super::image::{DeviceImageBackend, device_image_for_lowered};
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_check_lowered_package_mir(
        &config,
        &acceptance("a1-rungs"),
        |lowered| {
            let (image, _, _) = device_image_for_lowered(lowered, DeviceImageBackend::Metal, None)
                .expect("device image builds");
            let units: Vec<radix_kir_lower::KernelUnit> =
                image.kernels.iter().map(|(_, unit)| unit.clone()).collect();
            let types = lowered.validated.validation().types.as_table();
            let device = (
                DeviceClass::Backend(DeviceBackend::Metal),
                caps(0, 0, 32, 32 * 1024),
            );
            let mut sink = super::super::ModuleSink::default();
            let mut out = super::kir_row_units(
                &units,
                &image.emissions,
                types,
                lowered.validated.program().functions.as_slice(),
                &lowered.device_function_metadata,
                radix_kir::Determinism::Bounded,
                device,
                None,
                &mut sink,
            )
            .unwrap();
            let gemv = super::super::kir_gemv_units(
                &units,
                &image.emissions,
                types,
                &lowered.device_function_metadata,
                radix_kir::Determinism::Bounded,
                device,
                None,
                &mut sink,
            )
            .unwrap();
            assert!(!out.units.is_empty() && !gemv.units.is_empty());
            out.absorb(gemv);
            (out.modules, out.isolated) = sink.finish().expect("finish module sink");
            assert_eq!(out.modules.len(), 1);
            let text = String::from_utf8(out.modules[0].source().to_vec()).unwrap();
            assert_eq!(text.matches("#include <metal_stdlib>").count(), 1);
            let mut entries: Vec<&str> = Vec::new();
            for printed in out.units.values() {
                for (record, module) in &printed.classes {
                    assert_eq!(*module, 0);
                    entries.extend(record.stages.iter().map(|stage| stage.entry.as_str()));
                }
            }
            let mut unique = entries.clone();
            unique.sort_unstable();
            unique.dedup();
            assert_eq!(unique.len(), entries.len(), "{entries:?}");
            for entry in entries {
                assert_eq!(text.matches(&format!("kernel void {entry}(")).count(), 1);
            }
        },
    )
    .expect("package lowers");
}

/// A one-stage lane copy of `elem` cells, built for `target`.
#[cfg(any(feature = "mir-metal", feature = "device"))]
fn lane_copy(elem: radix_kir::ScalarType, target: &radix_kir::Target) -> radix_kir::Program {
    use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
    use radix_kir::param::Access;
    use radix_kir::{KernelTier, Launch, Size};
    let mut k = KernelBuilder::new("copy");
    k.lane_domain();
    let src = k.buffer("src", elem, Access::Read);
    let dst = k.buffer("dst", elem, Access::Write);
    let i = k.bind(expr::add(
        expr::mul(expr::group_x(), expr::group_size_x()),
        expr::thread_x(),
    ));
    k.store(dst.at(i.clone()), src.load(i));
    let mut p = ProgramBuilder::new("copy", target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(4), Size::lit(1)));
    p.build()
}

/// A target whose capability check refuses a program (`f64` on Metal) has no class list for the
/// kernel, and that is not an error: the build goes on with the other targets.
#[cfg(feature = "mir-metal")]
#[test]
fn a_target_that_lacks_a_type_has_no_wire_list_and_no_error() {
    let _metal_emitter = crate::device_kernels_metal::replay::enter();
    use radix_kir::{ScalarType, Target};
    let metal = Target::metal();
    let f64_copy = lane_copy(ScalarType::F64, &metal);
    assert!(
        super::wire_class_list(&[f64_copy], &metal, "copy")
            .expect("a capability refusal is not a defect")
            .is_none()
    );
    let f32_copy = lane_copy(ScalarType::F32, &metal);
    let list = super::wire_class_list(&[f32_copy], &metal, "copy")
        .expect("an f32 copy prints")
        .expect("and has a list");
    assert_eq!(list.classes.len(), 1);
}

/// A KIR unit launches its own printed stage names, so the image's entry
/// spellings do not cover them. Each printed stage is credited to the source
/// of the unit that owns it, not to a name guessed from the spelling.
#[test]
fn kir_stage_entries_keep_their_owning_units_source() {
    let mut sources = std::collections::BTreeMap::from([("k17".to_owned(), "integra".to_owned())]);
    let printed = vec![
        ("k17".to_owned(), vec!["k17.partials", "k17.combine"]),
        ("k18".to_owned(), vec!["k18.partials"]),
    ];
    crate::session::add_stage_sources(
        &mut sources,
        printed
            .iter()
            .map(|(unit, stages)| (unit, stages.iter().copied())),
    );
    assert_eq!(
        sources.get("k17.partials").map(String::as_str),
        Some("integra")
    );
    assert_eq!(
        sources.get("k17.combine").map(String::as_str),
        Some("integra")
    );
    // The owning unit's own source is not replaced.
    assert_eq!(sources.get("k17").map(String::as_str), Some("integra"));
    // A unit with no source in the map is not guessed at.
    assert!(!sources.contains_key("k18.partials"));
}

#[test]
fn no_stage_evidence_does_not_establish_a_split() {
    use super::super::span_plan::StaticSpan;

    assert_eq!(
        super::static_span_of_stages(std::iter::empty::<&radix_kir::StageSpan>()),
        StaticSpan::First(super::super::session_dispatch::span_fallback(
            radix_kir::SpanReason::Unstated,
        ))
    );
}

#[test]
fn absorb_keeps_reduction_tail_provenance_by_entry() {
    let mut units = super::KirRowUnits::default();
    units.reduction_tails.insert("first".into(), 1);
    let mut other = super::KirRowUnits::default();
    other.reduction_tails.insert("second".into(), 4);
    units.absorb(other);
    assert_eq!(units.reduction_tails.get("first"), Some(&1));
    assert_eq!(units.reduction_tails.get("second"), Some(&4));
    assert_eq!(units.reduction_tails.get("untailored"), None);
}

#[cfg(feature = "device")]
#[test]
fn cuda_module_sink_reuses_verified_capabilities_across_programs() {
    let _emitter = crate::device_kernels_cuda::replay::enter();
    use radix_kir::{Determinism, KernelTier, ScalarType, Size, Target};
    use radix_kir_lower::row_stats::{Epsilon, RowKind, RowParam, RowStatSpec, build_classes};
    let spec = RowStatSpec {
        name: "rms".into(),
        kind: RowKind::RmsNorm,
        params: vec![
            RowParam::Input("b0".into(), ScalarType::F32),
            RowParam::Gamma("b1".into(), ScalarType::F32),
            RowParam::Output("b2".into(), ScalarType::F32),
        ],
        rows: Size::lit(8),
        width: Size::lit(4096),
        epsilon: Some(Epsilon::Literal(1e-5)),
        scale: None,
        determinism: Determinism::Bounded,
    };
    let target = Target::nvptx_sm80();
    let programs = build_classes(&spec, &target, KernelTier::Default).expect("build CUDA classes");
    assert!(
        programs.len() > 1,
        "expected multi-program CUDA session, got {}",
        programs.len()
    );

    // Baseline standalone invocations validate identical output and dispatch metadata.
    let mut standalone_outputs = Vec::new();
    for program in &programs {
        let printed =
            crate::device_kernels_cuda::print(program, &target).expect("standalone CUDA print");
        let record = radix_kir::DispatchRecord::new(program, &printed).expect("dispatch record");
        standalone_outputs.push((
            printed.artifact.text().expect("PTX text").to_owned(),
            record,
        ));
    }

    // Two independent sessions must each run capabilities once (no global cache leak).
    let expected_emits = u64::try_from(programs.len()).expect("program count fits u64");
    for _ in 0..2 {
        let mut sink = super::ModuleSink::default();
        let records =
            super::print_programs(&programs, &target, &mut sink, None).expect("session print");
        let (modules, isolated, metrics) = sink.finish_with_metrics().expect("finish sink");
        assert!(isolated.is_empty());
        assert_eq!(metrics.capability_processes, 1);
        assert_eq!(metrics.emit_processes, expected_emits);
        assert_eq!(metrics.emit_batch_sizes.get(&1), Some(&expected_emits));
        assert_eq!(modules.len(), standalone_outputs.len());
        for ((record, idx), (expected_ptx, expected_record)) in
            records.iter().zip(&standalone_outputs)
        {
            assert_eq!(record, expected_record);
            assert_eq!(
                std::str::from_utf8(modules[*idx].source()).expect("PTX utf8"),
                expected_ptx
            );
        }
    }
}

#[cfg(feature = "mir-metal")]
#[test]
fn metal_module_sink_reuses_verified_capabilities_including_finalization() {
    let _metal_emitter = crate::device_kernels_metal::replay::enter();
    use super::super::image::{DeviceImageBackend, device_image_for_lowered};
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_check_lowered_package_mir(
        &config,
        &acceptance("a1-rungs"),
        |lowered| {
            let (image, _, _) = device_image_for_lowered(lowered, DeviceImageBackend::Metal, None)
                .expect("device image builds");
            let units: Vec<radix_kir_lower::KernelUnit> =
                image.kernels.iter().map(|(_, unit)| unit.clone()).collect();
            let types = lowered.validated.validation().types.as_table();
            let device = (
                DeviceClass::Backend(DeviceBackend::Metal),
                caps(0, 0, 32, 32 * 1024),
            );
            let mut baseline_msl: Option<Vec<u8>> = None;
            let mut baseline_entries: Option<Vec<String>> = None;
            let mut baseline_isolated: Option<
                std::collections::BTreeMap<String, radix_device_core::runtime::ModuleSource>,
            > = None;

            // Two independent sessions must each run capabilities once across all
            // row + GEMV per-program prints AND `emit_module` finalization, while
            // leaving emit counts unchanged.
            for _ in 0..2 {
                let mut sink = super::super::ModuleSink::default();
                let mut out = super::kir_row_units(
                    &units,
                    &image.emissions,
                    types,
                    lowered.validated.program().functions.as_slice(),
                    &lowered.device_function_metadata,
                    radix_kir::Determinism::Bounded,
                    device,
                    None,
                    &mut sink,
                )
                .expect("row units print");
                let gemv = super::super::kir_gemv_units(
                    &units,
                    &image.emissions,
                    types,
                    &lowered.device_function_metadata,
                    radix_kir::Determinism::Bounded,
                    device,
                    None,
                    &mut sink,
                )
                .expect("gemv units print");
                assert!(!out.units.is_empty() && !gemv.units.is_empty());
                out.absorb(gemv);
                let class_count = out.prepared_class_programs();
                assert!(class_count > 1, "expected multi-program Metal session");
                assert_eq!(sink.metrics().capability_processes, 1);
                assert_eq!(sink.metrics().emit_processes, class_count);

                let (modules, isolated, metrics) =
                    sink.finish_with_metrics().expect("finish Metal sink");
                assert_eq!(metrics.capability_processes, 1);
                assert_eq!(metrics.emit_processes, class_count + 1);
                assert_eq!(metrics.emit_batch_sizes.get(&1), Some(&class_count));
                assert_eq!(metrics.emit_batch_sizes.get(&class_count), Some(&1));

                assert_eq!(modules.len(), 1);
                if let Some(expected_msl) = &baseline_msl {
                    assert_eq!(modules[0].source(), expected_msl.as_slice());
                    assert_eq!(
                        modules[0].entries(),
                        baseline_entries.as_deref().unwrap_or(&[])
                    );
                    assert_eq!(
                        Some(&isolated),
                        baseline_isolated.as_ref(),
                        "isolated modules must match across sessions"
                    );
                } else {
                    baseline_msl = Some(modules[0].source().to_vec());
                    baseline_entries = Some(modules[0].entries().to_vec());
                    baseline_isolated = Some(isolated);
                }
            }
        },
    )
    .expect("package lowers");
}
