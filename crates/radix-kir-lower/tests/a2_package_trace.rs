//! Trace the A2 package through decomposition before selecting spanned lanes.

/// Matches `radix_device_core::runtime::BUFFER_BINDING_ALIGNMENT_BYTES` without
/// coupling compiler-lowering tests to the staged `device/` runtime crate.
const BUFFER_BINDING_ALIGNMENT_BYTES: u32 = 16;

use radix_module::{Config, Diagnostic, Target};
use radix_program::{
    analyze::AnalysisSeams,
    discovery::PackageSpec,
    library::{LibraryInterfaceCache, LibraryResolver},
};
use radix_program_mir::{DeviceManifestConfig, MirSeams, PreparedPackageMir};
use std::path::Path;

fn locale(
    _: &Path,
    _: Option<&str>,
) -> Result<Option<radix_module::locale::LocalePack>, Box<Diagnostic>> {
    Ok(Some(
        radix_module::locale::LocalePack::from_toml_path(
            radix_module::locale::workspace_locale_pack_path("en"),
        )
        .unwrap(),
    ))
}
fn manifest(_: &PackageSpec) -> Result<(), Box<Diagnostic>> {
    Ok(())
}
fn resolver(config: &Config, _: &Path) -> Result<LibraryResolver, Vec<Diagnostic>> {
    Ok(LibraryResolver::with_optional_home(
        config.library_home.clone(),
    ))
}
fn target(config: &Config, _: &Path) -> Result<Target, Box<Diagnostic>> {
    Ok(config.target)
}
fn cache(config: &Config) -> LibraryInterfaceCache {
    LibraryInterfaceCache::with_config(config).with_locale_loader(locale)
}
fn device(_: &Path) -> Result<DeviceManifestConfig, Vec<Diagnostic>> {
    Ok(DeviceManifestConfig::default())
}
fn section(
    _: &PreparedPackageMir<'_>,
    _: &radix_mir_lower::lower::LoweredMirUnit<'_>,
    _: &Path,
) -> Result<Option<radix_mir_fmir::FmirDeviceSection>, Vec<Diagnostic>> {
    Ok(None)
}

fn stub_printed(program: &radix_kir::Program) -> radix_kir::printer::Printed {
    use radix_kir::printer::{Artifact, Binding, BindingSource, Printed, PrintedStage};
    let stages = program
        .stages
        .iter()
        .map(|stage| {
            let bindings = stage
                .kernel()
                .map(|k| {
                    k.params
                        .iter()
                        .filter_map(|p| match p {
                            radix_kir::Param::Buffer {
                                name,
                                elem,
                                access,
                                align,
                            } => Some(BindingSource::Param(radix_kir::BoundParam::Buffer {
                                name: name.clone(),
                                elem: elem.clone(),
                                access: *access,
                                align: *align,
                            })),
                            _ => None,
                        })
                        .enumerate()
                        .map(|(slot, source)| Binding {
                            slot: slot as u32,
                            source,
                        })
                        .collect()
                })
                .unwrap_or_default();
            PrintedStage {
                entry: stage.name().to_owned(),
                launch: stage.launch.clone(),
                bindings,
            }
        })
        .collect();
    Printed {
        artifact: Artifact::Text(String::new()),
        stages,
        extent_map: program.extent_map.clone(),
        scratch: program.scratch.clone(),
    }
}

#[test]
fn a2_package_decomposition_trace() {
    use radix_kir_lower::device_program::{
        DeviceProgramBuildError, DeviceProgramBuildOptions, DeviceProgramLifetime,
        build_device_program_with_emissions,
    };
    let seams = MirSeams {
        analysis: AnalysisSeams {
            locale_loader: locale,
            manifest_validator: manifest,
            resolver_for_package: resolver,
        },
        executed_lane_target: target,
        library_cache_for_config: cache,
        device_config_for_input: device,
        device_section_builder: section,
        toolchain_version: "test",
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device");
    let config = Config::default().with_target(Target::MirClif);
    radix_program_mir::with_check_lowered_package_mir(&config, &root.join("a2-flood-stencil"), &seams, |lowered| {
        let build = |metadata: &_| build_device_program_with_emissions(&lowered.validated, &lowered.interner, &lowered.companions, None, DeviceProgramLifetime::SingleRun, metadata, &DeviceProgramBuildOptions::default(), None);
        let advance = lowered.validated.program().functions.iter().find(|f| f.name.is_some_and(|n| lowered.interner.resolve(n) == "advance")).unwrap();
        let advance_ids = [advance.id].into_iter().collect();
        let folded_advance = radix_kir_lower::fold_validated_device_program(&lowered.validated, &advance_ids).unwrap();
        let advance = folded_advance.program().functions.iter().find(|f| f.id == advance.id).unwrap();
        let signature = radix_mir::abi::MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(advance, folded_advance.validation(), &lowered.interner);
        assert!(!radix_mir::abi::MirKernelSignature::is_single_lane_form(advance, folded_advance.validation()));
        let error = signature.unwrap_err();
        assert_eq!(error.issue, "mir_abi_error");
        assert!(!radix_kir_lower::kernel_decomposition::requires_static_expansion(advance));
        let error = radix_kir_lower::kernel_decomposition::decompose_kernel_function(advance, folded_advance.validation()).unwrap_err();
        assert!(error.args.iter().any(|(key, value)| *key == "issue" && value == "kernel_range_control_flow_unsupported"));
        assert!(error.args.iter().any(|(key, value)| *key == "reason" && value == "projected_read"));
        // The documented single-lane expectation first diverges at whole-function ABI
        // synthesis: it refuses before decomposition and before any span selection.
        let Err(DeviceProgramBuildError::Decomposition { function, reason, detail }) = build(&lowered.device_function_metadata) else { panic!("expected advance decomposition refusal") };
        assert_eq!(function, advance.id);
        assert_eq!(reason.as_deref(), Some("projected_read"));
        assert!(detail.contains("projected storage in a decomposed loop"), "{detail}");
        let displayed = DeviceProgramBuildError::Decomposition { function, reason, detail: detail.clone() }.to_string();
        assert!(displayed.contains("reason: projected_read"), "{displayed}");
        let without_reason = DeviceProgramBuildError::Decomposition { function, reason: None, detail }.to_string();
        assert!(!without_reason.contains("reason:"), "{without_reason}");
        let wave = lowered.validated.program().functions.iter().find(|f| f.name.is_some_and(|n| lowered.interner.resolve(n) == "wave_speed")).unwrap();
        let mut metadata = lowered.device_function_metadata.clone();
        metadata.retain(|id, _| *id == wave.id);
        let (program, _, emissions) = build(&metadata).unwrap();
        let kernel_ids = program.kernels.iter().map(|unit| unit.function).collect();
        let folded = radix_kir_lower::fold_validated_device_program(&lowered.validated, &kernel_ids).unwrap();
        let (unit, emission) = program.kernels.iter().zip(&emissions).find(|(unit, _)| unit.function == wave.id).unwrap();
        assert!(matches!(unit.plan, radix_kir_lower::CollectionKernelPlan::GridReduce { .. }));
        let form = radix_kir_lower::grid_recipe::grid_form(emission, &unit.plan, &folded.program().functions, folded.validation()).unwrap();
        let radix_kir_lower::grid_recipe::GridForm::Whole(operands) = form else { panic!("wave_speed: expected whole reduction") };
        let elems = radix_kir_lower::profile_resources::lane_resource_elems(unit, folded.validation().types.as_table());
        let target = radix_kir::Target::nvptx_sm80();
        let programs = radix_kir_lower::grid_recipe::lower_grid_kernel(&unit.entry, &operands, &elems, &target, metadata[&wave.id].tier, radix_kir::Determinism::Bounded).unwrap();
        assert!(!programs.is_empty());
        let kir = &programs[0];
        assert!(!kir.stages.is_empty());
        assert!(!matches!(kir.stages[0].span, radix_kir::StageSpan::SplitLanes { .. }));
        radix_kir::validate(kir, &target).unwrap();
        let printed = stub_printed(kir);
        let record = radix_kir::record::DispatchRecord::new(kir, &printed).unwrap();
        assert!(!record.stages[0].no_buffer_reads, "missing lane reads is not a no-reads proof");
        for (name, decomposition_reason, reads_expected) in [
            ("stage1", "projected_read", None),
            ("stage2", "projected_read", None),
            ("potential", "projected_read", None),
            ("init_state", "unsupported_value", Some(2)),
            ("depth_plane", "unsupported_value", Some(0)),
        ] {
            let function = lowered.validated.program().functions.iter().find(|f| f.name.is_some_and(|n| lowered.interner.resolve(n) == name)).unwrap();
            // A manual decomposition of a lane body is not the constructor's lane route.
            let error = radix_kir_lower::kernel_decomposition::decompose_kernel_function(function, lowered.validated.validation()).unwrap_err();
            assert!(error.args.iter().any(|(key, value)| *key == "issue" && value == "kernel_range_control_flow_unsupported"), "{name}: {error:?}");
            assert!(error.args.iter().any(|(key, value)| *key == "reason" && value == decomposition_reason), "{name}: {error:?}");
            assert!(!radix_kir_lower::kernel_decomposition::requires_static_expansion(function), "{name}");
            let mut metadata = lowered.device_function_metadata.clone();
            metadata.retain(|id, _| *id == function.id);
            let (program, _, emissions) = build(&metadata).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            let kernel_ids = program.kernels.iter().map(|unit| unit.function).collect();
            let folded = radix_kir_lower::fold_validated_device_program(&lowered.validated, &kernel_ids).unwrap();
            let units: Vec<_> = program.kernels.iter().zip(&emissions).filter(|(u,_)| u.function == function.id).collect();
            assert_eq!(units.len(), 1, "{name}: constructor must retain the lane body");
            let (unit, emission) = units[0];
            let radix_kir_lower::CollectionKernelPlan::LaneGrid {source_resource, rank, nested_workgroup, group_outer_axes: None, head_axes} = &unit.plan else { panic!("{name}: {:?}", unit.plan) };
            assert!(head_axes.is_empty());
            let (recoverable, checked_slots) = radix_kir_lower::profile::fault_slots(unit, emission, folded.validation());
            let kernel = radix_kir_lower::lane::LaneKernel { name: &unit.entry, function: &emission.function, signature: &emission.signature, context: folded.validation(), domain: *source_resource, rank: *rank, nested_workgroup: *nested_workgroup, functions: &folded.program().functions, recoverable: &recoverable, checked_slots: &checked_slots };
            let row = metadata.get(&function.id).unwrap();
            let prelaunch = row.prelaunch.and_then(|id| folded.program().functions.iter().find(|f| f.id == id));
            let target = radix_kir::Target::nvptx_sm80();
            let result = radix_kir_lower::lane::lower_spanned_lane_kernel_with_prelaunch_and_buffer_alignment(&kernel, prelaunch, &target, row.tier, radix_kir::Determinism::Bounded, BUFFER_BINDING_ALIGNMENT_BYTES);
            if let Some(count) = reads_expected {
                let kir = result.unwrap_or_else(|e| panic!("{name}: {e:?}"));
                assert_eq!(kir.stages.len(), 1, "{name}: zero stages is not an empty read projection");
                let radix_kir::StageSpan::SplitLanes { reads, .. } = &kir.stages[0].span else { panic!("{name}: no stated lane reads") };
                assert_eq!(reads.len(), count, "{name}");
                radix_kir::validate(&kir, &target).unwrap();
                let printed = stub_printed(&kir);
                let record = radix_kir::record::DispatchRecord::new(&kir, &printed).unwrap();
                assert!(!record.stages[0].no_buffer_reads, "{name}: empty projection is not a no-reads proof");
            } else {
                let error = result.expect_err("unspanned validation must refuse before span selection");
                assert!(error.to_string().contains("WideIntegerCarrier"), "{name}: {error:?}");
            }
        }
    }).unwrap_or_else(|e| panic!("A2 package: {e:?}"));
}
