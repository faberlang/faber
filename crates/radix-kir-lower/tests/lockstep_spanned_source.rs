//! Real source to windowed KIR oracle regression for aligned lane heads.
use radix_hir::LibraryRegistry;
use radix_kir::ir::StorePolicy;
use radix_kir::{Determinism, KernelTier, ScalarType, StageSpan, Target as KirTarget};
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
};
use radix_kir_lower::lane::{
    LANE_WINDOW, LaneKernel, lower_lane_head_kernel, lower_spanned_lane_head_kernel,
};
use radix_kir_oracle::{Buffer, Memory, Value};
use radix_mir_lower::lower::{LoweredMirUnit, MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
use radix_target::Target;

fn with_lowered_source<R>(source: &str, f: impl FnOnce(&LoweredMirUnit<'_>) -> R) -> R {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "semantic: {:?}", analysis.diagnostics);
    let libraries = LibraryRegistry::default();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().unwrap(),
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &FunctionFactTable::default(),
        resolved_uses: &ResolvedUseIndex::default(),
        qualified_identities: &QualifiedIdentityTable::default(),
        package_import_identities: None,
        provenance: &FunctionProvenanceTable::default(),
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &DisplayTokens::latin(),
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("MIR lowering");
    f(&lowered)
}

#[test]
fn aligned_heads_split_and_keep_all_cells_including_tail() {
    let source =
        include_str!("../../../corpus/behavior/device-programs/lockstep-spanned-lanes/main.fab")
            .split_once("+++ faber\n")
            .unwrap()
            .1;
    with_lowered_source(source, |lowered| {
        let (device, _, emissions) = build_device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            None,
            DeviceProgramLifetime::SingleRun,
            &lowered.device_function_metadata,
            &DeviceProgramBuildOptions::default(),
            None,
        )
        .expect("device program");
        assert_eq!(device.kernels.len(), 2);
        for (unit, emission) in device.kernels.iter().zip(&emissions) {
            let CollectionKernelPlan::LaneGrid {
                source_resource,
                rank,
                head_axes,
                nested_workgroup,
                ..
            } = &unit.plan
            else {
                panic!("lane grid")
            };
            assert!(!head_axes.is_empty());
            let name = lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|f| f.id == unit.function)
                .unwrap()
                .name
                .unwrap();
            let n = if lowered.interner.resolve(name) == "add_tail" {
                521
            } else {
                512
            };
            let kernel = LaneKernel {
                name: &unit.entry,
                function: &emission.function,
                signature: &emission.signature,
                context: lowered.validated.validation(),
                domain: Some(*source_resource),
                rank: *rank,
                nested_workgroup: *nested_workgroup,
                functions: &lowered.validated.program().functions,
                recoverable: &[],
                checked_slots: &[],
            };
            for target in [KirTarget::metal(), KirTarget::cranelift()] {
                let plain = lower_lane_head_kernel(
                    &kernel,
                    None,
                    &target,
                    KernelTier::Default,
                    Determinism::Bounded,
                    1,
                    head_axes,
                )
                .unwrap();
                let split = lower_spanned_lane_head_kernel(
                    &kernel,
                    None,
                    &target,
                    KernelTier::Default,
                    Determinism::Bounded,
                    1,
                    head_axes,
                )
                .unwrap();
                assert!(
                    matches!(split.stages[0].span, StageSpan::SplitLanes { .. }),
                    "{:?}",
                    split.stages[0].span
                );
                let mut a = Buffer::zeroed(ScalarType::F32, n);
                let mut b = Buffer::zeroed(ScalarType::F32, n);
                for i in 0..n {
                    a.write(i as i128, &Value::F32(i as f32), StorePolicy::Plain)
                        .unwrap();
                    b.write(i as i128, &Value::F32(1.0), StorePolicy::Plain)
                        .unwrap();
                }
                let input = Memory::new()
                    .with_buffer("b0", a)
                    .with_buffer("b1", b)
                    .with_buffer("b2", Buffer::zeroed(ScalarType::F32, n))
                    .with_extent("b0", 0, n as u64)
                    .with_extent("b1", 0, n as u64)
                    .with_extent("b2", 0, n as u64);
                let mut whole = input.clone();
                assert_eq!(
                    radix_kir_oracle::run_legalized(&plain, &target, &mut whole)
                        .unwrap()
                        .fault,
                    None
                );
                let mut partitioned = input;
                for part in 0..4 {
                    let start = (n * part / 4) as u32;
                    let end = (n * (part + 1) / 4) as u32;
                    partitioned
                        .ranges
                        .insert(LANE_WINDOW.to_owned(), (start, end));
                    assert_eq!(
                        radix_kir_oracle::run_legalized(&split, &target, &mut partitioned)
                            .unwrap()
                            .fault,
                        None
                    );
                    for i in 0..n {
                        let expected = if i < end as usize {
                            (i + 1) as f32
                        } else {
                            0.0
                        };
                        assert_eq!(
                            partitioned.buffer("b2").unwrap().read(i as i128).unwrap(),
                            Value::F32(expected),
                            "window {part}, index {i}"
                        );
                    }
                }
                for i in 0..n {
                    assert_eq!(
                        whole.buffer("b2").unwrap().read(i as i128).unwrap(),
                        Value::F32((i + 1) as f32)
                    );
                    assert_eq!(
                        partitioned.buffer("b2").unwrap().read(i as i128).unwrap(),
                        Value::F32((i + 1) as f32)
                    );
                }
            }
        }
    });
}
