//! Runtime-sized broadcast reads flow through lowering into the placement policy.

use crate::span_plan;
use radix_hir::LibraryRegistry;
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
};
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
use radix_target::Target;

#[test]
fn generic_gather_placement_from_source() {
    let text = include_str!("../../../corpus/device/c4-rank1-halo-narrow/src/main.fab");
    let source = crate::faber_body_without_console(text);
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&source, &pack));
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
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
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
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("MIR lowering");
    let (program, _, emissions) = build_device_program_with_emissions(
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
    let (unit, emission) = program
        .kernels
        .iter()
        .zip(&emissions)
        .find(|(unit, _)| {
            lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|f| f.id == unit.function)
                .and_then(|f| f.name)
                .is_some_and(|name| lowered.interner.resolve(name) == "pin")
        })
        .expect("generic pin kernel");
    let radix_kir_lower::CollectionKernelPlan::LaneGrid {
        source_resource,
        rank,
        nested_workgroup,
        ..
    } = &unit.plan
    else {
        panic!("not a lane grid")
    };
    let context = lowered.validated.validation();
    let kernel = radix_kir_lower::lane::LaneKernel {
        name: &unit.entry,
        function: &emission.function,
        signature: &emission.signature,
        context,
        domain: Some(*source_resource),
        rank: *rank,
        nested_workgroup: *nested_workgroup,
        functions: &lowered.validated.program().functions,
        recoverable: &[],
        checked_slots: &[],
    };
    let kir = radix_kir_lower::lane::lower_spanned_lane_kernel(
        &kernel,
        &radix_kir::Target::nvptx_sm80(),
        radix_kir::KernelTier::Default,
        radix_kir::Determinism::Bounded,
    )
    .expect("lane lowering");
    let radix_kir::StageSpan::SplitLanes { reads, .. } = &kir.stages[0].span else {
        panic!("not split")
    };
    let read = reads
        .iter()
        .find(|r| r.target == radix_kir::WriteTarget::Buffer("b0".into()))
        .expect("input read");
    assert!(
        read.relative.is_none(),
        "broadcast is not lane-local: {read:?}"
    );
    let (_, length) = read.absolute.as_ref().expect("absolute broadcast bound");
    assert!(
        length.literal().unwrap().unwrap() > 65536,
        "expected conservative bound: {read:?}"
    );
    let writer = program
        .kernels
        .iter()
        .find(|candidate| {
            lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|f| f.id == candidate.function)
                .and_then(|f| f.name)
                .is_some_and(|name| lowered.interner.resolve(name) == "fill")
        })
        .expect("fill kernel");
    assert_eq!(writer.resources[1].buffer.id, unit.resources[0].buffer.id);
    let writer_origins = [(
        1,
        radix_device_core::runtime::InlineWord {
            argument: 3,
            offset_bytes: 0,
        },
    )];
    let origins = [(
        0,
        radix_device_core::runtime::InlineWord {
            argument: 3,
            offset_bytes: 0,
        },
    )];
    let windows = [(0, read.clone())];
    let kernels = [
        span_plan::PlacementKernel {
            name: "fill",
            unit: writer,
            span: span_plan::StaticSpan::Splits,
            slab_origins: &writer_origins,
            rows_per_workgroup: None,
            read_windows: None,
        },
        span_plan::PlacementKernel {
            name: "pin",
            unit,
            span: span_plan::StaticSpan::Splits,
            slab_origins: &origins,
            rows_per_workgroup: None,
            read_windows: Some(&windows),
        },
    ];
    for partitions in [2, 4, 8] {
        let plan = span_plan::PlacementPlan::build(
            &kernels,
            &[],
            |_| true,
            span_plan::PlacementLimits {
                min_budget: Some(2_000_000),
                partitions,
            },
        );
        let buffer = plan.buffer(unit.resources[0].buffer.id).unwrap();
        assert_eq!(
            buffer.verdict,
            span_plan::Verdict::Slab {
                align_rows: 1,
                halo_bytes: 0
            }
        );
        assert!(
            matches!(
                plan.chosen_layout(buffer, 16384, 65536, 0, true),
                span_plan::ChosenLayout::Replica { .. }
            ),
            "{partitions}: {buffer:?}"
        );
    }
}
