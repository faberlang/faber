//! Lowered warp-tiled loops flow through read-window and placement analysis.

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
fn tiled_placement_from_source() {
    let source = include_str!("tiled_source.fab");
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
    let mut lowered_kernels = Vec::new();
    for (name, bytes) in [("part", 512), ("combine", 64)] {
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
                    .is_some_and(|n| lowered.interner.resolve(n) == name)
            })
            .expect("kernel");
        let radix_kir_lower::CollectionKernelPlan::LaneGrid {
            source_resource,
            rank,
            nested_workgroup,
            ..
        } = &unit.plan
        else {
            panic!("not lane grid: {:?}", unit.plan)
        };
        let kernel = radix_kir_lower::lane::LaneKernel {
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
        let kir = radix_kir_lower::lane::lower_spanned_lane_kernel(
            &kernel,
            &radix_kir::Target::nvptx_sm80(),
            radix_kir::KernelTier::Default,
            radix_kir::Determinism::Bounded,
        )
        .expect("lane lowering");
        let reads = radix_kir::lane_read_windows(&kir.stages[0]);
        let read = reads
            .iter()
            .find(|r| r.target == radix_kir::WriteTarget::Buffer("b0".into()))
            .unwrap_or_else(|| panic!("{name}: {reads:?}\n{kir:#?}"));
        let rel = read
            .relative
            .as_ref()
            .unwrap_or_else(|| panic!("{name}: {read:?}\n{kir:#?}"));
        assert_eq!(
            (
                rel.bytes_per_unit.literal().unwrap(),
                rel.before_bytes.literal().unwrap(),
                rel.after_bytes.literal().unwrap(),
                rel.align_rows
            ),
            (Some(bytes), Some(0), Some(0), 32)
        );
        let mut origins = Vec::new();
        for (argument, param) in kir.stages[0].params().iter().enumerate() {
            match param {
                radix_kir::Param::SlabOrigin { buffer } => origins.push((
                    buffer[1..].parse().unwrap(),
                    radix_device_core::runtime::InlineWord {
                        argument,
                        offset_bytes: 0,
                    },
                )),
                radix_kir::Param::Constants { slots, .. } => {
                    for (index, slot) in slots.iter().enumerate() {
                        if let radix_kir::param::ConstantSlot::SlabOrigin { buffer } = slot {
                            origins.push((
                                buffer[1..].parse().unwrap(),
                                radix_device_core::runtime::InlineWord {
                                    argument,
                                    offset_bytes: radix_kir::param::constant_slot_offset(
                                        slots, index,
                                    )
                                    .unwrap()
                                        as usize,
                                },
                            ));
                        }
                    }
                }
                _ => {}
            }
        }
        let radix_kir::StageSpan::SplitLanes {
            reads: stated,
            lanes: radix_kir::Size::Extent { .. },
            ..
        } = &kir.stages[0].span
        else {
            panic!("not a runtime-sized split: {:?}", kir.stages[0].span)
        };
        assert!(stated.contains(read), "{name}: {stated:?}");
        let windows = stated
            .iter()
            .filter_map(|read| {
                let radix_kir::WriteTarget::Buffer(name) = &read.target else {
                    return None;
                };
                Some((name.strip_prefix('b')?.parse().ok()?, read.clone()))
            })
            .collect::<Vec<_>>();
        lowered_kernels.push((name, unit, origins, windows));
    }
    assert_eq!(
        lowered_kernels[0].1.resources[1].buffer.id,
        lowered_kernels[1].1.resources[0].buffer.id
    );
    let kernels: Vec<_> = lowered_kernels
        .iter()
        .map(
            |(name, unit, origins, windows)| span_plan::PlacementKernel {
                name,
                unit,
                span: span_plan::StaticSpan::Splits,
                slab_origins: origins,
                rows_per_workgroup: None,
                read_windows: Some(windows),
            },
        )
        .collect();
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
        for (name, unit, _, _) in &lowered_kernels {
            let buffer = plan.buffer(unit.resources[0].buffer.id).unwrap();
            assert_eq!(
                buffer.verdict,
                span_plan::Verdict::Slab {
                    align_rows: 32,
                    halo_bytes: 0
                },
                "{name} {partitions}: {buffer:?}"
            );
        }
    }
}
