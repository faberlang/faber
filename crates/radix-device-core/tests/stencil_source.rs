//! Source shift views through semantic analysis, MIR and spanned lane lowering.

#[path = "stencil_source/runtime.rs"]
mod runtime;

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
fn source_shift_windows() {
    let text = include_str!("../../../corpus/device/c4-ping-pong-halo/src/main.fab");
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
    let mut seen = Vec::new();
    for (unit, emission) in program.kernels.iter().zip(&emissions) {
        let function = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|f| f.id == unit.function)
            .unwrap();
        let name = function
            .name
            .map(|name| lowered.interner.resolve(name))
            .unwrap_or("");
        if name != "smooth_shift" && name != "smooth_wrap" {
            continue;
        }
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
        let relative = reads
            .iter()
            .find(|r| r.target == radix_kir::WriteTarget::Buffer("b0".into()))
            .and_then(|r| r.relative.as_ref());
        if name == "smooth_shift" {
            let relative = relative.unwrap_or_else(|| {
                panic!(
                    "clamp shift views need a bounded halo: {:#?}",
                    kir.stages[0]
                )
            });
            assert_eq!(relative.bytes_per_unit.literal(), Ok(Some(4)));
            assert_eq!(relative.before_bytes.literal(), Ok(Some(4)));
            assert_eq!(relative.after_bytes.literal(), Ok(Some(4)));
        } else {
            assert!(
                relative.is_none(),
                "wrap must not be mistaken for a local halo"
            );
        }
        runtime::run_spanned(&kir, unit, name == "smooth_wrap");
        seen.push(name);
    }
    assert!(
        seen.contains(&"smooth_shift") && seen.contains(&"smooth_wrap"),
        "{seen:?}"
    );
}
