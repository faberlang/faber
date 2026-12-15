use radix_hir::LibraryRegistry;
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
};
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
#[path = "main_without_prints.rs"]
mod main_without_prints;

pub const CASE: &str = include_str!("../../../../corpus/device/c4-group-softmax/src/main.fab");

/// The `+++ faber` body of the case, rewritten for the single-module lowering
/// harness, which has no Norma import resolver.
fn console_free_body(case: &str) -> String {
    main_without_prints::body(case)
}

/// Runs `f` on the `softmax` kernel `case` lowers to: the validated MIR,
/// the device program and its emissions, in the product's own order. `case`
/// is the corpus source, or that source with its tensors widened.
pub fn with_softmax_kernel<R>(
    case: &str,
    f: impl for<'a> FnOnce(
        &'a radix_mir::ValidatedMir<'a>,
        &'a radix_lexer::Interner,
        &'a radix_mir::device::MirDeviceFunctionMetadataMap,
        &'a [radix_kir_lower::KernelUnit],
        &'a [radix_kir_lower::KernelEmission],
        &'a radix_kir_lower::CollectionKernelPlan,
    ) -> R,
) -> R {
    let latin = case.contains("locale = \"la\"");
    let source = console_free_body(case);
    let pack =
        LocalePack::from_toml_path(workspace_locale_pack_path(if latin { "la" } else { "en" }))
            .expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&source, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(radix_target::Target::MirClif);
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
    assert!(
        device.kernels.len() == 1,
        "the package lowers one kernel: {:?}",
        device
            .kernels
            .iter()
            .map(|unit| &unit.entry)
            .collect::<Vec<_>>()
    );
    let unit = &device.kernels[0];
    assert!(
        lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| function.id == unit.function)
            .and_then(|function| function.name)
            .is_none_or(
                |name| lowered.interner.resolve(name) == if latin { "mollit" } else { "softmax" }
            ),
        "the kernel is `softmax`: {}",
        unit.entry
    );
    assert!(
        matches!(
            &unit.plan,
            CollectionKernelPlan::LaneGrid {
                group_outer_axes: Some(1),
                ..
            }
        ),
        "the kernel plans as a one-axis strict-prefix thread group: {:?}",
        unit.plan
    );
    f(
        &lowered.validated,
        &lowered.interner,
        &lowered.device_function_metadata,
        &device.kernels,
        &emissions,
        &unit.plan,
    )
}
