//! The composed and looped backward corpus cases (the transpose composition
//! among them) from their corpus source through parse, source checking and MIR
//! lowering: the kernel bodies and the host code that calls each generated
//! companion (`let [dx, dw] ← loss_backward(x, w, null, 1.0)`) must type-check
//! against the companion the `@ radix backward` attribute derives, and lower.
//! The companions are installed and lowered to KIR by the package route,
//! outside this single-module harness. A refusal at any phase fails the case.

use radix_hir::LibraryRegistry;
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
use radix_target::Target as CodegenTarget;

#[path = "common/main_without_prints.rs"]
mod main_without_prints;

const SCALAR_MEAN: &str =
    include_str!("../../../corpus/device/companion-scalar-mean-vjp/src/main.fab");
const REPEATED_REDUCTION: &str =
    include_str!("../../../corpus/device/companion-repeated-reduction-vjp/src/main.fab");
const LOOPED_SHARED_WEIGHT: &str =
    include_str!("../../../corpus/device/training-looped-shared-weight/src/main.fab");
const RMS_MLP: &str = include_str!("../../../corpus/device/companion-rms-mlp-vjp/src/main.fab");
const TRANSPOSE: &str = include_str!("../../../corpus/device/companion-transpose-vjp/src/main.fab");

/// Parses, checks and lowers the `+++ faber` body of `case`.
fn lowers_to_mir(case: &str, source: &str) {
    let body = main_without_prints::body(source);
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&body, &pack));
    assert!(
        parsed.errors.is_empty(),
        "{case}: parse: {:?}",
        parsed.errors
    );
    let mut config = PassConfig::for_target(CodegenTarget::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(
        analysis.success(),
        "{case}: semantic: {:?}",
        analysis.diagnostics
    );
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
    lower_analyzed_unit(view, MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("{case}: MIR lowering: {errors:?}"));
}

#[test]
fn scalar_mean_tail_case_lowers_to_mir() {
    lowers_to_mir("companion-scalar-mean-vjp", SCALAR_MEAN);
}

#[test]
fn repeated_reduction_case_lowers_to_mir() {
    lowers_to_mir("companion-repeated-reduction-vjp", REPEATED_REDUCTION);
}

#[test]
fn looped_shared_weight_case_lowers_to_mir() {
    lowers_to_mir("training-looped-shared-weight", LOOPED_SHARED_WEIGHT);
}

#[test]
fn rms_norm_projection_case_lowers_to_mir() {
    lowers_to_mir("companion-rms-mlp-vjp", RMS_MLP);
}

#[test]
fn transpose_composition_case_lowers_to_mir() {
    lowers_to_mir("companion-transpose-vjp", TRANSPOSE);
}
