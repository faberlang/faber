//! Building the device program of a corpus case's `+++ faber` section, for
//! tests that lower one of its kernels themselves.
#![allow(dead_code)]

use radix_hir::LibraryRegistry;
use radix_kir_lower::device_program::{DeviceProgramBuildOptions, DeviceProgramLifetime};
use radix_mir_lower::lower::{LoweredMirUnit, MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
use radix_target::Target as CodegenTarget;
use std::path::Path;

/// The `+++ faber` section of a corpus case.
pub fn case_source(case: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(case);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{case}: {error}"));
    let start = text
        .find("+++ faber\n")
        .unwrap_or_else(|| panic!("{case}: no faber section"))
        + "+++ faber\n".len();
    let body = &text[start..];
    let end = body.find("\n+++ ").map_or(body.len(), |end| end + 1);
    // A case's `main` prints through Norma's `console`, which this harness's
    // empty library registry cannot resolve; the kernel calls stay, so the
    // device program still collects the kernels.
    body[..end]
        .lines()
        .filter(|line| !line.trim_start().starts_with("console.out "))
        .map(|line| format!("{line}\n"))
        .collect()
}

/// Parse and analyze a raw `en` Faber source snippet with its locale pack.
pub fn analyzed_source(
    label: &str,
    source: &str,
    locale: &str,
) -> (radix_semantic::SemanticResult, radix_lexer::Interner) {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(
        parsed.errors.is_empty(),
        "{label}: source parse failed: {:?}",
        parsed.errors
    );
    let mut config = PassConfig::for_target(CodegenTarget::MirClif);
    config.locale_pack = Some(pack);
    let program = parsed.program.as_ref().expect("parsed source");
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    (analysis, parsed.interner)
}

/// Parse and analyze the case's `+++ faber` section with its locale pack.
pub fn analyzed(
    case: &str,
    locale: &str,
) -> (radix_semantic::SemanticResult, radix_lexer::Interner) {
    let source = case_source(case);
    analyzed_source(case, &source, locale)
}

/// Build a device program from raw inline source and lend its coherent MIR and kernel bodies.
pub fn with_source_device_program<R>(
    label: &str,
    source: &str,
    run: impl FnOnce(
        &LoweredMirUnit<'_>,
        &radix_kir_lower::device_program::DeviceProgram,
        &[radix_kir_lower::KernelEmission],
    ) -> R,
) -> R {
    let (analysis, interner) = analyzed_source(label, source, "en");
    assert!(
        analysis.success(),
        "{label}: semantic analysis failed: {:?}",
        analysis.diagnostics
    );
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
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
        interner: &interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("{label}: MIR lowering failed: {errors:?}"));
    let (device_program, _, emissions) =
        radix_kir_lower::device_program::build_device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            None,
            DeviceProgramLifetime::SingleRun,
            &lowered.device_function_metadata,
            &DeviceProgramBuildOptions::default(),
            None,
        )
        .unwrap_or_else(|error| panic!("{label}: device program failed: {error:?}"));
    run(&lowered, &device_program, &emissions)
}

/// Build a device program and lend its coherent MIR and kernel bodies to a test.
pub fn with_device_program<R>(
    case: &str,
    run: impl FnOnce(
        &LoweredMirUnit<'_>,
        &radix_kir_lower::device_program::DeviceProgram,
        &[radix_kir_lower::KernelEmission],
    ) -> R,
) -> R {
    with_device_program_options(case, &DeviceProgramBuildOptions::default(), run)
}

pub fn with_device_program_options<R>(
    case: &str,
    options: &DeviceProgramBuildOptions,
    run: impl FnOnce(
        &LoweredMirUnit<'_>,
        &radix_kir_lower::device_program::DeviceProgram,
        &[radix_kir_lower::KernelEmission],
    ) -> R,
) -> R {
    let (analysis, interner) = analyzed(case, "en");
    assert!(
        analysis.success(),
        "{case}: semantic analysis failed: {:?}",
        analysis.diagnostics
    );
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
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
        interner: &interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("{case}: MIR lowering failed: {errors:?}"));
    let (device_program, _, emissions) =
        radix_kir_lower::device_program::build_device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            None,
            DeviceProgramLifetime::SingleRun,
            &lowered.device_function_metadata,
            options,
            None,
        )
        .unwrap_or_else(|error| panic!("{case}: device program failed: {error:?}"));
    run(&lowered, &device_program, &emissions)
}
