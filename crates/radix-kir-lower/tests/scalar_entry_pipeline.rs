//! Scalar entry results through source analysis and device construction.

use radix_hir::LibraryRegistry;
use radix_kir_lower::device_program::{DeviceProgramBuildOptions, DeviceProgramLifetime};
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
use radix_target::Target as CodegenTarget;
use std::path::Path;

/// The `+++ faber` section of a corpus case.
fn case_source(case: &str) -> String {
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
    body[..end].to_owned()
}

/// Parse and analyze the case's `+++ faber` section with its locale pack.
fn analyzed(
    case: &str,
    source: &str,
    locale: &str,
) -> (radix_semantic::SemanticResult, radix_lexer::Interner) {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(
        parsed.errors.is_empty(),
        "{case}: source parse failed: {:?}",
        parsed.errors
    );
    let mut config = PassConfig::for_target(CodegenTarget::MirClif);
    config.locale_pack = Some(pack);
    let program = parsed.program.as_ref().expect("parsed source");
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    (analysis, parsed.interner)
}

#[test]
fn u32_scalar_entry_return_reaches_device_program() {
    let case = "behavior/kernel-launch/u32-scalar-entry-return/main.fab";
    let source = case_source(case);
    let (analysis, interner) = analyzed(case, &source, "en");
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
            &DeviceProgramBuildOptions::default(),
            None,
        )
        .unwrap_or_else(|error| panic!("{case}: device program failed: {error:?}"));
    assert_eq!(device_program.kernels.len(), 1, "one identity kernel");
    assert_eq!(emissions.len(), 1, "one corresponding emission");
    radix_kir_lower::profile::emit_document(
        &lowered.validated,
        &lowered.device_function_metadata,
        &device_program.kernels,
        &emissions,
        &radix_kir::Target::metal(),
        radix_kir::Determinism::Bounded,
    )
    .expect("u32 source result lowers to KIR");
    let programs = radix_kir_lower::profile::lower_kernel(
        &lowered.validated,
        &lowered.device_function_metadata,
        &device_program.kernels[0],
        &emissions[0],
        &radix_kir::Target::cranelift(),
        radix_kir::Determinism::Bounded,
    )
    .expect("u32 source result lowers to CPU KIR");
    let mut memory = radix_kir_oracle::Memory::new()
        .with_scalar("b0", radix_kir_oracle::Value::Int(4_000_000_000))
        .with_buffer(
            "b1",
            radix_kir_oracle::Buffer::zeroed(radix_kir::ScalarType::U32, 1),
        );
    for program in &programs {
        let result = radix_kir_oracle::run(program, &mut memory).expect("KIR executes");
        assert_eq!(result.fault, None);
    }
    assert_eq!(
        memory.buffer("b1").unwrap().bytes(),
        &4_000_000_000u32.to_le_bytes()
    );
    assert!(
        emissions.iter().any(|emission| {
            emission.signature.output.element_count == 1
                && emission.signature.output.element_ty.semantic_id()
                    == lowered
                        .validated
                        .program()
                        .functions
                        .iter()
                        .find(|function| {
                            function
                                .name
                                .is_some_and(|name| lowered.interner.resolve(name) == "identity")
                        })
                        .expect("identity kernel")
                        .return_ty
                        .semantic_id()
        }),
        "u32 entry result is carried in a one-cell output"
    );
}
