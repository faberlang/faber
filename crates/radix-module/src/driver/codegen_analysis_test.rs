//! C-D1a: the codegen-owned analysis trait answers from the driver's analyzed
//! unit without copying facts.

use super::{AnalyzeRequest, Config, Session, analyze_source};
use crate::codegen::input::CodegenAnalysis;

#[test]
fn analyzed_module_answers_codegen_analysis_from_its_own_arenas() {
    let session = Session::new(Config::default().with_latin_locale());
    let source = "functio septem() → signatus { redde 7 }";
    let module = analyze_source(&session, "codegen_analysis.fab", source, AnalyzeRequest::default())
        .unwrap_or_else(|diagnostics| panic!("analysis failed: {diagnostics:?}"));

    assert!(std::ptr::eq(CodegenAnalysis::hir(&module), &module.hir));
    let diagnostics = CodegenAnalysis::diagnostics(&module);
    assert_eq!(diagnostics.len(), module.diagnostics.len());
    assert!(std::ptr::eq(diagnostics.as_ptr(), module.diagnostics.as_ptr()));
}

#[test]
#[cfg(feature = "mir-core")]
fn loaded_module_projects_discard_binding_identities() {
    let hir = crate::hir::HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut presentation = radix_hir::HirPresentation::empty();
    presentation.bindings.discards = vec![
        radix_hir::HirDiscardBinding {
            expr_id: radix_hir::HirId(3),
            ty: None,
            mutable: false,
            await_form: radix_hir::HirDiscardAwait::Sync,
        },
        radix_hir::HirDiscardBinding {
            expr_id: radix_hir::HirId(9),
            ty: None,
            mutable: true,
            await_form: radix_hir::HirDiscardAwait::Assignment,
        },
    ];
    let module = super::AnalyzedModule::from_loaded_with_presentation(
        crate::semantic::AnalysisStamp::from_persisted(0),
        crate::lexer::Interner::new(),
        crate::semantic::TypeTable::default(),
        crate::semantic::Resolver::default(),
        hir,
        presentation,
        None,
        crate::hir::LibraryRegistry::default(),
        crate::semantic::AnnotationContractMetadata::default(),
        crate::semantic::FunctionFactTable::default(),
        crate::semantic::ResolvedUseIndex::default(),
        crate::semantic::QualifiedIdentityTable::default(),
        crate::semantic::FunctionProvenanceTable::default(),
        crate::semantic::RadixLaneMetadata::default(),
        Vec::new(),
        radix_hir::TensorEdgePolicyTable::default(),
        crate::semantic::passes::kernel_eligibility::KernelEligibilityReport::default(),
        super::GraphicsSourceFacts::default(),
        Vec::new(),
    );
    // The sidecar keeps the authored-form records; the loaded unit exposes only
    // the initializer identities backends key on, in authored order.
    assert_eq!(
        CodegenAnalysis::discard_binding_exprs(&module),
        &[radix_hir::HirId(3), radix_hir::HirId(9)]
    );
}
