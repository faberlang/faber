//! Reader-pack rendering proof for declaration-parser token contracts.

use radix_diagnostics::{Diagnostic, DiagnosticId};
use radix_semantic::locale::LocalePack;
use std::path::PathBuf;

const DECL_IDS: [DiagnosticId; 35] = [
    DiagnosticId::AwaitedBindingAssignment,
    DiagnosticId::ArrayBindingPatternStart,
    DiagnosticId::ArrayBindingPatternEnd,
    DiagnosticId::ObjectBindingPatternStart,
    DiagnosticId::ObjectBindingPatternEnd,
    DiagnosticId::FunctionDeclarationParametersStart,
    DiagnosticId::FunctionDeclarationParametersEnd,
    DiagnosticId::ClassBodyEnd,
    DiagnosticId::InterfaceBodyStart,
    DiagnosticId::InterfaceMethodParametersStart,
    DiagnosticId::InterfaceMethodParametersEnd,
    DiagnosticId::InterfaceBodyEnd,
    DiagnosticId::TypeAliasValueSeparator,
    DiagnosticId::SchemaBodyStart,
    DiagnosticId::SchemaBodyEnd,
    DiagnosticId::EnumBodyStart,
    DiagnosticId::EnumBodyEnd,
    DiagnosticId::UnionBodyStart,
    DiagnosticId::UnionVariantFieldsEnd,
    DiagnosticId::UnionBodyEnd,
    DiagnosticId::ImportRecordStart,
    DiagnosticId::ImportFieldValueSeparator,
    DiagnosticId::ImportRecordEnd,
    DiagnosticId::ProbandumBodyStart,
    DiagnosticId::ProbandumBodyEnd,
    DiagnosticId::AnnotationFieldsStart,
    DiagnosticId::AnnotationFieldValueSeparator,
    DiagnosticId::AnnotationFieldsEnd,
    DiagnosticId::KernelAnnotationFieldsStart,
    DiagnosticId::KernelAnnotationFieldValueSeparator,
    DiagnosticId::KernelAnnotationFieldsEnd,
    DiagnosticId::BlockStart,
    DiagnosticId::BlockEnd,
    DiagnosticId::GenericParametersEnd,
    DiagnosticId::ContractTypeArgumentsEnd,
];

fn load_pack(locale: &str) -> LocalePack {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../locale")
        .join(locale)
        .join("pack.toml");
    LocalePack::from_toml_path(path).expect("validated reference pack")
}

#[test]
fn declaration_issue_rows_render_in_all_locale_packs() {
    let mut checked = 0;
    for locale in ["en", "la", "ar", "hi", "vi", "th-TH", "zh-Hans", "zh-Hant"] {
        let pack = load_pack(locale);
        for id in DECL_IDS {
            let code = id.code();
            assert!(
                pack.diagnostics.contains_key(code),
                "{locale}.{code} ({id:?}) must have an explicit declaration row"
            );
            let diagnostic = Diagnostic::from_id_bridged(id);
            assert_eq!(diagnostic.diagnostic_id, Some(id), "{locale}.{code}");
            pack.render_diagnostic_text(&diagnostic)
                .expect("render without missing arguments")
                .expect("template");
            checked += 1;
        }
    }
    assert_eq!(checked, 280);
    println!("declaration issue rows rendered: {checked} (35 codes x 8 packs)");
}
