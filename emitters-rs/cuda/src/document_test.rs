use crate::document::{DocumentError, select_kir_section};

#[test]
fn selects_fenced_sexp_kir_with_shebang_and_freshness_tag() {
    let doc = "#!/usr/bin/env fsh\n+++ toml\nlocale = \"en\"\n\n+++ sexp kir sha256:abc123\n(kir (object))\n\n+++ text stdout\nok\n";
    assert_eq!(select_kir_section(doc).unwrap(), "(kir (object))");
}

#[test]
fn passes_through_raw_kir_sexp() {
    let doc = "  (kir-programs\n(kir (object))\n)\n";
    assert_eq!(
        select_kir_section(doc).unwrap(),
        "(kir-programs\n(kir (object))\n)"
    );
}

#[test]
fn rejects_document_missing_kir_section() {
    let doc = "+++ toml\n\n+++ sexp hir\n(artifact)\n";
    assert!(matches!(
        select_kir_section(doc),
        Err(DocumentError::MissingSection(_))
    ));
}
