use super::*;

#[test]
fn selects_fenced_sexp_hir_with_shebang_and_freshness_tag() {
    let doc = "#!/usr/bin/env fsh\n+++ toml\nlocale = \"en\"\n\n+++ sexp hir sha256:abc123\n(hir-artifact)\n\n+++ text stdout\nok\n";
    assert_eq!(select_hir_section(doc).unwrap(), "(hir-artifact)");
}

#[test]
fn passes_through_raw_hir_sexp() {
    let doc = "  (hir-artifact (version 158))\n";
    assert_eq!(
        select_hir_section(doc).unwrap(),
        "(hir-artifact (version 158))"
    );
}

#[test]
fn rejects_document_missing_hir_section() {
    let doc = "+++ toml\n\n+++ sexp mir\n(mir)\n";
    assert!(matches!(
        select_hir_section(doc),
        Err(DocumentError::MissingSection(_))
    ));
}

#[test]
fn rejects_duplicate_hir_sections() {
    let doc = "+++ sexp hir\n(a)\n+++ sexp hir\n(b)\n";
    assert!(matches!(
        select_hir_section(doc),
        Err(DocumentError::DuplicateSection(_))
    ));
}
