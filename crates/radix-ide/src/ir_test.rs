use crate::ir::{IrStage, split_ir_document};

#[test]
fn ir_stage_parses_all_stages_case_insensitively() {
    assert_eq!(IrStage::parse("hir"), Some(IrStage::Hir));
    assert_eq!(IrStage::parse("MIR"), Some(IrStage::Mir));
    assert_eq!(IrStage::parse(" kir "), Some(IrStage::Kir));
    assert_eq!(IrStage::parse("Lir"), Some(IrStage::Lir));
    assert_eq!(IrStage::parse("air"), None);
    assert_eq!(IrStage::parse(""), None);

    assert_eq!(IrStage::Hir.section_header(), "+++ sexp hir");
    assert_eq!(IrStage::Mir.section_header(), "+++ sexp mir");
    assert_eq!(IrStage::Kir.section_header(), "+++ sexp kir");
    assert_eq!(IrStage::Lir.section_header(), "+++ sexp lir");
}

#[test]
fn split_ir_document_extracts_stamped_section_and_stops_at_next_section() {
    let doc = "\
+++ toml
locale = \"en\"

+++ faber
fn f() → signed { return 1 }

+++ sexp hir sha256:deadbeef
(hir
  (fn f))

+++ sexp mir sha256:cafebabe
(mir
  (fn f))
";
    let hir = split_ir_document(IrStage::Hir, doc.to_owned());
    assert_eq!(hir.section_header, "+++ sexp hir sha256:deadbeef");
    assert_eq!(hir.sexp, "(hir\n  (fn f))");

    let mir = split_ir_document(IrStage::Mir, doc.to_owned());
    assert_eq!(mir.section_header, "+++ sexp mir sha256:cafebabe");
    assert_eq!(mir.sexp, "(mir\n  (fn f))");
}

#[test]
fn split_ir_document_handles_bare_sexp_without_section_header() {
    let bare = "(kir (kernel k))\n";
    let out = split_ir_document(IrStage::Kir, bare.to_owned());
    assert_eq!(out.section_header, "+++ sexp kir");
    assert_eq!(out.sexp, "(kir (kernel k))");
}
