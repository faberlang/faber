//! Tests for source-file loading, frontmatter parsing, and offset/line utilities.
//!
//! Contract: `SourceFile` preserves raw content while exposing a body that excludes frontmatter.

use super::{SourceFile, SourceLoadError, peel_raw_source, source_load_diagnostic};
use crate::diagnostics::{DiagnosticId, DiagnosticPhase};
use crate::driver::{FrontmatterError, SectionStream};
use std::path::PathBuf;

#[test]
fn new_uses_filename_and_preserves_content() {
    let source = SourceFile::new(PathBuf::from("/tmp/demo.fab"), "a\nb\n".to_owned()).expect("source");

    assert_eq!(source.name, "demo.fab");
    assert_eq!(source.content, "a\nb\n");
    assert_eq!(source.raw_content, "a\nb\n");
    assert_eq!(source.body_byte_offset, 0);
    assert!(source.frontmatter.is_none());
}

#[test]
fn inline_sets_name_and_empty_path() {
    let source = SourceFile::inline("<stdin>", "incipit {}".to_owned()).expect("source");

    assert_eq!(source.name, "<stdin>");
    assert!(source.path.as_os_str().is_empty());
}

#[test]
fn peels_frontmatter_into_body_and_metadata() {
    let raw = "+++\nsectio = \"smoke\"\n+++\nfunctio ping() → vacuum {}\n";
    let source = SourceFile::inline("demo.fab", raw.to_owned()).expect("source");

    assert_eq!(source.content, "functio ping() → vacuum {}\n");
    assert_eq!(source.raw_content, raw);
    assert_eq!(source.frontmatter.as_ref().and_then(|fm| fm.sectio()), Some("smoke"));
    assert_eq!(
        &source.raw_content[source.body_byte_offset as usize..source.body_byte_offset as usize + source.content.len()],
        source.content.as_str()
    );
}

#[test]
fn frontmatter_without_a_nonempty_program_is_rejected() {
    let raw = "+++\nsectio = \"meta\"\n+++\n";
    let err = SourceFile::inline("meta.fab", raw.to_owned()).expect_err("empty legacy program");
    assert!(matches!(
        err,
        SourceLoadError::Frontmatter(_, FrontmatterError::EmptyProgram { line: 3 })
    ));
}

#[test]
fn peeled_source_exposes_sections_and_bounded_program_offsets() {
    let raw = "+++ text stdin\ninput\n+++ faber\nmain {}\n+++ text stderr\nwarning\n";
    let peeled = peel_raw_source("fixture.fab", raw).expect("split source");
    assert_eq!(peeled.body, "main {}\n");
    assert_eq!(peeled.body_byte_offset as usize, raw.find("main").unwrap());
    assert_eq!(peeled.stream_sections().len(), 2);
    assert_eq!(peeled.stream_sections()[0].stream, SectionStream::Stdin);
    assert_eq!(peeled.stream_sections()[0].content, "input\n");
    assert_eq!(peeled.stream_sections()[1].stream, SectionStream::Stderr);
    assert_eq!(peeled.stream_sections()[1].content, "warning\n");

    let source_file = SourceFile::inline("fixture.fab", raw.to_owned()).expect("owned source");
    let stderr_range = source_file.sections[1];
    assert_eq!(stderr_range.stream, SectionStream::Stderr);
    assert_eq!(&source_file.raw_content[stderr_range.start..stderr_range.end], "warning\n");
}

#[test]
fn section_errors_become_named_parse052_issues_with_line() {
    let raw = "main {}\n\n+++ text stdout\na\n+++ text stdout\nb\n";
    let err = SourceFile::inline("dup.fab", raw.to_owned()).expect_err("duplicate stdout");
    let diag = source_load_diagnostic("dup.fab", &err);

    assert_eq!(diag.diagnostic_id, Some(DiagnosticId::DuplicateSection));
    assert!(
        diag.args
            .iter()
            .any(|arg| arg.name == "section" && arg.value == "text stdout")
    );
    assert_eq!(diag.line, Some(5));
}

#[test]
fn source_load_diagnostic_uses_parse052_contract() {
    let err = SourceLoadError::Toml("demo.fab: expected string".to_owned());
    let diag = source_load_diagnostic("demo.fab", &err);

    assert_eq!(diag.diagnostic_id, Some(DiagnosticId::InvalidFrontmatter));
    assert_eq!(diag.phase, DiagnosticPhase::Parse);
    assert_eq!(diag.file, "demo.fab");
}

#[test]
fn invalid_frontmatter_toml_is_rejected() {
    let raw = "+++\nsectio = \n+++\nmain {}\n";
    let err = SourceFile::inline("bad.fab", raw.to_owned()).expect_err("invalid toml");
    assert!(matches!(err, SourceLoadError::Toml(_)));
}

#[test]
fn offset_to_line_col_maps_offsets_across_lines() {
    let source = SourceFile::inline("x", "ab\ncd\nef".to_owned()).expect("source");

    assert_eq!(source.offset_to_line_col(0), (1, 1));
    assert_eq!(source.offset_to_line_col(2), (1, 3));
    assert_eq!(source.offset_to_line_col(3), (2, 1));
    assert_eq!(source.offset_to_line_col(6), (3, 1));
}

#[test]
fn line_content_returns_trimmed_lines_and_none_out_of_range() {
    let source = SourceFile::inline("x", "prima\nsecunda\ntertia".to_owned()).expect("source");

    assert_eq!(source.line_content(1), Some("prima"));
    assert_eq!(source.line_content(2), Some("secunda"));
    assert_eq!(source.line_content(3), Some("tertia"));
    assert_eq!(source.line_content(4), None);
    assert_eq!(source.line_content(0), None);
}

// =============================================================================
// EOT-1 — driver red driver and source baseline
// =============================================================================

#[test]
fn eot_driver_acceptance_red_driver_for_selective_import_and_transfer() {
    let session = crate::driver::Session::new(crate::driver::Config::default().with_latin_locale());
    let result = crate::driver::analyze_source(
        &session,
        "eot-1.fab",
        r#"importa ex "norma:consolum" fixum dic ut output
incipit { output ⇇ "salve\\n" }"#,
        crate::driver::AnalyzeRequest::default(),
    );
    assert!(
        result.is_ok(),
        "EOT-1 driver red fixture must reach analyzable HIR; current diagnostics={:?}; later issue names are `selective_import_missing_member`, `selective_import_duplicate_alias`, and transfer sink/payload issues",
        result.as_ref().err()
    );
}

#[test]
fn eot_driver_legacy_source_baseline_preserves_output_and_input_forms() {
    let source = r#"incipit {
  nota "legacy text"
  mone "legacy warning"
  vide "legacy debug"
  scribe "legacy compatibility"
  sit _ input ← lege
  nota input
}"#;
    let file = SourceFile::inline("eot-1-legacy.fab", source.to_owned()).expect("source");
    assert_eq!(file.content, source);
    assert_eq!(file.raw_content, source);
    assert_eq!(file.body_byte_offset, 0);
}

#[test]
fn empty_sexp_ir_section_diagnostic_identity() {
    let error = FrontmatterError::EmptySexpIrSection { line: 4 };
    assert_eq!(error.issue(), "empty_sexp_ir_section");
    assert!(error.facts().is_empty());
    let diag = source_load_diagnostic("ir.fab", &SourceLoadError::Frontmatter("ir.fab".into(), error));
    assert_eq!(diag.diagnostic_id, Some(DiagnosticId::EmptySexpIrSection));
    assert_eq!(diag.line, Some(4));
    assert_eq!(diag.phase, DiagnosticPhase::Parse);
}

#[test]
fn sexp_section_errors_route_to_diagnostic_ids() {
    for (raw, expected) in [
        ("+++ sexp hir\n(a)\n+++ sexp hir\n(b)\n", DiagnosticId::DuplicateSection),
        ("+++ sexp mir\n \n", DiagnosticId::EmptySexpIrSection),
        ("+++ sexp xir\n(a)\n", DiagnosticId::MalformedSectionMarker),
        ("+++ sexp kir sha256:bad\n(a)\n", DiagnosticId::MalformedSectionMarker),
        ("+++ text unknown\n(a)\n", DiagnosticId::UnknownSectionName),
    ] {
        let error = SourceFile::inline("ir.fab", raw.to_owned()).expect_err("invalid section");
        let diagnostic = source_load_diagnostic("ir.fab", &error);
        assert_eq!(diagnostic.diagnostic_id, Some(expected), "{raw}");
    }
}

#[test]
fn lean_section_errors_route_to_diagnostic_ids() {
    for (raw, expected) in [
        (
            "+++ faber\nmain {}\n\n+++ lean model\ndef a := 1\n\n+++ lean model\ndef b := 2\n",
            DiagnosticId::DuplicateSection,
        ),
        ("+++ faber\nmain {}\n\n+++ lean model\n \n", DiagnosticId::EmptyLeanSection),
        ("+++ faber\nmain {}\n\n+++ lean proof\n\n", DiagnosticId::EmptyLeanSection),
        (
            "+++ faber\nmain {}\n\n+++ lean notes\ndef a := 1\n",
            DiagnosticId::UnknownSectionName,
        ),
        (
            "+++ faber\nmain {}\n\n+++ lean model sha256:bad\ndef a := 1\n",
            DiagnosticId::MalformedSectionMarker,
        ),
    ] {
        let error = SourceFile::inline("lean.fab", raw.to_owned()).expect_err("invalid lean section");
        let diagnostic = source_load_diagnostic("lean.fab", &error);
        assert_eq!(diagnostic.diagnostic_id, Some(expected), "{raw}");
    }
}

#[test]
fn license_section_errors_route_to_diagnostic_ids() {
    for (raw, expected) in [
        (
            "+++ faber\nmain {}\n\n+++ license mit\na\n\n+++ license mit\nb\n",
            DiagnosticId::DuplicateSection,
        ),
        ("+++ faber\nmain {}\n\n+++ license mit\n \n", DiagnosticId::EmptyLicenseSection),
        ("+++ faber\nmain {}\n\n+++ license\nMIT\n", DiagnosticId::MalformedSectionMarker),
        (
            "+++ faber\nmain {}\n\n+++ license mit text\nMIT\n",
            DiagnosticId::MalformedSectionMarker,
        ),
        ("+++ license mit\nMIT\n", DiagnosticId::MissingFaberSection),
    ] {
        let error = SourceFile::inline("license.fab", raw.to_owned()).expect_err("invalid license section");
        let diagnostic = source_load_diagnostic("license.fab", &error);
        assert_eq!(diagnostic.diagnostic_id, Some(expected), "{raw}");
    }
}

#[test]
fn peeled_source_exposes_licenses_beside_the_program() {
    let raw = "main {}\n\n+++ license mit\nMIT License\n";
    let peeled = peel_raw_source("dual.fab", raw).expect("splits");
    assert_eq!(peeled.body, "main {}\n");
    assert_eq!(peeled.license_sections().len(), 1);
    assert_eq!(peeled.license_sections()[0].license_type, "mit");
    assert_eq!(peeled.license_sections()[0].content, "MIT License\n");
    assert_eq!(peeled.license_sections()[0].line, 3);
    assert_eq!(&raw[peeled.license_sections()[0].byte_offset as usize..], "MIT License\n");
}

#[test]
fn auxiliary_sections_survive_peeling_in_document_order() {
    let hash = handroll::sha256_hex(b"hi\n");
    let source = format!(
        "+++ latex explain\r\n$x$\r\n+++ license mit\r\nlicense\r\n+++ sexp hir sha256:{}\r\n(hir)\r\n+++ base64 stdout sha256:{hash}\r\naGkK\r\n+++ lean proof\r\nproof\r\n+++ faber\r\nmain {{}}\r\n",
        "a".repeat(64)
    );
    let split = super::super::frontmatter::split_frontmatter(&source).unwrap();
    let peeled = super::peel_raw_source("test.fab", &source).unwrap();
    assert_eq!(split.sections, peeled.sections);
    assert_eq!(
        peeled
            .sections
            .iter()
            .map(|s| (s.format, s.name))
            .collect::<Vec<_>>(),
        [
            ("latex", "explain"),
            ("license", "mit"),
            ("sexp", "hir"),
            ("base64", "stdout"),
            ("lean", "proof")
        ]
    );
    for section in &peeled.sections {
        assert_eq!(
            &source[section.byte_offset as usize..][..section.content.len()],
            section.content
        );
        assert_eq!(source[..section.byte_offset as usize].lines().count(), section.line);
    }
    assert_eq!(peeled.sections_by_format("sexp").count(), 1);
    assert_eq!(
        peeled.ir_sections()[0].digest,
        Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
    );
    assert_eq!(peeled.stream_sections()[0].bytes(), b"hi\n");
    assert_eq!(peeled.sections[3].digest, Some(hash.as_str()));
    assert_eq!(peeled.license_sections()[0].license_type, "mit");
    assert_eq!(peeled.explain_section().unwrap().content, "$x$\r\n");
    assert_eq!(peeled.lean_sections()[0].content, "proof\r\n");
}
