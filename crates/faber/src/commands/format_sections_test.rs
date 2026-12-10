//! Unit tests for section ordering, stable unknown-section handling, separators, and payload fidelity.

use super::{canonicalize_sections, section_rank};
use radix::module::driver::{SectionFormat, SectionStream, split_frontmatter};

#[test]
fn ranks_every_marker_family_by_stream_not_encoding() {
    assert_eq!(section_rank("+++ toml"), Some(0));
    assert_eq!(section_rank("+++ latex explain"), Some(1));
    assert_eq!(section_rank("+++ faber"), Some(2));
    assert_eq!(section_rank("+++ faber test"), Some(3));
    assert_eq!(section_rank("+++ text stdin"), Some(4));
    assert_eq!(section_rank("+++ base64 stdin sha256:abc"), Some(4));
    assert_eq!(section_rank("+++ json stdout"), Some(5));
    assert_eq!(section_rank("+++ jsonl stderr"), Some(6));
    assert_eq!(section_rank("+++ sexp hir"), Some(7));
    assert_eq!(section_rank("+++ sexp mir"), Some(8));
    assert_eq!(section_rank("+++ sexp kir"), Some(9));
    assert_eq!(section_rank("+++ lean model"), Some(10));
    assert_eq!(
        section_rank(
            "+++ lean model sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        ),
        Some(10)
    );
    assert_eq!(section_rank("+++ lean proof"), Some(11));
    assert_eq!(section_rank("+++ lean model sha256:bad"), None);
    assert_eq!(
        section_rank(
            "+++ lean proof sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        ),
        None
    );
    assert_eq!(section_rank("+++ lean notes"), None);
    assert_eq!(
        section_rank(
            "+++ sexp mir sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        ),
        Some(8)
    );
    assert_eq!(section_rank("+++ sexp mir sha256:bad"), None);
    assert_eq!(section_rank("+++ sexp lir"), None);
    assert_eq!(section_rank("+++ latex notes"), None);
    assert_eq!(section_rank("+++ yaml stdout"), None);
}

#[test]
fn latex_explain_orders_between_toml_and_faber_verbatim() {
    let source = "+++ text stdout\nok\n\n+++ faber\nmain {}\n\n+++ latex explain\n\\[\n  x \\leftarrow 1\n\\]\n\n+++ toml\nlocale = \"en\"\n";
    let expected = "+++ toml\nlocale = \"en\"\n\n+++ latex explain\n\\[\n  x \\leftarrow 1\n\\]\n\n+++ faber\nmain {}\n\n+++ text stdout\nok\n";
    assert_eq!(format_twice(source), expected);
}

#[test]
fn sexp_sections_order_after_streams_and_keep_payloads() {
    let source = "+++ sexp kir\n(kir)\n\n+++ sexp hir\n(hir)\n\n+++ text stderr\nerr\n\n+++ sexp mir\n(mir)\n\n+++ faber\nmain {}\n";
    let expected = "+++ faber\nmain {}\n\n+++ text stderr\nerr\n\n+++ sexp hir\n(hir)\n\n+++ sexp mir\n(mir)\n\n+++ sexp kir\n(kir)\n";
    assert_eq!(format_twice(source), expected);
}

#[test]
fn lean_sections_order_after_ir_and_preserve_payloads_verbatim() {
    let hex = "b".repeat(64);
    let source = format!(
        "+++ lean proof\ntheorem ok : True := by\n  trivial\n\n+++ sexp kir\n(kir)\n\n+++ lean model sha256:{hex}\ndef main : Unit := ()\n\n+++ faber\nmain {{}}\n"
    );
    let expected = format!(
        "+++ faber\nmain {{}}\n\n+++ sexp kir\n(kir)\n\n+++ lean model sha256:{hex}\ndef main : Unit := ()\n\n+++ lean proof\ntheorem ok : True := by\n  trivial\n"
    );
    assert_eq!(format_twice(&source), expected);
}

#[test]
fn reader_accepts_ir_sections_before_formatting() {
    let source = "+++ faber\nmain {}\n\n+++ sexp kir\n(kir)\n";
    let split = split_frontmatter(source).expect("reader accepts a source and IR file");
    assert_eq!(split.body, "main {}\n");
    assert_eq!(split.kir_section().unwrap().content, "(kir)\n");
    assert!(split_frontmatter("+++ yaml stdout\nopaque\n\n+++ sexp mir\n(mir)\n").is_err());
}

#[cfg(feature = "hir-faber")]
#[test]
fn formatter_preserves_dual_source_and_ir() {
    // The body must already be canonical: a rewritten body drops the IR sections
    // as stale, so a non-canonical `main {}` fixture would test the drop instead.
    let source = "+++ faber\nmain {\n}\n\n+++ sexp kir\n(kir)\n";
    let result = super::super::format::format_single_doc(
        std::path::Path::new("ir-probe.fab"),
        source,
        None,
        radix::services::DiagnosticMode::Normal,
        false,
    )
    .expect("dual source can be formatted");
    let document = result.into_document();
    let split = split_frontmatter(&document).expect("formatted document still splits");
    assert_eq!(split.kir_section().unwrap().content, "(kir)\n");
    assert!(!split.body.trim().is_empty());
}

#[test]
fn markerless_canonicalization_keeps_plain_source_unchanged() {
    let source = "main { print 1 }\n";
    assert_eq!(
        canonicalize_sections(source),
        (source.to_owned(), Vec::new())
    );
}

fn format_twice(source: &str) -> String {
    let (once, unknown) = canonicalize_sections(source);
    assert!(unknown.is_empty(), "known fixture kinds only: {unknown:?}");
    let (twice, unknown) = canonicalize_sections(&once);
    assert!(unknown.is_empty(), "known fixture kinds only: {unknown:?}");
    assert_eq!(once, twice, "section formatting must be idempotent");
    once
}

#[test]
fn every_section_kind_orders_by_data_flow_stream_and_preserves_repeated_kind_order() {
    let source = "+++ text stderr\nerr\n\n+++ json stdout\n{\"n\": 1}\n\n+++ faber test\nfirst test\n\n+++ base64 stdout sha256:abc\nYWJj\n\n+++ faber\nmain {}\n\n+++ jsonl stdout\n{}\n\n+++ text stdin\nin\n\n+++ toml\nlocale = \"en\"\n\n+++ base64 stdin sha256:def\nZGVm\n";
    let expected = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n\n+++ faber test\nfirst test\n\n+++ text stdin\nin\n\n+++ base64 stdin sha256:def\nZGVm\n\n+++ json stdout\n{\"n\": 1}\n\n+++ base64 stdout sha256:abc\nYWJj\n\n+++ jsonl stdout\n{}\n\n+++ text stderr\nerr\n";
    assert_eq!(format_twice(source), expected);
}

#[cfg(feature = "hir-faber")]
#[test]
fn formatter_reports_and_retains_an_unknown_section_format() {
    let source = "+++ text stderr\nerr\n\n+++ yaml stdout\nopaque\n\n+++ faber\nmain {}\n";
    let result = super::super::format::format_single_doc(
        std::path::Path::new("unknown-format-probe.fab"),
        source,
        None,
        radix::services::DiagnosticMode::Normal,
        false,
    )
    .expect("opaque unknown kind is retained");
    let super::super::format::FormatDoc::Full(formatted) = result else {
        panic!("unknown-kind output should be complete");
    };
    assert_eq!(
        formatted,
        "+++ text stderr\nerr\n\n+++ yaml stdout\nopaque\n\n+++ faber\nmain {}\n"
    );
}

#[cfg(feature = "hir-faber")]
#[test]
fn unknown_section_names_are_preserved_as_opaque_anchors() {
    let source = "+++ text stdout\nout\n\n+++ text extension\nopaque\n\n+++ faber\nmain {}\n";
    let result = super::super::format::format_single_doc(
        std::path::Path::new("unknown-section-name.fab"),
        source,
        None,
        radix::services::DiagnosticMode::Normal,
        false,
    )
    .expect("unknown section names are retained");
    let super::super::format::FormatDoc::Full(formatted) = result else {
        panic!("unknown section output should be complete");
    };
    assert_eq!(formatted, source);
}

#[test]
fn unknown_sections_are_reported_and_anchor_their_neighbours() {
    let source = "+++ text stdout\nout\n\n+++ custom metadata\nopaque\n\n+++ faber\nmain {}\n";
    let (actual, unknown) = canonicalize_sections(source);
    assert_eq!(unknown, ["+++ custom metadata"]);
    // Known sections are not moved across an unknown marker, and both opaque blocks survive.
    assert_eq!(actual, source);
    assert!(actual.contains("opaque\n"));
}

#[test]
fn extra_blank_lines_before_a_marker_remain_in_the_section_above() {
    let source = "+++ faber\nmain {}\n\n\n+++ text stdout\nout\n";
    let (actual, _) = canonicalize_sections(source);
    assert_eq!(actual, source);
    let split = split_frontmatter(&actual).expect("split canonical output");
    assert_eq!(split.body, "main {}\n\n");
    assert_eq!(split.sections[0].content, "out\n");
}

#[test]
fn stdout_that_ends_in_an_empty_line_keeps_that_line_as_content() {
    let source = "+++ text stdout\nout\n\n\n+++ faber\nmain {}\n";
    let actual = format_twice(source);
    let split = split_frontmatter(&actual).expect("split canonical output");
    let stdout = split
        .sections
        .iter()
        .find(|section| section.stream == SectionStream::Stdout)
        .expect("stdout section");
    assert_eq!(stdout.content, "out\n\n");
    assert_eq!(stdout.format, SectionFormat::Text);
}

#[test]
fn markerless_code_is_unchanged_and_code_section_set_is_sorted() {
    let code = "main { print 1 }\n";
    assert_eq!(format_twice(code), code);

    let sectioned = "+++ faber test\ntest \"case\" {}\n\n+++ faber\nmain { print 1 }\n\n+++ toml\nlocale = \"en\"\n";
    let expected = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain { print 1 }\n\n+++ faber test\ntest \"case\" {}\n";
    assert_eq!(format_twice(sectioned), expected);

    let shebang_sectioned = "#!/usr/bin/env fsh\n+++ faber test\ntest \"case\" {}\n\n+++ faber\nmain { print 1 }\n\n+++ toml\nlocale = \"en\"\n";
    let shebang_expected = "#!/usr/bin/env fsh\n+++ toml\nlocale = \"en\"\n\n+++ faber\nmain { print 1 }\n\n+++ faber test\ntest \"case\" {}\n";
    assert_eq!(format_twice(shebang_sectioned), shebang_expected);
}

#[test]
fn corpus_section_payloads_are_identical_before_and_after_ordering() {
    let samples = [
        include_str!("../../../../corpus/reference/case/line/all-three-sections.fab"),
        include_str!("../../../../corpus/reference/case/sections/base64-streams.fab"),
        include_str!("../../../../corpus/reference/case/sections/program-and-tests.fab"),
    ];
    for source in samples {
        let before = split_frontmatter(source).expect("original corpus sections");
        let (formatted, unknown) = canonicalize_sections(source);
        assert!(unknown.is_empty());
        let after = split_frontmatter(&formatted).expect("formatted corpus sections");
        assert_eq!(after.frontmatter_text, before.frontmatter_text);
        assert_eq!(after.body, before.body);
        assert_eq!(
            after.test.map(|section| section.content),
            before.test.map(|section| section.content)
        );
        let section_payloads = |split: &radix::module::driver::SplitFrontmatter<'_>| {
            let mut sections = split
                .sections
                .iter()
                .map(|section| {
                    (
                        section.format.name().to_owned(),
                        section.stream.name().to_owned(),
                        section.content.to_owned(),
                    )
                })
                .collect::<Vec<_>>();
            sections.sort();
            sections
        };
        assert_eq!(section_payloads(&after), section_payloads(&before));
    }
}

#[test]
fn reader_excludes_one_separator_and_keeps_further_empty_lines_for_each_section_family() {
    let source = "+++ toml\nkey = 1\n\n\n+++ faber\nmain {}\n\n\n+++ faber test\ntest \"case\" {}\n\n\n+++ text stdout\nout\n\n\n";
    let split = split_frontmatter(source).expect("split sections");
    assert_eq!(split.frontmatter_text, Some("key = 1\n\n"));
    assert_eq!(split.body, "main {}\n\n");
    assert_eq!(
        split.test.expect("test payload").content,
        "test \"case\" {}\n\n"
    );
    assert_eq!(split.sections[0].content, "out\n\n\n");
}

#[test]
fn implicit_program_prefix_is_before_fixtures_after_canonicalization() {
    let source = "main {}\n\n+++ text stderr\nerr\n\n+++ text stdin\nin\n";
    let expected = "main {}\n\n+++ text stdin\nin\n\n+++ text stderr\nerr\n";
    assert_eq!(format_twice(source), expected);
}

#[test]
fn implicit_program_prefix_stays_ahead_of_latex_explain_and_still_splits() {
    let source = "main {}\n\n+++ text stdout\nok\n\n+++ latex explain\n$x = 1$\n";
    let expected = "main {}\n\n+++ latex explain\n$x = 1$\n\n+++ text stdout\nok\n";
    let actual = format_twice(source);
    assert_eq!(actual, expected);
    let split = split_frontmatter(&actual).expect("formatted code-first file must still split");
    assert_eq!(split.body, "main {}\n");
    assert_eq!(split.explain.expect("explain section").content, "$x = 1$\n");
    assert_eq!(split.sections[0].content, "ok\n");
}

#[test]
fn different_encodings_of_stdout_keep_their_relative_order() {
    let source = "+++ json stdout\n{}\n\n+++ text stdout\ntext\n\n+++ faber\nmain {}\n";
    let expected = "+++ faber\nmain {}\n\n+++ json stdout\n{}\n\n+++ text stdout\ntext\n";
    assert_eq!(format_twice(source), expected);
}
