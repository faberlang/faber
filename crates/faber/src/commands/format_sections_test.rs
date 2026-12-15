//! Unit tests for section ordering, stable unknown-section handling, separators, and payload fidelity.

use super::{canonicalize_sections, section_rank};
use radix::module::driver::{SectionFormat, SectionStream, split_frontmatter};

#[test]
fn ranks_every_marker_family_by_stream_not_encoding() {
    assert_eq!(section_rank("+++ toml"), Some(0));
    assert_eq!(section_rank("+++ latex explain"), Some(2));
    assert_eq!(section_rank("+++ faber"), Some(3));
    assert_eq!(section_rank("+++ faber test"), Some(4));
    assert_eq!(section_rank("+++ text stdin"), Some(5));
    assert_eq!(section_rank("+++ base64 stdin sha256:abc"), Some(5));
    assert_eq!(section_rank("+++ json stdout"), Some(6));
    assert_eq!(section_rank("+++ jsonl stderr"), Some(7));
    assert_eq!(section_rank("+++ sexp hir"), Some(8));
    assert_eq!(section_rank("+++ sexp air"), Some(9));
    assert_eq!(section_rank("+++ sexp mir"), Some(10));
    assert_eq!(section_rank("+++ sexp kir"), Some(11));
    assert_eq!(section_rank("+++ sexp lir"), Some(12));
    assert_eq!(section_rank("+++ lean model"), Some(13));
    assert_eq!(
        section_rank(
            "+++ lean model sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        ),
        Some(13)
    );
    assert_eq!(section_rank("+++ lean proof"), Some(14));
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
        Some(10)
    );
    assert_eq!(
        section_rank(
            "+++ sexp air sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        ),
        Some(9)
    );
    assert_eq!(section_rank("+++ sexp mir sha256:bad"), None);
    assert_eq!(section_rank("+++ sexp xir"), None);
    assert_eq!(section_rank("+++ latex notes"), None);
    assert_eq!(section_rank("+++ yaml stdout"), None);
}

#[test]
fn ir_and_lean_ranks_are_strictly_ordered_without_collisions() {
    let ranks = [
        ("+++ sexp hir", 8u8),
        ("+++ sexp air", 9),
        ("+++ sexp mir", 10),
        ("+++ sexp kir", 11),
        ("+++ sexp lir", 12),
        ("+++ lean model", 13),
        ("+++ lean proof", 14),
    ];
    let mut seen = std::collections::BTreeSet::new();
    let mut previous = None;
    for (marker, expected) in ranks {
        let rank = section_rank(marker).expect(marker);
        assert_eq!(rank, expected, "{marker}");
        assert!(seen.insert(rank), "rank {rank} collides for {marker}");
        if let Some(prev) = previous {
            assert!(rank > prev, "{marker} rank {rank} is not after {prev}");
        }
        previous = Some(rank);
    }
}

#[test]
fn license_markers_rank_after_toml_for_every_well_formed_type() {
    for marker in [
        "+++ license mit",
        "+++ license Apache-2.0",
        "+++ license BSD-3-Clause",
        "+++ license GPL-3.0-or-later",
        "+++ license LicenseRef-foo_bar+v1.2",
    ] {
        assert_eq!(section_rank(marker), Some(1), "{marker}");
    }
    for marker in [
        "+++ license",
        "+++ license ",
        "+++ license mit extra",
        "+++ license  mit",
        "+++ license mit/txt",
        "+++ license MIT License",
        "+++ licenses mit",
    ] {
        assert_eq!(section_rank(marker), None, "{marker}");
    }
}

#[test]
fn license_sections_order_after_toml_and_keep_authored_order_and_payloads_verbatim() {
    let source = "+++ faber\nmain {}\n\n+++ license mit\nMIT License\n\nCopyright (c) 2026\n\n+++ latex explain\n\\[ x \\leftarrow 1 \\]\n\n+++ license apache-2.0\n   Licensed under the Apache License, Version 2.0\n\n\n+++ text stdout\nok\n\n+++ license BSD-3-Clause\nRedistribution and use in source and binary forms.\n\n+++ toml\nlocale = \"en\"\n";
    let expected = "+++ toml\nlocale = \"en\"\n\n+++ license mit\nMIT License\n\nCopyright (c) 2026\n\n+++ license apache-2.0\n   Licensed under the Apache License, Version 2.0\n\n\n+++ license BSD-3-Clause\nRedistribution and use in source and binary forms.\n\n+++ latex explain\n\\[ x \\leftarrow 1 \\]\n\n+++ faber\nmain {}\n\n+++ text stdout\nok\n";
    assert_eq!(format_twice(&source), expected);
}

#[test]
fn latex_explain_orders_between_toml_and_faber_verbatim() {
    let source = "+++ text stdout\nok\n\n+++ faber\nmain {}\n\n+++ latex explain\n\\[\n  x \\leftarrow 1\n\\]\n\n+++ toml\nlocale = \"en\"\n";
    let expected = "+++ toml\nlocale = \"en\"\n\n+++ latex explain\n\\[\n  x \\leftarrow 1\n\\]\n\n+++ faber\nmain {}\n\n+++ text stdout\nok\n";
    assert_eq!(format_twice(source), expected);
}

#[test]
fn sexp_sections_order_after_streams_and_keep_payloads() {
    let source = "+++ sexp kir\n(kir)\n\n+++ sexp lir\n(lir)\n\n+++ sexp hir\n(hir)\n\n+++ text stderr\nerr\n\n+++ sexp mir\n(mir)\n\n+++ sexp air\n(air)\n\n+++ faber\nmain {}\n";
    let expected = "+++ faber\nmain {}\n\n+++ text stderr\nerr\n\n+++ sexp hir\n(hir)\n\n+++ sexp air\n(air)\n\n+++ sexp mir\n(mir)\n\n+++ sexp kir\n(kir)\n\n+++ sexp lir\n(lir)\n";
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

#[cfg(feature = "hir-faber")]
#[test]
fn formatter_keeps_license_sections_verbatim_and_ranks_them_after_the_header() {
    // The body is already canonical, so the run only reorders sections.
    let source = "+++ faber\nmain {\n}\n\n+++ license mit\nMIT License\n\n+++ license apache-2.0\nApache License 2.0\n\n\n+++ toml\nlocale = \"en\"\n";
    let result = super::super::format::format_single_doc(
        std::path::Path::new("license-probe.fab"),
        source,
        None,
        radix::services::DiagnosticMode::Normal,
        false,
    )
    .expect("license sections can be formatted");
    let document = result.into_document();
    let split = split_frontmatter(&document).expect("formatted document still splits");
    let payloads: Vec<&str> = split
        .license_sections()
        .into_iter()
        .map(|license| license.content)
        .collect();
    assert_eq!(payloads, ["MIT License\n", "Apache License 2.0\n\n"]);
    assert_eq!(split.body, "main {\n}\n");
    assert!(
        document.starts_with("+++ toml\nlocale = \"en\"\n\n+++ license mit\nMIT License\n\n"),
        "{document}"
    );
    assert!(
        document.ends_with("\n\n+++ faber\nmain {\n}\n"),
        "{document}"
    );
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
    assert_eq!(split.stream_sections()[0].content, "out\n");
}

#[test]
fn stdout_that_ends_in_an_empty_line_keeps_that_line_as_content() {
    let source = "+++ text stdout\nout\n\n\n+++ faber\nmain {}\n";
    let actual = format_twice(source);
    let split = split_frontmatter(&actual).expect("split canonical output");
    let stdout = split
        .stream_sections()
        .into_iter()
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
                .stream_sections()
                .into_iter()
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
    assert_eq!(split.stream_sections()[0].content, "out\n\n\n");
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
    assert_eq!(
        split.explain_section().expect("explain section").content,
        "$x = 1$\n"
    );
    assert_eq!(split.stream_sections()[0].content, "ok\n");
}

#[test]
fn different_encodings_of_stdout_keep_their_relative_order() {
    let source = "+++ json stdout\n{}\n\n+++ text stdout\ntext\n\n+++ faber\nmain {}\n";
    let expected = "+++ faber\nmain {}\n\n+++ json stdout\n{}\n\n+++ text stdout\ntext\n";
    assert_eq!(format_twice(source), expected);
}

#[test]
fn a_marker_line_inside_an_open_literal_is_not_a_section_boundary() {
    let source = "+++ text stdout\nok\n\n+++ faber\nmain {\n    let string diff ← `--- a/foo\n+++ b/foo\n`\n    print diff\n}\n";
    let expected = "+++ faber\nmain {\n    let string diff ← `--- a/foo\n+++ b/foo\n`\n    print diff\n}\n\n+++ text stdout\nok\n";
    let actual = format_twice(source);
    assert_eq!(actual, expected);
    let split = split_frontmatter(&actual).expect("the formatted file splits at its real markers");
    assert!(split.body.contains("+++ b/foo"));
    assert_eq!(split.stream_sections()[0].content, "ok\n");
}

#[test]
fn an_ir_marker_line_inside_an_open_literal_is_kept() {
    let source =
        "+++ faber\nmain {\n    let string t ← «\n+++ sexp hir\n»\n}\n\n+++ sexp mir\n(mir)\n";
    assert_eq!(
        super::drop_ir_sections(source),
        "+++ faber\nmain {\n    let string t ← «\n+++ sexp hir\n»\n}\n\n"
    );
}

#[cfg(feature = "hir-faber")]
#[test]
fn formatter_keeps_stamped_lir_ahead_of_lean_and_proof_sections() {
    let lir_hex = "c".repeat(64);
    let lean_hex = "d".repeat(64);
    // Out-of-order input with canonical body: formatter keeps stamped LIR verbatim
    // and places it after KIR (11) and ahead of lean model (13) and lean proof (14).
    let source = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ lean proof\ntheorem ok : True := by\n  trivial\n\n+++ sexp lir sha256:{lir_hex}\n(lir (schema 1) (target \"clif-host\"))\n\n+++ lean model sha256:{lean_hex}\ndef main : Unit := ()\n\n+++ faber\nmain {{\n}}\n"
    );
    let result = super::super::format::format_single_doc(
        std::path::Path::new("lir-order-probe.fab"),
        &source,
        None,
        radix::services::DiagnosticMode::Normal,
        false,
    )
    .expect("dual source with stamped LIR and lean sections formats");
    let document = result.into_document();
    let expected = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {{\n}}\n\n+++ sexp lir sha256:{lir_hex}\n(lir (schema 1) (target \"clif-host\"))\n\n+++ lean model sha256:{lean_hex}\ndef main : Unit := ()\n\n+++ lean proof\ntheorem ok : True := by\n  trivial\n"
    );
    assert_eq!(document, expected);
    let split = split_frontmatter(&document).expect("formatted document splits");
    let lir = split.lir_section().expect("LIR section kept");
    assert_eq!(lir.digest, Some(lir_hex.as_str()));
    assert!(lir.byte_offset < split.lean_model_section().expect("lean model").byte_offset);
    assert!(
        split.lean_model_section().expect("lean model").byte_offset
            < split.lean_proof_section().expect("lean proof").byte_offset
    );

    // Formatting a non-canonical body drops stale LIR while keeping lean sections.
    let non_canonical = source.replace("main {\n}", "main {}");
    let rewritten = super::super::format::format_single_doc(
        std::path::Path::new("lir-drop-probe.fab"),
        &non_canonical,
        None,
        radix::services::DiagnosticMode::Normal,
        false,
    )
    .expect("non-canonical dual source formats")
    .into_document();
    let split_rewritten = split_frontmatter(&rewritten).expect("rewritten document splits");
    assert!(
        split_rewritten.lir_section().is_none(),
        "stale LIR must be dropped when body changes: {rewritten}"
    );
    assert!(split_rewritten.lean_proof_section().is_some());
}
