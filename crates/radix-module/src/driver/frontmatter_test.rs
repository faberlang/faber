//! Tests for source-file marker parsing and zero-copy section slicing.
//!
//! Contract: the program is a bounded slice whose offset and length address the original bytes;
//! every structural failure is a named [`FrontmatterError`] variant.

use super::{
    BASE64_SECTION_CAP, FrontmatterError, SectionFormat, SectionStream, SectionWarning, SexpIrKind, SplitFrontmatter,
    split_frontmatter, stream_section_text,
};

/// The program slice must be exactly the bytes its offset addresses.
fn assert_program_addresses_source(source: &str, split: &SplitFrontmatter<'_>) {
    let start = split.body_byte_offset as usize;
    assert_eq!(&source[start..start + split.body.len()], split.body);
}

fn split_error(source: &str) -> FrontmatterError {
    split_frontmatter(source).expect_err("source should be rejected")
}

#[test]
fn sexp_ir_marker_classification() {
    for (tier, kind) in [
        ("hir", SexpIrKind::Hir),
        ("air", SexpIrKind::Air),
        ("mir", SexpIrKind::Mir),
        ("kir", SexpIrKind::Kir),
        ("lir", SexpIrKind::Lir),
    ] {
        let bare = format!("+++ sexp {tier}");
        assert_eq!(SexpIrKind::parse_marker(&bare), Some((kind, None)));
        let hex = "a1".repeat(32);
        let signed = format!("{bare} sha256:{hex}");
        assert_eq!(SexpIrKind::parse_marker(&signed), Some((kind, Some(hex.as_str()))));
    }
    for invalid in [
        "+++ sexp hir ",
        "+++  sexp hir",
        "+++ sexp\thir",
        "+++ sexp xir",
        "+++ sexp hir sha256:abc",
        "+++ sexp hir sha256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        "+++ sexp mir sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa extra",
        "+++ sexp kir\n",
    ] {
        assert_eq!(SexpIrKind::parse_marker(invalid), None, "{invalid:?}");
    }
}

#[test]
fn markerless_source_remains_the_complete_program() {
    let source = "functio ping() → vacuum {}\n";
    let split = split_frontmatter(source).expect("split");
    assert_eq!(split.frontmatter_text, None);
    assert_eq!(split.body, source);
    assert_eq!(split.body_byte_offset, 0);
    assert_eq!(split.stream_sections().len(), 0);
}

#[test]
fn padded_or_indented_plus_lines_are_not_markers() {
    let source = "main {}\n  +++ text stdout\n";
    let split = split_frontmatter(source).expect("indented line is program text");
    assert_eq!(split.body, source);
}

#[test]
fn legacy_header_without_sections_keeps_the_whole_suffix() {
    let source = "+++\nx = 1\n+++\nmain {}\n";
    let split = split_frontmatter(source).expect("legacy pair");
    assert_eq!(split.frontmatter_text, Some("x = 1\n"));
    assert_eq!(split.body, "main {}\n");
    assert_program_addresses_source(source, &split);
}

#[test]
fn legacy_header_with_sections_after_the_program() {
    let source = "+++\nlocale = \"en\"\n+++\nmain {}\n\n+++ text stdin\nin\n+++ text stdout\nhello\n";
    let split = split_frontmatter(source).expect("legacy format");
    assert_eq!(split.frontmatter_text, Some("locale = \"en\"\n"));
    assert_eq!(split.body, "main {}\n");
    assert_program_addresses_source(source, &split);
    let kinds: Vec<_> = split
        .stream_sections()
        .into_iter()
        .map(|section| section.stream)
        .collect();
    assert_eq!(kinds, [SectionStream::Stdin, SectionStream::Stdout]);
    assert_eq!(split.stream_sections()[1].content, "hello\n");
}

#[test]
fn explicit_toml_then_faber() {
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n";
    let split = split_frontmatter(source).expect("explicit header");
    assert_eq!(split.frontmatter_text, Some("locale = \"en\"\n"));
    assert_eq!(split.body, "main {}\n");
    assert_program_addresses_source(source, &split);
}

#[test]
fn explicit_toml_then_text_sections_then_program() {
    let source = "+++ toml\nlocale = \"en\"\n+++ text stdin\nin\n+++ text stdout\nout\n+++ faber\nmain {}\n";
    let split = split_frontmatter(source).expect("spec order");
    assert_eq!(split.frontmatter_text, Some("locale = \"en\"\n"));
    assert_eq!(split.body, "main {}\n");
    assert_program_addresses_source(source, &split);
    assert_eq!(split.stream_sections()[0].content, "in\n");
    assert_eq!(split.stream_sections()[1].content, "out\n");
}

#[test]
fn code_first_program_before_sections() {
    let source = "main {}\n\n+++ text stderr\nwarning\n";
    let split = split_frontmatter(source).expect("code-first format");
    assert_eq!(split.frontmatter_text, None);
    assert_eq!(split.body, "main {}\n");
    assert_eq!(split.body_byte_offset, 0);
    assert_eq!(split.stream_sections()[0].stream, SectionStream::Stderr);
    assert_eq!(split.stream_sections()[0].content, "warning\n");
    assert_eq!(
        split.stream_sections()[0].byte_offset as usize,
        source.find("warning").expect("payload")
    );
}

#[test]
fn sections_first_then_faber() {
    let source = "+++ text stdin\ninput\n+++ text stdout\noutput\n+++ text stderr\nwarning\n+++ faber\nmain {}\n";
    let split = split_frontmatter(source).expect("sections first");
    assert_eq!(split.frontmatter_text, None);
    assert_eq!(split.body, "main {}\n");
    assert_program_addresses_source(source, &split);
    let kinds: Vec<_> = split
        .stream_sections()
        .into_iter()
        .map(|section| section.stream)
        .collect();
    assert_eq!(kinds, [SectionStream::Stdin, SectionStream::Stdout, SectionStream::Stderr]);
}

#[test]
fn faber_marker_on_line_one() {
    let source = "+++ faber\nmain {}\n+++ text stderr\nwarning\n";
    let split = split_frontmatter(source).expect("program first");
    assert_eq!(split.body, "main {}\n");
    assert_program_addresses_source(source, &split);
    assert_eq!(split.stream_sections()[0].content, "warning\n");
}

#[test]
fn sections_preserve_crlf_unicode_spaces_and_final_newline_state() {
    let source = "+++ text stdin\r\n  λ  \r\n\r\n+++ faber\r\nmain {}";
    let split = split_frontmatter(source).expect("CRLF sections");
    assert_eq!(split.stream_sections()[0].content, "  λ  \r\n");
    assert_eq!(split.body, "main {}");
    assert_program_addresses_source(source, &split);
}

#[test]
fn rejects_a_leading_bom_and_an_unterminated_legacy_header() {
    assert_eq!(split_error("\u{feff}+++ toml\nx=1"), FrontmatterError::ByteOrderMark);
    assert_eq!(split_error("+++\nx = 1\n"), FrontmatterError::UnterminatedLegacyHeader);
}

#[test]
fn rejects_malformed_markers() {
    for (source, line) in [
        ("+++  text stdin\n+++ faber\nmain {}", 1),
        ("+++text stdin\n+++ faber\nmain {}", 1),
        ("main {}\n+++ text stdout \nx", 2),
        ("main {}\n+++ text\tstdout\nx", 2),
        ("main {}\n+++ text stdout extra\nx", 2),
    ] {
        let error = split_error(source);
        assert!(
            matches!(error, FrontmatterError::MalformedMarker { .. }),
            "{source:?}: {error:?}"
        );
        assert_eq!(error.line(), Some(line), "{source:?}");
        assert_eq!(error.issue(), "malformed_section_marker");
    }
}

#[test]
fn rejects_unknown_formats_and_names() {
    assert_eq!(
        split_error("+++ yaml\n+++ faber\nmain {}"),
        FrontmatterError::UnknownFormat { line: 1, format: "yaml".to_owned() }
    );
    assert_eq!(
        split_error("+++ text other\n+++ faber\nmain {}"),
        FrontmatterError::UnknownName { line: 1, format: "text".to_owned(), name: "other".to_owned() }
    );
    assert_eq!(
        split_error("+++ text\n+++ faber\nmain {}"),
        FrontmatterError::UnknownName { line: 1, format: "text".to_owned(), name: String::new() }
    );
    assert_eq!(
        split_error("+++ faber util\nmain {}"),
        FrontmatterError::UnknownName { line: 1, format: "faber".to_owned(), name: "util".to_owned() }
    );
}

#[test]
fn rejects_duplicate_sections() {
    let error = split_error("+++ text stdout\na\n+++ faber\nmain {}\n+++ text stdout\nb");
    assert_eq!(
        error,
        FrontmatterError::DuplicateSection { line: 5, section: "text stdout".to_owned() }
    );

    let error = split_error("main {}\n+++ faber\nmain {}\n");
    assert_eq!(
        error,
        FrontmatterError::DuplicateSection { line: 2, section: "faber".to_owned() }
    );

    let error = split_error("+++\nx = 1\n+++\nmain {}\n+++ faber\nmain {}\n");
    assert_eq!(
        error,
        FrontmatterError::DuplicateSection { line: 5, section: "faber".to_owned() }
    );
}

#[test]
fn rejects_toml_not_on_line_one() {
    assert_eq!(
        split_error("\n+++ toml\nx = 1\n+++ faber\nmain {}"),
        FrontmatterError::TomlNotFirstLine { line: 2 }
    );
    assert_eq!(
        split_error("+++ faber\nmain {}\n+++ toml\nx = 1\n"),
        FrontmatterError::TomlNotFirstLine { line: 3 }
    );
    assert_eq!(
        split_error("+++\nx = 1\n+++\nmain {}\n+++ toml\n"),
        FrontmatterError::TomlNotFirstLine { line: 5 }
    );
}

#[test]
fn rejects_missing_and_empty_program_sections() {
    assert_eq!(split_error("+++ text stdin\ndata\n"), FrontmatterError::MissingProgram);
    assert_eq!(split_error("+++ toml\nx = 1\nmain {}\n"), FrontmatterError::MissingProgram);
    assert_eq!(split_error("  \n+++ text stdout\nx"), FrontmatterError::MissingProgram);
    assert_eq!(
        split_error("+++ faber\n \n+++ text stdout\nx"),
        FrontmatterError::EmptyProgram { line: 1 }
    );
    assert_eq!(
        split_error("+++\nx = 1\n+++\n\n+++ text stdout\nx"),
        FrontmatterError::EmptyProgram { line: 3 }
    );
}

#[test]
fn toml_header_needs_faber_not_a_bare_closer() {
    let error = split_error("+++ toml\nlocale = \"en\"\n+++\nmain {}");
    assert_eq!(error, FrontmatterError::TomlClosedByBareMarker { line: 3 });
    assert_eq!(error.issue(), "toml_closed_by_bare_marker");
}

#[test]
fn bare_markers_are_valid_only_as_the_line_one_pair() {
    assert_eq!(split_error("main {}\n+++\n"), FrontmatterError::StrayBareMarker { line: 2 });
    assert_eq!(
        split_error("+++\nx = 1\n+++\nmain {}\n+++\n"),
        FrontmatterError::StrayBareMarker { line: 5 }
    );
    assert_eq!(
        split_error("+++\nx = 1\n+++ text stdout\n+++\nmain {}\n"),
        FrontmatterError::MarkerInsideLegacyHeader { line: 3 }
    );
}

#[test]
fn a_marker_line_inside_a_multiline_string_is_payload() {
    // The `«` opens on line 2, so every later `+++` line lies inside the literal.
    let source = "main {\n    let string t ← «+++ toml\nlocale = \"en\"\n+++ text stdout\nhello\n»\n    print t\n}\n";
    let split = split_frontmatter(source).expect("a marker line inside «…» does not split");
    assert!(split.stream_sections().is_empty());
    assert_program_addresses_source(source, &split);

    let source = "main {\n    let string t ← «\n+++ toml\n»\n}\n";
    let split = split_frontmatter(source).expect("a line-start marker inside «…» does not split");
    assert!(split.body.contains("+++ toml"));
}

#[test]
fn every_error_has_a_unique_nonempty_issue() {
    let errors = [
        FrontmatterError::ByteOrderMark,
        FrontmatterError::UnterminatedLegacyHeader,
        FrontmatterError::SourceTooLarge,
        FrontmatterError::MalformedMarker { line: 1, marker: "+++x".to_owned() },
        FrontmatterError::UnknownFormat { line: 1, format: "yaml".to_owned() },
        FrontmatterError::UnknownName { line: 1, format: "text".to_owned(), name: "x".to_owned() },
        FrontmatterError::DuplicateSection { line: 1, section: "faber".to_owned() },
        FrontmatterError::TomlNotFirstLine { line: 2 },
        FrontmatterError::StrayBareMarker { line: 2 },
        FrontmatterError::MarkerInsideLegacyHeader { line: 2 },
        FrontmatterError::TomlClosedByBareMarker { line: 2 },
        FrontmatterError::MissingProgram,
        FrontmatterError::EmptyProgram { line: 1 },
        FrontmatterError::EmptyTest { line: 1 },
        FrontmatterError::Base64HashMissing { line: 1, actual: "00".to_owned() },
        FrontmatterError::Base64HashMismatch { line: 1, actual: "00".to_owned() },
        FrontmatterError::InvalidBase64 { line: 1, reason: "bad".to_owned() },
        FrontmatterError::SectionAfterSignature { line: 5, section: "faber".to_owned() },
        FrontmatterError::SignedDocumentImmutable { line: 4 },
    ];
    let mut issues: Vec<_> = errors.iter().map(FrontmatterError::issue).collect();
    issues.sort_unstable();
    issues.dedup();
    assert!(errors.iter().all(|error| !error.issue().is_empty()));
    assert_eq!(issues.len(), errors.len());
}

#[test]
fn a_test_section_splits_beside_the_program_in_any_order() {
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n\n+++ faber test\ntest \"t\" {}\n";
    let split = split_frontmatter(source).expect("program plus test section");
    assert_eq!(split.body, "main {}\n");
    let test = split.test.expect("test section present");
    assert_eq!(test.content, "test \"t\" {}\n");
    assert_eq!(test.line, 7);
    assert!(!split.is_test_only());

    // Test first, program after: the free-order rule.
    let source = "+++ faber test\ntest \"t\" {}\n\n+++ faber\nmain {}\n";
    let split = split_frontmatter(source).expect("test before program");
    assert_eq!(split.body, "main {}\n");
    assert_eq!(split.test.expect("test section").content, "test \"t\" {}\n");
}

#[test]
fn a_test_only_file_is_valid_and_carries_no_program() {
    let source = "+++ faber test\nimport from \"./metrics\" metrics\n\ntest \"accuracy\" {}\n";
    let split = split_frontmatter(source).expect("test-only file");
    assert!(split.is_test_only());
    assert_eq!(split.body, "");
    let test = split.test.expect("test section");
    assert_eq!(test.content, "import from \"./metrics\" metrics\n\ntest \"accuracy\" {}\n");
    assert_eq!(test.line, 1);
}

#[test]
fn code_first_program_may_carry_a_test_section() {
    let source = "main { print 1 }\n\n+++ faber test\ntest \"t\" {}\n";
    let split = split_frontmatter(source).expect("code-first program with tests");
    assert_eq!(split.body, "main { print 1 }\n");
    assert_eq!(split.test.expect("test").line, 3);
    assert!(!split.is_test_only());
}

#[test]
fn test_sections_are_unique_and_must_not_be_empty() {
    assert_eq!(
        split_error("+++ faber test\nt {}\n+++ faber test\nu {}\n"),
        FrontmatterError::DuplicateSection { line: 3, section: "faber test".to_owned() }
    );
    assert_eq!(
        split_error("+++ faber test\n+++ faber\nmain {}\n"),
        FrontmatterError::EmptyTest { line: 1 }
    );
}

#[test]
fn a_stream_section_satisfies_the_faber_section_rule_with_a_test() {
    // A test section alone satisfies "at least one Faber section" beside stream sections.
    let split = split_frontmatter("+++ faber test\nt {}\n\n+++ text stdout\nout\n").expect("test plus stream");
    assert!(split.is_test_only());
    assert_eq!(split.stream_sections()[0].content, "out\n");
}

#[test]
fn faber_takes_only_the_reserved_test_name() {
    assert_eq!(
        split_error("+++ faber\nmain {}\n+++ faber other\nt {}\n"),
        FrontmatterError::UnknownName { line: 3, format: "faber".to_owned(), name: "other".to_owned() }
    );
}

/// The twelve conformance examples of prior work, as splitter cases with
/// their expected results recorded. Ten of them also live as real corpus files
/// under `corpus/reference/case/sections/` (the tree requires headers, so the
/// headerless code-first form and the split-failing marker collision are
/// recorded here only); `corpus/reference/case/line/all-three-sections.fab` is
/// example 4's tree twin.
#[test]
fn the_twelve_section_conformance_examples_split_as_specified() {
    // 1. A plain library module, no markers: the whole file is the program.
    let split = split_frontmatter(
        "# Text helpers shared by the quote service.\n\n@ public\nfn cents(signed amount) → string {\n    return \"§.§\"(amount / 100, amount % 100)\n}\n",
    )
    .expect("example 1 splits");
    assert!(split.test.is_none());
    assert!(split.body.contains("fn cents"));

    // 2. Code first, no header: the program runs to the first marker.
    let split = split_frontmatter("main {\n    print 2 + 2\n}\n\n+++ text stdout\n4\n").expect("example 2 splits");
    assert_eq!(split.body, "main {\n    print 2 + 2\n}\n");
    assert!(split.test.is_none());
    assert_eq!(split.stream_sections()[0].content, "4\n");

    // 3. Legacy header plus a section.
    let split = split_frontmatter(
        "+++\nlocale = \"en\"\n+++\nmain {\n    let wrapping<u32> max ← 4294967295\n    print max + 1\n}\n\n+++ text stdout\n0\n",
    )
    .expect("example 3 splits");
    assert_eq!(split.frontmatter_text, Some("locale = \"en\"\n"));
    assert!(split.body.starts_with("main {"));

    // 4. Spec order: input, expected output, then the program (tree twin:
    // corpus/reference/case/line/all-three-sections.fab).
    let split = split_frontmatter(
        "+++ toml\nterm = \"line\"\nlocale = \"en\"\n\n+++ text stdin\n10\nforty\n32\n\n+++ text stdout\ntotal 42\n\n+++ text stderr\nskipped: «forty»\n\n+++ faber\nmain { … }\n",
    )
    .expect("example 4 splits");
    assert_eq!(split.stream_sections().len(), 3);
    assert_eq!(split.stream_sections()[0].stream, super::SectionStream::Stdin);

    // 5. Code and its tests in one file.
    let split = split_frontmatter(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn double(signed x) → signed {\n    return x * 2\n}\n\nmain {\n    print double(21)\n}\n\n+++ faber test\ntest \"doubles\" {\n    assert double(21) ≡ 42\n}\n\n+++ text stdout\n42\n",
    )
    .expect("example 5 splits");
    assert!(split.body.contains("fn double"));
    assert_eq!(
        split.test.expect("example 5 has tests").content,
        "test \"doubles\" {\n    assert double(21) ≡ 42\n}\n"
    );
    assert!(!split.is_test_only());

    // 6. A test-only file.
    let split = split_frontmatter(
        "+++ faber test\nimport from \"./metrics\" metrics\n\ntest \"accuracy of a perfect batch is one\" {\n    …\n}\n",
    )
    .expect("example 6 splits");
    assert!(split.is_test_only());
    assert_eq!(split.body, "");

    // 7. A Norma-style module with tests in a section and no main.
    let split = split_frontmatter(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn clamp(signed x, signed lo, signed hi) → signed {\n    if x ≺ lo then return lo\n    if x ≻ hi then return hi\n    return x\n}\n\n+++ faber test\ntest \"inside the range is unchanged\" {\n    assert clamp(5, 0, 10) ≡ 5\n}\ntest \"below the range takes the floor\" {\n    assert clamp(-3, 0, 10) ≡ 0\n}\n",
    )
    .expect("example 7 splits");
    assert!(split.body.contains("fn clamp"));
    assert!(split.test.is_some());

    // 8. A runtime trap: stream sections describe `faber run`; the header exit
    // and the trap code are the contract, the stderr text documents the
    // reference wording (operator ruling 2026-11-04).
    let split = split_frontmatter(
        "+++ toml\nlocale = \"en\"\nexit = 70\n\n+++ faber\nmain {\n    let list<signed> xs ← [1, 2]\n    print xs[5]\n}\n\n+++ text stderr\nerror: array index out of bounds\n",
    )
    .expect("example 8 splits");
    assert_eq!(split.stream_sections()[0].stream, super::SectionStream::Stderr);
    assert!(split.test.is_none());

    // 9. A compile-time reject: the expectation lives in the header.
    let reject_source = format!(
        "+++ toml\nlocale = \"en\"\ndiagnostics = [\"{}\"]\n\n+++ faber\nmain {{\n    assert 1 ≡ 1 else \"m\"\n}}\n",
        crate::diagnostics::DiagnosticId::AssertElseRejected.code()
    );
    let split = split_frontmatter(&reject_source).expect("example 9 splits");
    assert!(split.body.contains("else"));

    // 10. Latin: the header locale applies to every Faber section.
    let split = split_frontmatter(
        "+++\nlocale = \"la\"\n+++\nfunctio par(signatus n) → bivalens {\n    redde n % 2 ≡ 0\n}\n\nincipit {\n    nota par(4)\n    nota par(7)\n}\n\n+++ text stdout\nverum\nfalsum\n",
    )
    .expect("example 10 splits");
    assert!(split.body.contains("functio par"));

    // 11. A marker collision inside an open guillemet literal: every `+++` line is
    // string payload, so the file stays one marker-less program.
    let split = split_frontmatter(
        "main {\n    let string template ← «\n+++ toml\nlocale = \"en\"\n+++ text stdout\nhello\n»\n    print template\n}\n",
    )
    .expect("example 11 splits");
    assert!(split.frontmatter_text.is_none() && split.stream_sections().is_empty());
    assert!(
        split
            .body
            .starts_with("main {\n    let string template ← «\n+++ toml")
    );

    // 12. A documented limit of the whitespace rule: the trailing blank stdin
    // line is normalized away, so the fed stream has two lines, not three.
    let split = split_frontmatter("+++ text stdin\nfirst\nsecond\n\n+++ faber\nmain { … counts lines read … }\n")
        .expect("example 12 splits");
    let fed = super::normalize_section_text(split.stream_sections()[0].content);
    assert_eq!(fed, "first\nsecond");
}

/// A `base64 <stream>` marker line with the correct digest for `bytes`, and its wrapped payload.
fn base64_section(stream: &str, bytes: &[u8]) -> String {
    format!(
        "+++ base64 {stream} sha256:{}\n{}",
        handroll::sha256_hex(bytes),
        handroll::base64::encode_wrapped(bytes)
    )
}

#[test]
fn json_jsonl_and_base64_streams_split_with_their_format() {
    let source = format!(
        "main {{}}\n+++ json stdout\n{{\"a\": 1}}\n+++ jsonl stderr\n{{}}\n[]\n{}",
        base64_section("stdin", b"hi\n")
    );
    let split = split_frontmatter(&source).expect("formats");
    let shapes: Vec<_> = split
        .stream_sections()
        .into_iter()
        .map(|section| (section.format, section.stream))
        .collect();
    assert_eq!(
        shapes,
        [
            (SectionFormat::Json, SectionStream::Stdout),
            (SectionFormat::Jsonl, SectionStream::Stderr),
            (SectionFormat::Base64, SectionStream::Stdin),
        ]
    );
    assert_eq!(split.stream_sections()[0].bytes(), b"{\"a\": 1}\n");
    assert_eq!(split.stream_sections()[2].bytes(), b"hi\n");
    assert!(split.warnings.is_empty());
}

#[test]
fn a_stream_appears_once_whatever_its_format() {
    let error = split_error("main {}\n+++ text stdout\na\n+++ json stdout\n1\n");
    assert_eq!(
        error,
        FrontmatterError::DuplicateSection { line: 4, section: "json stdout".to_owned() }
    );
}

#[test]
fn base64_digest_is_required_and_checked() {
    let actual = handroll::sha256_hex(b"hi\n");
    assert_eq!(
        split_error("main {}\n+++ base64 stdout\naGkK\n"),
        FrontmatterError::Base64HashMissing { line: 2, actual: actual.clone() }
    );
    let wrong = format!("main {{}}\n+++ base64 stdout sha256:{}\naGkK\n", "0".repeat(64));
    assert_eq!(
        split_error(&wrong),
        FrontmatterError::Base64HashMismatch { line: 2, actual: actual.clone() }
    );
    let bad = format!("main {{}}\n+++ base64 stdout sha256:{actual}\naGk!\n");
    assert!(matches!(split_error(&bad), FrontmatterError::InvalidBase64 { line: 2, .. }));
}

#[test]
fn digest_spelling_and_placement_are_strict() {
    for source in [
        "main {}\n+++ base64 stdout sha256:abc\naGkK\n",
        "main {}\n+++ base64 stdout md5:00\naGkK\n",
        "main {}\n+++ text stdout sha256:0000000000000000000000000000000000000000000000000000000000000000\nx\n",
    ] {
        assert!(
            matches!(split_error(source), FrontmatterError::MalformedMarker { .. }),
            "{source:?}"
        );
    }
    assert_eq!(
        split_error("main {}\n+++ json config\n{}\n"),
        FrontmatterError::UnknownName { line: 2, format: "json".to_owned(), name: "config".to_owned() }
    );
}

#[test]
fn oversized_and_unwrapped_base64_warn_but_split() {
    let big = vec![7u8; BASE64_SECTION_CAP + 1];
    let source = format!("main {{}}\n{}", base64_section("stdout", &big));
    let split = split_frontmatter(&source).expect("over the cap still splits");
    assert_eq!(
        split.warnings,
        [SectionWarning::Base64OverCap { line: 2, bytes: BASE64_SECTION_CAP + 1 }]
    );

    let bytes = [1u8; 120];
    let one_line = handroll::base64::encode_wrapped(&bytes).replace('\n', "");
    let source = format!(
        "main {{}}\n+++ base64 stdout sha256:{}\n{one_line}\n",
        handroll::sha256_hex(bytes)
    );
    let split = split_frontmatter(&source).expect("unwrapped still splits");
    assert_eq!(split.warnings, [SectionWarning::Base64LineTooLong { line: 2 }]);
}

#[test]
fn stream_section_text_returns_the_canonical_payload() {
    let source = "+++ toml\nlocale = \"en\"\n\n+++ text stdin\nin  \n\n+++ text stdout\n\nout\n\n\n+++ text stderr\n\n+++ faber\nmain {}\n";
    assert_eq!(stream_section_text(source, SectionStream::Stdout).as_deref(), Some("out\n"));
    assert_eq!(stream_section_text(source, SectionStream::Stdin).as_deref(), Some("in\n"));
    assert_eq!(stream_section_text(source, SectionStream::Stderr).as_deref(), Some(""));
    assert_eq!(stream_section_text("main {}\n", SectionStream::Stdout), None);
    assert_eq!(stream_section_text("+++ text stdout\n+++ bogus\n", SectionStream::Stdout), None);
}

#[test]
fn stream_section_text_decodes_base64_exactly() {
    let source = format!("{}\n+++ faber\nmain {{}}\n", base64_section("stdout", b"a\n\n"));
    assert_eq!(stream_section_text(&source, SectionStream::Stdout).as_deref(), Some("a\n\n"));
}

/// The three stream-format corpus fixtures an external highlighter or site must
/// also recognize; the splitter keeps every payload opaque to Faber lexing.
#[test]
fn stream_format_corpus_fixtures_split_with_their_marker_rule() {
    let json: &str = include_str!("../../../../corpus/reference/case/sections/json-stdout.fab");
    let split = split_frontmatter(json).expect("json fixture");
    assert_eq!(
        split.body,
        "main {\n    print «{\"label\":\"caf\\\\u00e9\",\"items\":[1,2],\"total\":42.0}»\n}\n"
    );
    assert_eq!(split.stream_sections().len(), 1);
    assert_eq!(split.stream_sections()[0].format, SectionFormat::Json);
    assert_eq!(split.stream_sections()[0].stream, SectionStream::Stdout);
    assert_eq!(
        split.stream_sections()[0].content,
        "{\"total\": 42, \"items\": [1, 2], \"label\": \"café\"}\n"
    );

    let jsonl: &str = include_str!("../../../../corpus/reference/case/sections/jsonl-stdout.fab");
    let split = split_frontmatter(jsonl).expect("jsonl fixture");
    assert_eq!(
        split.body,
        "main {\n    print «{\"ok\":true,\"id\":1}»\n    print «{\"ok\":false,\"id\":2.0}»\n}\n"
    );
    assert_eq!(split.stream_sections().len(), 1);
    assert_eq!(split.stream_sections()[0].format, SectionFormat::Jsonl);
    assert_eq!(split.stream_sections()[0].stream, SectionStream::Stdout);
    assert_eq!(
        split.stream_sections()[0].bytes(),
        b"{\"id\": 1, \"ok\": true}\n\n{\"id\": 2, \"ok\": false}\n"
    );

    let base64: &str = include_str!("../../../../corpus/reference/case/sections/base64-streams.fab");
    let split = split_frontmatter(base64).expect("base64 fixture");
    assert_eq!(
        split.body,
        "main {\n    let _ a ← line\n    let _ b ← line\n    print a\n    print b\n}\n"
    );
    let streams: Vec<_> = split
        .stream_sections()
        .into_iter()
        .map(|section| section.stream)
        .collect();
    assert_eq!(streams, [SectionStream::Stdin, SectionStream::Stdout]);
    assert!(
        split
            .stream_sections()
            .into_iter()
            .all(|section| section.format == SectionFormat::Base64)
    );
    assert_eq!(split.stream_sections()[0].bytes(), b"one  \ntwo\n");
    assert_eq!(split.stream_sections()[1].bytes(), b"one  \ntwo\n");
    assert_eq!(
        stream_section_text(base64, SectionStream::Stdout).as_deref(),
        Some("one  \ntwo\n")
    );
}

#[test]
fn shebang_before_toml_header_and_test_section() {
    let source = "#!/usr/bin/env fsh\n+++ toml\nlocale = \"la\"\n\n+++ faber\nincipit {\n    scribe \"salve\"\n}\n\n+++ faber test\nproba \"ok\" {\n    affirma verum\n}\n";
    let split = split_frontmatter(source).expect("shebang + toml + faber + test");
    assert_eq!(split.shebang, Some("#!/usr/bin/env fsh\n"));
    assert_eq!(split.frontmatter_text, Some("locale = \"la\"\n"));
    assert_eq!(split.body, "incipit {\n    scribe \"salve\"\n}\n");
    assert_program_addresses_source(source, &split);
    let test = split.test.expect("test section");
    assert_eq!(test.content, "proba \"ok\" {\n    affirma verum\n}\n");
    assert_eq!(test.line, 10);
}

#[test]
fn shebang_before_markerless_program_peels_shebang_with_exact_offset() {
    let source = "#!/usr/bin/env fsh\nmain {\n    print \"hi\"\n}\n";
    let split = split_frontmatter(source).expect("shebang + plain program");
    assert_eq!(split.shebang, Some("#!/usr/bin/env fsh\n"));
    assert_eq!(split.frontmatter_text, None);
    assert_eq!(split.body, "main {\n    print \"hi\"\n}\n");
    assert_eq!(split.body_byte_offset, 19);
    assert_program_addresses_source(source, &split);
}

#[test]
fn shebang_before_code_first_program_and_test_section() {
    let source =
        "#!/usr/bin/env fsh\nmain {\n    print \"hi\"\n}\n\n+++ faber test\ntest \"ok\" {\n    assert true\n}\n";
    let split = split_frontmatter(source).expect("shebang + code-first + test");
    assert_eq!(split.shebang, Some("#!/usr/bin/env fsh\n"));
    assert_eq!(split.frontmatter_text, None);
    assert_eq!(split.body, "main {\n    print \"hi\"\n}\n");
    assert_program_addresses_source(source, &split);
    assert!(split.test.is_some());
}

#[test]
fn shebang_before_legacy_bare_header_and_crlf() {
    let source = "#!/usr/bin/env fsh\r\n+++\r\nlocale = \"en\"\r\n+++\r\nmain {}\r\n";
    let split = split_frontmatter(source).expect("shebang + legacy header");
    assert_eq!(split.shebang, Some("#!/usr/bin/env fsh\r\n"));
    assert_eq!(split.frontmatter_text, Some("locale = \"en\"\r\n"));
    assert_eq!(split.body, "main {}\r\n");
    assert_program_addresses_source(source, &split);
}

#[test]
fn shebang_followed_by_blank_line_rejects_toml_header_on_line_three() {
    let source = "#!/usr/bin/env fsh\n\n+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n";
    assert_eq!(split_error(source), FrontmatterError::TomlNotFirstLine { line: 3 });
}

#[test]
fn sexp_marker_errors_distinguish_tier_and_digest() {
    assert_eq!(
        super::parse_sexp_marker("+++ sexp xir", 3),
        Err(FrontmatterError::UnknownName { line: 3, format: "sexp".into(), name: "xir".into() })
    );
    for text in ["+++ sexp hir sha256:abc", "+++ sexp mir extra word", "+++ sexp  hir"] {
        assert_eq!(
            super::parse_sexp_marker(text, 7),
            Err(FrontmatterError::MalformedMarker { line: 7, marker: text.into() })
        );
    }
}

#[test]
fn sexp_ir_sections_split_and_address_original_source() {
    let hash = "a".repeat(64);
    let air_hash = "b".repeat(64);
    let source = format!(
        "#!/usr/bin/env fsh\r\n+++ sexp mir sha256:{hash}\r\n(mir)\r\n\r\n+++ faber\r\nmain {{}}\r\n\r\n+++ sexp hir\r\n(hir)\r\n\r\n+++ sexp air sha256:{air_hash}\r\n(air)\r\n\r\n+++ sexp kir\r\n(kir)\r\n"
    );
    let split = split_frontmatter(&source).unwrap();
    assert!(!split.is_ir_only());
    assert_program_addresses_source(&source, &split);
    assert_eq!(split.body, "main {}\r\n");
    assert_eq!(split.mir_section().unwrap().digest, Some(hash.as_str()));
    assert_eq!(split.air_section().unwrap().digest, Some(air_hash.as_str()));
    assert_eq!(split.air_section().unwrap().content, "(air)\r\n");
    for section in [
        split.hir_section().unwrap(),
        split.air_section().unwrap(),
        split.mir_section().unwrap(),
        split.kir_section().unwrap(),
    ] {
        let start = section.byte_offset as usize;
        assert_eq!(&source[start..start + section.content.len()], section.content);
    }
    let ir_only = split_frontmatter("+++ sexp kir\n(kir)\n\n+++ sexp hir\n(hir)\n").unwrap();
    assert!(ir_only.is_ir_only());
    assert_eq!(ir_only.body_byte_offset, ir_only.kir_section().unwrap().byte_offset);
    assert_program_addresses_source("+++ sexp kir\n(kir)\n\n+++ sexp hir\n(hir)\n", &ir_only);
    assert!(!split_frontmatter("main {}\n").unwrap().is_ir_only());
    assert!(
        !split_frontmatter("+++ faber test\ntest {}\n\n+++ sexp hir\n(hir)\n")
            .unwrap()
            .is_ir_only()
    );
}

#[test]
fn sexp_ir_sections_reject_bad_markers_and_payloads() {
    assert_eq!(
        split_error("+++ sexp hir\n(a)\n\n+++ sexp hir\n(b)\n"),
        FrontmatterError::DuplicateSection { line: 4, section: "sexp hir".into() }
    );
    assert_eq!(
        split_error("+++ sexp mir\n \n"),
        FrontmatterError::EmptySexpIrSection { line: 1 }
    );
    assert_eq!(
        split_error("+++ sexp xir\n(x)\n"),
        FrontmatterError::UnknownName { line: 1, format: "sexp".into(), name: "xir".into() }
    );
    for marker in ["+++ sexp kir sha256:bad", "+++ sexp hir extra word", "+++ sexp  hir"] {
        assert!(matches!(
            split_error(&format!("{marker}\n(x)\n")),
            FrontmatterError::MalformedMarker { .. }
        ));
    }
}

#[test]
fn portable_air_splice_appends_inserts_before_mir_and_is_idempotent() {
    let stamp1 = "a".repeat(64);
    let stamp2 = "b".repeat(64);
    let payload1 = "(air (schema 1) (types) (origins) (functions) (companions))\n";
    let payload2 = "(air (schema 1) (types (t0 (f64))) (origins) (functions) (companions))\n";

    let original =
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain { print 1 }\n\n+++ faber test\ntest \"t\" { assert 1 == 1 }\n";
    let appended = super::splice_air_section(original, Some(&stamp1), payload1).expect("append AIR");
    assert!(appended.starts_with(original));
    let split = split_frontmatter(&appended).expect("appended parses");
    let air = split.air_section().expect("AIR section present");
    assert_eq!(air.digest, Some(stamp1.as_str()));
    assert_eq!(air.content, payload1);
    let idempotent = super::splice_air_section(&appended, Some(&stamp1), payload1).expect("idempotent");
    assert_eq!(idempotent, appended);

    let with_mir = format!("{original}\n+++ sexp mir\n(mir)\n");
    let inserted = super::splice_air_section(&with_mir, Some(&stamp1), payload1).expect("insert before mir");
    let split_ins = split_frontmatter(&inserted).expect("inserted parses");
    assert!(
        split_ins
            .ir_sections()
            .iter()
            .position(|s| s.kind == SexpIrKind::Air)
            < split_ins
                .ir_sections()
                .iter()
                .position(|s| s.kind == SexpIrKind::Mir)
    );

    let replaced = super::splice_air_section(&appended, Some(&stamp2), payload2).expect("replace AIR");
    let split_rep = split_frontmatter(&replaced).expect("replaced parses");
    assert_eq!(split_rep.air_section().expect("air").digest, Some(stamp2.as_str()));
    assert_eq!(split_rep.air_section().expect("air").content, payload2);
}

#[test]
fn sexp_ir_analysis_role_classifies_every_tier_explicitly() {
    use super::SexpIrAnalysisRole;

    assert_eq!(SexpIrKind::Hir.analysis_role(), SexpIrAnalysisRole::Used);
    assert_eq!(SexpIrKind::Air.analysis_role(), SexpIrAnalysisRole::Ignored);
    assert_eq!(SexpIrKind::Mir.analysis_role(), SexpIrAnalysisRole::Ignored);
    assert_eq!(SexpIrKind::Kir.analysis_role(), SexpIrAnalysisRole::Ignored);
    assert_eq!(SexpIrKind::Lir.analysis_role(), SexpIrAnalysisRole::Ignored);
}

#[test]
fn portable_lir_splice_appends_inserts_before_lean_replaces_and_is_idempotent() {
    let stamp1 = "c".repeat(64);
    let stamp2 = "d".repeat(64);
    let payload1 = "(lir (schema 1) (target \"clif-host\"))\n";
    let payload2 = "(lir (schema 1) (target \"clif-host\") (entry))\n";

    let original =
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain { print 1 }\n\n+++ faber test\ntest \"t\" { assert 1 == 1 }\n";
    let appended = super::splice_lir_section(original, Some(&stamp1), payload1).expect("append LIR");
    assert!(appended.starts_with(original));
    let split = split_frontmatter(&appended).expect("appended parses");
    let lir = split.lir_section().expect("LIR section present");
    assert_eq!(lir.digest, Some(stamp1.as_str()));
    assert_eq!(lir.content, payload1);
    let idempotent = super::splice_lir_section(&appended, Some(&stamp1), payload1).expect("idempotent");
    assert_eq!(idempotent, appended);

    // Inserts ahead of lean model and lean proof sections when absent.
    let with_lean = format!(
        "{original}\n+++ sexp kir\n(kir)\n\n+++ lean model sha256:{stamp1}\ndef ok : Unit := ()\n\n+++ lean proof\ntheorem ok : True := by trivial\n"
    );
    let inserted = super::splice_lir_section(&with_lean, Some(&stamp1), payload1).expect("insert before lean");
    let split_ins = split_frontmatter(&inserted).expect("inserted parses");
    let lir_offset = split_ins.lir_section().expect("LIR").byte_offset;
    let kir_offset = split_ins.kir_section().expect("KIR").byte_offset;
    let model_offset = split_ins
        .lean_model_section()
        .expect("lean model")
        .byte_offset;
    let proof_offset = split_ins
        .lean_proof_section()
        .expect("lean proof")
        .byte_offset;
    assert!(kir_offset < lir_offset, "LIR must follow KIR");
    assert!(lir_offset < model_offset, "LIR must precede lean model");
    assert!(model_offset < proof_offset, "lean model must precede lean proof");

    // Replacing existing LIR preserves surrounding sections including lean sections.
    let replaced = super::splice_lir_section(&inserted, Some(&stamp2), payload2).expect("replace LIR");
    let split_rep = split_frontmatter(&replaced).expect("replaced parses");
    assert_eq!(
        split_rep
            .ir_sections()
            .into_iter()
            .filter(|s| s.kind == SexpIrKind::Lir)
            .count(),
        1
    );
    assert_eq!(split_rep.lir_section().expect("lir").digest, Some(stamp2.as_str()));
    assert_eq!(split_rep.lir_section().expect("lir").content, payload2);
    assert!(split_rep.lean_model_section().is_some());
    assert!(split_rep.lean_proof_section().is_some());

    // Body without trailing newline matches `body_after_lir_splice` after append.
    let no_nl = "+++ faber\nmain {}";
    let split_no_nl = split_frontmatter(no_nl).expect("split no_nl");
    let expected_body = super::body_after_lir_splice(no_nl, &split_no_nl);
    let spliced_no_nl = super::splice_lir_section(no_nl, Some(&stamp1), payload1).expect("splice no_nl");
    let split_after = split_frontmatter(&spliced_no_nl).expect("split after");
    assert_eq!(split_after.body, expected_body.as_ref());

    // Rejects empty/whitespace payload.
    assert!(super::splice_lir_section(original, Some(&stamp1), "   \n").is_err());
}

#[test]
fn portable_hir_splice_appends_replaces_preserves_other_sections_and_is_idempotent() {
    let stamp1 = "a".repeat(64);
    let stamp2 = "b".repeat(64);
    let payload1 = "(\n  artifact\n  (one)\n)\n";
    let payload2 = "(\n  artifact\n  (two)\n)\n";

    // Append to a multi-section file with CRLF frontmatter, comments, test, and stdout sections.
    let original = "+++ toml\r\n# keep comment\r\nlocale = \"en\"\r\n\r\n+++ faber\r\nmain { print 1 }\r\n\r\n+++ faber test\r\ntest \"t\" { assert 1 == 1 }\r\n\r\n+++ text stdout\r\n1\r\n";
    let appended = super::splice_hir_section(original, &stamp1, payload1).expect("append HIR");
    assert!(appended.starts_with(original));
    let split = split_frontmatter(&appended).expect("appended parses");
    assert_eq!(split.body, "main { print 1 }\r\n");
    assert_eq!(split.test.expect("test preserved").content, "test \"t\" { assert 1 == 1 }\r\n");
    assert_eq!(split.stream_sections()[0].content, "1\r\n");
    let hir = split.hir_section().expect("HIR section present");
    assert_eq!(hir.digest, Some(stamp1.as_str()));
    assert_eq!(hir.content, payload1);

    // Re-splicing with the same stamp and payload is byte-identical.
    let idempotent = super::splice_hir_section(&appended, &stamp1, payload1).expect("idempotent splice");
    assert_eq!(idempotent, appended);

    // Replacing an existing HIR section in the middle preserves all surrounding bytes verbatim.
    let middle = format!(
        "+++ toml\r\nlocale = \"en\"\r\n\r\n+++ faber\r\nmain {{ print 1 }}\r\n\r\n+++ sexp hir sha256:{stamp1}\n{payload1}\n+++ text stdout\r\n1\r\n"
    );
    let replaced = super::splice_hir_section(&middle, &stamp2, payload2).expect("replace middle HIR");
    let expected = format!(
        "+++ toml\r\nlocale = \"en\"\r\n\r\n+++ faber\r\nmain {{ print 1 }}\r\n\r\n+++ sexp hir sha256:{stamp2}\n{payload2}\n+++ text stdout\r\n1\r\n"
    );
    assert_eq!(replaced, expected);

    // Appending to a marker-free file without a trailing newline matches body_after_hir_splice.
    let no_nl = "main { print 1 }";
    let split_no_nl = split_frontmatter(no_nl).expect("no-nl parses");
    let effective = super::body_after_hir_splice(no_nl, &split_no_nl);
    assert_eq!(effective.as_ref(), "main { print 1 }\n");
    let spliced = super::splice_hir_section(no_nl, &stamp1, payload1).expect("no-nl splice");
    let split_after = split_frontmatter(&spliced).expect("spliced no-nl parses");
    assert_eq!(split_after.body, effective.as_ref());
    assert_eq!(
        super::splice_hir_section(&spliced, &stamp1, payload1).expect("second splice"),
        spliced
    );
}

#[test]
fn latex_explain_section_splits_with_exact_offsets_and_rejects_bad_markers() {
    let source = "+++ toml\nlocale = \"en\"\n\n+++ latex explain\nFor $v \\in \\mathbb{Z}$, $\\mathrm{sat}(v) = \\min(\\max(v, L), U)$.\n\n+++ faber\nmain {}\n\n+++ text stdout\nok\n";
    let split = split_frontmatter(source).expect("split with latex explain");
    assert_eq!(split.frontmatter_text, Some("locale = \"en\"\n"));
    let explain = split.explain_section().expect("explain section present");
    assert_eq!(explain.line, 4);
    assert_eq!(
        explain.content,
        "For $v \\in \\mathbb{Z}$, $\\mathrm{sat}(v) = \\min(\\max(v, L), U)$.\n"
    );
    assert_eq!(explain.byte_offset as usize, source.find("For $v").unwrap());
    assert_eq!(split.body, "main {}\n");
    assert_program_addresses_source(source, &split);
    assert_eq!(split.stream_sections().len(), 1);
    assert_eq!(split.stream_sections()[0].content, "ok\n");

    // Duplicate `+++ latex explain` is rejected.
    assert_eq!(
        split_error("+++ latex explain\na\n\n+++ latex explain\nb\n\n+++ faber\nmain {}\n"),
        FrontmatterError::DuplicateSection { line: 4, section: "latex explain".into() }
    );
    // Missing or unknown name after `+++ latex` is rejected.
    assert_eq!(
        split_error("+++ latex\na\n\n+++ faber\nmain {}\n"),
        FrontmatterError::UnknownName { line: 1, format: "latex".into(), name: String::new() }
    );
    assert_eq!(
        split_error("+++ latex notes\na\n\n+++ faber\nmain {}\n"),
        FrontmatterError::UnknownName { line: 1, format: "latex".into(), name: "notes".into() }
    );
}

#[test]
fn lean_sections_split_validate_and_reject_bad_markers() {
    let hex = "a".repeat(64);
    assert_eq!(
        super::LeanSectionKind::parse_marker("+++ lean model"),
        Some((super::LeanSectionKind::Model, None))
    );
    assert_eq!(
        super::LeanSectionKind::parse_marker(&format!("+++ lean model sha256:{hex}")),
        Some((super::LeanSectionKind::Model, Some(hex.as_str())))
    );
    assert_eq!(
        super::LeanSectionKind::parse_marker("+++ lean proof"),
        Some((super::LeanSectionKind::Proof, None))
    );
    for invalid in [
        "+++ lean",
        "+++ lean notes",
        "+++ lean model sha256:short",
        "+++ lean model extra",
        &format!("+++ lean proof sha256:{hex}"),
        "+++ lean  model",
    ] {
        assert_eq!(super::LeanSectionKind::parse_marker(invalid), None, "{invalid:?}");
    }

    let source = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {{}}\n\n+++ lean model sha256:{hex}\ndef main : Unit := ()\n\n+++ lean proof\ntheorem ok : True := trivial\n"
    );
    let split = split_frontmatter(&source).expect("split with lean model and proof");
    assert_eq!(split.body, "main {}\n");
    assert_program_addresses_source(&source, &split);
    assert_eq!(split.lean_sections().len(), 2);

    let model = split.lean_model_section().expect("lean model section");
    assert_eq!(model.kind, super::LeanSectionKind::Model);
    assert_eq!(model.digest, Some(hex.as_str()));
    assert_eq!(model.content, "def main : Unit := ()\n");
    assert_eq!(model.byte_offset as usize, source.find("def main").unwrap());
    assert_eq!(model.line, 7);

    let proof = split.lean_proof_section().expect("lean proof section");
    assert_eq!(proof.kind, super::LeanSectionKind::Proof);
    assert_eq!(proof.digest, None);
    assert_eq!(proof.content, "theorem ok : True := trivial\n");
    assert_eq!(proof.byte_offset as usize, source.find("theorem ok").unwrap());
    assert_eq!(proof.line, 10);

    // Duplicates fail closed.
    assert_eq!(
        split_error("+++ faber\nmain {}\n\n+++ lean model\ndef a := 1\n\n+++ lean model\ndef b := 2\n"),
        FrontmatterError::DuplicateSection { line: 7, section: "lean model".into() }
    );
    assert_eq!(
        split_error(
            "+++ faber\nmain {}\n\n+++ lean proof\ntheorem a : True := trivial\n\n+++ lean proof\ntheorem b : True := trivial\n"
        ),
        FrontmatterError::DuplicateSection { line: 7, section: "lean proof".into() }
    );

    // Empty payloads fail closed.
    assert_eq!(
        split_error("+++ faber\nmain {}\n\n+++ lean model\n   \n"),
        FrontmatterError::EmptyLeanSection { line: 4 }
    );
    assert_eq!(
        split_error("+++ faber\nmain {}\n\n+++ lean proof\n\n"),
        FrontmatterError::EmptyLeanSection { line: 4 }
    );

    // Missing or unknown role after `+++ lean` fails closed.
    assert_eq!(
        split_error("+++ faber\nmain {}\n\n+++ lean\ndef a := 1\n"),
        FrontmatterError::UnknownName { line: 4, format: "lean".into(), name: String::new() }
    );
    assert_eq!(
        split_error("+++ faber\nmain {}\n\n+++ lean notes\ndef a := 1\n"),
        FrontmatterError::UnknownName { line: 4, format: "lean".into(), name: "notes".into() }
    );
    // `+++ lean proof` does not accept a digest word.
    assert_eq!(
        split_error(&format!(
            "+++ faber\nmain {{}}\n\n+++ lean proof sha256:{hex}\ntheorem t : True := trivial\n"
        )),
        FrontmatterError::MalformedMarker { line: 4, marker: format!("+++ lean proof sha256:{hex}") }
    );
    // Lean-only files without Faber source, test, or IR still require a program.
    assert_eq!(split_error("+++ lean model\ndef a := 1\n"), FrontmatterError::MissingProgram);
}

#[test]
fn splice_lean_model_section_preserves_proof_and_is_idempotent() {
    let stamp1 = "1".repeat(64);
    let stamp2 = "2".repeat(64);
    let model1 = "def main : Unit := ()\n";
    let model2 = "def main : Nat := 0\n";

    // 1. Append to file with no lean sections.
    let plain = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n";
    let appended = super::splice_lean_model_section(plain, Some(&stamp1), model1).expect("append lean model");
    assert_eq!(
        appended,
        format!("+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {{}}\n\n+++ lean model sha256:{stamp1}\n{model1}")
    );
    assert_eq!(
        super::splice_lean_model_section(&appended, Some(&stamp1), model1).expect("idempotent re-splice"),
        appended
    );

    // 2. Insert immediately before an existing `+++ lean proof`, preserving the proof verbatim.
    let with_proof = "+++ faber\nmain {}\n\n+++ lean proof\ntheorem ok : True := trivial\n";
    let inserted =
        super::splice_lean_model_section(with_proof, Some(&stamp1), model1).expect("insert before lean proof");
    assert_eq!(
        inserted,
        format!(
            "+++ faber\nmain {{}}\n\n+++ lean model sha256:{stamp1}\n{model1}\n+++ lean proof\ntheorem ok : True := trivial\n"
        )
    );
    // Re-splice replaces only `lean model`, keeping `lean proof` untouched.
    let replaced =
        super::splice_lean_model_section(&inserted, Some(&stamp2), model2).expect("replace lean model in place");
    assert_eq!(
        replaced,
        format!(
            "+++ faber\nmain {{}}\n\n+++ lean model sha256:{stamp2}\n{model2}\n+++ lean proof\ntheorem ok : True := trivial\n"
        )
    );

    // 3. No trailing newline: body_after_lean_model_splice matches post-splice split.body.
    let no_nl = "main {}";
    let pre_split = split_frontmatter(no_nl).expect("split no-nl");
    let expected_body = super::body_after_lean_model_splice(no_nl, &pre_split).into_owned();
    let spliced = super::splice_lean_model_section(no_nl, Some(&stamp1), model1).expect("splice no-nl");
    let post_split = split_frontmatter(&spliced).expect("split spliced no-nl");
    assert_eq!(post_split.body, expected_body);
    assert_eq!(
        super::splice_lean_model_section(&spliced, Some(&stamp1), model1).expect("idempotent no-nl"),
        spliced
    );

    // 4. Empty payload fails closed.
    assert_eq!(
        super::splice_lean_model_section(plain, Some(&stamp1), "  \n"),
        Err(FrontmatterError::EmptyLeanSection { line: 1 })
    );
}

#[test]
fn splice_hir_before_air() {
    let stamp = "a".repeat(64);
    for (marker, payload) in [
        ("sexp air", "(air (schema 1) (types) (origins) (functions) (companions))"),
        ("sexp mir", "(mir)"),
        ("sexp kir", "(kir)"),
        ("sexp lir", "(lir)"),
        ("lean model", "def ok : Unit := ()"),
        ("lean proof", "theorem ok : True := by trivial"),
    ] {
        for stamp in [None, Some(stamp.as_str())] {
            let suffix = format!("+++ {marker}\r\n{payload}\r\n");
            let source = format!("+++ faber\r\nmain {{}}\r\n\r\n{suffix}");
            let before = split_frontmatter(&source).expect("original parses");
            let body = super::body_after_hir_splice(&source, &before).to_string();
            let spliced = super::splice_hir_cache_section(&source, stamp, "(hir)").expect("insert HIR");
            assert!(spliced.ends_with(&suffix), "{marker} suffix changed");
            assert!(spliced.find("+++ sexp hir").unwrap() < spliced.find(&format!("+++ {marker}")).unwrap());
            let after = split_frontmatter(&spliced).expect("spliced parses");
            assert_eq!(after.body, body);
            assert_eq!(after.hir_section().unwrap().digest, stamp);
            assert_eq!(super::splice_hir_cache_section(&spliced, stamp, "(hir)").unwrap(), spliced);
        }
    }
}

#[test]
fn canonical_section_ranks() {
    let markers = [
        "+++ toml",
        "+++ license mit",
        "+++ latex explain",
        "+++ faber",
        "+++ faber test",
        "+++ text stdin",
        "+++ json stdout",
        "+++ jsonl stderr",
        "+++ sexp hir",
        "+++ sexp air",
        "+++ sexp mir",
        "+++ sexp kir",
        "+++ sexp lir",
        "+++ lean model",
        "+++ lean proof",
    ];
    for (rank, marker) in markers.iter().enumerate() {
        assert_eq!(super::section_rank(marker), Some(rank as u8), "{marker}");
    }
    assert_eq!(super::section_rank("+++ base64 stdout sha256:"), Some(6));
    assert_eq!(super::section_rank("+++ signature"), None);
    assert_eq!(super::section_rank("+++ toml "), None);
    assert_eq!(super::section_rank("+++ text stdout extra"), None);
}

#[test]
fn registry_multiplicity_and_empty_payloads() {
    use super::{DigestPolicy, EmptyPolicy, MarkerParser, Multiplicity, SectionSpec, SubnamePolicy, is_duplicate};

    let repeatable = SectionSpec {
        format: "hypothetical",
        parser: MarkerParser::Stream(SectionFormat::Text),
        subname: SubnamePolicy::None,
        digest: DigestPolicy::Forbidden,
        group: "hypothetical",
        multiplicity: Multiplicity::Repeatable,
        ranks: &[],
        empty: EmptyPolicy::Allow,
    };
    assert!(!is_duplicate(&repeatable, "", &[("hypothetical", "")]));
    for (source, expected) in [
        (
            "+++ latex explain\nx\n+++ latex explain\ny\n+++ faber\nmain {}",
            "latex explain",
        ),
        ("+++ text stdout\nx\n+++ json stdout\ny\n+++ faber\nmain {}", "json stdout"),
        ("+++ sexp hir\nx\n+++ sexp hir\ny", "sexp hir"),
        ("+++ license mit\nx\n+++ license mit\ny\n+++ faber\nmain {}", "license mit"),
    ] {
        assert!(
            matches!(split_frontmatter(source), Err(FrontmatterError::DuplicateSection { section, .. }) if section == expected)
        );
    }
    for (source, expected) in [
        ("+++ sexp hir\n", FrontmatterError::EmptySexpIrSection { line: 1 }),
        ("+++ lean proof\n", FrontmatterError::EmptyLeanSection { line: 1 }),
        ("+++ license mit\n", FrontmatterError::EmptyLicenseSection { line: 1 }),
    ] {
        assert_eq!(split_frontmatter(source).unwrap_err(), expected);
    }
    assert!(split_frontmatter("+++ latex explain\n+++ text stdout\n+++ faber\nmain {}\n").is_ok());
    assert!(matches!(
        split_frontmatter("+++ signature\nx\n"),
        Err(FrontmatterError::MalformedMarker { .. })
    ));
}

#[test]
fn generic_repeatable_sections_go_through_the_splitter() {
    use super::{DigestPolicy, EmptyPolicy, MarkerParser, Multiplicity, SECTION_SPECS, SectionSpec, SubnamePolicy};
    static SPECS: &[SectionSpec] = &[
        SECTION_SPECS[3], // Faber remains a core input.
        SectionSpec {
            format: "hypothetical",
            parser: MarkerParser::Generic,
            subname: SubnamePolicy::OptionalToken,
            digest: DigestPolicy::Optional,
            group: "hypothetical",
            multiplicity: Multiplicity::Repeatable,
            ranks: &[("*", 15)],
            empty: EmptyPolicy::Allow,
        },
        SectionSpec {
            format: "fixed",
            parser: MarkerParser::Generic,
            subname: SubnamePolicy::Fixed(&["a", "b"]),
            digest: DigestPolicy::Required,
            group: "fixed",
            multiplicity: Multiplicity::UniqueBySubname,
            ranks: &[],
            empty: EmptyPolicy::Sexp,
        },
        SectionSpec {
            format: "nonempty",
            parser: MarkerParser::Generic,
            subname: SubnamePolicy::None,
            digest: DigestPolicy::Forbidden,
            group: "nonempty",
            multiplicity: Multiplicity::AtMostOne,
            ranks: &[],
            empty: EmptyPolicy::Generic,
        },
        SectionSpec {
            format: "single",
            parser: MarkerParser::Generic,
            subname: SubnamePolicy::None,
            digest: DigestPolicy::Forbidden,
            group: "single",
            multiplicity: Multiplicity::AtMostOne,
            ranks: &[],
            empty: EmptyPolicy::Allow,
        },
        SectionSpec {
            format: "token",
            parser: MarkerParser::Generic,
            subname: SubnamePolicy::AnyToken,
            digest: DigestPolicy::Forbidden,
            group: "token",
            multiplicity: Multiplicity::UniqueBySubname,
            ranks: &[],
            empty: EmptyPolicy::Allow,
        },
    ];
    let hash = "a".repeat(64);
    let source = format!(
        "+++ hypothetical alice\nfirst\n+++ hypothetical alice\nsecond\n+++ hypothetical sha256:{hash}\nthird\n+++ fixed a sha256:{hash}\nir\n+++ single\nx\n+++ token xyz\ny\n+++ faber\nmain {{}}\n"
    );
    let split = super::split_frontmatter_with_specs(&source, SPECS).unwrap();
    assert_eq!(
        split
            .sections
            .iter()
            .map(|s| (s.format, s.name, s.content))
            .collect::<Vec<_>>(),
        [
            ("hypothetical", "alice", "first\n"),
            ("hypothetical", "alice", "second\n"),
            ("hypothetical", "", "third\n"),
            ("fixed", "a", "ir\n"),
            ("single", "", "x\n"),
            ("token", "xyz", "y\n"),
        ]
    );
    assert_eq!(split.sections[2].digest, Some(hash.as_str()));
    assert_eq!(super::section_rank_with_specs("+++ hypothetical alice", SPECS), Some(15));
    assert_eq!(
        super::section_rank_with_specs(&format!("+++ hypothetical sha256:{hash}"), SPECS),
        Some(15)
    );
    assert_eq!(super::section_rank_with_specs("+++ hypothetical alice extra", SPECS), None);

    let error = super::split_frontmatter_with_specs("+++ nonempty\n  \n", SPECS).unwrap_err();
    assert_eq!(error, FrontmatterError::EmptySection { line: 1, format: "nonempty".into() });
    assert_eq!(error.issue(), "empty_section");
    assert_eq!(error.facts(), [("format", "nonempty".to_owned())]);
    let diagnostic = super::super::source::source_load_diagnostic(
        "future.fab",
        &super::super::source::SourceLoadError::Frontmatter("future.fab".into(), error),
    );
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(crate::diagnostics::DiagnosticId::EmptyDocumentSection)
    );
    assert_eq!(diagnostic.line, Some(1));

    for invalid in [
        "+++ single\nx\n+++ single\ny\n+++ faber\nmain {}",
        "+++ token x\nx\n+++ token x\ny\n+++ faber\nmain {}",
    ] {
        assert!(matches!(
            super::split_frontmatter_with_specs(invalid, SPECS),
            Err(FrontmatterError::DuplicateSection { .. })
        ));
    }
    assert_eq!(
        super::split_frontmatter_with_specs(&format!("+++ fixed a sha256:{hash}\n"), SPECS),
        Err(FrontmatterError::EmptySexpIrSection { line: 1 })
    );
    assert!(matches!(
        super::split_frontmatter_with_specs("+++ fixed c\nx\n", SPECS),
        Err(FrontmatterError::UnknownName { .. })
    ));
    assert!(matches!(
        super::split_frontmatter_with_specs("+++ fixed a\nx\n", SPECS),
        Err(FrontmatterError::MalformedMarker { .. })
    ));
    assert!(matches!(
        split_frontmatter("+++ hypothetical alice\nx\n"),
        Err(FrontmatterError::UnknownFormat { .. })
    ));
}
