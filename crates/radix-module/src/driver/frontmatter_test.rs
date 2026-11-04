//! Tests for source-file marker parsing and zero-copy section slicing.
//!
//! Contract: the program is a bounded slice whose offset and length address the original bytes;
//! every structural failure is a named [`FrontmatterError`] variant.

use super::{FrontmatterError, SplitFrontmatter, TextSectionKind, split_frontmatter};

/// The program slice must be exactly the bytes its offset addresses.
fn assert_program_addresses_source(source: &str, split: &SplitFrontmatter<'_>) {
    let start = split.body_byte_offset as usize;
    assert_eq!(&source[start..start + split.body.len()], split.body);
}

fn split_error(source: &str) -> FrontmatterError {
    split_frontmatter(source).expect_err("source should be rejected")
}

#[test]
fn markerless_source_remains_the_complete_program() {
    let source = "functio ping() → vacuum {}\n";
    let split = split_frontmatter(source).expect("split");
    assert_eq!(split.frontmatter_text, None);
    assert_eq!(split.body, source);
    assert_eq!(split.body_byte_offset, 0);
    assert_eq!(split.sections.len(), 0);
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
    assert_eq!(split.body, "main {}\n\n");
    assert_program_addresses_source(source, &split);
    let kinds: Vec<_> = split.sections.iter().map(|section| section.kind).collect();
    assert_eq!(kinds, [TextSectionKind::Stdin, TextSectionKind::Stdout]);
    assert_eq!(split.sections[1].content, "hello\n");
}

#[test]
fn explicit_toml_then_faber() {
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n";
    let split = split_frontmatter(source).expect("explicit header");
    assert_eq!(split.frontmatter_text, Some("locale = \"en\"\n\n"));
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
    assert_eq!(split.sections[0].content, "in\n");
    assert_eq!(split.sections[1].content, "out\n");
}

#[test]
fn code_first_program_before_sections() {
    let source = "main {}\n\n+++ text stderr\nwarning\n";
    let split = split_frontmatter(source).expect("code-first format");
    assert_eq!(split.frontmatter_text, None);
    assert_eq!(split.body, "main {}\n\n");
    assert_eq!(split.body_byte_offset, 0);
    assert_eq!(split.sections[0].kind, TextSectionKind::Stderr);
    assert_eq!(split.sections[0].content, "warning\n");
    assert_eq!(split.sections[0].byte_offset as usize, source.find("warning").expect("payload"));
}

#[test]
fn sections_first_then_faber() {
    let source = "+++ text stdin\ninput\n+++ text stdout\noutput\n+++ text stderr\nwarning\n+++ faber\nmain {}\n";
    let split = split_frontmatter(source).expect("sections first");
    assert_eq!(split.frontmatter_text, None);
    assert_eq!(split.body, "main {}\n");
    assert_program_addresses_source(source, &split);
    let kinds: Vec<_> = split.sections.iter().map(|section| section.kind).collect();
    assert_eq!(
        kinds,
        [TextSectionKind::Stdin, TextSectionKind::Stdout, TextSectionKind::Stderr]
    );
}

#[test]
fn faber_marker_on_line_one() {
    let source = "+++ faber\nmain {}\n+++ text stderr\nwarning\n";
    let split = split_frontmatter(source).expect("program first");
    assert_eq!(split.body, "main {}\n");
    assert_program_addresses_source(source, &split);
    assert_eq!(split.sections[0].content, "warning\n");
}

#[test]
fn sections_preserve_crlf_unicode_spaces_and_final_newline_state() {
    let source = "+++ text stdin\r\n  λ  \r\n\r\n+++ faber\r\nmain {}";
    let split = split_frontmatter(source).expect("CRLF sections");
    assert_eq!(split.sections[0].content, "  λ  \r\n\r\n");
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
        split_error("+++ json\n+++ faber\nmain {}"),
        FrontmatterError::UnknownFormat { line: 1, format: "json".to_owned() }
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
fn a_marker_line_inside_a_multiline_string_splits_the_file() {
    let source = "main {\n    let string t ← «+++ toml\nlocale = \"en\"\n+++ text stdout\nhello\n»\n    print t\n}\n";
    // `«+++ toml` does not start the line, so the first marker is line 4.
    let split = split_frontmatter(source).expect("code-first prefix with a stdout section");
    assert_eq!(split.sections[0].content, "hello\n»\n    print t\n}\n");

    let source = "main {\n    let string t ← «\n+++ toml\n»\n}\n";
    assert_eq!(split_error(source), FrontmatterError::TomlNotFirstLine { line: 3 });
}

#[test]
fn every_error_has_an_issue_and_help() {
    let errors = [
        FrontmatterError::ByteOrderMark,
        FrontmatterError::UnterminatedLegacyHeader,
        FrontmatterError::SourceTooLarge,
        FrontmatterError::MalformedMarker { line: 1, marker: "+++x".to_owned() },
        FrontmatterError::UnknownFormat { line: 1, format: "json".to_owned() },
        FrontmatterError::UnknownName { line: 1, format: "text".to_owned(), name: "x".to_owned() },
        FrontmatterError::DuplicateSection { line: 1, section: "faber".to_owned() },
        FrontmatterError::TomlNotFirstLine { line: 2 },
        FrontmatterError::StrayBareMarker { line: 2 },
        FrontmatterError::MarkerInsideLegacyHeader { line: 2 },
        FrontmatterError::TomlClosedByBareMarker { line: 2 },
        FrontmatterError::MissingProgram,
        FrontmatterError::EmptyProgram { line: 1 },
    ];
    let mut issues: Vec<_> = errors.iter().map(FrontmatterError::issue).collect();
    issues.sort_unstable();
    issues.dedup();
    assert_eq!(issues.len(), errors.len());
    assert!(errors.iter().all(|error| !error.help().is_empty()));
}
