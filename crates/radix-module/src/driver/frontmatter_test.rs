//! Tests for source-file marker parsing and zero-copy section slicing.

use super::{FrontmatterError, TextSectionKind, split_frontmatter};

#[test]
fn markerless_source_remains_the_complete_program() {
    let source = "functio ping() → vacuum {}\n";
    let split = split_frontmatter(source).expect("split");
    assert_eq!(split.frontmatter_text, None);
    assert_eq!(split.body, source);
    assert_eq!(split.body_byte_offset, 0);
    assert!(split.sections.is_empty());
}

#[test]
fn splits_legacy_bare_header_and_sections_after_program() {
    let source = "+++\nsectio = \"smoke\"\n+++\nmain {}\n\n+++ text stdout\nhello\n";
    let split = split_frontmatter(source).expect("legacy format");
    assert_eq!(split.frontmatter_text, Some("sectio = \"smoke\"\n"));
    assert_eq!(split.body, "main {}\n\n");
    assert_eq!(split.body_byte_offset as usize, source.find("main").unwrap());
    assert_eq!(split.sections.len(), 1);
    assert_eq!(split.sections[0].kind, TextSectionKind::Stdout);
    assert_eq!(split.sections[0].content, "hello\n");
}

#[test]
fn splits_explicit_toml_then_text_sections_then_program() {
    let source = "+++ toml\nlocale = \"en\"\n+++ text stdin\nin\n+++ text stdout\nout\n+++ faber\nmain {}\n";
    let split = split_frontmatter(source).expect("explicit format");
    assert_eq!(split.frontmatter_text, Some("locale = \"en\"\n"));
    assert_eq!(split.body, "main {}\n");
    assert_eq!(split.body_byte_offset as usize, source.find("main").unwrap());
    assert_eq!(split.sections.len(), 2);
    assert_eq!(split.sections[0].kind, TextSectionKind::Stdin);
    assert_eq!(split.sections[0].content, "in\n");
    assert_eq!(split.sections[1].kind, TextSectionKind::Stdout);
    assert_eq!(split.sections[1].content, "out\n");
}

#[test]
fn splits_code_first_program_before_sections_and_retains_pre_marker_bytes() {
    let source = "main {}\n\n+++ text stderr\nwarning\n";
    let split = split_frontmatter(source).expect("code-first format");
    assert_eq!(split.frontmatter_text, None);
    assert_eq!(split.body, "main {}\n\n");
    assert_eq!(split.body_byte_offset, 0);
    assert_eq!(split.sections[0].kind, TextSectionKind::Stderr);
    assert_eq!(split.sections[0].content, "warning\n");
}

#[test]
fn splits_sections_first_and_explicit_program_marker_on_line_one() {
    let sections_first =
        "+++ text stdin\ninput\n+++ text stdout\noutput\n+++ text stderr\nwarning\n+++ faber\nmain {}\n";
    let split = split_frontmatter(sections_first).expect("sections first");
    assert_eq!(split.body, "main {}\n");
    assert_eq!(split.body_byte_offset as usize, sections_first.find("main").unwrap());
    assert_eq!(split.sections.len(), 3);
    assert_eq!(split.sections[0].kind, TextSectionKind::Stdin);
    assert_eq!(split.sections[0].content, "input\n");
    assert_eq!(split.sections[1].kind, TextSectionKind::Stdout);
    assert_eq!(split.sections[1].content, "output\n");
    assert_eq!(split.sections[2].kind, TextSectionKind::Stderr);
    assert_eq!(split.sections[2].content, "warning\n");

    let faber_first = "+++ faber\nmain {}\n+++ text stderr\nwarning\n";
    let split = split_frontmatter(faber_first).expect("program first");
    assert_eq!(split.body, "main {}\n");
    assert_eq!(split.body_byte_offset as usize, faber_first.find("main").unwrap());
    assert_eq!(split.sections[0].content, "warning\n");
}

#[test]
fn sections_preserve_crlf_unicode_spaces_and_final_newline_state() {
    let source = "+++ text stdin\r\n  λ  \r\n\r\n+++ faber\r\nmain {}";
    let split = split_frontmatter(source).expect("CRLF sections");
    assert_eq!(split.sections[0].content, "  λ  \r\n\r\n");
    assert_eq!(split.body, "main {}");
    assert_eq!(
        &source[split.body_byte_offset as usize..split.body_byte_offset as usize + split.body.len()],
        split.body
    );
}

#[test]
fn rejects_unknown_format_name_and_malformed_marker_with_named_help() {
    let cases = [
        ("+++ json\n+++ faber\nmain {}", "unknown_section_format", "+++ toml"),
        ("+++ text other\n+++ faber\nmain {}", "unknown_section_name", "stdin"),
        ("+++  text stdin\n+++ faber\nmain {}", "malformed_section_marker", "+++ text"),
        ("+++text stdin\n+++ faber\nmain {}", "malformed_section_marker", "+++ text"),
    ];
    for (source, name, help) in cases {
        let error = split_frontmatter(source).expect_err("invalid marker");
        let message = error.to_string();
        assert!(message.contains(name), "{message}");
        assert!(message.contains(help), "{message}");
    }
}

#[test]
fn rejects_duplicate_sections_and_toml_not_on_line_one() {
    let duplicate = "+++ text stdout\na\n+++ faber\nmain {}\n+++ text stdout\nb";
    let error = split_frontmatter(duplicate).expect_err("duplicate stdout");
    assert!(matches!(error, FrontmatterError::DuplicateSection { .. }));
    assert!(error.to_string().contains("duplicate_section"));

    let misplaced = "\n+++ toml\nx = 1\n+++ faber\nmain {}";
    let error = split_frontmatter(misplaced).expect_err("misplaced toml");
    assert!(matches!(error, FrontmatterError::TomlNotFirstLine { .. }));
    assert!(error.to_string().contains("toml_header_not_first_line"));
}

#[test]
fn rejects_missing_and_empty_program_sections() {
    let missing = split_frontmatter("+++ text stdin\ndata\n").expect_err("missing program");
    assert!(matches!(missing, FrontmatterError::MissingProgram));
    assert!(missing.to_string().contains("+++ faber"));

    let empty = split_frontmatter("+++ faber\n \n+++ text stdout\nx").expect_err("empty program");
    assert!(matches!(empty, FrontmatterError::EmptyProgram { .. }));
    assert!(empty.to_string().contains("empty_faber_section"));
}

#[test]
fn explicit_toml_header_requires_faber_not_a_bare_closer() {
    let error = split_frontmatter("+++ toml\nlocale = \"en\"\n+++\nmain {}")
        .expect_err("bare close is not the explicit syntax");
    assert!(matches!(error, FrontmatterError::LegacyHeaderNeedsFaber { .. }));
    assert!(error.to_string().contains("+++ faber"));
}

#[test]
fn preserves_the_legacy_header_but_rejects_unpaired_bare_markers() {
    let legacy = split_frontmatter("+++\nx = 1\n+++\nmain {}\n").expect("legacy pair");
    assert_eq!(legacy.frontmatter_text, Some("x = 1\n"));
    assert_eq!(legacy.body, "main {}\n");

    let error = split_frontmatter("main {}\n+++\n").expect_err("bare marker in code");
    assert!(matches!(error, FrontmatterError::MalformedMarker { .. }));
}

#[test]
fn rejects_a_leading_bom_and_an_unterminated_legacy_header() {
    assert_eq!(split_frontmatter("\u{feff}+++ toml\nx=1"), Err(FrontmatterError::ByteOrderMark));
    assert_eq!(split_frontmatter("+++\nx = 1\n"), Err(FrontmatterError::Unterminated));
}
