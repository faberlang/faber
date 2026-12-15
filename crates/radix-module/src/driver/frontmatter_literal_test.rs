//! Tests for the literal state the section splitter carries through Faber sections.
//!
//! Contract: a physical line that starts with `+++` inside an open backtick template or guillemet
//! block string of a Faber section is payload and does not split the file; the same line in any
//! other payload, or after the literal closes, is a marker or a marker error as before.

use super::{FrontmatterError, section_marker_lines, split_frontmatter};

#[test]
fn backtick_template_hides_a_marker_line_until_it_closes() {
    let source = "+++ faber\nmain {\n    let string diff ← `--- a/foo\n+++ b/foo\n`\n    print diff\n}\n\n+++ faber test\ntest \"diff\" {}\n";
    let split = split_frontmatter(source).expect("the `+++ b/foo` line is template payload");
    assert!(split.body.contains("+++ b/foo\n`\n    print diff"));
    assert_eq!(split.test.expect("marker after the template closes").line, 9);
}

#[test]
fn guillemet_block_string_hides_marker_lines_by_balanced_depth() {
    let source =
        "main {\n    let string t ← «outer «inner\n+++ b/foo\n» still open\n+++ b/bar\n»\n}\n\n+++ text stdout\nok\n";
    let split = split_frontmatter(source).expect("both `+++` lines lie inside «…»");
    assert!(
        split
            .body
            .contains("+++ b/foo\n» still open\n+++ b/bar\n»\n}")
    );
    assert_eq!(split.stream_sections()[0].content, "ok\n");
}

#[test]
fn a_backslash_escapes_the_line_break_inside_a_backtick_template() {
    let source = "+++ faber\nmain {\n    let string t ← `head\\\n+++ b/foo\n`\n}\n\n+++ faber test\ntest \"t\" {}\n";
    let split = split_frontmatter(source).expect("the escaped line break keeps the template open");
    assert!(split.body.contains("+++ b/foo"));
    assert!(split.test.is_some());
}

#[test]
fn an_escaped_backtick_does_not_close_the_template() {
    let source = "+++ faber\nmain {\n    let string t ← `a\\` b\n+++ b/foo\n`\n}\n\n+++ faber test\ntest \"t\" {}\n";
    let split = split_frontmatter(source).expect("`\\`` is payload, so `+++ b/foo` stays inside");
    assert!(split.body.contains("+++ b/foo"));
    assert!(split.test.is_some());
}

#[test]
fn comments_and_single_line_literals_never_open_a_multi_line_literal() {
    let source = "main {\n    # the « glyph opens a block string, and ` closes nothing here\n    let string a ← \"«`\"\n    let string b ← '`«'\n}\n\n+++ faber test\ntest \"trivia\" {}\n";
    let split = split_frontmatter(source).expect("trivia and short literals carry no state");
    assert_eq!(split.test.expect("the marker after them is seen").line, 7);
}

#[test]
fn a_short_literal_closed_on_a_later_line_does_not_hold_state() {
    // The lexer recovers a `"…"` literal at its line break; so does the splitter.
    let source = "main {\n    let string a ← \"open «\n    print a\n}\n\n+++ faber test\ntest \"short\" {}\n";
    let split = split_frontmatter(source).expect("a short literal ends at its line break");
    assert_eq!(split.test.expect("the marker after it is seen").line, 6);
}

#[test]
fn payload_of_other_sections_is_not_tracked() {
    let latex = "+++ latex explain\nA TeX quote is `quoted' and « stays open\n\n+++ faber\nmain {}\n";
    let split = split_frontmatter(latex).expect("a backtick in LaTeX opens nothing");
    assert_eq!(split.body, "main {}\n");

    let streams = "main {}\n\n+++ text stdout\n«unbalanced\n\n+++ json stdin\n{\"k\": \"`\"}\n\n+++ faber test\ntest \"streams\" {}\n";
    let split = split_frontmatter(streams).expect("stream payloads open nothing");
    assert_eq!(split.stream_sections().len(), 2);
    assert_eq!(
        split
            .test
            .expect("the marker after the streams is seen")
            .line,
        9
    );
}

#[test]
fn the_program_after_a_bare_header_pair_is_tracked_but_its_toml_is_not() {
    let source = "+++\nnotes = \"«\"\n+++\nmain {\n    let string t ← «\n+++ b/foo\n»\n}\n\n+++ faber test\ntest \"legacy\" {}\n";
    let split = split_frontmatter(source).expect("TOML is opaque and the program's literal closes");
    assert_eq!(split.frontmatter_text, Some("notes = \"«\"\n"));
    assert!(split.body.contains("+++ b/foo"));
    assert!(split.test.is_some());
}

#[test]
fn a_shebang_keeps_the_bare_header_rule_on_line_two() {
    let source = "#!/usr/bin/env fsh\n+++\nlocale = \"la\"\n+++\nmain {\n    let string t ← «\n+++ b/foo\n»\n}\n";
    let split = split_frontmatter(source).expect("line-2 bare header pair, then a tracked program");
    assert_eq!(split.frontmatter_text, Some("locale = \"la\"\n"));
    assert!(split.body.contains("+++ b/foo\n»"));
}

#[test]
fn an_unterminated_literal_hides_every_later_marker() {
    let source = "+++ faber\nmain {\n    let string t ← «\n+++ faber test\ntest \"lost\" {}\n";
    let split = split_frontmatter(source).expect("no marker is seen; the lexer reports the literal");
    assert!(split.test.is_none());
    assert!(split.body.contains("+++ faber test"));
}

#[test]
fn crlf_lines_inside_a_literal_stay_payload() {
    let source = "+++ faber\r\nmain {\r\n    let string t ← «\r\n+++ b/foo\r\n»\r\n}\r\n\r\n+++ faber test\r\ntest \"crlf\" {}\r\n";
    let split = split_frontmatter(source).expect("CRLF changes nothing");
    assert!(split.body.contains("+++ b/foo\r\n"));
    assert_eq!(split.test.expect("marker after the literal").line, 8);
}

#[test]
fn a_test_section_literal_is_tracked_too() {
    let source = "+++ faber\nmain {}\n\n+++ faber test\ntest \"diff\" {\n    expect \"\" ← «\n+++ b/foo\n»\n}\n\n+++ text stdout\nok\n";
    let split = split_frontmatter(source).expect("the `+++ b/foo` line is test payload");
    assert!(
        split
            .test
            .expect("test section")
            .content
            .contains("+++ b/foo")
    );
    assert_eq!(split.stream_sections()[0].content, "ok\n");
}

#[test]
fn a_marker_line_after_the_literal_closes_is_still_refused() {
    let source = "main {\n    let string t ← «\n+++ b/foo\n»\n}\n\n+++ faber tests\n";
    assert_eq!(
        split_frontmatter(source).expect_err("a real malformed marker is still refused"),
        FrontmatterError::UnknownName { line: 7, format: "faber".to_owned(), name: "tests".to_owned() }
    );
}

#[test]
fn section_marker_lines_skip_lines_inside_an_open_literal() {
    let source = "+++ faber\nmain {\n    let string t ← «\n+++ b/foo\n»\n}\n\n+++ faber test\ntest \"t\" {}\n";
    let markers = section_marker_lines(source);
    assert_eq!(markers.len(), 2);
    assert_eq!((markers[0].0, markers[0].1, markers[0].2), (0, 10, "+++ faber"));
    let start = source
        .find("+++ faber test")
        .expect("the test marker is in the source");
    assert_eq!(
        (markers[1].0, markers[1].1, markers[1].2),
        (start, start + 15, "+++ faber test")
    );
    assert_eq!(&source[markers[1].0..markers[1].1], "+++ faber test\n");
}
