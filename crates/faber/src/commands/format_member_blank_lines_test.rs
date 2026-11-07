//! `faber format` keeps the blank lines the author wrote between genus members
//! and between enum variants, collapses a run of them to one, and writes none
//! before the first member or variant (the statement blank-line convention of
//! need, applied at member boundaries).
//!
//! These run the exact in-process canonical pipeline (`format_session` +
//! `reemit_faber` + `formatted_source_for_write`), so they need no built binary.

use super::format::{format_session, formatted_source_for_write};
use radix::module::driver::reemit_faber;
use std::path::Path;

/// Format `source` once through the canonical CLI pipeline.
fn format_once(source: &str) -> String {
    let path = Path::new("member-blank-lines-probe.fab");
    let session = format_session(path, None, source).expect("format session");
    let result = reemit_faber(
        &session,
        session
            .config
            .locale_pack
            .as_ref()
            .expect("format emission locale pack"),
        "member-blank-lines-probe.fab",
        source,
    );
    assert!(
        result.success(),
        "canonical format failed: {:?}",
        result.diagnostics
    );
    formatted_source_for_write(path, source, &result.output.expect("output").code)
        .expect("format write pipeline")
}

/// Format `source` twice and require the second pass to change nothing.
fn format_idempotent(source: &str) -> String {
    let once = format_once(source);
    let twice = format_once(&once);
    assert_eq!(once, twice, "format(format(x)) must equal format(x)");
    once
}

#[test]
fn class_field_blank_lines_survive_and_runs_collapse_to_one() {
    let source = "class Point {
    mut int x

    mut int y



    mut int z

    fn doubled() → int {
        return self.x * 2
    }
}

main {
    mut Point p ← Point { x = 1, y = 2, z = 3 }
    print p.doubled()
}
";
    let expected = "class Point {
    mut int x

    mut int y

    mut int z

    fn doubled() → int {
        return self.x * 2
    }
}

main {
    mut Point p ← Point { x = 1, y = 2, z = 3 }
    print p.doubled()
}
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn class_fields_without_blank_lines_stay_tight() {
    let source = "class Point {
    mut int x
    mut int y

    fn doubled() → int {
        return self.x * 2
    }
}

main {
    mut Point p ← Point { x = 1, y = 2 }
    print p.doubled()
}
";
    assert_eq!(format_idempotent(source), source);
}

#[test]
fn no_blank_line_follows_the_opening_brace_of_a_class() {
    let source = "class Point {

    mut int x

    fn doubled() → int {
        return self.x * 2
    }
}

main {
    mut Point p ← Point { x = 1 }
    print p.doubled()
}
";
    let expected = "class Point {
    mut int x

    fn doubled() → int {
        return self.x * 2
    }
}

main {
    mut Point p ← Point { x = 1 }
    print p.doubled()
}
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn enum_variant_blank_lines_survive_and_runs_collapse_to_one() {
    let source = "enum Color {
    Red,

    Green,


    Blue
}

main {
    mut Color c ← Green
    print c
}
";
    let expected = "enum Color {
    Red,

    Green,

    Blue
}

main {
    mut Color c ← Green
    print c
}
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn enum_variants_without_blank_lines_stay_tight() {
    let source = "enum Color {
    Red,
    Green,
    Blue
}

main {
    mut Color c ← Red
    print c
}
";
    assert_eq!(format_idempotent(source), source);
}

#[test]
fn a_comment_between_members_keeps_its_own_blank_lines() {
    // A comment-bearing member run is owned by write_member_trivia; the blank
    // lines around the comment follow the comment rules, not the member rule.
    let source = "class Point {
    mut int x

    # the y axis

    mut int y
}

main {
    mut Point p ← Point { x = 1, y = 2 }
    print p.x
}
";
    assert_eq!(format_idempotent(source), source);
}
