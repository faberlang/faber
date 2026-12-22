//! `faber format` packs bare `genus` fields and `ordo` variants tightly with no
//! blank lines between them, inserts one blank line above any commented member
//! (so comments are never mushed against the preceding declaration), separates
//! methods from fields and each other with one blank line, and writes no blank
//! line before the first member or variant.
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
fn bare_class_fields_pack_tightly_while_methods_stay_separated() {
    let source = "class Point {
    mut signed x

    mut signed y



    mut signed z

    fn doubled() → signed {
        return self.x * 2
    }
}

main {
    mut Point p ← Point { x = 1, y = 2, z = 3 }
    let signed ? ← p.doubled()
}
";
    let expected = "class Point {
    mut signed x
    mut signed y
    mut signed z

    fn doubled() → signed {
        return self.x * 2
    }
}

main {
    mut Point p ← Point { x = 1, y = 2, z = 3 }
    let signed ? ← p.doubled()
}
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn class_fields_without_blank_lines_stay_tight() {
    let source = "class Point {
    mut signed x
    mut signed y

    fn doubled() → signed {
        return self.x * 2
    }
}

main {
    mut Point p ← Point { x ← 1, y ← 2 }
    let signed ? ← p.doubled()
}
";
    assert_eq!(format_idempotent(source), source);
}

#[test]
fn no_blank_line_follows_the_opening_brace_of_a_class() {
    let source = "class Point {

    mut signed x

    fn doubled() → signed {
        return self.x * 2
    }
}

main {
    mut Point p ← Point { x = 1 }
    let signed ? ← p.doubled()
}
";
    let expected = "class Point {
    mut signed x

    fn doubled() → signed {
        return self.x * 2
    }
}

main {
    mut Point p ← Point { x = 1 }
    let signed ? ← p.doubled()
}
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn bare_enum_variants_pack_tightly() {
    let source = "enum Color {
    Red,

    Green,


    Blue
}

main {
    mut Color c ← Green
    let Color ? ← c
}
";
    let expected = "enum Color {
    Red,
    Green,
    Blue
}

main {
    mut Color c ← Green
    let Color ? ← c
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
    let Color ? ← c
}
";
    assert_eq!(format_idempotent(source), source);
}

#[test]
fn commented_members_get_a_blank_line_above_the_comment() {
    let source = "class Point {
    # the x axis
    mut signed x
    # the y axis
    mut signed y
    mut signed z
}

enum Color {
    Red,
    # deep ocean blue
    Blue
}

main {
    mut Point p ← Point { x ← 1, y ← 2, z ← 3 }
    let signed ? ← p.x
    mut Color c ← Blue
    let Color ? ← c
}
";
    let expected = "class Point {
    # the x axis
    mut signed x

    # the y axis
    mut signed y
    mut signed z
}

enum Color {
    Red,

    # deep ocean blue
    Blue
}

main {
    mut Point p ← Point { x ← 1, y ← 2, z ← 3 }
    let signed ? ← p.x
    mut Color c ← Blue
    let Color ? ← c
}
";
    assert_eq!(format_idempotent(source), expected);
}
