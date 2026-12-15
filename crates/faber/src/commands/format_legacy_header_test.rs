//! `faber format` re-labels a legacy bare `+++` … `+++` header as
//! `+++ toml` … `+++ faber`, with or without other sections (operator
//! direction 2026-11-05, superseding layout ruling 5). A
//! re-labelled or labelled header also gets the canonical marker blank line:
//! exactly one blank line between the header's content and `+++ faber`
//! (blank-line ruling, 2026-11-04).
//!
//! These run the exact in-process canonical pipeline (`format_session` +
//! `reemit_faber` + `formatted_source_for_write`), so they need no built binary.

use super::format::{format_session, formatted_source_for_write};
use radix::module::driver::reemit_faber;
use std::path::Path;

/// Format `source` once through the canonical CLI pipeline.
fn format_once(source: &str) -> String {
    let path = Path::new("legacy-header-probe.fab");
    let session = format_session(path, None, source).expect("format session");
    let result = reemit_faber(
        &session,
        session
            .config
            .locale_pack
            .as_ref()
            .expect("format emission locale pack"),
        "legacy-header-probe.fab",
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

const LEGACY_WITH_SECTION: &str = "+++
category = \"console\"
term = \"sections\"
locale = \"en\"
+++
main {
    print \"hello\"
}
+++ text stdout
hello
";

const LEGACY_WITH_SECTION_FORMATTED: &str = "+++ toml
category = \"console\"
term = \"sections\"
locale = \"en\"

+++ faber
main {
    print \"hello\"
}

+++ text stdout
hello
";

#[test]
fn legacy_header_is_relabelled_when_sections_follow() {
    assert_eq!(
        format_idempotent(LEGACY_WITH_SECTION),
        LEGACY_WITH_SECTION_FORMATTED
    );
}

#[test]
fn legacy_header_is_relabelled_in_a_header_only_file() {
    let source = "+++
locale = \"en\"
+++
main {
    print \"hello\"
}
";
    let expected = "+++ toml
locale = \"en\"

+++ faber
main {
    print \"hello\"
}
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn empty_legacy_header_with_sections_is_relabelled() {
    let source = "+++
+++
main {
    print \"hello\"
}
+++ text stdout
hello
";
    let expected = "+++ toml

+++ faber
main {
    print \"hello\"
}

+++ text stdout
hello
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn legacy_header_with_two_sections_keeps_both_payloads() {
    let source = "+++
locale = \"en\"
+++
main {
    let _ a ← line
    let _ b ← line
    let _ c ← line
    print a
    print b
    print c
}
+++ text stdin
one

+++ text stdout
one
two
none
";
    let expected = "+++ toml
locale = \"en\"

+++ faber
main {
    let _ a ← line
    let _ b ← line
    let _ c ← line
    print a
    print b
    print c
}

+++ text stdin
one

+++ text stdout
one
two
none
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn labelled_header_with_sections_gets_the_marker_blank_line() {
    // A labelled header is not re-labelled, but the blank-line ruling still
    // separates its content from the `+++ faber` marker with one blank line.
    let source = "+++ toml
locale = \"en\"
+++ faber
main {
    print \"hello\"
}

+++ text stdout
hello
";
    let expected = "+++ toml
locale = \"en\"

+++ faber
main {
    print \"hello\"
}

+++ text stdout
hello
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn relabelled_header_keeps_non_blank_bytes_exactly() {
    // Keys, spacing, an interior blank line that is not table separation, and a
    // comment-looking line all survive the wrapper rewrite byte for byte; the
    // blank-line ruling only adds the one blank line before the `+++ faber`
    // marker.
    let header =
        "locale = \"en\"\n  indented  =   \"kept\"   \n\n# not a faber comment, header text\n";
    let source =
        format!("+++\n{header}+++\nmain {{\n    print \"hello\"\n}}\n+++ text stdout\nhello\n");
    let formatted = format_idempotent(&source);
    assert!(
        formatted.starts_with("+++ toml\n")
            && formatted.contains(&format!("\n{header}\n+++ faber\n")),
        "header bytes must be preserved except the marker blank:\n{formatted}"
    );
}
