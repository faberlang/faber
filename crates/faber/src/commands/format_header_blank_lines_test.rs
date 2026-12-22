//! `faber format` canonicalizes blank lines inside the `+++ toml` header
//! (operator ruling, 2026-11-04): exactly one blank line between top-level
//! TOML tables and before the marker that follows the header; every other
//! header byte — keys, order, comments, values, line endings — is preserved.
//! A header-only legacy bare `+++` pair keeps its exact bytes, and a program
//! section refused by analysis still gets its header canonicalized with the
//! program bytes identical.

use super::format::{
    FormatDoc, format_session, format_single_doc, formatted_source_for_write,
    header_only_source_for_write,
};
use radix::module::driver::reemit_faber;
use radix::services::DiagnosticMode;
use std::path::Path;

/// Format `source` once through the canonical CLI pipeline.
fn format_once(source: &str) -> String {
    let path = Path::new("header-blank-lines-probe.fab");
    let session = format_session(path, None, source).expect("format session");
    let result = reemit_faber(
        &session,
        session
            .config
            .locale_pack
            .as_ref()
            .expect("format emission locale pack"),
        "header-blank-lines-probe.fab",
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

/// The operator's example shape (2026-11-04): doubled blanks between tables,
/// adjacent `[case.targets.*]` tables with none, and no blank before
/// `+++ faber`.
const MESSY_HEADER_CASE: &str = "+++ toml
origin = \"crates/x.rs::probe\"
locale = \"en\"

[case.expect]
check_only = true


[case.targets.gpu]
outcome = \"not-applicable\"
reason = \"no device workload\"
[case.targets.rust]
outcome = \"known-fail\"
description = \"recorded\"


[case.targets.wasm]
outcome = \"known-fail\"
description = \"recorded\"
+++ faber
main {
    print \"hello\"
}
";

const MESSY_HEADER_CANONICAL: &str = "+++ toml
origin = \"crates/x.rs::probe\"
locale = \"en\"

[case.expect]
check_only = true

[case.targets.gpu]
outcome = \"not-applicable\"
reason = \"no device workload\"

[case.targets.rust]
outcome = \"known-fail\"
description = \"recorded\"

[case.targets.wasm]
outcome = \"known-fail\"
description = \"recorded\"

+++ faber
main {
    print \"hello\"
}
";

#[test]
fn doubled_blanks_between_tables_collapse_to_one() {
    let formatted = format_idempotent(MESSY_HEADER_CASE);
    assert_eq!(formatted, MESSY_HEADER_CANONICAL);
    // The collapse is visible in the raw seam: exactly one blank line stands
    // between the expect table and the first targets table.
    assert!(formatted.contains("check_only = true\n\n[case.targets.gpu]"));
}

#[test]
fn adjacent_target_tables_gain_one_blank_line() {
    let formatted = format_idempotent(MESSY_HEADER_CASE);
    assert!(formatted.contains("reason = \"no device workload\"\n\n[case.targets.rust]"));
}

#[test]
fn missing_blank_before_the_faber_marker_is_inserted() {
    let formatted = format_idempotent(MESSY_HEADER_CASE);
    assert!(formatted.contains("description = \"recorded\"\n\n+++ faber\n"));
}

#[test]
fn canonical_header_is_a_byte_identical_fixed_point() {
    assert_eq!(
        format_idempotent(MESSY_HEADER_CANONICAL),
        MESSY_HEADER_CANONICAL
    );
}

#[test]
fn header_only_legacy_pair_is_relabelled_with_canonical_blank_lines() {
    // A bare pair in a header-only file is re-labelled (operator direction
    // 2026-11-05), then gets the canonical header blank lines.
    let source = "+++\nlocale = \"en\"\n\n\n[t]\nx = 1\n+++\nmain {\n    print \"hello\"\n}\n";
    assert_eq!(
        format_idempotent(source),
        "+++ toml\nlocale = \"en\"\n\n[t]\nx = 1\n\n+++ faber\nmain {\n    print \"hello\"\n}\n"
    );
}

#[test]
fn comment_attached_to_a_table_keeps_its_gap() {
    // A comment directly above a table belongs to it: no blank line is forced
    // between the comment and its table, and the authored gap above the
    // comment is not table separation either, so it survives as written.
    let authored = "+++ toml
locale = \"en\"

# about the gpu pin
[case.targets.gpu]
outcome = \"not-applicable\"

+++ faber
main {
    print \"hello\"
}
";
    assert_eq!(format_idempotent(authored), authored);
    // A doubled gap above the attached comment is not table-adjacent either:
    // blank-line placement only owns the gap immediately before a table.
    let doubled = authored.replace("locale = \"en\"\n\n# about", "locale = \"en\"\n\n\n# about");
    assert_eq!(format_idempotent(&doubled), doubled);
    assert!(doubled.contains("# about the gpu pin\n[case.targets.gpu]"));
}

#[test]
fn section_marker_after_the_header_gets_its_blank_line() {
    // The extractor's layout puts stream sections between the header and the
    // program: the marker that follows the TOML region gets the one blank line,
    // and the section bytes themselves are untouched.
    let source = "+++ toml
origin = \"crates/x.rs::probe\"
locale = \"la\"

[case.targets.interpreter]
outcome = \"rejects\"
diagnostic_contains = \"immutable_second_assignment\"
+++ text stdout
salve

+++ faber
incipit {
    nota \"salve\"
}
";
    let expected = "+++ toml
origin = \"crates/x.rs::probe\"
locale = \"la\"

[case.targets.interpreter]
outcome = \"rejects\"
diagnostic_contains = \"immutable_second_assignment\"

+++ faber
incipit {
    nota \"salve\"
}

+++ text stdout
salve
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn table_line_inside_a_multiline_array_is_not_a_table() {
    // A `[`-opened line inside a multi-line array is value content: no blank
    // line is placed around it, and the array's bytes survive.
    let canonical = "+++ toml
locale = \"en\"
matrix = [
    [1, 2],
    [3, 4],
]

[case.targets.gpu]
outcome = \"not-applicable\"

+++ faber
main {
    print \"hello\"
}
";
    assert_eq!(format_idempotent(canonical), canonical);
    // A blank line inside the array is value content too: it stays, while the
    // doubled gap before the table collapses.
    let messy = canonical
        .replace("    [1, 2],\n    [3, 4],", "    [1, 2],\n\n    [3, 4],")
        .replace("]\n\n[case.targets.gpu]", "]\n\n\n[case.targets.gpu]");
    let formatted = format_idempotent(&messy);
    assert!(formatted.contains("    [1, 2],\n\n    [3, 4],\n]\n\n[case.targets.gpu]"));
}

#[test]
fn crlf_header_line_endings_are_preserved() {
    let source = "+++ toml\r\nlocale = \"en\"\r\n\r\n\r\n[case.targets.gpu]\r\noutcome = \"not-applicable\"\r\n[case.targets.rust]\r\noutcome = \"known-fail\"\r\n+++ faber\r\nmain {\r\n    print \"hello\"\r\n}\r\n";
    // The header keeps its CRLF endings through the blank-line pass; the body
    // re-emits with LF endings as always.
    let expected = "+++ toml\r\nlocale = \"en\"\r\n\r\n[case.targets.gpu]\r\noutcome = \"not-applicable\"\r\n\r\n[case.targets.rust]\r\noutcome = \"known-fail\"\r\n\n+++ faber\r\nmain {\n    print \"hello\"\n}\n";
    assert_eq!(format_idempotent(source), expected);
}

// ── refused programs still format their header (operator ruling, 2026-11-04) ──

/// The shape a reject case has after extraction: tables in the header, no
/// sections, a program analysis refuses (here: assigning an immutable).
const REJECT_CASE: &str = "+++ toml
origin = \"crates/x.rs::reject_probe\"
locale = \"en\"


[case.targets.interpreter]
outcome = \"rejects\"
diagnostic_contains = \"immutable_second_assignment\"
+++ text stdout
still opaque

+++ faber
main {
    let signed x ← 1
    x ← 2
    print x
}
";

const REJECT_CASE_HEADER_CANONICAL: &str = "+++ toml
origin = \"crates/x.rs::reject_probe\"
locale = \"en\"

[case.targets.interpreter]
outcome = \"rejects\"
diagnostic_contains = \"immutable_second_assignment\"

+++ faber
main {
    let signed x ← 1
    x ← 2
    print x
}

+++ text stdout
still opaque
";

#[test]
fn refused_program_still_formats_its_header() {
    let path = Path::new("reject-probe.fab");
    let outcome = format_single_doc(path, REJECT_CASE, None, DiagnosticMode::Normal, false);
    match outcome.expect("header-only outcome") {
        FormatDoc::HeaderOnly { document, reason } => {
            assert!(
                !reason.is_empty(),
                "the refusal reason must name the program refusal"
            );
            assert!(
                document.starts_with(REJECT_CASE_HEADER_CANONICAL),
                "header must be canonical:\n{document}"
            );
            let original_body = radix::module::driver::split_frontmatter(REJECT_CASE)
                .expect("original split")
                .body;
            let formatted_body = radix::module::driver::split_frontmatter(&document)
                .expect("formatted split")
                .body;
            assert_eq!(
                formatted_body, original_body,
                "program bytes must be identical"
            );
        }
        FormatDoc::Full(_) => panic!("a refused program must not report a full format"),
    }
}

#[test]
fn refused_program_header_only_pass_is_idempotent() {
    let path = Path::new("reject-probe.fab");
    let once = match format_single_doc(path, REJECT_CASE, None, DiagnosticMode::Normal, false)
        .expect("first pass")
    {
        FormatDoc::HeaderOnly { document, .. } => document,
        FormatDoc::Full(_) => panic!("a refused program must not report a full format"),
    };
    match format_single_doc(path, &once, None, DiagnosticMode::Normal, false).expect("second pass")
    {
        FormatDoc::HeaderOnly { document, .. } => assert_eq!(
            document, once,
            "second run: already formatted header, program still refused"
        ),
        FormatDoc::Full(_) => panic!("the program is still refused on the second run"),
    }
}

#[test]
fn invalid_toml_header_refuses_the_whole_file() {
    let path = Path::new("invalid-toml-probe.fab");
    let source = "+++ toml\norigin = \n+++ faber\nmain {\n    print \"hello\"\n}\n";
    let outcome = format_single_doc(path, source, None, DiagnosticMode::Normal, false);
    assert!(outcome.is_err(), "an invalid TOML header refuses the file");
    // The splice-level helper names the TOML problem.
    let error = header_only_source_for_write(path, source).expect_err("invalid TOML");
    assert!(
        error.contains("not valid TOML"),
        "the refusal must name the TOML problem: {error}"
    );
}
