//! `faber format` keeps the blank lines the author wrote between statements and
//! between top-level items, collapses a run of them to one, and writes none at
//! the start of a block, at the start of the program, or before a closing brace.
//! A run of blank lines before a comment also collapses to one; blank lines
//! after the final comment of a run stay as written.
//!
//! These run the exact in-process canonical pipeline (`format_session` +
//! `reemit_faber` + `formatted_source_for_write`), so they need no built binary.

use super::format::{format_session, formatted_source_for_write};
use radix::module::driver::reemit_faber;
use std::path::Path;

/// Format `source` once through the canonical CLI pipeline.
fn format_once(source: &str) -> String {
    let path = Path::new("blank-lines-probe.fab");
    let session = format_session(path, None, source).expect("format session");
    let result = reemit_faber(
        &session,
        session
            .config
            .locale_pack
            .as_ref()
            .expect("format emission locale pack"),
        "blank-lines-probe.fab",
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

const EN_PROBE: &str = "fn add(int a, int b) → int {
    let int s ← a + b

    return s
}



main {
    let int x ← 1

    # step two
    let int y ← 2


    print add(x, y)
}
";

const EN_PROBE_FORMATTED: &str = "fn add(int a, int b) → int {
    let int s ← a + b

    return s
}

main {
    let int x ← 1

    # step two
    let int y ← 2

    print add(x, y)
}
";

#[test]
fn authored_blank_lines_survive_and_runs_collapse_to_one() {
    assert_eq!(format_idempotent(EN_PROBE), EN_PROBE_FORMATTED);
}

#[test]
fn a_formatted_file_with_blank_lines_is_a_fixed_point() {
    assert_eq!(format_idempotent(EN_PROBE_FORMATTED), EN_PROBE_FORMATTED);
}

#[test]
fn statements_without_blank_lines_stay_tight() {
    let source = "main {
    let int x ← 1
    let int y ← 2
    print x + y
}
";
    assert_eq!(format_idempotent(source), source);
}

#[test]
fn blank_lines_survive_inside_nested_blocks() {
    let source = "fn run(int n) → int {
    mut int total ← 0

    if n ≻ 0 {
        total ← total + 1

        total ← total + 2
    }
    else {
        total ← 9


        total ← total + 3
    }

    while total ≺ 10 {
        total ← total + 1

        print total
    }

    for range 0 ‥ n let i {
        total ← total + i

        print i
    }

    return total
}
";
    let expected = "fn run(int n) → int {
    mut int total ← 0

    if n ≻ 0 {
        total ← total + 1

        total ← total + 2
    }
    else {
        total ← 9

        total ← total + 3
    }

    while total ≺ 10 {
        total ← total + 1

        print total
    }

    for range 0 ‥ n let i {
        total ← total + i

        print i
    }

    return total
}
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn blank_line_after_an_opening_brace_is_dropped() {
    let source = "main {

    let int x ← 1

    if x ≻ 0 {

        print x
    }
}
";
    let expected = "main {
    let int x ← 1

    if x ≻ 0 {
        print x
    }
}
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn blank_line_before_a_closing_brace_is_dropped() {
    let source = "main {
    let int x ← 1
    print x

}
";
    let expected = "main {
    let int x ← 1
    print x
}
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn blank_lines_at_the_start_of_the_program_are_dropped() {
    let source = "


main {
    print 1
}
";
    let expected = "main {
    print 1
}
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn top_level_statements_keep_their_blank_lines() {
    let source = "print 1

print 2
print 3
";
    assert_eq!(format_idempotent(source), source);
}

const LA_PROBE: &str = "+++ toml
locale = \"la\"

+++ faber
functio adde(numerus a, numerus b) → numerus {
    sit numerus s ← a + b

    redde s
}



incipit {
    sit numerus x ← 1

    # gradus secundus
    sit numerus y ← 2


    nota adde(x, y)
}
";

const LA_PROBE_FORMATTED: &str = "+++ toml
locale = \"la\"

+++ faber
functio adde(numerus a, numerus b) → numerus {
    sit numerus s ← a + b

    redde s
}

incipit {
    sit numerus x ← 1

    # gradus secundus
    sit numerus y ← 2

    nota adde(x, y)
}
";

#[test]
fn latin_locale_keeps_authored_blank_lines_too() {
    assert_eq!(format_idempotent(LA_PROBE), LA_PROBE_FORMATTED);
}

#[test]
fn blank_line_runs_before_comments_collapse_to_one() {
    let source = "main {
    let int x ← 1


    # two blanks before this comment
    let int y ← 2



    # three blanks before this one
    print x + y
}
";
    let expected = "main {
    let int x ← 1

    # two blanks before this comment
    let int y ← 2

    # three blanks before this one
    print x + y
}
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn one_blank_before_a_comment_is_kept_and_none_stays_none() {
    let source = "main {
    let int x ← 1

    # one blank before this comment
    let int y ← 2
    # no blank before this one
    print x + y
}
";
    assert_eq!(format_idempotent(source), source);
}

#[test]
fn blank_run_before_a_block_end_comment_collapses_to_one() {
    let source = "fn f() → int {
    return 1



    # three blanks then the closing brace
}

main {
    print f()
}
";
    let expected = "fn f() → int {
    return 1

    # three blanks then the closing brace
}

main {
    print f()
}
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn blank_lines_after_the_last_comment_stay_as_written() {
    // Blank lines between a comment and its owning statement are the
    // statement-blank-line domain, not the before-comment cap.
    let source = "main {
    # lead


    print 1
}
";
    assert_eq!(format_idempotent(source), source);
}
