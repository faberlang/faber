//! `faber format` keeps statements inside blocks tight unless the author left a blank line
//! (collapsing runs of 2+ to 1 and dropping blanks at block edges), groups consecutive same-kind
//! single-line top-level declarations (`import`, `type`, `const`), separates distinct top-level
//! kinds and braced declarations with one empty line, places one empty line before standalone
//! comments following code, and keeps comments attached to the construct immediately below them.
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

const EN_PROBE: &str = "fn add(signed a, signed b) → signed {
    let signed s ← a + b

    return s
}



main {
    let signed x ← 1

    # step two
    let signed y ← 2


    print add(x, y)
}
";

const EN_PROBE_FORMATTED: &str = "fn add(signed a, signed b) → signed {
    let signed s ← a + b

    return s
}

main {
    let signed x ← 1

    # step two
    let signed y ← 2

    print add(x, y)
}
";

#[test]
fn block_statements_stay_tight_with_neighbors_unless_author_separates_them() {
    let source = "main {\n    let signed start ← 0\n    if true { print 1 }\n    print 2\n    for ∞ while false { print 3 }\n    for range 0 ‥ 0 let i { print i }\n    do { print 4 }\n    switch 1 {\n        case 1 { print 5 }\n        default { print 6 }\n    }\n    do { print 7 } catch err { print err }\n    print 8\n}\n";
    let expected = "main {\n    let signed start ← 0\n    if true {\n        print 1\n    }\n    print 2\n    for ∞ while false {\n        print 3\n    }\n    for range 0 ‥ 0 let i {\n        print i\n    }\n    do {\n        print 4\n    }\n    switch 1 {\n        case 1 {\n            print 5\n        }\n        default {\n            print 6\n        }\n    }\n    do {\n        print 7\n    }\n    catch err {\n        print err\n    }\n    print 8\n}\n";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn block_statements_at_both_block_edges_add_no_empty_lines() {
    let source = "main {\n    if true { print 1 }\n}\n";
    let expected = "main {\n    if true {\n        print 1\n    }\n}\n";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn consecutive_block_statements_preserve_authored_blanks_and_collapse_runs() {
    let source =
        "main {\n    if true { print 1 }\n\n\n    if false { print 2 }\n    do { print 3 }\n}\n";
    let expected = "main {\n    if true {\n        print 1\n    }\n\n    if false {\n        print 2\n    }\n    do {\n        print 3\n    }\n}\n";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn comments_following_code_get_one_blank_line_above_and_attach_below() {
    let source = "main {\n    let signed start ← 0\n\n\n    # leading conditional comment\n\n    if true { print 1 }\n    print 2\n}\n";
    let expected = "main {\n    let signed start ← 0\n\n    # leading conditional comment\n    if true {\n        print 1\n    }\n    print 2\n}\n";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn every_supported_continuation_stays_attached_and_commented_ones_own_the_gap() {
    let source = "main {\n    if true { print 1 }\n    elif false { print 2 }\n    else { print 3 }\n    do { print 4 } catch err { print err }\n    do { print 5 }\n}\n";
    let expected = "main {\n    if true {\n        print 1\n    }\n    elif false {\n        print 2\n    }\n    else {\n        print 3\n    }\n    do {\n        print 4\n    }\n    catch err {\n        print err\n    }\n    do {\n        print 5\n    }\n}\n";
    assert_eq!(format_idempotent(source), expected);

    let commented = "main {\n    let signed start ← 0\n    if true { print 1 }\n\n    # elif continuation comment\n    elif false { print 2 }\n\n    # else continuation comment\n    else { print 3 }\n    do { print 4 } catch err { print err }\n    do { print 5 }\n}\n";
    let formatted = format_idempotent(commented);
    assert!(
        formatted.contains("    }\n\n    # elif continuation comment\n    elif false {"),
        "{formatted}"
    );
    assert!(
        formatted.contains("    }\n\n    # else continuation comment\n    else {"),
        "{formatted}"
    );
}

#[test]
fn comments_on_catch_continuations_stay_above_the_keyword() {
    let source = "main {\n    do { print 1 }\n    # catch continuation comment\n    catch err { print err }\n    if true { print 3 }\n    # conditional catch comment\n    catch caught { print caught }\n}\n";
    let expected = "main {\n    do {\n        print 1\n    }\n\n    # catch continuation comment\n    catch err {\n        print err\n    }\n    if true {\n        print 3\n    }\n\n    # conditional catch comment\n    catch caught {\n        print caught\n    }\n}\n";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn match_statements_and_value_conditionals_stay_tight_unless_separated() {
    let source = "union Choice {\n    A {\n        signed n\n    },\n    B\n}\n\nmain {\n    let Choice first ← variant A { n = 1 } ∷ Choice\n    match first {\n        case A let n { print n }\n        case B { print 2 }\n    }\n    let signed number ← true ✓ 1 ✗ 2\n    print number\n}\n";
    let formatted = format_idempotent(source);
    assert!(
        formatted.contains("let Choice first ← variant A { n = 1 } ∷ Choice\n    match first {"),
        "{formatted}"
    );
    assert!(
        formatted.contains("}\n    let signed number ← when true then 1 else 2"),
        "{formatted}"
    );
    assert!(
        formatted.contains("let signed number ← when true then 1 else 2\n    print number"),
        "{formatted}"
    );
}

#[test]
fn nested_method_declarations_are_separated_without_block_edge_blanks() {
    let source = "class Box {\n    mut signed value = 0\n    fn first() → signed { return self.value }\n    fn second() → signed { return self.value }\n}\n";
    let expected = "class Box {\n    mut signed value = 0\n\n    fn first() → signed {\n        return self.value\n    }\n\n    fn second() → signed {\n        return self.value\n    }\n}\n";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn ordinary_statement_spacing_is_only_collapsed_not_inserted() {
    let source = "main {\n    let signed a ← 1\n\n\n    let signed b ← 2\n    print a + b\n}\n";
    let expected = "main {\n    let signed a ← 1\n\n    let signed b ← 2\n    print a + b\n}\n";
    assert_eq!(format_idempotent(source), expected);
}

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
    let signed x ← 1
    let signed y ← 2
    print x + y
}
";
    assert_eq!(format_idempotent(source), source);
}

#[test]
fn blank_lines_survive_inside_nested_blocks() {
    let source = "fn run(signed n) → signed {
    mut signed total ← 0

    if n ≻ 0 {
        total ← total + 1

        total ← total + 2
    }
    else {
        total ← 9


        total ← total + 3
    }

    for ∞ while total ≺ 10 {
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
    let expected = "fn run(signed n) → signed {
    mut signed total ← 0

    if n ≻ 0 {
        total ← total + 1

        total ← total + 2
    }
    else {
        total ← 9

        total ← total + 3
    }

    for ∞ while total ≺ 10 {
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

/// A loop head keeps exactly one space before its binder and before the `{`:
/// a named binder over a range and over a list, and a synthetic (binderless)
/// header each render with no doubled separator.
#[test]
fn loop_heads_keep_one_separator_before_the_binder_and_the_brace() {
    let source = "main {\n    for range 0 ‥ 3 {\n        print 1\n    }\n\n    for range 0 ‥ 3 let i {\n        print i\n    }\n\n    let list<signed> xs ← [0, 1, 2]\n\n    for from xs let v {\n        print v\n    }\n}\n";
    let expected = "main {\n    for range 0 ‥ 3 {\n        print 1\n    }\n\n    for range 0 ‥ 3 let i {\n        print i\n    }\n\n    let list<signed> xs ← [0, 1, 2]\n\n    for from xs let v {\n        print v\n    }\n}\n";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn blank_line_after_an_opening_brace_is_dropped() {
    let source = "main {

    let signed x ← 1

    if x ≻ 0 {

        print x
    }
}
";
    let expected = "main {
    let signed x ← 1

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
    let signed x ← 1
    print x

}
";
    let expected = "main {
    let signed x ← 1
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
functio adde(signatus a, signatus b) → signatus {
    sit signatus s ← a + b

    redde s
}



incipit {
    sit signatus x ← 1

    # gradus secundus
    sit signatus y ← 2


    nota adde(x, y)
}
";

const LA_PROBE_FORMATTED: &str = "+++ toml
locale = \"la\"

+++ faber
functio adde(signatus a, signatus b) → signatus {
    sit signatus s ← a + b

    redde s
}

incipit {
    sit signatus x ← 1

    # gradus secundus
    sit signatus y ← 2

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
    let signed x ← 1


    # two blanks before this comment
    let signed y ← 2



    # three blanks before this one
    print x + y
}
";
    let expected = "main {
    let signed x ← 1

    # two blanks before this comment
    let signed y ← 2

    # three blanks before this one
    print x + y
}
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn comment_following_code_always_gets_one_blank_line_above_it() {
    let source = "main {
    let signed x ← 1

    # one blank before this comment
    let signed y ← 2
    # no blank before this one
    print x + y
}
";
    let expected = "main {
    let signed x ← 1

    # one blank before this comment
    let signed y ← 2

    # no blank before this one
    print x + y
}
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn blank_run_before_a_block_end_comment_collapses_to_one() {
    let source = "fn f() → signed {
    return 1



    # three blanks then the closing brace
}

main {
    print f()
}
";
    let expected = "fn f() → signed {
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
fn blank_lines_between_a_comment_and_its_statement_collapse_so_comment_attaches() {
    let source = "main {
    # lead


    print 1
}
";
    let expected = "main {
    # lead
    print 1
}
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn top_level_single_line_groups_stay_tight_and_comments_separate_sections() {
    let source = "type Signum = signed
type Cognomen = string
type Viget = bool
# --- Generic type aliases ---

type Nomina = list<string>
type Puncta = list<signed>
type Index = map<string, int>
# Nullable type alias
type NomenOptivum = string ∪ none
main {
    # Using primitive aliases
    let Signum signum ← 42
    let Cognomen cognomen ← \"Marcus\"
    let Viget viget ← true
    print signum
    print cognomen
    print viget
    # Using generic aliases
    let Nomina sodales ← [\"Gaius\", \"Lucius\", \"Titus\"]
    print sodales
    let Puncta puncta ← [100, 95, 87]
    print puncta
}
";
    let expected = "type Signum = signed
type Cognomen = string
type Viget = bool

# --- Generic type aliases ---
type Nomina = list<string>
type Puncta = list<signed>
type Index = map<string, int>

# Nullable type alias
type NomenOptivum = string ∪ none

main {
    # Using primitive aliases
    let Signum signum ← 42
    let Cognomen cognomen ← \"Marcus\"
    let Viget viget ← true
    print signum
    print cognomen
    print viget

    # Using generic aliases
    let Nomina sodales ← [\"Gaius\", \"Lucius\", \"Titus\"]
    print sodales
    let Puncta puncta ← [100, 95, 87]
    print puncta
}
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn file_header_comment_keeps_optional_blank_line_and_adjacent_functions_separate_above_doc() {
    let source = "# Module header comment.

fn first() → signed {
    return 1
}
# Doc comment for second
fn second() → signed {
    return 2
}
";
    let expected = "# Module header comment.

fn first() → signed {
    return 1
}

# Doc comment for second
fn second() → signed {
    return 2
}
";
    assert_eq!(format_idempotent(source), expected);
}

#[test]
fn class_field_comments_separate_from_preceding_field() {
    let source = "class FileStatus {
    mut signed mode
    # permission bits
    mut signed link_count
    mut signed owner
}
";
    let expected = "class FileStatus {
    mut signed mode

    # permission bits
    mut signed link_count
    mut signed owner
}
";
    assert_eq!(format_idempotent(source), expected);
}
