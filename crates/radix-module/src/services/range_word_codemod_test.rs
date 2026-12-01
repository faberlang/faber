//! Span-based zero-start range-head codemod service tests.

use super::rewrite_zero_start_range_heads;
use crate::locale::LocalePack;

fn pack(locale: &str) -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
        .unwrap_or_else(|err| panic!("installed {locale} pack should load: {err:?}"))
}

/// Rewrite `source` and assert the exact output and head count.
#[track_caller]
fn assert_rewrite(locale: &str, source: &str, expected: &str, heads: usize) {
    let result = rewrite_zero_start_range_heads(&pack(locale), source)
        .unwrap_or_else(|message| panic!("codemod refused {source:?}: {message}"));
    assert_eq!(result.rewritten, heads, "{source}");
    assert_eq!(result.source, expected, "{source}");
}

#[test]
fn english_exclusive_and_inclusive_heads_use_the_range_words() {
    let source = "+++\nlocale = \"en\"\n+++\nmain {\n    for range 0 ‥ 3 let i {\n        print i\n    }\n    for range 0 … 5 let i {\n        print i\n    }\n}\n";
    let expected = "+++\nlocale = \"en\"\n+++\nmain {\n    for exclusive 3 let i {\n        print i\n    }\n    for inclusive 5 let i {\n        print i\n    }\n}\n";
    assert_rewrite("en", source, expected, 2);
}

#[test]
fn latin_head_rewrites_to_the_ante_word() {
    let source = "+++\nlocale = \"la\"\n+++\nitera ab 0 ‥ 4 sit i {\n    nota i\n}\n";
    let expected = "+++\nlocale = \"la\"\n+++\nitera ante 4 sit i {\n    nota i\n}\n";
    assert_rewrite("la", source, expected, 1);
}

#[test]
fn binders_are_kept_for_let_let_mut_and_none() {
    let source = "for range 0 ‥ 4 let i {\n    print i\n}\nfor range 0 ‥ 5 let mut i {\n    print i\n}\nfor range 0 ‥ 6 {\n    print 1\n}\n";
    let expected = "for exclusive 4 let i {\n    print i\n}\nfor exclusive 5 let mut i {\n    print i\n}\nfor exclusive 6 {\n    print 1\n}\n";
    assert_rewrite("en", source, expected, 3);
}

#[test]
fn step_thread_and_apud_clauses_are_kept() {
    let source = "itera ab 0 ‥ 6 per 2 sit i {\n    nota i\n}\nitera ab 0 ‥ 7 filum lane sit i {\n    nota i\n}\nitera ab 0 ‥ 8 apud [i] sit x {\n    nota x\n}\n";
    let expected = "itera ante 6 per 2 sit i {\n    nota i\n}\nitera ante 7 filum lane sit i {\n    nota i\n}\nitera ante 8 apud [i] sit x {\n    nota x\n}\n";
    assert_rewrite("la", source, expected, 3);
}

#[test]
fn nested_clauses_commas_and_lockstep_sources_are_rewritten_in_place() {
    let source = "itera ab 0 ‥ 3, ab 0 ‥ 4 sit i, j {\n    itera ab 0 ‥ 5 sit q {\n        nota i, j, q\n    }\n}\nitera ab 0 ‥ 6 cum 0 ‥ 7 sit i, j {\n    nota i, j\n}\n";
    let expected = "itera ante 3, ante 4 sit i, j {\n    itera ante 5 sit q {\n        nota i, j, q\n    }\n}\nitera ante 6 cum ante 7 sit i, j {\n    nota i, j\n}\n";
    assert_rewrite("la", source, expected, 5);
}

#[test]
fn one_qualifying_comma_clause_leaves_the_other_alone() {
    let source = "itera ab 1 ‥ 3, ab 0 ‥ 4 sit i, j {\n    nota i, j\n}\n";
    let expected = "itera ab 1 ‥ 3, ante 4 sit i, j {\n    nota i, j\n}\n";
    assert_rewrite("la", source, expected, 1);
}

#[test]
fn lockstep_first_only_rewrites_the_first_source() {
    let source = "itera ab 0 ‥ 4 cum xs sit i, x {\n    nota i, x\n}\n";
    let expected = "itera ante 4 cum xs sit i, x {\n    nota i, x\n}\n";
    assert_rewrite("la", source, expected, 1);
}

#[test]
fn lockstep_second_only_leaves_the_whole_clause_alone() {
    let source = "itera ab 1 ‥ n cum 0 ‥ m sit i, j {\n    nota i, j\n}\n";
    assert_rewrite("la", source, source, 0);
}

#[test]
fn a_head_without_spaces_is_rewritten() {
    assert_rewrite(
        "la",
        "itera ab 0‥7 sit i {\n    nota i\n}\n",
        "itera ante 7 sit i {\n    nota i\n}\n",
        1,
    );
}

#[test]
fn loops_inside_a_closure_and_a_kernel_are_rewritten() {
    let source = "functio proba(numerus n) → nihil {\n    sit _ f ← () → nihil ∴ fac {\n        itera ab 0 ‥ 3 sit i {\n            nota i\n        }\n    }\n    f()\n}\n\nnucleum cella(varia tensor<numerus, [4]> xs) → vacuum {\n    itera ab 0 ‥ 4 sit i {\n        xs[i] ← i\n    }\n}\n";
    let expected = "functio proba(numerus n) → nihil {\n    sit _ f ← () → nihil ∴ fac {\n        itera ante 3 sit i {\n            nota i\n        }\n    }\n    f()\n}\n\nnucleum cella(varia tensor<numerus, [4]> xs) → vacuum {\n    itera ante 4 sit i {\n        xs[i] ← i\n    }\n}\n";
    assert_rewrite("la", source, expected, 2);
}

#[test]
fn non_zero_and_derived_starts_are_left_alone() {
    for source in [
        "itera ab 1 ‥ n sit i {\n    nota i\n}\n",
        "itera ab 0 + k ‥ n sit i {\n    nota i\n}\n",
        "itera ab 0.0 ‥ n sit i {\n    nota i\n}\n",
        "itera ab a ‥ n sit i {\n    nota i\n}\n",
        "itera ab 0x0 ‥ n sit i {\n    nota i\n}\n",
        "itera ab 0 ante n sit i {\n    nota i\n}\n",
    ] {
        assert_rewrite("la", source, source, 0);
    }
}

#[test]
fn negative_literal_and_dynamic_ends_are_left_alone() {
    for source in [
        "itera ab 0 ‥ -3 sit i {\n    nota i\n}\n",
        "itera ab 0 … n sit i {\n    nota i\n}\n",
    ] {
        assert_rewrite("la", source, source, 0);
    }
}

#[test]
fn ranges_outside_a_loop_head_are_left_alone() {
    let source = "itera ab xs sit x {\n    si x ∈ 0 ‥ n {\n        nota 1\n    }\n}\nitera ab (0 ‥ n) sit i {\n    nota i\n}\nnota \"range 0 ‥ n\"\nnota 0‥n ↦ tensor<numerus, [2]>\n";
    assert_rewrite("la", source, source, 0);
}

#[test]
fn a_parenthesized_later_source_is_left_alone() {
    let source = "itera ab 0 ‥ 4 cum (0 ‥ m) sit i, j {\n    nota i, j\n}\n";
    let expected = "itera ante 4 cum (0 ‥ m) sit i, j {\n    nota i, j\n}\n";
    assert_rewrite("la", source, expected, 1);
}

#[test]
fn a_comment_outside_the_head_does_not_stop_the_rewrite() {
    let source = "# above the loop\nitera ab 0 ‥ 4 sit i {\n    # inside the body\n    nota i\n}\n";
    let expected = "# above the loop\nitera ante 4 sit i {\n    # inside the body\n    nota i\n}\n";
    assert_rewrite("la", source, expected, 1);
}

#[test]
fn a_comment_inside_the_head_is_not_representable() {
    // The lexer admits a hash comment only at a line start, so a comment between `ab` and the
    // upper bound is a lexical error; the codemod refuses the document instead of rewriting it.
    let source = "itera ab 0\n    # why\n    ‥ n sit i {\n    nota i\n}\n";
    assert!(rewrite_zero_start_range_heads(&pack("la"), source).is_err());
}

#[test]
fn the_frontmatter_offset_is_preserved() {
    let source = "+++ toml\nlocale = \"la\"\nterm = \"probe\"\n\n+++ faber\nitera ab 0 ‥ 4 sit i {\n    nota i\n}\n";
    let expected = "+++ toml\nlocale = \"la\"\nterm = \"probe\"\n\n+++ faber\nitera ante 4 sit i {\n    nota i\n}\n";
    assert_rewrite("la", source, expected, 1);
}

#[test]
fn codemod_is_idempotent_and_refuses_parse_errors() {
    let input = "itera ab 0 ‥ 4 sit i {\n    nota i\n}\n";
    let once = rewrite_zero_start_range_heads(&pack("la"), input).expect("first rewrite");
    let twice = rewrite_zero_start_range_heads(&pack("la"), &once.source).expect("second rewrite");
    assert_eq!(once.rewritten, 1);
    assert_eq!(twice.rewritten, 0);
    assert_eq!(twice.source, once.source);
    assert!(rewrite_zero_start_range_heads(&pack("la"), "itera ab 0 ‥ {\n").is_err());
}

#[test]
fn a_complete_document_without_heads_is_returned_unchanged() {
    let source = "itera ante n sit i {\n    nota i\n}\n";
    let result = rewrite_zero_start_range_heads(&pack("la"), source).expect("codemod");
    assert_eq!(result.rewritten, 0);
    assert_eq!(result.source, source);
}

#[test]
fn reduction_heads_rewrite_and_preserve_neighbours() {
    let source = "print reduce via sum from 0 ‥ 4\nprint reduce via sum from 0 … 0\nprint reduce via sum from 0 ‥ n\n";
    let expected =
        "print reduce via sum exclusive 4\nprint reduce via sum inclusive 0\nprint reduce via sum from 0 ‥ n\n";
    assert_rewrite("en", source, expected, 2);
    let source = "sit numerus x ← reducta ab 0 … 4 fer 0 ut acc sit i { redde acc + i }\n";
    let expected = "sit numerus x ← reducta usque 4 fer 0 ut acc sit i { redde acc + i }\n";
    assert_rewrite("la", source, expected, 1);
}

#[test]
fn retired_reduction_lockstep_is_refused() {
    let source = "redde reducta via summa ex 0 ‥ 4 et 0 ‥ 4 sit x et y { redde x + y }\n";
    assert!(rewrite_zero_start_range_heads(&pack("la"), source).is_err());
}

#[test]
fn carried_reduction_english_head_rewrites() {
    let source = "let int x ← reduce range 0 ‥ 4 carry 0 as acc let i { return acc + i }\n";
    let expected = "let int x ← reduce exclusive 4 carry 0 as acc let i { return acc + i }\n";
    assert_rewrite("en", source, expected, 1);
}

#[test]
fn reduction_nonliteral_and_descending_bounds_are_unchanged() {
    let source = "print reduce via sum from 0 ‥ -3\nprint reduce via sum from xs\nprint reduce via sum from 0 ‥ N\n";
    assert_rewrite("en", source, source, 0);
}

#[test]
fn carried_reduction_lockstep_obeys_first_source_gate() {
    let source = "let int x ← reduce range 0 ‥ 4 with 0 … 5 carry 0 as acc let i with j { return acc + i + j }\n";
    let expected =
        "let int x ← reduce exclusive 4 with inclusive 5 carry 0 as acc let i with j { return acc + i + j }\n";
    assert_rewrite("en", source, expected, 2);
    let source = "let int x ← reduce range 1 ‥ 4 with 0 ‥ 5 carry 0 as acc let i with j { return acc + i + j }\n";
    assert_rewrite("en", source, source, 0);
    let source = "let int x ← reduce range 0 ‥ 4 with 1 ‥ 5 carry 0 as acc let i with j { return acc + i + j }\n";
    let expected = "let int x ← reduce exclusive 4 with 1 ‥ 5 carry 0 as acc let i with j { return acc + i + j }\n";
    assert_rewrite("en", source, expected, 1);
}

#[test]
fn latin_plain_reduction_uses_range_word() {
    let source = "nota reducta via summa ex 0 ‥ 0\n";
    let expected = "nota reducta via summa ante 0\n";
    assert_rewrite("la", source, expected, 1);
}

#[test]
fn english_loop_lockstep_rewrites_and_retired_join_is_refused() {
    let source = "for range 0 ‥ 4 with 0 … 5 let i with j {\n    print i, j\n}\n";
    let expected = "for exclusive 4 with inclusive 5 let i with j {\n    print i, j\n}\n";
    assert_rewrite("en", source, expected, 2);
    let retired = "for range 0 ‥ 4 and 0 … 5 let i and j {\n    print i, j\n}\n";
    assert!(rewrite_zero_start_range_heads(&pack("en"), retired).is_err());
}

#[test]
fn parenthesized_literal_lockstep_source_is_not_rewritten() {
    let source = "itera ab 0 ‥ 4 cum (0 ‥ 5) sit i, j {\n    nota i, j\n}\n";
    let expected = "itera ante 4 cum (0 ‥ 5) sit i, j {\n    nota i, j\n}\n";
    assert_rewrite("la", source, expected, 1);
}

#[test]
fn retired_latin_loop_lockstep_is_refused() {
    let source = "itera ab 0 ‥ 4 et 0 ‥ 5 sit i et j {\n    nota i, j\n}\n";
    assert!(rewrite_zero_start_range_heads(&pack("la"), source).is_err());
}

#[test]
fn written_and_implied_corpus_cases_rewrite_the_written_heads_only() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for (path, locale, heads) in [
        (
            "corpus/behavior/implied-range/written-and-implied-heads-agree/main.fab",
            "en",
            7usize,
        ),
        (
            "corpus/behavior/implied-range/written-and-implied-heads-agree-la/main.fab",
            "la",
            3,
        ),
    ] {
        let source = std::fs::read_to_string(root.join(path)).unwrap_or_else(|e| panic!("{path}: {e}"));
        let result = rewrite_zero_start_range_heads(&pack(locale), &source)
            .unwrap_or_else(|message| panic!("{path}: {message}"));
        assert_eq!(result.rewritten, heads, "{path}");
        for long in [
            "range 0 ‥",
            "range 0 …",
            "ab 0 ‥",
            "ab 0 …",
            "from 0 ‥",
            "from 0 …",
            "ex 0 ‥",
            "ex 0 …",
        ] {
            assert!(!result.source.contains(long), "{path} still holds {long}");
        }
    }
}
