//! The `filum` clause word is a directive, not a binding.
//!
//! `lane` or `group` is required: any other word after
//! `filum` is refused `PARSE001:thread_mode_unknown` with the word that was
//! written, and `filum` followed by a non-word token is refused
//! `PARSE001:thread_mode_missing`. `lane` itself stays an ordinary
//! identifier in every other position.

use crate::test_support::{ParseExpectation, assert_parse_error_matches_la, parse_ok_la};

#[test]
fn filum_lane_directive_parses() {
    let _ = parse_ok_la("itera ex t apud [i] filum lane sit v { tacet }");
    let _ = parse_ok_la("redde reducta via summa ex t apud [i] filum lane sit s { redde s }");
    let _ = parse_ok_la("redde scan via summa ex t apud [i] filum lane sit k { redde k }");
}

#[test]
fn filum_group_directive_parses() {
    let _ = parse_ok_la("itera ex t apud [i] filum group sit v { tacet }");
    let _ = parse_ok_la("redde reducta via summa ex t apud [i] filum group sit s { redde s }");
    let _ = parse_ok_la("redde scan via summa ex t apud [i] filum group sit k { redde k }");
    let _ = parse_ok_la("varia numerus group ← 5");
}

#[test]
fn filum_other_word_is_refused_by_name() {
    assert_parse_error_matches_la(
        "itera ex t apud [i] filum f sit v { tacet }",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::ThreadModeUnknown,
            &[("word", "f")],
        ),
    );
    assert_parse_error_matches_la(
        "itera ex t apud [i] filum outer sit v { tacet }",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::ThreadModeUnknown,
            &[("word", "outer")],
        ),
    );
    assert_parse_error_matches_la(
        "redde reducta via summa ex t apud [i] filum f sit s { redde s }",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::ThreadModeUnknown,
            &[("word", "f")],
        ),
    );
    assert_parse_error_matches_la(
        "redde scan via summa ex t apud [i] filum f sit k { redde k }",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::ThreadModeUnknown,
            &[("word", "f")],
        ),
    );
}

#[test]
fn filum_missing_word_is_refused_by_name() {
    assert_parse_error_matches_la(
        "itera ex t apud [i] filum { tacet }",
        ParseExpectation::Id(radix_diagnostics::DiagnosticId::ThreadModeMissing),
    );
    assert_parse_error_matches_la(
        "redde reducta via summa ex t apud [i] filum { redde 1 }",
        ParseExpectation::Id(radix_diagnostics::DiagnosticId::ThreadModeMissing),
    );
    assert_parse_error_matches_la(
        "redde scan via summa ex t apud [i] filum sit k { redde k }",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::ThreadModeUnknown,
            &[("word", "sit")],
        ),
    );
}

#[test]
fn lane_stays_an_ordinary_identifier() {
    let _ = parse_ok_la("varia numerus lane ← 5");
    let _ = parse_ok_la("redde lane");
}
