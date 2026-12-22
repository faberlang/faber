//! The `filum` clause word is a directive, not a binding.
//!
//! `lane`, `group`, or `ordered` is required: any other word after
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
fn filum_ordered_directive_parses_for_collectives() {
    let _ = parse_ok_la("redde reducta via summa ex t apud [i] filum ordered sit s { redde s }");
    let _ = parse_ok_la("redde scan via summa ex t apud [i] filum ordered sit k { redde k }");
    let _ = parse_ok_la("varia signatus ordered ← 5");
    let _ = parse_ok_la(
        "itera ex t filum group sit v { redde reducta via summa ex t apud [i] filum ordered sit s { redde s } }",
    );
    let _ = parse_ok_la(
        "itera ex t filum group sit v { redde scan via summa ex t apud [i] filum ordered sit s { redde s } }",
    );
}

#[test]
fn filum_group_directive_parses() {
    let _ = parse_ok_la("itera ex t apud [i] filum group sit v { tacet }");
    let _ = parse_ok_la("redde reducta via summa ex t apud [i] filum group sit s { redde s }");
    let _ = parse_ok_la("redde scan via summa ex t apud [i] filum group sit k { redde k }");
    let _ = parse_ok_la("varia signatus group ← 5");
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
    let _ = parse_ok_la("varia signatus lane ← 5");
    let _ = parse_ok_la("redde lane");
}

#[test]
fn thread_directive_ordered_loop_has_no_combine() {
    let source = "itera ex t apud [i] filum ordered sit v { tacet }";
    let parsed = crate::test_support::parse_program_la(source);
    let error = parsed
        .errors
        .iter()
        .find(|error| {
            error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ThreadOrderedLoopNoCombine)
        })
        .expect("ordered loop diagnostic");
    let start = source.find("ordered").unwrap() as u32;
    assert_eq!(error.span, radix_lexer::Span::new(start, start + 7));
}

#[test]
fn thread_directive_visitor_sees_ordered_collectives() {
    use radix_syntax::Visitor;
    struct Identifiers(Vec<radix_lexer::Symbol>);
    impl Visitor for Identifiers {
        fn visit_ident(&mut self, ident: &radix_syntax::Ident) {
            self.0.push(ident.name);
        }
    }
    let parsed = parse_ok_la(
        "redde reducta via summa ex t apud [i] filum ordered sit s { redde s }\n\
         redde scan via summa ex t apud [j] filum ordered sit x { redde x }",
    );
    let mut visitor = Identifiers(Vec::new());
    visitor.visit_program(parsed.program.as_ref().unwrap());
    assert_eq!(
        visitor
            .0
            .iter()
            .filter(|name| parsed.interner.resolve(**name) == "ordered")
            .count(),
        2
    );
}
