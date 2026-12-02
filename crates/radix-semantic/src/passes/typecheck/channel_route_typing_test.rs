//! A5/U10: `sermo<O, R>` conversation typing (DECISIONS D6.11, D6.12).
//!
//! A route served by a Faber handler in the static table types its `ad`
//! call site as `sermo<O, R>`; host routes and bare `sermo` stay
//! `sermo<valor, valor>`. The type arguments are compile-time only: the
//! finalized HIR carries the bare `sermo` carrier every backend matches.

use crate::test_support::{
    analyze_source_la, assert_accepts_la, assert_rejects_with_id_la, entry_local_tys,
};
use radix_diagnostics::DiagnosticId;
use radix_types::Type;

/// `saluta(textus) → numerus`: O = text, R = number.
const TEXT_TO_NUM: &str = "@ ad 'x:y'\nfunctio f(textus n) → numerus { redde 1 }\n";
/// Zero-parameter handler: O = nihil, R = text.
const NO_OPENER: &str = "@ ad 'x:z'\nfunctio g() → textus { redde \"a\" }\n";
/// Cursor handler: R = number, many items.
const CURSOR: &str =
    "@ ad 'x:c'\nfunctio h(textus n) fiunt → numerus {\n    cede 1\n    cede 2\n}\n";
/// Vacuum handler: R = vacuum.
const VACUUM: &str = "@ ad 'x:v'\nfunctio v(textus n) { }\n";

fn program(handlers: &str, body: &str) -> String {
    format!("{handlers}\nincipit {{\n{body}\n}}\n")
}

fn accepts(handlers: &str, body: &str) {
    assert_accepts_la(&program(handlers, body));
}

fn rejects(handlers: &str, body: &str, id: DiagnosticId) {
    assert_rejects_with_id_la(&program(handlers, body), id);
}

// ---- call-site typing and inference ----

#[test]
fn stream_handler_failure_channel_composes_text() {
    const FAILING_HANDLER: &str =
        "@ ad 'm:fail'\nfunctio fail(numerus n) → numerus ⇥ textus { iace \"malum §\"(n) }\n";
    accepts(
        &format!(
            "{FAILING_HANDLER}functio wrap() → numerus ⇥ textus {{\n    sit numerus b ← ad 'm:fail' (4) ↦ numerus\n    redde b\n}}\n"
        ),
        "fac {\n    sit numerus r ← wrap()\n    nota r\n} cape err { }",
    );
    accepts(
        FAILING_HANDLER,
        "fac {\n    sit numerus b ← ad 'm:fail' (4) ↦ numerus\n    nota b\n} cape err { nota err }",
    );
}

#[test]
fn stream_handler_failure_channel_remains_text_in_catch() {
    const FAILING_HANDLER: &str =
        "@ ad 'm:fail'\nfunctio fail(numerus n) → numerus ⇥ textus { iace \"malum\" }\n";
    accepts(
        FAILING_HANDLER,
        "fac {\n    sit numerus b ← ad 'm:fail' (4) ↦ numerus\n    nota b\n} cape err { sit textus message ← err\n nota message }",
    );
    rejects(
        FAILING_HANDLER,
        "fac {\n    sit numerus b ← ad 'm:fail' (4) ↦ numerus\n    nota b\n} cape err { sit numerus message ← err\n nota message }",
        DiagnosticId::InitializerAnnotationMismatch,
    );
}

#[test]
fn materialize_to_reply_type_is_accepted() {
    accepts(
        TEXT_TO_NUM,
        "sit numerus n ← ad 'x:y' (\"a\") ↦ numerus\nnota n",
    );
}

#[test]
fn materialize_to_other_type_is_a_reply_mismatch() {
    rejects(
        TEXT_TO_NUM,
        "sit textus t ← ad 'x:y' (\"a\") ↦ textus\nnota t",
        DiagnosticId::StreamReplyTypeMismatch,
    );
}

#[test]
fn inferred_local_carries_route_types() {
    rejects(
        TEXT_TO_NUM,
        "sit _ s ← ad 'x:y' (\"a\")\nsit textus t ← s ↦ textus\nnota t",
        DiagnosticId::StreamReplyTypeMismatch,
    );
    accepts(
        TEXT_TO_NUM,
        "sit _ s ← ad 'x:y' (\"a\")\nsit numerus n ← s ↦ numerus\nnota n",
    );
}

#[test]
fn opener_must_match_handler_parameter() {
    rejects(
        TEXT_TO_NUM,
        "sit numerus n ← ad 'x:y' (5) ↦ numerus\nnota n",
        DiagnosticId::AdRouteOpenerTypeMismatch,
    );
}

#[test]
fn missing_opener_is_rejected_when_handler_takes_one() {
    rejects(
        TEXT_TO_NUM,
        "sit numerus n ← ad 'x:y' ↦ numerus\nnota n",
        DiagnosticId::AdRouteOpenerMissing,
    );
}

#[test]
fn opener_is_rejected_when_handler_takes_none() {
    rejects(
        NO_OPENER,
        "sit textus t ← ad 'x:z' (\"a\") ↦ textus\nnota t",
        DiagnosticId::AdRouteOpenerUnexpected,
    );
    accepts(NO_OPENER, "sit textus t ← ad 'x:z' ↦ textus\nnota t");
}

#[test]
fn cursor_handler_materializes_as_list_of_reply() {
    accepts(
        CURSOR,
        "sit lista<numerus> xs ← ad 'x:c' (\"a\") ↦ lista<numerus>\nnota xs",
    );
    rejects(
        CURSOR,
        "sit lista<textus> xs ← ad 'x:c' (\"a\") ↦ lista<textus>\nnota xs",
        DiagnosticId::StreamReplyTypeMismatch,
    );
}

#[test]
fn unit_handler_materializes_as_unit() {
    accepts(VACUUM, "sit vacuum u ← ad 'x:v' (\"a\") ↦ vacuum");
    rejects(
        VACUUM,
        "sit textus t ← ad 'x:v' (\"a\") ↦ textus\nnota t",
        DiagnosticId::StreamReplyTypeMismatch,
    );
}

// ---- directional views ----

#[test]
fn input_type_must_match_reply() {
    rejects(
        TEXT_TO_NUM,
        "sit _ s ← ad 'x:y' (\"a\")\nsit _ t ← s.tuus<textus>()\nnota t.fini()",
        DiagnosticId::StreamViewTypeMismatch,
    );
    accepts(
        TEXT_TO_NUM,
        "sit _ s ← ad 'x:y' (\"a\")\nsit _ t ← s.tuus<numerus>()\nnota t.fini()",
    );
}

#[test]
fn omitted_input_type_is_inferred_from_reply() {
    accepts(
        TEXT_TO_NUM,
        "sit _ s ← ad 'x:y' (\"a\")\nsit _ t ← s.tuus()\nsit scrinium<numerus> ∪ nihil f ← t.accipe()\nnota f",
    );
    rejects(
        TEXT_TO_NUM,
        "sit _ s ← ad 'x:y' (\"a\")\nsit _ t ← s.tuus()\nsit scrinium<textus> ∪ nihil f ← t.accipe()\nnota f",
        DiagnosticId::InitializerAnnotationMismatch,
    );
}

#[test]
fn output_type_must_match_opener() {
    rejects(
        TEXT_TO_NUM,
        "sit _ s ← ad 'x:y' (\"a\")\nnota s.meus<numerus>().fini()",
        DiagnosticId::StreamViewTypeMismatch,
    );
}

#[test]
fn output_flush_is_legal_on_a_view() {
    accepts(
        TEXT_TO_NUM,
        "sit _ s ← ad 'x:y' (\"a\")\nsit _ m ← s.meus<textus>()\nm.flush()",
    );
}

#[test]
fn input_flush_is_rejected() {
    rejects(
        TEXT_TO_NUM,
        "sit _ s ← ad 'x:y' (\"a\")\nsit tuus<numerus> t ← s.tuus<numerus>()\nt.flush()",
        DiagnosticId::UnknownMethod,
    );
}

#[test]
fn output_close_is_legal_on_a_faber_route() {
    accepts(
        TEXT_TO_NUM,
        "sit _ s ← ad 'x:y' (\"a\")\nnota s.meus<textus>().fini()\nnota s.meus().fini()",
    );
}

#[test]
fn output_send_toward_a_faber_handler_is_rejected() {
    rejects(
        TEXT_TO_NUM,
        "sit _ s ← ad 'x:y' (\"a\")\ns.meus<textus>().sink(\"b\")",
        DiagnosticId::AnswerHandlerSendClosed,
    );
    rejects(
        TEXT_TO_NUM,
        "sit _ s ← ad 'x:y' (\"a\")\nsit _ m ← s.meus<textus>()\nm.sink(\"b\")",
        DiagnosticId::AnswerHandlerSendClosed,
    );
}

// ---- assignability and written forms ----

#[test]
fn typed_conversation_assigns_to_bare_stream() {
    accepts(
        TEXT_TO_NUM,
        "sit sermo s ← ad 'x:y' (\"a\")\nsit textus t ← s ↦ textus\nnota t",
    );
}

#[test]
fn written_typed_form_matching_the_route_is_accepted() {
    accepts(
        TEXT_TO_NUM,
        "sit sermo<textus, numerus> s ← ad 'x:y' (\"a\")\nsit numerus n ← s ↦ numerus\nnota n",
    );
}

#[test]
fn written_typed_form_disagreeing_with_the_route_is_rejected() {
    rejects(
        TEXT_TO_NUM,
        "sit sermo<textus, textus> s ← ad 'x:y' (\"a\")\nnota s ↦ textus",
        DiagnosticId::StreamTypeArgumentsMismatch,
    );
}

#[test]
fn bare_stream_does_not_assign_to_a_typed_form() {
    rejects(
        "",
        "sit sermo<textus, textus> s ← ad 'runtime:echo' (\"a\")\nnota s ↦ textus",
        DiagnosticId::StreamTypedFromUntyped,
    );
}

#[test]
fn written_stream_takes_zero_or_two_type_arguments() {
    rejects(
        "",
        "sit sermo<textus> s ← ad 'runtime:echo' (\"a\")\nnota s ↦ textus",
        DiagnosticId::StreamArity,
    );
}

#[test]
fn stream_with_value_input_and_output_is_the_bare_form() {
    accepts(
        "",
        "sit sermo<valor, valor> s ← ad 'runtime:echo' (\"a\")\nsit sermo b ← s\nsit textus t ← b ↦ textus\nnota t",
    );
}

// ---- host routes and bare sermo keep today's meaning ----

#[test]
fn host_route_stays_value_to_value() {
    accepts(
        "",
        "sit textus t ← ad 'solum:lege' (5) ↦ textus\nsit _ s ← ad 'solum:lege' (\"a\")\nsit _ v ← s.tuus<numerus>()\nnota t\nnota v.fini()",
    );
}

// ---- erasure ----

#[test]
fn finalized_hir_carries_the_bare_stream_carrier() {
    let result = analyze_source_la(&program(
        TEXT_TO_NUM,
        "sit _ s ← ad 'x:y' (\"a\")\nnota s ↦ numerus",
    ));
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    let tys = entry_local_tys(&result);
    assert_eq!(tys.len(), 1);
    assert!(
        matches!(result.types.get(tys[0]), Type::Struct(_)),
        "typed sermo must erase to the bare carrier, got {:?}",
        result.types.get(tys[0])
    );
}
