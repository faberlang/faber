//! A5/U10: `sermo<O, R>` conversation typing (DECISIONS design note, design note).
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
const TEXT_TO_NUM: &str = "@ ad '@demo/x:y'\nfunctio f(textus n) → signatus { redde 1 }\n";
/// Zero-parameter handler: O = nihil, R = text.
const NO_OPENER: &str = "@ ad '@demo/x:z'\nfunctio g() → textus { redde \"a\" }\n";
/// Cursor handler: R = number, many items.
const CURSOR: &str =
    "@ ad '@demo/x:c'\nfunctio h(textus n) fiunt → signatus {\n    cede 1\n    cede 2\n}\n";
/// Vacuum handler: R = vacuum.
const VACUUM: &str = "@ ad '@demo/x:v'\nfunctio v(textus n) { }\n";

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
    const FAILING_HANDLER: &str = "@ ad '@demo/m:fail'\nfunctio fail(signatus n) → signatus ⇥ textus { iace \"malum §\"(n) }\n";
    accepts(
        &format!(
            "{FAILING_HANDLER}functio wrap() → signatus ⇥ textus {{\n    sit signatus b ← ad '@demo/m:fail' (4) ↦ signatus\n    redde b\n}}\n"
        ),
        "fac {\n    sit signatus r ← wrap()\n    nota r\n} cape err { }",
    );
    accepts(
        FAILING_HANDLER,
        "fac {\n    sit signatus b ← ad '@demo/m:fail' (4) ↦ signatus\n    nota b\n} cape err { nota err }",
    );
}

#[test]
fn stream_handler_failure_channel_remains_text_in_catch() {
    const FAILING_HANDLER: &str =
        "@ ad '@demo/m:fail'\nfunctio fail(signatus n) → signatus ⇥ textus { iace \"malum\" }\n";
    accepts(
        FAILING_HANDLER,
        "fac {\n    sit signatus b ← ad '@demo/m:fail' (4) ↦ signatus\n    nota b\n} cape err { sit textus message ← err\n nota message }",
    );
    rejects(
        FAILING_HANDLER,
        "fac {\n    sit signatus b ← ad '@demo/m:fail' (4) ↦ signatus\n    nota b\n} cape err { sit signatus message ← err\n nota message }",
        DiagnosticId::InitializerAnnotationMismatch,
    );
}

#[test]
fn materialize_to_reply_type_is_accepted() {
    accepts(
        TEXT_TO_NUM,
        "sit signatus n ← ad '@demo/x:y' (\"a\") ↦ signatus\nnota n",
    );
}

#[test]
fn materialize_to_other_type_is_a_reply_mismatch() {
    rejects(
        TEXT_TO_NUM,
        "sit textus t ← ad '@demo/x:y' (\"a\") ↦ textus\nnota t",
        DiagnosticId::StreamReplyTypeMismatch,
    );
}

#[test]
fn inferred_local_carries_route_types() {
    rejects(
        TEXT_TO_NUM,
        "sit _ s ← aperi '@demo/x:y' (\"a\")\nsit textus t ← s ↦ textus\nnota t",
        DiagnosticId::StreamReplyTypeMismatch,
    );
    accepts(
        TEXT_TO_NUM,
        "sit _ s ← aperi '@demo/x:y' (\"a\")\nsit signatus n ← s ↦ signatus\nnota n",
    );
}

#[test]
fn opener_must_match_handler_parameter() {
    rejects(
        TEXT_TO_NUM,
        "sit signatus n ← ad '@demo/x:y' (5) ↦ signatus\nnota n",
        DiagnosticId::AdRouteOpenerTypeMismatch,
    );
}

#[test]
fn missing_opener_is_rejected_when_handler_takes_one() {
    rejects(
        TEXT_TO_NUM,
        "sit signatus n ← ad '@demo/x:y' ↦ signatus\nnota n",
        DiagnosticId::AdRouteOpenerMissing,
    );
}

#[test]
fn opener_is_rejected_when_handler_takes_none() {
    rejects(
        NO_OPENER,
        "sit textus t ← ad '@demo/x:z' (\"a\") ↦ textus\nnota t",
        DiagnosticId::AdRouteOpenerUnexpected,
    );
    accepts(NO_OPENER, "sit textus t ← ad '@demo/x:z' ↦ textus\nnota t");
}

#[test]
fn cursor_handler_materializes_as_list_of_reply() {
    accepts(
        CURSOR,
        "sit lista<signatus> xs ← aperi '@demo/x:c' (\"a\") ↦ lista<signatus>\nnota xs",
    );
    rejects(
        CURSOR,
        "sit lista<textus> xs ← aperi '@demo/x:c' (\"a\") ↦ lista<textus>\nnota xs",
        DiagnosticId::StreamReplyTypeMismatch,
    );
    rejects(
        CURSOR,
        "sit _ xs ← ad '@demo/x:c' (\"a\")\nnota xs",
        DiagnosticId::CallGeneratorRouteRequiresOpen,
    );
}

#[test]
fn unit_handler_materializes_as_unit() {
    accepts(VACUUM, "sit vacuum u ← ad '@demo/x:v' (\"a\") ↦ vacuum");
    rejects(
        VACUUM,
        "sit textus t ← ad '@demo/x:v' (\"a\") ↦ textus\nnota t",
        DiagnosticId::StreamReplyTypeMismatch,
    );
}

// ---- directional views ----

#[test]
fn input_type_must_match_reply() {
    rejects(
        TEXT_TO_NUM,
        "sit _ s ← aperi '@demo/x:y' (\"a\")\nsit _ t ← s.tuus<textus>()\nnota t.fini()",
        DiagnosticId::StreamViewTypeMismatch,
    );
    accepts(
        TEXT_TO_NUM,
        "sit _ s ← aperi '@demo/x:y' (\"a\")\nsit _ t ← s.tuus<signatus>()\nnota t.fini()",
    );
}

#[test]
fn omitted_input_type_is_inferred_from_reply() {
    accepts(
        TEXT_TO_NUM,
        "sit _ s ← aperi '@demo/x:y' (\"a\")\nsit _ t ← s.tuus()\nsit scrinium<signatus> ∪ nihil f ← t.accipe()\nnota f",
    );
    rejects(
        TEXT_TO_NUM,
        "sit _ s ← aperi '@demo/x:y' (\"a\")\nsit _ t ← s.tuus()\nsit scrinium<textus> ∪ nihil f ← t.accipe()\nnota f",
        DiagnosticId::InitializerAnnotationMismatch,
    );
}

#[test]
fn output_type_must_match_opener() {
    rejects(
        TEXT_TO_NUM,
        "sit _ s ← aperi '@demo/x:y' (\"a\")\nnota s.meus<signatus>().fini()",
        DiagnosticId::StreamViewTypeMismatch,
    );
}

#[test]
fn output_flush_is_legal_on_a_view() {
    accepts(
        TEXT_TO_NUM,
        "sit _ s ← aperi '@demo/x:y' (\"a\")\nsit _ m ← s.meus<textus>()\nm.flush()",
    );
}

#[test]
fn input_flush_is_rejected() {
    rejects(
        TEXT_TO_NUM,
        "sit _ s ← aperi '@demo/x:y' (\"a\")\nsit tuus<signatus> t ← s.tuus<signatus>()\nt.flush()",
        DiagnosticId::UnknownMethod,
    );
}

#[test]
fn output_close_is_legal_on_a_faber_route() {
    accepts(
        TEXT_TO_NUM,
        "sit _ s ← aperi '@demo/x:y' (\"a\")\nnota s.meus<textus>().fini()\nnota s.meus().fini()",
    );
}

#[test]
fn output_send_toward_a_faber_handler_is_rejected() {
    rejects(
        TEXT_TO_NUM,
        "sit _ s ← aperi '@demo/x:y' (\"a\")\ns.meus<textus>().sink(\"b\")",
        DiagnosticId::AnswerHandlerSendClosed,
    );
    rejects(
        TEXT_TO_NUM,
        "sit _ s ← aperi '@demo/x:y' (\"a\")\nsit _ m ← s.meus<textus>()\nm.sink(\"b\")",
        DiagnosticId::AnswerHandlerSendClosed,
    );
}

// ---- assignability and written forms ----

#[test]
fn typed_conversation_assigns_to_bare_stream() {
    accepts(
        TEXT_TO_NUM,
        "sit sermo s ← aperi '@demo/x:y' (\"a\")\nsit textus t ← s ↦ textus\nnota t",
    );
}

#[test]
fn written_typed_form_matching_the_route_is_accepted() {
    accepts(
        TEXT_TO_NUM,
        "sit sermo<textus, signatus> s ← aperi '@demo/x:y' (\"a\")\nsit signatus n ← s ↦ signatus\nnota n",
    );
}

#[test]
fn written_typed_form_disagreeing_with_the_route_is_rejected() {
    rejects(
        TEXT_TO_NUM,
        "sit sermo<textus, textus> s ← aperi '@demo/x:y' (\"a\")\nnota s ↦ textus",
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
        "sit textus t ← ad 'solum:lege' (5) ↦ textus\nsit _ s ← ad 'solum:lege' (\"a\")\nsit _ v ← s.tuus<signatus>()\nnota t\nnota v.fini()",
    );
}

// ---- erasure ----

#[test]
fn finalized_hir_carries_the_bare_stream_carrier() {
    let result = analyze_source_la(&program(
        TEXT_TO_NUM,
        "sit _ s ← aperi '@demo/x:y' (\"a\")\nnota s ↦ signatus",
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

// ---- external route contracts & overrides ----

const EXTERNAL_TEXT_TO_NUM: &str = "responsum '@demo/host:ping' (textus n) externa → signatus\n";

#[test]
fn external_route_checks_opener_and_reply_statically() {
    accepts(
        EXTERNAL_TEXT_TO_NUM,
        "sit signatus n ← ad '@demo/host:ping' (\"a\") ↦ signatus\nnota n",
    );
    rejects(
        EXTERNAL_TEXT_TO_NUM,
        "sit signatus n ← ad '@demo/host:ping' (5) ↦ signatus\nnota n",
        DiagnosticId::AdRouteOpenerTypeMismatch,
    );
    rejects(
        EXTERNAL_TEXT_TO_NUM,
        "sit textus t ← ad '@demo/host:ping' (\"a\") ↦ textus\nnota t",
        DiagnosticId::StreamReplyTypeMismatch,
    );
}

#[test]
fn external_route_implicit_error_channel_requires_handler_outside_main() {
    rejects(
        &format!(
            "{EXTERNAL_TEXT_TO_NUM}functio helper() → signatus {{\n    redde ad '@demo/host:ping' (\"a\") ↦ signatus\n}}\n"
        ),
        "nota helper()",
        DiagnosticId::FailableConversionRequiresHandler,
    );
    rejects(
        &format!(
            "{EXTERNAL_TEXT_TO_NUM}functio helper() → signatus {{\n    sit _ s ← aperi '@demo/host:ping' (\"a\")\n    redde s ↦ signatus\n}}\n"
        ),
        "nota helper()",
        DiagnosticId::FailableConversionRequiresHandler,
    );
    rejects(
        &format!(
            "{EXTERNAL_TEXT_TO_NUM}functio helper() → signatus {{\n    sit _ s ← aperi '@demo/host:ping' (\"a\")\n    sit _ alias ← s\n    redde alias ↦ signatus\n}}\n"
        ),
        "nota helper()",
        DiagnosticId::FailableConversionRequiresHandler,
    );
    rejects(
        &format!(
            "{EXTERNAL_TEXT_TO_NUM}functio helper() → signatus {{\n    varia sermo s\n    s ← aperi '@demo/host:ping' (\"a\")\n    redde s ↦ signatus\n}}\n"
        ),
        "nota helper()",
        DiagnosticId::FailableConversionRequiresHandler,
    );
    accepts(
        &format!(
            "{EXTERNAL_TEXT_TO_NUM}functio bound_default() → signatus {{\n    sit _ s ← aperi '@demo/host:ping' (\"a\")\n    redde s ↦ signatus ⊥ 0\n}}\n\
             functio bound_catch() → signatus {{\n    sit _ s ← aperi '@demo/host:ping' (\"a\")\n    fac {{ redde s ↦ signatus }} cape err {{ redde 0 }}\n}}\n\
             functio bound_propagate() → signatus ⇥ valor {{\n    sit _ s ← aperi '@demo/host:ping' (\"a\")\n    redde s ↦ signatus\n}}\n"
        ),
        "nota bound_default()\nnota bound_catch()\nfac { nota bound_propagate() } cape err { }",
    );
    accepts(
        &format!(
            "{EXTERNAL_TEXT_TO_NUM}functio with_default() → signatus {{\n    redde ad '@demo/host:ping' (\"a\") ↦ signatus ⊥ 0\n}}\n\
             functio with_catch() → signatus {{\n    fac {{ redde ad '@demo/host:ping' (\"a\") ↦ signatus }} cape err {{ redde 0 }}\n}}\n\
             functio with_propagate() → signatus ⇥ valor {{\n    redde ad '@demo/host:ping' (\"a\") ↦ signatus\n}}\n"
        ),
        "nota with_default()\nnota with_catch()\nfac { nota with_propagate() } cape err { }",
    );
}

#[test]
fn bodied_override_with_mismatched_signature_is_rejected() {
    rejects(
        &format!(
            "{EXTERNAL_TEXT_TO_NUM}responsum '@demo/host:ping' (signatus n) → signatus {{ redde n }}\n"
        ),
        "nota 1",
        DiagnosticId::AnswerOverrideSignatureMismatch,
    );
    rejects(
        &format!(
            "{EXTERNAL_TEXT_TO_NUM}responsum '@demo/host:ping' (textus n) → textus {{ redde n }}\n"
        ),
        "nota 1",
        DiagnosticId::AnswerOverrideSignatureMismatch,
    );
    rejects(
        &format!(
            "{EXTERNAL_TEXT_TO_NUM}responsum '@demo/host:ping' (textus n) fiunt → signatus {{ cede 1 }}\n"
        ),
        "nota 1",
        DiagnosticId::AnswerOverrideSignatureMismatch,
    );
}

#[test]
fn override_error_types_must_match() {
    let external = "responsum '@demo/host:ping' (textus n) externa → signatus ⇥ textus\n";
    for error in [" ⇥ valor", ""] {
        rejects(
            &format!(
                "{external}responsum '@demo/host:ping' (textus n) → signatus{error} {{ redde 1 }}\n"
            ),
            "nota 1",
            DiagnosticId::AnswerOverrideSignatureMismatch,
        );
    }
    accepts(
        &format!(
            "{external}responsum '@demo/host:ping' (textus n) → signatus ⇥ textus {{ redde 1 }}\n"
        ),
        "nota 1",
    );
    rejects(
        &format!(
            "{EXTERNAL_TEXT_TO_NUM}responsum '@demo/host:ping' (textus n) → signatus ⇥ textus {{ redde 1 }}\n"
        ),
        "nota 1",
        DiagnosticId::AnswerOverrideSignatureMismatch,
    );
}

#[test]
fn imported_external_route_preserves_declared_failure_channel() {
    use crate::file_interface::FileInterface;
    use crate::passes::routes::route_exports;
    use crate::test_support::{analyze_ok_la, analyze_source_with_import_contract_la};
    use std::collections::BTreeMap;

    let provider = analyze_ok_la(
        "responsum '@demo/host:typed' (textus n) externa → signatus ⇥ textus\n\
         responsum '@demo/host:default' (textus n) externa → signatus",
    );
    let result = &provider.result;
    let mut interface = FileInterface::new();
    interface.routes = route_exports(
        result.hir.as_ref().expect("provider HIR"),
        &result.types,
        &provider.interner,
        &result.resolver,
        None,
    )
    .expect("route snapshots");
    let analyze = |source: &str| {
        analyze_source_with_import_contract_la(
            source,
            BTreeMap::new(),
            BTreeMap::from([("provider".to_owned(), interface.clone())]),
        )
    };
    let good = analyze(
        "functio wrap() → signatus ⇥ textus { redde ad '@demo/host:typed' (\"a\") ↦ signatus }\nincipit { tacet }",
    );
    assert!(!good.is_err(), "{:?}", good.diagnostics);
    let bad = analyze(
        "functio wrap() → signatus ⇥ valor { redde ad '@demo/host:typed' (\"a\") ↦ signatus }\nincipit { tacet }",
    );
    assert!(
        bad.diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::FailableCallConversionAbsent)),
        "{:?}",
        bad.diagnostics
    );
    let other = analyze(
        "functio wrap() → signatus ⇥ bivalens { redde ad '@demo/host:typed' (\"a\") ↦ signatus }\nincipit { tacet }",
    );
    assert!(
        other
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::FailableCallConversionAbsent)),
        "{:?}",
        other.diagnostics
    );
    let catch = analyze(
        "incipit { fac { sit signatus n ← ad '@demo/host:typed' (\"a\") ↦ signatus } cape err { sit textus message ← err } }",
    );
    assert!(!catch.is_err(), "{:?}", catch.diagnostics);
    let missing = analyze(
        "functio wrap() → signatus { redde ad '@demo/host:typed' (\"a\") ↦ signatus }\nincipit { tacet }",
    );
    assert!(
        missing
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::FailableConversionRequiresHandler)),
        "{:?}",
        missing.diagnostics
    );
    let default = analyze(
        "functio wrap() → signatus ⇥ valor { redde ad '@demo/host:default' (\"a\") ↦ signatus }\nincipit { tacet }",
    );
    assert!(!default.is_err(), "{:?}", default.diagnostics);
    let default_bad = analyze(
        "functio wrap() → signatus ⇥ textus { redde ad '@demo/host:default' (\"a\") ↦ signatus }\nincipit { tacet }",
    );
    assert!(
        default_bad
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ConversionFailureChannelValueRequired)),
        "{:?}",
        default_bad.diagnostics
    );
    let local = program(
        "responsum '@demo/host:typed' (textus n) externa → signatus ⇥ textus\nfunctio wrap() → signatus ⇥ textus { redde ad '@demo/host:typed' (\"a\") ↦ signatus }",
        "tacet",
    );
    assert_accepts_la(&local);
}

#[test]
fn direct_route_call_evaluates_to_reply_type_for_classes_optionals_and_void_recovery() {
    let decls = "genus VolumeSpace {\n    sit signatus total\n    sit signatus available\n}\n\
        responsum '@demo/fs:volume_space' (textus path) externa → VolumeSpace\n\
        responsum '@demo/fs:read_text' (textus path) externa → textus ∪ nihil\n\
        responsum '@demo/hud:show' (textus msg) externa → vacuum\n";
    accepts(
        &format!(
            "{decls}\
             functio safe_space(textus p) → VolumeSpace ⇥ valor {{\n\
                 redde ad '@demo/fs:volume_space' (p)\n\
             }}\n\
             functio safe_read(textus p) → textus ∪ nihil {{\n\
                 redde ad '@demo/fs:read_text' (p) ⊥ nulla\n\
             }}\n\
             functio safe_hud(textus m) → vacuum {{\n\
                 ad '@demo/hud:show' (m) ⊥ tacet\n\
             }}\n"
        ),
        "ad '@demo/hud:show' (\"hi\")\n\
         ad '@demo/hud:show' (\"hi\") ⊥ tacet\n\
         sit VolumeSpace s ← ad '@demo/fs:volume_space' (\"/\")\n\
         sit textus ∪ nihil t ← safe_read(\"/tmp\")\n\
         safe_hud(\"ok\")\n\
         nota s.total\n\
         nota t",
    );
    rejects(
        &format!(
            "{decls}functio unhandled_hud(textus m) → vacuum {{\n    ad '@demo/hud:show' (m)\n}}\n"
        ),
        "unhandled_hud(\"x\")",
        DiagnosticId::FailableConversionRequiresHandler,
    );
}
