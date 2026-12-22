//! Callmark trial: call-site access markers must agree with the signature.
//!
//! A parameter declared `mut` (Latin `in`), `own` or `copy` needs the same
//! marker at the call; a read-only parameter is bare, with `ref` (`de`) as the
//! optional explicit default. Fixtures use latin spellings because the radix
//! unit-test harness compiles bare source without the en-locale lex pack.

use crate::test_support::{analyze_ok_la, analyze_source_la, assert_rejects_with_id_la};
use radix_diagnostics::DiagnosticId;

const DEFS: &str = "functio bump(varia lista<signatus> xs) → vacuum { xs.appende(1) }\n\
functio eat(own lista<signatus> xs) → vacuum { nota xs.longitudo() }\n\
functio dup(copy lista<signatus> xs) → vacuum { nota xs.longitudo() }\n\
functio peek(lista<signatus> xs) → vacuum { nota xs.longitudo() }\n\
functio peek_ref(de lista<signatus> xs) → vacuum { nota xs.longitudo() }\n\
functio make() → lista<signatus> { redde [1, 2] }\n";

fn call(body: &str) -> String {
    format!("{DEFS}incipit {{\n    varia lista<signatus> a ← [1, 2, 3]\n    {body}\n}}")
}

#[test]
fn matching_markers_are_accepted() {
    let _ = analyze_ok_la(&call("bump(varia a)"));
    let _ = analyze_ok_la(&call("eat(own a)"));
    let _ = analyze_ok_la(&call("dup(copy a)"));
}

#[test]
fn read_only_stays_bare_and_ref_is_optional() {
    let _ = analyze_ok_la(&call("peek(a)"));
    let _ = analyze_ok_la(&call("peek(de a)"));
    let _ = analyze_ok_la(&call("peek_ref(a)"));
    let _ = analyze_ok_la(&call("peek_ref(de a)"));
}

#[test]
fn missing_marker_is_call_marker_missing() {
    assert_rejects_with_id_la(
        &call("bump(a)"),
        radix_diagnostics::DiagnosticId::CallMarkerMissing,
    );
    assert_rejects_with_id_la(
        &call("eat(a)"),
        radix_diagnostics::DiagnosticId::CallMarkerMissing,
    );
    assert_rejects_with_id_la(
        &call("dup(a)"),
        radix_diagnostics::DiagnosticId::CallMarkerMissing,
    );
}

#[test]
fn wrong_marker_is_call_marker_mismatch() {
    assert_rejects_with_id_la(
        &call("bump(own a)"),
        radix_diagnostics::DiagnosticId::CallMarkerMismatch,
    );
    assert_rejects_with_id_la(
        &call("eat(copy a)"),
        radix_diagnostics::DiagnosticId::CallMarkerMismatch,
    );
    assert_rejects_with_id_la(
        &call("dup(varia a)"),
        radix_diagnostics::DiagnosticId::CallMarkerMismatch,
    );
    assert_rejects_with_id_la(
        &call("bump(de a)"),
        radix_diagnostics::DiagnosticId::CallMarkerMismatch,
    );
}

#[test]
fn mutating_marker_on_read_only_param_is_rejected() {
    assert_rejects_with_id_la(
        &call("peek(varia a)"),
        radix_diagnostics::DiagnosticId::CallMarkerOnReadOnly,
    );
    assert_rejects_with_id_la(
        &call("peek_ref(own a)"),
        radix_diagnostics::DiagnosticId::CallMarkerOnReadOnly,
    );
    assert_rejects_with_id_la(
        &call("peek(copy a)"),
        radix_diagnostics::DiagnosticId::CallMarkerOnReadOnly,
    );
}

#[test]
fn diagnostic_names_expected_and_found_marker() {
    let result = analyze_source_la(&call("bump(a)"));
    let err = result
        .diagnostics
        .iter()
        .find(|err| (err).diagnostic_id == Some(radix_diagnostics::DiagnosticId::CallMarkerMissing))
        .expect("call_marker_missing diagnostic");
    let arg = |name: &str| {
        err.args
            .iter()
            .find(|arg| arg.name == name)
            .map(|arg| arg.value.clone())
    };
    assert_eq!(arg("expected").as_deref(), Some("mut"));
    assert_eq!(arg("found").as_deref(), Some("none"));
}

#[test]
fn temporary_to_mut_param_is_not_writable_whatever_the_marker() {
    // The write would be lost: the writable-place rule (SEM020) rejects it
    // even when the marker agrees.
    assert_rejects_with_id_la(
        &call("bump(varia make())"),
        radix_diagnostics::DiagnosticId::MutArgumentNotWritable,
    );
    assert_rejects_with_id_la(
        &call("bump(make())"),
        radix_diagnostics::DiagnosticId::CallMarkerMissing,
    );
}

#[test]
fn temporary_with_matching_own_or_copy_marker_is_accepted() {
    let _ = analyze_ok_la(&call("eat(own make())"));
    let _ = analyze_ok_la(&call("dup(copy make())"));
    assert_rejects_with_id_la(
        &call("eat(make())"),
        radix_diagnostics::DiagnosticId::CallMarkerMissing,
    );
    assert_rejects_with_id_la(
        &call("dup(own make())"),
        radix_diagnostics::DiagnosticId::CallMarkerMismatch,
    );
}

const GENUS: &str = "genus Box {\n    varia signatus n\n    \
functio fill(varia lista<signatus> ys) → vacuum { ys.appende(1) }\n    \
functio take(own lista<signatus> ys) → vacuum { nota ys.longitudo() }\n    \
functio look(lista<signatus> ys) → vacuum { nota ys.longitudo() }\n}\n";

fn method(body: &str) -> String {
    format!(
        "{GENUS}incipit {{\n    varia lista<signatus> a ← [1]\n    varia Box b ← Box {{ n = 1 }}\n    {body}\n}}"
    )
}

#[test]
fn method_arguments_follow_the_signature_modes() {
    let _ = analyze_ok_la(&method("b.fill(varia a)"));
    let _ = analyze_ok_la(&method("b.take(own a)"));
    let _ = analyze_ok_la(&method("b.look(a)"));
    let _ = analyze_ok_la(&method("b.look(de a)"));
    assert_rejects_with_id_la(
        &method("b.fill(a)"),
        radix_diagnostics::DiagnosticId::CallMarkerMissing,
    );
    assert_rejects_with_id_la(
        &method("b.take(a)"),
        radix_diagnostics::DiagnosticId::CallMarkerMissing,
    );
    assert_rejects_with_id_la(
        &method("b.take(varia a)"),
        radix_diagnostics::DiagnosticId::CallMarkerMismatch,
    );
    assert_rejects_with_id_la(
        &method("b.look(varia a)"),
        radix_diagnostics::DiagnosticId::CallMarkerOnReadOnly,
    );
}

#[test]
fn method_receiver_carries_no_marker_and_intrinsics_are_exempt() {
    let _ = analyze_ok_la(&method("a.appende(9)"));
    let _ = analyze_ok_la(&method("nota a.longitudo()"));
}

const APPLY: &str = "functio apply((varia lista<signatus>) → vacuum f, varia lista<signatus> xs) → vacuum {\n    f(varia xs)\n}\n";

#[test]
fn function_value_calls_use_the_function_type_modes() {
    let _ = analyze_ok_la(&format!(
        "{DEFS}{APPLY}incipit {{\n    varia lista<signatus> a ← [1]\n    apply(bump, varia a)\n}}"
    ));
    for (call, expected) in [
        ("f(xs)", DiagnosticId::CallMarkerMissing),
        ("f(own xs)", DiagnosticId::CallMarkerMismatch),
    ] {
        let source = format!(
            "{DEFS}functio apply((varia lista<signatus>) → vacuum f, varia lista<signatus> xs) → vacuum {{\n    {call}\n}}\nincipit {{ }}"
        );
        assert_rejects_with_id_la(&source, expected);
    }
    // The type declares no mode: any mutating marker is on a read-only slot.
    let source = format!(
        "{DEFS}functio apply((lista<signatus>) → vacuum f, varia lista<signatus> xs) → vacuum {{\n    f(varia xs)\n}}\nincipit {{ }}"
    );
    assert_rejects_with_id_la(
        &source,
        radix_diagnostics::DiagnosticId::CallMarkerOnReadOnly,
    );
    let source = format!(
        "{DEFS}functio apply((lista<signatus>) → vacuum f, lista<signatus> xs) → vacuum {{\n    f(de xs)\n}}\nincipit {{ }}"
    );
    let _ = analyze_ok_la(&source);
}

#[test]
fn function_typed_field_calls_use_the_function_type_modes() {
    let src = |call: &str| {
        format!(
            "{DEFS}genus Hook {{\n    varia (varia lista<signatus>) → vacuum act\n}}\nincipit {{\n    varia lista<signatus> a ← [1]\n    varia Hook h ← Hook {{ act = bump }}\n    {call}\n}}"
        )
    };
    let _ = analyze_ok_la(&src("h.act(varia a)"));
    assert_rejects_with_id_la(
        &src("h.act(a)"),
        radix_diagnostics::DiagnosticId::CallMarkerMissing,
    );
}

fn analyze_en(source: &str) -> crate::test_support::AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    crate::test_support::analyze_source_with_config(source, config)
}

fn diagnostic_ids_en(call: &str) -> Vec<DiagnosticId> {
    let source = format!(
        "fn bump(mut list<signed> xs) → void {{ xs[0] ← 9 }}\n\
fn eat(own list<signed> xs) → void {{ print xs[0] }}\n\
fn dup(copy list<signed> xs) → void {{ print xs[0] }}\n\
fn peek(list<signed> xs) → void {{ print xs[0] }}\n\
main {{\n    mut list<signed> a ← [1, 2]\n    {call}\n}}\n"
    );
    analyze_en(&source)
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .filter_map(|d| d.diagnostic_id)
        .collect()
}

#[test]
fn english_spellings_ref_mut_own_copy() {
    for ok in [
        "bump(mut a)",
        "eat(own a)",
        "dup(copy a)",
        "peek(a)",
        "peek(ref a)",
    ] {
        assert!(
            diagnostic_ids_en(ok).is_empty(),
            "{ok}: {:?}",
            diagnostic_ids_en(ok)
        );
    }
    assert_eq!(
        diagnostic_ids_en("bump(a)"),
        [DiagnosticId::CallMarkerMissing]
    );
    assert_eq!(
        diagnostic_ids_en("eat(copy a)"),
        [DiagnosticId::CallMarkerMismatch]
    );
    assert_eq!(
        diagnostic_ids_en("peek(mut a)"),
        [DiagnosticId::CallMarkerOnReadOnly]
    );
}
