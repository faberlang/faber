//! Local `praefixum { … }` constants: lowering, captures, type parameters and
//! evaluation order (st1 R6–R9).
//!
//! Contract:
//! - `fixum T x = praefixum { … }` (and the `_` form) is legal as a
//!   block-level constant inside any body; a runtime `←` store stays
//!   SEM064 `praefixum_outside_constant`;
//! - the body stands alone: reading an enclosing parameter or local —
//!   including an earlier compile-time local, or a method's `ego` — is SEM064
//!   `praefixum_captures_local`, a type parameter of the enclosing function or
//!   genus is SEM064 `praefixum_type_parameter`;
//! - module constants and the body's own bindings are free to read;
//! - effects are still forbidden (`praefixum_forbidden`) and a site reached
//!   back through its own readers is SEM007 `constant_cycle`;
//! - ordering: a caller of a function that holds a local site waits for the
//!   site, and a nested site runs before the site that contains it.

use super::comptime::{PraefixumSiteKind, evaluation_order, sites};

use crate::SemanticError;
use crate::test_support::analyze_source_la;
use radix_diagnostics::DiagnosticId;

fn arg<'a>(err: &'a SemanticError, name: &str) -> Option<&'a str> {
    err.args
        .iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.as_str())
}

fn rejection(source: &str, expected: DiagnosticId) -> SemanticError {
    let result = analyze_source_la(source);
    result
        .diagnostics
        .iter()
        .find(|err| err.is_error() && err.diagnostic_id == Some(expected))
        .cloned()
        .unwrap_or_else(|| panic!("expected {expected:?}, got: {:?}", result.diagnostics))
}

#[test]
fn reading_a_parameter_is_a_capture() {
    let err = rejection(
        "functio f(signatus p) → signatus {\n    fixum signatus c = praefixum {\n        redde p\n    }\n    redde c\n}\n",
        DiagnosticId::ComptimeCapturesLocal,
    );
    assert_eq!(arg(&err, "name"), Some("c"));
    assert_eq!(arg(&err, "captured"), Some("p"));
}

#[test]
fn reading_a_runtime_local_is_a_capture() {
    let err = rejection(
        "incipit {\n    varia signatus v ← 4\n    fixum signatus c = praefixum {\n        redde v\n    }\n    nota c\n}\n",
        DiagnosticId::ComptimeCapturesLocal,
    );
    assert_eq!(arg(&err, "captured"), Some("v"));
}

#[test]
fn reading_an_earlier_compile_time_local_is_a_capture() {
    let err = rejection(
        "incipit {\n    fixum signatus a = 3\n    fixum signatus c = praefixum {\n        redde a + 1\n    }\n    nota c\n}\n",
        DiagnosticId::ComptimeCapturesLocal,
    );
    assert_eq!(arg(&err, "captured"), Some("a"));
}

#[test]
fn reading_the_receiver_is_a_capture() {
    let err = rejection(
        "genus Cista {\n    varia signatus n\n    functio ter() → signatus {\n        fixum signatus c = praefixum {\n            redde ego.n\n        }\n        redde c\n    }\n}\n",
        DiagnosticId::ComptimeCapturesLocal,
    );
    assert_eq!(arg(&err, "name"), Some("c"));
    assert_eq!(arg(&err, "captured"), Some("ego"));
}

#[test]
fn a_parameter_is_named_before_the_receiver() {
    let err = rejection(
        "genus Cista {\n    varia signatus n\n    functio ter(signatus p) → signatus {\n        fixum signatus c = praefixum {\n            redde ego.n + p\n        }\n        redde c\n    }\n}\n",
        DiagnosticId::ComptimeCapturesLocal,
    );
    assert_eq!(arg(&err, "captured"), Some("p"));
}

#[test]
fn a_nested_site_may_not_read_the_enclosing_body() {
    let err = rejection(
        "incipit {\n    fixum signatus c = praefixum {\n        fixum signatus a = 3\n        fixum signatus d = praefixum {\n            redde a\n        }\n        redde d\n    }\n    nota c\n}\n",
        DiagnosticId::ComptimeCapturesLocal,
    );
    assert_eq!(arg(&err, "name"), Some("d"));
    assert_eq!(arg(&err, "captured"), Some("a"));
}

#[test]
fn a_type_parameter_of_a_function_is_rejected() {
    let err = rejection(
        "functio g<T>(T x) → signatus {\n    fixum signatus n = praefixum {\n        varia lista<T> ys ← vacua\n        redde 1\n    }\n    redde n\n}\n",
        DiagnosticId::ComptimeTypeParameter,
    );
    assert_eq!(arg(&err, "name"), Some("n"));
    assert_eq!(arg(&err, "param"), Some("T"));
}

#[test]
fn a_generic_record_field_default_may_not_depend_on_its_parameter() {
    let err = rejection(
        "genus Cista<T> {\n    sit lista<T> cellae = praefixum {\n        varia lista<T> r ← vacua\n        redde r\n    }\n}\n",
        DiagnosticId::ComptimeTypeParameter,
    );
    assert_eq!(arg(&err, "name"), Some("cellae"));
    assert_eq!(arg(&err, "param"), Some("T"));
}

#[test]
fn a_local_body_may_not_open_ad() {
    let err = rejection(
        "incipit {\n    fixum textus t = praefixum {\n        sit textus r ← ad 'runtime:echo' (\"salve\") ↦ textus\n        redde r\n    }\n    nota t\n}\n",
        DiagnosticId::ComptimeForbidden,
    );
    assert_eq!(arg(&err, "effect"), Some("ad"));
    assert_eq!(arg(&err, "chain"), Some("t"));
}

#[test]
fn local_sites_follow_the_module_sites_and_nested_run_first() {
    let fixture = analyze_source_la(
        "fixum signatus M = praefixum {\n    redde 1\n}\n\
         functio f() → signatus {\n    fixum signatus a = praefixum {\n        fixum signatus b = praefixum {\n            redde 2\n        }\n        redde b + 1\n    }\n    redde a\n}\n\
         incipit {\n    nota f()\n}\n",
    );
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
    let hir = fixture.result.hir.as_ref().expect("hir");
    let listed: Vec<(&str, PraefixumSiteKind)> = sites(hir)
        .iter()
        .map(|site| (fixture.interner.resolve(site.name), site.kind))
        .collect();
    assert_eq!(
        listed,
        [
            ("M", PraefixumSiteKind::Constant),
            ("b", PraefixumSiteKind::Local),
            ("a", PraefixumSiteKind::Local),
        ]
    );
}

#[test]
fn a_caller_waits_for_the_local_site_inside_its_callee() {
    let fixture = analyze_source_la(
        "fixum signatus SUMMA = praefixum {\n    redde ima()\n}\n\
         functio ima() → signatus {\n    fixum signatus k = praefixum {\n        redde 4\n    }\n    redde k * 2\n}\n\
         incipit {\n    nota SUMMA\n}\n",
    );
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
    let hir = fixture.result.hir.as_ref().expect("hir");
    let order = evaluation_order(hir, &fixture.result.types).expect("no cycle");
    let names: Vec<&str> = order
        .iter()
        .map(|site| fixture.interner.resolve(site.name))
        .collect();
    assert_eq!(names, ["k", "SUMMA"]);
}
