//! `const` is deep (prior work, rule 2): a plain `mut T y ← x` that shares
//! a `const` container into a writable name is SEM065
//! `const_shared_into_var`; `← copy x`, `← own x`, scalars and `var` sources
//! stay legal.
//!
//! Fixtures use latin spellings because the radix unit-test harness compiles
//! bare source without the en-locale lex pack.

use crate::SemanticErrorKind;
use crate::test_support;

const ISSUE: &str = "const_shared_into_var";
const MUTATING_RECEIVER_ISSUE: &str = "imperativus_operator_method_requires_varia_receiver";

#[test]
fn const_list_shared_into_var_is_rejected() {
    let source = "incipit {\n    sit lista<signatus> xs ← [1]\n    varia lista<signatus> ys ← xs\n    ys.appende(2)\n    nota xs\n}";
    let result = test_support::analyze_source_la(source);
    assert!(
        result.diagnostics.iter().any(|err| err.is_error()
            && matches!(err.kind, SemanticErrorKind::ConstSharedIntoVar)
            && (err).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ConstSharedIntoVar)),
        "expected SEM065 {ISSUE}, got {:?}",
        result.diagnostics
    );
}

#[test]
fn module_constant_list_shared_into_var_is_rejected() {
    let source = "fixum lista<signatus> XS = [1, 2]\nincipit {\n    varia lista<signatus> ys ← XS\n    ys.appende(3)\n    nota XS\n}";
    let result = test_support::analyze_source_la(source);
    assert!(
        result.diagnostics.iter().any(|err| err.is_error()
            && matches!(err.kind, SemanticErrorKind::ConstSharedIntoVar)
            && (err).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ConstSharedIntoVar)),
        "expected SEM065 {ISSUE}, got {:?}",
        result.diagnostics
    );
}

#[test]
fn const_record_shared_into_var_is_rejected() {
    let source = "genus Custos {\n    varia lista<signatus> res\n}\nincipit {\n    sit Custos c ← Custos { res = [1, 2] }\n    varia Custos d ← c\n    nota d\n}";
    let result = test_support::analyze_source_la(source);
    assert!(
        result.diagnostics.iter().any(|err| err.is_error()
            && matches!(err.kind, SemanticErrorKind::ConstSharedIntoVar)
            && (err).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ConstSharedIntoVar)),
        "expected SEM065 {ISSUE}, got {:?}",
        result.diagnostics
    );
}

#[test]
fn const_record_field_shared_into_var_is_rejected() {
    let source = "genus Custos {\n    varia lista<signatus> res\n}\nincipit {\n    sit Custos c ← Custos { res = [1, 2] }\n    varia lista<signatus> ys ← c.res\n    ys.appende(3)\n    nota c\n}";
    let result = test_support::analyze_source_la(source);
    assert!(
        result.diagnostics.iter().any(|err| err.is_error()
            && matches!(err.kind, SemanticErrorKind::ConstSharedIntoVar)
            && (err).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ConstSharedIntoVar)),
        "expected SEM065 {ISSUE}, got {:?}",
        result.diagnostics
    );
}

#[test]
fn module_constant_record_field_shared_into_var_is_rejected() {
    let source = "genus Custos {\n    varia lista<signatus> res\n}\nfixum Custos C = Custos { res = [1, 2] }\nincipit {\n    varia lista<signatus> ys ← C.res\n    ys.appende(3)\n    nota C\n}";
    let result = test_support::analyze_source_la(source);
    assert!(
        result.diagnostics.iter().any(|err| err.is_error()
            && matches!(err.kind, SemanticErrorKind::ConstSharedIntoVar)
            && (err).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ConstSharedIntoVar)),
        "expected SEM065 {ISSUE}, got {:?}",
        result.diagnostics
    );
}

#[test]
fn call_result_of_const_list_shared_into_var_is_rejected() {
    let source = "functio pick(de lista<signatus> xs) → de lista<signatus> {\n    redde xs\n}\nincipit {\n    sit lista<signatus> xs ← [1, 2]\n    varia lista<signatus> ys ← pick(xs)\n    ys.appende(3)\n    nota ys\n}";
    let result = test_support::analyze_source_la(source);
    assert!(
        result.diagnostics.iter().any(|err| err.is_error()
            && matches!(err.kind, SemanticErrorKind::ConstSharedIntoVar)
            && (err).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ConstSharedIntoVar)),
        "expected SEM065 {ISSUE}, got {:?}",
        result.diagnostics
    );
}

#[test]
fn const_nested_list_element_shared_into_var_is_rejected() {
    let source = "incipit {\n    sit lista<lista<signatus>> xs ← [[1], [2]]\n    itera ex xs sit r {\n        varia lista<signatus> ys ← r\n        ys.appende(3)\n        nota ys\n    }\n}";
    let result = test_support::analyze_source_la(source);
    assert!(
        result.diagnostics.iter().any(|err| err.is_error()
            && matches!(err.kind, SemanticErrorKind::ConstSharedIntoVar)
            && (err).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ConstSharedIntoVar)),
        "expected SEM065 {ISSUE}, got {:?}",
        result.diagnostics
    );
}

#[test]
fn window_from_const_source_value_elements_passes() {
    let source = "incipit {\n    sit lista<signatus> xs ← [1, 2, 3]\n    varia lista<signatus> ys ← xs[0‥2]\n    ys.appende(4)\n    nota ys\n}";
    let result = test_support::analyze_source_la(source);
    assert!(
        !has_const_shared_into_var(&result),
        "a value-element window owns its slots, got {:?}",
        result.diagnostics
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::error::SemanticError::is_error),
        "expected the window bind to be accepted, got {:?}",
        result.diagnostics
    );
}

#[test]
fn window_from_const_source_reference_elements_keeps_sem065() {
    let source = "genus Punctum {\n    varia signatus x\n}\nincipit {\n    sit lista<Punctum> xs ← [Punctum { x = 1 }, Punctum { x = 2 }]\n    varia lista<Punctum> ys ← xs[0‥2]\n    nota ys\n}";
    let result = test_support::analyze_source_la(source);
    assert!(
        has_const_shared_into_var(&result),
        "expected SEM065 {ISSUE}, got {:?}",
        result.diagnostics
    );
}

#[test]
fn window_of_nested_list_elements_keeps_sem065() {
    let source = "incipit {\n    sit lista<lista<signatus>> xs ← [[1], [2]]\n    varia lista<lista<signatus>> ys ← xs[0‥1]\n    nota ys\n}";
    let result = test_support::analyze_source_la(source);
    assert!(
        has_const_shared_into_var(&result),
        "expected SEM065 {ISSUE}, got {:?}",
        result.diagnostics
    );
}

#[test]
fn reference_param_record_shared_into_var_is_accepted() {
    let source = "genus Punctum {\n    varia signatus x\n}\nfunctio prend(de Punctum q) → vacuum {\n    varia Punctum b ← q\n    nota b.x\n}\nincipit { }";
    test_support::assert_accepts_la(source);
}

#[test]
fn reference_param_list_shared_into_var_is_accepted() {
    let source = "functio prend(de lista<signatus> xs) → signatus {\n    varia lista<signatus> ys ← xs\n    redde ys.longitudo()\n}\nincipit { }";
    test_support::assert_accepts_la(source);
}

#[test]
fn unmarked_param_record_shared_into_var_is_accepted() {
    let source = "genus Punctum {\n    varia signatus x\n}\nfunctio prend(Punctum q) → vacuum {\n    varia Punctum b ← q\n    nota b.x\n}\nincipit { }";
    test_support::assert_accepts_la(source);
}

#[test]
fn parameter_source_is_accepted() {
    let source = "functio prend(de lista<signatus> xs) → signatus {\n    varia lista<signatus> ys ← xs\n    redde ys.longitudo()\n}\nincipit { }";
    test_support::assert_accepts_la(source);
}

#[test]
fn immutable_await_binding_is_a_deep_const_source() {
    let source = "functio fetch() fiet → lista<signatus> {\n    redde [1]\n}\nfunctio caller() fiet → vacuum {\n    sit lista<signatus> xs ↢ fetch()\n    varia lista<signatus> ys ← xs\n}\nincipit { }";
    let result = test_support::analyze_source_la(source);
    assert!(
        result.diagnostics.iter().any(|err| err.is_error()
            && matches!(err.kind, SemanticErrorKind::ConstSharedIntoVar)
            && (err).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ConstSharedIntoVar)),
        "expected SEM065 {ISSUE}, got {:?}",
        result.diagnostics
    );
}

#[test]
fn const_local_source_arg_is_constant() {
    let source = "incipit {\n    sit lista<signatus> xs ← [1]\n    varia lista<signatus> ys ← xs\n    ys.appende(2)\n    nota xs\n}";
    let result = test_support::analyze_source_la(source);
    let err = result
        .diagnostics
        .iter()
        .find(|err| {
            matches!(err.kind, SemanticErrorKind::ConstSharedIntoVar)
                && (err).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ConstSharedIntoVar)
        })
        .unwrap_or_else(|| panic!("expected SEM065 {ISSUE}, got {:?}", result.diagnostics));
    assert_eq!(
        err.args
            .iter()
            .find(|arg| arg.name == "source")
            .map(|arg| arg.value.as_str()),
        Some("constant"),
        "expected source=constant, got {:?}",
        err.args
    );
}

#[test]
fn iteration_binder_source_over_parameter_is_constant() {
    let source = "functio f(lista<lista<signatus>> xss) → signatus {\n    itera ex xss sit r {\n        varia lista<signatus> y ← r\n        y.appende(1)\n    }\n    redde 0\n}\nincipit { }";
    let result = test_support::analyze_source_la(source);
    let found = result
        .diagnostics
        .iter()
        .find(|err| {
            matches!(err.kind, SemanticErrorKind::ConstSharedIntoVar)
                && (err).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ConstSharedIntoVar)
        })
        .unwrap_or_else(|| panic!("expected SEM065 {ISSUE}, got {:?}", result.diagnostics));
    let source_arg = found
        .args
        .iter()
        .find(|arg| arg.name == "source")
        .unwrap_or_else(|| panic!("expected source arg, got {:?}", found.args));
    assert_eq!(
        source_arg.value, "constant",
        "itera binder is a constant source: {:?}",
        found.args
    );
}

#[test]
fn iteration_binder_source_over_const_local_is_constant() {
    let source = "incipit {\n    sit lista<lista<signatus>> xs ← [[1], [2]]\n    itera ex xs sit r {\n        varia lista<signatus> y ← r\n        y.appende(1)\n    }\n}";
    let result = test_support::analyze_source_la(source);
    let found = result
        .diagnostics
        .iter()
        .find(|err| {
            matches!(err.kind, SemanticErrorKind::ConstSharedIntoVar)
                && (err).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ConstSharedIntoVar)
        })
        .unwrap_or_else(|| panic!("expected SEM065 {ISSUE}, got {:?}", result.diagnostics));
    let source_arg = found
        .args
        .iter()
        .find(|arg| arg.name == "source")
        .unwrap_or_else(|| panic!("expected source arg, got {:?}", found.args));
    assert_eq!(
        source_arg.value, "constant",
        "itera binder over a const local is a constant source: {:?}",
        found.args
    );
}

/// Reassigning a `varia` local from an unmarked read-only parameter is not
/// guarded by SEM065: `check_local` runs `reject_read_only_share_into_var`
/// only at a declaration, and the assignment installs `ys` as an alias of the
/// read-only parameter. The shared alias is caught one step later, when a
/// write goes through it (`ys.appende(1)` here): SEM020 `ImmutableAssignment`
/// with the mutating-receiver issue. SEM065 is not the guard for reassignment,
/// so no second diagnostic is emitted at `ys ← xs`.
#[test]
fn reassign_from_parameter_is_rejected() {
    let source = "functio f(lista<signatus> xs) → signatus {\n    varia lista<signatus> ys ← []\n    ys ← xs\n    ys.appende(1)\n    redde ys.longitudo()\n}\nincipit { }";
    let result = test_support::analyze_source_la(source);
    assert!(
        result.diagnostics.iter().any(|err| err.is_error()
            && matches!(err.kind, SemanticErrorKind::ImmutableAssignment)
            && (err).diagnostic_id
                == Some(
                    radix_diagnostics::DiagnosticId::ImperativusOperatorMethodRequiresMutReceiver
                )),
        "expected SEM020 {MUTATING_RECEIVER_ISSUE}, got {:?}",
        result.diagnostics
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|err| matches!(err.kind, SemanticErrorKind::ConstSharedIntoVar)),
        "SEM065 is not the guard for reassignment, got {:?}",
        result.diagnostics
    );
}

// ── Wrapped sources (7b471d14-7): a wrapper around the initializer must not
// hide a constant root. `place_roots` walks every branch that can supply the
// value: both `Si` branch tails (the `c ✓ a ✗ b` conditional expression), both
// `vel` coalesce operands, the inner of a `∷` ascription, and a block tail.
//
// Parentheses lower through `ExprKind::Paren` to the inner expression, so
// `(xs)` is the plain `Path(xs)` node by the time typecheck sees it and is
// already covered by `place_root`; the test below pins that erasure.
//
// A bare source `Block` cannot be written in initializer position in the
// current surface (braces are JSON literals), so the `Block` arm is exercised
// through the conditional branch tails, which lower to blocks.

#[test]
fn wrapped_source_into_var_parenthesized_parameter_is_accepted() {
    test_support::assert_accepts_la(
        "functio f(lista<signatus> xs) → signatus {\n    varia lista<signatus> ys ← (xs)\n    redde ys.longitudo()\n}\nincipit { }",
    );
}

#[test]
fn wrapped_source_into_var_coalesce_parameter_is_accepted() {
    test_support::assert_accepts_la(
        "functio f(lista<signatus> xs) → signatus {\n    varia lista<signatus> ∪ nihil maybe ← nulla\n    varia lista<signatus> ys ← maybe vel xs\n    redde ys.longitudo()\n}\nincipit { }",
    );
}

#[test]
fn wrapped_source_into_var_ascription_parameter_is_accepted() {
    test_support::assert_accepts_la(
        "functio f(lista<signatus> xs) → signatus {\n    varia lista<signatus> ys ← xs ∷ lista<signatus>\n    redde ys.longitudo()\n}\nincipit { }",
    );
}

#[test]
fn wrapped_source_into_var_conditional_parameter_is_accepted() {
    test_support::assert_accepts_la(
        "functio f(lista<signatus> xs) → signatus {\n    sit bivalens c ← verum\n    varia lista<signatus> ys ← c ✓ xs ✗ [2]\n    redde ys.longitudo()\n}\nincipit { }",
    );
}

// ── Aggregates holding containers (7b471d14-8): a tuple or union that holds a
// container shares that container's state, so a plain `mut T y ← x` from an
// unmarked parameter remains read-only but may be bound to a writable name.
// A scalar-only aggregate still copies by value.

#[test]
fn shareable_payload_tuple_with_list_into_var_is_accepted() {
    test_support::assert_accepts_la(
        "functio prend(de iuncta<lista<signatus>, signatus> p) → signatus {\n    varia iuncta<lista<signatus>, signatus> q ← p\n    redde 0\n}\nincipit { }",
    );
}

#[test]
fn shareable_payload_union_with_list_into_var_is_accepted() {
    test_support::assert_accepts_la(
        "functio prend(lista<signatus> ∪ signatus p) → signatus {\n    varia lista<signatus> ∪ signatus q ← p\n    redde 0\n}\nincipit { }",
    );
}

// ── Method-call sources (7b471d14-9): a promoted collection method whose
// registry row is the `Values` view (`tabula.valores`) yields an array over
// the receiver's own values, so a binder over it aliases the receiver exactly
// like a binder over a place rooted in the receiver. A scalar-yielding method
// (`claves`), a scalar element, and a receiver that is not a read-only place
// all stay accepted.

fn assert_method_source_into_var_rejected(source: &str) {
    let result = test_support::analyze_source_la(source);
    assert!(
        result.diagnostics.iter().any(|err| err.is_error()
            && matches!(err.kind, SemanticErrorKind::ConstSharedIntoVar)
            && (err).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ConstSharedIntoVar)),
        "expected SEM065 {ISSUE}, got {:?}",
        result.diagnostics
    );
}

#[test]
fn iteration_method_source_binder_values_over_parameter_is_rejected() {
    assert_method_source_into_var_rejected(
        "functio f(tabula<textus, lista<signatus>> p) → signatus {\n    itera ex p.valores() sit r {\n        varia lista<signatus> y ← r\n        y.appende(1)\n    }\n    redde 0\n}\nincipit { }",
    );
}

#[test]
fn iteration_method_source_binder_values_over_const_local_is_rejected() {
    assert_method_source_into_var_rejected(
        "incipit {\n    sit tabula<textus, lista<signatus>> p ← vacua\n    itera ex p.valores() sit r {\n        varia lista<signatus> y ← r\n        y.appende(1)\n    }\n}",
    );
}

/// 7b471d14-9 follow-up: `is_receiver_values_view` is pack-first exactly like
/// `check_intrinsic_method_call`. Under a non-`la` pack the canonical Latin
/// spelling is not a legal method, so it must not count as the Values view;
/// only the active pack's surface spelling does.
fn analyze_en(source: &str) -> test_support::AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    test_support::analyze_source_with_config(source, config)
}

fn has_const_shared_into_var(result: &test_support::AnalyzedFixture) -> bool {
    result.diagnostics.iter().any(|err| {
        err.is_error()
            && matches!(err.kind, SemanticErrorKind::ConstSharedIntoVar)
            && (err).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ConstSharedIntoVar)
    })
}

#[test]
fn values_view_detection_is_pack_first() {
    let en_values = "fn f(map<string, list<signed>> p) → signed {\n    for from p.values() let r {\n        mut list<signed> y ← r\n        y.append(1)\n    }\n    return 0\n}\nmain { }";
    let en_valores = "fn f(map<string, list<signed>> p) → signed {\n    for from p.valores() let r {\n        mut list<signed> y ← r\n        y.append(1)\n    }\n    return 0\n}\nmain { }";

    assert!(
        has_const_shared_into_var(&analyze_en(en_values)),
        "the en surface `values` is the Values view, so a binder over it must stay SEM065 {ISSUE}"
    );
    assert!(
        !has_const_shared_into_var(&analyze_en(en_valores)),
        "canonical Latin `valores` is not a method under the en pack, so it must not count as the Values view"
    );
}

#[test]
fn iteration_map_values_alias_still_rejected_with_user_method_present() {
    let source = "genus Cista {\n    varia lista<signatus> res\n    functio valores() → lista<lista<signatus>> {\n        redde [[1]]\n    }\n}\nfunctio f(tabula<textus, lista<signatus>> m) → signatus {\n    itera ex m.valores() sit r {\n        varia lista<signatus> y ← r\n        y.appende(1)\n    }\n    redde 0\n}\nincipit { }";
    let result = test_support::analyze_source_la(source);
    assert!(
        has_const_shared_into_var(&result),
        "expected SEM065 {ISSUE}, got {:?}",
        result.diagnostics
    );
}

// ── `→ de T` call results beyond one free function with one `de` parameter
// (7b471d14-10): a method call's `de` result hands back the receiver's state,
// and a free function with several `de` parameters of the returned payload
// type may hand back any of them. Every candidate root the callee exposes is
// a possible source, so any constant candidate makes the bind SEM065.
// A plain `→ T` result stays a fresh value.

#[test]
fn reference_result_alias_method_call_receiver_over_parameter_is_accepted() {
    let source = "genus Custos {\n    varia lista<signatus> res\n    functio sume() → de lista<signatus> {\n        redde ego.res\n    }\n}\nfunctio f(Custos p) → signatus {\n    varia lista<signatus> y ← p.sume()\n    redde y.longitudo()\n}\nincipit { }";
    test_support::assert_accepts_la(source);
}

#[test]
fn reference_result_alias_free_function_two_reference_params_over_parameter_is_rejected() {
    let source = "functio pick(de lista<signatus> a, de lista<signatus> b) → de lista<signatus> {\n    redde a\n}\nfunctio f(lista<signatus> xs) → signatus {\n    sit lista<signatus> clean ← [1, 2]\n    varia lista<signatus> y ← pick(xs, clean)\n    redde y.longitudo()\n}\nincipit { }";
    let result = test_support::analyze_source_la(source);
    assert!(
        result.diagnostics.iter().any(|err| err.is_error()
            && matches!(err.kind, SemanticErrorKind::ConstSharedIntoVar)
            && (err).diagnostic_id == Some(radix_diagnostics::DiagnosticId::ConstSharedIntoVar)),
        "expected SEM065 {ISSUE}, got {:?}",
        result.diagnostics
    );
}

#[test]
fn reference_result_alias_method_call_over_fresh_receiver_is_accepted() {
    test_support::assert_accepts_la(
        "genus Custos {\n    varia lista<signatus> res\n    functio sume() → de lista<signatus> {\n        redde ego.res\n    }\n}\nfunctio f() → signatus {\n    varia Custos p ← Custos { res = [1, 2] }\n    varia lista<signatus> y ← p.sume()\n    redde y.longitudo()\n}\nincipit { }",
    );
}

#[test]
fn parameter_bind_const_and_mutation_regression() {
    for mode in ["", "de "] {
        let source = format!(
            "functio f({mode}lista<signatus> xs) → signatus {{\n    varia lista<signatus> ys ← xs\n    redde ys.longitudo()\n}}\nincipit {{ }}"
        );
        test_support::assert_accepts_la(&source);
        let source = format!(
            "functio f({mode}lista<signatus> xs) → vacuum {{\n    varia lista<signatus> ys ← xs\n    ys.appende(2)\n}}\nincipit {{ }}"
        );
        let result = test_support::analyze_source_la(&source);
        assert!(
            result.diagnostics.iter().any(|d| matches!(
                d.diagnostic_id,
                Some(
                    radix_diagnostics::DiagnosticId::ImperativusOperatorMethodRequiresMutReceiver
                        | radix_diagnostics::DiagnosticId::AssignToFromParameter
                )
            )),
            "{:?}",
            result.diagnostics
        );
        assert!(
            !has_const_shared_into_var(&result),
            "{:?}",
            result.diagnostics
        );
    }
    for source in [
        "incipit { sit lista<signatus> xs ← [1]\n varia lista<signatus> ys ← xs }",
        "incipit { fixum lista<signatus> xs = [1]\n varia lista<signatus> ys ← xs }",
        "fixum lista<signatus> XS = [1]\nincipit { varia lista<signatus> ys ← XS }",
    ] {
        let result = test_support::analyze_source_la(source);
        assert!(
            has_const_shared_into_var(&result),
            "{:?}",
            result.diagnostics
        );
    }
    let result = analyze_en(
        "fn bad<page P>(P a) → words[32] { let P c ← a\n mut P b ← c\n return b[0] }\nmain { }",
    );
    assert!(
        has_const_shared_into_var(&result),
        "{:?}",
        result.diagnostics
    );

    let result = test_support::analyze_source_la(
        "functio f(lista<signatus, [4]> xs) → vacuum { varia lista<signatus, [4]> ys ← xs }\nincipit { }",
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ExplicitValueNeedsMarker)),
        "{:?}",
        result.diagnostics
    );
}
