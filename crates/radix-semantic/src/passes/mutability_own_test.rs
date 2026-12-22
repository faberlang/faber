//! MU-3 `own` + move pins.
//!
//! Bind-site transfers, source-dead SEM050, and the D-6 own-bind rejection
//! enumeration. Unmarked code stays on the MU-1 baseline tests.

use crate::SUGGESTION_COPY;
use crate::test_support::{analyze_ok_la, analyze_source_la, assert_rejects_with_id_la};
use radix_diagnostics::DiagnosticId;

fn assert_own_bind_rejects(source: &str, expected: DiagnosticId) {
    let result = analyze_source_la(source);
    assert!(
        !result.is_ok(),
        "expected own-bind rejection {expected:?}, got: {:?}",
        result.diagnostics
    );
    let err = result
        .diagnostics
        .iter()
        .find(|err| err.is_error() && err.diagnostic_id == Some(expected))
        .unwrap_or_else(|| {
            panic!(
                "expected diagnostic {expected:?}, got: {:?}",
                result.diagnostics
            )
        });
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "suggestion" && arg.value == SUGGESTION_COPY),
        "illegal own-bind must suggest `copy`, got: {:?}",
        err.args
    );
}

#[test]
fn own_fresh_literal_is_legal() {
    let _ = analyze_ok_la(
        r"
incipit {
    sit lista<signatus> xs ← own [1, 2, 3]
    nota xs.longitudo()
}
",
    );
}

#[test]
fn own_transfer_without_later_use_is_legal() {
    let _ = analyze_ok_la(
        r"
incipit {
    sit lista<signatus> a ← own [1, 2, 3]
    sit lista<signatus> b ← own a
    nota b.longitudo()
}
",
    );
}

#[test]
fn unmarked_dead_into_own_is_legal() {
    let _ = analyze_ok_la(
        r"
incipit {
    sit lista<signatus> a ← [1, 2, 3]
    sit lista<signatus> b ← own a
    nota b.longitudo()
}
",
    );
}

#[test]
fn unmarked_live_into_own_rejects_with_copy_suggestion() {
    assert_own_bind_rejects(
        r"
incipit {
    sit lista<signatus> a ← [1, 2, 3]
    sit lista<signatus> b ← own a
    nota a.longitudo()
    nota b.longitudo()
}
",
        DiagnosticId::UnmarkedIntoOwn,
    );
}

#[test]
fn ref_into_own_rejects_with_copy_suggestion() {
    assert_own_bind_rejects(
        r"
incipit {
    sit de lista<signatus> a ← [1, 2, 3]
    sit lista<signatus> b ← own a
}
",
        DiagnosticId::RefIntoOwn,
    );
}

#[test]
fn mut_into_own_rejects_with_copy_suggestion() {
    assert_own_bind_rejects(
        r"
incipit {
    varia in lista<signatus> a ← [1, 2, 3]
    sit lista<signatus> b ← own a
}
",
        DiagnosticId::MutIntoOwn,
    );
}

#[test]
fn mut_view_into_own_param_rejects() {
    assert_rejects_with_id_la(
        r"
functio take(own lista<signatus> xs) → vacuum {
    nota xs.longitudo()
}
incipit {
    sit lista<signatus> a ← [1, 2, 3]
    varia in lista<signatus> b ← a
    take(b)
}
",
        DiagnosticId::MutIntoOwn,
    );
}

#[test]
fn field_into_own_rejects_with_copy_suggestion() {
    assert_own_bind_rejects(
        r"
genus Persona {
    varia lista<signatus> amici
}
incipit {
    sit Persona p ← Persona { amici = [1, 2] }
    sit lista<signatus> b ← own p.amici
}
",
        DiagnosticId::FieldIntoOwn,
    );
}

#[test]
fn index_into_own_rejects_with_copy_suggestion() {
    assert_own_bind_rejects(
        r"
incipit {
    sit lista<lista<signatus>> xs ← [[1], [2]]
    sit lista<signatus> b ← own xs[0]
}
",
        DiagnosticId::IndexIntoOwn,
    );
}

#[test]
fn shared_branch_into_own_rejects_with_copy_suggestion() {
    assert_own_bind_rejects(
        r"
incipit {
    sit lista<signatus> a ← [1]
    sit lista<signatus> b ← [2]
    sit lista<signatus> c ← own verum ✓ a ✗ b
}
",
        DiagnosticId::SharedIntoOwn,
    );
}

#[test]
fn copy_source_transfers_like_own() {
    let _ = analyze_ok_la(
        r"
incipit {
    sit lista<signatus> a ← copy [1, 2, 3]
    sit lista<signatus> b ← own a
    nota b.longitudo()
}
",
    );
}

#[test]
fn unmarked_alias_on_bind_stays_legal() {
    let _ = analyze_ok_la(
        r"
incipit {
    varia lista<signatus> a ← [1, 2, 3]
    varia lista<signatus> b ← a
    b.appende(4)
    nota a.longitudo()
}
",
    );
}
