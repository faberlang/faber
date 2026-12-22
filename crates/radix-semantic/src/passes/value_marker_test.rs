//! Value-side `copy`/`own` markers (operator ruling 2026-10-08): the marked
//! initializer has the effect the binding-side spelling has on the declaration.

use crate::test_support::{analyze_ok_la, assert_rejects_with_id_la, entry_local_tys};
use crate::{SemanticMutability, Type};
use radix_diagnostics::DiagnosticId;

#[test]
fn value_marker_copy_types_the_binding_as_a_copy_value() {
    let result = analyze_ok_la(
        r"
incipit {
    sit lista<signatus> a ← [1, 2, 3]
    sit lista<signatus> b ← copy a
    nota a
    nota b
}
",
    );
    let tys = entry_local_tys(&result);
    assert!(matches!(
        result.types.get(tys[1]),
        Type::Ref(SemanticMutability::Copy, _)
    ));
}

#[test]
fn value_marker_own_types_the_binding_as_an_owned_value() {
    let result = analyze_ok_la(
        r"
incipit {
    sit lista<signatus> a ← own [1, 2, 3]
    sit lista<signatus> b ← own a
    nota b
}
",
    );
    let tys = entry_local_tys(&result);
    assert!(matches!(
        result.types.get(tys[0]),
        Type::Ref(SemanticMutability::Own, _)
    ));
    assert!(matches!(
        result.types.get(tys[1]),
        Type::Ref(SemanticMutability::Own, _)
    ));
}

#[test]
fn value_marker_copy_assignment_checks() {
    let _ = analyze_ok_la(
        r"
incipit {
    sit lista<signatus> c ← [1, 2, 3]
    varia lista<signatus> b ← [4]
    b ← copy c
    nota b
}
",
    );
}

#[test]
fn value_marker_copy_on_a_scalar_is_rejected() {
    assert_rejects_with_id_la(
        "incipit { sit signatus x ← 5\n sit signatus y ← copy x }",
        DiagnosticId::ScalarAccessMarker,
    );
    assert_rejects_with_id_la(
        "incipit { sit signatus x ← 5\n varia signatus y ← 1\n y ← copy x }",
        DiagnosticId::ScalarAccessMarker,
    );
}
