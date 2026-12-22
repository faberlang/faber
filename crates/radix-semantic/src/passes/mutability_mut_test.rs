//! MU-4 `mut` exclusive-borrow pins.
//!
//! Mutable-borrow-conflict family as mode-scoped language rules, plus the
//! OQ-3 default (`mut` locals parse; a WARN discourages). Unmarked code stays
//! on the MU-1 baseline tests.

use crate::PassConfig;
use crate::test_support::{
    analyze_ok_la, analyze_source_la, analyze_source_with_config_la, assert_rejects_with_id_la,
};
use radix_diagnostics::DiagnosticId;

fn assert_language_rejects(source: &str, expected: DiagnosticId) {
    let result = analyze_source_with_config_la(source, PassConfig::base());
    assert!(
        !result.is_ok(),
        "language analysis expected {expected:?}, got: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|err| err.is_error() && err.diagnostic_id == Some(expected)),
        "language analysis expected {expected:?}, got: {:?}",
        result.diagnostics
    );
}

fn assert_language_accepts(source: &str) {
    let result = analyze_source_with_config_la(source, PassConfig::base());
    assert!(
        result.is_ok(),
        "language analysis expected acceptance, got: {:?}",
        result.diagnostics
    );
}

fn assert_has_diagnostic(source: &str, expected: DiagnosticId) {
    let result = analyze_source_la(source);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|err| err.diagnostic_id == Some(expected)),
        "expected {expected:?}, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn mut_local_parses_with_discouraged_warning() {
    let result = analyze_ok_la(
        r"
incipit {
    varia in lista<signatus> xs ← [1, 2, 3]
    nota xs.longitudo()
}
",
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|err| !err.is_error() && err.diagnostic_id == Some(DiagnosticId::MutLocal)),
        "OQ-3: mut locals warn, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn mut_param_does_not_warn_as_a_local() {
    let result = analyze_ok_la(
        r"
functio poke(varia lista<signatus> xs) → vacuum {
    xs.appende(4)
}
incipit {
    varia lista<signatus> a ← [1, 2, 3]
    poke(varia a)
}
",
    );
    assert!(
        result
            .diagnostics
            .iter()
            .all(|err| err.diagnostic_id != Some(DiagnosticId::MutLocal)),
        "mut parameters are not discouraged locals, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn mut_local_then_use_source_is_sem052() {
    assert_rejects_with_id_la(
        r"
incipit {
    varia lista<signatus> a ← [1, 2, 3]
    varia in lista<signatus> b ← a
    nota a.longitudo()
    nota b.longitudo()
}
",
        DiagnosticId::UseWhileMutablyBorrowed,
    );
    assert_language_rejects(
        r"
incipit {
    varia lista<signatus> a ← [1, 2, 3]
    varia in lista<signatus> b ← a
    nota a.longitudo()
    nota b.longitudo()
}
",
        DiagnosticId::UseWhileMutablyBorrowed,
    );
}

#[test]
fn two_mut_locals_from_one_source_conflict() {
    assert_rejects_with_id_la(
        r"
incipit {
    varia lista<signatus> a ← [1, 2, 3]
    varia in lista<signatus> b ← a
    varia in lista<signatus> c ← a
    nota b.longitudo()
    nota c.longitudo()
}
",
        DiagnosticId::MutableBorrowConflict,
    );
    assert_language_rejects(
        r"
incipit {
    varia lista<signatus> a ← [1, 2, 3]
    varia in lista<signatus> b ← a
    varia in lista<signatus> c ← a
    nota b.longitudo()
    nota c.longitudo()
}
",
        DiagnosticId::MutableBorrowConflict,
    );
}

#[test]
fn overlapping_mut_args_conflict() {
    assert_rejects_with_id_la(
        r"
functio swap(varia lista<signatus> a, varia lista<signatus> b) → vacuum {
    a.appende(1)
    b.appende(2)
}
incipit {
    varia lista<signatus> xs ← [1, 2, 3]
    swap(varia xs, varia xs)
}
",
        DiagnosticId::MutableBorrowConflict,
    );
    assert_language_rejects(
        r"
functio swap(varia lista<signatus> a, varia lista<signatus> b) → vacuum {
    a.appende(1)
    b.appende(2)
}
incipit {
    varia lista<signatus> xs ← [1, 2, 3]
    swap(varia xs, varia xs)
}
",
        DiagnosticId::MutableBorrowConflict,
    );
}

#[test]
fn sequential_mut_param_use_stays_legal() {
    let _ = analyze_ok_la(
        r"
functio poke(varia lista<signatus> xs) → vacuum {
    xs.appende(4)
}
incipit {
    varia lista<signatus> a ← [1, 2, 3]
    poke(varia a)
    nota a.longitudo()
}
",
    );
}

#[test]
fn unmarked_alias_is_not_an_exclusive_borrow() {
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

#[test]
fn mut_local_warning_is_warn019() {
    assert_has_diagnostic(
        r"
incipit {
    varia in lista<signatus> xs ← [1, 2, 3]
    nota xs.longitudo()
}
",
        DiagnosticId::MutLocal,
    );
    let result = analyze_source_la(
        r"
incipit {
    varia in lista<signatus> xs ← [1, 2, 3]
    nota xs.longitudo()
}
",
    );
    let warning = result
        .diagnostics
        .iter()
        .find(|err| err.diagnostic_id == Some(DiagnosticId::MutLocal))
        .expect("mut_local warning");
    assert_eq!(crate::semantic_spec(warning.kind).code, "WARN019");
}

const MUT_SCALAR_SWAP: &str = r"
functio swap(varia signatus a, varia signatus b) → vacuum {
    sit signatus held ← a
    a ← b
    b ← held
}
incipit {
    varia signatus x ← 1
    varia signatus y ← 2
    swap(varia x, varia y)
    nota x
    nota y
}
";

#[test]
fn scalar_assignment_between_mut_params_retains_no_borrow() {
    let _ = analyze_ok_la(MUT_SCALAR_SWAP);
    assert_language_accepts(MUT_SCALAR_SWAP);
    let source = r"
functio copy_then_set(varia signatus a, varia signatus b) → vacuum {
    a ← b
    b ← 9
}
incipit {
    varia signatus x ← 1
    varia signatus y ← 2
    copy_then_set(varia x, varia y)
}
";
    let _ = analyze_ok_la(source);
    assert_language_accepts(source);
}

#[test]
fn three_mut_scalar_param_rotation_retains_no_borrow() {
    let source = r"
functio rotate(varia signatus a, varia signatus b, varia signatus c) → vacuum {
    sit signatus held ← a
    a ← b
    b ← c
    c ← held
}
incipit {
    varia signatus x ← 1
    varia signatus y ← 2
    varia signatus z ← 3
    rotate(varia x, varia y, varia z)
}
";
    let _ = analyze_ok_la(source);
    assert_language_accepts(source);
}

#[test]
fn passing_one_scalar_variable_to_two_mut_params_still_conflicts() {
    let source = r"
functio swap(varia signatus a, varia signatus b) → vacuum {
    sit signatus held ← a
    a ← b
    b ← held
}
incipit {
    varia signatus x ← 1
    swap(varia x, varia x)
}
";
    assert_rejects_with_id_la(source, DiagnosticId::MutableBorrowConflict);
    assert_language_rejects(source, DiagnosticId::MutableBorrowConflict);
}

#[test]
fn borrow_conflict_names_the_place_whose_borrow_is_live() {
    let result = analyze_source_la(
        r"
functio swap(varia signatus a, varia signatus b) → vacuum {
    a ← b
}
incipit {
    varia signatus x ← 1
    swap(varia x, varia x)
}
",
    );
    assert!(
        result.diagnostics.iter().any(|err| {
            err.diagnostic_id == Some(DiagnosticId::MutableBorrowConflict)
                && err
                    .args
                    .iter()
                    .any(|arg| arg.name == "name" && arg.value == "x")
        }),
        "expected the conflict to name `x`, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn exact_width_cell_passed_to_mut_param_is_accepted() {
    let _ = analyze_ok_la(
        r"
functio setit(varia u8 x) → vacuum {
    x ← 200
}
incipit {
    varia u8 small ← 7
    setit(varia small)
    nota small
}
",
    );
    let _ = analyze_ok_la(
        r"
functio setit(varia signatus x) → vacuum {
    x ← 300
}
incipit {
    varia signatus big ← 7
    setit(varia big)
    nota big
}
",
    );
}
