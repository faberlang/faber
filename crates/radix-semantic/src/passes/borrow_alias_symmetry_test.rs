//! A `var mut` local holds a live mutable borrow of the storage it is bound
//! from. Alias rows are recorded one direction (`holder ← root`), so two
//! aliases of one storage must conflict whichever alias the check starts
//! from: `x ← b` then `y ← a` (with `b ← a`) is the same overlap as the
//! mirrored order, and a read or write through either name sees the live
//! borrow. Sequential mut locals whose earlier borrow died at its last use
//! stay legal.

use crate::SemanticErrorKind;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;

/// The fixtures are written in the English surface.
fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn errors(source: &str) -> Vec<(SemanticErrorKind, Option<DiagnosticId>)> {
    analyze_en(source)
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| (d.kind.clone(), d.diagnostic_id))
        .collect()
}

fn assert_rejects(source: &str, expected: DiagnosticId) {
    let found = errors(source);
    assert!(
        found.iter().any(|(kind, id)| {
            *kind == SemanticErrorKind::MutableBorrowConflict && *id == Some(expected)
        }),
        "expected {expected:?}, got: {found:?}"
    );
}

// =============================================================================
// Two mut locals over one storage: the overlap is seen in both orders
// =============================================================================

#[test]
fn deep_mut_local_then_shallow_mut_local_is_rejected() {
    assert_rejects(
        r"main {
    mut list<signed> a ← [1, 2, 3]
    mut list<signed> b ← a
    mut mut list<signed> x ← b
    mut mut list<signed> y ← a
    print x.length()
    print y.length()
}",
        DiagnosticId::MutableBorrowConflict,
    );
}

#[test]
fn shallow_mut_local_then_deep_mut_local_is_rejected() {
    assert_rejects(
        r"main {
    mut list<signed> a ← [1, 2, 3]
    mut list<signed> b ← a
    mut mut list<signed> y ← a
    mut mut list<signed> x ← b
    print x.length()
    print y.length()
}",
        DiagnosticId::MutableBorrowConflict,
    );
}

// =============================================================================
// A read or write through either alias sees the live mut borrow
// =============================================================================

#[test]
fn read_of_the_source_while_a_deep_alias_is_mutably_borrowed_is_rejected() {
    assert_rejects(
        r"main {
    mut list<signed> a ← [1, 2, 3]
    mut list<signed> b ← a
    mut mut list<signed> x ← b
    print a.length()
    print x.length()
}",
        DiagnosticId::UseWhileMutablyBorrowed,
    );
}

#[test]
fn read_of_a_deep_alias_while_the_source_is_mutably_borrowed_is_rejected() {
    assert_rejects(
        r"main {
    mut list<signed> a ← [1, 2, 3]
    mut list<signed> b ← a
    mut mut list<signed> x ← a
    print b.length()
    print x.length()
}",
        DiagnosticId::UseWhileMutablyBorrowed,
    );
}

#[test]
fn write_to_the_source_while_a_deep_alias_is_mutably_borrowed_is_rejected() {
    assert_rejects(
        r"main {
    mut list<signed> a ← [1, 2, 3]
    mut list<signed> b ← a
    mut mut list<signed> x ← b
    a.append(4)
    print x.length()
}",
        DiagnosticId::WriteWhileBorrowed,
    );
}

// =============================================================================
// Legal: the mut local's own use, and a borrow that died at its last use
// =============================================================================

// =============================================================================
// A shared view borrow on an alias is not an alias conflict
// =============================================================================
