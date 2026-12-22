//! `ref` locals and the re-pointable bare parameter.
//!
//! A `ref` local names a place: the name may be re-pointed, a write through it
//! is one `assign_through_ref` diagnostic, and a scalar type takes no marker
//! (`scalar_access_marker`). A bare parameter is a `ref`: re-pointing the name
//! is legal, a write through it is one `assign_to_de_parameter` diagnostic.
//! Tests assert issue slugs only.

use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;

fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

const CELL: &str = "class Cell {\n    mut signed value\n}\n";

fn error_ids(source: &str) -> Vec<Option<DiagnosticId>> {
    analyze_en(source)
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| d.diagnostic_id)
        .collect()
}

#[test]
fn ref_local_accepts_repointing() {
    let errors = error_ids(&format!(
        "{CELL}fn f(ref Cell a, ref Cell b) → signed {{\n    ref Cell cur ← a\n    cur ← b\n    return cur.value\n}}\nmain {{}}\n"
    ));
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn write_through_a_ref_local_is_one_diagnostic() {
    let errors = error_ids(&format!(
        "{CELL}main {{\n    mut Cell c ← Cell {{ value = 1 }}\n    ref Cell cur ← c\n    cur.value ← 5\n    print c.value\n}}\n"
    ));
    assert_eq!(errors, [Some(DiagnosticId::AssignThroughRef)], "{errors:?}");
}

#[test]
fn bare_parameter_may_be_repointed() {
    let errors = error_ids(&format!(
        "{CELL}fn f(Cell a, Cell b) → signed {{\n    a ← b\n    return a.value\n}}\nmain {{}}\n"
    ));
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn write_through_a_bare_parameter_is_one_diagnostic() {
    let errors = error_ids(&format!(
        "{CELL}fn f(Cell a) → void {{\n    a.value ← 5\n}}\nmain {{}}\n"
    ));
    assert_eq!(
        errors,
        [Some(DiagnosticId::AssignToFromParameter)],
        "{errors:?}"
    );
}

#[test]
fn a_ref_local_that_is_never_repointed_is_not_an_unneeded_mut() {
    let fixture = analyze_en(&format!(
        "{CELL}main {{\n    let Cell c ← Cell {{ value = 1 }}\n    ref Cell cur ← c\n    print cur.value\n}}\n"
    ));
    assert!(
        !fixture
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::WarnUnnecessaryMut013)),
        "{:?}",
        fixture.diagnostics
    );
}

// --- Option A (operator ruling 2026-10-15): optional ref cursors ---

const NODE: &str = "class Node {\n    mut signed value\n    mut Node next optional\n}\n";

#[test]
fn ref_over_an_optional_reference_type_is_legal() {
    let errors = error_ids(&format!(
        "{NODE}fn last(Node head) → signed {{\n    ref Node ∪ none cur ← head\n    cur ← head.next\n    return head.value\n}}\nmain {{}}\n"
    ));
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn mut_over_an_optional_reference_type_is_legal() {
    let errors = error_ids(&format!(
        "{NODE}main {{\n    mut Node n ← Node {{ value = 1 }}\n    mut Node ∪ none cur ← n\n    cur ← null\n}}\n"
    ));
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn a_while_test_narrows_an_optional_ref_cursor_to_its_core() {
    // The motivating walk: reads inside the narrowed body need no `?.`, and
    // the re-point after them stays legal.
    let errors = error_ids(&format!(
        "{NODE}fn last(Node head) → signed {{\n    ref Node ∪ none cur ← head\n    for ∞ until cur ⊨ none {{\n        if cur.next ⊨ none {{\n            return cur.value\n        }}\n        cur ← cur.next\n    }}\n    return head.value\n}}\nmain {{}}\n"
    ));
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn a_read_after_the_repoint_leaves_the_narrowed_state() {
    // After `cur ← cur.next` the name is the full optional again, so a member
    // read without a new test needs the chain (SEM004), exactly like the
    // pre-Option-A loop-entry policy.
    let errors = error_ids(&format!(
        "{NODE}fn last(Node head) → signed {{\n    ref Node ∪ none cur ← head\n    for ∞ until cur ⊨ none {{\n        cur ← cur.next\n        if cur ⊨ none {{\n            return 0\n        }}\n        return cur.value\n    }}\n    return head.value\n}}\nmain {{}}\n"
    ));
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn an_unnarrowed_optional_cursor_read_requires_the_chain() {
    let errors = error_ids(&format!(
        "{NODE}fn f(Node head) → signed {{\n    ref Node ∪ none cur ← head.next\n    return cur.value\n}}\nmain {{}}\n"
    ));
    assert!(
        errors
            .iter()
            .any(|e| *e == Some(DiagnosticId::OptionalReceiverRequiresChain)),
        "{errors:?}"
    );
}

#[test]
fn write_through_an_optional_ref_cursor_is_one_diagnostic() {
    let errors = error_ids(&format!(
        "{NODE}fn bump(Node head) → void {{\n    ref Node ∪ none cur ← head\n    for ∞ until cur ⊨ none {{\n        cur.value ← 99\n        cur ← cur.next\n    }}\n}}\nmain {{}}\n"
    ));
    assert_eq!(errors, [Some(DiagnosticId::AssignThroughRef)], "{errors:?}");
}
