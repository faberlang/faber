//! The unified membership operator (`∈` / `∉`): the right operand's static type
//! picks range or collection, and the checker records the resolved operator in
//! the HIR.
//!
//! Tests assert diagnostic code, issue and args only, never prose. Acceptance is
//! checked on the analysis path without depending on a target emitter.

use super::test_support::{analyze_ok_la, assert_analysis_accepts_la as assert_accepts};
use crate::diagnostics::DiagnosticId;
use crate::hir::{HirBinOp, HirExpressionKind, HirStatementKind};
use crate::{Compiler, Config, Target};

fn compile(source: &str) -> crate::CompileResult {
    Compiler::new(
        Config::default()
            .with_target(Target::HirRust)
            .with_latin_locale(),
    )
    .compile_str("test.fab", source)
}

/// The resolved operator of every `sit _ ← <binary>` local in the entry block.
fn resolved_ops(source: &str) -> Vec<HirBinOp> {
    let unit = analyze_ok_la(source);
    let entry = unit.hir.entry.as_ref().expect("incipit");
    entry
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) => match local.init.as_ref().map(|init| &init.kind) {
                Some(HirExpressionKind::Binary(op, ..)) => Some(*op),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

fn diagnostic_ids(source: &str) -> Vec<Option<DiagnosticId>> {
    compile(source)
        .diagnostics
        .iter()
        .filter(|diag| diag.is_error())
        .map(|diag| diag.diagnostic_id)
        .collect()
}

fn rejects(source: &str, id: DiagnosticId) {
    let found = diagnostic_ids(source);
    assert!(found.contains(&Some(id)), "expected {id:?}, got {found:?}");
}

#[test]
fn range_right_operand_resolves_to_in_range() {
    let ops = resolved_ops("incipit { sit signatus x ← 5\n sit bivalens r ← x ∈ 0‥10 }");
    assert_eq!(ops, [HirBinOp::InRange]);
}

#[test]
fn range_right_operand_negated_resolves_to_not_in_range() {
    let ops = resolved_ops("incipit { sit signatus x ← 5\n sit bivalens r ← x ∉ 0‥10 }");
    assert_eq!(ops, [HirBinOp::NotInRange]);
}

#[test]
fn collection_right_operand_resolves_to_between() {
    let ops =
        resolved_ops("incipit { sit signatus x ← 5\n sit lista<signatus> xs ← [1, 2]\n sit bivalens r ← x ∈ xs }");
    assert_eq!(ops, [HirBinOp::Between]);
}

#[test]
fn collection_right_operand_negated_resolves_to_not_between() {
    let ops =
        resolved_ops("incipit { sit signatus x ← 5\n sit lista<signatus> xs ← [1, 2]\n sit bivalens r ← x ∉ xs }");
    assert_eq!(ops, [HirBinOp::NotBetween]);
}

#[test]
fn range_held_in_a_binding_resolves_by_its_type() {
    let ops = resolved_ops(
        "incipit { sit signatus x ← 5\n sit intervallum<signatus> fines ← 0‥10\n sit bivalens r ← x ∈ fines\n sit bivalens s ← x ∉ fines }",
    );
    assert_eq!(ops, [HirBinOp::InRange, HirBinOp::NotInRange]);
}

#[test]
fn stepped_range_membership_keeps_both_polarities() {
    let ops = resolved_ops(
        "incipit { sit signatus x ← 5\n sit intervallum<signatus, 2> fines ← 0‥10 per 2\n sit bivalens r ← x ∈ fines\n sit bivalens s ← x ∉ fines }",
    );
    assert_eq!(ops, [HirBinOp::InRange, HirBinOp::NotInRange]);
}

#[test]
fn retired_keyword_spellings_fail_at_parse_with_the_migration_diagnostic() {
    // `intra` / `inter` are not operators any more; `∈` is the one spelling.
    for source in [
        "incipit { sit signatus x ← 5\n sit lista<signatus> xs ← [1]\n nota x inter xs }",
        "incipit { sit signatus x ← 5\n nota x intra 0‥10 }",
    ] {
        rejects(source, DiagnosticId::MembershipKeywordRetired);
    }
}

#[test]
fn text_right_operand_is_rejected_in_both_polarities() {
    // OD-1: membership never applies to text; the text method does.
    for source in [
        "incipit { sit textus t ← \"abc\"\n nota \"a\" ∈ t }",
        "incipit { sit textus t ← \"abc\"\n nota \"a\" ∉ t }",
        "incipit { nota \"a\" ∈ \"abc\" }",
    ] {
        rejects(source, DiagnosticId::MembershipOverText);
    }
}

#[test]
fn scalar_right_operand_is_rejected_with_its_type() {
    rejects(
        "incipit { sit signatus x ← 5\n nota x ∈ 5 }",
        DiagnosticId::MembershipRequiresCollection,
    );
    rejects(
        "incipit { sit signatus x ← 5\n nota x ∉ 5 }",
        DiagnosticId::MembershipRequiresCollection,
    );
}

#[test]
fn range_accepts_numeric_left_and_rejects_text_left() {
    assert_accepts("incipit { sit signatus n ← 5\n nota n ∈ 0‥10\n nota n ∉ 0‥10 }");
    for glyph in ["∈", "∉"] {
        rejects(
            &format!("incipit {{ nota \"text\" {glyph} 0‥3 }}"),
            DiagnosticId::RangeOperandMustBeNumeric,
        );
    }
}

#[test]
fn float_left_is_not_a_range_bound() {
    for glyph in ["∈", "∉"] {
        rejects(
            &format!("incipit {{ sit fractus f ← 5.0\n nota f {glyph} 0‥10 }}"),
            DiagnosticId::RangeOperandMustBeNumeric,
        );
    }
}

#[test]
fn range_membership_rejects_a_different_admitted_bound_type() {
    for glyph in ["∈", "∉"] {
        rejects(
            &format!("functio probe(instans t) → bivalens {{ redde t {glyph} 0‥10 }}"),
            DiagnosticId::RangeOperandTypeMismatch,
        );
    }
}

#[test]
fn mixed_value_set_fails_common_type() {
    rejects(
        "ordo Color { rubrum, viridis }\nincipit { sit Color c ← Color.rubrum\n nota c ∈ [Color.rubrum, 3] }",
        DiagnosticId::CommonTypeMismatch,
    );
}

/// The `found` arg of the first `MembershipOperandUnresolved` error.
fn unresolved_found(source: &str) -> Option<String> {
    compile(source)
        .diagnostics
        .iter()
        .filter(|diag| diag.is_error() && diag.diagnostic_id == Some(DiagnosticId::MembershipOperandUnresolved))
        .find_map(|diag| {
            diag.args
                .iter()
                .find(|arg| arg.name == "found")
                .map(|arg| arg.value.clone())
        })
}

#[test]
fn empty_list_right_operand_is_unresolved_in_both_polarities() {
    for source in ["incipit { nota 1 ∈ [] }", "incipit { nota 1 ∉ [] }"] {
        rejects(source, DiagnosticId::MembershipOperandUnresolved);
        assert!(unresolved_found(source).is_some(), "no found arg: {source}");
    }
}

#[test]
fn unresolved_container_element_is_reported_once_at_the_right_operand() {
    let source = "incipit { sit _ xs ← []\n nota 1 ∈ xs }";
    let found = diagnostic_ids(source);
    let count = found
        .iter()
        .filter(|id| **id == Some(DiagnosticId::MembershipOperandUnresolved))
        .count();
    assert_eq!(count, 1, "{found:?}");
}

#[test]
fn unannotated_hole_right_operand_is_unresolved() {
    rejects("incipit { varia _ y\n nota 1 ∈ y }", DiagnosticId::MembershipOperandUnresolved);
}

#[test]
fn generic_right_operand_is_rejected_by_the_collection_rule_not_this_one() {
    let source = "functio quaere<T>(T t) → bivalens { redde 1 ∈ t }\nincipit { }";
    let found = diagnostic_ids(source);
    assert!(found.contains(&Some(DiagnosticId::MembershipRequiresCollection)), "{found:?}");
    assert_eq!(unresolved_found(source), None);
}

#[test]
fn unresolved_left_operand_still_binds_the_bound_type() {
    for source in [
        "incipit { sit lista<signatus> xs ← [1]\n varia _ y\n nota y ∈ xs }",
        "incipit { varia _ y\n nota y ∈ 0‥10 }",
    ] {
        assert_eq!(unresolved_found(source), None, "{source}");
        let found = diagnostic_ids(source);
        assert!(
            found.iter().all(|id| !matches!(
                id,
                Some(DiagnosticId::MembershipOperandTypeMismatch | DiagnosticId::CannotInferExpressionType)
            )),
            "{source}: {found:?}"
        );
    }
}
