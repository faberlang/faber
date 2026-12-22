//! A non-empty brace literal ascribed (`∷`) to a genus constructs the genus
//! like `Genus { … }`, or is rejected at check with a named code. It never
//! passes check and fails late in MIR.

use crate::test_support;
use crate::{Type, TypeTable};
use radix_hir::{HirExpression, HirExpressionKind, HirStatementKind};

const GENUS: &str = "genus P { varia signatus x = 0 varia signatus y = 0 }";

fn entry_init(unit: &test_support::AnalyzedFixture) -> &HirExpression {
    let hir = unit.hir.as_ref().expect("hir");
    let entry = hir.entry.as_ref().expect("entry");
    entry
        .statements
        .iter()
        .find_map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) => local.init.as_ref(),
            _ => None,
        })
        .expect("entry local initializer")
}

fn is_record(types: &TypeTable, ty: crate::TypeId) -> bool {
    matches!(types.get(ty), Type::Struct(_))
}

fn assert_constructs_record(source: &str, fields: usize) {
    let unit = test_support::analyze_ok_la(source);
    let init = entry_init(&unit);
    let HirExpressionKind::Ascribe {
        target,
        entries: Some(entries),
        ..
    } = &init.kind
    else {
        panic!("expected a genus construction, got {:?}", init.kind);
    };
    assert!(is_record(&unit.types, *target), "target is not the genus");
    assert_eq!(entries.len(), fields, "construction entries: {entries:?}");
}

#[test]
fn keyed_literal_ascribed_to_record_constructs_the_record() {
    assert_constructs_record(
        &format!("{GENUS} incipit {{ sit P p ← {{ x = 1, y = 2 }} ∷ P nota p.x }}"),
        2,
    );
}

#[test]
fn inferred_constructor_ascribed_to_record_constructs_the_record() {
    assert_constructs_record(
        &format!("{GENUS} incipit {{ sit P p ← _ {{ x = 1 }} ∷ P nota p.x }}"),
        1,
    );
}

#[test]
fn unknown_field_literal_ascribed_to_record_is_named_error() {
    test_support::assert_rejects_with_id_la(
        &format!("{GENUS} incipit {{ sit P p ← {{ bogus = 1 }} ∷ P nota p.x }}"),
        radix_diagnostics::DiagnosticId::UnknownField,
    );
}

#[test]
fn missing_required_field_literal_ascribed_to_record_is_named_error() {
    const REQUIRED: &str = "genus Q { varia signatus x varia signatus y = 0 }";
    test_support::assert_rejects_with_id_la(
        &format!("{REQUIRED} incipit {{ sit Q q ← {{ y = 1 }} ∷ Q nota q.y }}"),
        radix_diagnostics::DiagnosticId::MissingRequiredStructField,
    );
}

#[test]
fn quoted_key_literal_ascribed_to_record_is_named_error() {
    test_support::assert_rejects_with_id_la(
        &format!("{GENUS} incipit {{ sit P p ← {{ \"x\": 1 }} ∷ P nota p.x }}"),
        radix_diagnostics::DiagnosticId::InferredConstructorEntriesNeedMap,
    );
}
