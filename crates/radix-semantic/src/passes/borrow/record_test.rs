//! Companion unit tests for `borrow/record.rs`: field-provenance merging and
//! sibling-field structural overlap rules.

use super::BorrowChecker;
use super::state::{CheckPolicy, FieldProvenance, PlaceKey, RecordField};
use crate::{Primitive, Resolver, Type, TypeTable};
use radix_hir::DefId;
use radix_lexer::{Interner, Symbol};

#[test]
fn merge_field_row_unions_known_places_and_lets_unknown_win() {
    let mut rows = Vec::new();
    let path = vec![Symbol(1)];
    let p1: PlaceKey = (DefId(1), Vec::new());
    let p2: PlaceKey = (DefId(2), Vec::new());

    BorrowChecker::merge_field_row(
        &mut rows,
        path.clone(),
        FieldProvenance::Known(vec![p1.clone()]),
    );
    BorrowChecker::merge_field_row(
        &mut rows,
        path.clone(),
        FieldProvenance::Known(vec![p1.clone(), p2.clone()]),
    );
    assert_eq!(rows.len(), 1);
    match &rows[0].1 {
        FieldProvenance::Known(places) => assert_eq!(places, &vec![p1.clone(), p2]),
        FieldProvenance::Unknown => panic!("expected known provenance"),
    }

    BorrowChecker::merge_field_row(&mut rows, path.clone(), FieldProvenance::Unknown);
    assert!(matches!(rows[0].1, FieldProvenance::Unknown));
    BorrowChecker::merge_field_row(&mut rows, path, FieldProvenance::Known(vec![p1]));
    assert!(matches!(rows[0].1, FieldProvenance::Unknown));
}

#[test]
fn sibling_scalar_fields_do_not_structurally_overlap_when_record_indexed() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let int_ty = types.intern(Type::Primitive(Primitive::Int));
    let interner = Interner::new();
    let mut checker =
        BorrowChecker::new(&resolver, &types, &interner, CheckPolicy::ModesOnly, None);

    let record_def = DefId(100);
    let root = DefId(1);
    let f_a = Symbol(1);
    let f_b = Symbol(2);

    checker.index.record_fields.insert(
        record_def,
        vec![
            RecordField {
                name: f_a,
                ty: int_ty,
                tensor: false,
                mutable: true,
            },
            RecordField {
                name: f_b,
                ty: int_ty,
                tensor: false,
                mutable: true,
            },
        ],
    );
    checker
        .body
        .aliases
        .records
        .record_root_types
        .insert(root, record_def);

    assert!(!checker.same_root_structurally_overlaps(root, &[f_a], &[f_b]));
    assert!(checker.same_root_structurally_overlaps(root, &[f_a], &[f_a]));
    assert!(checker.same_root_structurally_overlaps(root, &[], &[f_a]));
}

#[test]
fn sibling_writable_aliasing_fields_are_disjoint_while_readonly_pair_stays_conservative() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let int_ty = types.intern(Type::Primitive(Primitive::Int));
    let list_ty = types.intern(Type::Array(int_ty));
    let interner = Interner::new();
    let mut checker =
        BorrowChecker::new(&resolver, &types, &interner, CheckPolicy::ModesOnly, None);

    let record_def = DefId(101);
    let root = DefId(2);
    let f_mut = Symbol(1);
    let f_ro_a = Symbol(2);
    let f_ro_b = Symbol(3);

    checker.index.record_fields.insert(
        record_def,
        vec![
            RecordField {
                name: f_mut,
                ty: list_ty,
                tensor: false,
                mutable: true,
            },
            RecordField {
                name: f_ro_a,
                ty: list_ty,
                tensor: false,
                mutable: false,
            },
            RecordField {
                name: f_ro_b,
                ty: list_ty,
                tensor: false,
                mutable: false,
            },
        ],
    );
    checker
        .body
        .aliases
        .records
        .record_root_types
        .insert(root, record_def);

    assert!(!checker.same_root_structurally_overlaps(root, &[f_mut], &[f_ro_a]));
    assert!(checker.same_root_structurally_overlaps(root, &[f_ro_a], &[f_ro_b]));
    assert!(checker.same_root_structurally_overlaps(root, &[f_mut], &[f_mut]));
}
