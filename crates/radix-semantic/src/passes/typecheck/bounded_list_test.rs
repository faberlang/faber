//! BB-7R pins: `lista<T, magnitudo N>` typechecks as `BoundedArray`, D6 appende overflow,
//! and D7 conversions to/from unbounded `lista<T>`.

use crate::test_support::{analyze_ok_la, assert_rejects_with_id_la, entry_local_tys};
use crate::{IndexExpr, Type};

#[test]
fn bounded_list_typechecks_as_bounded_array_distinct_from_unbounded() {
    let unit = analyze_ok_la(
        r"incipit {
    sit lista<signatus, magnitudo 8> bounded ← vacua
    sit lista<signatus> unbounded ← vacua
    nota bounded
    nota unbounded
}",
    );
    let tys = entry_local_tys(&unit);
    assert_eq!(tys.len(), 2);
    assert!(
        matches!(
            unit.types.get(tys[0]),
            Type::BoundedArray { capacity, .. }
                if matches!(unit.types.get_index(*capacity), IndexExpr::Literal(8))
        ),
        "lista<signatus, magnitudo 8> must intern as BoundedArray {{ 8 }}, got {:?}",
        unit.types.get(tys[0])
    );
    assert!(
        matches!(unit.types.get(tys[1]), Type::Array(_)),
        "lista<signatus> stays Type::Array, got {:?}",
        unit.types.get(tys[1])
    );
    assert!(
        !unit.types.equals(tys[0], tys[1]),
        "lista<signatus, magnitudo 8> ≠ lista<signatus>"
    );
    assert!(
        !matches!(unit.types.get(tys[1]), Type::BoundedArray { .. }),
        "Type::Array must not grow a capacity field"
    );
}

#[test]
fn bounded_cord_literal_indices_reject_provable_oob_and_negative() {
    for source in [
        r#"incipit {
    sit textus raw ← "a"
    sit textus<magnitudo 8> text ← raw ↦ textus<magnitudo 8>
    sit _ bad ← text[8]
    nota bad
}"#,
        r"incipit {
    sit ascii<magnitudo 8> text ← 'a'
    sit _ bad ← text[-1]
    nota bad
}",
        r"incipit {
    sit lista<b8, magnitudo 8> bytes ← |61| ↦ lista<b8, magnitudo 8>
    sit _ bad ← bytes[8]
    nota bad
}",
    ] {
        assert_rejects_with_id_la(
            source,
            radix_diagnostics::DiagnosticId::IndexProvablyOutOfBounds,
        );
    }
}

#[test]
fn unannotated_list_literal_carries_exact_bound() {
    let unit = analyze_ok_la(
        r"incipit {
    sit _ xs ← [1, 2]
    nota xs
}",
    );
    let ty = entry_local_tys(&unit)[0];
    assert!(
        matches!(
            unit.types.get(ty),
            Type::BoundedArray { capacity, .. }
                if matches!(unit.types.get_index(*capacity), IndexExpr::Literal(2))
        ),
        "unannotated literal must retain exact bound 2, got {:?}",
        unit.types.get(ty)
    );
}

#[test]
fn bounded_list_hole_solves_from_literal_witness() {
    let unit = analyze_ok_la(
        r"incipit {
    sit lista<signatus, magnitudo _> xs ← [1, 2]
    nota xs
}",
    );
    let ty = entry_local_tys(&unit)[0];
    assert!(
        matches!(
            unit.types.get(ty),
            Type::BoundedArray { capacity, .. }
                if matches!(unit.types.get_index(*capacity), IndexExpr::Literal(2))
        ),
        "lista<signatus, magnitudo _> literal witness must solve to 2, got {:?}",
        unit.types.get(ty)
    );
}

// prior work item 12: an untyped `[]` takes the cell's type, as `vacua`
// does, so a bounded cell keeps its capacity instead of being offered a
// zero-length witness.
#[test]
fn empty_list_literal_takes_the_bounded_cell_capacity() {
    let unit = analyze_ok_la(
        r"incipit {
    varia lista<fractus, magnitudo 4> xs ← []
    nota xs
}",
    );
    let ty = entry_local_tys(&unit)[0];
    assert!(
        matches!(
            unit.types.get(ty),
            Type::BoundedArray { capacity, .. }
                if matches!(unit.types.get_index(*capacity), IndexExpr::Literal(4))
        ),
        "`[]` against lista<fractus, magnitudo 4> must keep capacity 4, got {:?}",
        unit.types.get(ty)
    );
}
