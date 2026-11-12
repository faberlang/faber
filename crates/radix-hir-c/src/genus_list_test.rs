//! Emission assertions for concrete genus list storage and identity.

use crate::test_support::{emitted, program};
use std::collections::BTreeSet;
use std::path::Path;

#[test]
fn class_list_corpus_pass_subset_emits_pointer_families() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut sources = BTreeSet::new();
    for relative in include_str!("../tests/genus-list-corpus.txt").lines() {
        if relative.is_empty() || relative.starts_with('#') {
            continue;
        }
        assert!(
            sources.insert(relative),
            "duplicate corpus source: {relative}"
        );
        assert!(relative.starts_with("corpus/"), "{relative}");
        let source = std::fs::read_to_string(root.join(relative)).expect("read corpus source");
        let code = program(relative, &source);
        assert!(
            code.contains("FABER_LIST_FAMILY(g_"),
            "{relative} must emit a genus pointer list family:\n{code}"
        );
    }
    assert_eq!(
        sources.len(),
        6,
        "the differential corpus pass subset changed"
    );
}

#[test]
fn d64_field_and_return_store_integer_constants_as_decimal_cells() {
    let code = emitted(
        "class Price {\n    mut d64 value\n}\nfn five() → d64 {\n    return 5\n}\nmain {\n    let Price price ← { value = 7 }\n    print price.value\n    print five()\n}",
    );

    assert!(
        code.contains("->m_value = faber_dec_of(INT64_C(700000000))"),
        "{code}"
    );
    assert!(
        code.contains("return faber_dec_of(INT64_C(500000000))"),
        "{code}"
    );
}

#[test]
fn optional_class_list_cells_keep_null_and_present_pointers() {
    let code = emitted(
        "class Cell {\n    let int value\n}\nmain {\n    let Cell cell ← Cell { value = 17 }\n    let list<Cell ∪ none> cells ← [null, cell]\n    for from cells let item {\n        print item is none\n    }\n}",
    );
    assert!(
        code.contains("faber_list_g_Cell_of(faber_a, 2, (faber_elem_g_Cell[]){NULL, l_cell}"),
        "{code}"
    );
    assert!(
        code.contains("FABER_LIST_POINTER_GET(g_Cell, faber_elem_g_Cell)"),
        "{code}"
    );
    let output = crate::test_support::run_c(
        "class Cell {\n    let int value\n}\nmain {\n    let Cell cell ← Cell { value = 17 }\n    let list<Cell ∪ none> cells ← [null, cell]\n    for from cells let item {\n        print item is none\n    }\n}",
    );
    assert_eq!(output.trim(), "true\nfalse");
}

#[test]
fn class_lists_use_pointer_families_and_preserve_object_identity() {
    let code = emitted(
        "class Point {\n    mut int x = 0\n}\nfn make_points() → list<Point> {\n    let Point p ← { x = 1 }\n    return [p]\n}\nmain {\n    mut list<Point> points ← make_points()\n    let Point alias ← points[0]\n    points[0] ← alias\n    for from points let point {\n        print point.x\n    }\n}",
    );

    for expected in [
        "typedef g_Point *faber_elem_g_Point;",
        "FABER_LIST_FAMILY(g_Point, faber_elem_g_Point, NULL)",
        "faber_list_g_Point_of(faber_a, 1, (faber_elem_g_Point[])",
        "faber_list_g_Point_at(l_points,",
        "faber_list_g_Point_set(l_points,",
        "faber_list_g_Point *const",
        "->items[faber_i",
    ] {
        assert!(
            code.contains(expected),
            "{expected:?} missing from:\n{code}"
        );
    }
}

#[test]
fn genus_list_get_returns_a_nullable_pointer() {
    let code = emitted(
        "class Cell {\n    let int value\n}\nmain {\n    let list<Cell> cells ← [Cell { value = 17 }]\n    let Cell ∪ none found ← cells.get(0)\n    print found!.value\n}",
    );
    assert!(
        code.contains("FABER_LIST_POINTER_GET(g_Cell, faber_elem_g_Cell)"),
        "{code}"
    );
    assert!(code.contains("faber_list_g_Cell_get("), "{code}");
    assert!(code.contains("faber_o"), "{code}");

    let output = crate::test_support::run_c(
        "class Cell {\n    let int value\n}\nmain {\n    let list<Cell> cells ← [Cell { value = 17 }]\n    let Cell ∪ none found ← cells.get(0)\n    let Cell ∪ none missing ← cells.get(2)\n    print found!.value, missing is none\n}",
    );
    assert_eq!(output.trim(), "17 true");
}

#[test]
fn an_entry_local_class_list_requests_its_family_before_declarations() {
    let code = emitted(
        "class Point {\n    mut int x = 0\n}\nmain {\n    let Point point ← { x = 3 }\n    let list<Point> points ← [point]\n    print points[0].x\n}",
    );

    assert!(
        code.contains("FABER_LIST_FAMILY(g_Point, faber_elem_g_Point, NULL)"),
        "{code}"
    );
    assert!(code.contains("faber_list_g_Point_of(faber_a, 1"), "{code}");
}

#[test]
fn class_list_families_precede_structural_records_that_store_them() {
    let code = emitted(
        "class Point {\n    mut int x = 0\n}\nmain {\n    let record<items: list<Point>> record ← record<items: list<Point>> { items = [] }\n    print record.items.length()\n}",
    );

    let family = code
        .find("FABER_LIST_FAMILY(g_Point, faber_elem_g_Point, NULL)")
        .expect("the Point list family must be emitted");
    let record_body = code
        .find("\nstruct faber_record_")
        .expect("the structural record body must be emitted");
    assert!(
        code.contains("faber_list_g_Point *f_items;"),
        "the structural record must store its Point list:\n{code}"
    );
    assert!(
        family < record_body,
        "the Point list family must precede the record field that uses it:\n{code}"
    );
}

#[test]
fn class_lists_support_empty_values_append_and_nested_fields() {
    let code = emitted(
        "class Point {\n    mut int x = 0\n}\nclass Group {\n    mut list<Point> points\n}\nmain {\n    mut list<Point> points ← []\n    mut Point point ← { x = 3 }\n    points.append(point)\n    mut Group group ← { points = points }\n    print group.points[0].x\n}",
    );

    for expected in [
        "faber_list_g_Point_new(faber_a, 0)",
        "faber_list_g_Point_push(faber_a,",
        "faber_list_g_Point_at(",
        "faber_elem_g_Point",
    ] {
        assert!(
            code.contains(expected),
            "{expected:?} missing from:\n{code}"
        );
    }
}
