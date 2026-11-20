//! Emission assertions for concrete genus list storage and identity.

use crate::test_support::emitted;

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

