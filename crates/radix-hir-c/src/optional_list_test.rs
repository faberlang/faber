//! Nullable integer list storage and payload type checks.

use crate::test_support::{emitted, rejected};

#[test]
fn optional_class_lists_refuse_in_place_sort() {
    assert_eq!(
        rejected(
            "class Cell {\n    let int value\n}\nmain {\n    mut list<Cell ∪ none> cells ← [null]\n    cells.sort()\n}"
        ),
        "list method outside genus-list storage"
    );
}

#[test]
fn optional_payload_type_test_evaluates_its_subject_once() {
    let code = emitted(
        "fn next() → int ∪ none {\n    return 3\n}\nmain {\n    print next() is int\n    print next() not is int\n}",
    );
    assert!(code.contains("((f_next()).has)"), "{code}");
    assert!(code.contains("(!(f_next()).has)"), "{code}");
    assert_eq!(code.matches("f_next()").count(), 2, "{code}");
}

#[test]
fn optional_element_lists_refuse_operations_outside_the_storage_subset() {
    assert_eq!(
        rejected("main {\n    let list<string ∪ none> xs ← [null]\n    print xs.length()\n}"),
        "list of optionals"
    );
    assert_eq!(
        rejected("main {\n    let list<int ∪ none> xs ← [null]\n    print xs.sorted()\n}"),
        "list method outside the subset"
    );
    assert_eq!(
        rejected("main {\n    let list<int ∪ none> xs ← [null]\n    print xs.first()\n}"),
        "list method outside the subset"
    );
    assert_eq!(
        rejected("main {\n    let list<int ∪ none> xs ← [null]\n    print xs\n}"),
        "display of a list of optionals"
    );
    assert_eq!(
        rejected(
            "main {\n    let list<int ∪ none> xs ← [null, 3]\n    let int ∪ none m ← 3\n    print m ∈ xs\n}"
        ),
        "membership on a list of optionals"
    );
    assert_eq!(
        rejected("main {\n    mut list<int ∪ none> xs ← [null]\n    xs.sort()\n}"),
        "sorting a list of optionals"
    );
    assert_eq!(
        rejected("main {\n    let string ∪ none s ← null\n    print s is int\n}"),
        "type test"
    );
}
