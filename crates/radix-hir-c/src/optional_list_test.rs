//! Nullable integer list storage and payload type checks.

use crate::test_support::{emitted, program, rejected};

#[test]
fn nullable_integer_list_elements_test_their_payload_presence() {
    let code = emitted(
        "main {\n    let list<int ∪ none> xs ← [null, 3]\n    for from xs let x {\n        print x is int\n        print x not is int\n    }\n}",
    );
    assert!(code.contains("faber_list_opt_i64_of(faber_a, 2"), "{code}");
    assert!(code.contains("((faber_opt_i64){0})"), "{code}");
    assert!(code.contains("((faber_opt_i64){1, INT64_C(3)})"), "{code}");
    assert!(code.contains("const faber_opt_i64 l_x"), "{code}");
    assert!(code.contains("((l_x).has)"), "{code}");
    assert!(code.contains("(!(l_x).has)"), "{code}");
}

#[test]
fn optional_element_get_reuses_the_optional_integer_carrier() {
    let code = emitted(
        "main {\n    let list<int ∪ none> xs ← [1, null, 3]\n    let int ∪ none x ← xs.get(1)\n    print x is int\n}",
    );
    assert!(code.contains("faber_list_opt_i64_of(faber_a, 3"), "{code}");
    assert!(code.contains("faber_list_opt_i64_get"), "{code}");
    assert!(code.contains("faber_opt_i64"), "{code}");
    assert!(code.contains("? faber_o"), "{code}");
}

#[test]
fn optional_payload_type_tests_support_scalar_and_pointer_carriers() {
    let code = emitted(
        "main {\n    let int ∪ none x ← 3\n    let string ∪ none s ← null\n    print x is int, x not is int, s is string\n}",
    );
    assert!(code.contains("((l_x).has)"), "{code}");
    assert!(code.contains("(!(l_x).has)"), "{code}");
    assert!(code.contains("(l_s != NULL)"), "{code}");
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
fn the_nullable_list_type_test_exemplar_emits_optional_cells() {
    let code = program(
        "nullable-list-type-test.fab",
        include_str!(
            "../../../corpus/reference/concept/nullable-list-type-test/nullable-list-type-test.fab"
        ),
    );
    assert!(code.contains("faber_list_opt_i64_of(faber_a, 2"), "{code}");
    assert!(code.contains("faber_list_i64_push"), "{code}");
    assert!(code.contains(".has"), "{code}");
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
