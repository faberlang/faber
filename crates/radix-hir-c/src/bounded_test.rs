//! Bounded lists: the same list class, marked fixed at run time.

use crate::test_support::emitted;

#[test]
fn a_literal_list_is_bounded_by_its_length() {
    let code = emitted("main {\n    let _ xs ← [1, 2, 3]\n    print xs\n}");
    assert!(
        code.contains(
            "faber_list_i64_of_fixed_capacity(faber_a, 3, (int64_t[]){INT64_C(1), INT64_C(2), INT64_C(3)}, 3)"
        ),
        "{code}"
    );
}

#[test]
fn a_short_bounded_literal_reserves_its_declared_capacity() {
    let code = emitted("main {\n    print [1, 2]\n}");
    // The inferred literal's capacity is its own length.
    assert!(
        code.contains(
            "faber_list_i64_of_fixed_capacity(faber_a, 2, (int64_t[]){INT64_C(1), INT64_C(2)}, 2)"
        ),
        "{code}"
    );
    let short = emitted("main {\n    let list<int, size 4> xs ← [1, 2]\n    print xs.length()\n}");
    assert!(
        short.contains(
            "faber_list_i64_of_fixed_capacity(faber_a, 2, (int64_t[]){INT64_C(1), INT64_C(2)}, 4)"
        ),
        "a bounded literal reserves N zeroed cells, not its length: {short}"
    );
}

#[test]
fn an_ascription_to_list_makes_it_growable() {
    let code = emitted(
        "main {\n    mut list<int> xs ← [1, 2, 3] ∷ list<int>\n    xs.append(4)\n    print xs\n}",
    );
    assert!(code.contains("faber_list_i64_of(faber_a, 3,"), "{code}");
    assert!(!code.contains("of_fixed"), "{code}");
}

#[test]
fn an_empty_bounded_list_has_its_capacity() {
    let code =
        emitted("main {\n    mut list<int, size 8> xs ← empty\n    xs.append(1)\n    print xs\n}");
    assert!(
        code.contains("faber_list_i64_new_fixed(faber_a, 8)"),
        "{code}"
    );
}

#[test]
fn a_nested_list_instantiates_its_own_family() {
    let code = emitted(
        "main {\n    let list<list<int>> grid ← [[1], [2]]\n    print grid[1][0]\n}",
    );
    // A nested cell stores the inner family's pointer behind its cell
    // typedef, and the outer family is one more template instantiation.
    assert!(
        code.contains("typedef faber_list_i64 * faber_elem_list_i64;"),
        "{code}"
    );
    assert!(
        code.contains("FABER_LIST_FAMILY(list_i64, faber_elem_list_i64, NULL)"),
        "{code}"
    );
    assert!(
        code.contains("faber_list_list_i64_at("),
        "the projection reads the inner list through the outer family: {code}"
    );
}

#[test]
fn a_bounded_append_through_an_index_projection_keeps_the_capacity_trap() {
    let code = emitted(
        "main {\n    mut list<list<int, size 1>> rows ← [[1]]\n    rows[0].append(2)\n}",
    );
    assert!(
        code.contains("faber_list_i64_of_fixed_capacity(faber_a, 1, (int64_t[]){INT64_C(1)}, 1)"),
        "the inner list is fixed, so a later push has the capacity the type names:\n{code}"
    );
    assert!(
        code.contains("faber_list_i64_push(faber_a, faber_list_list_i64_at("),
        "the projection pushes through the runtime's fixed push, which traps at capacity:\n{code}"
    );
}
