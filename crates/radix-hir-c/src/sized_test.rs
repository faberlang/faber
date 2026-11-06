//! Sized integers: a plain C cell, read widened, written through a range check.

use crate::test_support::emitted;

#[test]
fn a_sized_local_is_a_c_integer_of_that_width() {
    let code = emitted("main {\n    let u8 a ← 200\n    mut i32 b ← -5\n    print a, b\n}");
    assert!(code.contains("const uint8_t l_a = INT64_C(200);"), "{code}");
    assert!(code.contains("int32_t l_b = -INT64_C(5);"), "{code}");
    // Read as `int64_t`, so `%PRId64` always gets what it asks for; the
    // runner joins sized integers into one line like any other integer.
    assert!(
        code.contains(
            "printf(\"%\" PRId64 \" %\" PRId64 \"\\n\", ((int64_t)l_a), ((int64_t)l_b));"
        ),
        "{code}"
    );
}

#[test]
fn a_store_into_a_sized_cell_checks_the_range() {
    let code =
        emitted("main {\n    let u8 a ← 200\n    mut u8 m ← a\n    m ← a + 100\n    print m\n}");
    assert!(code.contains("faber_store_u8("), "{code}");
    assert!(code.contains("\"assignment to `m`\""), "{code}");
}

#[test]
fn u64_is_read_as_an_exact_value() {
    let code = emitted("main {\n    let u64 big ← 18446744073709551615\n    print big\n}");
    assert!(
        code.contains("faber_exact_text") || code.contains("faber_i128_text"),
        "{code}"
    );
    assert!(code.contains("((faber_i128)l_big)"), "{code}");
}

#[test]
fn a_sized_parameter_and_result_are_checked_and_widened() {
    let code = emitted("fn bump(u8 x) → u8 {\n    return x + 250\n}\nmain {\n    print bump(3)\n}");
    assert!(
        code.contains("static uint8_t f_bump(uint8_t p_x)"),
        "{code}"
    );
    assert!(
        code.contains("faber_store_u8(") && code.contains("\"return\""),
        "{code}"
    );
    assert!(code.contains("((int64_t)f_bump("), "{code}");
}

#[test]
fn an_ascription_checks_against_its_type() {
    let code = emitted("main {\n    let i32 narrow ← 7 ∷ i32\n    print narrow\n}");
    assert!(
        code.contains("const int32_t l_narrow = INT64_C(7);"),
        "{code}"
    );
}

#[test]
fn a_list_of_sized_integers_uses_the_width_family() {
    let code = emitted("main {\n    let list<u8> xs ← [1, 2]\n    print xs\n}");
    assert!(
        code.contains("faber_list_u8_of(faber_a, 2, (uint8_t[]){INT64_C(1), INT64_C(2)})"),
        "{code}"
    );
    assert!(code.contains("faber_list_u8_show(faber_a, l_xs)"), "{code}");
}

/// The element store rule of a sized integer holds per element: the store is
/// the range-checked `faber_store_<w>` at the element site, never a widened
/// element or a silent truncation.
#[test]
fn an_element_store_into_a_sized_list_checks_the_range() {
    let code = emitted(
        "fn add(u8 a) → int {\n    return a + 100\n}\nmain {\n    let list<u8> xs ← [add(10), 5]\n    print xs\n}",
    );
    assert!(
        code.contains("faber_store_u8(f_add(faber_a, INT64_C(10)), \"collection element\")"),
        "{code}"
    );
}

/// In-place numeric twins lower to an indexed store, which must use the same
/// destination settlement as a binding store.
#[test]
fn an_in_place_twin_on_a_sized_list_checks_the_element_width() {
    let code = emitted(
        "main {\n    mut list<i32> xs ← [1, 2, 3]\n    xs[1].multiply(10)\n    print xs[1]\n}",
    );
    assert!(code.contains("faber_store_i32("), "{code}");
    assert!(code.contains("faber_list_i32_set("), "{code}");
}

/// The checked indexed store retains the runtime trap for an overflowing product.
#[test]
fn an_in_place_twin_overflowing_a_sized_list_traps_at_the_store() {
    let code = emitted(
        "main {\n    mut list<i32> xs ← [50000]\n    xs[0].multiply(50000)\n}",
    );
    assert!(code.contains("faber_store_i32("), "{code}");
    assert!(code.contains("faber_mul("), "{code}");
    assert!(code.contains("\"assignment\""), "{code}");
}

/// An exact element (no store node, because typecheck proved its range)
/// narrows through the fit check, and a written element store traps with the
/// runner's wording.
#[test]
fn an_exact_element_narrows_through_the_fit_check() {
    let code = emitted(
        "main {\n    let int n ← 150\n    let list<u8> fine ← [n + 50, 5]\n    print fine\n}",
    );
    // `n + 50` folds to the in-range 200, so the literal carries it; nothing
    // widened the element past its width.
    assert!(
        code.contains("(uint8_t[]){INT64_C(200), INT64_C(5)}"),
        "{code}"
    );
}

#[test]
fn an_indexed_write_into_a_sized_list_checks_the_range() {
    let code = emitted(
        "fn add(u8 a) → int {\n    return a + 100\n}\nmain {\n    mut list<u8> xs ← [1, 2]\n    xs[0] ← add(10)\n    print xs\n}",
    );
    assert!(
        code.contains("faber_list_u8_set(l_xs, INT64_C(0), ((int64_t)faber_store_u8(f_add(faber_a, INT64_C(10)), \"assignment\"))"),
        "{code}"
    );
}

/// A sized list sums exactly, in the ether: the declared width applies only
/// where the total is stored.
#[test]
fn a_sized_list_sums_exactly_and_the_width_applies_at_the_store() {
    let code = emitted(
        "main {\n    let list<trapping<u8>> xs ← [100, 100]\n    print xs.sum()\n    let trapping<u8> kept ← xs.sum()\n    print kept\n}",
    );
    assert!(
        code.contains("faber_i128_text(faber_list_u8_sum(l_xs)"),
        "{code}"
    );
    assert!(
        code.contains("faber_store_u8(faber_list_u8_sum(l_xs), \"declaration of `kept`\")"),
        "{code}"
    );
}

/// An optional element read still needs the element's optional form, which a
/// sized integer does not have on this target yet; it refuses by name.
#[test]
fn an_optional_read_on_a_sized_list_stays_refused() {
    let construct = crate::test_support::rejected(
        "main {\n    let list<u8> xs ← [1, 2]\n    print xs.get(0)\n}",
    );
    assert_eq!(construct, "list element without an optional form");
}

/// The set contract stays a separate gap: a set of sized integers is refused
/// by name, not quietly stored as its width family.
#[test]
fn a_set_of_sized_integers_stays_refused() {
    let construct = crate::test_support::rejected(
        "main {\n    let set<u8> xs ← [1, 2] ∷ set<u8>\n    print xs\n}",
    );
    assert_eq!(construct, "set of sized integers");
}
