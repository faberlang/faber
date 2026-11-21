//! Sized integers: a plain C cell, read widened, written through a range check.

use crate::test_support::emitted;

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
