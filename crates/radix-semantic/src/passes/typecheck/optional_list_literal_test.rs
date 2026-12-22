//! A list literal stored into an optional or union slot takes its element
//! type from the slot's single list member, exactly as it does for a plain
//! `lista<T>` slot (opt-lit). The empty literal `vacua` and a typed tuple
//! constructor land in an optional slot the same way.

use crate::test_support::{analyze_source_la, assert_accepts_la};

fn rejected(source: &str) -> bool {
    !analyze_source_la(source).is_ok()
}

#[test]
fn optional_list_slot_elements_are_stores_into_the_element_type() {
    // The element is range-checked against `i8` through the
    // optional slot, as it is for the plain slot.
    let plain = "incipit { sit lista<i8> a ← [300] nota a }";
    let optional = "incipit { sit lista<i8> ∪ nihil a ← [300] nota a }";
    assert!(
        rejected(plain),
        "plain slot rejects an out-of-range element"
    );
    assert!(
        rejected(optional),
        "optional slot rejects an out-of-range element"
    );
    assert_accepts_la("incipit { sit lista<i8> ∪ nihil a ← [100] nota a }");
}

#[test]
fn empty_still_needs_exactly_one_collection_member() {
    // No collection member, or two (the literal's shape is then ambiguous).
    assert!(rejected(
        "incipit { sit signatus ∪ nihil a ← vacua nota a }"
    ));
    assert!(rejected(
        "incipit { sit lista<signatus> ∪ tabula<textus, signatus> a ← vacua nota a }"
    ));
}

#[test]
fn tuple_constructor_stores_into_optional_tuple_slot() {
    // The constructor's own type arguments carry the element types, so an
    // optional slot needs no help from the slot: the element is still a store
    // into `i8`.
    assert_accepts_la(
        r"incipit {
    sit iuncta<i8, signatus> ∪ nihil a ← iuncta<i8, signatus> [100, 2]
    nota a
}",
    );
    assert!(rejected(
        "incipit { sit iuncta<i8, signatus> ∪ nihil a ← iuncta<i8, signatus> [300, 2] nota a }"
    ));
}
