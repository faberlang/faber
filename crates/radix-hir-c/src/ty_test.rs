//! Nested packed-element tests for genus instance IDs.

use super::Elem;
use radix_types::DefId;

#[test]
fn genus_instance_id_round_trips_inside_a_nested_list_family() {
    let instance = Elem::Genus(DefId(0xffff));
    let nested = Elem::nested(instance).expect("16-bit genus identity fits");
    let encoded = nested.pack().expect("nested payload fits");
    assert_eq!(Elem::unpack(encoded), Some(nested));
    assert_eq!(
        nested,
        Elem::Nested(instance.pack().expect("genus identity fits"))
    );
}

#[test]
fn payloads_wider_than_sixteen_bits_do_not_pack() {
    assert!(Elem::Genus(DefId(0x1_0000)).pack().is_none());
}
