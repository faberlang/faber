//! Nested packed-element tests for genus instance IDs.

use super::Elem;
use super::TensorElem;
use radix_types::DefId;

#[test]
fn optional_int_tensor_element_round_trips_and_keeps_genus_decoding_total() {
    let opt = TensorElem::Opt;
    assert_eq!(TensorElem::from_code(opt.code()), Some(opt));
    // Moving the genus base up leaves every genus payload decodable.
    let genus = TensorElem::Class(0);
    assert_eq!(genus.code(), 23);
    assert_eq!(TensorElem::from_code(genus.code()), Some(genus));
    let top = TensorElem::Class(u32::MAX - 23);
    assert_eq!(TensorElem::from_code(top.code()), Some(top));
}

#[test]
fn genus_instance_id_round_trips_inside_a_nested_list_family() {
    let instance = Elem::Class(DefId(0xffff));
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
    assert!(Elem::Class(DefId(0x1_0000)).pack().is_none());
}
