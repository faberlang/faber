use super::*;
use radix_types::{Primitive, Type};

#[test]
fn clif_admits_the_range_carrier_for_ranged_lists() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Numerus);
    types.intern(Type::RangedArray {
        element,
        min: 1,
        max: None,
    });

    assert!(reject_ranged_list_type(&types, Target::MirClif).is_ok());
    assert!(reject_ranged_list_type(&types, Target::HirGo).is_err());
}
