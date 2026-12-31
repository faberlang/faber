//! Union carrier classification and its refusal boundaries.

use super::{Rep, union_rep};
use radix_types::{Primitive, Type, TypeTable};

#[test]
fn optional_union_order_and_neighbouring_refusals() {
    let mut types = TypeTable::new();
    let none = types.primitive(Primitive::None);
    let int = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let optional = types.intern(Type::Option(int));
    for members in [[none, int], [int, none]] {
        assert_eq!(union_rep(&types, &members), Ok(Rep::Opt));
    }
    for members in [[none, optional], [optional, none]] {
        assert_eq!(
            union_rep(&types, &members).unwrap_err().slug,
            Some("clif_nested_optional_value_not_yet")
        );
    }
    assert_eq!(
        union_rep(&types, &[int, none, text]).unwrap_err().slug,
        Some("clif_union_member_not_yet")
    );
    assert_eq!(union_rep(&types, &[int, text]), Ok(Rep::Opt));
}
