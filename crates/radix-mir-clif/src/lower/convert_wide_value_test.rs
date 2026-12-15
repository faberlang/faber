//! Numeric conversion admission for wide open-data values.

use super::{numeric_conversion, optional_numeric_conversion};
use radix_types::{NumericWidth, Primitive, Type, TypeTable};

#[test]
fn wide_value_conversion_admission_keeps_neighbors_distinct() {
    let mut types = TypeTable::new();
    let wide = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(128));
    let signed = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(129));
    let optional = types.intern(Type::Option(wide));
    let wrapping = types.intern(Type::ModularWord(NumericWidth::UnsignedBits(128)));
    let value = types.primitive(Primitive::Value);
    let json = types.primitive(Primitive::Json);
    assert!(numeric_conversion(&types, wide, value).is_some());
    assert!(numeric_conversion(&types, signed, value).is_some());
    assert!(numeric_conversion(&types, wide, json).is_none());
    assert!(numeric_conversion(&types, wrapping, value).is_none());
    assert!(optional_numeric_conversion(&types, optional, value).is_none());
}
