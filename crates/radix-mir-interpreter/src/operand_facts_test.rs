use super::*;
use radix_types::{FloatFormat, Primitive};

#[test]
fn typed_complex_zero_normalizes_without_converting_other_values() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    assert_eq!(
        normalize_complex_zero(Value::Int(0), &types, integer),
        Value::Int(0)
    );
    for width in [
        NumericWidth::F16,
        NumericWidth::BF16,
        NumericWidth::F64,
        NumericWidth::FloatBits(FloatFormat::new(true, 4, 3).unwrap()),
    ] {
        let component = types.sized_numeric(Primitive::Float, width);
        let complex = types.complex(component);
        assert_eq!(
            normalize_complex_zero(Value::Int(0), &types, complex),
            Value::Complex(0.0, 0.0)
        );
        assert_eq!(
            normalize_complex_zero(Value::Int(1), &types, complex),
            Value::Int(1)
        );
        assert_eq!(
            normalize_complex_zero(Value::Complex(1.5, -2.0), &types, complex),
            Value::Complex(1.5, -2.0)
        );
    }
}
