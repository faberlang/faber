use super::*;
use radix_types::IndexExpr;

#[test]
fn dot4_concrete_operands_are_four_byte_lanes() {
    let mut types = TypeTable::new();
    let four = types.intern_index(IndexExpr::Literal(4));
    let three = types.intern_index(IndexExpr::Literal(3));
    let tuple = types.intern_index(IndexExpr::Tuple(vec![four]));
    let computed = types.intern_index(IndexExpr::Affine {
        base: three,
        offset: 1,
    });
    let invalid = types.intern_index(IndexExpr::Divide {
        numerator: four,
        divisor: 0,
    });
    let unknown = types.unspecified_shape();
    let i8 = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let u8 = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let i16 = types.sized_numeric(Primitive::Int, NumericWidth::I16);
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let signed = types.vector_with_width(i8, four);
    let computed_signed = types.vector_with_width(i8, computed);
    let invalid_width = types.vector_with_width(i8, invalid);
    let unsigned = types.vector_with_width(u8, four);
    let wrong_width = types.vector_with_width(i8, three);
    let wrong_element = types.vector_with_width(i16, four);
    let floating = types.vector_with_width(f32, four);
    let tuple_width = types.vector_with_width(i8, tuple);
    let unknown_width = types.vector_with_width(i8, unknown);
    let tensor = types.tensor_with_shape(i8, tuple);
    assert_eq!(
        concrete_dot4_operand(&types, signed),
        Some(Dot4Sign::Signed)
    );
    assert_eq!(
        concrete_dot4_operand(&types, computed_signed),
        Some(Dot4Sign::Signed)
    );
    assert_eq!(
        concrete_dot4_operand(&types, unsigned),
        Some(Dot4Sign::Unsigned)
    );
    for ty in [
        wrong_width,
        wrong_element,
        floating,
        tuple_width,
        unknown_width,
        invalid_width,
        tensor,
        i8,
    ] {
        assert_eq!(concrete_dot4_operand(&types, ty), None, "{ty:?}");
    }
}

#[test]
fn dot4_pair_classification_preserves_each_operand_sign() {
    let mut types = TypeTable::new();
    let four = types.intern_index(IndexExpr::Literal(4));
    let five = types.intern_index(IndexExpr::Literal(5));
    let i8 = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let u8 = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let signed = types.vector_with_width(i8, four);
    let unsigned = types.vector_with_width(u8, four);
    let wrong_width = types.vector_with_width(i8, five);
    for (left, right, expected) in [
        (signed, signed, (Dot4Sign::Signed, Dot4Sign::Signed)),
        (signed, unsigned, (Dot4Sign::Signed, Dot4Sign::Unsigned)),
        (unsigned, signed, (Dot4Sign::Unsigned, Dot4Sign::Signed)),
        (unsigned, unsigned, (Dot4Sign::Unsigned, Dot4Sign::Unsigned)),
    ] {
        assert_eq!(concrete_dot4_operands(&types, left, right), Some(expected));
    }
    assert_eq!(concrete_dot4_operands(&types, signed, wrong_width), None);
    assert_eq!(concrete_dot4_operands(&types, wrong_width, unsigned), None);
    assert_eq!(concrete_dot4_operands(&types, signed, i8), None);
}
