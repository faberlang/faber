use super::{IntFamily, NumericShape, NumericWidth, Primitive};
use radix_types::FloatPolicy;

#[test]
fn integer_policy_normalization_preserves_width_and_other_families() {
    for family in [IntFamily::Modular, IntFamily::Saturating] {
        for width in [NumericWidth::U8, NumericWidth::I64, NumericWidth::Inf] {
            let shape = NumericShape {
                prim: Primitive::Numerus,
                width: Some(width),
                family,
            }
            .without_integer_policy();
            assert!(shape.family == IntFamily::Plain);
            assert_eq!(shape.width, Some(width));
            assert_eq!(shape.prim, Primitive::Numerus);
        }
    }
    for shape in [
        NumericShape {
            prim: Primitive::Numerus,
            width: Some(NumericWidth::D64),
            family: IntFamily::Saturating,
        },
        NumericShape {
            prim: Primitive::Fractus,
            width: Some(NumericWidth::F32),
            family: IntFamily::Policy(FloatPolicy::Trapping),
        },
        NumericShape {
            prim: Primitive::Numerus,
            width: None,
            family: IntFamily::IntegerParam(radix_lexer::Symbol(1), true),
        },
    ] {
        let normalized = shape.without_integer_policy();
        assert!(shape.family == normalized.family);
        assert_eq!(shape.width, normalized.width);
        assert_eq!(shape.prim, normalized.prim);
    }
}
