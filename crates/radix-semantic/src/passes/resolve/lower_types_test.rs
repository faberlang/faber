use super::*;
use radix_types::{IndexExpr, NumericWidth};

#[test]
fn validate_param_int_indices_concrete_and_symbolic() {
    let mut types = TypeTable::new();
    for (bits, signed, expected) in [
        (2, true, NumericWidth::SignedBits(2)),
        (1, false, NumericWidth::UnsignedBits(1)),
        (64, true, NumericWidth::I64),
        (64, false, NumericWidth::U64),
    ] {
        let index = types.intern_index(IndexExpr::Literal(bits));
        let ty = validate_param_int_indices(index, signed, &mut types)
            .unwrap()
            .unwrap();
        assert_eq!(types.get(ty), &Type::SizedNumeric(Primitive::Int, expected));
        assert_eq!(ty, types.sized_numeric(Primitive::Int, expected));
    }
    for (bits, signed) in [(1, true), (0, false), (65, false), (u64::MAX, true)] {
        let index = types.intern_index(IndexExpr::Literal(bits));
        assert_eq!(
            validate_param_int_indices(index, signed, &mut types),
            Err("param_int_invalid_width")
        );
    }
    let base = types.intern_index(IndexExpr::Literal(32));
    let sixty_four = types.intern_index(IndexExpr::Affine { base, offset: 32 });
    let ty = validate_param_int_indices(sixty_four, false, &mut types)
        .unwrap()
        .unwrap();
    assert_eq!(
        types.get(ty),
        &Type::SizedNumeric(Primitive::Int, NumericWidth::U64)
    );
    let non_integral = types.intern_index(IndexExpr::Divide {
        numerator: base,
        divisor: 3,
    });
    assert_eq!(
        validate_param_int_indices(non_integral, false, &mut types),
        Err("param_int_invalid_width")
    );
    let param = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(10)));
    let affine = types.intern_index(IndexExpr::Affine {
        base: param,
        offset: 1,
    });
    assert_eq!(
        validate_param_int_indices(affine, false, &mut types),
        Ok(None)
    );
    let runtime = types.intern_index(IndexExpr::Runtime(
        radix_types::RuntimeExtentId::ScalarParameter { parameter: 0 },
    ));
    let nested_runtime = types.intern_index(IndexExpr::Affine {
        base: runtime,
        offset: 1,
    });
    assert_eq!(
        validate_param_int_indices(nested_runtime, true, &mut types),
        Err("param_int_extent_not_static")
    );
}

#[test]
fn lower_param_int_extent_building_block() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    for (bits, signed, expected) in [
        (2, true, NumericWidth::SignedBits(2)),
        (1, false, NumericWidth::UnsignedBits(1)),
        (64, true, NumericWidth::I64),
        (64, false, NumericWidth::U64),
    ] {
        let ty =
            lower_param_int_type_expr(&ShapeExpr::Literal(bits), signed, &resolver, &mut types)
                .ok()
                .flatten()
                .expect("concrete integer type");
        assert_eq!(types.get(ty), &Type::SizedNumeric(Primitive::Int, expected));
    }
    for (bits, signed) in [(1, true), (65, false)] {
        assert!(matches!(
            lower_param_int_type_expr(&ShapeExpr::Literal(bits), signed, &resolver, &mut types),
            Err(TypeLowerError::Issue("param_int_invalid_width"))
        ));
    }
    assert!(matches!(
        lower_param_int_type_expr(&ShapeExpr::Infer, false, &resolver, &mut types),
        Err(TypeLowerError::Issue("param_int_extent_not_static"))
    ));
    let arithmetic = ShapeExpr::Add(Box::new(ShapeExpr::Literal(32)), 32);
    let ty = lower_param_int_type_expr(&arithmetic, false, &resolver, &mut types)
        .ok()
        .flatten()
        .expect("folded integer type");
    assert_eq!(
        types.get(ty),
        &Type::SizedNumeric(Primitive::Int, NumericWidth::U64)
    );
}
