use super::*;
use radix_types::{IndexExpr, NumericWidth};

#[test]
fn symbolic_integer_families_are_host_only_but_concrete_widths_are_not() {
    let mut types = TypeTable::new();
    let width = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(1)));
    let signed = types.symbolic_signed(width);
    let unsigned = types.symbolic_unsigned(width);
    let nested = types.option(unsigned);
    let concrete = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let facts = ModuleFacts::default();
    assert_eq!(
        host_only_family(signed, &types, &facts),
        Some(FAMILY_SIGNED)
    );
    assert_eq!(
        host_only_family(nested, &types, &facts),
        Some(FAMILY_UNSIGNED)
    );
    assert_eq!(host_only_family(concrete, &types, &facts), None);
}

#[test]
fn bare_and_symbolic_decimal_families_are_host_only_but_concrete_decimals_are_not() {
    let mut types = TypeTable::new();
    let w = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(1)));
    let s = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(2)));
    let bare = types.primitive(Primitive::Decimal);
    let symbolic = types.symbolic_decimal(w, s);
    let d64 = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let d32_2 = types.sized_numeric(
        Primitive::Int,
        NumericWidth::decimal_bits(32, 2).expect("valid"),
    );
    let facts = ModuleFacts::default();
    assert_eq!(host_only_family(bare, &types, &facts), Some(FAMILY_DECIMAL));
    assert_eq!(
        host_only_family(symbolic, &types, &facts),
        Some(FAMILY_DECIMAL)
    );
    assert_eq!(host_only_family(d64, &types, &facts), None);
    assert_eq!(host_only_family(d32_2, &types, &facts), None);
}

#[test]
fn allocating_family_skips_device_only_restrictions_and_finds_later_members() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let signed = types.primitive(Primitive::Signed);
    let unsigned = types.primitive(Primitive::Unsigned);
    let float = types.primitive(Primitive::Float);
    let text = types.primitive(Primitive::String);
    let atomic = types.atomic(int);
    let list = types.array(int);
    let inf = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let saturated = types.intern(Type::PolicyFloat(
        FloatPolicy::Saturating,
        NumericWidth::F32,
    ));
    let ranged = types.ranged_float(FloatPolicy::Trapping, NumericWidth::F32, 0.0, 1.0, false);
    let unbounded_list = types.ranged_array(int, 1, None);
    let bounded_list = types.ranged_array(int, 1, Some(8));
    let nested = types.tuple(vec![int, atomic, text]);
    let cap = types.intern_index(IndexExpr::Literal(8));
    let bounded_text = types.bounded_textus(cap);
    let bounded_bytes = types.bounded_octeti(cap);
    let facts = ModuleFacts::default();
    for ty in [
        int,
        signed,
        unsigned,
        float,
        atomic,
        saturated,
        ranged,
        bounded_text,
        bounded_bytes,
        bounded_list,
    ] {
        assert_eq!(allocating_family(ty, &types, &facts), None);
    }
    assert_eq!(
        allocating_family(text, &types, &facts),
        Some(Primitive::String.canonical_name())
    );
    assert_eq!(
        allocating_family(list, &types, &facts),
        Some(CollectionKind::List.canonical_name())
    );
    assert_eq!(allocating_family(inf, &types, &facts), Some(FAMILY_INF));
    assert_eq!(
        allocating_family(unbounded_list, &types, &facts),
        Some(FAMILY_UNBOUNDED_LIST_SIZE)
    );
    assert_eq!(
        allocating_family(nested, &types, &facts),
        Some(Primitive::String.canonical_name())
    );
    assert_eq!(host_only_family(nested, &types, &facts), Some(FAMILY_INT));
}
