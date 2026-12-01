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
