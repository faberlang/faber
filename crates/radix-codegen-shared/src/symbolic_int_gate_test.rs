use super::*;
use radix_lexer::Interner;
use radix_types::{IndexExpr, Primitive};

#[test]
fn rooted_symbolic_integers_ignore_unused_and_follow_nested_types() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let width = types.intern_index(IndexExpr::Param(interner.intern("W")));
    let signed = types.symbolic_signed(width);
    let unsigned = types.symbolic_unsigned(width);
    let plain = types.primitive(Primitive::Int);
    assert_eq!(symbolic_int_in_types(&types, []), None);
    assert_eq!(symbolic_int_in_types(&types, [plain]), None);
    assert_eq!(symbolic_int_in_types(&types, [signed]), Some("signed[W]"));
    assert_eq!(
        symbolic_int_in_types(&types, [unsigned]),
        Some("unsigned[W]")
    );
    let array = types.intern(Type::Array(unsigned));
    let nested = types.intern(Type::Option(array));
    assert_eq!(symbolic_int_in_types(&types, [nested]), Some("unsigned[W]"));
    let mapping = types.intern(Type::Map(plain, signed));
    assert_eq!(symbolic_int_in_types(&types, [mapping]), Some("signed[W]"));
    let tuple = types.intern(Type::Tuple(vec![plain, nested]));
    assert_eq!(symbolic_int_in_types(&types, [tuple]), Some("unsigned[W]"));
}
