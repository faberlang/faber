use crate::{
    ExplicitSize, IndexExpr, TypeTable, evaluate_index_dimension, parse_assoc_size,
    parse_explicit_size, spell_assoc_size, spell_explicit_size,
};

#[test]
fn assoc_size_projection_roundtrip() {
    let pairs = [
        ("M", "D"),
        ("a_b", "c"),
        ("a", "b_c"),
        ("猫_é", "δ_🐈"),
        ("", ""),
        ("a:b", "c\0d"),
    ];
    let encoded: Vec<_> = pairs.iter().map(|(a, b)| spell_assoc_size(a, b)).collect();
    for (i, ((base, member), spelling)) in pairs.iter().zip(&encoded).enumerate() {
        assert_eq!(parse_assoc_size(spelling), Some((*base, *member)));
        assert!(!encoded[..i].contains(spelling));
        let outer = spell_explicit_size(spelling);
        let Some(ExplicitSize::Name(operand)) = parse_explicit_size(&outer) else {
            panic!("expected name")
        };
        assert_eq!(parse_assoc_size(operand), Some((*base, *member)));
    }
    for invalid in [
        "M",
        "M.D",
        "a::b",
        "via x",
        "magnitudo M",
        "\0assoc_size:01:1:ab",
        "\0assoc_size:1:1:猫",
        "\0assoc_size:1:2:ab",
        "\0assoc_size:1:1:abc",
        "\0assoc_size:x:1:ab",
        "\0assoc_size:1:1",
        "\0assoc_size:184467440737095516160:1:a",
    ] {
        assert_eq!(parse_assoc_size(invalid), None, "{invalid:?}");
    }
    assert_eq!(
        parse_explicit_size(&spell_explicit_size("4")),
        Some(ExplicitSize::Natural(4))
    );
    assert_eq!(
        parse_explicit_size(&spell_explicit_size("[2, 3]")),
        Some(ExplicitSize::Shape(vec![2, 3]))
    );
    assert_eq!(
        parse_explicit_size(&spell_explicit_size("name")),
        Some(ExplicitSize::Name("name"))
    );
}

#[test]
fn assoc_size_projection_symbolic_dimension() {
    let mut interner = radix_lexer::Interner::new();
    let symbol = interner.intern(&spell_assoc_size("M", "D"));
    let mut types = TypeTable::new();
    let index = types.intern_index(IndexExpr::Param(symbol));
    assert_eq!(evaluate_index_dimension(index, &types), Ok(None));
}
