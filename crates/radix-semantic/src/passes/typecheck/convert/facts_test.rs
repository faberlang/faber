use super::*;

#[test]
fn symbolic_integer_facts_do_not_claim_a_width() {
    let mut types = radix_types::TypeTable::new();
    let width = types.intern_index(radix_types::IndexExpr::Param(radix_lexer::Symbol(1)));
    let signed = types.symbolic_signed(width);
    let unsigned = types.symbolic_unsigned(width);
    let signed = numeric_fact(types.get(signed)).unwrap().family;
    let unsigned = numeric_fact(types.get(unsigned)).unwrap().family;
    let bare_signed = numeric_fact(&Type::Primitive(Primitive::Signed))
        .unwrap()
        .family;
    let bare_unsigned = numeric_fact(&Type::Primitive(Primitive::Unsigned))
        .unwrap()
        .family;
    assert!(matches!(
        signed,
        NumericFactFamily::SignedInt { rank: None }
    ));
    assert!(matches!(
        unsigned,
        NumericFactFamily::UnsignedInt { rank: None }
    ));
    assert!(matches!(
        bare_signed,
        NumericFactFamily::SignedInt { rank: Some(64) }
    ));
    assert!(matches!(
        bare_unsigned,
        NumericFactFamily::UnsignedInt { rank: Some(64) }
    ));
    let small = numeric_fact(&Type::SizedNumeric(Primitive::Int, NumericWidth::U8))
        .unwrap()
        .family;
    assert!(small.integer_flows_into(bare_signed));
    assert!(!bare_unsigned.integer_flows_into(bare_signed));
    assert!(!signed.admits(bare_signed));
    assert!(!bare_signed.admits(signed));
    assert!(!unsigned.integer_flows_into(bare_signed));
    assert!(!bare_unsigned.admits(unsigned));
    assert!(signed.integer_flows_into(NumericFactFamily::Unbounded));
    assert!(unsigned.integer_flows_into(NumericFactFamily::Unbounded));
}
