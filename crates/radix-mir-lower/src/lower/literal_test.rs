use super::*;
use radix_types::TypeTable;

#[test]
fn bare_unsigned_literals_use_unsigned_carrier() {
    let types = TypeTable::new();
    let unsigned = types.primitive(Primitive::Unsigned);
    let signed = types.primitive(Primitive::Signed);
    let mut builder = FunctionBuilder::new(&types);
    for value in [3, 1 << 63, u64::MAX] {
        let operand = builder.lower_literal(&HirLiteral::Int(value), Some(unsigned), Span::default());
        assert!(matches!(operand, Some(MirOperand::Constant(MirConstant::UInt(v))) if v == value));
    }
    let operand = builder.lower_literal(&HirLiteral::Int(3), Some(signed), Span::default());
    assert!(matches!(operand, Some(MirOperand::Constant(MirConstant::Int(3)))));
    assert!(
        builder
            .lower_literal(&HirLiteral::Int(1 << 63), Some(signed), Span::default())
            .is_none()
    );
}
