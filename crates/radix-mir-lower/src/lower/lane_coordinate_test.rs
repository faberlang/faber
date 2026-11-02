//! Missing semantic types leave coordinate operands unchanged.

use super::*;

#[test]
fn lane_coordinate_without_semantic_type_is_not_adapted() {
    let types = TypeTable::new();
    let mut builder = FunctionBuilder::new(&types);
    let operand = MirOperand::Constant(MirConstant::Int(7));
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Error, ty: None, span: Span::default() };

    assert_eq!(builder.adapt_lane_coordinate_operand(operand.clone(), &source), operand);
}
