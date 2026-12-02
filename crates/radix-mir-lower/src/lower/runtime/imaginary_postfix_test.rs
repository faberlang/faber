//! MIR building block for postfix imaginary multiplication, not yet dispatched from HIR.

use super::*;
use radix_hir::{HirId, HirParamMode};
use radix_lexer::Span;

#[test]
fn imaginary_postfix_constructs_components_and_refuses_mismatched_types() {
    for width in [NumericWidth::F32, NumericWidth::F64] {
        let mut types = TypeTable::new();
        let float = types.sized_numeric(Primitive::Float, width);
        let complex = types.complex(float);
        let integer = types.primitive(Primitive::Int);
        for input_ty in [float, complex, integer] {
            let mut builder = FunctionBuilder::new(&types);
            let id = DefId(1);
            builder.add_param(id, Symbol(1), input_ty, HirParamMode::Owned, Span::default());
            let entry = builder.fresh_block(Span::default());
            builder.switch_to(entry);
            let receiver = HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Path(id),
                ty: Some(input_ty),
                span: Span::default(),
            };
            let result = HirExpression { ty: Some(complex), ..receiver.clone() };
            let lowered = builder.lower_imaginary_postfix(&receiver, &result);
            let statements = &builder.blocks[0].statements;
            if input_ty == integer {
                assert!(lowered.is_none());
                assert!(statements.is_empty());
                continue;
            }
            assert!(lowered.is_some());
            assert_eq!(statements.len(), 2);
            let MirStatementKind::Construct { aggregate, .. } = &statements[1].kind else {
                panic!("expected complex aggregate")
            };
            assert_eq!(aggregate.kind, MirAggregateKind::Complex);
            assert_eq!(aggregate.ty, MirType::semantic(complex));
            let MirAggregateFields::Ordered(fields) = &aggregate.fields else {
                panic!("expected ordered components")
            };
            assert_eq!(fields.len(), 2);
            let param = MirPlace::local(builder.storage.params[0].local);
            let MirStatementKind::Assign { place: first_dest, .. } = &statements[0].kind else {
                panic!("expected component temporary")
            };
            let MirPlaceBase::Temp(first_temp) = first_dest.base else {
                panic!("expected temporary destination")
            };
            assert!(matches!(&fields[0], MirAggregateItem::Operand(MirOperand::Temp(temp)) if *temp == first_temp));
            if input_ty == float {
                assert!(
                    matches!(&statements[0].kind, MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(zero))), ty, .. }, .. } if *zero == 0.0 && *ty == MirType::semantic(float))
                );
                assert!(matches!(&fields[1], MirAggregateItem::Operand(MirOperand::Place(place)) if *place == param));
            } else {
                let mut re = param.clone();
                re.projections
                    .push(MirProjection::ComplexPart(radix_mir::MirComplexPart::Real));
                let mut im = param;
                im.projections
                    .push(MirProjection::ComplexPart(radix_mir::MirComplexPart::Imag));
                assert!(
                    matches!(&statements[0].kind, MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Unary { op: MirUnOp::Neg, operand: MirOperand::Place(place) }, ty, .. }, .. } if *place == im && *ty == MirType::semantic(float))
                );
                assert!(matches!(&fields[1], MirAggregateItem::Operand(MirOperand::Place(place)) if *place == re));
            }
        }
    }
}
