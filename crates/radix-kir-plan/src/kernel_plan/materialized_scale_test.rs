use super::*;
use radix_lexer::Span;
use radix_mir::{
    MirCallee, MirFunctionId, MirPlace, MirProjection, MirStatement, MirValue, MirValueId,
};
use radix_types::{NumericWidth, Primitive, TypeTable};

#[test]
fn materialized_scale_rejects_other_destination_writes() {
    let span = Span::default();
    let mut types = TypeTable::new();
    let ty = radix_mir::MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let place = MirPlace::local(MirLocalId(2));
    let literal = MirStatement {
        kind: MirStatementKind::Assign {
            place: place.clone(),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.125))),
                ty,
                span,
            },
        },
        span,
    };
    let call = MirStatement {
        kind: MirStatementKind::Call {
            destination: Some(place.clone()),
            callee: MirCallee::Function(MirFunctionId(0)),
            args: vec![],
        },
        span,
    };
    let mut projected = literal.clone();
    if let MirStatementKind::Assign { place, .. } = &mut projected.kind {
        place.projections.push(MirProjection::VectorLane(0));
    }
    assert_eq!(
        materialized_float_literal(std::slice::from_ref(&literal), &place.base),
        Some(0.125)
    );
    assert_eq!(
        materialized_float_literal(&[literal.clone(), call], &place.base),
        None
    );
    assert_eq!(
        materialized_float_literal(&[literal.clone(), projected], &place.base),
        None
    );

    // Exercise the recognizer, not just the slot helper: only the untouched literal
    // may become the row plan's scale.
    let product = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(3))),
            call: MirRuntimeCall {
                intrinsic: radix_mir::MirIntrinsic::Collection(MirCollectionOp::TensorMul),
                args: vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(place.clone()),
                ],
                return_ty: ty,
            },
        },
        span,
    };
    let mut function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![radix_mir::MirBlock {
            id: radix_mir::MirBlockId(0),
            statements: vec![literal, product],
            terminator: radix_mir::MirTerminator {
                kind: radix_mir::MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let result = MirPlaceBase::Local(MirLocalId(3));
    assert_eq!(
        scaled_mul_input(&function, &result),
        Some((MirLocalId(0), RowSoftmaxScale::F32(0.125_f32.to_bits())))
    );
    function.blocks[0].statements.insert(
        1,
        MirStatement {
            kind: MirStatementKind::Call {
                destination: Some(place),
                callee: MirCallee::Function(MirFunctionId(0)),
                args: vec![],
            },
            span,
        },
    );
    assert_eq!(scaled_mul_input(&function, &result), None);
}
