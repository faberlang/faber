use crate::resident_view::{ResidentView, resident_views};
use crate::{
    MirBlock, MirBlockId, MirCollectionOp, MirFunction, MirFunctionId, MirIntrinsic, MirLocal,
    MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId,
    MirValueKind,
};
use radix_lexer::Span;
use radix_types::{Primitive, TypeTable};

fn fixture() -> MirFunction {
    let types = TypeTable::new();
    let ty = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();
    let call = |op, args, destination| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args,
                return_ty: ty,
            },
        },
        span,
    };
    let view = MirOperand::Place(MirPlace::local(MirLocalId(1)));
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: (0..2)
            .map(|id| MirLocal {
                id: MirLocalId(id),
                ty,
                name: None,
                mutable: false,
                span,
            })
            .collect(),
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                call(
                    MirCollectionOp::TensorReshape,
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    Some(MirPlace::temp(MirTempId(0))),
                ),
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                            ty,
                            span,
                        },
                    },
                    span,
                },
                call(MirCollectionOp::TensorMul, vec![view], None),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span,
    }
}

#[test]
fn resident_view_census_and_runtime_reshape_refusal() {
    let function = fixture();
    assert_eq!(
        resident_views(&function),
        vec![ResidentView {
            source: MirLocalId(0),
            temp: MirTempId(0),
            local: Some(MirLocalId(1))
        }]
    );
    let mut runtime = function.clone();
    let MirStatementKind::RuntimeCall { call, .. } = &mut runtime.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    call.args
        .push(MirOperand::Place(MirPlace::local(MirLocalId(0))));
    assert!(resident_views(&runtime).is_empty());
    let mut twice = function;
    let second = twice.blocks[0].statements[2].clone();
    twice.blocks[0].statements.push(second);
    assert!(resident_views(&twice).is_empty());
}

#[test]
fn resident_view_rejects_temp_redefinition_and_direct_plus_forward() {
    let mut redefined = fixture();
    let reshape = redefined.blocks[0].statements[0].clone();
    redefined.blocks[0].statements.push(reshape);
    assert!(resident_views(&redefined).is_empty());

    let mut escaped = fixture();
    let MirStatementKind::RuntimeCall { call, .. } = &mut escaped.blocks[0].statements[2].kind
    else {
        unreachable!()
    };
    call.args = vec![MirOperand::Temp(MirTempId(0))];
    assert!(resident_views(&escaped).is_empty());
}
