use crate::{StructMeta, emit_program};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirIntrinsic,
    MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirProgram, MirRuntimeCall,
    MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

#[test]
fn axis_concat_clif_lowers_to_real_bridge_calls() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let d3 = types.intern_index(IndexExpr::Literal(3));
    let d6 = types.intern_index(IndexExpr::Literal(6));
    let tensor_ty = MirType::semantic(types.intern(Type::Tensor(f32_ty, d3)));
    let concat_ty = MirType::semantic(types.intern(Type::Tensor(f32_ty, d6)));

    let span = Span::default();
    let p0 = MirLocalId(0);
    let p1 = MirLocalId(1);
    let out = MirLocalId(2);
    let sliced = MirLocalId(3);

    let func = MirFunction {
        id: MirFunctionId(0),
        name: Some(interner.intern("axis_concat_bridge")),
        source: None,
        params: vec![
            MirParam {
                local: p0,
                name: Some(interner.intern("p0")),
                ty: tensor_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: p1,
                name: Some(interner.intern("p1")),
                ty: tensor_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: p0,
                name: Some(interner.intern("p0")),
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: p1,
                name: Some(interner.intern("p1")),
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: out,
                name: Some(interner.intern("out")),
                ty: concat_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: sliced,
                name: Some(interner.intern("sliced")),
                ty: tensor_ty,
                mutable: true,
                span,
            },
        ],
        temps: Vec::new(),
        return_ty: tensor_ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(out)),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorConcat),
                            args: vec![
                                MirOperand::Constant(MirConstant::Int(1)),
                                MirOperand::Place(MirPlace::local(p0)),
                                MirOperand::Place(MirPlace::local(p1)),
                            ],
                            return_ty: concat_ty,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(sliced)),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSliceAxis),
                            args: vec![
                                MirOperand::Constant(MirConstant::Int(1)),
                                MirOperand::Constant(MirConstant::Int(0)),
                                MirOperand::Place(MirPlace::local(out)),
                                MirOperand::Place(MirPlace::local(p0)),
                                MirOperand::Place(MirPlace::local(p1)),
                            ],
                            return_ty: tensor_ty,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(sliced)))),
                span,
            },
            span,
        }],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let program = MirProgram {
        functions: vec![func],
        ..MirProgram::default()
    };

    let _compiled = emit_program(
        &program,
        &types,
        &interner,
        None,
        [String::new(), String::new(), String::new(), String::new()],
        &StructMeta::default(),
    )
    .expect("CLIF emit_program should succeed");
}
