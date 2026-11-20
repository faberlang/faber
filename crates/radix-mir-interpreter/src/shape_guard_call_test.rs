//! Runner behavior for shape checks guarding calls with incompatible error carriers.

use super::*;

fn tensor_value(data: Vec<Value>, shape: Vec<i64>) -> Value {
    use crate::value::TensorValue;
    Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(data, shape))))
}

#[test]
fn tensor_shape_guard_before_nontext_try_call_ends_run_with_shape_failure() {
    use crate::host::BufferHost;
    use handroll::FxHashMap;
    use radix_lexer::{Interner, Symbol};
    use radix_mir::{
        MirBlock, MirBlockId, MirIntrinsic, MirLocal, MirParam, MirParamMode, MirRuntimeCall,
        MirShapeCheck, MirShapeExpr, MirShapeRelation, MirStatement, MirStatementKind,
        MirTerminator, MirTerminatorKind,
    };
    use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Fractus, NumericWidth::F32);
    let axis = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![axis]));
    let tensor = MirType::semantic(types.tensor_with_shape(element, shape));
    let text_id = types.primitive(Primitive::Textus);
    let mut fault_fields = FxHashMap::default();
    fault_fields.insert(Symbol(0), text_id);
    let fault = MirType::semantic(types.intern(Type::Record(fault_fields)));
    let vacuum = MirType::semantic(types.primitive(Primitive::Vacuum));
    let args = vec![
        MirOperand::Place(MirPlace::local(MirLocalId(0))),
        MirOperand::Place(MirPlace::local(MirLocalId(1))),
    ];
    let entry_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor,
                mutable: false,
                span: Span::default(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: tensor,
                mutable: false,
                span: Span::default(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: fault,
                mutable: false,
                span: Span::default(),
            },
        ],
        temps: Vec::new(),
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::TensorShapeCheck(MirShapeCheck {
                                relations: vec![MirShapeRelation {
                                    left: MirShapeExpr::TensorAxis {
                                        argument: 0,
                                        axis: 0,
                                    },
                                    right: MirShapeExpr::TensorAxis {
                                        argument: 1,
                                        axis: 0,
                                    },
                                }],
                                size_bindings: Vec::new(),
                            }),
                            args: args.clone(),
                            return_ty: vacuum,
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        destination: None,
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args,
                        ok_block: MirBlockId(1),
                        error_place: MirPlace::local(MirLocalId(2)),
                        error_block: MirBlockId(2),
                    },
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            },
        ],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let failable_callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: tensor,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: tensor,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: vacuum,
        error_ty: Some(fault),
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![entry_fn, failable_callee],
    };
    let context = MirValidationContext::new(&types);
    let interner = Interner::new();
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    let frame = runner.frames.last_mut().expect("caller frame");
    frame.seed_local(
        MirLocalId(0),
        tensor_value(vec![Value::Int(1), Value::Int(2)], vec![2]),
    );
    frame.seed_local(
        MirLocalId(1),
        tensor_value(vec![Value::Int(1), Value::Int(2), Value::Int(3)], vec![3]),
    );

    runner.run_until_depth(0);

    assert_eq!(runner.errors.len(), 1, "shape failure ends execution");
    assert_eq!(runner.errors[0].issue, "runner_tensor_shape_mismatch");
    assert_eq!(runner.return_error, None);
}
