//! Pin dense loop selection independently of its observable tensor results.
use super::*;
use crate::abi;

fn has_symbol(object: &[u8], symbol: &str) -> bool {
    object
        .windows(symbol.len() + 1)
        .any(|w| &w[..symbol.len()] == symbol.as_bytes() && w[symbol.len()] == 0)
}

fn fixture(call: bool) -> (MirProgram, TypeTable) {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let int = types.primitive(Primitive::Int);
    let axis = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![axis, axis]));
    let tensor = MirType::semantic(types.intern(Type::Tensor(float, shape)));
    let coords = MirType::semantic(types.array(int));
    let number = MirType::semantic(float);
    let integer = MirType::semantic(int);
    let boolean = ty(&types, Primitive::Bool);
    let void = ty(&types, Primitive::Void);
    let place = |n| MirPlace::local(MirLocalId(n));
    let operand = |n| MirOperand::Place(place(n));
    let coord = |n| MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(n)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: coords,
                fields: MirAggregateFields::Ordered(vec![
                    MirAggregateItem::Operand(operand(2)),
                    MirAggregateItem::Operand(operand(3)),
                ]),
            },
        },
        span: sample_span(),
    };
    let mut body = vec![
        coord(0),
        runtime_call(
            MirIntrinsic::Collection(MirCollectionOp::TensorGet),
            vec![operand(0), MirOperand::Temp(MirTempId(0))],
            Some(place(1)),
            number,
        ),
    ];
    if call {
        body.push(MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(2)),
                args: vec![],
            },
            span: sample_span(),
        });
    }
    body.extend([
        MirStatement {
            kind: MirStatementKind::Assign {
                place: place(1),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: operand(1),
                        rhs: MirOperand::Constant(MirConstant::Float(1.0)),
                    },
                    ty: number,
                    span: sample_span(),
                },
            },
            span: sample_span(),
        },
        coord(1),
        runtime_call(
            MirIntrinsic::Collection(MirCollectionOp::TensorSet),
            vec![operand(0), MirOperand::Temp(MirTempId(1)), operand(1)],
            None,
            void,
        ),
    ]);
    let params = [tensor, number, integer, integer, boolean]
        .into_iter()
        .enumerate()
        .map(|(i, ty)| MirParam {
            local: MirLocalId(i as u32),
            name: None,
            ty,
            mode: MirParamMode::Owned,
            span: sample_span(),
        })
        .collect();
    let mut program = single_function(FunctionShape {
        params,
        locals: vec![
            local(0, tensor),
            local(1, number),
            local(2, integer),
            local(3, integer),
            local(4, boolean),
        ],
        temps: (0..2)
            .map(|i| MirTemp {
                id: MirTempId(i),
                ty: coords,
                span: sample_span(),
            })
            .collect(),
        statements: vec![],
        terminator: MirTerminatorKind::Goto(MirBlockId(1)),
        return_ty: void,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let block = |id, statements, kind| MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: MirTerminator {
            kind,
            span: sample_span(),
        },
        span: sample_span(),
    };
    program.functions[0].blocks.extend([
        block(
            1,
            vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: place(4),
                    value: MirValue {
                        id: MirValueId(1),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Lt,
                            lhs: operand(2),
                            rhs: MirOperand::Constant(MirConstant::Int(2)),
                        },
                        ty: boolean,
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            }],
            MirTerminatorKind::Branch {
                condition: operand(4),
                then_block: MirBlockId(2),
                else_block: MirBlockId(4),
            },
        ),
        block(2, body, MirTerminatorKind::Goto(MirBlockId(3))),
        block(
            3,
            vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: place(2),
                    value: MirValue {
                        id: MirValueId(2),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: operand(2),
                            rhs: MirOperand::Constant(MirConstant::Int(1)),
                        },
                        ty: integer,
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            }],
            MirTerminatorKind::Goto(MirBlockId(1)),
        ),
        block(4, vec![], MirTerminatorKind::Return(None)),
    ]);
    if call {
        let mut callee = single_function(FunctionShape {
            params: vec![],
            locals: vec![],
            temps: vec![],
            statements: vec![],
            terminator: MirTerminatorKind::Return(None),
            return_ty: void,
            error_ty: None,
            is_async: false,
            is_generator: false,
        })
        .functions
        .remove(0);
        callee.id = MirFunctionId(2);
        program.functions.push(callee);
    }
    program.functions[0].id = MirFunctionId(1);
    let mut entry = single_function(FunctionShape {
        params: vec![],
        locals: vec![
            local(0, tensor),
            local(1, number),
            local(2, integer),
            local(3, integer),
            local(4, boolean),
        ],
        temps: vec![],
        statements: vec![MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(1)),
                args: (0..5).map(operand).collect(),
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: void,
        error_ty: None,
        is_async: false,
        is_generator: false,
    })
    .functions
    .remove(0);
    entry.id = MirFunctionId(0);
    program.functions.insert(0, entry);
    (program, types)
}

#[test]
fn dense_loop_dispatch() {
    for call in [false, true] {
        let (program, types) = fixture(call);
        let interner = Interner::new();
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let (object, ir) = with_captured_ir(|| lower_program(&input).expect("loop lowers"));
        assert_eq!(
            has_symbol(&object, abi::device::TENSOR_F64_LOOP_BASE.name),
            !call,
            "{ir:?}"
        );
        if call {
            assert!(has_symbol(&object, abi::device::TENSOR_GET_COORDS.name));
            assert!(has_symbol(&object, abi::device::TENSOR_SET_COORDS.name));
        } else {
            assert!(!has_symbol(
                &object,
                abi::device::TENSOR_TRY_ADD_F64_COORDS.name
            ));
            let ir = ir.join("\n");
            assert!(ir.contains("load.f64"), "{ir}");
            // The direct store uses an address computed in its non-cold fast
            // block, rather than a stack store for the loop-base shape.
            let direct_store = ir.split("\n\n").any(|block| {
                if block
                    .lines()
                    .next()
                    .is_none_or(|header| header.contains("cold"))
                {
                    return false;
                }
                let lines: Vec<_> = block.lines().map(str::trim).collect();
                lines.windows(2).any(|pair| {
                    let Some((ptr, expression)) = pair[0].split_once(" = iadd.i64 ") else {
                        return false;
                    };
                    expression.contains(',')
                        && pair[1]
                            .strip_prefix("store.f64 ")
                            .and_then(|store| store.split_once(", "))
                            .is_some_and(|(_, address)| address == ptr)
                })
            });
            assert!(direct_store, "{ir}");
        }
    }
}
