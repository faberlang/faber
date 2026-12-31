//! Fixed tensor coordinates use stack words only when their array does not escape.

use super::*;
use crate::abi;

fn has_symbol(object: &[u8], symbol: &str) -> bool {
    object
        .windows(symbol.len() + 1)
        .any(|window| &window[..symbol.len()] == symbol.as_bytes() && window[symbol.len()] == 0)
}

#[test]
fn fixed_coordinates_select_stack_words_and_shared_coordinates_use_lists() {
    for rank in [1, 2] {
        for op in [MirCollectionOp::TensorGet, MirCollectionOp::TensorSet] {
            for shared in [false, true] {
                let mut types = TypeTable::new();
                let integer = types.primitive(Primitive::Int);
                let extent = types.intern_index(IndexExpr::Literal(4));
                let shape = if rank == 1 {
                    extent
                } else {
                    types.intern_index(IndexExpr::Tuple(vec![extent, extent]))
                };
                let tensor = MirType::semantic(types.intern(Type::Tensor(integer, shape)));
                let coordinates = MirType::semantic(types.array(integer));
                let number = MirType::semantic(integer);
                let void = ty(&types, Primitive::Void);
                let coord_temp = MirTempId(0);
                let mut statements = vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Tensor,
                                ty: tensor,
                                fields: MirAggregateFields::Ordered(Vec::new()),
                            },
                        },
                        span: sample_span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::temp(coord_temp),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Array,
                                ty: coordinates,
                                fields: MirAggregateFields::Ordered(
                                    (0..rank)
                                        .map(|_| {
                                            MirAggregateItem::Operand(MirOperand::Constant(
                                                MirConstant::Int(0),
                                            ))
                                        })
                                        .collect(),
                                ),
                            },
                        },
                        span: sample_span(),
                    },
                ];
                for _ in 0..if shared { 2 } else { 1 } {
                    let mut args = vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Temp(coord_temp),
                    ];
                    if op == MirCollectionOp::TensorSet {
                        args.push(MirOperand::Constant(MirConstant::Int(7)));
                    }
                    statements.push(runtime_call(
                        MirIntrinsic::Collection(op),
                        args,
                        (op == MirCollectionOp::TensorGet).then(|| MirPlace::local(MirLocalId(1))),
                        if op == MirCollectionOp::TensorGet {
                            number
                        } else {
                            void
                        },
                    ));
                }
                let program = single_function(FunctionShape {
                    params: Vec::new(),
                    locals: vec![local(0, tensor), local(1, number)],
                    temps: vec![MirTemp {
                        id: coord_temp,
                        ty: coordinates,
                        span: sample_span(),
                    }],
                    statements,
                    terminator: MirTerminatorKind::Return(None),
                    return_ty: void,
                    error_ty: None,
                    is_async: false,
                    is_generator: false,
                });
                let object = emit_program(
                    &program,
                    &types,
                    &Interner::new(),
                    Some(MirFunctionId(0)),
                    ["true", "false", "none", "tuple"].map(str::to_owned),
                    &StructMeta::default(),
                )
                .expect("tensor access lowers")
                .bytes;
                let (fixed, fallback) = if op == MirCollectionOp::TensorGet {
                    (
                        abi::device::TENSOR_GET_COORDS.name,
                        abi::device::TENSOR_GET.name,
                    )
                } else {
                    (
                        abi::device::TENSOR_SET_COORDS.name,
                        abi::device::TENSOR_SET.name,
                    )
                };
                let context = format!("rank={rank}, op={op:?}, shared={shared}");
                assert_eq!(has_symbol(&object, fixed), !shared, "{context}");
                assert_eq!(has_symbol(&object, fallback), shared, "{context}");
                for symbol in [abi::LIST_NEW.name, abi::LIST_PUSH.name] {
                    assert_eq!(has_symbol(&object, symbol), shared, "{context}: {symbol}");
                }
            }
        }
    }
}
