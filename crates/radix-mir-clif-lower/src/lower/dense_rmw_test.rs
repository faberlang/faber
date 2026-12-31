//! Guard the dense tensor read/add/write lowering, including its cold replay.

use crate::abi;
use crate::{StructMeta, emit_program};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirIntrinsic, MirLocal,
    MirLocalId, MirOperand, MirPlace, MirProgram, MirRuntimeCall, MirStatement, MirStatementKind,
    MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId,
    MirValueKind,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

#[test]
fn dense_f64_add_emits_fused_call_only_for_matching_coordinates() {
    for differing in [false, true] {
        let mut types = TypeTable::new();
        let float = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F64));
        let elem = MirType::semantic(float);
        let int = types.primitive(Primitive::Int);
        let coords = MirType::semantic(types.array(int));
        let extent = types.intern_index(IndexExpr::Literal(8));
        let shape = types.intern_index(IndexExpr::Tuple(vec![extent, extent]));
        let tensor = MirType::semantic(types.intern(Type::Tensor(float, shape)));
        let void = MirType::semantic(types.primitive(Primitive::Void));
        let span = Span::default();
        let coord = |id, second| MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::temp(MirTempId(id)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: coords,
                    fields: MirAggregateFields::Ordered(
                        [1, second]
                            .into_iter()
                            .map(|n| {
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(n)))
                            })
                            .collect(),
                    ),
                },
            },
            span,
        };
        let receiver = MirOperand::Place(MirPlace::local(MirLocalId(0)));
        let temp = |id| MirOperand::Temp(MirTempId(id));
        let call = |op, args, destination, return_ty| MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(op),
                    args,
                    return_ty,
                },
            },
            span,
        };
        let statements = vec![
            coord(0, 2),
            coord(1, if differing { 3 } else { 2 }),
            call(
                MirCollectionOp::TensorGet,
                vec![receiver.clone(), temp(0)],
                Some(MirPlace::temp(MirTempId(2))),
                elem,
            ),
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(3)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(1.0))),
                        ty: elem,
                        span,
                    },
                },
                span,
            },
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(4)),
                    value: MirValue {
                        id: MirValueId(1),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: temp(2),
                            rhs: temp(3),
                        },
                        ty: elem,
                        span,
                    },
                },
                span,
            },
            call(
                MirCollectionOp::TensorSet,
                vec![receiver, temp(1), temp(4)],
                None,
                void,
            ),
        ];
        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: tensor,
                    mutable: true,
                    span,
                }],
                temps: (0..5)
                    .map(|id| MirTemp {
                        id: MirTempId(id),
                        ty: if id < 2 { coords } else { elem },
                        span,
                    })
                    .collect(),
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements,
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span,
                    },
                    span,
                }],
                return_ty: void,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span,
            }],
        };
        let (object, ir) = crate::lower::lower_test::with_captured_ir(|| {
            emit_program(
                &program,
                &types,
                &Interner::new(),
                Some(MirFunctionId(0)),
                ["true", "false", "none", "tuple"].map(str::to_owned),
                &StructMeta::default(),
            )
            .expect("lower tensor update")
            .bytes
        });
        let has = |name: &str| {
            object
                .windows(name.len() + 1)
                .any(|w| &w[..name.len()] == name.as_bytes() && w[name.len()] == 0)
        };
        assert_eq!(has(abi::device::TENSOR_TRY_ADD_F64_COORDS.name), !differing);
        if !differing {
            assert!(
                has(abi::device::TENSOR_GET_COORDS.name),
                "cold replay must retain the read"
            );
            let text = &ir[0];
            // CLIF prints imported functions as fnN/u0:N rather than symbol names.
            // The two runtime signatures uniquely distinguish these imports in this function.
            let function_for = |signature: &str| {
                let sig = text
                    .lines()
                    .find(|line| line.contains(signature))
                    .expect("runtime signature")
                    .trim()
                    .split_whitespace()
                    .next()
                    .unwrap();
                text.lines()
                    .find(|line| line.trim().starts_with("fn") && line.trim().ends_with(sig))
                    .expect("runtime import")
                    .trim()
                    .split_whitespace()
                    .next()
                    .unwrap()
                    .to_owned()
            };
            let fused = function_for("i64, i64, i64, i64, f64) -> i32");
            let get = function_for("i64, i64, i64, i64) -> i64");
            let fused_call = format!("call {fused}(");
            let get_call = format!("call {get}(");
            let call_pos = text.find(&fused_call).expect("fused runtime is called");
            let branch = text[call_pos..]
                .lines()
                .find(|line| line.contains("brif "))
                .expect("fused result branches");
            let fallback = branch
                .split(',')
                .nth(2)
                .expect("fallback target")
                .trim()
                .split_whitespace()
                .next()
                .unwrap();
            let cold_header = format!("{fallback} cold:");
            let cold = text.find(&cold_header).expect("fallback is cold");
            let after_cold = text[cold + cold_header.len()..]
                .find("\nblock")
                .map(|n| cold + cold_header.len() + n)
                .expect("block after fallback");
            assert!(
                text[cold..after_cold].contains(&get_call),
                "fallback must replay get: {text}"
            );
            assert!(
                !text[..cold].contains(&get_call) && !text[after_cold..].contains(&get_call),
                "get must not occur outside fallback: {text}"
            );
        }
    }
}
