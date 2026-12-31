//! Companion unit tests for tensor collection lowering helpers and decline paths.

use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirIntrinsic,
    MirLocal, MirLocalId, MirOperand, MirPlace, MirProgram, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

use crate::StructMeta;
use crate::capability::DeviceRoute;
use crate::lower::{FunctionLower, ProgramInput, lower_program};

#[test]
fn element_is_decimal_matches_only_d64() {
    let mut types = TypeTable::new();
    let d64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::D64));
    let i64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64));
    let f64_ty = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F64));
    let int_ty = types.primitive(Primitive::Int);

    assert!(FunctionLower::element_is_decimal(&types, d64_ty));
    assert!(!FunctionLower::element_is_decimal(&types, i64_ty));
    assert!(!FunctionLower::element_is_decimal(&types, f64_ty));
    assert!(!FunctionLower::element_is_decimal(&types, int_ty));
}

fn tensor_call_program(
    locals: Vec<MirLocal>,
    destination: Option<MirPlace>,
    op: MirCollectionOp,
    args: Vec<MirOperand>,
    call_return_ty: MirType,
    unit_ty: MirType,
) -> MirProgram {
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals,
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(op),
                            args,
                            return_ty: call_return_ty,
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: unit_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

#[test]
fn decimal_tensor_sum_declines_with_named_slug() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));
    let d64_id = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::D64));
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = MirType::semantic(types.intern(Type::Tensor(d64_id, shape)));
    let local = MirLocalId(0);
    let out = MirLocalId(1);
    let program = tensor_call_program(
        vec![
            MirLocal {
                id: local,
                name: None,
                ty: tensor_ty,
                mutable: false,
                span: Span::default(),
            },
            MirLocal {
                id: out,
                name: None,
                ty: MirType::semantic(d64_id),
                mutable: true,
                span: Span::default(),
            },
        ],
        Some(MirPlace::local(out)),
        MirCollectionOp::Sum,
        vec![MirOperand::Place(MirPlace::local(local))],
        MirType::semantic(d64_id),
        unit_ty,
    );
    let route = DeviceRoute::default();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let error = lower_program(&input).expect_err("d64 tensor sum must decline");
    assert_eq!(error.slug, Some("clif_decimal_tensor_sum_not_yet"));
}

#[test]
fn tensor_create_without_destination_declines_without_panicking() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));
    let f64_id = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = MirType::semantic(types.intern(Type::Tensor(f64_id, shape)));
    let int_id = types.primitive(Primitive::Int);
    let shape_list_ty = MirType::semantic(types.array(int_id));
    let shape_local = MirLocalId(0);
    let program = tensor_call_program(
        vec![MirLocal {
            id: shape_local,
            name: None,
            ty: shape_list_ty,
            mutable: false,
            span: Span::default(),
        }],
        None,
        MirCollectionOp::TensorCreate,
        vec![
            MirOperand::Constant(MirConstant::Unit),
            MirOperand::Constant(MirConstant::Float(0.0)),
            MirOperand::Place(MirPlace::local(shape_local)),
        ],
        tensor_ty,
        unit_ty,
    );
    let route = DeviceRoute::default();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let error = lower_program(&input).expect_err("tensor create without destination must decline");
    assert_eq!(error.shape, "tensor create without destination");
}

/// A bare-`fractus` receiver filled from a float constant lowers in both destination
/// modes: the constant is never a tensor or vector fill source, so it is the scalar
/// mode without a storage slot to consult. The bound fill binds a fresh result; the
/// dropped fill keeps the receiver's mutation mode.
#[test]
fn tensor_fill_row_broadcast_constant_scalar_operand_lowers_both_modes() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));
    let float_id = types.primitive(Primitive::Float);
    let row = types.intern_index(IndexExpr::Literal(2));
    let column = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![row, column]));
    let tensor_ty = MirType::semantic(types.intern(Type::Tensor(float_id, shape)));
    let receiver = MirLocalId(0);
    let out = MirLocalId(1);
    let locals = |out_bound: bool| {
        let mut locals = vec![MirLocal {
            id: receiver,
            name: None,
            ty: tensor_ty,
            mutable: false,
            span: Span::default(),
        }];
        if out_bound {
            locals.push(MirLocal {
                id: out,
                name: None,
                ty: tensor_ty,
                mutable: true,
                span: Span::default(),
            });
        }
        locals
    };
    for (mode, destination) in [("bound", true), ("dropped", false)] {
        let program = tensor_call_program(
            locals(destination),
            destination.then(|| MirPlace::local(out)),
            MirCollectionOp::TensorFill,
            vec![
                MirOperand::Place(MirPlace::local(receiver)),
                MirOperand::Constant(MirConstant::Float(7.5)),
            ],
            tensor_ty,
            unit_ty,
        );
        let route = DeviceRoute::default();
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: Some(&route),
        };
        lower_program(&input)
            .unwrap_or_else(|error| panic!("{mode} constant scalar fill must lower: {error:?}"));
    }
}

#[test]
fn param_decimal_tensor_get_and_index_projection_use_scaled_decoder() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));
    let dec_width = NumericWidth::decimal_bits(32, 2).expect("decimal[32, 2]");
    let dec_id = types.sized_numeric(Primitive::Int, dec_width);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = MirType::semantic(types.intern(Type::Tensor(dec_id, shape)));
    let i64_id = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let list_ty = MirType::semantic(types.intern(Type::Array(i64_id)));
    let tensor_local = MirLocalId(0);
    let coords_local = MirLocalId(1);
    let get_out = MirLocalId(2);
    let proj_out = MirLocalId(3);
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![
                MirLocal {
                    id: tensor_local,
                    name: None,
                    ty: tensor_ty,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: coords_local,
                    name: None,
                    ty: list_ty,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: get_out,
                    name: None,
                    ty: MirType::semantic(dec_id),
                    mutable: true,
                    span: Span::default(),
                },
                MirLocal {
                    id: proj_out,
                    name: None,
                    ty: MirType::semantic(dec_id),
                    mutable: true,
                    span: Span::default(),
                },
            ],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(get_out)),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                                args: vec![
                                    MirOperand::Place(MirPlace::local(tensor_local)),
                                    MirOperand::Place(MirPlace::local(coords_local)),
                                ],
                                return_ty: MirType::semantic(dec_id),
                            },
                        },
                        span: Span::default(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(proj_out),
                            value: radix_mir::MirValue {
                                id: radix_mir::MirValueId(0),
                                kind: radix_mir::MirValueKind::Operand(MirOperand::Place(
                                    MirPlace {
                                        base: radix_mir::MirPlaceBase::Local(tensor_local),
                                        projections: vec![radix_mir::MirProjection::Index(
                                            MirOperand::Constant(MirConstant::Int(0)),
                                        )],
                                    },
                                )),
                                ty: MirType::semantic(dec_id),
                                span: Span::default(),
                            },
                        },
                        span: Span::default(),
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: unit_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let route = DeviceRoute::default();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let bytes = lower_program(&input).expect("decimal[32, 2] tensor reads lower");
    let scaled_sym = crate::abi::DEC_STORED_SCALED.name.as_bytes();
    assert!(
        bytes.windows(scaled_sym.len()).any(|w| w == scaled_sym),
        "missing {}",
        crate::abi::DEC_STORED_SCALED.name
    );
    let mut exact_d64_sym = crate::abi::DEC_STORED.name.as_bytes().to_vec();
    exact_d64_sym.push(0);
    assert!(
        !bytes
            .windows(exact_d64_sym.len())
            .any(|w| w == exact_d64_sym.as_slice()),
        "decimal[32, 2] tensor reads must not call scale-8 {}",
        crate::abi::DEC_STORED.name
    );
}

/// A sparse coordinate store is its own operation: its bounds check raises the
/// sparse contract text, while a dense store keeps the shared runtime setter's
/// dense text. Both still call the same store symbol.
#[test]
fn sparse_set_checks_coordinates_with_the_sparse_contract_text() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));
    let int_id = types.primitive(Primitive::Int);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let index_ty = MirType::semantic(types.array(int_id));
    let sparse_ty = MirType::semantic(types.intern(Type::Sparse(int_id, shape)));
    let dense_ty = MirType::semantic(types.intern(Type::Tensor(int_id, shape)));
    for (op, receiver_ty, sparse) in [
        (MirCollectionOp::SparseSet, sparse_ty, true),
        (MirCollectionOp::TensorSet, dense_ty, false),
    ] {
        let receiver = MirLocalId(0);
        let index = MirLocalId(1);
        let program = tensor_call_program(
            vec![
                MirLocal {
                    id: receiver,
                    name: None,
                    ty: receiver_ty,
                    mutable: true,
                    span: Span::default(),
                },
                MirLocal {
                    id: index,
                    name: None,
                    ty: index_ty,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            None,
            op,
            vec![
                MirOperand::Place(MirPlace::local(receiver)),
                MirOperand::Place(MirPlace::local(index)),
                MirOperand::Constant(MirConstant::Int(1)),
            ],
            unit_ty,
            unit_ty,
        );
        let route = DeviceRoute::default();
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: Some(&route),
        };
        let bytes =
            lower_program(&input).unwrap_or_else(|error| panic!("{op:?} must lower: {error:?}"));
        let embeds = |needle: &str| {
            let needle = needle.as_bytes();
            bytes.windows(needle.len()).any(|window| window == needle)
        };
        assert!(
            embeds(crate::abi::device::TENSOR_SET.name),
            "{op:?} must store through {}",
            crate::abi::device::TENSOR_SET.name
        );
        // A sparse check reads the rank and each extent directly; materializing the
        // shape list would allocate one fresh arena list per store.
        assert_eq!(
            embeds(crate::abi::device::TENSOR_RANK.name),
            sparse,
            "{op:?} rank"
        );
        assert_eq!(
            embeds(crate::abi::device::TENSOR_EXTENT.name),
            sparse,
            "{op:?} extent"
        );
        let mut shape_sym = crate::abi::device::TENSOR_SHAPE.name.as_bytes().to_vec();
        shape_sym.push(0);
        assert!(
            !bytes
                .windows(shape_sym.len())
                .any(|w| w == shape_sym.as_slice()),
            "{op:?} must not materialize the shape list"
        );
        for message in [
            radix_runtime_contract::sparsa::ERR_RANK_MISMATCH,
            radix_runtime_contract::sparsa::ERR_NEGATIVE_INDEX,
            radix_runtime_contract::sparsa::ERR_INDEX_OUT_OF_BOUNDS,
        ] {
            assert_eq!(embeds(message), sparse, "{op:?} and {message:?}");
        }
    }
}
