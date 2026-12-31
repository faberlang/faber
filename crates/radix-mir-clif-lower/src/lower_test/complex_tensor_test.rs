//! CLIF lowering tests for complex tensor edge operations.

use super::*;

#[test]
fn complex_tensor_kind_refuses_half_width_components() {
    let mut types = TypeTable::new();
    for (width, expected) in [
        (NumericWidth::F16, None),
        (NumericWidth::BF16, None),
        (
            NumericWidth::F32,
            Some(crate::abi::device::TENSOR_KIND_CF32),
        ),
        (
            NumericWidth::F64,
            Some(crate::abi::device::TENSOR_KIND_CF64),
        ),
    ] {
        let component = types.sized_numeric(Primitive::Float, width);
        let complex = types.complex(component);
        assert_eq!(
            crate::lower::tensor_kind_code(&types, complex),
            expected,
            "{width:?}"
        );
    }
}

#[test]
fn complex_tensor_glyph_lifts_lower_under_a_complex_kind() {
    let mut types = TypeTable::new();
    let shape = types.intern_index(IndexExpr::Literal(2));
    let float = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let complex = types.complex(float);
    let tensor = MirType::semantic(types.intern(Type::Tensor(complex, shape)));
    for op in [MirCollectionOp::TensorMul, MirCollectionOp::TensorDiv] {
        let mut program = single_function(FunctionShape {
            params: vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: tensor,
                    mode: MirParamMode::Owned,
                    span: sample_span(),
                },
                MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty: tensor,
                    mode: MirParamMode::Owned,
                    span: sample_span(),
                },
            ],
            locals: vec![local(0, tensor), local(1, tensor), local(2, tensor)],
            temps: Vec::new(),
            statements: vec![runtime_call(
                MirIntrinsic::Collection(op),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                Some(MirPlace::local(MirLocalId(2))),
                tensor,
            )],
            terminator: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                MirLocalId(2),
            )))),
            return_ty: tensor,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        // The entry body is the operation itself: an entry function takes no parameters, so the
        // operands are its own locals and the bridge call is emitted in the reachable body.
        program.functions[0].params.clear();
        program.functions[0].return_ty = ty(&types, Primitive::Void);
        program.functions[0].blocks[0].terminator.kind = MirTerminatorKind::Return(None);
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
        let object = lower_program(&input).expect("complex tensor glyph lifts lower");
        assert!(names(&object, crate::abi::device::TENSOR_METHOD.name));
        assert_eq!(
            crate::lower::tensor_kind_code(&types, complex),
            Some(crate::abi::device::TENSOR_KIND_CF64)
        );
    }
}

#[test]
fn complex_tensor_select_lowers_and_unsupported_lift_declines() {
    for width in [
        NumericWidth::F32,
        NumericWidth::F64,
        NumericWidth::F16,
        NumericWidth::BF16,
        NumericWidth::FloatBits(radix_types::FloatFormat::new(true, 4, 3).unwrap()),
    ] {
        complex_tensor_select_for_width(width);
    }
}

fn complex_tensor_select_for_width(width: NumericWidth) {
    let mut types = TypeTable::new();
    let float = types.sized_numeric(Primitive::Float, width);
    let complex = types.complex(float);
    let flag = types.primitive(Primitive::Bool);
    let extent = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.intern(Type::Tensor(complex, shape)));
    let mask = MirType::semantic(types.intern(Type::Tensor(flag, shape)));
    for (op, args, result, slug, symbol) in [
        (
            MirLiftOp::Select,
            vec![0, 1, 2],
            tensor,
            None,
            crate::abi::device::TENSOR_SELECT.name,
        ),
        (
            MirLiftOp::Eq,
            vec![1, 2],
            mask,
            None,
            crate::abi::device::TENSOR_ARITHMETIC.name,
        ),
        (
            MirLiftOp::NotEq,
            vec![1, 2],
            mask,
            None,
            crate::abi::device::TENSOR_ARITHMETIC.name,
        ),
        (
            MirLiftOp::Lt,
            vec![1, 2],
            mask,
            Some("clif_complex_tensor_lift_operator_not_yet"),
            "",
        ),
    ] {
        let statement = runtime_call(
            MirIntrinsic::TensorLift(op),
            args.into_iter()
                .map(|i| MirOperand::Place(MirPlace::local(MirLocalId(i))))
                .collect(),
            Some(MirPlace::local(MirLocalId(3))),
            result,
        );
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![
                local(0, mask),
                local(1, tensor),
                local(2, tensor),
                local(3, result),
            ],
            temps: Vec::new(),
            statements: vec![statement],
            terminator: MirTerminatorKind::Return(None),
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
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
        if let Some(slug) = slug {
            let error = lower_program(&input).expect_err("unsupported complex tensor operation");
            assert_eq!(error.slug, Some(slug));
        } else {
            let object = lower_program(&input).expect("complex tensor operation lowers");
            assert!(names(&object, symbol));
        }
    }
}

#[test]
fn narrow_complex_tensor_flatten_and_reads_preserve_format() {
    for width in [
        NumericWidth::F32,
        NumericWidth::F64,
        NumericWidth::F16,
        NumericWidth::BF16,
        NumericWidth::FloatBits(radix_types::FloatFormat::new(true, 4, 3).unwrap()),
    ] {
        for complex_element in [true, false] {
            if !complex_element && !matches!(width, NumericWidth::F32 | NumericWidth::F64) {
                continue;
            }
            let mut types = TypeTable::new();
            let float = types.sized_numeric(Primitive::Float, width);
            let element = if complex_element {
                let complex = types.complex(float);
                types.intern(Type::Alias(radix_hir::DefId(42), complex))
            } else {
                float
            };
            let extent = types.intern_index(IndexExpr::Literal(2));
            let tensor = MirType::semantic(types.intern(Type::Tensor(element, extent)));
            let scalar = MirType::semantic(element);
            let list = MirType::semantic(types.array(element));
            let int = types.primitive(Primitive::Int);
            let index_list = MirType::semantic(types.array(int));
            let optional = types.intern(Type::Option(element));
            let optional_alias =
                MirType::semantic(types.intern(Type::Alias(radix_hir::DefId(43), optional)));
            let optional = MirType::semantic(optional);
            let scalar_alias =
                MirType::semantic(types.intern(Type::Alias(radix_hir::DefId(44), element)));
            for route in 0..6 {
                let result = match route {
                    0 => scalar,
                    1 => optional,
                    2 => list,
                    4 => optional_alias,
                    5 => scalar_alias,
                    _ => scalar,
                };
                let statement = match route {
                    0 | 1 | 4 | 5 => runtime_call(
                        MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                        vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        ],
                        Some(MirPlace::local(MirLocalId(2))),
                        result,
                    ),
                    2 => runtime_call(
                        MirIntrinsic::Collection(MirCollectionOp::TensorFlatten),
                        vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        Some(MirPlace::local(MirLocalId(2))),
                        result,
                    ),
                    _ => MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(2)),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![MirProjection::Index(MirOperand::Constant(
                                        MirConstant::Int(0),
                                    ))],
                                })),
                                ty: scalar,
                                span: sample_span(),
                            },
                        },
                        span: sample_span(),
                    },
                };
                let program = single_function(FunctionShape {
                    params: Vec::new(),
                    locals: vec![local(0, tensor), local(1, index_list), local(2, result)],
                    temps: Vec::new(),
                    statements: vec![statement],
                    terminator: MirTerminatorKind::Return(None),
                    return_ty: ty(&types, Primitive::Void),
                    error_ty: None,
                    is_async: false,
                    is_generator: false,
                });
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
                let lowered = lower_program(&input);
                let object =
                    lowered.expect("binary64 complex and ordinary float tensor reads still lower");
                let symbol = match route {
                    0 | 5 => crate::abi::device::TENSOR_GET.name,
                    1 | 4 => crate::abi::device::TENSOR_GET_OPT.name,
                    2 => crate::abi::device::TENSOR_FLATTEN.name,
                    _ => crate::abi::device::TENSOR_INDEX.name,
                };
                if complex_element && width != NumericWidth::F64 {
                    assert!(
                        names(
                            &object,
                            if route == 2 {
                                crate::abi::COMPLEX_LIST_REFORMAT.name
                            } else {
                                crate::abi::COMPLEX_NEW.name
                            }
                        ),
                        "narrow read must rebox its format"
                    );
                    if matches!(route, 1 | 4) {
                        assert!(names(&object, crate::abi::OPT_BITS.name));
                        assert!(names(&object, crate::abi::OPT_SOME.name));
                    }
                } else if matches!(route, 1 | 4) {
                    assert!(
                        !names(&object, crate::abi::COMPLEX_NEW.name),
                        "ordinary and binary64 optionals need no complex reboxing"
                    );
                }
                assert!(
                    names(&object, symbol),
                    "{width:?} route {route}: missing {symbol}"
                );
            }
        }
    }
}

#[test]
fn narrow_complex_tensor_from_flat_uses_boxed_cells() {
    for width in [
        NumericWidth::F16,
        NumericWidth::BF16,
        NumericWidth::FloatBits(radix_types::FloatFormat::new(true, 4, 3).unwrap()),
    ] {
        let mut types = TypeTable::new();
        let component = types.sized_numeric(Primitive::Float, width);
        let element = types.complex(component);
        let extent = types.intern_index(IndexExpr::Literal(2));
        let tensor = MirType::semantic(types.intern(Type::Tensor(element, extent)));
        let list = MirType::semantic(types.intern(Type::Array(element)));
        let statement = runtime_call(
            MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
            ],
            Some(MirPlace::local(MirLocalId(1))),
            tensor,
        );
        let bytes =
            lower_device_statement(&types, vec![local(0, list), local(1, tensor)], statement);
        assert!(names(&bytes, crate::abi::device::TENSOR_FROM_FLAT.name));
        assert!(!names(
            &bytes,
            crate::abi::device::TENSOR_FROM_FLAT_LANES.name
        ));
    }
}

#[test]
fn complex_sum_kinds_preserve_component_formats_without_aliasing_other_kinds() {
    use crate::abi::device;
    for format in [
        radix_types::FloatFormat::F16,
        radix_types::FloatFormat::BF16,
        radix_types::FloatFormat::new(true, 4, 3).unwrap(),
    ] {
        let kind = device::complex_sum_kind_code(format);
        assert_eq!(device::complex_sum_kind_format(kind), Some(format));
        assert_eq!(device::packed_float_kind_of(kind), None);
        assert_eq!(device::packed_kind_of(kind), None);
    }
    assert_eq!(
        device::complex_sum_kind_format(device::TENSOR_KIND_CF64),
        None
    );
    assert_eq!(device::complex_sum_kind_format(i64::MIN), None);
}

#[test]
fn complex_tensor_sum_lowers_through_the_bridge_and_real_sum_keeps_its_kind() {
    for (width, complex_element) in [
        (NumericWidth::F32, true),
        (NumericWidth::F64, true),
        (NumericWidth::F16, true),
        (NumericWidth::BF16, true),
        (
            NumericWidth::FloatBits(radix_types::FloatFormat::new(true, 4, 3).unwrap()),
            true,
        ),
        (NumericWidth::F64, false),
    ] {
        let mut types = TypeTable::new();
        let float = types.sized_numeric(Primitive::Float, width);
        let element = if complex_element {
            types.complex(float)
        } else {
            float
        };
        let extent = types.intern_index(IndexExpr::Literal(2));
        let tensor = MirType::semantic(types.intern(Type::Tensor(element, extent)));
        let scalar = MirType::semantic(element);
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, tensor), local(1, scalar)],
            temps: Vec::new(),
            statements: vec![runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::Sum),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                Some(MirPlace::local(MirLocalId(1))),
                scalar,
            )],
            terminator: MirTerminatorKind::Return(None),
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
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
        let object = lower_program(&input).expect("complex and real sums lower through the bridge");
        assert!(names(&object, crate::abi::device::TENSOR_SUM.name));
    }
}

#[test]
fn complex_tensor_row_operations_decline_and_real_sum_axis_lowers() {
    for complex_element in [true, false] {
        let mut types = TypeTable::new();
        let float = types.sized_numeric(Primitive::Float, NumericWidth::F64);
        let element = if complex_element {
            types.complex(float)
        } else {
            float
        };
        let two = types.intern_index(IndexExpr::Literal(2));
        let shape = types.intern_index(IndexExpr::Tuple(vec![two, two]));
        let result_shape = types.intern_index(IndexExpr::Tuple(vec![two]));
        let tensor = MirType::semantic(types.intern(Type::Tensor(element, shape)));
        let result = MirType::semantic(types.intern(Type::Tensor(element, result_shape)));
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, tensor), local(1, result)],
            temps: Vec::new(),
            statements: vec![runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorSumAxis),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(1)),
                ],
                Some(MirPlace::local(MirLocalId(1))),
                result,
            )],
            terminator: MirTerminatorKind::Return(None),
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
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
        if complex_element {
            let error = lower_program(&input).expect_err("complex row operation must decline");
            assert_eq!(
                error.slug,
                Some("clif_complex_tensor_row_operation_not_yet")
            );
        } else {
            let object = lower_program(&input).expect("real sum axis lowers");
            assert!(names(&object, crate::abi::device::TENSOR_ROWS.name));
        }
    }
}

#[test]
fn complex_tensor_gather_still_lowers() {
    let mut types = TypeTable::new();
    let float = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let complex = types.complex(float);
    let int = types.primitive(Primitive::Int);
    let two = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![two, two]));
    let ids_shape = types.intern_index(IndexExpr::Tuple(vec![two]));
    let tensor = MirType::semantic(types.intern(Type::Tensor(complex, shape)));
    let ids = MirType::semantic(types.intern(Type::Tensor(int, ids_shape)));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, tensor), local(1, ids), local(2, tensor)],
        temps: Vec::new(),
        statements: vec![runtime_call(
            MirIntrinsic::Collection(MirCollectionOp::TensorGather),
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
            ],
            Some(MirPlace::local(MirLocalId(2))),
            tensor,
        )],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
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
    let object = lower_program(&input).expect("complex gather lowers");
    assert!(names(&object, crate::abi::device::TENSOR_ROWS.name));
}

#[test]
fn complex_indexed_scatter_only_admits_overwrite() {
    for width in [
        NumericWidth::F32,
        NumericWidth::F64,
        NumericWidth::F16,
        NumericWidth::BF16,
        NumericWidth::FloatBits(radix_types::FloatFormat::new(true, 4, 3).unwrap()),
    ] {
        for policy in 0..=4 {
            let mut types = TypeTable::new();
            let float = types.sized_numeric(Primitive::Float, width);
            let complex = types.complex(float);
            let int = types.primitive(Primitive::Int);
            let two = types.intern_index(IndexExpr::Literal(2));
            let shape = types.intern_index(IndexExpr::Tuple(vec![two]));
            let tensor = MirType::semantic(types.intern(Type::Tensor(complex, shape)));
            let ids = MirType::semantic(types.intern(Type::Tensor(int, shape)));
            let program = single_function(FunctionShape {
                params: Vec::new(),
                locals: vec![
                    local(0, tensor),
                    local(1, ids),
                    local(2, tensor),
                    local(3, tensor),
                ],
                temps: Vec::new(),
                statements: vec![runtime_call(
                    MirIntrinsic::Collection(MirCollectionOp::TensorIndexedScatter),
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        MirOperand::Place(MirPlace::local(MirLocalId(2))),
                        MirOperand::Constant(MirConstant::Int(0)),
                        MirOperand::Constant(MirConstant::Int(policy)),
                    ],
                    Some(MirPlace::local(MirLocalId(3))),
                    tensor,
                )],
                terminator: MirTerminatorKind::Return(None),
                return_ty: ty(&types, Primitive::Void),
                error_ty: None,
                is_async: false,
                is_generator: false,
            });
            let interner = Interner::new();
            let structs = StructMeta::default();
            let input = complex_entry_input(&types, &interner, &program, &structs);
            if policy == 0 {
                let object = lower_program(&input).expect("complex overwrite scatter lowers");
                assert!(names(&object, crate::abi::device::TENSOR_ROWS.name));
            } else {
                let error = lower_program(&input).expect_err("complex reduction scatter declines");
                assert_eq!(
                    error.slug,
                    Some("clif_complex_tensor_row_operation_not_yet")
                );
            }
        }
    }
}

#[test]
fn complex_tensor_matmul_and_real_neighbor_lower() {
    let mut types = TypeTable::new();
    let shape = types.intern_index(IndexExpr::Literal(2));
    for width in [NumericWidth::F32, NumericWidth::F64] {
        let float = types.sized_numeric(Primitive::Float, width);
        let complex = types.complex(float);
        for element in [complex, float] {
            let tensor = MirType::semantic(types.intern(Type::Tensor(element, shape)));
            let op = MirCollectionOp::TensorMatMul;
            let mut program = single_function(FunctionShape {
                params: vec![
                    MirParam {
                        local: MirLocalId(0),
                        name: None,
                        ty: tensor,
                        mode: MirParamMode::Owned,
                        span: sample_span(),
                    },
                    MirParam {
                        local: MirLocalId(1),
                        name: None,
                        ty: tensor,
                        mode: MirParamMode::Owned,
                        span: sample_span(),
                    },
                ],
                locals: vec![local(0, tensor), local(1, tensor), local(2, tensor)],
                temps: Vec::new(),
                statements: vec![runtime_call(
                    MirIntrinsic::Collection(op),
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ],
                    Some(MirPlace::local(MirLocalId(2))),
                    tensor,
                )],
                terminator: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                return_ty: tensor,
                error_ty: None,
                is_async: false,
                is_generator: false,
            });
            // The entry body is the operation itself: an entry function takes no parameters, so the
            // operands are its own locals and the bridge call is emitted in the reachable body.
            program.functions[0].params.clear();
            program.functions[0].return_ty = ty(&types, Primitive::Void);
            program.functions[0].blocks[0].terminator.kind = MirTerminatorKind::Return(None);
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
            let object = lower_program(&input).expect("complex and real tensor matmul lower");
            assert!(names(&object, crate::abi::device::TENSOR_MATMUL.name));
        }
    }
}

#[test]
fn complex_tensor_lane_binary_calls_complex_runtime() {
    let mut types = TypeTable::new();
    for width in [NumericWidth::F32, NumericWidth::F64] {
        let component = types.sized_numeric(Primitive::Float, width);
        let complex = MirType::semantic(types.complex(component));
        for op in [MirBinOp::Add, MirBinOp::Sub, MirBinOp::Mul, MirBinOp::Div] {
            let program = single_function(FunctionShape {
                params: Vec::new(),
                locals: vec![local(0, complex), local(1, complex), local(2, complex)],
                temps: Vec::new(),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(2)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            },
                            ty: complex,
                            span: sample_span(),
                        },
                    },
                    span: sample_span(),
                }],
                terminator: MirTerminatorKind::Return(None),
                return_ty: ty(&types, Primitive::Void),
                error_ty: None,
                is_async: false,
                is_generator: false,
            });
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
            let object = lower_program(&input).expect("complex lane binary lowers");
            assert!(names(&object, crate::abi::COMPLEX_BINARY.name));
        }
    }
}

/// One entry-body input around a single statement, for probes below.
fn complex_entry_input<'a>(
    types: &'a TypeTable,
    interner: &'a Interner,
    program: &'a MirProgram,
    structs: &'a StructMeta,
) -> ProgramInput<'a> {
    ProgramInput {
        structs,
        program,
        types,
        interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    }
}

#[test]
fn complex_vector_construct_lanes_lower() {
    for width in [NumericWidth::F32, NumericWidth::F64] {
        let mut types = TypeTable::new();
        let component = types.sized_numeric(Primitive::Float, width);
        let complex = types.complex(component);
        let extent = types.intern_index(IndexExpr::Literal(2));
        let vector = MirType::semantic(types.intern(Type::Vector(complex, extent)));
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, MirType::semantic(complex)), local(1, vector)],
            temps: Vec::new(),
            statements: vec![MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(1)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Vector,
                        ty: vector,
                        fields: MirAggregateFields::Ordered(vec![
                            MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(
                                MirLocalId(0),
                            ))),
                            MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(
                                MirLocalId(0),
                            ))),
                        ]),
                    },
                },
                span: sample_span(),
            }],
            terminator: MirTerminatorKind::Return(None),
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let interner = Interner::new();
        let structs = StructMeta::default();
        let input = complex_entry_input(&types, &interner, &program, &structs);
        let object =
            lower_program(&input).unwrap_or_else(|_| panic!("complex vector construction lowers"));
        assert!(names(&object, crate::abi::LIST_NEW.name), "{width:?}");
    }
}

#[test]
fn complex_unary_math_declines_by_name() {
    let mut types = TypeTable::new();
    let component = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let complex = MirType::semantic(types.complex(component));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, complex), local(1, complex)],
        temps: Vec::new(),
        statements: vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(1)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Unary {
                        op: MirUnOp::Sqrt,
                        operand: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    },
                    ty: complex,
                    span: sample_span(),
                },
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let structs = StructMeta::default();
    let input = complex_entry_input(&types, &interner, &program, &structs);
    let error = lower_program(&input).expect_err("complex sqrt must decline");
    assert_eq!(error.slug, Some("clif_unary_operation_on_not_yet"));
}

#[test]
fn complex_zero_fill_lowers_and_other_constants_decline() {
    for width in [
        NumericWidth::F32,
        NumericWidth::F64,
        NumericWidth::F16,
        NumericWidth::BF16,
        NumericWidth::FloatBits(radix_types::FloatFormat::new(true, 4, 3).unwrap()),
    ] {
        for zero in [true, false] {
            let mut types = TypeTable::new();
            let component = types.sized_numeric(Primitive::Float, width);
            let complex = MirType::semantic(types.complex(component));
            let program = single_function(FunctionShape {
                params: Vec::new(),
                locals: vec![local(0, complex)],
                temps: Vec::new(),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(
                                if zero { 0 } else { 1 },
                            ))),
                            ty: complex,
                            span: sample_span(),
                        },
                    },
                    span: sample_span(),
                }],
                terminator: MirTerminatorKind::Return(None),
                return_ty: ty(&types, Primitive::Void),
                error_ty: None,
                is_async: false,
                is_generator: false,
            });
            let interner = Interner::new();
            let structs = StructMeta::default();
            let input = complex_entry_input(&types, &interner, &program, &structs);
            if zero {
                let object = lower_program(&input).expect("complex zero fill lowers");
                assert!(names(&object, crate::abi::COMPLEX_NEW.name));
            } else {
                let error = lower_program(&input).expect_err("nonzero constant must decline");
                assert_eq!(error.slug, Some("clif_complex_constant_fill_not_yet"));
            }
        }
    }
}

// Test bridge for the JIT lowering contract. It records the exact cells and formats passed
// across the ABI; it is not a substitute for the production CPU tensor bridge.
#[repr(C)]
struct ProbeList {
    header: radix_runtime_contract::clif_shapes::FaberClifListHeader,
    cells: Vec<radix_runtime_contract::clif_shapes::FaberClifListCell>,
}

#[derive(Default)]
struct ProbeArena {
    lists: Vec<Box<ProbeList>>,
    complexes: Vec<Box<(f64, f64, i32)>>,
    tensors: Vec<Vec<i64>>,
    frames: Vec<Box<[i64]>>,
}

unsafe extern "C" fn probe_list_new(arena: *mut ProbeArena) -> *mut ProbeList {
    let mut list = Box::new(ProbeList {
        header: radix_runtime_contract::clif_shapes::FaberClifListHeader {
            items: std::ptr::null_mut(),
            len: 0,
            capacity: 0,
            wide_storage: std::ptr::null_mut(),
            wide_len: 0,
            wide_capacity: 0,
        },
        cells: Vec::new(),
    });
    let ptr = &raw mut *list;
    unsafe { &mut *arena }.lists.push(list);
    ptr
}

unsafe extern "C" fn probe_list_push(
    _: *mut ProbeArena,
    list: *mut ProbeList,
    tag: i32,
    bits: i64,
) {
    let list = unsafe { &mut *list };
    list.cells
        .push(radix_runtime_contract::clif_shapes::FaberClifListCell { tag, _pad: 0, bits });
    list.header.items = list.cells.as_mut_ptr();
    list.header.len = list.cells.len();
    list.header.capacity = list.cells.capacity();
}

unsafe extern "C" fn probe_complex_new(
    arena: *mut ProbeArena,
    re: f64,
    im: f64,
    format: i32,
) -> *mut (f64, f64, i32) {
    let mut cell = Box::new((re, im, format));
    let ptr = &raw mut *cell;
    unsafe { &mut *arena }.complexes.push(cell);
    ptr
}

thread_local! {
    static FLAT_CALL: std::cell::RefCell<Option<(i64, i32, Vec<(i32, i64)>, Vec<i64>)>> = const { std::cell::RefCell::new(None) };
    static FILL_CELL: std::cell::RefCell<(i32, i64)> = const { std::cell::RefCell::new((0, 0)) };
}

unsafe extern "C" fn recording_flat(
    arena: *mut ProbeArena,
    flat: *const ProbeList,
    shape: *const ProbeList,
    kind: i64,
    fill_tag: i32,
    fill_bits: i64,
    flags: i32,
) -> i64 {
    let flat = unsafe { &*flat };
    let shape = unsafe { &*shape };
    let cells: Vec<_> = flat.cells.iter().map(|c| (c.tag, c.bits)).collect();
    let dims: Vec<_> = shape.cells.iter().map(|c| c.bits).collect();
    let mut tensor: Vec<_> = cells.iter().map(|c| c.1).collect();
    if flags != 0 {
        tensor.resize(dims.iter().product::<i64>() as usize, fill_bits);
    }
    FLAT_CALL.with(|call| *call.borrow_mut() = Some((kind, flags, cells, dims)));
    FILL_CELL.with(|fill| *fill.borrow_mut() = (fill_tag, fill_bits));
    let arena = unsafe { &mut *arena };
    arena.tensors.push(tensor);
    arena.tensors.len() as i64
}

unsafe extern "C" fn probe_frame_enter(arena: *mut ProbeArena, words: i64) -> *mut i64 {
    let mut frame = vec![0; words as usize].into_boxed_slice();
    let ptr = frame.as_mut_ptr();
    unsafe { &mut *arena }.frames.push(frame);
    ptr
}
unsafe extern "C" fn probe_frame_leave(_: *mut ProbeArena, _: *mut i64) {}
unsafe extern "C" fn probe_trap(_: *mut ProbeArena, _: *const u8, _: i64) {
    std::process::abort()
}
unsafe extern "C" fn probe_trap_text(_: *mut ProbeArena, _: *const u8) {
    std::process::abort()
}
unsafe extern "C" fn probe_failure(_: *mut ProbeArena) -> *mut u8 {
    std::ptr::null_mut()
}
unsafe extern "C" fn probe_boundary(_: *mut ProbeArena) {}
unsafe extern "C" fn probe_tokens(
    _: *mut ProbeArena,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
) {
}

#[test]
fn narrow_complex_padded_fill_executes() {
    for (width, format) in [
        (NumericWidth::F16, (1 << 16) | (5 << 8) | 10),
        (NumericWidth::BF16, (1 << 16) | (8 << 8) | 7),
        (
            NumericWidth::FloatBits(radix_types::FloatFormat::new(true, 4, 3).unwrap()),
            (1 << 16) | (4 << 8) | 3,
        ),
    ] {
        for padded in [true, false] {
            let mut types = TypeTable::new();
            let component = types.sized_numeric(Primitive::Float, width);
            let element = types.complex(component);
            let complex = MirType::semantic(element);
            let extent = types.intern_index(IndexExpr::Literal(if padded { 3 } else { 1 }));
            let tensor = MirType::semantic(types.intern(Type::Tensor(element, extent)));
            let list = MirType::semantic(types.intern(Type::Array(element)));
            let place = |n| MirOperand::Place(MirPlace::local(MirLocalId(n)));
            let construct = |n, kind, ty, values: Vec<MirOperand>| MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(n)),
                    aggregate: MirAggregate {
                        kind,
                        ty,
                        fields: MirAggregateFields::Ordered(
                            values.into_iter().map(MirAggregateItem::Operand).collect(),
                        ),
                    },
                },
                span: sample_span(),
            };
            let mut args = vec![place(1), place(1), place(1)];
            if padded {
                args.push(place(3));
            }
            let program = single_function(FunctionShape {
                params: vec![],
                locals: vec![
                    local(0, complex),
                    local(1, list),
                    local(2, tensor),
                    local(3, complex),
                ],
                temps: vec![],
                statements: vec![
                    construct(
                        0,
                        MirAggregateKind::Complex,
                        complex,
                        vec![
                            MirOperand::Constant(MirConstant::Float(1.5)),
                            MirOperand::Constant(MirConstant::Float(-2.0)),
                        ],
                    ),
                    construct(1, MirAggregateKind::Array, list, vec![place(0)]),
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(3)),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(0),
                                )),
                                ty: complex,
                                span: sample_span(),
                            },
                        },
                        span: sample_span(),
                    },
                    runtime_call(
                        MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
                        args,
                        Some(MirPlace::local(MirLocalId(2))),
                        tensor,
                    ),
                ],
                terminator: MirTerminatorKind::Return(Some(place(2))),
                return_ty: tensor,
                error_ty: None,
                is_async: false,
                is_generator: false,
            });
            let interner = Interner::new();
            let structs = StructMeta::default();
            let input = complex_entry_input(&types, &interner, &program, &structs);
            let symbols = [
                (
                    crate::abi::SET_DISPLAY_TOKENS.name,
                    probe_tokens as *const u8,
                ),
                (crate::abi::CALL_ENTER.name, probe_boundary as *const u8),
                (crate::abi::CALL_LEAVE.name, probe_boundary as *const u8),
                (crate::abi::TRAP_CONVERSION.name, probe_trap as *const u8),
                (
                    crate::abi::TRAP_CONVERSION_TEXT.name,
                    probe_trap_text as *const u8,
                ),
                (
                    crate::abi::device::TENSOR_FLAT_FAILURE.name,
                    probe_failure as *const u8,
                ),
                (
                    crate::abi::device::FRAME_ENTER.name,
                    probe_frame_enter as *const u8,
                ),
                (
                    crate::abi::device::FRAME_LEAVE.name,
                    probe_frame_leave as *const u8,
                ),
                (crate::abi::LIST_NEW.name, probe_list_new as *const u8),
                (crate::abi::LIST_PUSH.name, probe_list_push as *const u8),
                (crate::abi::COMPLEX_NEW.name, probe_complex_new as *const u8),
                (
                    crate::abi::device::TENSOR_FROM_FLAT.name,
                    recording_flat as *const u8,
                ),
            ];
            let jit = crate::lower::lower_program_jit_value(&input, &symbols)
                .expect("tensor image lowers");
            let mut arena = ProbeArena::default();
            let mut cell = [0_i64; 2];
            // SAFETY: the probe implements the imported ABI and lives through the JIT call.
            assert_eq!(
                unsafe { (jit.value_entry())((&raw mut arena).cast(), cell.as_mut_ptr()) },
                0
            );
            FLAT_CALL.with(|call| {
                let call = call.borrow();
                let (kind, flags, cells, dims) = call.as_ref().unwrap();
                assert_eq!(*kind, crate::abi::device::TENSOR_KIND_CF64);
                assert_eq!(*flags, i32::from(padded));
                assert_eq!(dims, &[if padded { 3 } else { 1 }]);
                assert_eq!(cells.len(), 1);
                assert_eq!(i64::from(cells[0].0), crate::abi::TAG_COMPLEX);
                let tensor = &arena.tensors[(cell[1] - 1) as usize];
                assert_eq!(tensor.len(), if padded { 3 } else { 1 });
                assert_eq!(tensor[0], cells[0].1);
                if padded {
                    let fill = FILL_CELL.with(|v| *v.borrow());
                    assert_eq!(i64::from(fill.0), crate::abi::TAG_COMPLEX);
                    assert_eq!(&tensor[1..], &[fill.1, fill.1]);
                }
                for (i, &handle) in tensor.iter().enumerate() {
                    let value = arena
                        .complexes
                        .iter()
                        .find(|c| (&***c as *const _ as i64) == handle)
                        .expect("complex handle from allocator");
                    let expected = if i == 0 { (1.5, -2.0) } else { (0.0, 0.0) };
                    assert_eq!((value.0, value.1), expected, "{width:?} cell {i}");
                    assert_eq!(value.2, format, "{width:?} cell {i} format");
                }
            });
        }
    }
}
