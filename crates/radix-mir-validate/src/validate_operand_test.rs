use super::*;

// -----------------------------------------------------------------------
// F-025 – unary/binary operand type checks
// -----------------------------------------------------------------------

/// Neg on a bool operand should be rejected — Neg requires numeric.
#[test]
fn unary_neg_on_bivalens_rejected() {
    let types = TypeTable::new();
    let bivalens = types.primitive(Primitive::Bool);
    let bivalens_mty = MirType::semantic(bivalens);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    ty: bivalens_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    ty: bivalens_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Unary {
                                op: MirUnOp::Neg,
                                operand: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![],
                                }),
                            },
                            ty: bivalens_mty,
                            span: Span::default(),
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
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("not numeric")),
        "expected 'not numeric' error for Neg on bivalens, got: {errors:?}"
    );
}

/// Sqrt on an integer operand should be rejected — float unary ops require floats.
#[test]
fn unary_sqrt_on_number_rejected() {
    let types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let number_mty = MirType::semantic(number);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    ty: number_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    ty: number_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Unary {
                                op: MirUnOp::Sqrt,
                                operand: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![],
                                }),
                            },
                            ty: number_mty,
                            span: Span::default(),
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
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("not fractus")),
        "expected 'not fractus' error for Sqrt on numerus, got: {errors:?}"
    );
}

/// R-W1 regression: float-unary ops on `tensor<f32,…>` must validate.
/// AIR lowers `AirTensorOp::Gelu/Tanh/Exp/Log/Relu/Sqrt` to `MirUnOp` on the
/// tensor operand (MLP fmir path); the F-035/F-036 scalar-only float check
/// rejected them as "not float".
#[test]
fn unary_float_ops_on_tensor_f32_accepted() {
    for op in [
        MirUnOp::Sqrt,
        MirUnOp::Relu,
        MirUnOp::Gelu,
        MirUnOp::Tanh,
        MirUnOp::Exp,
        MirUnOp::Log,
    ] {
        let mut types = TypeTable::new();
        let tensor_f32 = MirType::semantic(tensor_type(&mut types, Primitive::Float, &[4, 4]));
        let errors = validate(
            &unary_op_program(&types, op, tensor_f32, tensor_f32),
            &types,
        );
        assert!(
            errors.is_empty(),
            "expected no errors for {op:?} on tensor<f32,[4,4]>, got: {errors:?}"
        );
    }
}

/// A complex scalar root validates so a target without that route can decline
/// it by name; a complex vector norm lowers to exactly this `Sqrt` cell.
#[test]
fn unary_sqrt_on_complex_scalar_accepted() {
    let mut types = TypeTable::new();
    let float = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F64);
    let complex = MirType::semantic(types.complex(float));
    let errors = validate(
        &unary_op_program(&types, MirUnOp::Sqrt, complex, complex),
        &types,
    );
    assert!(
        errors.is_empty(),
        "expected no errors for Sqrt on complex<f64>, got: {errors:?}"
    );
}

/// R-W1 hardening-preservation: a tensor whose ELEMENT type is non-float is
/// still rejected — the F-035/F-036 intent extends to tensor element types.
#[test]
fn unary_sqrt_on_tensor_number_rejected() {
    let mut types = TypeTable::new();
    let tensor_number = MirType::semantic(tensor_type(&mut types, Primitive::Int, &[4, 4]));
    let errors = validate(
        &unary_op_program(&types, MirUnOp::Sqrt, tensor_number, tensor_number),
        &types,
    );
    assert!(
        errors.iter().any(|e| e.contains("not fractus")),
        "expected 'not fractus' error for Sqrt on tensor<signatus>, got: {errors:?}"
    );
}

/// Binary Add with a bivalens lhs should be rejected — arithmetic needs numeric.
#[test]
fn binary_add_non_numeric_operand_rejected() {
    let types = TypeTable::new();
    let bivalens = types.primitive(Primitive::Bool);
    let bivalens_mty = MirType::semantic(bivalens);
    let number_mty = MirType::semantic(types.primitive(Primitive::Int));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    ty: bivalens_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    ty: number_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![],
                                }),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty: number_mty,
                            span: Span::default(),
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
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("not numeric")),
        "expected 'not numeric' error for Add with bivalens lhs, got: {errors:?}"
    );
}

/// Binary Eq should produce bivalens result, not integer.
#[test]
fn binary_eq_result_not_bivalens_rejected() {
    let types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let number_mty = MirType::semantic(number);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    ty: number_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    ty: number_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Eq,
                                lhs: MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![],
                                }),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty: number_mty,
                            span: Span::default(),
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
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("not bivalens")),
        "expected 'not bivalens' error for Eq result, got: {errors:?}"
    );
}

/// Binary And with non-bivalens operands should be rejected.
#[test]
fn binary_and_non_bivalens_rejected() {
    let types = TypeTable::new();
    let _number_mty = MirType::semantic(types.primitive(Primitive::Int));
    let bivalens_mty = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                ty: bivalens_mty,
                name: None,
                mutable: false,
                span: Span::default(),
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::And,
                                lhs: MirOperand::Constant(MirConstant::Int(1)),
                                rhs: MirOperand::Constant(MirConstant::Int(2)),
                            },
                            ty: bivalens_mty,
                            span: Span::default(),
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
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("bivalens")),
        "expected bivalens operand error for And, got: {errors:?}"
    );
}

// -----------------------------------------------------------------------
// F-026 – Symbol ID as tuple field index
// -----------------------------------------------------------------------

/// Field projection on a tuple uses Symbol.0 as raw index. This must be
/// rejected — tuples have no named fields.
#[test]
fn tuple_field_projection_rejected() {
    let mut types = TypeTable::new();
    let bivalens = types.primitive(Primitive::Bool);
    let tuple_tid = types.tuple(vec![bivalens, bivalens]);
    let tuple_mty = MirType::semantic(tuple_tid);
    let bivalens_mty = MirType::semantic(bivalens);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    ty: tuple_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    ty: bivalens_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(0)),
                                projections: vec![MirProjection::Field(Symbol(0))],
                            })),
                            ty: bivalens_mty,
                            span: Span::default(),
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
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("not a struct or record")),
        "expected field-projection-on-tuple rejection, got: {errors:?}"
    );
}

#[test]
fn applied_field_projection_substitutes_type_and_size_arguments() {
    let mut types = TypeTable::new();
    let element_param = Symbol(41);
    let size_param = Symbol(42);
    let field = Symbol(43);
    let element = types.intern(Type::Param(element_param));
    let shape = types.intern_index(IndexExpr::Param(size_param));
    let raw_field = MirType::semantic(types.tensor_with_shape(element, shape));
    let extent = types.intern_index(IndexExpr::Literal(4));
    let float = types.primitive(Primitive::Float);
    let expected = MirType::semantic(types.tensor_with_shape(float, extent));
    let nominal = types.intern(Type::Struct(DefId(10)));
    let applied = MirType::semantic(types.intern(Type::Applied(
        nominal,
        vec![AppliedArg::Type(float), AppliedArg::Size(extent)],
    )));
    let wrong_arity =
        MirType::semantic(types.intern(Type::Applied(nominal, vec![AppliedArg::Size(extent)])));
    let mut context = MirValidationContext::new(&types);
    context
        .struct_fields
        .insert(DefId(10), [(field, raw_field)].into_iter().collect());
    context
        .struct_type_params
        .insert(DefId(10), vec![element_param, size_param]);
    let program = MirProgram {
        functions: Vec::new(),
    };
    let mut validator = Validator {
        program: &program,
        context: &context,
        errors: Vec::new(),
        existing_type_index: std::cell::OnceCell::new(),
    };
    assert_eq!(
        validator.project_field(applied, field, Span::default()),
        Some(expected)
    );
    assert_eq!(validator.errors, Vec::new());
    assert_eq!(
        validator.project_field(wrong_arity, field, Span::default()),
        None
    );
    assert!(validator.errors.iter().any(|error| error.issue
        == "mir_validation_applied_struct_field_projection_type_argument_count_mismatch"));
    validator.errors.clear();
    assert_eq!(
        validator.project_field(applied, Symbol(99), Span::default()),
        None
    );
    assert!(validator.errors.iter().any(|error| error.issue
        == "mir_validation_applied_struct_field_projection_is_missing_field_metadata"));
}

/// An imported class with several `size` parameters registers its parameter
/// list in declaration order, and a projection through an `Applied` instance
/// substitutes every argument into the field shape.
///
/// The context shape mirrors the imported-file path: `struct_type_params`
/// holds the declaration's parameter symbols and the raw field type keeps
/// `IndexExpr::Param` references. The field shape names the last two
/// parameters, so a truncated, reordered, or partially registered argument list
/// cannot satisfy the expected `[8, 4]` hint.
#[test]
fn imported_applied_size_class_field_projection_substitutes_all_arguments() {
    let mut types = TypeTable::new();
    let param_names = [
        Symbol(60),
        Symbol(61),
        Symbol(62),
        Symbol(63),
        Symbol(64),
        Symbol(65),
        Symbol(66),
    ];
    let field = Symbol(70);
    let element = types.primitive(Primitive::Float);
    let penultimate = types.intern_index(IndexExpr::Param(param_names[5]));
    let last = types.intern_index(IndexExpr::Param(param_names[6]));
    let shape = types.intern_index(IndexExpr::Tuple(vec![penultimate, last]));
    let raw_field = MirType::semantic(types.tensor_with_shape(element, shape));
    let dims = [64, 64, 32, 64, 2, 8, 4].map(|value| types.intern_index(IndexExpr::Literal(value)));
    let nominal = types.intern(Type::Struct(DefId(40)));
    let applied = MirType::semantic(types.intern(Type::Applied(
        nominal,
        dims.iter().copied().map(AppliedArg::Size).collect(),
    )));
    let expected_shape = types.intern_index(IndexExpr::Tuple(vec![dims[5], dims[6]]));
    let expected = MirType::semantic(types.tensor_with_shape(element, expected_shape));
    let truncated = MirType::semantic(types.intern(Type::Applied(
        nominal,
        dims[..6].iter().copied().map(AppliedArg::Size).collect(),
    )));
    let mut context = MirValidationContext::new(&types);
    context
        .struct_fields
        .insert(DefId(40), [(field, raw_field)].into_iter().collect());
    context
        .struct_type_params
        .insert(DefId(40), param_names.to_vec());
    let program = MirProgram {
        functions: Vec::new(),
    };
    let mut validator = Validator {
        program: &program,
        context: &context,
        errors: Vec::new(),
        existing_type_index: std::cell::OnceCell::new(),
    };
    assert_eq!(
        validator.project_field(applied, field, Span::default()),
        Some(expected)
    );
    assert_eq!(validator.errors, Vec::new());
    assert_eq!(
        validator.project_field(truncated, field, Span::default()),
        None,
        "an argument list missing the seventh size must not substitute the field shape"
    );
    assert!(validator.errors.iter().any(|error| error.issue
        == "mir_validation_applied_struct_field_projection_type_argument_count_mismatch"));
}

// -----------------------------------------------------------------------
// N7E-3 – policy-float cells are numeric float types in MIR
// -----------------------------------------------------------------------

/// `trapping<W>` and `saturating<W>` slots validate: a MIR type that is a cell
/// is accepted, arithmetic and negation over it are numeric, and a float
/// constant stands for a cell value (semantic analysis already checked it).
#[test]
fn policy_float_cell_arithmetic_validates() {
    for policy in [
        radix_types::FloatPolicy::Trapping,
        radix_types::FloatPolicy::Saturating,
    ] {
        let mut types = TypeTable::new();
        let cell = types.intern(Type::PolicyFloat(policy, NumericWidth::F32));
        let cell_mty = MirType::semantic(cell);
        let vacuum = MirType::semantic(types.primitive(Primitive::Void));
        let local = |id: u32| MirLocal {
            id: MirLocalId(id),
            ty: cell_mty,
            name: None,
            mutable: true,
            span: Span::default(),
        };
        let place = |id: u32| MirPlace {
            base: MirPlaceBase::Local(MirLocalId(id)),
            projections: vec![],
        };
        let assign = |value_id: u32, target: u32, kind: MirValueKind| MirStatement {
            kind: MirStatementKind::Assign {
                place: place(target),
                value: MirValue {
                    id: MirValueId(value_id),
                    kind,
                    ty: cell_mty,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        };
        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![local(0), local(1)],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        assign(
                            0,
                            0,
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(1.5))),
                        ),
                        assign(
                            1,
                            1,
                            MirValueKind::Binary {
                                op: MirBinOp::Mul,
                                lhs: MirOperand::Place(place(0)),
                                rhs: MirOperand::Place(place(0)),
                            },
                        ),
                        assign(
                            2,
                            1,
                            MirValueKind::Unary {
                                op: MirUnOp::Neg,
                                operand: MirOperand::Place(place(1)),
                            },
                        ),
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: Span::default(),
                    },
                    span: Span::default(),
                }],
                return_ty: vacuum,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: Span::default(),
            }],
        };
        let errors = validate(&program, &types);
        assert!(errors.is_empty(), "{policy:?}: {errors:?}");
    }
}
