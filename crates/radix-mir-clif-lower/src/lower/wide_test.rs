use super::*;
use radix_lexer::Span;
use radix_mir::{MirBlock, MirBlockId, MirStatement, MirTemp, MirTerminator, MirValue};

fn returned_shift(table: &mut TypeTable, width: NumericWidth) -> MirFunction {
    let ty = MirType::semantic(table.intern(Type::SizedNumeric(Primitive::Int, width)));
    let span = Span::default();
    let id = MirTempId(0);
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![MirTemp { id, ty, span }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(id),
                    value: MirValue {
                        id: MirValueId(0),
                        ty,
                        span,
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Shl,
                            lhs: MirOperand::Constant(MirConstant::Int(1)),
                            rhs: MirOperand::Constant(MirConstant::Int(63)),
                        },
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(id))),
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
    }
}

#[test]
fn returned_u64_shift_uses_exact_pattern_abi_but_signed_shift_does_not() {
    let mut table = TypeTable::new();
    let unsigned = returned_shift(&mut table, NumericWidth::U64);
    let facts = PatternFacts::of_program(
        &table,
        &MirProgram {
            functions: vec![unsigned],
        },
    );
    assert!(facts.returns(MirFunctionId(0)));
    let signed = returned_shift(&mut table, NumericWidth::I64);
    let facts = PatternFacts::of_program(
        &table,
        &MirProgram {
            functions: vec![signed],
        },
    );
    assert!(!facts.returns(MirFunctionId(0)));
}

#[test]
fn checked_u64_store_keeps_shift_call_result_exact() {
    use radix_mir::{
        MirCallee, MirConversion, MirConversionFlavor, MirLocal, MirLocalId, MirRuntimeCall,
    };
    let mut table = TypeTable::new();
    let mut helper = returned_shift(&mut table, NumericWidth::U64);
    helper.id = MirFunctionId(1);
    let u64_ty = helper.return_ty;
    let text = MirType::semantic(table.primitive(Primitive::String));
    let unit = MirType::semantic(table.primitive(Primitive::Void));
    let span = Span::default();
    helper.error_ty = Some(text);
    helper.params = vec![radix_mir::MirParam {
        local: MirLocalId(0),
        name: None,
        ty: u64_ty,
        mode: MirParamMode::Owned,
        span,
    }];
    helper.locals = vec![MirLocal {
        id: MirLocalId(0),
        name: None,
        ty: u64_ty,
        mutable: false,
        span,
    }];
    if let MirStatementKind::Assign {
        value:
            MirValue {
                kind: MirValueKind::Binary { lhs, .. },
                ..
            },
        ..
    } = &mut helper.blocks[0].statements[0].kind
    {
        *lhs = MirOperand::Place(MirPlace::local(MirLocalId(0)));
    }
    let mut caller = returned_shift(&mut table, NumericWidth::U64);
    caller.return_ty = unit;
    caller.temps = vec![
        MirTemp {
            id: MirTempId(0),
            ty: u64_ty,
            span,
        },
        MirTemp {
            id: MirTempId(1),
            ty: text,
            span,
        },
        MirTemp {
            id: MirTempId(2),
            ty: u64_ty,
            span,
        },
    ];
    caller.locals = vec![MirLocal {
        id: MirLocalId(0),
        name: None,
        ty: u64_ty,
        mutable: true,
        span,
    }];
    caller.blocks = vec![
        MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::TryCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    callee: MirCallee::Function(helper.id),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    ok_block: MirBlockId(1),
                    error_place: MirPlace::temp(MirTempId(1)),
                    error_block: MirBlockId(1),
                },
                span,
            },
            span,
        },
        MirBlock {
            id: MirBlockId(1),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(2))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                store: Some(radix_hir::HirStoreSite {
                                    kind: radix_hir::HirStoreKind::Assignment,
                                    slot: None,
                                    inferred_from: None,
                                    inferred_text: None,
                                }),
                                flavor: MirConversionFlavor::Runtime,
                                source_ty: u64_ty,
                                target_ty: u64_ty,
                                params: vec![],
                                recovery: None,
                                recovery_block: None,
                                struct_defaults: vec![],
                            }),
                            args: vec![MirOperand::Temp(MirTempId(0))],
                            return_ty: u64_ty,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            ty: u64_ty,
                            kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(2))),
                            span,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        },
    ];
    let facts = PatternFacts::of_program(
        &table,
        &MirProgram {
            functions: vec![caller.clone(), helper],
        },
    );
    assert!(facts.param(MirFunctionId(1), 0));
    let (wide, plan) = bit_pattern_plan(
        &table,
        &caller,
        &FxHashSet::default(),
        &FxHashSet::default(),
        None,
        &facts,
        false,
    );
    assert!(wide.contains(&MirTempId(2)));
    let plan = plan.expect("checked store preserves the exact flow");
    assert!(plan.contains(&Slot::Temp(MirTempId(0))));
    assert!(plan.contains(&Slot::Temp(MirTempId(2))));
    assert!(plan.contains(&Slot::Local(MirLocalId(0))));
}

#[test]
fn written_u64_parameter_is_not_an_exact_pattern_parameter() {
    let mut table = TypeTable::new();
    let mut function = returned_shift(&mut table, NumericWidth::U64);
    let ty = function.return_ty;
    let span = Span::default();
    let local = radix_mir::MirLocalId(0);
    function.params.push(radix_mir::MirParam {
        local,
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span,
    });
    function.locals.push(radix_mir::MirLocal {
        id: local,
        name: None,
        ty,
        mutable: true,
        span,
    });
    function.blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(local),
                value: MirValue {
                    id: MirValueId(1),
                    ty,
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                    span,
                },
            },
            span,
        },
    );
    let facts = PatternFacts::of_program(
        &table,
        &MirProgram {
            functions: vec![function],
        },
    );
    assert!(facts.returns(MirFunctionId(0)));
    assert!(!facts.param(MirFunctionId(0), 0));
}

#[test]
fn exact_return_facts_follow_wrappers_but_not_unseeded_cycles() {
    use radix_mir::MirCallee;
    let mut table = TypeTable::new();
    let source = returned_shift(&mut table, NumericWidth::U64);
    let wrapper = |id, callee| {
        let mut f = source.clone();
        f.id = MirFunctionId(id);
        f.blocks[0].statements = vec![MirStatement {
            kind: MirStatementKind::Call {
                destination: Some(MirPlace::temp(MirTempId(0))),
                callee: MirCallee::Function(MirFunctionId(callee)),
                args: vec![],
            },
            span: Span::default(),
        }];
        f
    };
    // Reverse dependency order requires more than one pass. A cycle without a
    // proven source must not acquire an exact-return fact by speculation.
    let program = MirProgram {
        functions: vec![
            wrapper(2, 1),
            wrapper(1, 0),
            wrapper(3, 4),
            wrapper(4, 3),
            source.clone(),
        ],
    };
    let facts = PatternFacts::of_program(&table, &program);
    assert!(facts.returns(MirFunctionId(0)));
    assert!(facts.returns(MirFunctionId(1)));
    assert!(facts.returns(MirFunctionId(2)));
    assert!(!facts.returns(MirFunctionId(3)));
    assert!(!facts.returns(MirFunctionId(4)));
    let (_, plan) = bit_pattern_plan(
        &table,
        &program.functions[0],
        &FxHashSet::default(),
        &FxHashSet::default(),
        None,
        &facts,
        true,
    );
    assert!(plan.is_some_and(|plan| plan.contains(&Slot::Temp(MirTempId(0)))));
}

/// A `b64 ↦ u64` read summed through a widened (`> 64`-bit) intermediate and narrowed back by
/// a checked conversion: the exact flow plan admits the widened arithmetic (the limb handle
/// keeps the whole value), so the plan holds instead of voiding on the wide-int temporary.
#[test]
fn wide_int_arithmetic_keeps_the_b64_to_u64_pattern_plan() {
    use radix_mir::{MirConversion, MirConversionFlavor, MirLocal, MirLocalId, MirRuntimeCall};
    let mut table = TypeTable::new();
    let bits64 = MirType::semantic(table.intern(Type::Bits(BitsWidth::B64)));
    let u64_ty =
        MirType::semantic(table.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let u128_ty = MirType::semantic(table.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(128),
    )));
    let bool_ty = MirType::semantic(table.primitive(Primitive::Bool));
    let span = Span::default();
    let convert = |source_ty, target_ty| MirRuntimeCall {
        intrinsic: MirIntrinsic::Convert(MirConversion {
            store: None,
            flavor: MirConversionFlavor::Runtime,
            source_ty,
            target_ty,
            params: vec![],
            recovery: None,
            recovery_block: None,
            struct_defaults: vec![],
        }),
        args: vec![],
        return_ty: target_ty,
    };
    let mut read = convert(bits64, u64_ty);
    read.args = vec![MirOperand::Constant(MirConstant::UInt(0))];
    let mut narrow = convert(u128_ty, u64_ty);
    narrow.args = vec![MirOperand::Temp(MirTempId(2))];
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: u64_ty,
            mutable: false,
            span,
        }],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: u64_ty,
                span,
            },
            MirTemp {
                id: MirTempId(1),
                ty: u64_ty,
                span,
            },
            MirTemp {
                id: MirTempId(2),
                ty: u128_ty,
                span,
            },
            MirTemp {
                id: MirTempId(3),
                ty: u64_ty,
                span,
            },
            MirTemp {
                id: MirTempId(4),
                ty: bool_ty,
                span,
            },
        ],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        call: read,
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(1))),
                        call: {
                            let mut second_read = convert(bits64, u64_ty);
                            second_read.args =
                                vec![MirOperand::Constant(MirConstant::UInt(u64::MAX))];
                            second_read
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(2)),
                        value: MirValue {
                            id: MirValueId(0),
                            ty: u128_ty,
                            span,
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Temp(MirTempId(0)),
                                rhs: MirOperand::Temp(MirTempId(1)),
                            },
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(3))),
                        call: narrow,
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: MirValue {
                            id: MirValueId(1),
                            ty: u64_ty,
                            span,
                            kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(3))),
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(4)),
                        value: MirValue {
                            id: MirValueId(2),
                            ty: bool_ty,
                            span,
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Eq,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::UInt(127)),
                            },
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(4)))),
                span,
            },
            span,
        }],
        return_ty: bool_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let facts = PatternFacts::default();
    assert!(bit_pattern_admitted(&table, &function, &facts));
    let (wide, plan) = bit_pattern_plan(
        &table,
        &function,
        &FxHashSet::default(),
        &FxHashSet::default(),
        None,
        &facts,
        false,
    );
    // The widened temporary is not a cap-int slot; only the two reads stay exact, and the
    // local holding the narrowed result is an ordinary slot whose u64 readers zero-extend.
    assert!(!wide.contains(&MirTempId(2)));
    let plan = plan.expect("widened arithmetic keeps the exact flow plan");
    assert!(plan.contains(&Slot::Temp(MirTempId(0))));
    assert!(plan.contains(&Slot::Temp(MirTempId(1))));
    assert!(!plan.contains(&Slot::Temp(MirTempId(2))));
    assert!(!plan.contains(&Slot::Local(MirLocalId(0))));
}

/// Storing a `b64 ↦ u64` result directly into a `tensor<u64, [1]>` element keeps the exact flow
/// plan admitted, while smaller element types (`i32`) remain rejected.
#[test]
fn u64_tensor_element_store_keeps_b64_to_u64_pattern_plan() {
    use radix_mir::{
        MirConversion, MirConversionFlavor, MirLocal, MirLocalId, MirProjection, MirRuntimeCall,
    };
    let mut table = TypeTable::new();
    let bits64 = MirType::semantic(table.intern(Type::Bits(BitsWidth::B64)));
    let u64_ty =
        MirType::semantic(table.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let i32_ty =
        MirType::semantic(table.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32)));
    let extent = table.intern_index(radix_types::IndexExpr::Literal(1));
    let u64_tensor_ty = MirType::semantic(table.tensor_with_shape(u64_ty.semantic_id(), extent));
    let i32_tensor_ty = MirType::semantic(table.tensor_with_shape(i32_ty.semantic_id(), extent));
    let span = Span::default();

    let build = |tensor_ty: MirType| MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: tensor_ty,
            mutable: true,
            span,
        }],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: u64_ty,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                store: None,
                                flavor: MirConversionFlavor::Runtime,
                                source_ty: bits64,
                                target_ty: u64_ty,
                                params: vec![],
                                recovery: None,
                                recovery_block: None,
                                struct_defaults: vec![],
                            }),
                            args: vec![MirOperand::Constant(MirConstant::UInt(1 << 63))],
                            return_ty: u64_ty,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![MirProjection::Index(MirOperand::Constant(
                                MirConstant::Int(0),
                            ))],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            ty: u64_ty,
                            span,
                            kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: MirType::semantic(table.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let facts = PatternFacts::default();
    assert!(bit_pattern_admitted(&table, &build(u64_tensor_ty), &facts));
    assert!(!bit_pattern_admitted(&table, &build(i32_tensor_ty), &facts));
}
