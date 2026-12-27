use super::*;

/// A non-native integer cell program: a whole-word constant lands in the cell
/// through a checked store site of `kind` and the cell is the entry result.
fn non_native_store_program(
    cell: MirType,
    number: MirType,
    value: i64,
    slot: radix_lexer::Symbol,
    kind: radix_hir::HirStoreKind,
) -> MirProgram {
    let store = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(0))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: Some(radix_hir::HirStoreSite {
                        kind,
                        slot: Some(slot),
                        inferred_from: None,
                        inferred_text: None,
                    }),
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: number.clone(),
                    target_ty: cell.clone(),
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Constant(MirConstant::Int(value))],
                return_ty: cell.clone(),
            },
        },
        span: Span::default(),
    };
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![integer_local(0, cell.clone())],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: number,
                span: Span::default(),
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![store],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: cell,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

/// Lower and run one non-native store image, returning the tagged result cell.
fn run_non_native_store_image(
    types: &TypeTable,
    interner: &Interner,
    structs: &crate::StructMeta,
    program: &MirProgram,
) -> [i64; 2] {
    run_non_native_arithmetic_image(types, interner, structs, program, false, false)
}

fn run_non_native_arithmetic_image(
    types: &TypeTable,
    interner: &Interner,
    structs: &crate::StructMeta,
    program: &MirProgram,
    trap_probe: bool,
    message_probe: bool,
) -> [i64; 2] {
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            probe_tokens as *const u8,
        ),
        (
            crate::abi::CALL_ENTER.name,
            call_boundary_value as *const u8,
        ),
        (
            crate::abi::CALL_LEAVE.name,
            call_boundary_value as *const u8,
        ),
        (
            crate::abi::TRAP.name,
            if message_probe {
                non_native_message_trap_probe as *const u8
            } else {
                trap_value as *const u8
            },
        ),
        (crate::abi::TRAP_FAULT.name, trap_fault_value as *const u8),
        (
            crate::abi::TRAP_STORE.name,
            if trap_probe {
                trap_store_probe as *const u8
            } else {
                trap_store_value as *const u8
            },
        ),
        (
            crate::abi::TRAP_STORE_WIDE.name,
            if trap_probe {
                trap_store_wide_probe as *const u8
            } else {
                trap_store_wide_value as *const u8
            },
        ),
    ];
    let input = ProgramInput {
        structs,
        program,
        types,
        interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit =
        lower_program_jit_value(&input, &symbols).expect("a non-native scalar store image emits");
    let mut probe = EmptyEntryProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: the token callback uses the hidden arena only as this live probe, and `cell` has
    // room for the two words the shim stores.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    cell
}

/// A non-native scalar occupies the whole-word `i64` carrier, and a checked
/// store keeps the exact K-bit boundary on the values it admits: every carrier
/// band (1..8, 9..16, 17..32, 33..63 bits) stores and hands back its extreme
/// in-range value unchanged, in the same range contract the MIR runner
/// enforces. The out-of-range trap itself is only reachable at runtime; the
/// emission test pins its emitted boundary.
#[test]
fn non_native_cells_store_their_exact_boundary_values() {
    let structs = crate::StructMeta::default();
    let bands = [
        (NumericWidth::UnsignedBits(1), 1_i64),
        (NumericWidth::UnsignedBits(7), 127),
        (NumericWidth::UnsignedBits(9), 511),
        (NumericWidth::UnsignedBits(15), 32_767),
        (NumericWidth::UnsignedBits(17), 131_071),
        (NumericWidth::UnsignedBits(31), 2_147_483_647),
        (NumericWidth::UnsignedBits(33), 8_589_934_591),
        (NumericWidth::SignedBits(7), -64),
        (NumericWidth::SignedBits(9), -256),
        (NumericWidth::SignedBits(15), -16_384),
        (NumericWidth::SignedBits(17), -65_536),
        (NumericWidth::SignedBits(31), -(1_i64 << 30)),
        (NumericWidth::SignedBits(33), -(1_i64 << 32)),
        (NumericWidth::UnsignedBits(24), 16_777_215),
        (NumericWidth::UnsignedBits(63), i64::MAX),
        (NumericWidth::SignedBits(2), -2),
        (NumericWidth::SignedBits(2), 1),
        (NumericWidth::SignedBits(20), -524_288),
        (NumericWidth::SignedBits(20), 524_287),
        (NumericWidth::SignedBits(40), -(1_i64 << 39)),
        (NumericWidth::SignedBits(40), (1_i64 << 39) - 1),
        (NumericWidth::SignedBits(63), -(1_i64 << 62)),
        (NumericWidth::SignedBits(63), (1_i64 << 62) - 1),
    ];
    for (width, value) in bands {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let slot = interner.intern("cell");
        let cell = MirType::semantic(types.sized_numeric(Primitive::Int, width));
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let program = non_native_store_program(
            cell,
            number,
            value,
            slot,
            radix_hir::HirStoreKind::Declaration,
        );
        let [tag, bits] = run_non_native_store_image(&types, &interner, &structs, &program);
        assert_eq!(tag, crate::abi::TAG_INT, "{width:?} store tag");
        assert_eq!(bits, value, "{width:?} exact store boundary");
    }
}

/// Exercise the typed argument and return boundaries as well as the entry result cell.
/// These value checks do not establish the physical type of the local slots.
#[test]
fn non_native_calls_round_trip_carrier_transition_values() {
    let structs = crate::StructMeta::default();
    for bits in [7, 8, 9, 15, 16, 17, 31, 32, 33, 63] {
        for signed in [false, true] {
            let width = if signed {
                NumericWidth::SignedBits(bits)
            } else {
                NumericWidth::UnsignedBits(bits)
            };
            let value = if signed {
                -(1_i64 << (bits - 1))
            } else {
                i64::try_from((1_u64 << bits) - 1).expect("u63 fits i64")
            };
            let mut types = TypeTable::new();
            let mut interner = Interner::new();
            let slot = interner.intern("cell");
            let cell = MirType::semantic(types.sized_numeric(Primitive::Int, width));
            let number = MirType::semantic(types.primitive(Primitive::Int));
            let mut program = non_native_store_program(
                cell,
                number,
                value,
                slot,
                radix_hir::HirStoreKind::Declaration,
            );
            let mut callee = program.functions[0].clone();
            callee.id = MirFunctionId(1);
            callee.params = vec![owned_param(0, cell)];
            callee.blocks[0].statements.clear();
            program.functions[0].temps[0].ty = cell;
            program.functions[0].blocks[0]
                .statements
                .push(MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    },
                    span: Span::default(),
                });
            program.functions[0].blocks[0].terminator.kind =
                MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0))));
            program.functions.push(callee);
            let result = run_non_native_store_image(&types, &interner, &structs, &program);
            assert_eq!(result, [crate::abi::TAG_INT, value], "{width:?}");
        }
    }
}

/// A call result written through a variant field crosses a runtime record cell.
#[test]
fn non_native_projected_call_results_round_trip() {
    for (width, value) in [
        (NumericWidth::SignedBits(7), -64),
        (NumericWidth::UnsignedBits(9), 511),
        (NumericWidth::SignedBits(17), -65_536),
        (NumericWidth::UnsignedBits(33), 8_589_934_591),
    ] {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let field = interner.intern("value");
        let enum_def = radix_hir::DefId(13);
        let variant = radix_hir::DefId(14);
        let cell = MirType::semantic(types.sized_numeric(Primitive::Int, width));
        let record = MirType::semantic(types.intern(radix_types::Type::Enum(enum_def)));
        let projected = MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![MirProjection::VariantField { variant, field }],
        };
        let mut program = non_native_store_program(
            cell,
            cell,
            value,
            field,
            radix_hir::HirStoreKind::Declaration,
        );
        let mut callee = program.functions[0].clone();
        callee.id = MirFunctionId(1);
        callee.params = vec![owned_param(0, cell)];
        callee.blocks[0].statements.clear();
        let entry = &mut program.functions[0];
        entry.locals = vec![integer_local(0, record)];
        entry.blocks[0].statements = vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::EnumVariant(variant),
                        ty: record,
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: field,
                            value: MirOperand::Constant(MirConstant::Int(0)),
                        }]),
                    },
                },
                span: Span::default(),
            },
            MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(projected.clone()),
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: vec![MirOperand::Constant(MirConstant::Int(value))],
                },
                span: Span::default(),
            },
        ];
        entry.blocks[0].terminator.kind =
            MirTerminatorKind::Return(Some(MirOperand::Place(projected)));
        program.functions.push(callee);
        let mut structs = crate::StructMeta::default();
        structs.order.insert(variant, vec![field]);
        structs
            .fields
            .insert(variant, [(field, cell)].into_iter().collect());
        structs.enum_variants.insert(enum_def, vec![variant]);
        let result = run_unit_parameter_image(&types, &interner, &structs, &program);
        assert_eq!(result, [crate::abi::TAG_INT, value], "{width:?}");
    }
}

#[test]
fn non_native_wrapping_stores_and_arithmetic_reduce_exact_width() {
    let structs = crate::StructMeta::default();
    for (width, value, expected) in [
        (NumericWidth::UnsignedBits(63), -1, i64::MAX),
        (NumericWidth::UnsignedBits(7), 128, 0),
        (NumericWidth::SignedBits(7), 64, -64),
        (NumericWidth::SignedBits(7), -65, 63),
        (NumericWidth::UnsignedBits(1), 2, 0),
        (NumericWidth::SignedBits(2), 2, -2),
        (NumericWidth::SignedBits(2), -3, 1),
        (NumericWidth::UnsignedBits(17), 1 << 17, 0),
        (NumericWidth::SignedBits(17), 1 << 16, -(1 << 16)),
        (NumericWidth::UnsignedBits(33), 1 << 33, 0),
        (NumericWidth::SignedBits(33), 1 << 32, -(1_i64 << 32)),
        (NumericWidth::SignedBits(63), 1 << 62, -(1_i64 << 62)),
    ] {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let slot = interner.intern("cell");
        let cell = MirType::semantic(types.intern(radix_types::Type::ModularWord(width)));
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let program = non_native_store_program(
            cell,
            number,
            value,
            slot,
            radix_hir::HirStoreKind::Declaration,
        );
        let [tag, bits] = run_non_native_store_image(&types, &interner, &structs, &program);
        assert_eq!((tag, bits), (crate::abi::TAG_INT, expected), "{width:?}");
    }
    for (width, lhs, rhs, expected) in [
        (NumericWidth::UnsignedBits(63), i64::MAX, 1, 0),
        (NumericWidth::SignedBits(7), 63, 1, -64),
        (NumericWidth::UnsignedBits(1), 1, 1, 0),
        (NumericWidth::SignedBits(2), 1, 1, -2),
        (NumericWidth::SignedBits(2), -2, -2, 0),
        (NumericWidth::UnsignedBits(17), 131_071, 1, 0),
        (NumericWidth::SignedBits(17), 65_535, 1, -65_536),
        (NumericWidth::UnsignedBits(33), 8_589_934_591, 1, 0),
        (
            NumericWidth::SignedBits(33),
            (1_i64 << 32) - 1,
            1,
            -(1_i64 << 32),
        ),
        (
            NumericWidth::SignedBits(63),
            (1_i64 << 62) - 1,
            1,
            -(1_i64 << 62),
        ),
    ] {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let slot = interner.intern("cell");
        let cell = MirType::semantic(types.intern(radix_types::Type::ModularWord(width)));
        let mut program =
            non_native_store_program(cell, cell, 0, slot, radix_hir::HirStoreKind::Declaration);
        program.functions[0].blocks[0].statements = vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Constant(MirConstant::Int(lhs)),
                        rhs: MirOperand::Constant(MirConstant::Int(rhs)),
                    },
                    ty: cell,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        }];
        program.functions[0].blocks[0].terminator.kind =
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0))));
        let [tag, bits] = run_non_native_store_image(&types, &interner, &structs, &program);
        assert_eq!(
            (tag, bits),
            (crate::abi::TAG_INT, expected),
            "{width:?} add"
        );
    }
}

#[test]
fn non_native_modular_binary_operations_reduce_results() {
    let structs = crate::StructMeta::default();
    for (width, op, lhs, rhs, expected) in [
        (NumericWidth::SignedBits(7), MirBinOp::Shr, 512, 9, 4),
        (NumericWidth::SignedBits(7), MirBinOp::Shr, -513, 9, -5),
        (NumericWidth::SignedBits(7), MirBinOp::Shr, 63, 2, 15),
        (NumericWidth::I8, MirBinOp::Shr, 1024, 10, 4),
        (NumericWidth::UnsignedBits(9), MirBinOp::Shr, 4096, -1, 8),
        (NumericWidth::SignedBits(7), MirBinOp::Sub, -64, 1, 63),
        (NumericWidth::SignedBits(7), MirBinOp::Mul, 32, 3, -32),
        (NumericWidth::UnsignedBits(9), MirBinOp::Mul, 511, 2, 510),
        (NumericWidth::SignedBits(2), MirBinOp::Div, -2, -1, -2),
        (NumericWidth::SignedBits(7), MirBinOp::Mod, -7, 3, 2),
        (
            NumericWidth::UnsignedBits(33),
            MirBinOp::Shr,
            (1_i64 << 32),
            1,
            1_i64 << 31,
        ),
        (NumericWidth::UnsignedBits(1), MirBinOp::Shl, 1, 1, 0),
        (NumericWidth::SignedBits(63), MirBinOp::BitXor, -1, 1, -2),
    ] {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let slot = interner.intern("cell");
        let cell = MirType::semantic(types.intern(radix_types::Type::ModularWord(width)));
        let mut program =
            non_native_store_program(cell, cell, 0, slot, radix_hir::HirStoreKind::Declaration);
        program.functions[0].blocks[0].statements = vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Binary {
                        op,
                        lhs: MirOperand::Constant(MirConstant::Int(lhs)),
                        rhs: MirOperand::Constant(MirConstant::Int(rhs)),
                    },
                    ty: cell,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        }];
        program.functions[0].blocks[0].terminator.kind =
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0))));
        assert_eq!(
            run_non_native_store_image(&types, &interner, &structs, &program),
            [crate::abi::TAG_INT, expected],
            "{width:?} {op:?}"
        );
    }
}

#[test]
fn non_native_modular_operations_match_runner_value_semantics() {
    use radix_mir_values::{
        Value,
        value::{
            modular_word_bitnot, modular_word_bitwise_binop, modular_word_neg,
            modular_word_numeric_binop,
        },
    };

    let structs = crate::StructMeta::default();
    for width in [
        NumericWidth::UnsignedBits(1),
        NumericWidth::SignedBits(2),
        NumericWidth::SignedBits(7),
        NumericWidth::UnsignedBits(9),
        NumericWidth::SignedBits(17),
        NumericWidth::UnsignedBits(33),
        NumericWidth::SignedBits(63),
        NumericWidth::UnsignedBits(63),
        NumericWidth::I8,
        NumericWidth::U8,
        NumericWidth::I16,
        NumericWidth::U16,
    ] {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let slot = interner.intern("cell");
        let cell = MirType::semantic(types.intern(radix_types::Type::ModularWord(width)));
        let (bits, min, max) = match width {
            NumericWidth::SignedBits(bits) => {
                (bits, -(1_i64 << (bits - 1)), (1_i64 << (bits - 1)) - 1)
            }
            NumericWidth::UnsignedBits(bits) => (bits, 0, ((1_u64 << bits) - 1) as i64),
            NumericWidth::I8 => (8, -128, 127),
            NumericWidth::U8 => (8, 0, 255),
            NumericWidth::I16 => (16, -32768, 32767),
            NumericWidth::U16 => (16, 0, 65535),
            _ => unreachable!(),
        };
        for (op, lhs, rhs) in [
            (MirBinOp::Add, max, 1),
            (MirBinOp::Sub, min, 1),
            (MirBinOp::Mul, max, 2),
            (MirBinOp::Div, min, -1),
            (MirBinOp::Shl, max, i64::from(bits - 1)),
            (MirBinOp::Shl, max, i64::from(bits)),
            (MirBinOp::Shr, min, i64::from(bits - 1)),
            (MirBinOp::Shr, min, i64::from(bits)),
            (MirBinOp::Add, i64::MAX, 1),
            (MirBinOp::Sub, i64::MIN, 1),
            (MirBinOp::Mul, i64::MAX, 3),
            (MirBinOp::Div, -17, 3),
            (MirBinOp::Div, i64::MIN, -1),
            (MirBinOp::Mod, -17, 3),
            (MirBinOp::Mod, 17, -3),
            (MirBinOp::BitAnd, -7, 13),
            (MirBinOp::BitOr, -7, 13),
            (MirBinOp::BitXor, -7, 13),
            (MirBinOp::Shl, 3, 63),
            (MirBinOp::Shl, -7, -1),
            (MirBinOp::Shr, 1024, 80),
            (MirBinOp::Shr, -1025, -1),
        ] {
            let reference = if matches!(
                op,
                MirBinOp::Add | MirBinOp::Sub | MirBinOp::Mul | MirBinOp::Div | MirBinOp::Mod
            ) {
                modular_word_numeric_binop(
                    Value::Int(lhs),
                    Value::Int(rhs),
                    op,
                    width,
                    Span::default(),
                )
            } else {
                modular_word_bitwise_binop(
                    Value::Int(lhs),
                    Value::Int(rhs),
                    op,
                    width,
                    Span::default(),
                )
            }
            .expect("runner value operation");
            let Value::Int(expected) = reference else {
                panic!("unexpected runner carrier")
            };
            let mut program =
                non_native_store_program(cell, cell, 0, slot, radix_hir::HirStoreKind::Declaration);
            program.functions[0].blocks[0].statements = vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op,
                            lhs: MirOperand::Constant(MirConstant::Int(lhs)),
                            rhs: MirOperand::Constant(MirConstant::Int(rhs)),
                        },
                        ty: cell,
                        span: Span::default(),
                    },
                },
                span: Span::default(),
            }];
            program.functions[0].blocks[0].terminator.kind =
                MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0))));
            assert_eq!(
                run_non_native_store_image(&types, &interner, &structs, &program),
                [crate::abi::TAG_INT, expected],
                "{width:?} {lhs} {op:?} {rhs}"
            );
        }
        for (op, operand) in [
            (MirUnOp::Neg, min),
            (MirUnOp::Neg, max),
            (MirUnOp::BitNot, min),
            (MirUnOp::BitNot, max),
            (MirUnOp::BitNot, -1),
        ] {
            let reference = match op {
                MirUnOp::Neg => modular_word_neg(Value::Int(operand), width, Span::default()),
                MirUnOp::BitNot => modular_word_bitnot(Value::Int(operand), width, Span::default()),
                _ => unreachable!(),
            }
            .expect("runner value operation");
            let Value::Int(expected) = reference else {
                panic!("unexpected runner carrier")
            };
            let mut program =
                non_native_store_program(cell, cell, 0, slot, radix_hir::HirStoreKind::Declaration);
            program.functions[0].blocks[0].statements = vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Unary {
                            op,
                            operand: MirOperand::Constant(MirConstant::Int(operand)),
                        },
                        ty: cell,
                        span: Span::default(),
                    },
                },
                span: Span::default(),
            }];
            program.functions[0].blocks[0].terminator.kind =
                MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0))));
            assert_eq!(
                run_non_native_store_image(&types, &interner, &structs, &program),
                [crate::abi::TAG_INT, expected],
                "{width:?} {op:?} {operand}"
            );
        }
    }
}

/// Compute exactly, then apply the destination policy at the typed store.
fn non_native_arithmetic_program(
    cell: MirType,
    number: MirType,
    slot: radix_lexer::Symbol,
    op: MirBinOp,
    lhs: i64,
    rhs: i64,
) -> MirProgram {
    let mut program =
        non_native_store_program(cell, number, 0, slot, radix_hir::HirStoreKind::Declaration);
    let store = &mut program.functions[0].blocks[0].statements[0];
    let MirStatementKind::RuntimeCall { call, .. } = &mut store.kind else {
        unreachable!()
    };
    call.args = vec![MirOperand::Temp(MirTempId(0))];
    program.functions[0].blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Binary {
                        op,
                        lhs: MirOperand::Constant(MirConstant::Int(lhs)),
                        rhs: MirOperand::Constant(MirConstant::Int(rhs)),
                    },
                    ty: number,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        },
    );
    program
}

unsafe extern "C" fn non_native_message_trap_probe(
    _arena: *mut std::ffi::c_void,
    message: *const u8,
    length: i64,
) {
    use std::io::Write;
    let bytes = unsafe { std::slice::from_raw_parts(message, usize::try_from(length).unwrap()) };
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "trap={}", String::from_utf8_lossy(bytes)).unwrap();
    stdout.flush().unwrap();
    std::process::exit(88);
}

#[test]
fn non_native_division_by_zero_failure_parity() {
    const CHILD: &str = "FABER_CLIF_DIV_ZERO_CASE";
    let cases = [
        (false, MirBinOp::Div),
        (false, MirBinOp::Mod),
        (true, MirBinOp::Div),
        (true, MirBinOp::Mod),
    ];
    let run_case = |index: usize| {
        let (modular, op) = cases[index];
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let slot = interner.intern("cell");
        let width = NumericWidth::SignedBits(7);
        let cell = MirType::semantic(types.intern(radix_types::Type::ModularWord(width)));
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let mut program = non_native_arithmetic_program(cell, number, slot, op, 1, 0);
        if modular {
            program =
                non_native_store_program(cell, cell, 0, slot, radix_hir::HirStoreKind::Declaration);
            program.functions[0].blocks[0].statements = vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op,
                            lhs: MirOperand::Constant(MirConstant::Int(1)),
                            rhs: MirOperand::Constant(MirConstant::Int(0)),
                        },
                        ty: cell,
                        span: Span::default(),
                    },
                },
                span: Span::default(),
            }];
            program.functions[0].blocks[0].terminator.kind =
                MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0))));
        }
        (types, interner, program)
    };
    if let Ok(index) = std::env::var(CHILD) {
        let (types, interner, program) = run_case(index.parse().unwrap());
        run_non_native_arithmetic_image(
            &types,
            &interner,
            &crate::StructMeta::default(),
            &program,
            false,
            true,
        );
        panic!("zero divisor returned");
    }
    let name = format!(
        "{}::non_native_division_by_zero_failure_parity",
        module_path!()
            .split_once("::")
            .map_or(module_path!(), |(_, path)| path)
    );
    for (index, (modular, _)) in cases.iter().enumerate() {
        let message = if *modular {
            radix_runtime_contract::trap::text::MODULUS_DIVISION_FAILED
        } else {
            radix_runtime_contract::trap::text::NUMERUS_DIVISION_FAILED
        };
        let child = Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg(&name)
            .arg("--nocapture")
            .env(CHILD, index.to_string())
            .output()
            .unwrap();
        assert_eq!(child.status.code(), Some(88), "{:?}", child);
        assert!(
            String::from_utf8_lossy(&child.stdout)
                .lines()
                .any(|line| line == format!("trap={message}"))
        );
    }
}

#[test]
fn signed_shift_sign_bit_is_exact_in_jit() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let slot = interner.intern("cell");
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let cell = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64));
    let structs = crate::StructMeta::default();
    for (lhs, rhs, expected) in [(-1, 63, i64::MIN), (-1, 62, -(1_i64 << 62)), (0, 64, 0)] {
        let program = non_native_arithmetic_program(cell, number, slot, MirBinOp::Shl, lhs, rhs);
        let [tag, value] =
            run_non_native_arithmetic_image(&types, &interner, &structs, &program, false, false);
        assert_eq!((tag, value), (crate::abi::TAG_INT, expected));
    }
}

#[test]
fn non_native_policy_arithmetic_matches_interpreter() {
    let structs = crate::StructMeta::default();
    for width in [
        NumericWidth::UnsignedBits(1),
        NumericWidth::SignedBits(2),
        NumericWidth::SignedBits(7),
        NumericWidth::UnsignedBits(9),
        NumericWidth::SignedBits(17),
        NumericWidth::UnsignedBits(33),
        NumericWidth::SignedBits(63),
        NumericWidth::UnsignedBits(63),
        NumericWidth::I8,
        NumericWidth::U8,
        NumericWidth::I16,
        NumericWidth::U16,
    ] {
        for policy in 0..3 {
            let mut types = TypeTable::new();
            let mut interner = Interner::new();
            let slot = interner.intern("cell");
            let cell = MirType::semantic(match policy {
                0 => types.intern(radix_types::Type::ModularWord(width)),
                1 => types.intern(radix_types::Type::SaturatingWord(width)),
                _ => types.sized_numeric(Primitive::Int, width),
            });
            let number = MirType::semantic(types.primitive(Primitive::Int));
            let (min, max) = radix_mir_values::value::int_width_range(width);
            for (op, lhs, rhs) in [
                (MirBinOp::Add, 0, 1),
                (MirBinOp::Sub, 1, 1),
                (MirBinOp::Mul, 1, 1),
                (MirBinOp::Div, 1, 1),
                (MirBinOp::Mod, 1, 1),
                (MirBinOp::Shl, 1, 0),
                (MirBinOp::Shr, 1, 1),
                (MirBinOp::BitAnd, 1, 0),
                (MirBinOp::BitOr, 0, 1),
                (MirBinOp::BitXor, 1, 1),
                (MirBinOp::Add, max as i64, 1),
                (MirBinOp::Sub, min as i64, 1),
                (MirBinOp::Mul, max as i64, 2),
                (MirBinOp::Add, -1, 0),
                (MirBinOp::Add, min as i64, 0),
                (MirBinOp::Sub, max as i64, 0),
                (MirBinOp::Mul, min as i64, 1),
                (MirBinOp::Div, max as i64, 2),
                (MirBinOp::Div, min as i64, 2),
                (MirBinOp::Mod, max as i64, 2),
                (MirBinOp::Mod, min as i64, 2),
                (MirBinOp::Shl, 1, 1),
                (MirBinOp::Shl, max as i64, 1),
                (MirBinOp::Shl, min as i64, 1),
                (MirBinOp::Shr, max as i64, 1),
                (MirBinOp::Shr, min as i64, 1),
                (MirBinOp::BitAnd, min as i64, max as i64),
                (MirBinOp::BitOr, min as i64, max as i64),
                (MirBinOp::BitXor, min as i64, max as i64),
                (MirBinOp::BitAnd, -1, max as i64),
                (MirBinOp::BitOr, -1, 0),
                (MirBinOp::BitXor, -1, 0),
            ] {
                let exact = match op {
                    MirBinOp::Add => i128::from(lhs) + i128::from(rhs),
                    MirBinOp::Sub => i128::from(lhs) - i128::from(rhs),
                    MirBinOp::Mul => i128::from(lhs) * i128::from(rhs),
                    MirBinOp::Div => i128::from(lhs).div_euclid(i128::from(rhs)),
                    MirBinOp::Mod => i128::from(lhs).rem_euclid(i128::from(rhs)),
                    MirBinOp::Shl => i128::from(lhs) << rhs,
                    MirBinOp::Shr => i128::from(lhs) >> rhs,
                    MirBinOp::BitAnd => i128::from(lhs) & i128::from(rhs),
                    MirBinOp::BitOr => i128::from(lhs) | i128::from(rhs),
                    MirBinOp::BitXor => i128::from(lhs) ^ i128::from(rhs),
                    _ => unreachable!(),
                };
                // Out-of-range checked stores terminate in the JIT; the subprocess test below
                // checks representative failures. Never execute them in this process.
                if policy == 2 && !(min..=max).contains(&exact) {
                    continue;
                }
                let program = non_native_arithmetic_program(cell, number, slot, op, lhs, rhs);
                let expected = match policy {
                    0 => match radix_mir_values::value::modular_word_result(exact, width) {
                        radix_mir_values::Value::Int(value) => value,
                        radix_mir_values::Value::UInt(value) => value as i64,
                        other => panic!("unexpected modular reference value: {other:?}"),
                    },
                    1 => match radix_mir_values::value::saturating_word_result(exact, width) {
                        radix_mir_values::Value::Int(value) => value,
                        radix_mir_values::Value::UInt(value) => value as i64,
                        other => panic!("unexpected saturating reference value: {other:?}"),
                    },
                    _ => exact as i64,
                };
                assert_eq!(
                    run_non_native_store_image(&types, &interner, &structs, &program),
                    [crate::abi::TAG_INT, expected],
                    "{width:?} policy={policy} {op:?} {lhs} {rhs}"
                );
            }
        }
    }
}

#[test]
fn non_native_saturating_and_trapping_arithmetic() {
    let structs = crate::StructMeta::default();
    for width in [
        NumericWidth::UnsignedBits(1),
        NumericWidth::SignedBits(2),
        NumericWidth::SignedBits(7),
        NumericWidth::UnsignedBits(9),
        NumericWidth::SignedBits(17),
        NumericWidth::UnsignedBits(33),
        NumericWidth::SignedBits(63),
        NumericWidth::UnsignedBits(63),
    ] {
        let (min, max) = match width {
            NumericWidth::SignedBits(bits) => (-(1_i64 << (bits - 1)), (1_i64 << (bits - 1)) - 1),
            NumericWidth::UnsignedBits(bits) => (0, ((1_u64 << bits) - 1) as i64),
            _ => unreachable!(),
        };
        for saturating in [false, true] {
            let mut types = TypeTable::new();
            let mut interner = Interner::new();
            let slot = interner.intern("cell");
            let cell = MirType::semantic(if saturating {
                types.intern(radix_types::Type::SaturatingWord(width))
            } else {
                types.sized_numeric(Primitive::Int, width)
            });
            for (op, lhs, rhs, expected) in [
                (MirBinOp::Add, max, 0, max),
                (MirBinOp::Sub, min, 0, min),
                (MirBinOp::Mul, max, 1, max),
            ] {
                let number = MirType::semantic(types.primitive(Primitive::Int));
                let program = non_native_arithmetic_program(cell, number, slot, op, lhs, rhs);
                assert_eq!(
                    run_non_native_store_image(&types, &interner, &structs, &program),
                    [crate::abi::TAG_INT, expected],
                    "{width:?} saturating={saturating}"
                );
            }
            if saturating {
                for (op, lhs, rhs, expected) in [
                    (MirBinOp::Add, max, 1, max),
                    (MirBinOp::Sub, min, 1, min),
                    (MirBinOp::Mul, max, 2, max),
                ] {
                    let number = MirType::semantic(types.primitive(Primitive::Int));
                    let program = non_native_arithmetic_program(cell, number, slot, op, lhs, rhs);
                    assert_eq!(
                        run_non_native_store_image(&types, &interner, &structs, &program),
                        [crate::abi::TAG_INT, expected],
                        "{width:?} saturating overflow"
                    );
                }
            }
        }
    }
}

#[test]
fn non_native_trapping_arithmetic_overflow_reports_identity() {
    const CHILD: &str = "FABER_CLIF_ARITH_OVERFLOW_CASE";
    let cases = [
        (NumericWidth::UnsignedBits(1), MirBinOp::Add, 1, 1),
        (NumericWidth::UnsignedBits(1), MirBinOp::Sub, 0, 1),
        (NumericWidth::SignedBits(2), MirBinOp::Add, 1, 1),
        (NumericWidth::SignedBits(2), MirBinOp::Sub, -2, 1),
        (NumericWidth::SignedBits(7), MirBinOp::Mul, 63, 2),
        (NumericWidth::UnsignedBits(9), MirBinOp::Add, 511, 1),
        (NumericWidth::SignedBits(17), MirBinOp::Sub, -65536, 1),
        (
            NumericWidth::UnsignedBits(33),
            MirBinOp::Mul,
            (1_i64 << 33) - 1,
            2,
        ),
        (
            NumericWidth::SignedBits(63),
            MirBinOp::Add,
            (1_i64 << 62) - 1,
            1,
        ),
        (NumericWidth::UnsignedBits(63), MirBinOp::Add, i64::MAX, 1),
        (NumericWidth::I8, MirBinOp::Add, 127, 1),
        (NumericWidth::U8, MirBinOp::Sub, 0, 1),
        (NumericWidth::UnsignedBits(9), MirBinOp::Div, 512, 1),
        (NumericWidth::UnsignedBits(9), MirBinOp::Mod, 1023, 1024),
        (NumericWidth::UnsignedBits(9), MirBinOp::Shl, 511, 1),
        (NumericWidth::UnsignedBits(9), MirBinOp::Shr, 1024, 1),
        (NumericWidth::UnsignedBits(9), MirBinOp::BitAnd, -1, 1023),
        (NumericWidth::UnsignedBits(9), MirBinOp::BitOr, 512, 1),
        (NumericWidth::UnsignedBits(9), MirBinOp::BitXor, 512, 1),
    ];
    if let Ok(index) = std::env::var(CHILD) {
        let (width, op, lhs, rhs) = cases[index.parse::<usize>().unwrap()];
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let slot = interner.intern("cell");
        let cell = MirType::semantic(types.sized_numeric(Primitive::Int, width));
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let program = non_native_arithmetic_program(cell, number, slot, op, lhs, rhs);
        let structs = crate::StructMeta::default();
        let result =
            run_non_native_arithmetic_image(&types, &interner, &structs, &program, true, false);
        panic!("overflow must trap, returned {result:?}");
    }
    let name = format!(
        "{}::non_native_trapping_arithmetic_overflow_reports_identity",
        module_path!()
            .split_once("::")
            .map_or(module_path!(), |(_, path)| path)
    );
    for (index, case) in cases.iter().enumerate() {
        let child = Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg(&name)
            .arg("--nocapture")
            .env(CHILD, index.to_string())
            .output()
            .expect("spawn overflow child");
        let stdout = String::from_utf8_lossy(&child.stdout);
        assert_eq!(
            child.status.code(),
            Some(TRAP_STORE_EXIT),
            "case {case:?}, stdout={stdout:?}, stderr={:?}",
            String::from_utf8_lossy(&child.stderr)
        );
        let (width, op, lhs, rhs) = *case;
        let (lhs, rhs) = (i128::from(lhs), i128::from(rhs));
        let value = match op {
            MirBinOp::Add => lhs + rhs,
            MirBinOp::Sub => lhs - rhs,
            MirBinOp::Mul => lhs * rhs,
            MirBinOp::Div => lhs / rhs,
            MirBinOp::Mod => lhs % rhs,
            MirBinOp::Shl => lhs << rhs,
            MirBinOp::Shr => lhs >> rhs,
            MirBinOp::BitAnd => lhs & rhs,
            MirBinOp::BitOr => lhs | rhs,
            MirBinOp::BitXor => lhs ^ rhs,
            _ => unreachable!(),
        };
        let (prefix, unsigned) = match width {
            NumericWidth::SignedBits(bits) => (format!("signed[{bits}]"), 0),
            NumericWidth::UnsignedBits(bits) => (format!("unsigned[{bits}]"), 1),
            NumericWidth::I8 => ("i8".to_owned(), 0),
            NumericWidth::U8 => ("u8".to_owned(), 1),
            _ => unreachable!(),
        };
        let expected = format!(
            "trap_store value={value} unsigned={unsigned} suffix= does not fit in `{prefix}` (declaration of `cell`) (integer overflow)"
        );
        assert!(
            stdout.lines().any(|line| line == expected),
            "case {case:?}: {stdout:?}"
        );
    }
}

/// Status the store-trap probe exits the child with: the trap runtime
/// contract never returns, and neither libtest nor a panic produces it.
const TRAP_STORE_EXIT: i32 = 86;

/// Record one store-trap call and honor its never-returns contract: write
/// `trap_store value=<v> unsigned=<flag> suffix=<suffix>` and exit the child
/// before the emitted backstop trap ends the process with a signal.
unsafe extern "C" fn trap_store_probe(
    _arena: *mut std::ffi::c_void,
    value: i64,
    suffix: *const u8,
    length: i64,
    unsigned: i8,
) {
    use std::io::Write;
    let suffix = usize::try_from(length)
        .ok()
        .map(|length| unsafe { std::slice::from_raw_parts(suffix, length) })
        .map_or_else(String::new, |bytes| {
            String::from_utf8_lossy(bytes).into_owned()
        });
    let mut stdout = std::io::stdout().lock();
    let _ = writeln!(
        stdout,
        "trap_store value={value} unsigned={unsigned} suffix={suffix}"
    );
    let _ = stdout.flush();
    std::process::exit(TRAP_STORE_EXIT);
}

unsafe extern "C" fn trap_store_wide_probe(
    _arena: *mut std::ffi::c_void,
    low: i64,
    high: i64,
    suffix: *const u8,
    length: i64,
    unsigned: i8,
) {
    use std::io::Write;
    let value = ((u128::from(high as u64) << 64) | u128::from(low as u64)) as i128;
    let suffix = unsafe { std::slice::from_raw_parts(suffix, length as usize) };
    let mut stdout = std::io::stdout().lock();
    let _ = writeln!(
        stdout,
        "trap_store value={value} unsigned={unsigned} suffix={}",
        String::from_utf8_lossy(suffix)
    );
    let _ = stdout.flush();
    std::process::exit(TRAP_STORE_EXIT);
}

/// One out-of-range non-native store: the width, the value one past an edge,
/// the checked store site and the trap record the run must produce.
struct OutOfRangeCase {
    width: NumericWidth,
    value: i64,
    kind: radix_hir::HirStoreKind,
    slot: &'static str,
    suffix: &'static str,
    unsigned: i8,
}

/// Out-of-range non-native stores reach the runtime store trap when executed:
/// one past each edge of `u24` (declaration of `cell`) and `i40` (assignment
/// to `moved`), and a negative `u24` store, is lowered and run in a spawned
/// child of this test binary, and the probe records the exact value, the
/// exact-width suffix and the unsigned-slot flag. The child is required
/// because the store-trap contract never returns: the probe records the call
/// and exits before the backstop trap. The in-range extremes store unchanged
/// in `non_native_cells_store_their_exact_boundary_values`, so a trap at one
/// past the edge and unchanged storage at the edge itself pin the exact-width
/// bound at runtime; the emitted comparison constants and branch are
/// inspected in `non_native_trapping_stores_emit_the_exact_width_boundary`.
#[test]
fn non_native_out_of_range_stores_reach_the_store_trap() {
    const CHILD_CASE: &str = "FABER_CLIF_TRAP_STORE_CASE";
    let cases = [
        OutOfRangeCase {
            width: NumericWidth::UnsignedBits(24),
            value: 16_777_216,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `unsigned[24]` (declaration of `cell`)",
            unsigned: 1,
        },
        OutOfRangeCase {
            width: NumericWidth::UnsignedBits(24),
            value: -1,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `unsigned[24]` (declaration of `cell`)",
            unsigned: 1,
        },
        OutOfRangeCase {
            width: NumericWidth::SignedBits(40),
            value: -(1_i64 << 39) - 1,
            kind: radix_hir::HirStoreKind::Assignment,
            slot: "moved",
            suffix: " does not fit in `signed[40]` (assignment to `moved`)",
            unsigned: 0,
        },
        OutOfRangeCase {
            width: NumericWidth::SignedBits(40),
            value: 1_i64 << 39,
            kind: radix_hir::HirStoreKind::Assignment,
            slot: "moved",
            suffix: " does not fit in `signed[40]` (assignment to `moved`)",
            unsigned: 0,
        },
        OutOfRangeCase {
            width: NumericWidth::UnsignedBits(1),
            value: 2,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `unsigned[1]` (declaration of `cell`)",
            unsigned: 1,
        },
        OutOfRangeCase {
            width: NumericWidth::SignedBits(2),
            value: 2,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `signed[2]` (declaration of `cell`)",
            unsigned: 0,
        },
        OutOfRangeCase {
            width: NumericWidth::SignedBits(2),
            value: -3,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `signed[2]` (declaration of `cell`)",
            unsigned: 0,
        },
        OutOfRangeCase {
            width: NumericWidth::UnsignedBits(17),
            value: 1 << 17,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `unsigned[17]` (declaration of `cell`)",
            unsigned: 1,
        },
        OutOfRangeCase {
            width: NumericWidth::SignedBits(17),
            value: -(1_i64 << 16) - 1,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `signed[17]` (declaration of `cell`)",
            unsigned: 0,
        },
        OutOfRangeCase {
            width: NumericWidth::UnsignedBits(33),
            value: 1 << 33,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `unsigned[33]` (declaration of `cell`)",
            unsigned: 1,
        },
        OutOfRangeCase {
            width: NumericWidth::SignedBits(33),
            value: 1 << 32,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `signed[33]` (declaration of `cell`)",
            unsigned: 0,
        },
        OutOfRangeCase {
            width: NumericWidth::UnsignedBits(63),
            value: -1,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `unsigned[63]` (declaration of `cell`)",
            unsigned: 1,
        },
        OutOfRangeCase {
            width: NumericWidth::SignedBits(63),
            value: 1 << 62,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `signed[63]` (declaration of `cell`)",
            unsigned: 0,
        },
        OutOfRangeCase {
            width: NumericWidth::SignedBits(63),
            value: -(1_i64 << 62) - 1,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `signed[63]` (declaration of `cell`)",
            unsigned: 0,
        },
    ];
    if let Ok(child) = std::env::var(CHILD_CASE) {
        // Child: run the selected case; the trap probe exits the process from
        // inside the runtime call.
        let case = &cases[child.parse::<usize>().expect("a child case index")];
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let slot = interner.intern(case.slot);
        let cell = MirType::semantic(types.sized_numeric(Primitive::Int, case.width));
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let program = non_native_store_program(cell, number, case.value, slot, case.kind);
        let structs = crate::StructMeta::default();
        let symbols = [
            (
                crate::abi::SET_DISPLAY_TOKENS.name,
                probe_tokens as *const u8,
            ),
            (
                crate::abi::CALL_ENTER.name,
                call_boundary_value as *const u8,
            ),
            (
                crate::abi::CALL_LEAVE.name,
                call_boundary_value as *const u8,
            ),
            (crate::abi::TRAP.name, trap_value as *const u8),
            (crate::abi::TRAP_FAULT.name, trap_fault_value as *const u8),
            (crate::abi::TRAP_STORE.name, trap_store_probe as *const u8),
        ];
        let input = ProgramInput {
            structs: &structs,
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let jit =
            lower_program_jit_value(&input, &symbols).expect("a non-native store image emits");
        let mut probe = EmptyEntryProbe::default();
        let mut result = [0_i64; 2];
        // SAFETY: the token callback uses the hidden arena only as this live probe, and `result`
        // has room for the two words the shim stores.
        let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), result.as_mut_ptr()) };
        panic!("the out-of-range store must reach the trap, not return {status}");
    }
    let name = format!(
        "{}::non_native_out_of_range_stores_reach_the_store_trap",
        module_path!()
            .split_once("::")
            .map_or(module_path!(), |(_, path)| path)
    );
    for (index, case) in cases.iter().enumerate() {
        let child = Command::new(std::env::current_exe().expect("the test binary path"))
            .arg("--exact")
            .arg(&name)
            .arg("--nocapture")
            .env(CHILD_CASE, index.to_string())
            .output()
            .expect("spawn the trap-store child");
        let stdout = String::from_utf8_lossy(&child.stdout);
        assert_eq!(
            child.status.code(),
            Some(TRAP_STORE_EXIT),
            "case {index} must end inside the store trap, stdout: {stdout}"
        );
        let expected = format!(
            "trap_store value={} unsigned={} suffix={} (integer overflow)",
            case.value, case.unsigned, case.suffix
        );
        assert!(
            stdout.lines().any(|line| line == expected),
            "case {index} recorded {stdout:?}"
        );
    }
}

/// A float constant converting into a non-native integer cell through the
/// plain (store-free) explicit conversion, the entry result being the cell.
fn non_native_float_conversion_program(types: &TypeTable, cell: MirType, value: f64) -> MirProgram {
    let float_ty = MirType::semantic(types.primitive(Primitive::Float));
    let conversion = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(0))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: float_ty.clone(),
                    target_ty: cell.clone(),
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Constant(MirConstant::Float(value))],
                return_ty: cell.clone(),
            },
        },
        span: Span::default(),
    };
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![integer_local(0, cell.clone())],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: float_ty,
                span: Span::default(),
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![conversion],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: cell,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

/// Lower and run one non-native float-conversion image. The image's cold trap
/// path calls the conversion-fault runtime symbol, so the symbol list carries
/// a probe for it even on runs that never take the branch.
fn run_non_native_float_conversion_image(
    types: &TypeTable,
    interner: &Interner,
    structs: &crate::StructMeta,
    program: &MirProgram,
) -> [i64; 2] {
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            probe_tokens as *const u8,
        ),
        (
            crate::abi::CALL_ENTER.name,
            call_boundary_value as *const u8,
        ),
        (
            crate::abi::CALL_LEAVE.name,
            call_boundary_value as *const u8,
        ),
        (crate::abi::TRAP.name, trap_value as *const u8),
        (crate::abi::TRAP_FAULT.name, trap_fault_value as *const u8),
        (
            crate::abi::TRAP_CONVERSION_FAULT.name,
            trap_conversion_probe as *const u8,
        ),
    ];
    let input = ProgramInput {
        structs,
        program,
        types,
        interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit =
        lower_program_jit_value(&input, &symbols).expect("a non-native float conversion emits");
    let mut probe = EmptyEntryProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: the token callback uses the hidden arena only as this live probe, and `cell` has
    // room for the two words the shim stores.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    cell
}

#[test]
fn non_native_float_wrapping_residues() {
    let structs = crate::StructMeta::default();
    let two64 = 18_446_744_073_709_551_616.0;
    let two63 = 9_223_372_036_854_775_808.0;
    for (width, value, expected) in [
        (NumericWidth::UnsignedBits(8), two64, 0),
        (NumericWidth::UnsignedBits(8), -2.0, 254),
        (NumericWidth::UnsignedBits(8), -300.0, 212),
        (NumericWidth::I64, two64, 0),
        (NumericWidth::I64, two64 + 4096.0, 4096),
        (NumericWidth::I64, two63, i64::MIN),
        (
            NumericWidth::I64,
            -(two63 + 2048.0),
            9_223_372_036_854_773_760,
        ),
        (NumericWidth::I64, -2.0, -2),
        (NumericWidth::UnsignedBits(8), f64::INFINITY, 255),
        (NumericWidth::UnsignedBits(8), f64::NEG_INFINITY, 0),
        (NumericWidth::UnsignedBits(8), f64::NAN, 0),
    ] {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let cell = MirType::semantic(types.intern(radix_types::Type::ModularWord(width)));
        for store in [false, true] {
            let mut program = non_native_float_conversion_program(&types, cell, value);
            if store {
                let MirStatementKind::RuntimeCall { call, .. } =
                    &mut program.functions[0].blocks[0].statements[0].kind
                else {
                    unreachable!()
                };
                let MirIntrinsic::Convert(conversion) = &mut call.intrinsic else {
                    unreachable!()
                };
                conversion.store = Some(radix_hir::HirStoreSite {
                    kind: radix_hir::HirStoreKind::Declaration,
                    slot: None,
                    inferred_from: None,
                    inferred_text: None,
                });
            }
            let result =
                run_non_native_float_conversion_image(&types, &interner, &structs, &program);
            assert_eq!(
                result,
                [crate::abi::TAG_INT, expected],
                "{width:?}: {value}, store={store}"
            );
        }
    }
}

/// A float truncating into a non-native integer keeps the interpreter's
/// contract: finite values whose truncation toward zero lies in the exact
/// K-bit range store the truncated value (`fractus ↦ numerus` rounds toward
/// zero), across signed and unsigned widths and both sides of zero.
#[test]
fn non_native_float_conversions_truncate_into_the_exact_width() {
    let structs = crate::StructMeta::default();
    for (width, value, expected) in [
        (NumericWidth::SignedBits(7), 12.9, 12),
        (NumericWidth::SignedBits(7), -12.9, -12),
        (NumericWidth::SignedBits(7), -64.0, -64),
        (NumericWidth::SignedBits(7), 63.9, 63),
        (NumericWidth::SignedBits(9), -64.5, -64),
        (NumericWidth::UnsignedBits(9), 511.9, 511),
        (NumericWidth::UnsignedBits(9), 0.5, 0),
        (NumericWidth::UnsignedBits(9), -0.5, 0),
        (
            NumericWidth::UnsignedBits(33),
            8_589_934_591.0,
            8_589_934_591,
        ),
        (NumericWidth::UnsignedBits(1), 1.9, 1),
        (NumericWidth::UnsignedBits(1), -0.5, 0),
        (NumericWidth::SignedBits(2), 1.9, 1),
        (NumericWidth::SignedBits(2), -2.9, -2),
        (NumericWidth::UnsignedBits(17), 131_071.9, 131_071),
        (NumericWidth::SignedBits(17), -65_536.5, -65_536),
        (
            NumericWidth::SignedBits(33),
            -4_294_967_296.5,
            -4_294_967_296,
        ),
        (
            NumericWidth::SignedBits(63),
            (-(1_i64 << 62)) as f64,
            -(1_i64 << 62),
        ),
        (
            NumericWidth::SignedBits(63),
            (1_i64 << 62) as f64 - 512.0,
            (1_i64 << 62) - 512,
        ),
        (
            NumericWidth::UnsignedBits(63),
            (1_u64 << 63) as f64 - 1024.0,
            i64::MAX - 1023,
        ),
    ] {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let cell = MirType::semantic(types.sized_numeric(Primitive::Int, width));
        let program = non_native_float_conversion_program(&types, cell, value);
        let [tag, bits] =
            run_non_native_float_conversion_image(&types, &interner, &structs, &program);
        assert_eq!(tag, crate::abi::TAG_INT, "{width:?} conversion tag");
        assert_eq!(
            bits, expected,
            "{width:?} trunc({value}) exact-width conversion"
        );
    }
}

/// Conversion results survive a typed call and the I64 entry cell on both sides
/// of each carrier transition. These value checks do not assert slot types.
#[test]
fn non_native_float_conversion_results_cross_calls_and_cells() {
    let structs = crate::StructMeta::default();
    for bits in [7, 8, 9, 15, 16, 17, 31, 32, 33] {
        for signed in [false, true] {
            let width = if signed {
                NumericWidth::SignedBits(bits)
            } else {
                NumericWidth::UnsignedBits(bits)
            };
            let expected = if signed {
                -(1_i64 << (bits - 1))
            } else {
                (1_i64 << bits) - 1
            };
            let mut types = TypeTable::new();
            let interner = Interner::new();
            let cell = MirType::semantic(types.sized_numeric(Primitive::Int, width));
            let mut program = non_native_float_conversion_program(&types, cell, expected as f64);
            let mut callee = program.functions[0].clone();
            callee.id = MirFunctionId(1);
            callee.params = vec![owned_param(0, cell)];
            callee.blocks[0].statements.clear();
            let entry = &mut program.functions[0];
            entry.temps[0].ty = cell;
            entry.blocks[0].statements.push(MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                },
                span: Span::default(),
            });
            entry.blocks[0].terminator.kind =
                MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0))));
            program.functions.push(callee);
            let result =
                run_non_native_float_conversion_image(&types, &interner, &structs, &program);
            assert_eq!(result, [crate::abi::TAG_INT, expected], "{width:?}");
        }
    }
}

/// Status the conversion-fault probe exits the child with: the trap runtime
/// contract never returns, and neither libtest nor a panic produces it.
const TRAP_CONVERSION_EXIT: i32 = 87;

/// Record one conversion-fault call and honor its never-returns contract:
/// write `trap_conversion out_of_range=<flag>` and exit the child before the
/// emitted backstop trap ends the process with a signal. The flag is the
/// failure class the interpreter also reports for a float truncation outside
/// the exact width range (out of range, not a generic failure).
pub(super) unsafe extern "C" fn trap_conversion_probe(
    _arena: *mut std::ffi::c_void,
    _from: *const u8,
    _to: *const u8,
    out_of_range: i8,
) {
    use std::io::Write;
    let mut stdout = std::io::stdout().lock();
    let _ = writeln!(stdout, "trap_conversion out_of_range={out_of_range}");
    let _ = stdout.flush();
    std::process::exit(TRAP_CONVERSION_EXIT);
}

/// Float conversions that the exact K-bit range refuses reach the conversion
/// fault at runtime, with the out-of-range failure class: a finite value one
/// truncation step past each edge, and nonfinite payloads (NaN, ±∞), which
/// the interpreter also refuses (`float_truncation_fits_width`). Each case
/// lowers and runs in a spawned child of this test binary because the trap
/// contract never returns.
#[test]
fn non_native_float_conversions_out_of_range_reach_the_conversion_fault() {
    const CHILD_CASE: &str = "FABER_CLIF_FLOAT_TRAP_CASE";
    let cases = [
        (NumericWidth::SignedBits(7), -64.5 - 1.0),
        (NumericWidth::SignedBits(7), 64.0),
        (NumericWidth::UnsignedBits(9), 512.5),
        (NumericWidth::UnsignedBits(9), f64::NAN),
        (NumericWidth::UnsignedBits(9), f64::INFINITY),
        (NumericWidth::UnsignedBits(1), 2.0),
        (NumericWidth::SignedBits(2), 2.0),
        (NumericWidth::SignedBits(2), -3.0),
        (NumericWidth::UnsignedBits(17), 131_072.0),
        (NumericWidth::SignedBits(17), -(1_i64 << 16) as f64 - 1.0),
        (NumericWidth::UnsignedBits(33), 8_589_934_592.0),
        (NumericWidth::SignedBits(33), (1_i64 << 32) as f64),
        (NumericWidth::UnsignedBits(63), (1_u64 << 63) as f64),
        (NumericWidth::SignedBits(63), (1_i64 << 62) as f64),
        (NumericWidth::SignedBits(63), -(1_i64 << 62) as f64 - 1024.0),
    ];
    if let Ok(child) = std::env::var(CHILD_CASE) {
        // Child: run the selected case; the trap probe exits the process from
        // inside the runtime call.
        let (width, value) = cases[child.parse::<usize>().expect("a child case index")];
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let cell = MirType::semantic(types.sized_numeric(Primitive::Int, width));
        let program = non_native_float_conversion_program(&types, cell, value);
        let structs = crate::StructMeta::default();
        let [tag, _] = run_non_native_float_conversion_image(&types, &interner, &structs, &program);
        panic!("the out-of-range conversion must reach the trap, not return tag {tag}");
    }
    let name = format!(
        "{}::non_native_float_conversions_out_of_range_reach_the_conversion_fault",
        module_path!()
            .split_once("::")
            .map_or(module_path!(), |(_, path)| path)
    );
    for (index, (width, value)) in cases.iter().enumerate() {
        let child = Command::new(std::env::current_exe().expect("the test binary path"))
            .arg("--exact")
            .arg(&name)
            .arg("--nocapture")
            .env(CHILD_CASE, index.to_string())
            .output()
            .expect("spawn the conversion-trap child");
        let stdout = String::from_utf8_lossy(&child.stdout);
        assert_eq!(
            child.status.code(),
            Some(TRAP_CONVERSION_EXIT),
            "case {index} ({width:?}, {value}) must end inside the conversion trap, stdout: {stdout}"
        );
        let expected = "trap_conversion out_of_range=1";
        assert!(
            stdout.lines().any(|line| line == expected),
            "case {index} recorded {stdout:?}"
        );
    }
}

/// A saturating store at a non-native width clamps into the exact K-bit range,
/// matching the interpreter's saturating-word carrier: out-of-range values
/// clamp to the nearest edge, in-range values (including the edges themselves)
/// store unchanged.
#[test]
fn non_native_saturating_stores_clamp_to_the_exact_width() {
    let structs = crate::StructMeta::default();
    for (width, value, expected) in [
        (NumericWidth::SignedBits(7), 64, 63),
        (NumericWidth::SignedBits(7), -65, -64),
        (NumericWidth::SignedBits(9), 256, 255),
        (NumericWidth::SignedBits(9), -257, -256),
        (NumericWidth::SignedBits(9), -1, -1),
        (NumericWidth::SignedBits(2), 1, 1),
        (NumericWidth::SignedBits(2), -2, -2),
        (NumericWidth::UnsignedBits(1), 1, 1),
        (NumericWidth::UnsignedBits(9), 512, 511),
        (NumericWidth::UnsignedBits(9), -1, 0),
        (NumericWidth::UnsignedBits(33), 1 << 33, (1_i64 << 33) - 1),
        (NumericWidth::SignedBits(40), 1_i64 << 39, (1_i64 << 39) - 1),
        (
            NumericWidth::SignedBits(40),
            -(1_i64 << 39) - 1,
            -(1_i64 << 39),
        ),
        (NumericWidth::SignedBits(2), 2, 1),
        (NumericWidth::SignedBits(2), -3, -2),
        (NumericWidth::UnsignedBits(1), 2, 1),
        (NumericWidth::UnsignedBits(17), 1 << 17, (1 << 17) - 1),
        (NumericWidth::UnsignedBits(17), -1, 0),
        (NumericWidth::SignedBits(17), 1 << 16, (1 << 16) - 1),
        (
            NumericWidth::SignedBits(17),
            -(1_i64 << 16) - 1,
            -(1_i64 << 16),
        ),
        (NumericWidth::SignedBits(33), 1 << 32, (1_i64 << 32) - 1),
        (
            NumericWidth::SignedBits(33),
            -(1_i64 << 32) - 1,
            -(1_i64 << 32),
        ),
        (NumericWidth::UnsignedBits(63), -1, 0),
        (NumericWidth::SignedBits(63), 1 << 62, (1_i64 << 62) - 1),
        (
            NumericWidth::SignedBits(63),
            -(1_i64 << 62) - 1,
            -(1_i64 << 62),
        ),
    ] {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let slot = interner.intern("cell");
        let cell = MirType::semantic(types.intern(radix_types::Type::SaturatingWord(width)));
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let program = non_native_store_program(
            cell,
            number,
            value,
            slot,
            radix_hir::HirStoreKind::Declaration,
        );
        let [tag, bits] = run_non_native_store_image(&types, &interner, &structs, &program);
        assert_eq!(
            (tag, bits),
            (crate::abi::TAG_INT, expected),
            "{width:?} saturating store of {value}"
        );
    }
}
