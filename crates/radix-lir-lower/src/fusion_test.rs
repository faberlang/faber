//! Decoded differential tests for single-use 64-bit exact arithmetic fusion
//! (`IntBinOvf` without `Ty::I128`) and multi-step `Ty::I128` exact chains.

use crate::parity_tests::clif_jit;
use crate::*;
use radix_lexer::{Interner, Span};
use radix_lir::capability::{Feature, required};
use radix_lir::semantics::Scalar;
use radix_lir_oracle::{NoopHost, OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirBlock, MirCollectionOp, MirConversion, MirConversionFlavor, MirInterner, MirIntrinsic,
    MirLocal, MirPlace, MirProgram, MirRuntimeCall, MirStatement, MirTemp, MirTerminator,
    MirValidationContext,
};

fn span() -> Span {
    Span::default()
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: true,
        span: span(),
    }
}

fn temp(id: u32, ty: MirType) -> MirTemp {
    MirTemp {
        id: MirTempId(id),
        ty,
        span: span(),
    }
}

fn block(id: u32, statements: Vec<MirStatement>, terminator: MirTerminator) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator,
        span: span(),
    }
}

fn assign(dst: MirPlace, value: MirValue) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign { place: dst, value },
        span: span(),
    }
}

fn convert_stmt(
    dst: MirPlace,
    arg: MirOperand,
    source_ty: MirType,
    target_ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(dst),
            call: MirRuntimeCall {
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
                args: vec![arg],
                return_ty: target_ty,
            },
        },
        span: span(),
    }
}

fn assert_decoded_parity(
    program: MirProgram,
    types: &TypeTable,
    interner: &Interner,
    expected: Scalar,
    expect_i128: bool,
) {
    if clif_jit::in_trap_child() {
        return;
    }
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(interner);
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    let clif_val = clif_jit::eval_value(&validated, interner, MirFunctionId(0));

    let lir = lower_program(&validated).expect("lower to LIR");
    let encoded1 = sexp::encode(&lir).to_string_pretty();
    let decoded = sexp::decode(&encoded1).expect("decode LIR");
    let encoded2 = sexp::encode(&decoded).to_string_pretty();
    assert_eq!(encoded1, encoded2, "byte-identical sexp round-trip");
    let checked = validate(&decoded).expect("validate decoded");

    let features = required(&decoded);
    assert_eq!(
        features.iter().any(|r| r.feature == Feature::I128Arith),
        expect_i128,
        "I128Arith presence mismatch: features={features:?}"
    );

    let mut noop = NoopHost;
    let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut noop).expect("oracle run");
    assert_eq!(out, Outcome::Returned(vec![expected]));
    assert!(
        clif_jit::values_match(clif_val, &expected),
        "unexpected parity pair clif={clif_val:?} expected={expected:?}"
    );
}

fn assert_decoded_traps_overflow(
    program: MirProgram,
    types: &TypeTable,
    interner: &Interner,
    expect_i128: bool,
) {
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(interner);
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    clif_jit::assert_traps(
        &validated,
        interner,
        MirFunctionId(0),
        true,
        Some("overflow"),
    );
    if clif_jit::in_trap_child() {
        return;
    }

    let lir = lower_program(&validated).expect("lower to LIR");
    let decoded = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode LIR");
    let checked = validate(&decoded).expect("validate decoded");
    let features = required(&decoded);
    assert_eq!(
        features.iter().any(|r| r.feature == Feature::I128Arith),
        expect_i128,
        "I128Arith presence mismatch: features={features:?}"
    );

    struct StoreTrapHost {
        saw_store_trap: bool,
    }
    impl RuntimeHost for StoreTrapHost {
        fn call_import(
            &mut self,
            import: &radix_lir::Import,
            _args: &[Scalar],
            _mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            match import.name.as_str() {
                radix_abi::SYMBOL_TRAP_STORE | radix_abi::SYMBOL_TRAP_STORE_WIDE => {
                    self.saw_store_trap = true;
                    Ok(None)
                }
                other => panic!("unexpected import {other}"),
            }
        }
    }
    let mut host = StoreTrapHost {
        saw_store_trap: false,
    };
    let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("oracle run");
    assert!(
        matches!(
            out,
            Outcome::Trapped {
                kind: TrapKind::StoreOverflow,
                ..
            }
        ),
        "expected StoreOverflow trap, got {out:?}"
    );
    assert!(host.saw_store_trap, "expected store trap diagnostic call");
}

#[test]
fn fused_i64_and_u64_single_use_ops_emit_zero_i128() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let slot = interner.intern("x");
    let i64t = MirType::semantic(types.primitive(Primitive::Int));
    let u64t =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let s65 = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(65),
    )));
    let s128 = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    )));
    let u65 = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(65),
    )));

    // (10 + 32) * 3 - (-4) = 130, with every widened temp fused into 64-bit IntBinOvf.
    let signed_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                local(0, i64t),
                local(1, i64t),
                local(2, i64t),
                local(3, i64t),
                local(4, i64t),
            ],
            temps: vec![temp(0, s65), temp(1, s128), temp(2, s65), temp(3, s65)],
            blocks: vec![block(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(10))),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                    assign(
                        MirPlace::temp(MirTempId(0)),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::Int(32)),
                            },
                            ty: s65,
                            span: span(),
                        },
                    ),
                    store_convert_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Temp(MirTempId(0)),
                        s65,
                        i64t,
                        slot,
                    ),
                    assign(
                        MirPlace::temp(MirTempId(1)),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Mul,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                rhs: MirOperand::Constant(MirConstant::Int(3)),
                            },
                            ty: s128,
                            span: span(),
                        },
                    ),
                    store_convert_stmt(
                        MirPlace::local(MirLocalId(2)),
                        MirOperand::Temp(MirTempId(1)),
                        s128,
                        i64t,
                        slot,
                    ),
                    assign(
                        MirPlace::temp(MirTempId(2)),
                        MirValue {
                            id: MirValueId(3),
                            kind: MirValueKind::Unary {
                                op: MirUnOp::Neg,
                                operand: MirOperand::Constant(MirConstant::Int(4)),
                            },
                            ty: s65,
                            span: span(),
                        },
                    ),
                    store_convert_stmt(
                        MirPlace::local(MirLocalId(3)),
                        MirOperand::Temp(MirTempId(2)),
                        s65,
                        i64t,
                        slot,
                    ),
                    assign(
                        MirPlace::temp(MirTempId(3)),
                        MirValue {
                            id: MirValueId(4),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Sub,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                            },
                            ty: s65,
                            span: span(),
                        },
                    ),
                    store_convert_stmt(
                        MirPlace::local(MirLocalId(4)),
                        MirOperand::Temp(MirTempId(3)),
                        s65,
                        i64t,
                        slot,
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(4),
                    )))),
                    span: span(),
                },
            )],
            return_ty: i64t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    assert_decoded_parity(signed_prog, &types, &interner, Scalar::I64(130), true);

    // Unsigned u64: (u64::MAX - 5) + 5 == u64::MAX without I128.
    let unsigned_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, u64t), local(1, u64t)],
            temps: vec![temp(0, u65)],
            blocks: vec![block(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(
                                u64::MAX - 5,
                            ))),
                            ty: u64t,
                            span: span(),
                        },
                    ),
                    assign(
                        MirPlace::temp(MirTempId(0)),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::UInt(5)),
                            },
                            ty: u65,
                            span: span(),
                        },
                    ),
                    store_convert_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Temp(MirTempId(0)),
                        u65,
                        u64t,
                        slot,
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
            )],
            return_ty: u64t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    assert_decoded_parity(
        unsigned_prog,
        &types,
        &interner,
        Scalar::I64(u64::MAX.cast_signed()),
        true,
    );
}

#[test]
fn fused_64bit_overflow_traps_store_overflow() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let slot = interner.intern("x");
    let i64t = MirType::semantic(types.primitive(Primitive::Int));
    let s65 = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(65),
    )));

    // i64::MAX + 1 -> s65 -> Convert(i64) traps StoreOverflow with zero I128.
    let add_ovf = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, i64t), local(1, i64t)],
            temps: vec![temp(0, s65)],
            blocks: vec![block(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(
                                i64::MAX,
                            ))),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                    assign(
                        MirPlace::temp(MirTempId(0)),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty: s65,
                            span: span(),
                        },
                    ),
                    store_convert_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Temp(MirTempId(0)),
                        s65,
                        i64t,
                        slot,
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
            )],
            return_ty: i64t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    assert_decoded_traps_overflow(add_ovf, &types, &interner, true);
}

#[test]
fn chained_wide_i128_avoids_false_intermediate_trap_and_traps_at_narrowing() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64t = MirType::semantic(types.primitive(Primitive::Int));
    let s65 = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(65),
    )));
    let s66 = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(66),
    )));

    // (i64::MAX + 1) - 1 == i64::MAX: exact intermediate in I128 must NOT trap!
    let ok_chain = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, i64t), local(1, i64t)],
            temps: vec![temp(0, s65), temp(1, s66)],
            blocks: vec![block(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(
                                i64::MAX,
                            ))),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                    assign(
                        MirPlace::temp(MirTempId(0)),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty: s65,
                            span: span(),
                        },
                    ),
                    assign(
                        MirPlace::temp(MirTempId(1)),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Sub,
                                lhs: MirOperand::Temp(MirTempId(0)),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty: s66,
                            span: span(),
                        },
                    ),
                    convert_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Temp(MirTempId(1)),
                        s66,
                        i64t,
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
            )],
            return_ty: i64t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    assert_decoded_parity(ok_chain, &types, &interner, Scalar::I64(i64::MAX), true);

    fn assert_decoded_traps_conversion_out_of_range(
        program: MirProgram,
        types: &TypeTable,
        interner: &Interner,
        expect_i128: bool,
    ) {
        struct StatusHost {
            statuses: Vec<i32>,
        }
        impl RuntimeHost for StatusHost {
            fn call_import(
                &mut self,
                import: &radix_lir::Import,
                args: &[Scalar],
                _mem: &mut OracleMemory,
            ) -> Result<Option<Scalar>, TrapKind> {
                assert_eq!(import.name, radix_abi::SYMBOL_TRAP_CONVERSION_STATUS);
                let Scalar::I32(status) = args[1] else {
                    panic!("expected i32 status, got {args:?}");
                };
                self.statuses.push(status);
                Ok(None)
            }
        }

        let mut ctx = MirValidationContext::new(types);
        ctx.interner = MirInterner::Borrowed(interner);
        let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
        clif_jit::assert_traps(
            &validated,
            interner,
            MirFunctionId(0),
            true,
            Some("overflow"),
        );
        if clif_jit::in_trap_child() {
            return;
        }

        let lir = lower_program(&validated).expect("lower to LIR");
        let decoded = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode LIR");
        let checked = validate(&decoded).expect("validate decoded");
        let features = required(&decoded);
        assert_eq!(
            features.iter().any(|r| r.feature == Feature::I128Arith),
            expect_i128,
            "I128Arith presence mismatch: features={features:?}"
        );

        let mut host = StatusHost {
            statuses: Vec::new(),
        };
        let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("oracle run");
        assert!(
            matches!(
                out,
                Outcome::Trapped {
                    kind: TrapKind::ConversionFailed,
                    ..
                }
            ),
            "expected ConversionFailed trap, got {out:?}"
        );
        assert_eq!(host.statuses, vec![6]);
    }

    // (i64::MAX + 1) + 1 -> s66 -> Convert(store: None, i64) traps ConversionOutOfRange (status 6)!
    let bad_chain = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, i64t), local(1, i64t)],
            temps: vec![temp(0, s65), temp(1, s66)],
            blocks: vec![block(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(
                                i64::MAX,
                            ))),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                    assign(
                        MirPlace::temp(MirTempId(0)),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty: s65,
                            span: span(),
                        },
                    ),
                    assign(
                        MirPlace::temp(MirTempId(1)),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Temp(MirTempId(0)),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty: s66,
                            span: span(),
                        },
                    ),
                    convert_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Temp(MirTempId(1)),
                        s66,
                        i64t,
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
            )],
            return_ty: i64t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    assert_decoded_traps_conversion_out_of_range(bad_chain, &types, &interner, true);
}

#[derive(Default)]
struct FusedTrapHost {
    store: Vec<(i64, String, i8)>,
    store_wide: Vec<(i128, String, i8)>,
    traps: Vec<(String, i32)>,
    texts: Vec<String>,
    sum_modes: Vec<i32>,
    wide_hi_val: i64,
}

impl FusedTrapHost {
    fn read_text(&self, mem: &OracleMemory, ptr: u64) -> String {
        if ptr >= 0x2000_0000 {
            let idx = usize::try_from(ptr - 0x2000_0000).expect("text handle idx");
            return self.texts[idx].clone();
        }
        let len_bytes = mem.read(ptr, 8).expect("read text len");
        let len = i64::from_le_bytes(len_bytes.try_into().expect("8 bytes"));
        let raw = mem
            .read(ptr + 8, usize::try_from(len).expect("len"))
            .expect("read text payload");
        String::from_utf8(raw.to_vec()).expect("utf8 text")
    }
}

impl RuntimeHost for FusedTrapHost {
    fn call_import(
        &mut self,
        import: &radix_lir::Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        let rest = &args[1..];
        match import.name.as_str() {
            radix_abi::SYMBOL_TRAP_STORE => {
                let [
                    Scalar::I64(val),
                    Scalar::Ptr(p),
                    Scalar::I64(len),
                    Scalar::I8(u),
                ] = rest
                else {
                    panic!("bad trap_store args: {rest:?}");
                };
                let bytes = mem
                    .read(*p, usize::try_from(*len).expect("len"))
                    .expect("read suffix");
                self.store
                    .push((*val, String::from_utf8(bytes.to_vec()).expect("utf8"), *u));
                Ok(None)
            }
            radix_abi::SYMBOL_TRAP_STORE_WIDE => {
                let [
                    Scalar::I64(lo),
                    Scalar::I64(hi),
                    Scalar::Ptr(p),
                    Scalar::I64(len),
                    Scalar::I8(u),
                ] = rest
                else {
                    panic!("bad trap_store_wide args: {rest:?}");
                };
                let val = (i128::from(*hi) << 64) | i128::from(lo.cast_unsigned());
                let bytes = mem
                    .read(*p, usize::try_from(*len).expect("len"))
                    .expect("read suffix");
                self.store_wide
                    .push((val, String::from_utf8(bytes.to_vec()).expect("utf8"), *u));
                Ok(None)
            }
            radix_abi::SYMBOL_ARRAY_NEW => Ok(Some(Scalar::Ptr(0x1000))),
            radix_abi::SYMBOL_ARRAY_PUSH => Ok(Some(rest[0])),
            radix_abi::SYMBOL_ARRAY_SUM_WIDE => {
                let [_, Scalar::I32(mode)] = rest else {
                    panic!("bad array_sum_wide args: {rest:?}");
                };
                self.sum_modes.push(*mode);
                // Return `128` for mode 0 (i8 overflow) and `u64::MAX + 1` for mode 1 (u64 overflow).
                if *mode == 1 {
                    self.wide_hi_val = 1;
                    Ok(Some(Scalar::I64(0)))
                } else {
                    self.wide_hi_val = 0;
                    Ok(Some(Scalar::I64(128)))
                }
            }
            radix_abi::SYMBOL_TEXT_WIDE => {
                let [Scalar::I64(lo), Scalar::I64(hi), Scalar::I8(unsigned)] = rest else {
                    panic!("bad text_wide args: {rest:?}");
                };
                let rendered = if *unsigned != 0 {
                    let val =
                        (u128::from(hi.cast_unsigned()) << 64) | u128::from(lo.cast_unsigned());
                    val.to_string()
                } else {
                    let val = (i128::from(*hi) << 64) | i128::from(lo.cast_unsigned());
                    val.to_string()
                };
                let ptr = 0x2000_0000_u64 + u64::try_from(self.texts.len()).expect("len");
                self.texts.push(rendered);
                Ok(Some(Scalar::Ptr(ptr)))
            }
            radix_abi::SYMBOL_TEXT_CONCAT => {
                let [Scalar::Ptr(a), Scalar::Ptr(b)] = rest else {
                    panic!("bad text_concat args: {rest:?}");
                };
                let joined = format!("{}{}", self.read_text(mem, *a), self.read_text(mem, *b));
                let ptr = 0x2000_0000_u64 + u64::try_from(self.texts.len()).expect("len");
                self.texts.push(joined);
                Ok(Some(Scalar::Ptr(ptr)))
            }
            radix_abi::SYMBOL_TRAP => {
                let [Scalar::Ptr(p), Scalar::I32(kind)] = rest else {
                    panic!("bad trap args: {rest:?}");
                };
                let msg = self.read_text(mem, *p);
                self.traps.push((msg, *kind));
                Ok(None)
            }
            radix_abi::SYMBOL_WIDE_HI => Ok(Some(Scalar::I64(self.wide_hi_val))),
            other => panic!("unexpected import {other}"),
        }
    }
}

fn store_convert_stmt(
    dst: MirPlace,
    arg: MirOperand,
    source_ty: MirType,
    target_ty: MirType,
    slot: radix_lexer::Symbol,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(dst),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: Some(radix_hir::HirStoreSite {
                        kind: radix_hir::HirStoreKind::Assignment,
                        slot: Some(slot),
                        inferred_from: None,
                        inferred_text: None,
                    }),
                    flavor: MirConversionFlavor::Runtime,
                    source_ty,
                    target_ty,
                    params: vec![],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: vec![],
                }),
                args: vec![arg],
                return_ty: target_ty,
            },
        },
        span: span(),
    }
}

fn run_fused_store_case(
    types: &TypeTable,
    interner: &Interner,
    program: MirProgram,
) -> FusedTrapHost {
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(interner);
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("lower");
    let checked = validate(&lir).expect("validate");
    let mut host = FusedTrapHost::default();
    let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("run");
    assert!(matches!(
        out,
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            ..
        }
    ));
    host
}

#[test]
fn fused_store_trap_preserves_exact_value_for_i8_i64_u64_and_neg() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let x_sym = interner.intern("x");
    let i8t = MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8)));
    let i64t = MirType::semantic(types.primitive(Primitive::Int));
    let u64t =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let s65 = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(65),
    )));

    // Same-width trapping i8(127) + i8(1) -> trap_store(128).
    let i8_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, i8t), local(1, i8t)],
            temps: vec![temp(0, i8t)],
            blocks: vec![block(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(
                                127,
                            ))),
                            ty: i8t,
                            span: span(),
                        },
                    ),
                    assign(
                        MirPlace::temp(MirTempId(0)),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty: i8t,
                            span: span(),
                        },
                    ),
                    store_convert_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Temp(MirTempId(0)),
                        i8t,
                        i8t,
                        x_sym,
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
            )],
            return_ty: i8t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let h = run_fused_store_case(&types, &interner, i8_prog);
    assert_eq!(h.store.len(), 1);
    assert_eq!(h.store[0].0, 128);
    assert_eq!(h.store[0].2, 0);
    assert!(h.store[0].1.contains("integer overflow"));

    // Same-width trapping u64(0) - u64(1) -> trap_store_wide(-1, unsigned=1).
    let u64_sub_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, u64t), local(1, u64t)],
            temps: vec![temp(0, u64t)],
            blocks: vec![block(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(0))),
                            ty: u64t,
                            span: span(),
                        },
                    ),
                    assign(
                        MirPlace::temp(MirTempId(0)),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Sub,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::UInt(1)),
                            },
                            ty: u64t,
                            span: span(),
                        },
                    ),
                    store_convert_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Temp(MirTempId(0)),
                        u64t,
                        u64t,
                        x_sym,
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
            )],
            return_ty: u64t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let h = run_fused_store_case(&types, &interner, u64_sub_prog);
    assert_eq!(h.store_wide.len(), 1);
    assert_eq!(h.store_wide[0].0, -1);
    assert_eq!(h.store_wide[0].2, 1);

    // Same-width trapping u64::MAX + u64(1) -> trap_store_wide(u64::MAX + 1, unsigned=1).
    let u64_add_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, u64t), local(1, u64t)],
            temps: vec![temp(0, u64t)],
            blocks: vec![block(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(
                                u64::MAX,
                            ))),
                            ty: u64t,
                            span: span(),
                        },
                    ),
                    assign(
                        MirPlace::temp(MirTempId(0)),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::UInt(1)),
                            },
                            ty: u64t,
                            span: span(),
                        },
                    ),
                    store_convert_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Temp(MirTempId(0)),
                        u64t,
                        u64t,
                        x_sym,
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
            )],
            return_ty: u64t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let h = run_fused_store_case(&types, &interner, u64_add_prog);
    assert_eq!(h.store_wide.len(), 1);
    assert_eq!(h.store_wide[0].0, i128::from(u64::MAX) + 1);
    assert_eq!(h.store_wide[0].2, 1);

    // Same-width trapping u64::MAX * u64::MAX (bit 127 = 1, > i128::MAX) must format as exact
    // unsigned u128 via text_wide(unsigned=1) + text_concat + trap, NOT negative i128.
    let u64_mul_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, u64t), local(1, u64t)],
            temps: vec![temp(0, u64t)],
            blocks: vec![block(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(
                                u64::MAX,
                            ))),
                            ty: u64t,
                            span: span(),
                        },
                    ),
                    assign(
                        MirPlace::temp(MirTempId(0)),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Mul,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            },
                            ty: u64t,
                            span: span(),
                        },
                    ),
                    store_convert_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Temp(MirTempId(0)),
                        u64t,
                        u64t,
                        x_sym,
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
            )],
            return_ty: u64t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let h = run_fused_store_case(&types, &interner, u64_mul_prog);
    let expected_product = u128::from(u64::MAX) * u128::from(u64::MAX);
    assert!(h.store_wide.is_empty());
    assert_eq!(h.traps.len(), 1);
    assert_eq!(h.traps[0].1, radix_abi::TRAP_KIND_PROGRAM_LOGIC);
    assert!(
        h.traps[0]
            .0
            .starts_with(&format!("{expected_product} does not fit in")),
        "expected unsigned product {expected_product}, got {:?}",
        h.traps[0].0
    );
    assert!(
        !h.traps[0].0.contains("negative value"),
        "unsigned u64 mul overflow must not report negative note: {:?}",
        h.traps[0].0
    );

    // Wide exact -i64::MIN -> s65 -> Convert(store: Some, i64) -> trap_store_wide(2^63).
    let neg_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, i64t), local(1, i64t)],
            temps: vec![temp(0, s65)],
            blocks: vec![block(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(
                                i64::MIN,
                            ))),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                    assign(
                        MirPlace::temp(MirTempId(0)),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Unary {
                                op: MirUnOp::Neg,
                                operand: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            },
                            ty: s65,
                            span: span(),
                        },
                    ),
                    store_convert_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Temp(MirTempId(0)),
                        s65,
                        i64t,
                        x_sym,
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
            )],
            return_ty: i64t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let h = run_fused_store_case(&types, &interner, neg_prog);
    assert_eq!(h.store_wide.len(), 1);
    assert_eq!(h.store_wide[0].0, -i128::from(i64::MIN));
    assert_eq!(h.store_wide[0].2, 0);
}

#[test]
fn fused_list_sum_store_trap_uses_array_sum_wide() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let x_sym = interner.intern("total");
    let i8t = MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8)));
    let u64t =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let list_i8 = MirType::semantic(types.intern(Type::Array(i8t.semantic_id())));
    let list_u64 = MirType::semantic(types.intern(Type::Array(u64t.semantic_id())));

    for (list_ty, elem_ty, expected_mode, expected_val, expected_unsigned) in [
        (list_i8, i8t, 0, 128_i128, 0_i8),
        (list_u64, u64t, 1, i128::from(u64::MAX) + 1, 1_i8),
    ] {
        let prog = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![local(0, list_ty), local(1, elem_ty)],
                temps: vec![temp(0, elem_ty)],
                blocks: vec![block(
                    0,
                    vec![
                        MirStatement {
                            kind: MirStatementKind::Construct {
                                destination: MirPlace::local(MirLocalId(0)),
                                aggregate: radix_mir::MirAggregate {
                                    ty: list_ty,
                                    kind: radix_mir::MirAggregateKind::Array,
                                    fields: radix_mir::MirAggregateFields::Ordered(vec![]),
                                },
                            },
                            span: span(),
                        },
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::temp(MirTempId(0))),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Sum),
                                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                    return_ty: elem_ty,
                                },
                            },
                            span: span(),
                        },
                        store_convert_stmt(
                            MirPlace::local(MirLocalId(1)),
                            MirOperand::Temp(MirTempId(0)),
                            elem_ty,
                            elem_ty,
                            x_sym,
                        ),
                    ],
                    MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(1),
                        )))),
                        span: span(),
                    },
                )],
                return_ty: elem_ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            }],
        };
        let h = run_fused_store_case(&types, &interner, prog);
        assert_eq!(h.sum_modes, vec![expected_mode]);
        assert_eq!(h.store_wide.len(), 1);
        assert_eq!(h.store_wide[0].0, expected_val);
        assert_eq!(h.store_wide[0].2, expected_unsigned);
    }
}

#[test]
fn ranged_int_and_wrapping_mul_or_neg_do_not_fuse() {
    use radix_types::IntPolicy;

    let mut types = TypeTable::new();
    let interner = Interner::new();
    let u64t =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let i64t =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64)));
    let s128 = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    )));
    let u128 = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(128),
    )));
    let wrap_u64 = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::U64)));
    let wrap_i64 = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::I64)));
    let ranged_trap_i64 = MirType::semantic(types.intern(Type::RangedInt {
        policy: IntPolicy::Trapping,
        width: NumericWidth::I64,
        lo: -10,
        hi: 10,
    }));

    let analyze = |types: &TypeTable,
                   interner: &Interner,
                   lhs_ty: MirType,
                   wide_ty: MirType,
                   dst_ty: MirType,
                   kind: MirValueKind| {
        let func = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![
                radix_mir::MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: lhs_ty,
                    mode: radix_mir::MirParamMode::Owned,
                    span: span(),
                },
                radix_mir::MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty: lhs_ty,
                    mode: radix_mir::MirParamMode::Owned,
                    span: span(),
                },
            ],
            locals: vec![local(0, lhs_ty), local(1, lhs_ty), local(2, dst_ty)],
            temps: vec![temp(0, wide_ty)],
            blocks: vec![block(
                0,
                vec![
                    assign(
                        MirPlace::temp(MirTempId(0)),
                        MirValue {
                            id: MirValueId(0),
                            ty: wide_ty,
                            kind,
                            span: span(),
                        },
                    ),
                    convert_stmt(
                        MirPlace::local(MirLocalId(2)),
                        MirOperand::Temp(MirTempId(0)),
                        wide_ty,
                        dst_ty,
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(2),
                    )))),
                    span: span(),
                },
            )],
            return_ty: dst_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        };
        let mut ctx = MirValidationContext::new(types);
        ctx.interner = MirInterner::Borrowed(interner);
        let refs = std::collections::HashMap::new();
        crate::fusion::analyze_fusions(&func, &ctx, &refs)
    };

    // 1. Wrapping Mul must NOT fuse.
    let plan = analyze(
        &types,
        &interner,
        u64t,
        u128,
        wrap_u64,
        MirValueKind::Binary {
            op: MirBinOp::Mul,
            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
            rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
        },
    );
    assert!(plan.pairs.is_empty(), "wrapping Mul must not fuse");
    assert!(plan.fused_temps.is_empty());

    // 2. Wrapping Neg must NOT fuse.
    let plan = analyze(
        &types,
        &interner,
        i64t,
        s128,
        wrap_i64,
        MirValueKind::Unary {
            op: MirUnOp::Neg,
            operand: MirOperand::Place(MirPlace::local(MirLocalId(0))),
        },
    );
    assert!(plan.pairs.is_empty(), "wrapping Neg must not fuse");
    assert!(plan.fused_temps.is_empty());

    // 3. RangedInt target must NOT fuse (so bounds/clamp/wrap logic runs).
    let plan = analyze(
        &types,
        &interner,
        i64t,
        s128,
        ranged_trap_i64,
        MirValueKind::Binary {
            op: MirBinOp::Add,
            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
            rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
        },
    );
    assert!(plan.pairs.is_empty(), "RangedInt Add must not fuse");
    assert!(plan.fused_temps.is_empty());

    // 4. Wrapping Add STILL fuses as before.
    let plan = analyze(
        &types,
        &interner,
        i64t,
        s128,
        wrap_i64,
        MirValueKind::Binary {
            op: MirBinOp::Add,
            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
            rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
        },
    );
    assert_eq!(plan.pairs.len(), 1, "wrapping Add should still fuse");
}
