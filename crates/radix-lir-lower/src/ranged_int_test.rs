//! Decoded-LIR oracle tests for `ranged_int.rs`:
//! 1. `wrapping<u32, 0‥3>` decrement wraps via signed/wide `i128` before truncation.
//! 2. Promoted exact `Primitive::Int` reduction accumulators allow `2 * i64::MAX <= u64::MAX`
//!    and trap `NUMERUS_OVERFLOW` past `u64::MAX`.
//! 3. `checked(f64) -> trapping<f32, 0.0…1.0> ⇥ string` invokes `__faber_rt_v1_float_store_message`.

use crate::{LowerConfig, lower_program_with_config};
use radix_abi::{SYMBOL_FLOAT_STORE_MESSAGE, SYMBOL_TRAP, TRAP_KIND_PROGRAM_LOGIC};
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{TrapKind, sexp, validate};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirConversion, MirConversionFlavor, MirFunction,
    MirFunctionId, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode,
    MirPlace, MirProgram, MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId,
    MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId,
    MirValueKind, ValidatedMir,
};
use radix_runtime_contract::trap::text::NUMERUS_OVERFLOW;
use radix_types::{FloatPolicy, IntPolicy, NumericWidth, Primitive, Type, TypeTable};

fn span() -> Span {
    Span::default()
}

fn stmt(kind: MirStatementKind) -> MirStatement {
    MirStatement { kind, span: span() }
}

fn param(id: u32, ty: MirType) -> MirParam {
    MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span: span(),
    }
}

fn read_raw(mem: &OracleMemory, ptr: u64, len: i64) -> String {
    let buf = mem
        .read(ptr, usize::try_from(len).expect("len"))
        .expect("read raw");
    String::from_utf8(buf.to_vec()).expect("utf8")
}

fn read_len_prefixed(mem: &OracleMemory, ptr: u64) -> String {
    let len_bytes = mem.read(ptr, 8).expect("read len");
    let len = usize::try_from(i64::from_le_bytes(len_bytes.try_into().unwrap())).expect("len");
    let buf = mem.read(ptr + 8, len).expect("read str");
    String::from_utf8(buf.to_vec()).expect("utf8")
}

fn decode_and_validate(types: &TypeTable, func: MirFunction) -> radix_lir::Program {
    let program = MirProgram {
        functions: vec![func],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(types);
    let interner = Interner::new();
    ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(program, ctx).expect("MIR valid");
    let lir = lower_program_with_config(&validated, LowerConfig::canonical()).expect("LIR lower");
    let decoded = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode LIR");
    let _ = validate(&decoded).expect("LIR valid");
    decoded
}

#[derive(Default)]
struct RangedHost {
    traps: Vec<(String, i32)>,
    float_msgs: Vec<(f64, String, i8)>,
}

impl RuntimeHost for RangedHost {
    fn call_import(
        &mut self,
        import: &radix_lir::Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        match import.name.as_str() {
            SYMBOL_TRAP => {
                let (Scalar::Ptr(ptr), Scalar::I32(kind)) = (args[1], args[2]) else {
                    panic!("bad trap args: {args:?}");
                };
                self.traps.push((read_len_prefixed(mem, ptr), kind));
                Err(TrapKind::ProgramLogic)
            }
            SYMBOL_FLOAT_STORE_MESSAGE => {
                let (Scalar::F64(val), Scalar::Ptr(ptr), Scalar::I64(len), Scalar::I8(narrow)) =
                    (args[1], args[2], args[3], args[4])
                else {
                    panic!("bad float_store_message args: {args:?}");
                };
                let suffix = read_raw(mem, ptr, len);
                self.float_msgs.push((val, suffix, narrow));
                Ok(Some(Scalar::Ptr(0xBEEF)))
            }
            other => panic!("unexpected import {other}"),
        }
    }
}

#[test]
fn ranged_wrapping_u32_decrement_wraps_before_trunc() {
    let mut types = TypeTable::new();
    let ring_ty = MirType::semantic(types.intern(Type::RangedInt {
        policy: IntPolicy::Wrapping,
        width: NumericWidth::U32,
        lo: 0,
        hi: 2,
    }));
    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, ring_ty)],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: ring_ty,
                mutable: true,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: ring_ty,
                mutable: false,
                span: span(),
            },
        ],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(1)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Sub,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Constant(MirConstant::UInt(1)),
                    },
                    ty: ring_ty,
                    span: span(),
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: ring_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let decoded = decode_and_validate(&types, func);
    let checked = validate(&decoded).expect("LIR valid");
    let mut host = RangedHost::default();
    // 0 -> 2 -> 1 -> 0 (not 0 -> 0 -> 2!).
    assert_eq!(
        run(
            &checked,
            radix_lir::FuncId(0),
            &[Scalar::Ptr(0), Scalar::I32(0)],
            &mut host
        )
        .expect("0 - 1"),
        Outcome::Returned(vec![Scalar::I32(2)])
    );
    assert_eq!(
        run(
            &checked,
            radix_lir::FuncId(0),
            &[Scalar::Ptr(0), Scalar::I32(2)],
            &mut host
        )
        .expect("2 - 1"),
        Outcome::Returned(vec![Scalar::I32(1)])
    );
    assert_eq!(
        run(
            &checked,
            radix_lir::FuncId(0),
            &[Scalar::Ptr(0), Scalar::I32(1)],
            &mut host
        )
        .expect("1 - 1"),
        Outcome::Returned(vec![Scalar::I32(0)])
    );
}

#[test]
fn exact_reduction_accumulator_allows_u64_max_and_traps_past_it() {
    let mut types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let wrap_u8 = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::U8)));

    // Simulate `reduce via sum exclusive n let i { return i64::MAX } ↦ wrapping<u8>`.
    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, int_ty)],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: int_ty,
                mutable: false,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: int_ty,
                mutable: true,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: wrap_u8,
                mutable: false,
                span: span(),
            },
        ],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: int_ty,
                span: span(),
            },
            MirTemp {
                id: MirTempId(1),
                ty: bool_ty,
                span: span(),
            },
        ],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    stmt(MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                            ty: int_ty,
                            span: span(),
                        },
                    }),
                    stmt(MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(0)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                            ty: int_ty,
                            span: span(),
                        },
                    }),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(1)),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![stmt(MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(1)),
                    value: MirValue {
                        id: MirValueId(2),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Lt,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            rhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        },
                        ty: bool_ty,
                        span: span(),
                    },
                })],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(1)),
                        then_block: MirBlockId(2),
                        else_block: MirBlockId(3),
                    },
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![
                    stmt(MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(0)),
                        value: MirValue {
                            id: MirValueId(3),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Temp(MirTempId(0)),
                                rhs: MirOperand::Constant(MirConstant::Int(i64::MAX)),
                            },
                            ty: int_ty,
                            span: span(),
                        },
                    }),
                    stmt(MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(4),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty: int_ty,
                            span: span(),
                        },
                    }),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(1)),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(3),
                statements: vec![stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(MirConversion {
                            source_ty: int_ty,
                            target_ty: wrap_u8,
                            flavor: MirConversionFlavor::Cast,
                            params: vec![],
                            recovery: None,
                            recovery_block: None,
                            struct_defaults: vec![],
                            store: None,
                        }),
                        args: vec![MirOperand::Temp(MirTempId(0))],
                        return_ty: wrap_u8,
                    },
                })],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(2),
                    )))),
                    span: span(),
                },
                span: span(),
            },
        ],
        return_ty: wrap_u8,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let decoded = decode_and_validate(&types, func);
    let checked = validate(&decoded).expect("LIR valid");
    let mut host = RangedHost::default();
    // 2 * i64::MAX = u64::MAX - 1 -> wrapping<u8> = 254.
    assert_eq!(
        run(
            &checked,
            radix_lir::FuncId(0),
            &[Scalar::Ptr(0), Scalar::I64(2)],
            &mut host
        )
        .expect("sum 2"),
        Outcome::Returned(vec![Scalar::I8(254_u8.cast_signed())])
    );
    // 3 * i64::MAX > u64::MAX -> traps NUMERUS_OVERFLOW (exit 70).
    let trap_out = run(
        &checked,
        radix_lir::FuncId(0),
        &[Scalar::Ptr(0), Scalar::I64(3)],
        &mut host,
    )
    .expect("sum 3");
    assert_eq!(
        trap_out,
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            site: 0,
        }
    );
    assert_eq!(
        host.traps,
        vec![(NUMERUS_OVERFLOW.to_owned(), TRAP_KIND_PROGRAM_LOGIC)]
    );
}

#[test]
fn ranged_float_checked_error_channel_uses_float_store_message() {
    use radix_mir::MirCallee;
    let mut types = TypeTable::new();
    let f64_ty = MirType::semantic(types.primitive(Primitive::Float));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let ranged_f32 = MirType::semantic(types.intern(Type::RangedFloat {
        policy: FloatPolicy::Trapping,
        width: NumericWidth::F32,
        lo: 0.0_f64.to_bits(),
        hi: 1.0_f64.to_bits(),
        hi_inclusive: true,
    }));
    let callee = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, f64_ty)],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: f64_ty,
                mutable: false,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: ranged_f32,
                mutable: false,
                span: span(),
            },
        ],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(MirConversion {
                        source_ty: f64_ty,
                        target_ty: ranged_f32,
                        flavor: MirConversionFlavor::Cast,
                        params: vec![],
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: vec![],
                        store: None,
                    }),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: ranged_f32,
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: ranged_f32,
        error_ty: Some(text_ty),
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let caller = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![param(0, f64_ty)],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: f64_ty,
                mutable: false,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: ranged_f32,
                mutable: true,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: text_ty,
                mutable: true,
                span: span(),
            },
        ],
        temps: vec![],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        error_place: MirPlace::local(MirLocalId(2)),
                        ok_block: MirBlockId(1),
                        error_block: MirBlockId(2),
                    },
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                        MirConstant::String(Interner::new().intern("ok")),
                    ))),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(2),
                    )))),
                    span: span(),
                },
                span: span(),
            },
        ],
        return_ty: text_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let mut interner = Interner::new();
    let ok_sym = interner.intern("ok");
    let mut caller = caller;
    caller.blocks[1].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::String(ok_sym))));
    let program = MirProgram {
        functions: vec![callee, caller],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(program, ctx).expect("MIR valid");
    let lir = lower_program_with_config(&validated, LowerConfig::canonical()).expect("LIR lower");
    let decoded = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode LIR");
    let checked = validate(&decoded).expect("LIR valid");

    let mut host = RangedHost::default();
    let caller_id = decoded.functions[1].id;
    let Outcome::Returned(ok_vals) = run(
        &checked,
        caller_id,
        &[Scalar::Ptr(0), Scalar::F64(0.5)],
        &mut host,
    )
    .expect("in range") else {
        panic!("expected return");
    };
    assert_eq!(ok_vals.len(), 1);
    assert!(host.float_msgs.is_empty());

    let out = run(
        &checked,
        caller_id,
        &[Scalar::Ptr(0), Scalar::F64(1.003_906_25)],
        &mut host,
    )
    .expect("out of range");
    assert_eq!(out, Outcome::Returned(vec![Scalar::Ptr(0xBEEF)]));
    assert_eq!(host.float_msgs.len(), 1);
    assert_eq!(host.float_msgs[0].2, 1);
    assert_eq!(
        host.float_msgs[0].1,
        " does not fit in `trapping<f32, 0.0 … 1.0>`"
    );
}

#[test]
fn extend_wide_exact_slots_skips_loop_index_compared_against_i64() {
    // Mirrors `corpus/behavior/device-programs/a-wrapping-u64-hash-runs-the-same-on-the-jit/main.fab`:
    // `tick` has a self-cycle (`tick = tick + 1`) and feeds `tick ↦ wrapping<u64>`,
    // AND is compared in `tick < limit` (`MirBinOp::Lt`). It must NOT be promoted to `i128`
    // (which previously failed LIR validation with `cmp 'slt' invalid for i128 and i64`).
    let mut types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let wrap_u64 = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::U64)));

    let tick = MirLocalId(0);
    let acc = MirLocalId(1);
    let cond_tmp = MirTempId(0);
    let conv_tmp = MirTempId(1);
    let next_tmp = MirTempId(2);

    let func = MirFunction {
        id: MirFunctionId(0),
        name: None,
        source: None,
        params: vec![],
        locals: vec![
            MirLocal {
                id: tick,
                name: None,
                ty: int_ty,
                mutable: true,
                span: span(),
            },
            MirLocal {
                id: acc,
                name: None,
                ty: wrap_u64,
                mutable: true,
                span: span(),
            },
        ],
        temps: vec![
            MirTemp {
                id: cond_tmp,
                ty: bool_ty,
                span: span(),
            },
            MirTemp {
                id: conv_tmp,
                ty: wrap_u64,
                span: span(),
            },
            MirTemp {
                id: next_tmp,
                ty: int_ty,
                span: span(),
            },
        ],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    stmt(MirStatementKind::Assign {
                        place: MirPlace::local(tick),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                            ty: int_ty,
                            span: span(),
                        },
                    }),
                    stmt(MirStatementKind::Assign {
                        place: MirPlace::local(acc),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(0))),
                            ty: wrap_u64,
                            span: span(),
                        },
                    }),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(1)),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![stmt(MirStatementKind::Assign {
                    place: MirPlace::temp(cond_tmp),
                    value: MirValue {
                        id: MirValueId(2),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Lt,
                            lhs: MirOperand::Place(MirPlace::local(tick)),
                            rhs: MirOperand::Constant(MirConstant::Int(4)),
                        },
                        ty: bool_ty,
                        span: span(),
                    },
                })],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(cond_tmp),
                        then_block: MirBlockId(2),
                        else_block: MirBlockId(3),
                    },
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![
                    stmt(MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(conv_tmp)),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                store: None,
                                flavor: MirConversionFlavor::Runtime,
                                source_ty: int_ty,
                                target_ty: wrap_u64,
                                params: vec![],
                                recovery: None,
                                recovery_block: None,
                                struct_defaults: vec![],
                            }),
                            args: vec![MirOperand::Place(MirPlace::local(tick))],
                            return_ty: wrap_u64,
                        },
                    }),
                    stmt(MirStatementKind::Assign {
                        place: MirPlace::local(acc),
                        value: MirValue {
                            id: MirValueId(3),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(acc)),
                                rhs: MirOperand::Temp(conv_tmp),
                            },
                            ty: wrap_u64,
                            span: span(),
                        },
                    }),
                    stmt(MirStatementKind::Assign {
                        place: MirPlace::temp(next_tmp),
                        value: MirValue {
                            id: MirValueId(4),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(tick)),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty: int_ty,
                            span: span(),
                        },
                    }),
                    stmt(MirStatementKind::Assign {
                        place: MirPlace::local(tick),
                        value: MirValue {
                            id: MirValueId(5),
                            kind: MirValueKind::Operand(MirOperand::Temp(next_tmp)),
                            ty: int_ty,
                            span: span(),
                        },
                    }),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(1)),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(3),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(acc)))),
                    span: span(),
                },
                span: span(),
            },
        ],
        return_ty: wrap_u64,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };

    let ctx = MirValidationContext::new(&types);
    let mut wide = std::collections::HashSet::new();
    super::extend_wide_exact_slots(
        &func,
        &ctx,
        &crate::closures::SpecialSlots::default(),
        &std::collections::HashSet::new(),
        &mut wide,
    );
    assert!(
        !wide.contains(&crate::closures::SlotKey::Local(tick)),
        "loop index compared against i64 must not be promoted: {wide:?}"
    );

    let decoded = decode_and_validate(&types, func);
    let checked = validate(&decoded).expect("LIR valid");
    let mut host = RangedHost::default();
    let out = run(
        &checked,
        decoded.functions[0].id,
        &[Scalar::Ptr(0)],
        &mut host,
    )
    .expect("run");
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(6)]));
}

#[derive(Default)]
struct InfFloatPolicyHost {
    inf_val: f64,
    sat_round_calls: usize,
    round_calls: usize,
    infs: Vec<i128>,
    lists: Vec<Vec<i64>>,
}

impl RuntimeHost for InfFloatPolicyHost {
    fn call_import(
        &mut self,
        import: &radix_lir::Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        match import.name.as_str() {
            "__faber_rt_v1_inf_to_float" | "__faber_rt_v1_inf_float" => {
                Ok(Some(Scalar::F64(self.inf_val)))
            }
            "__faber_rt_v1_param_float_saturating_round" => {
                self.sat_round_calls += 1;
                let [Scalar::Ptr(_), Scalar::F64(v), Scalar::I32(pf)] = args else {
                    panic!("bad param_float_saturating_round args: {args:?}");
                };
                let fmt = radix_types::FloatFormat::new(
                    (*pf >> 16) != 0,
                    ((*pf >> 8) & 0xff) as u8,
                    (*pf & 0xff) as u8,
                )
                .unwrap();
                Ok(Some(Scalar::F64(fmt.saturating_round_f64(*v))))
            }
            "__faber_rt_v1_param_float_round" => {
                self.round_calls += 1;
                Ok(Some(args[1]))
            }
            "__faber_rt_v1_inf_digits" => {
                let [Scalar::Ptr(_), Scalar::Ptr(txt)] = args else {
                    panic!("bad inf_digits args: {args:?}");
                };
                let v: i128 = read_len_prefixed(mem, *txt).parse().expect("digits");
                let id = self.infs.len() as u64 + 0x1000;
                self.infs.push(v);
                Ok(Some(Scalar::Ptr(id)))
            }
            "__faber_rt_v1_inf_int" => {
                let [Scalar::Ptr(_), Scalar::I64(v)] = args else {
                    panic!("bad inf_int args: {args:?}");
                };
                let id = self.infs.len() as u64 + 0x1000;
                self.infs.push(i128::from(*v));
                Ok(Some(Scalar::Ptr(id)))
            }
            "__faber_rt_v1_inf_binary" => {
                let [
                    Scalar::Ptr(_),
                    Scalar::Ptr(a),
                    Scalar::Ptr(b),
                    Scalar::I32(0),
                ] = args
                else {
                    panic!("bad inf_binary args: {args:?}");
                };
                let av = self.infs[(*a - 0x1000) as usize];
                let bv = self.infs[(*b - 0x1000) as usize];
                let id = self.infs.len() as u64 + 0x1000;
                self.infs.push(av + bv);
                Ok(Some(Scalar::Ptr(id)))
            }
            "__faber_rt_v1_inf_list_sum" => {
                let [Scalar::Ptr(_), Scalar::Ptr(arr)] = args else {
                    panic!("bad inf_list_sum args: {args:?}");
                };
                let sum = self.lists[(*arr - 0x7000) as usize]
                    .iter()
                    .map(|handle| self.infs[(*handle as u64 - 0x1000) as usize])
                    .sum();
                let id = self.infs.len() as u64 + 0x1000;
                self.infs.push(sum);
                Ok(Some(Scalar::Ptr(id)))
            }
            "__faber_rt_v1_array_new" => {
                assert_eq!(args[1], Scalar::I32(radix_abi::VALUE_KIND_MAGNUS as i32));
                let id = self.lists.len() as u64 + 0x7000;
                self.lists.push(Vec::new());
                Ok(Some(Scalar::Ptr(id)))
            }
            "__faber_rt_v1_array_push" => {
                let [Scalar::Ptr(_), Scalar::Ptr(arr), Scalar::I64(elem)] = args else {
                    panic!("bad array_push args: {args:?}");
                };
                self.lists[(*arr - 0x7000) as usize].push(*elem);
                Ok(Some(Scalar::Ptr(*arr)))
            }
            "__faber_rt_v1_array_length" => {
                let [Scalar::Ptr(_), Scalar::Ptr(arr)] = args else {
                    panic!("bad array_length args: {args:?}");
                };
                Ok(Some(Scalar::I64(
                    self.lists[(*arr - 0x7000) as usize].len() as i64,
                )))
            }
            "__faber_rt_v1_array_get" => {
                let [Scalar::Ptr(_), Scalar::Ptr(arr), Scalar::I64(idx)] = args else {
                    panic!("bad array_get args: {args:?}");
                };
                Ok(Some(Scalar::I64(
                    self.lists[(*arr - 0x7000) as usize][*idx as usize],
                )))
            }
            other => panic!("unexpected import `{other}` in InfFloatPolicyHost"),
        }
    }
}

#[test]
fn inf_to_policy_float_clamps_saturating_and_traps_trapping() {
    let run_case = |inf_val: f64,
                    make_dst: fn(&mut TypeTable) -> radix_types::TypeId,
                    recovery: Option<f64>| {
        let mut types = TypeTable::new();
        let inf_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::Inf));
        let dst_id = make_dst(&mut types);
        let dst_ty = MirType::semantic(dst_id);
        let out_tmp = MirTempId(0);
        let func = MirFunction {
            id: MirFunctionId(0),
            name: None,
            source: None,
            params: vec![param(0, inf_ty)],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: inf_ty,
                mutable: false,
                span: span(),
            }],
            temps: vec![MirTemp {
                id: out_tmp,
                ty: dst_ty,
                span: span(),
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(out_tmp)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(MirConversion {
                            store: None,
                            flavor: MirConversionFlavor::Runtime,
                            source_ty: inf_ty,
                            target_ty: dst_ty,
                            params: vec![],
                            recovery: recovery.map(|f| MirOperand::Constant(MirConstant::Float(f))),
                            recovery_block: None,
                            struct_defaults: vec![],
                        }),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: dst_ty,
                    },
                })],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Temp(out_tmp))),
                    span: span(),
                },
                span: span(),
            }],
            return_ty: dst_ty,
            error_ty: None,
            is_async: false,
            is_arena: false,
            shader_stage: None,
            is_generator: false,
            span: span(),
        };
        let decoded = decode_and_validate(&types, func);
        let checked = validate(&decoded).expect("LIR valid");
        let mut host = InfFloatPolicyHost {
            inf_val,
            ..Default::default()
        };
        let out = run(
            &checked,
            decoded.functions[0].id,
            &[Scalar::Ptr(0), Scalar::Ptr(0x1000)],
            &mut host,
        )
        .expect("run");
        (out, host)
    };

    let (sat_f64_pos, _) = run_case(
        f64::INFINITY,
        |t| {
            t.intern(Type::PolicyFloat(
                FloatPolicy::Saturating,
                NumericWidth::F64,
            ))
        },
        None,
    );
    assert_eq!(sat_f64_pos, Outcome::Returned(vec![Scalar::F64(f64::MAX)]));

    let (sat_f64_neg, _) = run_case(
        f64::NEG_INFINITY,
        |t| {
            t.intern(Type::PolicyFloat(
                FloatPolicy::Saturating,
                NumericWidth::F64,
            ))
        },
        None,
    );
    assert_eq!(sat_f64_neg, Outcome::Returned(vec![Scalar::F64(f64::MIN)]));

    let (sat_f32_pos, _) = run_case(
        f64::INFINITY,
        |t| {
            t.intern(Type::PolicyFloat(
                FloatPolicy::Saturating,
                NumericWidth::F32,
            ))
        },
        None,
    );
    assert_eq!(sat_f32_pos, Outcome::Returned(vec![Scalar::F32(f32::MAX)]));

    let (sat_f32_neg, _) = run_case(
        f64::NEG_INFINITY,
        |t| {
            t.intern(Type::PolicyFloat(
                FloatPolicy::Saturating,
                NumericWidth::F32,
            ))
        },
        None,
    );
    assert_eq!(sat_f32_neg, Outcome::Returned(vec![Scalar::F32(f32::MIN)]));

    let (trap_f64, _) = run_case(
        f64::INFINITY,
        |t| t.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F64)),
        None,
    );
    assert!(matches!(
        trap_f64,
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));

    let (rec_f64, _) = run_case(
        f64::INFINITY,
        |t| t.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F64)),
        Some(42.0),
    );
    assert_eq!(rec_f64, Outcome::Returned(vec![Scalar::F64(42.0)]));

    let (sat_e4m3, host_e4m3) = run_case(
        1000.0,
        |t| {
            let fmt = radix_types::FloatFormat::new(true, 4, 3).expect("e4m3");
            t.intern(Type::PolicyFloat(
                FloatPolicy::Saturating,
                NumericWidth::FloatBits(fmt),
            ))
        },
        None,
    );
    assert_eq!(sat_e4m3, Outcome::Returned(vec![Scalar::F64(240.0)]));
    assert_eq!(host_e4m3.sat_round_calls, 1);
    assert_eq!(host_e4m3.round_calls, 0);
}

#[test]
fn list_inf_sum_uses_runtime_helper() {
    let mut types = TypeTable::new();
    let inf_id = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let inf_ty = MirType::semantic(inf_id);
    let list_inf_ty = MirType::semantic(types.intern(Type::Array(inf_id)));
    let arr_tmp = MirTempId(0);
    let sum_tmp = MirTempId(1);
    let func = MirFunction {
        id: MirFunctionId(0),
        name: None,
        source: None,
        params: vec![],
        locals: vec![],
        temps: vec![
            MirTemp {
                id: arr_tmp,
                ty: list_inf_ty,
                span: span(),
            },
            MirTemp {
                id: sum_tmp,
                ty: inf_ty,
                span: span(),
            },
        ],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                stmt(MirStatementKind::Construct {
                    destination: MirPlace::temp(arr_tmp),
                    aggregate: radix_mir::MirAggregate {
                        kind: radix_mir::MirAggregateKind::Array,
                        ty: list_inf_ty,
                        fields: radix_mir::MirAggregateFields::Ordered(vec![
                            radix_mir::MirAggregateItem::Operand(MirOperand::Constant(
                                MirConstant::Magnus("1267650600228229401496703205376".to_owned()),
                            )),
                            radix_mir::MirAggregateItem::Operand(MirOperand::Constant(
                                MirConstant::Magnus("1267650600228229401496703205376".to_owned()),
                            )),
                            radix_mir::MirAggregateItem::Operand(MirOperand::Constant(
                                MirConstant::Int(1),
                            )),
                        ]),
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(sum_tmp)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(radix_types::MirCollectionOp::Sum),
                        args: vec![MirOperand::Temp(arr_tmp)],
                        return_ty: inf_ty,
                    },
                }),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(sum_tmp))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: inf_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let decoded = decode_and_validate(&types, func);
    assert!(
        decoded
            .imports
            .iter()
            .any(|i| i.name == "__faber_rt_v1_inf_list_sum")
    );

    let checked = validate(&decoded).expect("LIR valid");
    let mut host = InfFloatPolicyHost::default();
    let Outcome::Returned(vals) = run(
        &checked,
        decoded.functions[0].id,
        &[Scalar::Ptr(0)],
        &mut host,
    )
    .expect("run") else {
        panic!("expected Returned");
    };
    let [Scalar::Ptr(ptr)] = vals.as_slice() else {
        panic!("expected ptr, got {vals:?}");
    };
    assert_eq!(host.infs[(*ptr - 0x1000) as usize], 2 * (1_i128 << 100) + 1);
}

#[test]
fn trapping_ranged_int_recovery_checks_range_bounds() {
    let mut types = TypeTable::new();
    let u8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8)));
    let u16_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U16)));
    let ranged_ty = MirType::semantic(types.intern(Type::RangedInt {
        policy: IntPolicy::Trapping,
        width: NumericWidth::U8,
        lo: 0,
        hi: 100,
    }));
    let run_case = |src_ty: MirType, val: Scalar| -> i8 {
        let func = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, src_ty)],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: src_ty,
                    mutable: true,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: ranged_ty,
                    mutable: false,
                    span: span(),
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(MirConversion {
                            source_ty: src_ty,
                            target_ty: ranged_ty,
                            params: vec![],
                            recovery: Some(MirOperand::Constant(MirConstant::UInt(100))),
                            recovery_block: None,
                            flavor: MirConversionFlavor::Runtime,
                            struct_defaults: vec![],
                            store: None,
                        }),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: ranged_ty,
                    },
                })],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
                span: span(),
            }],
            return_ty: ranged_ty,
            error_ty: None,
            is_async: false,
            is_arena: false,
            shader_stage: None,
            is_generator: false,
            span: span(),
        };
        let decoded = decode_and_validate(&types, func);
        let checked = validate(&decoded).expect("LIR valid");
        let mut host = RangedHost::default();
        let Outcome::Returned(vals) = run(
            &checked,
            radix_lir::FuncId(0),
            &[Scalar::Ptr(0), val],
            &mut host,
        )
        .expect("oracle run") else {
            panic!("expected Returned");
        };
        match vals[0] {
            Scalar::I8(v) => v,
            other => panic!("expected Scalar::I8, got {other:?}"),
        }
    };

    assert_eq!(run_case(u16_ty, Scalar::I16(130)), 100);
    assert_eq!(run_case(u16_ty, Scalar::I16(90)), 90);
    assert_eq!(run_case(u8_ty, Scalar::I8(130u8.cast_signed())), 100);
    assert_eq!(run_case(u8_ty, Scalar::I8(42)), 42);
}

#[test]
fn wide_switch_out_of_range_case_preserves_dominance() {
    let mut types = TypeTable::new();
    let u128_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(128),
    )));
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, u128_ty), param(1, i64_ty)],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: u128_ty,
                mutable: true,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: i64_ty,
                mutable: true,
                span: span(),
            },
        ],
        temps: vec![],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Switch {
                        value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        cases: vec![
                            radix_mir::MirSwitchCase {
                                value: MirConstant::Int(-1),
                                target: MirBlockId(1),
                            },
                            radix_mir::MirSwitchCase {
                                value: MirConstant::Magnus(
                                    "-340282366920938463463374607431768211456".to_owned(),
                                ),
                                target: MirBlockId(2),
                            },
                            radix_mir::MirSwitchCase {
                                value: MirConstant::Magnus(
                                    "340282366920938463463374607431768211455".to_owned(),
                                ),
                                target: MirBlockId(3),
                            },
                        ],
                        default: MirBlockId(4),
                    },
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        2,
                    )))),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(3),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        6,
                    )))),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(4),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        7,
                    )))),
                    span: span(),
                },
                span: span(),
            },
        ],
        return_ty: i64_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let decoded = decode_and_validate(&types, func);
    let checked = validate(&decoded).expect("LIR valid");
    let mut host = RangedHost::default();
    assert_eq!(
        run(
            &checked,
            radix_lir::FuncId(0),
            &[Scalar::Ptr(0), Scalar::I128(-1), Scalar::I64(99)],
            &mut host
        )
        .expect("run max"),
        Outcome::Returned(vec![Scalar::I64(6)])
    );
    assert_eq!(
        run(
            &checked,
            radix_lir::FuncId(0),
            &[Scalar::Ptr(0), Scalar::I128(5), Scalar::I64(99)],
            &mut host
        )
        .expect("run default"),
        Outcome::Returned(vec![Scalar::I64(7)])
    );
}

#[test]
fn neg_magnus_i128_min_and_shr_truncation_to_narrow_dest() {
    let mut types = TypeTable::new();
    let i128_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    )));
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let u16_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U16)));
    let neg_func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: i128_ty,
            mutable: false,
            span: span(),
        }],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Unary {
                        op: radix_mir::MirUnOp::Neg,
                        operand: MirOperand::Constant(MirConstant::Magnus(
                            "170141183460469231731687303715884105728".to_owned(),
                        )),
                    },
                    ty: i128_ty,
                    span: span(),
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: i128_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let decoded = decode_and_validate(&types, neg_func);
    let checked = validate(&decoded).expect("LIR valid");
    let mut host = RangedHost::default();
    assert_eq!(
        run(&checked, radix_lir::FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("neg i128::MIN"),
        Outcome::Returned(vec![Scalar::I128(i128::MIN)])
    );

    let shr_func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, i64_ty)],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: i64_ty,
                mutable: true,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: u16_ty,
                mutable: false,
                span: span(),
            },
        ],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(1)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Shr,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Constant(MirConstant::UInt(2)),
                    },
                    ty: u16_ty,
                    span: span(),
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: u16_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let decoded_shr = decode_and_validate(&types, shr_func);
    let checked_shr = validate(&decoded_shr).expect("LIR valid");
    assert_eq!(
        run(
            &checked_shr,
            radix_lir::FuncId(0),
            &[Scalar::Ptr(0), Scalar::I64(i64::MAX)],
            &mut host
        )
        .expect("shr trunc"),
        Outcome::Returned(vec![Scalar::I16(-1)])
    );
}

#[test]
fn signed_i64_to_u128_with_recovery_takes_fallback_on_negative() {
    let mut types = TypeTable::new();
    let i64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64)));
    let u128_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(128),
    )));
    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, i64_ty)],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: i64_ty,
                mutable: false,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: u128_ty,
                mutable: false,
                span: span(),
            },
        ],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty: i64_ty,
                        target_ty: u128_ty,
                        params: vec![],
                        recovery: Some(MirOperand::Constant(MirConstant::UInt(42))),
                        recovery_block: None,
                        struct_defaults: vec![],
                    }),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: u128_ty,
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: u128_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };
    let decoded = decode_and_validate(&types, func);
    let checked = validate(&decoded).expect("LIR valid");
    let mut host = RangedHost::default();
    assert_eq!(
        run(
            &checked,
            radix_lir::FuncId(0),
            &[Scalar::Ptr(0), Scalar::I64(-1)],
            &mut host
        )
        .expect("neg fallback"),
        Outcome::Returned(vec![Scalar::I128(42)])
    );
    assert_eq!(
        run(
            &checked,
            radix_lir::FuncId(0),
            &[Scalar::Ptr(0), Scalar::I64(7)],
            &mut host
        )
        .expect("pos passthrough"),
        Outcome::Returned(vec![Scalar::I128(7)])
    );
}

#[test]
fn wide_shift_accumulator_promotes_unless_returned_as_int() {
    let mut types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let wrap_ty = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::U64)));
    let acc = MirLocalId(0);
    let out = MirLocalId(1);
    let mut func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![
            MirLocal {
                id: acc,
                name: None,
                ty: int_ty,
                mutable: true,
                span: span(),
            },
            MirLocal {
                id: out,
                name: None,
                ty: wrap_ty,
                mutable: true,
                span: span(),
            },
        ],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(acc),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                        ty: int_ty,
                        span: span(),
                    },
                }),
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(acc),
                    value: MirValue {
                        id: MirValueId(1),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Shl,
                            lhs: MirOperand::Place(MirPlace::local(acc)),
                            rhs: MirOperand::Constant(MirConstant::Int(63)),
                        },
                        ty: int_ty,
                        span: span(),
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(out)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(MirConversion {
                            source_ty: int_ty,
                            target_ty: wrap_ty,
                            flavor: MirConversionFlavor::Cast,
                            params: vec![],
                            recovery: None,
                            recovery_block: None,
                            struct_defaults: vec![],
                            store: None,
                        }),
                        args: vec![MirOperand::Place(MirPlace::local(acc))],
                        return_ty: wrap_ty,
                    },
                }),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(out)))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: wrap_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span: span(),
    };
    let slots = |func: &MirFunction| {
        let mut wide = std::collections::HashSet::new();
        super::extend_wide_exact_slots(
            func,
            &MirValidationContext::new(&types),
            &crate::closures::SpecialSlots::default(),
            &std::collections::HashSet::new(),
            &mut wide,
        );
        wide
    };
    assert!(slots(&func).contains(&crate::closures::SlotKey::Local(acc)));
    let decoded = decode_and_validate(&types, func.clone());
    let checked = validate(&decoded).expect("LIR valid");
    assert_eq!(
        run(
            &checked,
            decoded.functions[0].id,
            &[Scalar::Ptr(0)],
            &mut RangedHost::default()
        )
        .expect("run"),
        Outcome::Returned(vec![Scalar::I64(i64::MIN)])
    );

    func.return_ty = int_ty;
    func.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(acc))));
    assert!(!slots(&func).contains(&crate::closures::SlotKey::Local(acc)));
    decode_and_validate(&types, func);
}
