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
