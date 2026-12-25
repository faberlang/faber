//! Decoded-LIR oracle tests for conversion error-channel propagation,
//! safe float<->int recovery/trapping, `via hex|bin|oct` radix and `via code`
//! codepoint conversions, `d64` explicit traps/policy-word totals, and
//! same-width `Bits <-> Int / Float` bitcasts.

use crate::*;
use radix_abi::{
    SYMBOL_CHAR_CODE, SYMBOL_DEC_COMPARE, SYMBOL_DEC_INT, SYMBOL_DEC_STORE, SYMBOL_DEC_TO_INT,
    SYMBOL_MATH_F64, SYMBOL_NUMERIC_PARSE_STATUS, SYMBOL_PARSE_STATUS, SYMBOL_TEXT_FROM_ASCII,
    SYMBOL_TEXT_LENGTH, SYMBOL_TEXT_PARSE_I64_STATUS, SYMBOL_TEXT_PARSE_U64_STATUS, SYMBOL_TRAP,
    SYMBOL_TRAP_CONVERSION_STATUS, SYMBOL_VALOR_TEXT,
};
use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{sexp, validate::validate};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirCallee, MirConstant, MirConversion, MirConversionFlavor,
    MirFunction, MirFunctionId, MirInterner, MirIntrinsic, MirLocal, MirLocalId, MirOperand,
    MirParam, MirParamMode, MirPlace, MirProgram, MirRuntimeCall, MirStatement, MirStatementKind,
    MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue,
    MirValueId, MirValueKind, ValidatedMir,
};
use radix_types::{BitsWidth, NumericWidth, Primitive, Type, TypeTable};

fn span() -> Span {
    Span::default()
}

fn lower_and_decode(
    types: &TypeTable,
    interner: &Interner,
    program: MirProgram,
    display_names: Vec<(DefId, &'static str)>,
    enum_variants: Vec<(DefId, Vec<DefId>)>,
    struct_fields: Vec<(DefId, Vec<(radix_lexer::Symbol, radix_types::TypeId)>)>,
) -> radix_lir::Program {
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(interner);
    for (def, name) in display_names {
        ctx.display_names.insert(def, name.to_owned());
    }
    for (def, vars) in enum_variants {
        ctx.enum_variants.insert(def, vars);
    }
    for (def, fields) in struct_fields {
        let order = ctx.variant_field_order.entry(def).or_default();
        let map = ctx.variant_fields.entry(def).or_default();
        for (sym, ty) in fields {
            order.push(sym);
            map.insert(sym, MirType::semantic(ty));
        }
    }
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("lower to LIR");
    let encoded = sexp::encode(&lir).to_string_pretty();
    sexp::decode(&encoded).expect("decode LIR")
}

fn mk_convert_stmt(
    dst: MirPlace,
    arg: MirOperand,
    src_ty: MirType,
    dst_ty: MirType,
    params: Vec<radix_lexer::Symbol>,
    recovery: Option<MirOperand>,
    recovery_block: Option<MirBlockId>,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(dst),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: src_ty,
                    target_ty: dst_ty,
                    params,
                    recovery,
                    recovery_block,
                    struct_defaults: vec![],
                }),
                args: vec![arg],
                return_ty: dst_ty,
            },
        },
        span: span(),
    }
}

fn mk_simple_fn(
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    temps: Vec<MirTemp>,
    blocks: Vec<MirBlock>,
    return_ty: MirType,
    error_ty: Option<MirType>,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals,
        temps,
        blocks,
        return_ty,
        error_ty,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    }
}

/// Append a wrapper `FuncId(1)` that calls `FuncId(0)` with `TryCall`, returning `100` on
/// error or `0` on success (allocating a real stack slot for `err_out` inside the oracle!).
fn with_try_call_caller(
    callee: MirFunction,
    call_args: Vec<MirOperand>,
    ok_ty: MirType,
    err_ty: MirType,
    ret_ty: MirType,
    ok_val: MirConstant,
    err_val: MirConstant,
) -> MirProgram {
    let caller = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: callee.params.clone(),
        locals: {
            let mut ls: Vec<MirLocal> = callee
                .params
                .iter()
                .map(|p| MirLocal {
                    id: p.local,
                    name: None,
                    ty: p.ty,
                    mutable: false,
                    span: span(),
                })
                .collect();
            ls.push(MirLocal {
                id: MirLocalId(10),
                name: None,
                ty: ok_ty,
                mutable: true,
                span: span(),
            });
            ls.push(MirLocal {
                id: MirLocalId(11),
                name: None,
                ty: err_ty,
                mutable: true,
                span: span(),
            });
            ls
        },
        temps: vec![],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: call_args,
                        destination: Some(MirPlace::local(MirLocalId(10))),
                        ok_block: MirBlockId(1),
                        error_place: MirPlace::local(MirLocalId(11)),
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
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(ok_val))),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(err_val))),
                    span: span(),
                },
                span: span(),
            },
        ],
        return_ty: ret_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    MirProgram {
        functions: vec![callee, caller],
    }
}

fn read_text(mem: &OracleMemory, ptr: u64) -> String {
    let len_bytes = mem.read(ptr, 8).expect("read text len");
    let len_buf: [u8; 8] = len_bytes.try_into().expect("8-byte len");
    let len = usize::try_from(i64::from_le_bytes(len_buf)).expect("non-negative text len");
    let bytes = mem.read(ptr + 8, len).expect("read text bytes");
    String::from_utf8(bytes.to_vec()).expect("utf8 text")
}

struct ConvHost {
    status_traps: Vec<i32>,
    traps: Vec<(String, i32)>,
    parse_ok: i8,
    parse_val: u64,
    parse_status: i32,
    last_radix: Option<i32>,
    dec_store_null: bool,
    dec_int_raw: i64,
    dec_status: i32,
    dec_lo_hi: Option<(i64, i64)>,
    dec_cmp_order: i32,
    char_code_val: i64,
    saw_text_from_ascii: bool,
    boxed_texts: Vec<String>,
}

impl Default for ConvHost {
    fn default() -> Self {
        Self {
            status_traps: vec![],
            traps: vec![],
            parse_ok: 1,
            parse_val: 0,
            parse_status: 0,
            last_radix: None,
            dec_store_null: false,
            dec_int_raw: 0,
            dec_status: 0,
            dec_lo_hi: None,
            dec_cmp_order: 0,
            char_code_val: 0,
            saw_text_from_ascii: false,
            boxed_texts: vec![],
        }
    }
}

impl RuntimeHost for ConvHost {
    fn call_import(
        &mut self,
        import: &radix_lir::Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        match import.name.as_str() {
            SYMBOL_MATH_F64 => {
                let (Scalar::I32(op), Scalar::F64(x)) = (args[1], args[2]) else {
                    panic!("bad math_f64 args: {args:?}");
                };
                let r = match op {
                    23 => x.floor(),
                    24 => x.ceil(),
                    25 => x.round_ties_even(),
                    26 => x.trunc(),
                    _ => panic!("unexpected math_f64 op {op}"),
                };
                Ok(Some(Scalar::F64(r)))
            }
            SYMBOL_TEXT_PARSE_I64_STATUS | SYMBOL_TEXT_PARSE_U64_STATUS => {
                let (Scalar::I32(radix), Scalar::Ptr(out_addr)) = (args[2], args[3]) else {
                    panic!("bad text parse args: {args:?}");
                };
                self.last_radix = Some(radix);
                if self.parse_ok != 0 {
                    mem.write(out_addr, &self.parse_val.to_le_bytes()).unwrap();
                }
                Ok(Some(Scalar::I8(self.parse_ok)))
            }
            SYMBOL_PARSE_STATUS => Ok(Some(Scalar::I32(self.parse_status))),
            SYMBOL_NUMERIC_PARSE_STATUS => Ok(Some(Scalar::I32(self.dec_status))),
            SYMBOL_TEXT_FROM_ASCII => {
                self.saw_text_from_ascii = true;
                Ok(Some(args[1]))
            }
            SYMBOL_TEXT_LENGTH => {
                if let Scalar::Ptr(p) = args[1] {
                    // For Ascii test handles (no length prefix), read NUL-terminated bytes if needed.
                    let len = if self.saw_text_from_ascii {
                        let mut n = 0usize;
                        loop {
                            let b = mem.read(p + n as u64, 1).expect("read ascii byte")[0];
                            if b == 0 {
                                break;
                            }
                            n += 1;
                        }
                        n as i64
                    } else {
                        read_text(mem, p).chars().count() as i64
                    };
                    Ok(Some(Scalar::I64(len)))
                } else {
                    panic!("bad text_length args: {args:?}");
                }
            }
            SYMBOL_CHAR_CODE => Ok(Some(Scalar::I64(self.char_code_val))),
            SYMBOL_VALOR_TEXT => {
                if let Scalar::Ptr(p) = args[1] {
                    self.boxed_texts.push(read_text(mem, p));
                    Ok(Some(Scalar::Ptr(p)))
                } else {
                    panic!("bad valor_text args: {args:?}");
                }
            }
            SYMBOL_DEC_STORE => {
                if self.dec_store_null {
                    Ok(Some(Scalar::Ptr(0)))
                } else {
                    Ok(Some(args[1]))
                }
            }
            SYMBOL_DEC_TO_INT => {
                let (Scalar::I64(lo), Scalar::I64(hi)) = (args[3], args[4]) else {
                    panic!("bad dec_to_int args: {args:?}");
                };
                self.dec_lo_hi = Some((lo, hi));
                Ok(Some(Scalar::I64(self.dec_int_raw)))
            }
            SYMBOL_DEC_INT => Ok(Some(Scalar::Ptr(0x9000))),
            SYMBOL_DEC_COMPARE => Ok(Some(Scalar::I32(self.dec_cmp_order))),
            SYMBOL_TRAP_CONVERSION_STATUS => {
                if let Scalar::I32(s) = args[1] {
                    self.status_traps.push(s);
                }
                Ok(None)
            }
            SYMBOL_TRAP => {
                if let (Scalar::Ptr(p), Scalar::I32(k)) = (args[1], args[2]) {
                    self.traps.push((read_text(mem, p), k));
                }
                Ok(None)
            }
            other => panic!("unexpected import {other}"),
        }
    }
}

fn build_conversion_fault_enum(
    types: &mut TypeTable,
    interner: &mut Interner,
) -> (
    MirType,
    Vec<(DefId, &'static str)>,
    Vec<(DefId, Vec<DefId>)>,
    Vec<(DefId, Vec<(radix_lexer::Symbol, radix_types::TypeId)>)>,
) {
    let str_id = types.primitive(Primitive::String);
    let enum_def = DefId(900);
    let failed_def = DefId(901);
    let oor_def = DefId(902);
    let from_sym = interner.intern("from");
    let to_sym = interner.intern("to");
    let enum_ty = MirType::semantic(types.intern(Type::Enum(enum_def)));
    (
        enum_ty,
        vec![
            (enum_def, "ConversioFault"),
            (failed_def, "ConversioFault.Failed"),
            (oor_def, "ConversioFault.OutOfRange"),
        ],
        vec![(enum_def, vec![failed_def, oor_def])],
        vec![
            (failed_def, vec![(from_sym, str_id), (to_sym, str_id)]),
            (oor_def, vec![(from_sym, str_id), (to_sym, str_id)]),
        ],
    )
}

#[test]
fn explicit_int_narrow_routes_to_error_channels_and_uncaught_exits_65() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let u8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8)));
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let val_ty = MirType::semantic(types.primitive(Primitive::Value));
    let (fault_ty, dnames, evars, sfields) = build_conversion_fault_enum(&mut types, &mut interner);

    let make_prog = |err_ty: Option<MirType>| MirProgram {
        functions: vec![mk_simple_fn(
            vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: i64_ty,
                mode: MirParamMode::Owned,
                span: span(),
            }],
            vec![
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
                    ty: u8_ty,
                    mutable: true,
                    span: span(),
                },
            ],
            vec![],
            vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![mk_convert_stmt(
                    MirPlace::local(MirLocalId(1)),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    i64_ty,
                    u8_ty,
                    vec![],
                    None,
                    None,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
                span: span(),
            }],
            u8_ty,
            err_ty,
        )],
    };

    // 1. Uncaught explicit int -> u8 traps ConversionFailed with status 6 (NOT StoreOverflow).
    let lir_uncaught = lower_and_decode(&types, &interner, make_prog(None), vec![], vec![], vec![]);
    let checked = validate(&lir_uncaught).expect("validate");
    let mut host = ConvHost::default();
    let out = run(
        &checked,
        FuncId(0),
        &[Scalar::Ptr(0), Scalar::I64(300)],
        &mut host,
    )
    .unwrap();
    assert_eq!(
        out,
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            site: 0
        }
    );
    assert_eq!(host.status_traps, vec![6]);

    // 2. textus error channel returns tag=1 (caller returns sentinel 100 via TryCall).
    let prog_txt = with_try_call_caller(
        make_prog(Some(str_ty)).functions.remove(0),
        vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
        u8_ty,
        str_ty,
        i64_ty,
        MirConstant::Int(0),
        MirConstant::Int(100),
    );
    let lir_txt = lower_and_decode(&types, &interner, prog_txt, vec![], vec![], vec![]);
    let checked_txt = validate(&lir_txt).expect("validate");
    let mut host = ConvHost::default();
    let out = run(
        &checked_txt,
        FuncId(1),
        &[Scalar::Ptr(0), Scalar::I64(300)],
        &mut host,
    )
    .unwrap();
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(100)]));

    // 3. Value error channel boxes text via SYMBOL_VALOR_TEXT.
    let prog_val = with_try_call_caller(
        make_prog(Some(val_ty)).functions.remove(0),
        vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
        u8_ty,
        val_ty,
        i64_ty,
        MirConstant::Int(0),
        MirConstant::Int(100),
    );
    let lir_val = lower_and_decode(&types, &interner, prog_val, vec![], vec![], vec![]);
    let checked_val = validate(&lir_val).expect("validate");
    let mut host = ConvHost::default();
    let out = run(
        &checked_val,
        FuncId(1),
        &[Scalar::Ptr(0), Scalar::I64(300)],
        &mut host,
    )
    .unwrap();
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(100)]));
    assert_eq!(host.boxed_texts, vec!["integer conversion out of range"]);

    // 4. ConversioFault enum error channel returns OutOfRange tag=1 with from/to labels.
    let prog_fault = with_try_call_caller(
        make_prog(Some(fault_ty)).functions.remove(0),
        vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
        u8_ty,
        fault_ty,
        i64_ty,
        MirConstant::Int(0),
        MirConstant::Int(100),
    );
    let lir_fault = lower_and_decode(&types, &interner, prog_fault, dnames, evars, sfields);
    let checked_fault = validate(&lir_fault).expect("validate");
    let mut host = ConvHost::default();
    let out = run(
        &checked_fault,
        FuncId(1),
        &[Scalar::Ptr(0), Scalar::I64(300)],
        &mut host,
    )
    .unwrap();
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(100)]));
    assert!(host.status_traps.is_empty());
}

#[test]
fn explicit_wide_narrow_does_not_fuse_into_store_overflow() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let s65_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(65),
    )));
    let prog = MirProgram {
        functions: vec![mk_simple_fn(
            vec![],
            vec![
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
                    ty: i64_ty,
                    mutable: true,
                    span: span(),
                },
            ],
            vec![MirTemp {
                id: MirTempId(0),
                ty: s65_ty,
                span: span(),
            }],
            vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(0)),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(i64::MAX),
                                )),
                                ty: i64_ty,
                                span: span(),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(0)),
                            value: MirValue {
                                id: MirValueId(1),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                                },
                                ty: s65_ty,
                                span: span(),
                            },
                        },
                        span: span(),
                    },
                    mk_convert_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Temp(MirTempId(0)),
                        s65_ty,
                        i64_ty,
                        vec![],
                        None,
                        None,
                    ),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
                span: span(),
            }],
            i64_ty,
            None,
        )],
    };
    let lir = lower_and_decode(&types, &interner, prog, vec![], vec![], vec![]);
    let checked = validate(&lir).expect("validate");
    let mut host = ConvHost::default();
    let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).unwrap();
    assert_eq!(
        out,
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            site: 0
        }
    );
    assert_eq!(host.status_traps, vec![6]);
}

#[test]
fn safe_float_to_int_and_int_to_float_recovery_and_error_channels() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f64_ty = MirType::semantic(types.primitive(Primitive::Float));
    let f32_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32)));
    let i32_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32)));
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let val_ty = MirType::semantic(types.primitive(Primitive::Value));
    let trunc_sym = interner.intern("trunc");
    let floor_sym = interner.intern("floor");

    // 1. f64 -> i32 via trunc | 0 (typed i32 fallback local so MIR validation passes)
    let f2i_rec = MirProgram {
        functions: vec![mk_simple_fn(
            vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: f64_ty,
                    mode: MirParamMode::Owned,
                    span: span(),
                },
                MirParam {
                    local: MirLocalId(2),
                    name: None,
                    ty: i32_ty,
                    mode: MirParamMode::Owned,
                    span: span(),
                },
            ],
            vec![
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
                    ty: i32_ty,
                    mutable: true,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: None,
                    ty: i32_ty,
                    mutable: false,
                    span: span(),
                },
            ],
            vec![],
            vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![mk_convert_stmt(
                    MirPlace::local(MirLocalId(1)),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    f64_ty,
                    i32_ty,
                    vec![trunc_sym],
                    Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                    None,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
                span: span(),
            }],
            i32_ty,
            None,
        )],
    };
    let lir = lower_and_decode(&types, &interner, f2i_rec, vec![], vec![], vec![]);
    let checked = validate(&lir).unwrap();
    let mut host = ConvHost::default();
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::F64(42.9), Scalar::I32(0)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I32(42)])
    );
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::F64(1e30), Scalar::I32(0)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I32(0)])
    );
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::F64(f64::NAN), Scalar::I32(0)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I32(0)])
    );

    // 2. i64 -> f32 | 9.0 actually emits SIntToFloat (not raw bit passthrough!)
    let i2f_rec = MirProgram {
        functions: vec![mk_simple_fn(
            vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: i64_ty,
                    mode: MirParamMode::Owned,
                    span: span(),
                },
                MirParam {
                    local: MirLocalId(2),
                    name: None,
                    ty: f32_ty,
                    mode: MirParamMode::Owned,
                    span: span(),
                },
            ],
            vec![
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
                    ty: f32_ty,
                    mutable: true,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: None,
                    ty: f32_ty,
                    mutable: false,
                    span: span(),
                },
            ],
            vec![],
            vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![mk_convert_stmt(
                    MirPlace::local(MirLocalId(1)),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    i64_ty,
                    f32_ty,
                    vec![],
                    Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                    None,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
                span: span(),
            }],
            f32_ty,
            None,
        )],
    };
    let lir = lower_and_decode(&types, &interner, i2f_rec, vec![], vec![], vec![]);
    let checked = validate(&lir).unwrap();
    let mut host = ConvHost::default();
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I64(7), Scalar::F32(9.0)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::F32(7.0)])
    );

    // 3. f64 -> i64 via floor inside failable Value channel catches 1e30 & NaN.
    let f2i_err = with_try_call_caller(
        mk_simple_fn(
            vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: f64_ty,
                mode: MirParamMode::Owned,
                span: span(),
            }],
            vec![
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
                    ty: i64_ty,
                    mutable: true,
                    span: span(),
                },
            ],
            vec![],
            vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![mk_convert_stmt(
                    MirPlace::local(MirLocalId(1)),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    f64_ty,
                    i64_ty,
                    vec![floor_sym],
                    None,
                    None,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
                span: span(),
            }],
            i64_ty,
            Some(val_ty),
        ),
        vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
        i64_ty,
        val_ty,
        i64_ty,
        MirConstant::Int(0),
        MirConstant::Int(100),
    );
    let lir = lower_and_decode(&types, &interner, f2i_err, vec![], vec![], vec![]);
    let checked = validate(&lir).unwrap();
    let mut host = ConvHost::default();
    let out = run(
        &checked,
        FuncId(1),
        &[Scalar::Ptr(0), Scalar::F64(1e30)],
        &mut host,
    )
    .unwrap();
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(100)]));
    assert_eq!(
        host.boxed_texts,
        vec!["float to integer conversion out of range"]
    );
    host.boxed_texts.clear();
    let out = run(
        &checked,
        FuncId(1),
        &[Scalar::Ptr(0), Scalar::F64(f64::NAN)],
        &mut host,
    )
    .unwrap();
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(100)]));
    assert_eq!(
        host.boxed_texts,
        vec!["float to integer conversion out of range"]
    );
}

#[test]
fn text_radix_hints_and_via_code_and_text_error_channel() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let ascii_ty = MirType::semantic(types.primitive(Primitive::Ascii));
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let u32_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U32)));
    let val_ty = MirType::semantic(types.primitive(Primitive::Value));
    let hex_sym = interner.intern("hex");
    let bin_sym = interner.intern("bin");
    let oct_sym = interner.intern("oct");
    let code_sym = interner.intern("code");
    let ff_sym = interner.intern("ff");
    let a_sym = interner.intern("A");

    for (hint, expected_radix) in [(hex_sym, 16), (bin_sym, 2), (oct_sym, 8)] {
        let prog = with_try_call_caller(
            mk_simple_fn(
                vec![],
                vec![MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: i64_ty,
                    mutable: true,
                    span: span(),
                }],
                vec![],
                vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![mk_convert_stmt(
                        MirPlace::local(MirLocalId(0)),
                        MirOperand::Constant(MirConstant::String(ff_sym)),
                        str_ty,
                        i64_ty,
                        vec![hint],
                        None,
                        None,
                    )],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(0),
                        )))),
                        span: span(),
                    },
                    span: span(),
                }],
                i64_ty,
                Some(val_ty),
            ),
            vec![],
            i64_ty,
            val_ty,
            i64_ty,
            MirConstant::Int(0),
            MirConstant::Int(100),
        );
        let lir = lower_and_decode(&types, &interner, prog, vec![], vec![], vec![]);
        let checked = validate(&lir).unwrap();
        let mut host = ConvHost {
            parse_ok: 1,
            parse_val: 255,
            ..Default::default()
        };
        let out = run(&checked, FuncId(1), &[Scalar::Ptr(0)], &mut host).unwrap();
        assert_eq!(out, Outcome::Returned(vec![Scalar::I64(0)]));
        assert_eq!(host.last_radix, Some(expected_radix));

        // Parse failure routes to Value error channel instead of trapping.
        let mut fail_host = ConvHost {
            parse_ok: 0,
            parse_status: 1,
            ..Default::default()
        };
        let fail_out = run(&checked, FuncId(1), &[Scalar::Ptr(0)], &mut fail_host).unwrap();
        assert_eq!(fail_out, Outcome::Returned(vec![Scalar::I64(100)]));
        assert_eq!(
            fail_host.boxed_texts,
            vec!["text to integer conversion failed"]
        );
    }

    // `ascii ↦ u32 via code` converts via text_from_ascii + char_code.
    let code_prog = MirProgram {
        functions: vec![mk_simple_fn(
            vec![],
            vec![MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: u32_ty,
                mutable: true,
                span: span(),
            }],
            vec![],
            vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![mk_convert_stmt(
                    MirPlace::local(MirLocalId(0)),
                    MirOperand::Constant(MirConstant::Ascii(a_sym)),
                    ascii_ty,
                    u32_ty,
                    vec![code_sym],
                    None,
                    None,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    )))),
                    span: span(),
                },
                span: span(),
            }],
            u32_ty,
            None,
        )],
    };
    let lir = lower_and_decode(&types, &interner, code_prog, vec![], vec![], vec![]);
    let checked = validate(&lir).unwrap();
    let mut host = ConvHost {
        char_code_val: 65,
        ..Default::default()
    };
    assert_eq!(
        run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).unwrap(),
        Outcome::Returned(vec![Scalar::I32(65)])
    );
    assert!(host.saw_text_from_ascii);
}

#[test]
fn d64_wrapping_saturating_and_explicit_overflow_status_4() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let d64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::D64)));
    let wrap_u8_ty = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::U8)));
    let sat_u8_ty = MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::U8)));

    // 1. Explicit d64 -> d64 overflow mirrors CLIF `convert.rs::convert_dec_store`
    // (ConversionFailed with status 2: `text to integer conversion out of range`, not StoreOverflow).
    let d64_prog = MirProgram {
        functions: vec![mk_simple_fn(
            vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: d64_ty,
                mode: MirParamMode::Owned,
                span: span(),
            }],
            vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: d64_ty,
                    mutable: false,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: d64_ty,
                    mutable: true,
                    span: span(),
                },
            ],
            vec![],
            vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![mk_convert_stmt(
                    MirPlace::local(MirLocalId(1)),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    d64_ty,
                    d64_ty,
                    vec![],
                    None,
                    None,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
                span: span(),
            }],
            d64_ty,
            None,
        )],
    };
    let lir = lower_and_decode(&types, &interner, d64_prog, vec![], vec![], vec![]);
    let checked = validate(&lir).unwrap();
    let mut host = ConvHost {
        dec_store_null: true,
        ..Default::default()
    };
    let out = run(
        &checked,
        FuncId(0),
        &[Scalar::Ptr(0), Scalar::Ptr(0x2000)],
        &mut host,
    )
    .unwrap();
    assert_eq!(
        out,
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            site: 0
        }
    );
    assert_eq!(host.status_traps, vec![2]);

    // 2. d64 -> wrapping<u8> passes (i64::MIN, i64::MAX) and wraps 257 -> 1.
    let wrap_prog = MirProgram {
        functions: vec![mk_simple_fn(
            vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: d64_ty,
                mode: MirParamMode::Owned,
                span: span(),
            }],
            vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: d64_ty,
                    mutable: false,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: wrap_u8_ty,
                    mutable: true,
                    span: span(),
                },
            ],
            vec![],
            vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![mk_convert_stmt(
                    MirPlace::local(MirLocalId(1)),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    d64_ty,
                    wrap_u8_ty,
                    vec![],
                    None,
                    None,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
                span: span(),
            }],
            wrap_u8_ty,
            None,
        )],
    };
    let lir = lower_and_decode(&types, &interner, wrap_prog, vec![], vec![], vec![]);
    let checked = validate(&lir).unwrap();
    let mut host = ConvHost {
        dec_int_raw: 257,
        dec_status: 0,
        ..Default::default()
    };
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::Ptr(0x2000)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I8(1)])
    );
    assert_eq!(host.dec_lo_hi, Some((i64::MIN, i64::MAX)));

    // 3. d64 -> saturating<u8> clamps status-4 via dec_compare (300 -> 255, -5 -> 0).
    let sat_prog = MirProgram {
        functions: vec![mk_simple_fn(
            vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: d64_ty,
                mode: MirParamMode::Owned,
                span: span(),
            }],
            vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: d64_ty,
                    mutable: false,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: sat_u8_ty,
                    mutable: true,
                    span: span(),
                },
            ],
            vec![],
            vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![mk_convert_stmt(
                    MirPlace::local(MirLocalId(1)),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    d64_ty,
                    sat_u8_ty,
                    vec![],
                    None,
                    None,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
                span: span(),
            }],
            sat_u8_ty,
            None,
        )],
    };
    let lir = lower_and_decode(&types, &interner, sat_prog, vec![], vec![], vec![]);
    let checked = validate(&lir).unwrap();
    let mut hi_host = ConvHost {
        dec_status: 4,
        dec_cmp_order: 1,
        ..Default::default()
    };
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::Ptr(0x2000)],
            &mut hi_host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I8(-1)])
    );
    let mut lo_host = ConvHost {
        dec_status: 4,
        dec_cmp_order: -1,
        ..Default::default()
    };
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::Ptr(0x2000)],
            &mut lo_host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I8(0)])
    );
}

#[test]
fn same_width_bits_int_and_float_bitcast_roundtrip() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i16_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I16)));
    let b16_ty = MirType::semantic(types.intern(Type::Bits(BitsWidth::B16)));
    let f32_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32)));
    let b32_ty = MirType::semantic(types.intern(Type::Bits(BitsWidth::B32)));
    let f64_ty = MirType::semantic(types.primitive(Primitive::Float));
    let b64_ty = MirType::semantic(types.intern(Type::Bits(BitsWidth::B64)));

    let mk_roundtrip = |a: MirType, b: MirType| MirProgram {
        functions: vec![mk_simple_fn(
            vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: a,
                mode: MirParamMode::Owned,
                span: span(),
            }],
            vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: a,
                    mutable: false,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: b,
                    mutable: true,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: None,
                    ty: a,
                    mutable: true,
                    span: span(),
                },
            ],
            vec![],
            vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    mk_convert_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        a,
                        b,
                        vec![],
                        None,
                        None,
                    ),
                    mk_convert_stmt(
                        MirPlace::local(MirLocalId(2)),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        b,
                        a,
                        vec![],
                        None,
                        None,
                    ),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(2),
                    )))),
                    span: span(),
                },
                span: span(),
            }],
            a,
            None,
        )],
    };

    let mut host = ConvHost::default();
    let lir16 = lower_and_decode(
        &types,
        &interner,
        mk_roundtrip(i16_ty, b16_ty),
        vec![],
        vec![],
        vec![],
    );
    let rt16 = validate(&lir16).unwrap();
    assert_eq!(
        run(
            &rt16,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I16(-42)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I16(-42)])
    );

    let lir32 = lower_and_decode(
        &types,
        &interner,
        mk_roundtrip(f32_ty, b32_ty),
        vec![],
        vec![],
        vec![],
    );
    let rt32 = validate(&lir32).unwrap();
    assert_eq!(
        run(
            &rt32,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::F32(-1.5)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::F32(-1.5)])
    );

    let lir64 = lower_and_decode(
        &types,
        &interner,
        mk_roundtrip(f64_ty, b64_ty),
        vec![],
        vec![],
        vec![],
    );
    let rt64 = validate(&lir64).unwrap();
    assert_eq!(
        run(
            &rt64,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::F64(-3.25)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::F64(-3.25)])
    );
}

#[test]
fn ranged_int_explicit_narrow_from_narrow_src_does_not_truncate_bounds() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8)));
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let ranged_ty = MirType::semantic(types.intern(Type::RangedInt {
        policy: radix_types::IntPolicy::Trapping,
        width: NumericWidth::I64,
        lo: 0,
        hi: 1000,
    }));

    let callee = mk_simple_fn(
        vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: i8_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: i8_ty,
                mutable: false,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: ranged_ty,
                mutable: true,
                span: span(),
            },
        ],
        vec![],
        vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![mk_convert_stmt(
                MirPlace::local(MirLocalId(1)),
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                i8_ty,
                ranged_ty,
                vec![],
                None,
                None,
            )],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: span(),
            },
            span: span(),
        }],
        ranged_ty,
        Some(str_ty),
    );
    let prog = with_try_call_caller(
        callee,
        vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
        ranged_ty,
        str_ty,
        i64_ty,
        MirConstant::Int(50),
        MirConstant::Int(100),
    );
    let lir = lower_and_decode(&types, &interner, prog, vec![], vec![], vec![]);
    let checked = validate(&lir).unwrap();
    let mut host = ConvHost::default();
    assert_eq!(
        run(
            &checked,
            FuncId(1),
            &[Scalar::Ptr(0), Scalar::I8(50)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I64(50)])
    );
    assert_eq!(
        run(
            &checked,
            FuncId(1),
            &[Scalar::Ptr(0), Scalar::I8(-1)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I64(100)])
    );
}

#[test]
fn float_to_ranged_int_with_recovery_checks_bounds() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let f64_ty = MirType::semantic(types.primitive(Primitive::Float));
    let ranged_ty = MirType::semantic(types.intern(Type::RangedInt {
        policy: radix_types::IntPolicy::Trapping,
        width: NumericWidth::I64,
        lo: 0,
        hi: 100,
    }));

    let prog = MirProgram {
        functions: vec![mk_simple_fn(
            vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: f64_ty,
                    mode: MirParamMode::Owned,
                    span: span(),
                },
                MirParam {
                    local: MirLocalId(2),
                    name: None,
                    ty: ranged_ty,
                    mode: MirParamMode::Owned,
                    span: span(),
                },
            ],
            vec![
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
                    ty: ranged_ty,
                    mutable: true,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: None,
                    ty: ranged_ty,
                    mutable: false,
                    span: span(),
                },
            ],
            vec![],
            vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![mk_convert_stmt(
                    MirPlace::local(MirLocalId(1)),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    f64_ty,
                    ranged_ty,
                    vec![],
                    Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                    None,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
                span: span(),
            }],
            ranged_ty,
            None,
        )],
    };
    let lir = lower_and_decode(&types, &interner, prog, vec![], vec![], vec![]);
    let checked = validate(&lir).unwrap();
    let mut host = ConvHost::default();
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::F64(200.0), Scalar::I64(7)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I64(7)])
    );
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::F64(42.0), Scalar::I64(7)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I64(42)])
    );
}

#[test]
fn option_none_to_int_reports_optional_numeric_conversion_failed() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_id = types.primitive(Primitive::Int);
    let i64_ty = MirType::semantic(i64_id);
    let opt_i64_ty = MirType::semantic(types.intern(Type::Option(i64_id)));
    let val_ty = MirType::semantic(types.primitive(Primitive::Value));

    let callee = mk_simple_fn(
        vec![],
        vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: opt_i64_ty,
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
        vec![],
        vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Nil)),
                            ty: opt_i64_ty,
                            span: span(),
                        },
                    },
                    span: span(),
                },
                mk_convert_stmt(
                    MirPlace::local(MirLocalId(1)),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    opt_i64_ty,
                    i64_ty,
                    vec![],
                    None,
                    None,
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: span(),
            },
            span: span(),
        }],
        i64_ty,
        Some(val_ty),
    );
    let prog = with_try_call_caller(
        callee,
        vec![],
        i64_ty,
        val_ty,
        i64_ty,
        MirConstant::Int(0),
        MirConstant::Int(100),
    );
    let lir = lower_and_decode(&types, &interner, prog, vec![], vec![], vec![]);
    let checked = validate(&lir).unwrap();
    let mut host = ConvHost::default();
    assert_eq!(
        run(&checked, FuncId(1), &[Scalar::Ptr(0)], &mut host).unwrap(),
        Outcome::Returned(vec![Scalar::I64(100)])
    );
    assert_eq!(host.boxed_texts, vec!["optional numeric conversion failed"]);
}

#[test]
fn via_code_rejects_empty_and_multi_scalar_text() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let val_ty = MirType::semantic(types.primitive(Primitive::Value));
    let code_sym = interner.intern("code");
    let empty_sym = interner.intern("");
    let ab_sym = interner.intern("ab");
    let a_sym = interner.intern("A");

    let mk_rec = |txt_sym| MirProgram {
        functions: vec![mk_simple_fn(
            vec![],
            vec![MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: i64_ty,
                mutable: true,
                span: span(),
            }],
            vec![],
            vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![mk_convert_stmt(
                    MirPlace::local(MirLocalId(0)),
                    MirOperand::Constant(MirConstant::String(txt_sym)),
                    str_ty,
                    i64_ty,
                    vec![code_sym],
                    Some(MirOperand::Constant(MirConstant::Int(99))),
                    None,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    )))),
                    span: span(),
                },
                span: span(),
            }],
            i64_ty,
            None,
        )],
    };

    for (sym, expected) in [(empty_sym, 99), (ab_sym, 99), (a_sym, 65)] {
        let lir = lower_and_decode(&types, &interner, mk_rec(sym), vec![], vec![], vec![]);
        let checked = validate(&lir).unwrap();
        let mut host = ConvHost {
            char_code_val: 65,
            ..Default::default()
        };
        assert_eq!(
            run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).unwrap(),
            Outcome::Returned(vec![Scalar::I64(expected)])
        );
    }

    // Without recovery, empty text routes through the Value error channel with Failed(character -> numerus).
    let callee = mk_simple_fn(
        vec![],
        vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: i64_ty,
            mutable: true,
            span: span(),
        }],
        vec![],
        vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![mk_convert_stmt(
                MirPlace::local(MirLocalId(0)),
                MirOperand::Constant(MirConstant::String(empty_sym)),
                str_ty,
                i64_ty,
                vec![code_sym],
                None,
                None,
            )],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span: span(),
            },
            span: span(),
        }],
        i64_ty,
        Some(val_ty),
    );
    let err_prog = with_try_call_caller(
        callee,
        vec![],
        i64_ty,
        val_ty,
        i64_ty,
        MirConstant::Int(0),
        MirConstant::Int(100),
    );
    let lir = lower_and_decode(&types, &interner, err_prog, vec![], vec![], vec![]);
    let checked = validate(&lir).unwrap();
    let mut host = ConvHost {
        char_code_val: 0,
        ..Default::default()
    };
    assert_eq!(
        run(&checked, FuncId(1), &[Scalar::Ptr(0)], &mut host).unwrap(),
        Outcome::Returned(vec![Scalar::I64(100)])
    );
    assert_eq!(
        host.boxed_texts,
        vec!["character to integer conversion failed"]
    );
}

#[test]
fn float_to_u128_and_signed55_check_bounds_before_conversion_and_canonicalization() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let f64_ty = MirType::semantic(types.primitive(Primitive::Float));
    let u128_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(128),
    )));
    let s55_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(55),
    )));

    let mk_f2i = |dst_ty: MirType| MirProgram {
        functions: vec![mk_simple_fn(
            vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: f64_ty,
                    mode: MirParamMode::Owned,
                    span: span(),
                },
                MirParam {
                    local: MirLocalId(2),
                    name: None,
                    ty: dst_ty,
                    mode: MirParamMode::Owned,
                    span: span(),
                },
            ],
            vec![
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
                    ty: dst_ty,
                    mutable: true,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: None,
                    ty: dst_ty,
                    mutable: false,
                    span: span(),
                },
            ],
            vec![],
            vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![mk_convert_stmt(
                    MirPlace::local(MirLocalId(1)),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    f64_ty,
                    dst_ty,
                    vec![],
                    Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                    None,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
                span: span(),
            }],
            dst_ty,
            None,
        )],
    };

    // 1. f64 -> u128 guards NaN, -1.0, and 1e40 without trapping.
    let lir_u128 = lower_and_decode(&types, &interner, mk_f2i(u128_ty), vec![], vec![], vec![]);
    let checked_u128 = validate(&lir_u128).unwrap();
    let mut host = ConvHost::default();
    for bad in [f64::NAN, -1.0, 1e40] {
        assert_eq!(
            run(
                &checked_u128,
                FuncId(0),
                &[Scalar::Ptr(0), Scalar::F64(bad), Scalar::I128(7)],
                &mut host
            )
            .unwrap(),
            Outcome::Returned(vec![Scalar::I128(7)])
        );
    }
    assert_eq!(
        run(
            &checked_u128,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::F64(42.0), Scalar::I128(7)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I128(42)])
    );

    // 2. f64 -> signed[55] checks [-2^54, 2^54 - 1] BEFORE canonicalizing!
    let lir_s55 = lower_and_decode(&types, &interner, mk_f2i(s55_ty), vec![], vec![], vec![]);
    let checked_s55 = validate(&lir_s55).unwrap();
    assert_eq!(
        run(
            &checked_s55,
            FuncId(0),
            &[
                Scalar::Ptr(0),
                Scalar::F64(18_014_398_509_481_984.0), // 2^54 (one above max!)
                Scalar::I64(7),
            ],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I64(7)])
    );
    assert_eq!(
        run(
            &checked_s55,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::F64(123.0), Scalar::I64(7)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I64(123)])
    );
}

#[test]
fn float_to_trapping_ranged_int_without_recovery_routes_to_error_channel() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let f64_ty = MirType::semantic(types.primitive(Primitive::Float));
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let val_ty = MirType::semantic(types.primitive(Primitive::Value));
    let ranged_ty = MirType::semantic(types.intern(Type::RangedInt {
        policy: radix_types::IntPolicy::Trapping,
        width: NumericWidth::I64,
        lo: 0,
        hi: 100,
    }));

    let callee = mk_simple_fn(
        vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: f64_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        vec![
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
                ty: ranged_ty,
                mutable: true,
                span: span(),
            },
        ],
        vec![],
        vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![mk_convert_stmt(
                MirPlace::local(MirLocalId(1)),
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                f64_ty,
                ranged_ty,
                vec![],
                None,
                None,
            )],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: span(),
            },
            span: span(),
        }],
        ranged_ty,
        Some(val_ty),
    );
    let prog = with_try_call_caller(
        callee,
        vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
        ranged_ty,
        val_ty,
        i64_ty,
        MirConstant::Int(0),
        MirConstant::Int(100),
    );
    let lir = lower_and_decode(&types, &interner, prog, vec![], vec![], vec![]);
    let checked = validate(&lir).unwrap();

    for bad in [200.0, f64::NAN] {
        let mut host = ConvHost::default();
        assert_eq!(
            run(
                &checked,
                FuncId(1),
                &[Scalar::Ptr(0), Scalar::F64(bad)],
                &mut host
            )
            .unwrap(),
            Outcome::Returned(vec![Scalar::I64(100)])
        );
        assert_eq!(
            host.boxed_texts,
            vec!["float to integer conversion out of range"]
        );
    }

    let mut host = ConvHost::default();
    assert_eq!(
        run(
            &checked,
            FuncId(1),
            &[Scalar::Ptr(0), Scalar::F64(42.0)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I64(0)])
    );
    assert!(host.boxed_texts.is_empty());
}

#[test]
fn float_to_trapping_int_avoids_math_f64_and_matches_exact_rounding_boundaries() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f64_ty = MirType::semantic(types.primitive(Primitive::Float));
    let f32_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32)));
    let i8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8)));
    let u8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8)));
    let i32_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32)));
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let u64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let u128_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(128),
    )));
    let s2_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(2),
    )));
    let s55_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(55),
    )));
    let u53_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(53),
    )));
    let val_ty = MirType::semantic(types.primitive(Primitive::Value));

    let trunc = interner.intern("trunc");
    let floor = interner.intern("floor");
    let ceil = interner.intern("ceil");
    let half_even = interner.intern("half_even");

    let build_recovery = |src_ty: MirType, dst_ty: MirType, mode_sym: radix_lexer::Symbol| {
        let prog = MirProgram {
            functions: vec![mk_simple_fn(
                vec![
                    MirParam {
                        local: MirLocalId(0),
                        name: None,
                        ty: src_ty,
                        mode: MirParamMode::Owned,
                        span: span(),
                    },
                    MirParam {
                        local: MirLocalId(2),
                        name: None,
                        ty: dst_ty,
                        mode: MirParamMode::Owned,
                        span: span(),
                    },
                ],
                vec![
                    MirLocal {
                        id: MirLocalId(0),
                        name: None,
                        ty: src_ty,
                        mutable: false,
                        span: span(),
                    },
                    MirLocal {
                        id: MirLocalId(1),
                        name: None,
                        ty: dst_ty,
                        mutable: true,
                        span: span(),
                    },
                    MirLocal {
                        id: MirLocalId(2),
                        name: None,
                        ty: dst_ty,
                        mutable: false,
                        span: span(),
                    },
                ],
                vec![],
                vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![mk_convert_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        src_ty,
                        dst_ty,
                        vec![mode_sym],
                        Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                        None,
                    )],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(1),
                        )))),
                        span: span(),
                    },
                    span: span(),
                }],
                dst_ty,
                None,
            )],
        };
        let lir = lower_and_decode(&types, &interner, prog, vec![], vec![], vec![]);
        assert!(
            !lir.imports.iter().any(|imp| imp.name == SYMBOL_MATH_F64),
            "float-to-int lowering must not import {SYMBOL_MATH_F64}: {:?}",
            lir.imports
        );
        lir
    };

    let run_f64 = |checked: &radix_lir::validate::ValidatedLir<'_>, x: f64, fb: Scalar| -> Scalar {
        let mut host = ConvHost::default();
        match run(
            checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::F64(x), fb],
            &mut host,
        )
        .unwrap()
        {
            Outcome::Returned(vals) => vals[0],
            other => panic!("unexpected outcome for {x}: {other:?}"),
        }
    };

    // Error-channel (no recovery) path must also omit math_f64.
    let err_prog = with_try_call_caller(
        mk_simple_fn(
            vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: f64_ty,
                mode: MirParamMode::Owned,
                span: span(),
            }],
            vec![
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
                    ty: i32_ty,
                    mutable: true,
                    span: span(),
                },
            ],
            vec![],
            vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![mk_convert_stmt(
                    MirPlace::local(MirLocalId(1)),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    f64_ty,
                    i32_ty,
                    vec![half_even],
                    None,
                    None,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: span(),
                },
                span: span(),
            }],
            i32_ty,
            Some(val_ty),
        ),
        vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
        i32_ty,
        val_ty,
        i64_ty,
        MirConstant::Int(0),
        MirConstant::Int(100),
    );
    let err_lir = lower_and_decode(&types, &interner, err_prog, vec![], vec![], vec![]);
    assert!(
        !err_lir
            .imports
            .iter()
            .any(|imp| imp.name == SYMBOL_MATH_F64),
        "error-channel float-to-int lowering must not import {SYMBOL_MATH_F64}"
    );
    let err_checked = validate(&err_lir).unwrap();
    let mut host = ConvHost::default();
    assert_eq!(
        run(
            &err_checked,
            FuncId(1),
            &[Scalar::Ptr(0), Scalar::F64(2147483647.5)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I64(100)])
    );

    // i32 exact boundaries for all 4 rounding modes.
    let fb32 = Scalar::I32(99);
    for (mode_sym, cases) in [
        (
            half_even,
            vec![
                (-2147483648.5_f64, Scalar::I32(i32::MIN)),
                ((-2147483648.5_f64).next_down(), fb32),
                ((2147483647.5_f64).next_down(), Scalar::I32(i32::MAX)),
                (2147483647.5_f64, fb32),
                (-0.0, Scalar::I32(0)),
                (f64::NAN, fb32),
                (f64::INFINITY, fb32),
                (f64::NEG_INFINITY, fb32),
            ],
        ),
        (
            floor,
            vec![
                (-2147483648.0_f64, Scalar::I32(i32::MIN)),
                ((-2147483648.0_f64).next_down(), fb32),
                ((2147483648.0_f64).next_down(), Scalar::I32(i32::MAX)),
                (2147483648.0_f64, fb32),
            ],
        ),
        (
            ceil,
            vec![
                ((-2147483649.0_f64).next_up(), Scalar::I32(i32::MIN)),
                (-2147483649.0_f64, fb32),
                (2147483647.0_f64, Scalar::I32(i32::MAX)),
                ((2147483647.0_f64).next_up(), fb32),
            ],
        ),
        (
            trunc,
            vec![
                ((-2147483649.0_f64).next_up(), Scalar::I32(i32::MIN)),
                (-2147483649.0_f64, fb32),
                ((2147483648.0_f64).next_down(), Scalar::I32(i32::MAX)),
                (2147483648.0_f64, fb32),
            ],
        ),
    ] {
        let lir = build_recovery(f64_ty, i32_ty, mode_sym);
        let checked = validate(&lir).unwrap();
        for (x, expected) in cases {
            assert_eq!(run_f64(&checked, x, fb32), expected, "i32 input={x}");
        }
    }

    // f32 -> i32 via half_even also avoids math_f64.
    let f32_lir = build_recovery(f32_ty, i32_ty, half_even);
    let f32_checked = validate(&f32_lir).unwrap();
    let mut host = ConvHost::default();
    assert_eq!(
        run(
            &f32_checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::F32(2.5), fb32],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I32(2)])
    );
    assert_eq!(
        run(
            &f32_checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::F32(3.5), fb32],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I32(4)])
    );

    let check_f64_cases =
        |dst_ty: MirType, mode_sym: radix_lexer::Symbol, fb: Scalar, cases: &[(f64, Scalar)]| {
            let lir = build_recovery(f64_ty, dst_ty, mode_sym);
            let checked = validate(&lir).unwrap();
            for &(x, expected) in cases {
                assert_eq!(run_f64(&checked, x, fb), expected, "input={x}");
            }
        };

    // i8 boundaries.
    let fb8 = Scalar::I8(77);
    check_f64_cases(
        i8_ty,
        half_even,
        fb8,
        &[
            (-128.5, Scalar::I8(i8::MIN)),
            ((-128.5_f64).next_down(), fb8),
            ((127.5_f64).next_down(), Scalar::I8(i8::MAX)),
            (127.5, fb8),
        ],
    );

    // u8 boundaries (note: -0.5 rounds to -0.0 which is in range as 0).
    let fbu8 = Scalar::I8(77);
    check_f64_cases(
        u8_ty,
        half_even,
        fbu8,
        &[
            (-0.5, Scalar::I8(0)),
            ((-0.5_f64).next_down(), fbu8),
            ((255.5_f64).next_down(), Scalar::I8(-1)),
            (255.5, fbu8),
            (-0.0, Scalar::I8(0)),
        ],
    );
    check_f64_cases(
        u8_ty,
        trunc,
        fbu8,
        &[
            (-0.999999, Scalar::I8(0)),
            (-1.0, fbu8),
            (255.999999, Scalar::I8(-1)),
            (256.0, fbu8),
        ],
    );
    check_f64_cases(
        u8_ty,
        floor,
        fbu8,
        &[(0.0, Scalar::I8(0)), ((-0.0_f64).next_down(), fbu8)],
    );
    check_f64_cases(
        u8_ty,
        ceil,
        fbu8,
        &[
            (-0.999999, Scalar::I8(0)),
            (-1.0, fbu8),
            (255.0, Scalar::I8(-1)),
            ((255.0_f64).next_up(), fbu8),
        ],
    );

    // Odd-lo / even-hi HalfEven parity branches and signed[2] [-2, 1].
    assert_eq!(
        super::lower_bound_for_int(-1, radix_lir::RoundingMode::HalfEven),
        (CmpOp::FGt, -1.5)
    );
    assert_eq!(
        super::upper_bound_for_int(0, radix_lir::RoundingMode::HalfEven),
        (CmpOp::FLe, 0.5)
    );
    check_f64_cases(
        s2_ty,
        half_even,
        Scalar::I8(0),
        &[
            (-2.5, Scalar::I8(-2)),
            ((-2.5_f64).next_down(), Scalar::I8(0)),
            ((1.5_f64).next_down(), Scalar::I8(1)),
            (1.5, Scalar::I8(0)),
        ],
    );

    // i64 boundaries (-2^63 inclusive, 2^63 exclusive).
    let fb64 = Scalar::I64(55);
    let min_i64 = i64::MIN as f64;
    let max_i64_excl = 9_223_372_036_854_775_808.0_f64;
    check_f64_cases(
        i64_ty,
        half_even,
        fb64,
        &[
            (min_i64, Scalar::I64(i64::MIN)),
            (min_i64.next_down(), fb64),
            (
                max_i64_excl.next_down(),
                Scalar::I64(max_i64_excl.next_down() as i64),
            ),
            (max_i64_excl, fb64),
        ],
    );

    // u64 boundaries (exact lo=0 pre-image, 2^64 exclusive).
    let max_u64_excl = 18_446_744_073_709_551_616.0_f64;
    check_f64_cases(
        u64_ty,
        half_even,
        fb64,
        &[
            (-0.5, Scalar::I64(0)),
            ((-0.5_f64).next_down(), fb64),
            (max_u64_excl, fb64),
            (
                max_u64_excl.next_down(),
                Scalar::I64((max_u64_excl.next_down() as u64).cast_signed()),
            ),
        ],
    );
    check_f64_cases(
        u64_ty,
        trunc,
        fb64,
        &[(-0.999999, Scalar::I64(0)), (-1.0, fb64)],
    );

    // u128 boundaries (exact lo=0 pre-image, 2^128 exclusive).
    let fb128 = Scalar::I128(55);
    let max_u128_excl = 340_282_366_920_938_463_463_374_607_431_768_211_456.0_f64;
    check_f64_cases(
        u128_ty,
        half_even,
        fb128,
        &[
            (-0.5, Scalar::I128(0)),
            ((-0.5_f64).next_down(), fb128),
            (max_u128_excl, fb128),
            (
                max_u128_excl.next_down(),
                Scalar::I128((max_u128_excl.next_down() as u128).cast_signed()),
            ),
        ],
    );

    // Non-exact widths > 52: signed[55] and unsigned[53].
    let max_s55_excl = 18_014_398_509_481_984.0_f64; // 2^54 (ulp below is 2.0)
    check_f64_cases(
        s55_ty,
        half_even,
        fb64,
        &[
            (max_s55_excl, fb64),
            (
                max_s55_excl.next_down(),
                Scalar::I64(max_s55_excl.next_down() as i64),
            ),
        ],
    );
    check_f64_cases(
        u53_ty,
        half_even,
        fb64,
        &[
            (-0.5, Scalar::I64(0)),
            ((-0.5_f64).next_down(), fb64),
            (9_007_199_254_740_992.0, fb64),
            (9_007_199_254_740_991.0, Scalar::I64(9_007_199_254_740_991)),
        ],
    );
}
