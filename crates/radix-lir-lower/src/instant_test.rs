//! Decoded-LIR oracle tests for `Primitive::Instant` / `Type::SizedInstant`
//! (`HandleKind::Instant`) and `Type::WitnessRangedInt`.

use crate::layout::{HandleKind, ValueRepr, classify_repr, repr_abi_value_kind};
use crate::lifecycle::promote_kind_for_repr;
use crate::{ScalarPolicy, lower_program, sexp, validate};
use radix_abi::{
    PROMOTE_KIND_INSTANS, SYMBOL_ARENA_DETACH, SYMBOL_ARENA_ENTER, SYMBOL_ARENA_PROMOTE,
    SYMBOL_ARENA_RELEASE, SYMBOL_INSTANS_BOX, SYMBOL_INSTANS_COMPARE, SYMBOL_INSTANS_DISPLAY,
    SYMBOL_INSTANS_EPOCH, SYMBOL_INSTANS_FROM_EPOCH, SYMBOL_INSTANS_FROM_TEXT,
    SYMBOL_INSTANS_FROM_VALOR, SYMBOL_INSTANS_GET_TEXT, SYMBOL_INSTANS_RETAG, SYMBOL_TEXT_FIND,
    SYMBOL_TEXT_SLICE, SYMBOL_TRAP, SYMBOL_TRAP_STORE, SYMBOL_TRAP_STORE_WIDE, VALUE_KIND_INSTANS,
};
use radix_hir::{HirStoreKind, HirStoreSite};
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{FuncId, Import, Program, TrapKind, Ty};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateKind, MirBinOp, MirBlock, MirBlockId,
    MirConstant, MirConversion, MirConversionFlavor, MirFunction, MirFunctionId, MirInterner,
    MirIntrinsic, MirLocal, MirLocalId, MirNamedOperand, MirOperand, MirParam, MirParamMode,
    MirPlace, MirProgram, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId, MirValueKind,
    ValidatedMir,
};
use radix_types::{InstansPrecision, IntPolicy, NumericWidth, Primitive, Type, TypeTable};
use std::collections::HashMap;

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

fn param(id: u32, ty: MirType) -> MirParam {
    MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span: span(),
    }
}

fn loc(id: u32) -> MirOperand {
    MirOperand::Place(MirPlace::local(MirLocalId(id)))
}

fn blk(id: u32, statements: Vec<MirStatement>, terminator: MirTerminator) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator,
        span: span(),
    }
}

fn simple_fn(
    id: u32,
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    return_ty: MirType,
    is_arena: bool,
    blocks: Vec<MirBlock>,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: None,
        params,
        locals,
        temps: vec![],
        return_ty,
        error_ty: None,
        blocks,
        is_async: false,
        is_generator: false,
        is_arena,
        shader_stage: None,
        span: span(),
    }
}

fn conv_stmt(
    dst: u32,
    source_ty: MirType,
    target_ty: MirType,
    args: Vec<MirOperand>,
    recovery: Option<MirOperand>,
    recovery_block: Option<MirBlockId>,
    store: Option<HirStoreSite>,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(dst))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty,
                    target_ty,
                    params: vec![],
                    recovery,
                    recovery_block,
                    struct_defaults: vec![],
                }),
                args,
                return_ty: target_ty,
            },
        },
        span: span(),
    }
}

fn bin_stmt(
    dst: u32,
    vid: u32,
    op: MirBinOp,
    lhs: MirOperand,
    rhs: MirOperand,
    ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(dst)),
            value: MirValue {
                id: MirValueId(vid),
                kind: MirValueKind::Binary { op, lhs, rhs },
                ty,
                span: span(),
            },
        },
        span: span(),
    }
}

fn ret(op: MirOperand) -> MirTerminator {
    MirTerminator {
        kind: MirTerminatorKind::Return(Some(op)),
        span: span(),
    }
}

fn s_i8(s: Scalar) -> i8 {
    match s {
        Scalar::I8(v) => v,
        other => panic!("expected I8, got {other:?}"),
    }
}

fn s_i32(s: Scalar) -> i32 {
    match s {
        Scalar::I32(v) => v,
        other => panic!("expected I32, got {other:?}"),
    }
}

fn s_i64(s: Scalar) -> i64 {
    match s {
        Scalar::I64(v) => v,
        other => panic!("expected I64, got {other:?}"),
    }
}

fn s_ptr(s: Scalar) -> u64 {
    match s {
        Scalar::Ptr(v) => v,
        other => panic!("expected Ptr, got {other:?}"),
    }
}

#[derive(Clone, Debug)]
struct MockInstant {
    epoch_ns: i128,
    prec: i32,
}

impl MockInstant {
    fn coarse_value(&self, prec: i32) -> i128 {
        let div = match prec {
            0 => 1_000_000_000,
            1 => 1_000_000,
            2 => 1_000,
            _ => 1,
        };
        self.epoch_ns.div_euclid(div)
    }

    fn epoch_native(&self) -> i64 {
        self.coarse_value(self.prec) as i64
    }

    fn render(&self) -> String {
        match self.prec {
            0 => format!(
                "1979-05-27T07:32:{:02}Z",
                self.epoch_native().rem_euclid(60)
            ),
            1 => format!(
                "1979-05-27T07:32:00.{:03}Z",
                self.epoch_native().rem_euclid(1000)
            ),
            2 => format!(
                "1979-05-27T07:32:00.{:06}Z",
                self.epoch_native().rem_euclid(1_000_000)
            ),
            _ => format!(
                "1979-05-27T07:32:00.{:09}Z",
                self.epoch_native().rem_euclid(1_000_000_000)
            ),
        }
    }
}

struct InstantHost {
    next_ptr: u64,
    instants: HashMap<u64, MockInstant>,
    boxed_vals: HashMap<u64, MockInstant>,
    promoted: Vec<(i32, u64)>,
    traps: Vec<(String, i32)>,
    store_traps: Vec<(i128, String, bool)>,
    captured_text: Option<String>,
}

impl InstantHost {
    fn new() -> Self {
        Self {
            next_ptr: 0x10_000,
            instants: HashMap::new(),
            boxed_vals: HashMap::new(),
            promoted: Vec::new(),
            traps: Vec::new(),
            store_traps: Vec::new(),
            captured_text: None,
        }
    }

    fn alloc_text(&mut self, mem: &mut OracleMemory, s: &str) -> u64 {
        let mut bytes = Vec::with_capacity(8 + s.len());
        bytes.extend_from_slice(&(s.len() as i64).to_le_bytes());
        bytes.extend_from_slice(s.as_bytes());
        let addr = mem.alloc_bytes(bytes.len(), 8);
        mem.write(addr, &bytes).expect("write text");
        addr
    }

    fn read_text(mem: &OracleMemory, ptr: u64) -> String {
        let len_bytes = mem.read(ptr, 8).expect("read len");
        let len = i64::from_le_bytes(len_bytes.try_into().unwrap()) as usize;
        let payload = mem.read(ptr + 8, len).expect("read payload");
        String::from_utf8(payload.to_vec()).expect("utf8")
    }

    fn alloc_ins(&mut self, ins: MockInstant) -> u64 {
        let p = self.next_ptr;
        self.next_ptr += 16;
        self.instants.insert(p, ins);
        p
    }
}

impl RuntimeHost for InstantHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        // Leading `args[0]` is canonical `arena: Ptr`.
        let args = &args[1..];
        match import.name.as_str() {
            SYMBOL_INSTANS_FROM_TEXT => {
                let text = Self::read_text(mem, s_ptr(args[0]));
                let prec = s_i32(args[1]);
                if text == "bad" {
                    return Ok(Some(Scalar::Ptr(0)));
                }
                let ns: i128 = if text.contains(".500Z") {
                    500_000_000
                } else if text.contains("01Z") {
                    1_000_000_000
                } else {
                    0
                };
                Ok(Some(Scalar::Ptr(
                    self.alloc_ins(MockInstant { epoch_ns: ns, prec }),
                )))
            }
            SYMBOL_INSTANS_FROM_EPOCH => {
                let epoch = i128::from(s_i64(args[0]));
                let prec = s_i32(args[1]);
                let mul = match prec {
                    0 => 1_000_000_000,
                    1 => 1_000_000,
                    2 => 1_000,
                    _ => 1,
                };
                Ok(Some(Scalar::Ptr(self.alloc_ins(MockInstant {
                    epoch_ns: epoch * mul,
                    prec,
                }))))
            }
            SYMBOL_INSTANS_EPOCH => {
                let ins = self.instants.get(&s_ptr(args[0])).expect("live instant");
                Ok(Some(Scalar::I64(ins.epoch_native())))
            }
            SYMBOL_INSTANS_RETAG => {
                let ins = self.instants.get(&s_ptr(args[0])).unwrap().clone();
                let prec = s_i32(args[1]);
                let div = match prec {
                    0 => 1_000_000_000,
                    1 => 1_000_000,
                    2 => 1_000,
                    _ => 1,
                };
                Ok(Some(Scalar::Ptr(self.alloc_ins(MockInstant {
                    epoch_ns: ins.epoch_ns.div_euclid(div) * div,
                    prec,
                }))))
            }
            SYMBOL_INSTANS_COMPARE => {
                let l = self.instants.get(&s_ptr(args[0])).expect("left");
                let r = self.instants.get(&s_ptr(args[1])).expect("right");
                let coarser = l.prec.min(r.prec);
                let lv = l.coarse_value(coarser);
                let rv = r.coarse_value(coarser);
                let ord = if lv < rv {
                    -1
                } else if lv > rv {
                    1
                } else {
                    0
                };
                Ok(Some(Scalar::I32(ord)))
            }
            SYMBOL_INSTANS_GET_TEXT | SYMBOL_INSTANS_DISPLAY => {
                let ins = self.instants.get(&s_ptr(args[0])).expect("ins");
                let s = ins.render();
                self.captured_text = Some(s.clone());
                Ok(Some(Scalar::Ptr(self.alloc_text(mem, &s))))
            }
            SYMBOL_INSTANS_BOX => {
                let ins = self.instants.get(&s_ptr(args[0])).unwrap().clone();
                let vp = self.next_ptr;
                self.next_ptr += 16;
                self.boxed_vals.insert(vp, ins);
                Ok(Some(Scalar::Ptr(vp)))
            }
            SYMBOL_INSTANS_FROM_VALOR => {
                let vp = s_ptr(args[0]);
                let prec = s_i32(args[1]);
                let Some(ins) = self.boxed_vals.get(&vp).cloned() else {
                    return Ok(Some(Scalar::Ptr(0)));
                };
                Ok(Some(Scalar::Ptr(self.alloc_ins(MockInstant {
                    epoch_ns: ins.epoch_ns,
                    prec,
                }))))
            }
            SYMBOL_TEXT_FIND => {
                let hay = Self::read_text(mem, s_ptr(args[0]));
                let needle = Self::read_text(mem, s_ptr(args[1]));
                let out_ptr = s_ptr(args[3]);
                if let Some(idx) = hay.find(&needle) {
                    mem.write(out_ptr, &(idx as i64).to_le_bytes()).unwrap();
                    Ok(Some(Scalar::I8(1)))
                } else {
                    Ok(Some(Scalar::I8(0)))
                }
            }
            SYMBOL_TEXT_SLICE => {
                let hay = Self::read_text(mem, s_ptr(args[0]));
                let start = s_i64(args[1]).max(0) as usize;
                let end = (s_i64(args[2]).max(0) as usize).min(hay.len());
                let sub = &hay[start.min(end)..end];
                self.captured_text = Some(sub.to_owned());
                Ok(Some(Scalar::Ptr(self.alloc_text(mem, sub))))
            }
            SYMBOL_ARENA_ENTER | SYMBOL_ARENA_DETACH => Ok(Some(Scalar::Ptr(0x9000))),
            SYMBOL_ARENA_PROMOTE => {
                let kind = s_i32(args[1]);
                let bits = s_i64(args[2]) as u64;
                self.promoted.push((kind, bits));
                Ok(Some(Scalar::I64(bits as i64)))
            }
            SYMBOL_ARENA_RELEASE => Ok(None),
            SYMBOL_TRAP => {
                let msg = Self::read_text(mem, s_ptr(args[0]));
                let kind = s_i32(args[1]);
                self.traps.push((msg, kind));
                Err(TrapKind::ProgramLogic)
            }
            SYMBOL_TRAP_STORE => {
                let val = i128::from(s_i64(args[0]));
                let ptr = s_ptr(args[1]);
                let len = s_i64(args[2]) as usize;
                let unsigned = s_i8(args[3]) != 0;
                let suffix = String::from_utf8(mem.read(ptr, len).unwrap().to_vec()).unwrap();
                self.store_traps.push((val, suffix, unsigned));
                Ok(None)
            }
            SYMBOL_TRAP_STORE_WIDE => {
                let lo = s_i64(args[0]) as u64 as u128;
                let hi = s_i64(args[1]) as u64 as u128;
                let val = (lo | (hi << 64)) as i128;
                let ptr = s_ptr(args[2]);
                let len = s_i64(args[3]) as usize;
                let unsigned = s_i8(args[4]) != 0;
                let suffix = String::from_utf8(mem.read(ptr, len).unwrap().to_vec()).unwrap();
                self.store_traps.push((val, suffix, unsigned));
                Ok(None)
            }
            other => panic!("unexpected import {other}"),
        }
    }
}

fn lower_decode_run(
    prog: MirProgram,
    ctx: MirValidationContext<'_>,
    args: &[Scalar],
    host: &mut InstantHost,
) -> (Program, Outcome) {
    let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("LIR lowering succeeds");
    let enc = sexp::encode(&lir).to_string_pretty();
    let dec = sexp::decode(&enc).expect("LIR decode");
    assert_eq!(enc, sexp::encode(&dec).to_string_pretty());
    let checked = validate(&dec).expect("decoded LIR validates");
    let mut full_args = Vec::with_capacity(args.len() + 1);
    full_args.push(Scalar::Ptr(0));
    full_args.extend_from_slice(args);
    let out = run(&checked, FuncId(0), &full_args, host).expect("oracle run");
    (lir, out)
}

#[test]
fn instant_and_witness_classification_and_promote_kind() {
    let mut types = TypeTable::new();
    let ins_s = MirType::semantic(types.primitive(Primitive::Instant));
    let ins_ms = MirType::semantic(types.intern(Type::SizedInstant(InstansPrecision::Millis)));
    let ins_us = MirType::semantic(types.intern(Type::SizedInstant(InstansPrecision::Micros)));
    let ins_ns = MirType::semantic(types.intern(Type::SizedInstant(InstansPrecision::Nanos)));
    let wit_trap_i32 = MirType::semantic(types.intern(Type::WitnessRangedInt {
        policy: IntPolicy::Trapping,
        width: NumericWidth::I32,
        lo: radix_types::IndexId(0),
        hi: radix_types::IndexId(0),
    }));
    let wit_wrap_u8 = MirType::semantic(types.intern(Type::WitnessRangedInt {
        policy: IntPolicy::Wrapping,
        width: NumericWidth::U8,
        lo: radix_types::IndexId(0),
        hi: radix_types::IndexId(0),
    }));
    let wit_sat_i128 = MirType::semantic(types.intern(Type::WitnessRangedInt {
        policy: IntPolicy::Saturating,
        width: NumericWidth::SignedBits(128),
        lo: radix_types::IndexId(0),
        hi: radix_types::IndexId(0),
    }));

    let ctx = MirValidationContext::new(&types);
    for t in [ins_s, ins_ms, ins_us, ins_ns] {
        let repr = classify_repr(&ctx, t, "test").expect("classify instant");
        assert_eq!(repr, ValueRepr::Handle(HandleKind::Instant));
        assert_eq!(repr_abi_value_kind(&repr), VALUE_KIND_INSTANS);
        assert_eq!(promote_kind_for_repr(&repr), PROMOTE_KIND_INSTANS);
    }

    let ValueRepr::Scalar(s1) = classify_repr(&ctx, wit_trap_i32, "test").expect("witness i32")
    else {
        panic!("expected scalar");
    };
    assert_eq!(
        (s1.ty, s1.policy, s1.bit_width),
        (Ty::I32, ScalarPolicy::TrappingSigned, 32)
    );

    let ValueRepr::Scalar(s2) = classify_repr(&ctx, wit_wrap_u8, "test").expect("witness u8")
    else {
        panic!("expected scalar");
    };
    assert_eq!(
        (s2.ty, s2.policy, s2.bit_width),
        (Ty::I8, ScalarPolicy::WrappingUnsigned, 8)
    );

    let ValueRepr::Scalar(s3) = classify_repr(&ctx, wit_sat_i128, "test").expect("witness i128")
    else {
        panic!("expected scalar");
    };
    assert_eq!(
        (s3.ty, s3.policy, s3.bit_width),
        (Ty::I128, ScalarPolicy::SaturatingSigned, 128)
    );
}

#[test]
fn instant_roundtrip_retag_compare_box_unbox_and_recovery() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let s_good = interner.intern("1979-05-27T07:32:00Z");
    let s_half = interner.intern("1979-05-27T07:32:00.500Z");
    let s_bad = interner.intern("bad");

    let t_str = MirType::semantic(types.primitive(Primitive::String));
    let t_int = MirType::semantic(types.primitive(Primitive::Int));
    let t_i8 =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8)));
    let t_bool = MirType::semantic(types.primitive(Primitive::Bool));
    let t_val = MirType::semantic(types.primitive(Primitive::Value));
    let t_ins = MirType::semantic(types.primitive(Primitive::Instant));
    let t_ins_ms = MirType::semantic(types.intern(Type::SizedInstant(InstansPrecision::Millis)));

    let f = simple_fn(
        0,
        vec![],
        vec![
            local(0, t_ins),
            local(1, t_ins_ms),
            local(2, t_bool),
            local(3, t_val),
            local(4, t_ins),
            local(5, t_ins),
            local(6, t_ins),
            local(7, t_int),
            local(8, t_i8),
            local(9, t_ins),
            local(10, t_int),
            local(11, t_ins_ms),
        ],
        t_int,
        false,
        vec![blk(
            0,
            vec![
                conv_stmt(
                    0,
                    t_str,
                    t_ins,
                    vec![MirOperand::Constant(MirConstant::String(s_good))],
                    None,
                    None,
                    None,
                ),
                conv_stmt(
                    1,
                    t_str,
                    t_ins_ms,
                    vec![MirOperand::Constant(MirConstant::String(s_half))],
                    None,
                    None,
                    None,
                ),
                // Cross-precision equality: 0s == 0.500s at coarser precision (Seconds) -> true.
                bin_stmt(2, 1, MirBinOp::Eq, loc(0), loc(1), t_bool),
                // Box instant<ms> -> value -> unbox as instant -> retag to ms -> epoch == 500.
                conv_stmt(3, t_ins_ms, t_val, vec![loc(1)], None, None, None),
                conv_stmt(4, t_val, t_ins, vec![loc(3)], None, None, None),
                conv_stmt(11, t_ins, t_ins_ms, vec![loc(4)], None, None, None),
                conv_stmt(10, t_ins_ms, t_int, vec![loc(11)], None, None, None),
                // Fallback parse: "bad" -> instant | 0 -> epoch == 0.
                conv_stmt(
                    5,
                    t_int,
                    t_ins,
                    vec![MirOperand::Constant(MirConstant::Int(0))],
                    None,
                    None,
                    None,
                ),
                conv_stmt(
                    6,
                    t_str,
                    t_ins,
                    vec![MirOperand::Constant(MirConstant::String(s_bad))],
                    Some(loc(5)),
                    None,
                    None,
                ),
                conv_stmt(7, t_ins, t_int, vec![loc(6)], None, None, None),
                // Narrow i8 overflow recovery: 128 -> instant -> i8 | 42 == 42.
                conv_stmt(
                    9,
                    t_int,
                    t_ins,
                    vec![MirOperand::Constant(MirConstant::Int(128))],
                    None,
                    None,
                    None,
                ),
                conv_stmt(
                    8,
                    t_ins,
                    t_i8,
                    vec![loc(9)],
                    Some(MirOperand::Constant(MirConstant::Int(42))),
                    None,
                    None,
                ),
                bin_stmt(7, 2, MirBinOp::Add, loc(7), loc(10), t_int),
                conv_stmt(10, t_i8, t_int, vec![loc(8)], None, None, None),
                bin_stmt(7, 3, MirBinOp::Add, loc(7), loc(10), t_int),
            ],
            ret(loc(7)),
        )],
    );
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mut host = InstantHost::new();
    let (_, out) = lower_decode_run(MirProgram { functions: vec![f] }, ctx, &[], &mut host);
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(542)]));
}

#[test]
fn instant_arena_return_promotes_with_promote_kind_instans() {
    let types = TypeTable::new();
    let t_int = MirType::semantic(types.primitive(Primitive::Int));
    let t_ins = MirType::semantic(types.primitive(Primitive::Instant));
    let f = simple_fn(
        0,
        vec![],
        vec![local(0, t_ins)],
        t_ins,
        true,
        vec![blk(
            0,
            vec![conv_stmt(
                0,
                t_int,
                t_ins,
                vec![MirOperand::Constant(MirConstant::Int(7))],
                None,
                None,
                None,
            )],
            ret(loc(0)),
        )],
    );
    let mut host = InstantHost::new();
    let (_, out) = lower_decode_run(
        MirProgram { functions: vec![f] },
        MirValidationContext::new(&types),
        &[],
        &mut host,
    );
    let Outcome::Returned(vals) = out else {
        panic!("expected return, got {out:?}");
    };
    let ptr = s_ptr(vals[0]);
    assert_eq!(host.promoted, vec![(PROMOTE_KIND_INSTANS, ptr)]);
}

#[test]
fn instant_format_presets_date_time_iso() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let s_iso = interner.intern("iso");
    let s_date = interner.intern("date");
    let s_time = interner.intern("time");

    let t_int = MirType::semantic(types.primitive(Primitive::Int));
    let t_ins = MirType::semantic(types.primitive(Primitive::Instant));
    let t_str = MirType::semantic(types.primitive(Primitive::String));

    for (spec_sym, expected) in [
        (s_iso, "1979-05-27T07:32:00Z"),
        (s_date, "1979-05-27"),
        (s_time, "07:32:00"),
    ] {
        let f = simple_fn(
            0,
            vec![],
            vec![local(0, t_ins), local(1, t_str)],
            t_str,
            false,
            vec![blk(
                0,
                vec![
                    conv_stmt(
                        0,
                        t_int,
                        t_ins,
                        vec![MirOperand::Constant(MirConstant::Int(0))],
                        None,
                        None,
                        None,
                    ),
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(1))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::FormatValue { spec: spec_sym },
                                args: vec![loc(0)],
                                return_ty: t_str,
                            },
                        },
                        span: span(),
                    },
                ],
                ret(loc(1)),
            )],
        );
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let mut host = InstantHost::new();
        let (_, out) = lower_decode_run(MirProgram { functions: vec![f] }, ctx, &[], &mut host);
        assert!(matches!(out, Outcome::Returned(_)));
        assert_eq!(host.captured_text.as_deref(), Some(expected));
    }
}

#[test]
fn witness_ranged_int_policies_clipping_wrapping_and_traps() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_cell = interner.intern("cell");

    let t_int = MirType::semantic(types.primitive(Primitive::Int));
    let mut mk_wit = |policy: IntPolicy, width: NumericWidth| {
        MirType::semantic(types.intern(Type::WitnessRangedInt {
            policy,
            width,
            lo: radix_types::IndexId(0),
            hi: radix_types::IndexId(0),
        }))
    };

    let t_trap_u8 = mk_wit(IntPolicy::Trapping, NumericWidth::U8);
    let t_sat_i32 = mk_wit(IntPolicy::Saturating, NumericWidth::I32);
    let t_wrap_i32 = mk_wit(IntPolicy::Wrapping, NumericWidth::I32);

    let site = HirStoreSite {
        kind: HirStoreKind::Declaration,
        slot: Some(sym_cell),
        inferred_from: None,
        inferred_text: None,
    };

    let run_witness = |target_ty: MirType, val: i64, lo: i64, hi: i64| {
        let f = simple_fn(
            0,
            vec![param(0, t_int), param(1, t_int), param(2, t_int)],
            vec![
                local(0, t_int),
                local(1, t_int),
                local(2, t_int),
                local(3, target_ty),
            ],
            target_ty,
            false,
            vec![blk(
                0,
                vec![conv_stmt(
                    3,
                    t_int,
                    target_ty,
                    vec![loc(0), loc(1), loc(2)],
                    None,
                    None,
                    Some(site.clone()),
                )],
                ret(loc(3)),
            )],
        );
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let mut host = InstantHost::new();
        let (_, out) = lower_decode_run(
            MirProgram { functions: vec![f] },
            ctx,
            &[Scalar::I64(val), Scalar::I64(lo), Scalar::I64(hi)],
            &mut host,
        );
        (out, host.store_traps)
    };

    // 1. Trapping u8 with witness [0, 300] clips to [0, 255]; 260 traps with exact suffix.
    let (res_ok, traps_ok) = run_witness(t_trap_u8, 255, 0, 300);
    assert_eq!(res_ok, Outcome::Returned(vec![Scalar::I8(255u8 as i8)]));
    assert!(traps_ok.is_empty());

    let (res_trap, traps) = run_witness(t_trap_u8, 260, 0, 300);
    assert!(matches!(
        res_trap,
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            ..
        }
    ));
    assert_eq!(traps.len(), 1);
    assert_eq!(traps[0].0, 260);
    assert!(
        traps[0].1.contains("trapping<u8, witness range>"),
        "got: {}",
        traps[0].1
    );
    assert!(
        traps[0].1.contains("(integer overflow)"),
        "got: {}",
        traps[0].1
    );

    // 2. Saturating i32 clamps below/above; empty traps without "(integer overflow)".
    assert_eq!(
        run_witness(t_sat_i32, -9, 1, 5).0,
        Outcome::Returned(vec![Scalar::I32(1)])
    );
    assert_eq!(
        run_witness(t_sat_i32, 99, 1, 5).0,
        Outcome::Returned(vec![Scalar::I32(5)])
    );
    let (empty_sat, empty_traps) = run_witness(t_sat_i32, 3, 5, 1);
    assert!(matches!(
        empty_sat,
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            ..
        }
    ));
    assert!(empty_traps[0].1.contains("saturating<i32, witness range>"));
    assert!(!empty_traps[0].1.contains("(integer overflow)"));

    // 3. Wrapping i32 handles negative bounds [-2, 2] cleanly.
    assert_eq!(
        run_witness(t_wrap_i32, -3, -2, 2).0,
        Outcome::Returned(vec![Scalar::I32(2)])
    );
    assert_eq!(
        run_witness(t_wrap_i32, 3, -2, 2).0,
        Outcome::Returned(vec![Scalar::I32(-2)])
    );
    assert_eq!(
        run_witness(t_wrap_i32, -7, -2, 2).0,
        Outcome::Returned(vec![Scalar::I32(-2)])
    );

    // 4. Trapping empty range includes "(integer overflow)"; wrapping empty range does not.
    let (empty_trap, et) = run_witness(t_trap_u8, 1, 10, 5);
    assert!(matches!(
        empty_trap,
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            ..
        }
    ));
    assert!(et[0].1.contains("trapping<u8, witness range>"));
    assert!(et[0].1.contains("(integer overflow)"));

    let (empty_wrap, ew) = run_witness(t_wrap_i32, 1, 5, 1);
    assert!(matches!(
        empty_wrap,
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            ..
        }
    ));
    assert!(ew[0].1.contains("wrapping<i32, witness range>"));
    assert!(!ew[0].1.contains("(integer overflow)"));
}

#[test]
fn instant_cross_precision_ordering_structural_eq_and_error_channels() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let s_bad = interner.intern("bad");
    let s_half = interner.intern("1979-05-27T07:32:00.500Z");
    let s_later = interner.intern("1979-05-27T07:32:01Z");
    let f_t = interner.intern("t");

    let t_str = MirType::semantic(types.primitive(Primitive::String));
    let t_int = MirType::semantic(types.primitive(Primitive::Int));
    let t_i8 =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8)));
    let t_bool = MirType::semantic(types.primitive(Primitive::Bool));
    let t_ins = MirType::semantic(types.primitive(Primitive::Instant));
    let t_ins_ms = MirType::semantic(types.intern(Type::SizedInstant(InstansPrecision::Millis)));
    let rec_fields = std::iter::once((f_t, t_ins.semantic_id())).collect();
    let t_rec = MirType::semantic(types.intern(Type::Record(rec_fields)));

    // 1. Cross-precision ordering: whole (0s) <= half (0.5s), whole < later (1s),
    //    half != later, plus structural record equality holding HandleKind::Instant.
    let f_cmp = simple_fn(
        0,
        vec![],
        vec![
            local(0, t_ins),
            local(1, t_ins_ms),
            local(2, t_ins),
            local(3, t_bool),
            local(4, t_bool),
            local(5, t_bool),
            local(6, t_rec),
            local(7, t_rec),
            local(8, t_bool),
            local(9, t_int),
        ],
        t_bool,
        false,
        vec![blk(
            0,
            vec![
                conv_stmt(
                    0,
                    t_int,
                    t_ins,
                    vec![MirOperand::Constant(MirConstant::Int(0))],
                    None,
                    None,
                    None,
                ),
                conv_stmt(
                    1,
                    t_str,
                    t_ins_ms,
                    vec![MirOperand::Constant(MirConstant::String(s_half))],
                    None,
                    None,
                    None,
                ),
                conv_stmt(
                    2,
                    t_str,
                    t_ins,
                    vec![MirOperand::Constant(MirConstant::String(s_later))],
                    None,
                    None,
                    None,
                ),
                bin_stmt(3, 1, MirBinOp::LtEq, loc(0), loc(1), t_bool),
                bin_stmt(4, 2, MirBinOp::Lt, loc(0), loc(2), t_bool),
                bin_stmt(5, 3, MirBinOp::NotEq, loc(1), loc(2), t_bool),
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(6)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Record,
                            ty: t_rec,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: f_t,
                                value: loc(0),
                            }]),
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(7)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Record,
                            ty: t_rec,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: f_t,
                                value: loc(0),
                            }]),
                        },
                    },
                    span: span(),
                },
                bin_stmt(8, 6, MirBinOp::Eq, loc(6), loc(7), t_bool),
                bin_stmt(3, 7, MirBinOp::And, loc(3), loc(4), t_bool),
                bin_stmt(3, 8, MirBinOp::And, loc(3), loc(5), t_bool),
                bin_stmt(3, 9, MirBinOp::And, loc(3), loc(8), t_bool),
            ],
            ret(loc(3)),
        )],
    );
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mut host = InstantHost::new();
    let (_, out) = lower_decode_run(
        MirProgram {
            functions: vec![f_cmp],
        },
        ctx,
        &[],
        &mut host,
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::I8(1)]));

    // 2. `from_text` with deferred `recovery_block` routes malformed input to bb1.
    let f_rec_bb = simple_fn(
        0,
        vec![],
        vec![local(0, t_ins), local(1, t_int)],
        t_int,
        false,
        vec![
            blk(
                0,
                vec![conv_stmt(
                    0,
                    t_str,
                    t_ins,
                    vec![MirOperand::Constant(MirConstant::String(s_bad))],
                    None,
                    Some(MirBlockId(1)),
                    None,
                )],
                ret(MirOperand::Constant(MirConstant::Int(1))),
            ),
            blk(1, vec![], ret(MirOperand::Constant(MirConstant::Int(99)))),
        ],
    );
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mut host = InstantHost::new();
    let (_, out) = lower_decode_run(
        MirProgram {
            functions: vec![f_rec_bb],
        },
        ctx,
        &[],
        &mut host,
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(99)]));

    // 3. `instans -> i8` overflow inside a `-> i8 ! string` function exits on the error channel
    //    with `"instant to integer conversion out of range"`.
    let mut f_err = simple_fn(
        0,
        vec![],
        vec![local(0, t_ins), local(1, t_i8)],
        t_i8,
        false,
        vec![blk(
            0,
            vec![
                conv_stmt(
                    0,
                    t_int,
                    t_ins,
                    vec![MirOperand::Constant(MirConstant::Int(128))],
                    None,
                    None,
                    None,
                ),
                conv_stmt(1, t_ins, t_i8, vec![loc(0)], None, None, None),
            ],
            ret(loc(1)),
        )],
    );
    f_err.error_ty = Some(t_str);
    let f_caller = simple_fn(
        1,
        vec![],
        vec![local(0, t_i8), local(1, t_str)],
        t_str,
        false,
        vec![
            blk(
                0,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        destination: Some(MirPlace::local(MirLocalId(0))),
                        callee: radix_mir::MirCallee::Function(MirFunctionId(0)),
                        args: vec![],
                        ok_block: MirBlockId(1),
                        error_place: MirPlace::local(MirLocalId(1)),
                        error_block: MirBlockId(2),
                    },
                    span: span(),
                },
            ),
            blk(
                1,
                vec![],
                ret(MirOperand::Constant(MirConstant::String(s_bad))),
            ),
            blk(2, vec![], ret(loc(1))),
        ],
    );
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![f_err, f_caller],
        },
        ctx,
    )
    .expect("valid err fn");
    let lir = lower_program(&validated).expect("lower err fn");
    let checked = validate(&lir).expect("validate err fn");
    let mut host = InstantHost::new();
    let out = run(&checked, FuncId(1), &[Scalar::Ptr(0)], &mut host).expect("run caller");
    assert!(matches!(out, Outcome::Returned(vals) if s_ptr(vals[0]) != 0));
    assert!(
        lir.data.iter().any(|d| {
            String::from_utf8_lossy(&d.bytes).contains("instant to integer conversion out of range")
        }),
        "expected OutOfRange instant->signed message in data section"
    );
}

#[test]
fn witness_ranged_error_channel_and_u64_epoch_overflow_and_guards() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let s_ok = interner.intern("ok");

    let t_str = MirType::semantic(types.primitive(Primitive::String));
    let t_int = MirType::semantic(types.primitive(Primitive::Int));
    let t_u64 =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let t_u128 = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(128),
    )));
    let t_bits64 = MirType::semantic(types.intern(Type::Bits(radix_types::BitsWidth::B64)));
    let cap8 = types.intern_index(radix_types::IndexExpr::Literal(8));
    let t_bstr = MirType::semantic(types.intern(Type::BoundedString { capacity: cap8 }));
    let t_ins = MirType::semantic(types.primitive(Primitive::Instant));
    let t_wit_i32 = MirType::semantic(types.intern(Type::WitnessRangedInt {
        policy: IntPolicy::Trapping,
        width: NumericWidth::I32,
        lo: radix_types::IndexId(0),
        hi: radix_types::IndexId(0),
    }));

    // 1. Explicit `↦ WitnessRangedInt` inside an error-channel function routes out-of-range
    //    to the error channel instead of trapping via `emit_store_trap_branch`.
    let mut f_wit = simple_fn(
        0,
        vec![param(0, t_int), param(1, t_int), param(2, t_int)],
        vec![
            local(0, t_int),
            local(1, t_int),
            local(2, t_int),
            local(3, t_wit_i32),
        ],
        t_wit_i32,
        false,
        vec![blk(
            0,
            vec![conv_stmt(
                3,
                t_int,
                t_wit_i32,
                vec![loc(0), loc(1), loc(2)],
                None,
                None,
                None,
            )],
            ret(loc(3)),
        )],
    );
    f_wit.error_ty = Some(t_str);
    let f_wit_caller = simple_fn(
        1,
        vec![param(0, t_int)],
        vec![local(0, t_int), local(1, t_wit_i32), local(2, t_str)],
        t_str,
        false,
        vec![
            blk(
                0,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        callee: radix_mir::MirCallee::Function(MirFunctionId(0)),
                        args: vec![
                            loc(0),
                            MirOperand::Constant(MirConstant::Int(0)),
                            MirOperand::Constant(MirConstant::Int(5)),
                        ],
                        ok_block: MirBlockId(1),
                        error_place: MirPlace::local(MirLocalId(2)),
                        error_block: MirBlockId(2),
                    },
                    span: span(),
                },
            ),
            blk(
                1,
                vec![],
                ret(MirOperand::Constant(MirConstant::String(s_ok))),
            ),
            blk(2, vec![], ret(loc(2))),
        ],
    );
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![f_wit, f_wit_caller],
        },
        ctx,
    )
    .expect("valid witness err fn");
    let lir = lower_program(&validated).expect("lower witness err fn");
    let checked = validate(&lir).expect("validate witness err fn");
    let mut host = InstantHost::new();
    // Out-of-range returns via error channel (not TrapKind::StoreOverflow).
    let out = run(
        &checked,
        FuncId(1),
        &[Scalar::Ptr(0), Scalar::I64(9)],
        &mut host,
    )
    .expect("run witness err caller");
    assert!(matches!(out, Outcome::Returned(vals) if s_ptr(vals[0]) != 0));
    assert!(host.store_traps.is_empty());

    // 2. `u64 > i64::MAX -> instant` triggers inline recovery AND error channel.
    let f_u64_rec = simple_fn(
        0,
        vec![param(0, t_u64)],
        vec![
            local(0, t_u64),
            local(1, t_ins),
            local(2, t_ins),
            local(3, t_int),
        ],
        t_int,
        false,
        vec![blk(
            0,
            vec![
                conv_stmt(
                    1,
                    t_int,
                    t_ins,
                    vec![MirOperand::Constant(MirConstant::Int(7))],
                    None,
                    None,
                    None,
                ),
                conv_stmt(2, t_u64, t_ins, vec![loc(0)], Some(loc(1)), None, None),
                conv_stmt(3, t_ins, t_int, vec![loc(2)], None, None, None),
            ],
            ret(loc(3)),
        )],
    );
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mut host = InstantHost::new();
    let (_, out_ovf) = lower_decode_run(
        MirProgram {
            functions: vec![f_u64_rec.clone()],
        },
        ctx,
        &[Scalar::I64(u64::MAX as i64)],
        &mut host,
    );
    assert_eq!(out_ovf, Outcome::Returned(vec![Scalar::I64(7)]));
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mut host = InstantHost::new();
    let (_, out_ok) = lower_decode_run(
        MirProgram {
            functions: vec![f_u64_rec],
        },
        ctx,
        &[Scalar::I64(42)],
        &mut host,
    );
    assert_eq!(out_ok, Outcome::Returned(vec![Scalar::I64(42)]));

    // 3. Guard checks: `u128` witness operand, `bits[64] -> instant`, and `instant -> BoundedString`
    //    all decline cleanly rather than silently miscompiling.
    let f_u128_wit = simple_fn(
        0,
        vec![param(0, t_u128)],
        vec![local(0, t_u128), local(1, t_wit_i32)],
        t_wit_i32,
        false,
        vec![blk(
            0,
            vec![conv_stmt(
                1,
                t_u128,
                t_wit_i32,
                vec![
                    loc(0),
                    MirOperand::Constant(MirConstant::Int(0)),
                    MirOperand::Constant(MirConstant::Int(5)),
                ],
                None,
                None,
                None,
            )],
            ret(loc(1)),
        )],
    );
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let val = ValidatedMir::new(
        MirProgram {
            functions: vec![f_u128_wit],
        },
        ctx,
    )
    .expect("valid u128 wit");
    assert!(lower_program(&val).is_err());

    let f_bits_ins = simple_fn(
        0,
        vec![param(0, t_bits64)],
        vec![local(0, t_bits64), local(1, t_ins)],
        t_ins,
        false,
        vec![blk(
            0,
            vec![conv_stmt(
                1,
                t_bits64,
                t_ins,
                vec![loc(0)],
                None,
                None,
                None,
            )],
            ret(loc(1)),
        )],
    );
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let val = ValidatedMir::new(
        MirProgram {
            functions: vec![f_bits_ins],
        },
        ctx,
    )
    .expect("valid bits->ins");
    assert!(lower_program(&val).is_err());

    let f_ins_bstr = simple_fn(
        0,
        vec![param(0, t_ins)],
        vec![local(0, t_ins), local(1, t_bstr)],
        t_bstr,
        false,
        vec![blk(
            0,
            vec![conv_stmt(1, t_ins, t_bstr, vec![loc(0)], None, None, None)],
            ret(loc(1)),
        )],
    );
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let val = ValidatedMir::new(
        MirProgram {
            functions: vec![f_ins_bstr],
        },
        ctx,
    )
    .expect("valid ins->bstr");
    assert!(lower_program(&val).is_err());
}
