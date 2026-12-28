//! Decoded-LIR oracle tests for `bytes_regroup.rs` and the `valor_struct.rs`
//! Instant / Set / Map collection-default fixes.

use crate::*;
use radix_abi::{
    INSTANS_PRECISION_SECONDS, SYMBOL_ARENA_ALLOC, SYMBOL_ARRAY_GET, SYMBOL_ARRAY_LENGTH,
    SYMBOL_ARRAY_NEW, SYMBOL_ARRAY_PUSH, SYMBOL_ARRAY_SET, SYMBOL_ASCII_FROM_TEXT,
    SYMBOL_BYTES_FROM_TEXT, SYMBOL_INSTANS_FROM_VALOR, SYMBOL_LIST_TO_SET, SYMBOL_MAP_CONTAINS,
    SYMBOL_MAP_GET, SYMBOL_MAP_KEYS, SYMBOL_MAP_NEW, SYMBOL_MAP_PUT, SYMBOL_MAP_VALUES,
    SYMBOL_SET_ADD, SYMBOL_SET_NEW, SYMBOL_TEXT_FROM_ASCII, SYMBOL_TEXT_FROM_BYTES,
    SYMBOL_TEXT_I64, SYMBOL_TEXT_LENGTH, SYMBOL_TRAP, SYMBOL_TRAP_CONVERSION_STATUS,
    SYMBOL_VALOR_GET_ARRAY_OR, SYMBOL_VALOR_GET_I64_OR, SYMBOL_VALOR_GET_MAP_OR,
    SYMBOL_VALOR_GET_TEXT_OR, SYMBOL_VALOR_IS, SYMBOL_VALOR_NIHIL, VALOR_CLASS_NUMERUS,
    VALOR_CLASS_TABULA,
};
use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{TrapKind, sexp, validate::validate};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirBlock, MirBlockId, MirConversion, MirConversionFlavor, MirFunction, MirFunctionId,
    MirInterner, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace,
    MirProgram, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind,
    MirType, MirValidationContext, ValidatedMir,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};
use std::collections::HashMap;

fn span() -> Span {
    Span::default()
}

fn lower_decode_ctx(
    types: &TypeTable,
    interner: &Interner,
    program: MirProgram,
    setup: impl FnOnce(&mut MirValidationContext<'_>),
) -> radix_lir::Program {
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(interner);
    setup(&mut ctx);
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("lower to LIR");
    validate(&lir).expect("LIR validates");
    let encoded = sexp::encode(&lir).to_string_pretty();
    let decoded = sexp::decode(&encoded).expect("decode LIR");
    validate(&decoded).expect("decoded LIR validates");
    decoded
}

fn lower_decode(types: &TypeTable, interner: &Interner, program: MirProgram) -> radix_lir::Program {
    lower_decode_ctx(types, interner, program, |_| {})
}

fn run_decoded(prog: &radix_lir::Program, args: &[Scalar], host: &mut RegroupHost) -> Outcome {
    let checked = validate(prog).expect("decoded program validates");
    let mut full = Vec::with_capacity(args.len() + 1);
    full.push(Scalar::Ptr(0xDEAD_0000));
    full.extend_from_slice(args);
    run(&checked, prog.functions[0].id, &full, host).expect("oracle run succeeds")
}

fn mk_convert(
    dst: MirPlace,
    arg: MirOperand,
    src_ty: MirType,
    dst_ty: MirType,
    params: Vec<radix_lexer::Symbol>,
    recovery: Option<MirOperand>,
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
                    recovery_block: None,
                    struct_defaults: vec![],
                }),
                args: vec![arg],
                return_ty: dst_ty,
            },
        },
        span: span(),
    }
}

fn mk_fn(
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    stmts: Vec<MirStatement>,
    ret_op: Option<MirOperand>,
    ret_ty: MirType,
) -> MirProgram {
    mk_fn_with_err(params, locals, stmts, ret_op, ret_ty, None)
}

fn mk_fn_with_err(
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    stmts: Vec<MirStatement>,
    ret_op: Option<MirOperand>,
    ret_ty: MirType,
    error_ty: Option<MirType>,
) -> MirProgram {
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params,
            locals,
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: stmts,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(ret_op),
                    span: span(),
                },
                span: span(),
            }],
            return_ty: ret_ty,
            error_ty,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
        ..MirProgram::default()
    }
}

fn param(id: u32, ty: MirType) -> MirParam {
    MirParam {
        local: MirLocalId(id),
        name: None,
        mode: MirParamMode::Owned,
        ty,
        span: span(),
    }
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

fn place(id: u32) -> MirOperand {
    MirOperand::Place(MirPlace::local(MirLocalId(id)))
}

#[derive(Clone, Debug)]
enum MockVal {
    Nil,
    Int(i64),
    Text(String),
    Map(Vec<(String, MockVal)>),
}

struct RegroupHost {
    seed_bytes: HashMap<u64, Vec<u8>>,
    arrays: HashMap<u64, Vec<u64>>,
    maps: HashMap<u64, (i32, i32, Vec<(u64, u64)>)>,
    sets: HashMap<u64, (i32, Vec<u64>)>,
    vals: HashMap<u64, MockVal>,
    texts: HashMap<u64, String>,
    asciis: HashMap<u64, String>,
    instants: HashMap<u64, (String, i32)>,
    last_bytes: Option<Vec<u8>>,
    last_struct_ins_ptr: Option<u64>,
    last_fb_ptr: Option<u64>,
    last_err: Option<String>,
    next_id: u64,
    traps: Vec<String>,
    err_status: Option<i64>,
}

impl RegroupHost {
    fn new() -> Self {
        Self {
            seed_bytes: HashMap::new(),
            arrays: HashMap::new(),
            maps: HashMap::new(),
            sets: HashMap::new(),
            vals: HashMap::new(),
            texts: HashMap::new(),
            asciis: HashMap::new(),
            instants: HashMap::new(),
            last_bytes: None,
            last_struct_ins_ptr: None,
            last_fb_ptr: None,
            last_err: None,
            next_id: 0x30_0000,
            traps: Vec::new(),
            err_status: None,
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 0x10;
        id
    }

    fn put_bytes(mem: &mut OracleMemory, data: &[u8]) -> u64 {
        let addr = mem.alloc_bytes(8 + data.len(), 8);
        mem.write(addr, &(data.len() as i64).to_le_bytes()).unwrap();
        if !data.is_empty() {
            mem.write(addr + 8, data).unwrap();
        }
        addr
    }

    fn read_bytes(mem: &OracleMemory, ptr: u64) -> Vec<u8> {
        let lb = mem.read(ptr, 8).unwrap();
        let len = i64::from_le_bytes(lb.try_into().unwrap()) as usize;
        if len == 0 {
            return Vec::new();
        }
        mem.read(ptr + 8, len).unwrap().to_vec()
    }

    fn put_text(mem: &mut OracleMemory, s: &str) -> u64 {
        Self::put_bytes(mem, s.as_bytes())
    }

    fn read_text(&self, mem: &OracleMemory, ptr: u64) -> String {
        if let Some(s) = self.texts.get(&ptr) {
            return s.clone();
        }
        String::from_utf8(Self::read_bytes(mem, ptr)).expect("utf8 text")
    }

    fn mk_array(&mut self, elems: Vec<u64>) -> u64 {
        let id = self.alloc_id();
        self.arrays.insert(id, elems);
        id
    }

    fn mk_ascii(&mut self, s: &str) -> u64 {
        let id = self.alloc_id();
        self.asciis.insert(id, s.to_owned());
        id
    }

    fn mk_val(&mut self, v: MockVal) -> u64 {
        let id = self.alloc_id();
        self.vals.insert(id, v);
        id
    }

    fn bytes_of_host_or_mem(&self, mem: &OracleMemory, ptr: u64) -> Vec<u8> {
        if let Some(b) = self.seed_bytes.get(&ptr) {
            return b.clone();
        }
        Self::read_bytes(mem, ptr)
    }

    /// Wrap a conversion function in a helper that captures returned bytes into `last_bytes`
    /// via `SYMBOL_TEXT_FROM_BYTES`? No — for oracle testing we inspect via `SYMBOL_TRAP` or
    /// call a tiny second statement when needed. For raw bytes we use a tiny copy hook below.
    fn record_bytes(&mut self, b: Vec<u8>) {
        self.last_bytes = Some(b);
    }
}

impl RuntimeHost for RegroupHost {
    fn call_import(
        &mut self,
        import: &radix_lir::Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        match import.name.as_str() {
            SYMBOL_ARENA_ALLOC => {
                let (Scalar::I64(sz), Scalar::I64(al)) = (args[1], args[2]) else {
                    panic!()
                };
                Ok(Some(Scalar::Ptr(
                    mem.alloc_bytes((sz.max(1)) as usize, (al.max(1)) as usize),
                )))
            }
            SYMBOL_ARRAY_NEW => {
                let id = self.mk_array(Vec::new());
                Ok(Some(Scalar::Ptr(id)))
            }
            SYMBOL_ARRAY_LENGTH => {
                let Scalar::Ptr(h) = args[1] else { panic!() };
                let len = self.arrays.get(&h).map_or(0, Vec::len);
                Ok(Some(Scalar::I64(len as i64)))
            }
            SYMBOL_ARRAY_GET => {
                let (Scalar::Ptr(h), Scalar::I64(idx)) = (args[1], args[2]) else {
                    panic!()
                };
                let v = self.arrays[&h][idx as usize];
                Ok(Some(Scalar::I64(v as i64)))
            }
            SYMBOL_ARRAY_PUSH => {
                let (Scalar::Ptr(h), Scalar::I64(v)) = (args[1], args[2]) else {
                    panic!()
                };
                self.arrays.get_mut(&h).unwrap().push(v as u64);
                Ok(Some(Scalar::Ptr(h)))
            }
            SYMBOL_ARRAY_SET => {
                let (Scalar::Ptr(h), Scalar::I64(idx), Scalar::I64(v)) =
                    (args[1], args[2], args[3])
                else {
                    panic!()
                };
                self.arrays.get_mut(&h).unwrap()[idx as usize] = v as u64;
                Ok(None)
            }
            SYMBOL_LIST_TO_SET => {
                let Scalar::Ptr(h) = args[1] else { panic!() };
                let src = self.arrays[&h].clone();
                let mut uniq = Vec::new();
                for e in src {
                    if !uniq.contains(&e) {
                        uniq.push(e);
                    }
                }
                let id = self.alloc_id();
                self.sets.insert(id, (0, uniq));
                Ok(Some(Scalar::Ptr(id)))
            }
            SYMBOL_TEXT_I64 => {
                let Scalar::I64(n) = args[1] else { panic!() };
                let s = n.to_string();
                Ok(Some(Scalar::Ptr(Self::put_text(mem, &s))))
            }
            SYMBOL_TEXT_LENGTH => {
                let Scalar::Ptr(p) = args[1] else { panic!() };
                let s = self.read_text(mem, p);
                Ok(Some(Scalar::I64(s.chars().count() as i64)))
            }
            SYMBOL_VALOR_NIHIL => Ok(Some(Scalar::Ptr(self.mk_val(MockVal::Nil)))),
            SYMBOL_VALOR_GET_TEXT_OR => {
                let (Scalar::Ptr(p), Scalar::Ptr(fb)) = (args[1], args[2]) else {
                    panic!()
                };
                match self.vals.get(&p).cloned() {
                    Some(MockVal::Text(s)) => Ok(Some(Scalar::Ptr(Self::put_text(mem, &s)))),
                    _ => Ok(Some(Scalar::Ptr(fb))),
                }
            }
            SYMBOL_TEXT_FROM_BYTES => {
                let Scalar::Ptr(p) = args[1] else { panic!() };
                let raw = self.bytes_of_host_or_mem(mem, p);
                self.record_bytes(raw.clone());
                let s = String::from_utf8(raw).expect("valid utf8 in text_from_bytes");
                Ok(Some(Scalar::Ptr(Self::put_text(mem, &s))))
            }
            SYMBOL_TEXT_FROM_ASCII => {
                let Scalar::Ptr(p) = args[1] else { panic!() };
                let s = self.asciis[&p].clone();
                Ok(Some(Scalar::Ptr(Self::put_text(mem, &s))))
            }
            SYMBOL_ASCII_FROM_TEXT => {
                let Scalar::Ptr(p) = args[1] else { panic!() };
                let s = self.read_text(mem, p);
                assert!(s.is_ascii(), "ascii_from_text got non-ascii: {s:?}");
                Ok(Some(Scalar::Ptr(self.mk_ascii(&s))))
            }
            SYMBOL_BYTES_FROM_TEXT => {
                let Scalar::Ptr(p) = args[1] else { panic!() };
                let s = self.read_text(mem, p);
                Ok(Some(Scalar::Ptr(Self::put_bytes(mem, s.as_bytes()))))
            }
            SYMBOL_MAP_NEW => {
                let (Scalar::I32(kk), Scalar::I32(vk)) = (args[1], args[2]) else {
                    panic!()
                };
                let id = self.alloc_id();
                self.maps.insert(id, (kk, vk, Vec::new()));
                Ok(Some(Scalar::Ptr(id)))
            }
            SYMBOL_MAP_PUT => {
                let (Scalar::Ptr(id), Scalar::I64(k), Scalar::I64(v)) = (args[1], args[2], args[3])
                else {
                    panic!()
                };
                let entries = &mut self.maps.get_mut(&id).unwrap().2;
                if let Some(e) = entries.iter_mut().find(|(ek, _)| *ek == k as u64) {
                    e.1 = v as u64;
                } else {
                    entries.push((k as u64, v as u64));
                }
                Ok(Some(Scalar::Ptr(id)))
            }
            SYMBOL_MAP_CONTAINS => {
                let (Scalar::Ptr(id), Scalar::I64(kp)) = (args[1], args[2]) else {
                    panic!()
                };
                let k = self.read_text(mem, kp as u64);
                let found = self.maps[&id]
                    .2
                    .iter()
                    .any(|(ek, _)| self.read_text(mem, *ek) == k);
                Ok(Some(Scalar::I8(i8::from(found))))
            }
            SYMBOL_MAP_GET => {
                let (Scalar::Ptr(id), Scalar::I64(kp)) = (args[1], args[2]) else {
                    panic!()
                };
                let k = self.read_text(mem, kp as u64);
                let v = self.maps[&id]
                    .2
                    .iter()
                    .find(|(ek, _)| self.read_text(mem, *ek) == k)
                    .map(|(_, ev)| *ev)
                    .unwrap_or(0);
                Ok(Some(Scalar::I64(v as i64)))
            }
            SYMBOL_MAP_KEYS => {
                let Scalar::Ptr(id) = args[1] else { panic!() };
                let ks: Vec<u64> = self.maps[&id].2.iter().map(|(k, _)| *k).collect();
                Ok(Some(Scalar::Ptr(self.mk_array(ks))))
            }
            SYMBOL_MAP_VALUES => {
                let Scalar::Ptr(id) = args[1] else { panic!() };
                let vs: Vec<u64> = self.maps[&id].2.iter().map(|(_, v)| *v).collect();
                Ok(Some(Scalar::Ptr(self.mk_array(vs))))
            }
            SYMBOL_SET_NEW => {
                let Scalar::I32(ek) = args[1] else { panic!() };
                let id = self.alloc_id();
                self.sets.insert(id, (ek, Vec::new()));
                Ok(Some(Scalar::Ptr(id)))
            }
            SYMBOL_SET_ADD => {
                let (Scalar::Ptr(id), Scalar::I64(e)) = (args[1], args[2]) else {
                    panic!()
                };
                let items = &mut self.sets.get_mut(&id).unwrap().1;
                if !items.contains(&(e as u64)) {
                    items.push(e as u64);
                }
                Ok(Some(Scalar::Ptr(id)))
            }
            SYMBOL_VALOR_IS => {
                let (Scalar::Ptr(p), Scalar::I32(cls)) = (args[1], args[2]) else {
                    panic!()
                };
                let cls = cls as u32;
                let ok = match self.vals.get(&p) {
                    Some(MockVal::Int(_)) => cls == VALOR_CLASS_NUMERUS,
                    Some(MockVal::Map(_)) => cls == VALOR_CLASS_TABULA,
                    _ => false,
                };
                Ok(Some(Scalar::I8(i8::from(ok))))
            }
            SYMBOL_VALOR_GET_I64_OR => {
                let (Scalar::Ptr(p), Scalar::I64(fb)) = (args[1], args[2]) else {
                    panic!()
                };
                let v = match self.vals.get(&p) {
                    Some(MockVal::Int(n)) => *n,
                    _ => fb,
                };
                Ok(Some(Scalar::I64(v)))
            }
            SYMBOL_VALOR_GET_ARRAY_OR => {
                let (_, Scalar::Ptr(fb)) = (args[1], args[2]) else {
                    panic!()
                };
                Ok(Some(Scalar::Ptr(fb)))
            }
            SYMBOL_VALOR_GET_MAP_OR => {
                let (Scalar::Ptr(p), Scalar::Ptr(fb)) = (args[1], args[2]) else {
                    panic!()
                };
                match self.vals.get(&p).cloned() {
                    Some(MockVal::Map(entries)) => {
                        let id = self.alloc_id();
                        let pairs = entries
                            .into_iter()
                            .map(|(k, v)| (Self::put_text(mem, &k), self.mk_val(v)))
                            .collect();
                        self.maps.insert(id, (0, 0, pairs));
                        Ok(Some(Scalar::Ptr(id)))
                    }
                    _ => Ok(Some(Scalar::Ptr(fb))),
                }
            }
            SYMBOL_INSTANS_FROM_VALOR => {
                let (Scalar::Ptr(p), Scalar::I32(prec)) = (args[1], args[2]) else {
                    panic!()
                };
                match self.vals.get(&p).cloned() {
                    Some(MockVal::Text(s)) if s.contains('T') && s.ends_with('Z') => {
                        let id = self.alloc_id();
                        self.instants.insert(id, (s, prec));
                        self.last_struct_ins_ptr = Some(id);
                        Ok(Some(Scalar::Ptr(id)))
                    }
                    _ => Ok(Some(Scalar::Ptr(0))),
                }
            }
            SYMBOL_TRAP => {
                let Scalar::Ptr(p) = args[1] else { panic!() };
                let msg = self.read_text(mem, p);
                self.traps.push(msg);
                Err(TrapKind::ConversionFailed)
            }
            SYMBOL_TRAP_CONVERSION_STATUS => {
                let (Scalar::I64(st), Scalar::Ptr(p)) = (args[1], args[4]) else {
                    panic!()
                };
                self.err_status = Some(st);
                let msg = if p == 0 {
                    "<conversion-trap>".to_owned()
                } else {
                    self.read_text(mem, p)
                };
                self.traps.push(msg);
                Err(TrapKind::ConversionFailed)
            }
            other => panic!("unexpected import: {other}"),
        }
    }
}

#[test]
fn bytes_to_u16_u32_le_be_and_ragged_recovery() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let u8_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
    let list_u8 = MirType::semantic(types.intern(Type::Array(u8_ty)));
    let bytes_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Bytes)));
    let u16_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U16));
    let list_u16 = MirType::semantic(types.intern(Type::Array(u16_ty)));
    let u32_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U32));
    let list_u32 = MirType::semantic(types.intern(Type::Array(u32_ty)));
    let le = interner.intern("le");
    let be = interner.intern("be");

    // list<u8> -> Bytes -> list<u16> via le
    let prog_le = lower_decode(
        &types,
        &interner,
        mk_fn(
            vec![param(0, list_u8)],
            vec![local(1, bytes_ty), local(2, list_u16)],
            vec![
                mk_convert(
                    MirPlace::local(MirLocalId(1)),
                    place(0),
                    list_u8,
                    bytes_ty,
                    vec![],
                    None,
                ),
                mk_convert(
                    MirPlace::local(MirLocalId(2)),
                    place(1),
                    bytes_ty,
                    list_u16,
                    vec![le],
                    None,
                ),
            ],
            Some(place(2)),
            list_u16,
        ),
    );
    let mut host = RegroupHost::new();
    let raw = host.mk_array(vec![1, 2, 3, 4]);
    let out = run_decoded(&prog_le, &[Scalar::Ptr(raw)], &mut host);
    let Outcome::Returned(vs) = out else {
        panic!("unexpected: {out:?}");
    };
    let Scalar::Ptr(h) = vs[0] else {
        panic!("expected ptr, got {:?}", vs[0]);
    };
    assert_eq!(host.arrays[&h], vec![0x0201, 0x0403]);

    // list<u8> -> Bytes -> list<u16> via be
    let prog_be = lower_decode(
        &types,
        &interner,
        mk_fn(
            vec![param(0, list_u8)],
            vec![local(1, bytes_ty), local(2, list_u16)],
            vec![
                mk_convert(
                    MirPlace::local(MirLocalId(1)),
                    place(0),
                    list_u8,
                    bytes_ty,
                    vec![],
                    None,
                ),
                mk_convert(
                    MirPlace::local(MirLocalId(2)),
                    place(1),
                    bytes_ty,
                    list_u16,
                    vec![be],
                    None,
                ),
            ],
            Some(place(2)),
            list_u16,
        ),
    );
    let out = run_decoded(&prog_be, &[Scalar::Ptr(raw)], &mut host);
    let Outcome::Returned(vs) = out else {
        panic!("unexpected: {out:?}");
    };
    let Scalar::Ptr(h) = vs[0] else {
        panic!("expected ptr, got {:?}", vs[0]);
    };
    assert_eq!(host.arrays[&h], vec![0x0102, 0x0304]);

    // Ragged length with recovery (`|01 02 03 04 05| ↦ list<u32> via be ⊥ fallback`)
    let prog_rag = lower_decode(
        &types,
        &interner,
        mk_fn(
            vec![param(0, list_u8), param(1, list_u32)],
            vec![local(2, bytes_ty), local(3, list_u32)],
            vec![
                mk_convert(
                    MirPlace::local(MirLocalId(2)),
                    place(0),
                    list_u8,
                    bytes_ty,
                    vec![],
                    None,
                ),
                mk_convert(
                    MirPlace::local(MirLocalId(3)),
                    place(2),
                    bytes_ty,
                    list_u32,
                    vec![be],
                    Some(place(1)),
                ),
            ],
            Some(place(3)),
            list_u32,
        ),
    );
    let bad_raw = host.mk_array(vec![1, 2, 3, 4, 5]);
    let fb = host.mk_array(vec![7]);
    let out = run_decoded(
        &prog_rag,
        &[Scalar::Ptr(bad_raw), Scalar::Ptr(fb)],
        &mut host,
    );
    let Outcome::Returned(vs) = out else {
        panic!("unexpected: {out:?}");
    };
    let Scalar::Ptr(h) = vs[0] else {
        panic!("expected ptr, got {:?}", vs[0]);
    };
    assert_eq!(host.arrays[&h], vec![7]);

    // Ragged length on error channel returns Err
    let err_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::String)));
    let prog_err = lower_decode(
        &types,
        &interner,
        mk_fn_with_err(
            vec![param(0, list_u8)],
            vec![local(1, bytes_ty), local(2, list_u32)],
            vec![
                mk_convert(
                    MirPlace::local(MirLocalId(1)),
                    place(0),
                    list_u8,
                    bytes_ty,
                    vec![],
                    None,
                ),
                mk_convert(
                    MirPlace::local(MirLocalId(2)),
                    place(1),
                    bytes_ty,
                    list_u32,
                    vec![le],
                    None,
                ),
            ],
            Some(place(2)),
            list_u32,
            Some(err_ty),
        ),
    );
    // Verify `prog_err` lowers with an error-channel signature `(arena, src, err_out) -> (res, is_err)`
    // and stores `"bits list length mismatch"` on ragged input.
    let err_slot = {
        let mut p = prog_err.clone();
        // Prepend a tiny wrapper function in LIR isn't needed — call `fn0` with a real stack slot
        // by appending a 1-block caller in the decoded LIR:
        let caller_id = radix_lir::FuncId(1);
        let slot_id = radix_lir::SlotId(0);
        let mut v = 0u32;
        let mut nv = || {
            let id = radix_lir::ValId(v);
            v += 1;
            id
        };
        let (va, vs, vsp, vr, ve, vt) = (nv(), nv(), nv(), nv(), nv(), nv());
        p.functions.push(radix_lir::Function {
            id: caller_id,
            name: "caller".to_owned(),
            sig: radix_lir::Sig {
                cc: radix_lir::CallConv::FaberFast,
                params: vec![radix_lir::Ty::Ptr, radix_lir::Ty::Ptr],
                rets: vec![radix_lir::Ty::I8, radix_lir::Ty::Ptr],
            },
            section: None,
            slots: vec![radix_lir::StackSlot {
                id: slot_id,
                kind: radix_lir::SlotKind::Local,
                size: 8,
                align: 8,
            }],
            blocks: vec![radix_lir::Block {
                id: radix_lir::BlockId(0),
                hint: radix_lir::BlockHint::Normal,
                params: vec![(va, radix_lir::Ty::Ptr), (vs, radix_lir::Ty::Ptr)],
                insts: vec![
                    radix_lir::Inst {
                        results: vec![(vsp, radix_lir::Ty::Ptr)],
                        op: radix_lir::Op::StackAddr(slot_id),
                    },
                    radix_lir::Inst {
                        results: vec![(vr, radix_lir::Ty::Ptr), (ve, radix_lir::Ty::I8)],
                        op: radix_lir::Op::Call {
                            func: p.functions[0].id,
                            args: vec![va, vs, vsp],
                        },
                    },
                    radix_lir::Inst {
                        results: vec![(vt, radix_lir::Ty::Ptr)],
                        op: radix_lir::Op::Load {
                            addr: vsp,
                            offset: 0,
                            ty: radix_lir::Ty::Ptr,
                            flags: radix_lir::MemFlags::natural(),
                        },
                    },
                ],
                term: radix_lir::Term::Return { vals: vec![ve, vt] },
            }],
        });
        let checked = validate(&p).expect("wrapper validates");
        let out = run(
            &checked,
            caller_id,
            &[Scalar::Ptr(0xDEAD_0000), Scalar::Ptr(bad_raw)],
            &mut host,
        )
        .expect("caller run succeeds");
        match out {
            Outcome::Returned(vs) => vs,
            other => panic!("expected error-channel return, got {other:?}"),
        }
    };
    assert_eq!(
        err_slot[0],
        Scalar::I8(1),
        "expected err flag 1, got {err_slot:?}"
    );
    assert!(matches!(err_slot[1], Scalar::Ptr(p) if p != 0));
}

#[test]
fn bytes_f32_roundtrip_preserves_nan_payloads() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let u8_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
    let list_u8 = MirType::semantic(types.intern(Type::Array(u8_ty)));
    let bytes_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Bytes)));
    let f32_ty = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let list_f32 = MirType::semantic(types.intern(Type::Array(f32_ty)));
    let le = interner.intern("le");

    let prog_rt = lower_decode(
        &types,
        &interner,
        mk_fn(
            vec![param(0, list_u8)],
            vec![
                local(1, bytes_ty),
                local(2, list_f32),
                local(3, bytes_ty),
                local(4, list_u8),
            ],
            vec![
                mk_convert(
                    MirPlace::local(MirLocalId(1)),
                    place(0),
                    list_u8,
                    bytes_ty,
                    vec![],
                    None,
                ),
                mk_convert(
                    MirPlace::local(MirLocalId(2)),
                    place(1),
                    bytes_ty,
                    list_f32,
                    vec![le],
                    None,
                ),
                mk_convert(
                    MirPlace::local(MirLocalId(3)),
                    place(2),
                    list_f32,
                    bytes_ty,
                    vec![le],
                    None,
                ),
                mk_convert(
                    MirPlace::local(MirLocalId(4)),
                    place(3),
                    bytes_ty,
                    list_u8,
                    vec![],
                    None,
                ),
            ],
            Some(place(4)),
            list_u8,
        ),
    );
    let payload: Vec<u64> = [
        0x01u8, 0x00, 0x80, 0x7f, // signaling NaN
        0x01, 0x00, 0xc0, 0x7f, // quiet NaN with payload
        0x00, 0x00, 0xa0, 0xff, // negative NaN with payload
        0x00, 0x00, 0x00, 0x80, // -0.0
        0x01, 0x00, 0x00, 0x00, // smallest subnormal
        0x00, 0x00, 0x80, 0xff, // -inf
    ]
    .into_iter()
    .map(u64::from)
    .collect();
    let mut host = RegroupHost::new();
    let raw = host.mk_array(payload.clone());
    let out = run_decoded(&prog_rt, &[Scalar::Ptr(raw)], &mut host);
    let Outcome::Returned(vs) = out else {
        panic!("unexpected: {out:?}");
    };
    let Scalar::Ptr(h) = vs[0] else {
        panic!("expected ptr, got {:?}", vs[0]);
    };
    assert_eq!(host.arrays[&h], payload);
}

#[test]
fn u32_list_to_bounded_bytes_overflow_recovers() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let u8_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
    let list_u8 = MirType::semantic(types.intern(Type::Array(u8_ty)));
    let u32_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U32));
    let list_u32 = MirType::semantic(types.intern(Type::Array(u32_ty)));
    let cap4 = types.intern_index(IndexExpr::Literal(4));
    let bbytes4 = MirType::semantic(types.intern(Type::BoundedBytes { capacity: cap4 }));
    let be = interner.intern("be");

    let prog = lower_decode(
        &types,
        &interner,
        mk_fn(
            vec![param(0, list_u32), param(1, list_u8)],
            vec![local(2, bbytes4), local(3, bbytes4), local(4, list_u8)],
            vec![
                mk_convert(
                    MirPlace::local(MirLocalId(2)),
                    place(1),
                    list_u8,
                    bbytes4,
                    vec![],
                    None,
                ),
                mk_convert(
                    MirPlace::local(MirLocalId(3)),
                    place(0),
                    list_u32,
                    bbytes4,
                    vec![be],
                    Some(place(2)),
                ),
                mk_convert(
                    MirPlace::local(MirLocalId(4)),
                    place(3),
                    bbytes4,
                    list_u8,
                    vec![],
                    None,
                ),
            ],
            Some(place(4)),
            list_u8,
        ),
    );
    let mut host = RegroupHost::new();
    let ok_src = host.mk_array(vec![0x0102_0304]);
    let big_src = host.mk_array(vec![1, 2]);
    let fb = host.mk_array(vec![0xAA]);

    let ok_out = run_decoded(&prog, &[Scalar::Ptr(ok_src), Scalar::Ptr(fb)], &mut host);
    let Outcome::Returned(vs) = ok_out else {
        panic!("unexpected: {ok_out:?}");
    };
    let Scalar::Ptr(h) = vs[0] else {
        panic!("expected ptr, got {:?}", vs[0]);
    };
    assert_eq!(host.arrays[&h], vec![1, 2, 3, 4]);

    let ovf_out = run_decoded(&prog, &[Scalar::Ptr(big_src), Scalar::Ptr(fb)], &mut host);
    let Outcome::Returned(vs) = ovf_out else {
        panic!("unexpected: {ovf_out:?}");
    };
    let Scalar::Ptr(h) = vs[0] else {
        panic!("expected ptr, got {:?}", vs[0]);
    };
    assert_eq!(host.arrays[&h], vec![0xAA]);
}

#[test]
fn eight_bit_endian_clause_is_noop() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let u8_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
    let list_u8 = MirType::semantic(types.intern(Type::Array(u8_ty)));
    let bytes_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Bytes)));
    let le = interner.intern("le");
    let be = interner.intern("be");

    let prog = lower_decode(
        &types,
        &interner,
        mk_fn(
            vec![param(0, list_u8)],
            vec![local(1, bytes_ty), local(2, bytes_ty), local(3, list_u8)],
            vec![
                mk_convert(
                    MirPlace::local(MirLocalId(1)),
                    place(0),
                    list_u8,
                    bytes_ty,
                    vec![le],
                    None,
                ),
                mk_convert(
                    MirPlace::local(MirLocalId(2)),
                    place(1),
                    bytes_ty,
                    bytes_ty,
                    vec![be],
                    None,
                ),
                mk_convert(
                    MirPlace::local(MirLocalId(3)),
                    place(2),
                    bytes_ty,
                    list_u8,
                    vec![],
                    None,
                ),
            ],
            Some(place(3)),
            list_u8,
        ),
    );
    let mut host = RegroupHost::new();
    let src = host.mk_array(vec![7, 8]);
    let out = run_decoded(&prog, &[Scalar::Ptr(src)], &mut host);
    let Outcome::Returned(vs) = out else {
        panic!("unexpected: {out:?}");
    };
    let Scalar::Ptr(h) = vs[0] else {
        panic!("expected ptr, got {:?}", vs[0]);
    };
    assert_eq!(host.arrays[&h], vec![7, 8]);
}

#[test]
fn bytes_to_ascii_valid_and_invalid_rejected() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let u8_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
    let list_u8 = MirType::semantic(types.intern(Type::Array(u8_ty)));
    let bytes_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Bytes)));
    let ascii_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Ascii)));

    let prog = lower_decode(
        &types,
        &interner,
        mk_fn(
            vec![param(0, list_u8)],
            vec![local(1, bytes_ty), local(2, ascii_ty)],
            vec![
                mk_convert(
                    MirPlace::local(MirLocalId(1)),
                    place(0),
                    list_u8,
                    bytes_ty,
                    vec![],
                    None,
                ),
                mk_convert(
                    MirPlace::local(MirLocalId(2)),
                    place(1),
                    bytes_ty,
                    ascii_ty,
                    vec![],
                    None,
                ),
            ],
            Some(place(2)),
            ascii_ty,
        ),
    );
    let mut host = RegroupHost::new();
    let ok = host.mk_array(vec![b'h' as u64, b'i' as u64]);
    let bad = host.mk_array(vec![0xFF]);

    let out_ok = run_decoded(&prog, &[Scalar::Ptr(ok)], &mut host);
    let Outcome::Returned(vs) = out_ok else {
        panic!("unexpected: {out_ok:?}");
    };
    let Scalar::Ptr(ap) = vs[0] else {
        panic!("expected ptr, got {:?}", vs[0]);
    };
    assert_eq!(host.asciis[&ap], "hi");

    let out_bad = run_decoded(&prog, &[Scalar::Ptr(bad)], &mut host);
    assert!(
        matches!(out_bad, Outcome::Trapped { .. }),
        "got {out_bad:?}"
    );
    assert_eq!(
        host.traps.last().map(String::as_str),
        Some("list<b8> to ascii conversion failed")
    );
}

#[test]
fn valor_struct_instant_valid_and_recovery() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let def = DefId(42);
    let f_when = interner.intern("when");
    let ins_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Instant)));
    let struct_ty = MirType::semantic(types.intern(Type::Struct(def)));
    let val_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Value)));

    let prog = lower_decode_ctx(
        &types,
        &interner,
        mk_fn(
            vec![param(0, val_ty), param(1, struct_ty)],
            vec![local(2, struct_ty)],
            vec![mk_convert(
                MirPlace::local(MirLocalId(2)),
                place(0),
                val_ty,
                struct_ty,
                vec![],
                Some(place(1)),
            )],
            Some(place(2)),
            struct_ty,
        ),
        |ctx| {
            let mut fm = HashMap::default();
            fm.insert(f_when, ins_ty);
            ctx.struct_fields.insert(def, fm);
            ctx.struct_field_order.insert(def, vec![f_when]);
        },
    );
    let mut host = RegroupHost::new();
    let valid_v = host.mk_val(MockVal::Map(vec![(
        "when".to_owned(),
        MockVal::Text("1979-05-27T07:32:00Z".to_owned()),
    )]));
    let invalid_v = host.mk_val(MockVal::Map(vec![(
        "when".to_owned(),
        MockVal::Text("not-a-time".to_owned()),
    )]));
    let fb_ptr = 0x99_0000u64;

    let out_ok = run_decoded(
        &prog,
        &[Scalar::Ptr(valid_v), Scalar::Ptr(fb_ptr)],
        &mut host,
    );
    let Outcome::Returned(vs) = out_ok else {
        panic!("unexpected: {out_ok:?}");
    };
    let Scalar::Ptr(sp) = vs[0] else {
        panic!("expected ptr, got {:?}", vs[0]);
    };
    assert_ne!(sp, fb_ptr);
    let ins_p = host.last_struct_ins_ptr.expect("instans_from_valor called");
    assert_eq!(
        host.instants.get(&ins_p),
        Some(&(
            "1979-05-27T07:32:00Z".to_owned(),
            INSTANS_PRECISION_SECONDS as i32
        ))
    );

    let out_bad = run_decoded(
        &prog,
        &[Scalar::Ptr(invalid_v), Scalar::Ptr(fb_ptr)],
        &mut host,
    );
    let Outcome::Returned(vs_bad) = out_bad else {
        panic!("unexpected: {out_bad:?}");
    };
    let Scalar::Ptr(sp_bad) = vs_bad[0] else {
        panic!("expected ptr, got {:?}", vs_bad[0]);
    };
    assert_eq!(sp_bad, fb_ptr);
    let _ = (host.last_fb_ptr, host.last_err);
}

#[test]
fn valor_struct_missing_collection_defaults_list_map_set() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let def = DefId(99);
    let f_items = interner.intern("items");
    let f_index = interner.intern("index");
    let f_keys = interner.intern("keys");
    let int_id = types.intern(Type::Primitive(Primitive::Int));
    let str_id = types.intern(Type::Primitive(Primitive::String));
    let list_ty = MirType::semantic(types.intern(Type::Array(int_id)));
    let map_ty = MirType::semantic(types.intern(Type::Map(str_id, int_id)));
    let set_ty = MirType::semantic(types.intern(Type::Set(int_id)));
    let struct_ty = MirType::semantic(types.intern(Type::Struct(def)));
    let val_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Value)));

    let prog = lower_decode_ctx(
        &types,
        &interner,
        mk_fn(
            vec![param(0, val_ty)],
            vec![local(1, struct_ty)],
            vec![mk_convert(
                MirPlace::local(MirLocalId(1)),
                place(0),
                val_ty,
                struct_ty,
                vec![],
                None,
            )],
            Some(place(1)),
            struct_ty,
        ),
        |ctx| {
            let mut fm = HashMap::default();
            fm.insert(f_items, list_ty);
            fm.insert(f_index, map_ty);
            fm.insert(f_keys, set_ty);
            ctx.struct_fields.insert(def, fm);
            ctx.struct_field_order
                .insert(def, vec![f_items, f_index, f_keys]);
        },
    );
    let mut host = RegroupHost::new();
    let empty_v = host.mk_val(MockVal::Map(vec![("unused".to_owned(), MockVal::Int(0))]));
    let out = run_decoded(&prog, &[Scalar::Ptr(empty_v)], &mut host);
    assert!(matches!(out, Outcome::Returned(_)));
    assert!(host.arrays.values().any(Vec::is_empty));
    assert!(
        host.maps
            .values()
            .any(|(kk, vk, e)| *kk != 0 && *vk != 0 && e.is_empty()),
        "expected empty map with non-zero key/val tags, got {:?}",
        host.maps
    );
    assert!(
        host.sets.values().any(|(ek, e)| *ek != 0 && e.is_empty()),
        "expected empty set with non-zero elem tag, got {:?}",
        host.sets
    );
}

#[test]
fn bytes_to_i8_sign_extends_and_roundtrips() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let u8_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
    let i8_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8));
    let list_u8 = MirType::semantic(types.intern(Type::Array(u8_ty)));
    let list_i8 = MirType::semantic(types.intern(Type::Array(i8_ty)));
    let bytes_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Bytes)));

    let prog = lower_decode(
        &types,
        &interner,
        mk_fn(
            vec![param(0, list_u8)],
            vec![local(1, bytes_ty), local(2, list_i8)],
            vec![
                mk_convert(
                    MirPlace::local(MirLocalId(1)),
                    place(0),
                    list_u8,
                    bytes_ty,
                    vec![],
                    None,
                ),
                mk_convert(
                    MirPlace::local(MirLocalId(2)),
                    place(1),
                    bytes_ty,
                    list_i8,
                    vec![],
                    None,
                ),
            ],
            Some(place(2)),
            list_i8,
        ),
    );
    let mut host = RegroupHost::new();
    let src = host.mk_array(vec![0xFF, 0x80, 0x7F, 0x01]);
    let out = run_decoded(&prog, &[Scalar::Ptr(src)], &mut host);
    let Outcome::Returned(vs) = out else {
        panic!("unexpected: {out:?}");
    };
    let Scalar::Ptr(h) = vs[0] else {
        panic!("expected ptr, got {:?}", vs[0]);
    };
    let signed: Vec<i64> = host.arrays[&h].iter().map(|&u| u as i64).collect();
    assert_eq!(signed, vec![-1, -128, 127, 1]);
}

fn ret_ptr(outcome: Outcome) -> u64 {
    match outcome {
        Outcome::Returned(vs) => match vs.as_slice() {
            [Scalar::Ptr(p)] => *p,
            other => panic!("expected single Ptr return, got {other:?}"),
        },
        other => panic!("expected Returned outcome, got {other:?}"),
    }
}

#[test]
fn numeric_list_to_float_list_converts_numerically() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i32_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));
    let f32_ty = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let list_i32 = MirType::semantic(types.intern(Type::Array(i32_ty)));
    let list_f32 = MirType::semantic(types.intern(Type::Array(f32_ty)));

    let program = mk_fn(
        vec![param(0, list_i32)],
        vec![local(1, list_f32)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            list_i32,
            list_f32,
            vec![],
            None,
        )],
        Some(place(1)),
        list_f32,
    );
    let decoded = lower_decode(&types, &interner, program);
    let mut host = RegroupHost::new();
    let src = host.mk_array(vec![(-1i32) as i64 as u64, 0, 42]);
    let out = ret_ptr(run_decoded(&decoded, &[Scalar::Ptr(src)], &mut host));
    let got: Vec<f32> = host.arrays[&out]
        .iter()
        .map(|w| f32::from_bits(*w as u32))
        .collect();
    assert_eq!(got, vec![-1.0f32, 0.0, 42.0]);
}

#[test]
fn list_widening_narrowing_and_ranged_conversion() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i32_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));
    let i64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64));
    let list_i32 = MirType::semantic(types.intern(Type::Array(i32_ty)));
    let list_i64 = MirType::semantic(types.intern(Type::Array(i64_ty)));
    let ranged_2_4 = MirType::semantic(types.intern(Type::RangedArray {
        element: i64_ty,
        min: 2,
        max: Some(4),
    }));

    let sat_i32 = types.intern(Type::SaturatingWord(NumericWidth::I32));
    let list_sat_i32 = MirType::semantic(types.intern(Type::Array(sat_i32)));
    let sat_prog = mk_fn(
        vec![param(0, list_i64)],
        vec![local(1, list_sat_i32)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            list_i64,
            list_sat_i32,
            vec![],
            None,
        )],
        Some(place(1)),
        list_sat_i32,
    );
    let sat_lir = lower_decode(&types, &interner, sat_prog);
    let mut sat_host = RegroupHost::new();
    let src = sat_host.mk_array(vec![
        (i64::from(i32::MAX) + 1) as u64,
        (i64::from(i32::MIN) - 1) as u64,
        42,
    ]);
    let out = ret_ptr(run_decoded(&sat_lir, &[Scalar::Ptr(src)], &mut sat_host));
    assert_eq!(
        sat_host.arrays[&out]
            .iter()
            .map(|w| *w as i64)
            .collect::<Vec<_>>(),
        vec![i64::from(i32::MAX), i64::from(i32::MIN), 42]
    );

    // Widening: list<i32> -> list<i64>
    let widen_prog = mk_fn(
        vec![param(0, list_i32)],
        vec![local(1, list_i64)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            list_i32,
            list_i64,
            vec![],
            None,
        )],
        Some(place(1)),
        list_i64,
    );
    let widen_lir = lower_decode(&types, &interner, widen_prog);
    let mut host = RegroupHost::new();
    let src = host.mk_array(vec![(-5i32) as i64 as u64, 7, 123456]);
    let w_out = ret_ptr(run_decoded(&widen_lir, &[Scalar::Ptr(src)], &mut host));
    let vals: Vec<i64> = host.arrays[&w_out].iter().map(|w| *w as i64).collect();
    assert_eq!(vals, vec![-5, 7, 123456]);

    // Narrowing with recovery: list<i64> -> list<i32> ⊥ fb
    let narrow_prog = mk_fn(
        vec![param(0, list_i64), param(1, list_i32)],
        vec![local(2, list_i32)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(2)),
            place(0),
            list_i64,
            list_i32,
            vec![],
            Some(place(1)),
        )],
        Some(place(2)),
        list_i32,
    );
    let narrow_lir = lower_decode(&types, &interner, narrow_prog);
    let fb = host.mk_array(vec![99]);
    let ok_src = host.mk_array(vec![10, (-20i64) as u64]);
    let n_ok = ret_ptr(run_decoded(
        &narrow_lir,
        &[Scalar::Ptr(ok_src), Scalar::Ptr(fb)],
        &mut host,
    ));
    assert_eq!(
        host.arrays[&n_ok]
            .iter()
            .map(|w| *w as i64)
            .collect::<Vec<_>>(),
        vec![10, -20]
    );
    let bad_src = host.mk_array(vec![(i64::from(i32::MAX) + 1) as u64]);
    let n_fb = ret_ptr(run_decoded(
        &narrow_lir,
        &[Scalar::Ptr(bad_src), Scalar::Ptr(fb)],
        &mut host,
    ));
    assert_eq!(n_fb, fb);

    // Ranged conversion: list<i64> -> list<i64, [2..4]> ⊥ fb
    let ranged_prog = mk_fn(
        vec![param(0, list_i64), param(1, ranged_2_4)],
        vec![local(2, ranged_2_4)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(2)),
            place(0),
            list_i64,
            ranged_2_4,
            vec![],
            Some(place(1)),
        )],
        Some(place(2)),
        ranged_2_4,
    );
    let ranged_lir = lower_decode(&types, &interner, ranged_prog);
    let r_fb = host.mk_array(vec![0, 0]);
    let r_ok_src = host.mk_array(vec![1, 2, 3]);
    let r_ok = ret_ptr(run_decoded(
        &ranged_lir,
        &[Scalar::Ptr(r_ok_src), Scalar::Ptr(r_fb)],
        &mut host,
    ));
    assert_eq!(host.arrays[&r_ok], vec![1, 2, 3]);
    let r_short = host.mk_array(vec![1]);
    let r_rec = ret_ptr(run_decoded(
        &ranged_lir,
        &[Scalar::Ptr(r_short), Scalar::Ptr(r_fb)],
        &mut host,
    ));
    assert_eq!(r_rec, r_fb);
}

#[test]
fn list_to_queue_stack_and_bounded_set_convert() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int_ty = types.intern(Type::Primitive(Primitive::Int));
    let list_int = MirType::semantic(types.intern(Type::Array(int_ty)));
    let queue_int = MirType::semantic(types.intern(Type::Queue(int_ty)));
    let cap2 = types.intern_index(IndexExpr::Literal(2));
    let bstack_int = MirType::semantic(types.intern(Type::BoundedStack {
        element: int_ty,
        capacity: cap2,
    }));
    let b_arr = MirType::semantic(types.intern(Type::BoundedArray {
        element: int_ty,
        capacity: cap2,
    }));
    let set_int = MirType::semantic(types.intern(Type::Set(int_ty)));

    // list<int> -> queue<int> preserves carrier order and creates a distinct copy
    let q_prog = mk_fn(
        vec![param(0, list_int)],
        vec![local(1, queue_int)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            list_int,
            queue_int,
            vec![],
            None,
        )],
        Some(place(1)),
        queue_int,
    );
    let q_lir = lower_decode(&types, &interner, q_prog);
    let mut host = RegroupHost::new();
    let src = host.mk_array(vec![1, 2, 3]);
    let qh = ret_ptr(run_decoded(&q_lir, &[Scalar::Ptr(src)], &mut host));
    assert_ne!(qh, src, "list -> queue must copy without aliasing source");
    assert_eq!(host.arrays[&qh], vec![1, 2, 3]);

    // list<int> -> BoundedStack<int, 2> triggers recovery when len > 2
    let bs_prog = mk_fn(
        vec![param(0, list_int), param(1, bstack_int)],
        vec![local(2, bstack_int)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(2)),
            place(0),
            list_int,
            bstack_int,
            vec![],
            Some(place(1)),
        )],
        Some(place(2)),
        bstack_int,
    );
    let bs_lir = lower_decode(&types, &interner, bs_prog);
    let fb = host.mk_array(vec![7, 8]);
    let bs_rec = ret_ptr(run_decoded(
        &bs_lir,
        &[Scalar::Ptr(src), Scalar::Ptr(fb)],
        &mut host,
    ));
    assert_eq!(bs_rec, fb);

    // BoundedArray<int, 2> -> Set<int> calls list_to_set
    let set_prog = mk_fn(
        vec![param(0, b_arr)],
        vec![local(1, set_int)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            b_arr,
            set_int,
            vec![],
            None,
        )],
        Some(place(1)),
        set_int,
    );
    let set_lir = lower_decode(&types, &interner, set_prog);
    assert!(set_lir.imports.iter().any(|i| i.name == SYMBOL_LIST_TO_SET));
}

#[test]
fn int_and_u8_convert_to_ascii_decimal() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Int)));
    let u8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8)));
    let ascii_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Ascii)));

    for (src_ty, arg, want) in [(int_ty, Scalar::I64(42), "42"), (u8_ty, Scalar::I8(7), "7")] {
        let prog = mk_fn(
            vec![param(0, src_ty)],
            vec![local(1, ascii_ty)],
            vec![mk_convert(
                MirPlace::local(MirLocalId(1)),
                place(0),
                src_ty,
                ascii_ty,
                vec![],
                None,
            )],
            Some(place(1)),
            ascii_ty,
        );
        let decoded = lower_decode(&types, &interner, prog);
        let mut host = RegroupHost::new();
        let ap = ret_ptr(run_decoded(&decoded, &[arg], &mut host));
        assert_eq!(host.asciis[&ap], want);
    }
}

#[test]
fn option_valor_converts_to_int_and_option_int() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let val_id = types.intern(Type::Primitive(Primitive::Value));
    let int_id = types.intern(Type::Primitive(Primitive::Int));
    let opt_val = MirType::semantic(types.intern(Type::Option(val_id)));
    let int_ty = MirType::semantic(int_id);
    let opt_int = MirType::semantic(types.intern(Type::Option(int_id)));

    // Option<Value> -> int with recovery on None / wrong kind
    let prog = mk_fn(
        vec![param(0, opt_val), param(1, int_ty)],
        vec![local(2, int_ty)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(2)),
            place(0),
            opt_val,
            int_ty,
            vec![],
            Some(place(1)),
        )],
        Some(place(2)),
        int_ty,
    );
    let decoded = lower_decode(&types, &interner, prog);
    assert!(decoded.imports.iter().any(|i| i.name == SYMBOL_VALOR_NIHIL));

    // Option<Value> -> Option<int> validates and lowers cleanly
    let opt_prog = mk_fn(
        vec![param(0, opt_val)],
        vec![local(1, opt_int)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            opt_val,
            opt_int,
            vec![],
            None,
        )],
        Some(place(1)),
        opt_int,
    );
    let opt_decoded = lower_decode(&types, &interner, opt_prog);
    assert!(
        opt_decoded
            .imports
            .iter()
            .any(|i| i.name == SYMBOL_VALOR_GET_I64_OR)
    );

    // Option<Value> -> Option<int> with recovery on Some("not_an_int") and None -> None
    let opt_rec_prog = mk_fn(
        vec![param(0, opt_val), param(1, opt_int)],
        vec![local(2, opt_int)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(2)),
            place(0),
            opt_val,
            opt_int,
            vec![],
            Some(place(1)),
        )],
        Some(place(2)),
        opt_int,
    );
    let opt_rec_decoded = lower_decode(&types, &interner, opt_rec_prog);
    let run_opt_rec = |tag_in: i8, vp_in: u64, fb_tag: i8, fb_val: i64, host: &mut RegroupHost| {
        let mut p = opt_rec_decoded.clone();
        let target_id = p.functions[0].id;
        let caller_id = radix_lir::FuncId(target_id.0 + 1);
        let mk_v = radix_lir::ValId;
        let (arena, v_tag, v_vp, v_fbt, v_fbv) = (mk_v(0), mk_v(1), mk_v(2), mk_v(3), mk_v(4));
        let (s_in, s_fb, s_out) = (
            radix_lir::SlotId(0),
            radix_lir::SlotId(1),
            radix_lir::SlotId(2),
        );
        let (a_in, a_fb, a_out, r_tag, r_val) = (mk_v(5), mk_v(6), mk_v(7), mk_v(8), mk_v(9));
        let mk_slot = |id| radix_lir::StackSlot {
            id,
            kind: radix_lir::SlotKind::Local,
            size: 16,
            align: 8,
        };
        let store = |addr, offset, val| radix_lir::Inst {
            results: vec![],
            op: radix_lir::Op::Store {
                addr,
                offset,
                val,
                flags: radix_lir::MemFlags::natural(),
            },
        };
        let saddr = |res, slot| radix_lir::Inst {
            results: vec![(res, radix_lir::Ty::Ptr)],
            op: radix_lir::Op::StackAddr(slot),
        };
        let ret_ptr_mode = !p.functions[0].sig.rets.is_empty();
        let (call_res, call_args, load_base) = if ret_ptr_mode {
            (
                vec![(a_out, radix_lir::Ty::Ptr)],
                vec![arena, a_in, a_fb],
                a_out,
            )
        } else {
            (vec![], vec![arena, a_in, a_fb, a_out], a_out)
        };
        let mut insts = vec![saddr(a_in, s_in), saddr(a_fb, s_fb)];
        if !ret_ptr_mode {
            insts.push(saddr(a_out, s_out));
        }
        insts.extend([
            store(a_in, 0, v_tag),
            store(a_in, 8, v_vp),
            store(a_fb, 0, v_fbt),
            store(a_fb, 8, v_fbv),
            radix_lir::Inst {
                results: call_res,
                op: radix_lir::Op::Call {
                    func: target_id,
                    args: call_args,
                },
            },
            radix_lir::Inst {
                results: vec![(r_tag, radix_lir::Ty::I8)],
                op: radix_lir::Op::Load {
                    addr: load_base,
                    offset: 0,
                    ty: radix_lir::Ty::I8,
                    flags: radix_lir::MemFlags::natural(),
                },
            },
            radix_lir::Inst {
                results: vec![(r_val, radix_lir::Ty::I64)],
                op: radix_lir::Op::Load {
                    addr: load_base,
                    offset: 8,
                    ty: radix_lir::Ty::I64,
                    flags: radix_lir::MemFlags::natural(),
                },
            },
        ]);
        p.functions.push(radix_lir::Function {
            id: caller_id,
            name: "wrap_opt_rec".to_owned(),
            sig: radix_lir::Sig {
                cc: radix_lir::CallConv::FaberFast,
                params: vec![
                    radix_lir::Ty::Ptr,
                    radix_lir::Ty::I8,
                    radix_lir::Ty::Ptr,
                    radix_lir::Ty::I8,
                    radix_lir::Ty::I64,
                ],
                rets: vec![radix_lir::Ty::I8, radix_lir::Ty::I64],
            },
            section: None,
            slots: vec![mk_slot(s_in), mk_slot(s_fb), mk_slot(s_out)],
            blocks: vec![radix_lir::Block {
                id: radix_lir::BlockId(0),
                hint: radix_lir::BlockHint::Normal,
                params: vec![
                    (arena, radix_lir::Ty::Ptr),
                    (v_tag, radix_lir::Ty::I8),
                    (v_vp, radix_lir::Ty::Ptr),
                    (v_fbt, radix_lir::Ty::I8),
                    (v_fbv, radix_lir::Ty::I64),
                ],
                insts,
                term: radix_lir::Term::Return {
                    vals: vec![r_tag, r_val],
                },
            }],
        });
        let checked = validate(&p).expect("wrapper validates");
        match run(
            &checked,
            caller_id,
            &[
                Scalar::Ptr(0xDEAD_0000),
                Scalar::I8(tag_in),
                Scalar::Ptr(vp_in),
                Scalar::I8(fb_tag),
                Scalar::I64(fb_val),
            ],
            host,
        )
        .expect("oracle run")
        {
            Outcome::Returned(vs) => vs,
            other => panic!("expected Returned, got {other:?}"),
        }
    };
    let mut host = RegroupHost::new();
    let bad_vp = host.mk_val(MockVal::Text("not_an_int".to_owned()));
    let good_vp = host.mk_val(MockVal::Int(42));
    // Some("not_an_int") -> recovery Some(77), NOT overwritten by uninitialized `out`
    assert_eq!(
        run_opt_rec(1, bad_vp, 1, 77, &mut host),
        vec![Scalar::I8(1), Scalar::I64(77)]
    );
    // Some(42) -> Some(42)
    assert_eq!(
        run_opt_rec(1, good_vp, 1, 77, &mut host),
        vec![Scalar::I8(1), Scalar::I64(42)]
    );
    // None -> None (zeroed)
    assert_eq!(
        run_opt_rec(0, 0, 1, 77, &mut host),
        vec![Scalar::I8(0), Scalar::I64(0)]
    );

    // Option<Value> -> Option<list<int>> validates cleanly and passes 2 non-arena args
    let list_int = MirType::semantic(types.intern(Type::Array(int_id)));
    let opt_list_int = MirType::semantic(types.intern(Type::Option(list_int.semantic_id())));
    let opt_list_prog = mk_fn(
        vec![param(0, opt_val)],
        vec![local(1, opt_list_int)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            opt_val,
            opt_list_int,
            vec![],
            None,
        )],
        Some(place(1)),
        opt_list_int,
    );
    let opt_list_decoded = lower_decode(&types, &interner, opt_list_prog);
    assert!(
        opt_list_decoded
            .imports
            .iter()
            .any(|i| i.name == SYMBOL_VALOR_GET_ARRAY_OR)
    );
}

#[test]
fn list_text_converts_to_bounded_text_1_and_argsort_works() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let str_id = types.intern(Type::Primitive(Primitive::String));
    let one = types.intern_index(IndexExpr::Literal(1));
    let str1_id = types.intern(Type::BoundedString { capacity: one });
    let list_str = MirType::semantic(types.intern(Type::Array(str_id)));
    let list_str1 = MirType::semantic(types.intern(Type::Array(str1_id)));

    let c_prog = mk_fn(
        vec![param(0, list_str)],
        vec![local(1, list_str1)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            list_str,
            list_str1,
            vec![],
            None,
        )],
        Some(place(1)),
        list_str1,
    );
    let c_decoded = lower_decode(&types, &interner, c_prog);
    assert!(
        c_decoded
            .imports
            .iter()
            .any(|i| i.name == SYMBOL_TEXT_LENGTH)
    );

    // list<int>.argsort(desc) stable on ties and preserves source
    let int_id = types.intern(Type::Primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Bool)));
    let list_int = MirType::semantic(types.intern(Type::Array(int_id)));
    let a_prog = mk_fn(
        vec![param(0, list_int), param(1, bool_ty)],
        vec![local(2, list_int)],
        vec![MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(radix_mir::MirCollectionOp::Argsort),
                    args: vec![place(0), place(1)],
                    return_ty: list_int,
                },
            },
            span: span(),
        }],
        Some(place(2)),
        list_int,
    );
    let a_decoded = lower_decode(&types, &interner, a_prog);
    let mut host = RegroupHost::new();
    let src = host.mk_array(vec![30, 10, 20, 10]);
    let asc = ret_ptr(run_decoded(
        &a_decoded,
        &[Scalar::Ptr(src), Scalar::I8(0)],
        &mut host,
    ));
    assert_eq!(host.arrays[&asc], vec![1, 3, 2, 0]);
    let desc = ret_ptr(run_decoded(
        &a_decoded,
        &[Scalar::Ptr(src), Scalar::I8(1)],
        &mut host,
    ));
    assert_eq!(host.arrays[&desc], vec![0, 2, 1, 3]);
    assert_eq!(host.arrays[&src], vec![30, 10, 20, 10]);

    // list<int>.topk(k, desc) lowers cleanly and validates against decoded LIR
    let tup_ty = MirType::semantic(types.intern(Type::Tuple(vec![
        list_int.semantic_id(),
        list_int.semantic_id(),
    ])));
    let int_ty = MirType::semantic(int_id);
    let t_prog = mk_fn(
        vec![param(0, list_int), param(1, int_ty), param(2, bool_ty)],
        vec![local(3, tup_ty)],
        vec![MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(3))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(radix_mir::MirCollectionOp::TopK),
                    args: vec![place(0), place(1), place(2)],
                    return_ty: tup_ty,
                },
            },
            span: span(),
        }],
        None,
        MirType::semantic(types.intern(Type::Primitive(Primitive::Void))),
    );
    let _t_decoded = lower_decode(&types, &interner, t_prog);
}
