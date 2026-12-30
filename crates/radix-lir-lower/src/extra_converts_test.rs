//! Decoded-LIR oracle tests for `extra_converts.rs`:
//! 1. Same-width `Bits <-> Float / Int` with recovery
//! 2. `String / Ascii -> Bool` (active locale words + `text_from_ascii`)
//! 3. `Int / u64 / Inf -> BoundedAscii { capacity } via hex|bin|oct`
//! 4. Text <-> `list<b8|b16|b32>` (UTF-8 / UTF-16 / UTF-32 encode & decode)
//! 5. `list<T> <-> BoundedArray` & `BoundedArray -> BoundedArray`
//! 6. `Bytes <-> list<b8>` & scalar endian read/write (`via le|be`)
//! 7. `Handle(Value)` (`valor`) extraction without `recovery` / bounded checks

use crate::*;
use radix_abi::{
    SYMBOL_ARENA_ALLOC, SYMBOL_ARRAY_GET, SYMBOL_ARRAY_LENGTH, SYMBOL_ARRAY_NEW, SYMBOL_ARRAY_PUSH,
    SYMBOL_ASCII_FROM_TEXT, SYMBOL_BOUNDED_ARRAY_TRAP, SYMBOL_F16_FROM_BITS, SYMBOL_F16_TO_BITS,
    SYMBOL_INF_INT, SYMBOL_INF_NEGATIVE, SYMBOL_INF_PACK, SYMBOL_MAP_CONTAINS, SYMBOL_MAP_GET,
    SYMBOL_MAP_KEYS, SYMBOL_MAP_NEW, SYMBOL_MAP_PUT, SYMBOL_MAP_VALUES,
    SYMBOL_PARAM_FLOAT_FROM_BITS, SYMBOL_PARAM_FLOAT_TO_BITS, SYMBOL_TEXT_BYTE_LEN,
    SYMBOL_TEXT_BYTES_LIST, SYMBOL_TEXT_EQ, SYMBOL_TEXT_FROM_ASCII, SYMBOL_TEXT_FROM_BYTES,
    SYMBOL_TEXT_I1, SYMBOL_TEXT_LENGTH, SYMBOL_TRAP, SYMBOL_TRAP_CONVERSION_STATUS,
    SYMBOL_VALOR_GET_ARRAY_OR, SYMBOL_VALOR_GET_ASCII_OR, SYMBOL_VALOR_GET_F64_OR,
    SYMBOL_VALOR_GET_I1_OR, SYMBOL_VALOR_GET_I64_OR, SYMBOL_VALOR_GET_MAP, SYMBOL_VALOR_GET_MAP_OR,
    SYMBOL_VALOR_GET_OCTETI_OR, SYMBOL_VALOR_GET_TEXT_OR, SYMBOL_VALOR_IS, VALOR_CLASS_BIVALENS,
    VALOR_CLASS_FRACTUS, VALOR_CLASS_GENUS, VALOR_CLASS_LISTA, VALOR_CLASS_NIHIL,
    VALOR_CLASS_NUMERUS, VALOR_CLASS_TABULA, VALOR_CLASS_TEXTUS, VALUE_KIND_TEXT, VALUE_KIND_VALOR,
};
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{sexp, validate::validate};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
    MirConstant, MirConversion, MirConversionFlavor, MirFunction, MirFunctionId, MirInterner,
    MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirProgram,
    MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, ValidatedMir,
};
use radix_types::{BitsWidth, IndexExpr, NumericWidth, Primitive, Type, TypeTable};
use std::collections::HashMap;

fn span() -> Span {
    Span::default()
}

fn lower_decode(types: &TypeTable, interner: &Interner, program: MirProgram) -> radix_lir::Program {
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(interner);
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("lower to LIR");
    validate(&lir).expect("LIR validates");
    let encoded = sexp::encode(&lir).to_string_pretty();
    let decoded = sexp::decode(&encoded).expect("decode LIR");
    validate(&decoded).expect("decoded LIR validates");
    decoded
}

fn run_decoded(prog: &radix_lir::Program, args: &[Scalar], host: &mut ExtraHost) -> Outcome {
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
            error_ty: None,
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
    Bool(i8),
    Int(i64),
    BigInt,
    Float(f64),
    Text(String),
    Bytes(Vec<u8>),
    List(Vec<u64>),
    Map(u64),
    Struct(u64),
}

struct ExtraHost {
    true_word: &'static str,
    false_word: &'static str,
    arrays: HashMap<u64, Vec<i64>>,
    infs: HashMap<u64, i64>,
    vals: HashMap<u64, MockVal>,
    maps: HashMap<u64, Vec<(i64, i64)>>,
    map_fallbacks: HashMap<u64, (i32, i32)>,
    next_id: u64,
    last_ascii: Option<String>,
    last_text: Option<String>,
    last_array: Option<Vec<i64>>,
    last_map_fb_kinds: Option<(i32, i32)>,
    map_new_calls: usize,
    traps: Vec<String>,
    saw_text_from_ascii: bool,
}

impl Default for ExtraHost {
    fn default() -> Self {
        Self {
            true_word: "true",
            false_word: "false",
            arrays: HashMap::new(),
            infs: HashMap::new(),
            vals: HashMap::new(),
            maps: HashMap::new(),
            map_fallbacks: HashMap::new(),
            next_id: 0x1000,
            last_ascii: None,
            last_text: None,
            last_array: None,
            last_map_fb_kinds: None,
            map_new_calls: 0,
            traps: Vec::new(),
            saw_text_from_ascii: false,
        }
    }
}

impl ExtraHost {
    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 16;
        id
    }

    fn put_text(&mut self, mem: &mut OracleMemory, s: &str) -> u64 {
        let b = s.as_bytes();
        let addr = mem.alloc_bytes(8 + b.len(), 8);
        mem.write(addr, &(b.len() as i64).to_le_bytes()).unwrap();
        if !b.is_empty() {
            mem.write(addr + 8, b).unwrap();
        }
        addr
    }

    fn read_text(mem: &OracleMemory, ptr: u64) -> String {
        let lb = mem.read(ptr, 8).expect("read len");
        let len = i64::from_le_bytes(lb.try_into().unwrap()) as usize;
        if len == 0 {
            return String::new();
        }
        String::from_utf8(mem.read(ptr + 8, len).unwrap().to_vec()).expect("utf8")
    }

    fn read_cstr(mem: &OracleMemory, ptr: u64) -> String {
        let mut out = Vec::new();
        for i in 0u64.. {
            let b = mem.read(ptr + i, 1).unwrap()[0];
            if b == 0 {
                break;
            }
            out.push(b);
        }
        String::from_utf8(out).expect("ascii")
    }

    fn read_bytes(mem: &OracleMemory, ptr: u64) -> Vec<u8> {
        let lb = mem.read(ptr, 8).unwrap();
        let len = i64::from_le_bytes(lb.try_into().unwrap()) as usize;
        if len == 0 {
            return Vec::new();
        }
        mem.read(ptr + 8, len).unwrap().to_vec()
    }

    fn put_array(&mut self, items: Vec<i64>) -> u64 {
        let id = self.alloc_id();
        self.arrays.insert(id, items);
        id
    }
}

impl RuntimeHost for ExtraHost {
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
                Ok(Some(Scalar::Ptr(mem.alloc_bytes(sz as usize, al as usize))))
            }
            SYMBOL_TEXT_I1 => {
                let Scalar::I8(b) = args[1] else { panic!() };
                let s = if b != 0 {
                    self.true_word
                } else {
                    self.false_word
                };
                Ok(Some(Scalar::Ptr(self.put_text(mem, s))))
            }
            SYMBOL_TEXT_EQ => {
                let (Scalar::Ptr(a), Scalar::Ptr(b)) = (args[1], args[2]) else {
                    panic!()
                };
                Ok(Some(Scalar::I8(i8::from(
                    Self::read_text(mem, a) == Self::read_text(mem, b),
                ))))
            }
            SYMBOL_TEXT_LENGTH => {
                let Scalar::Ptr(p) = args[1] else { panic!() };
                Ok(Some(Scalar::I64(
                    Self::read_text(mem, p).chars().count() as i64
                )))
            }
            SYMBOL_TEXT_BYTE_LEN => {
                let Scalar::Ptr(p) = args[1] else { panic!() };
                Ok(Some(Scalar::I64(Self::read_text(mem, p).len() as i64)))
            }
            SYMBOL_TEXT_FROM_ASCII => {
                self.saw_text_from_ascii = true;
                let Scalar::Ptr(p) = args[1] else { panic!() };
                let s = Self::read_cstr(mem, p);
                self.last_ascii = Some(s.clone());
                Ok(Some(Scalar::Ptr(self.put_text(mem, &s))))
            }
            SYMBOL_ASCII_FROM_TEXT => {
                let Scalar::Ptr(p) = args[1] else { panic!() };
                let s = Self::read_text(mem, p);
                self.last_ascii = Some(s.clone());
                let addr = mem.alloc_bytes(s.len() + 1, 1);
                if !s.is_empty() {
                    mem.write(addr, s.as_bytes()).unwrap();
                }
                mem.write(addr + s.len() as u64, &[0]).unwrap();
                Ok(Some(Scalar::Ptr(addr)))
            }
            SYMBOL_TEXT_FROM_BYTES => {
                let Scalar::Ptr(p) = args[1] else { panic!() };
                let s = String::from_utf8(Self::read_bytes(mem, p)).expect("valid utf8");
                self.last_text = Some(s.clone());
                Ok(Some(Scalar::Ptr(self.put_text(mem, &s))))
            }
            SYMBOL_TEXT_BYTES_LIST => {
                let Scalar::Ptr(p) = args[1] else { panic!() };
                let bytes: Vec<i64> = Self::read_text(mem, p).bytes().map(i64::from).collect();
                Ok(Some(Scalar::Ptr(self.put_array(bytes))))
            }
            SYMBOL_INF_INT => {
                let Scalar::I64(v) = args[1] else { panic!() };
                let id = self.alloc_id();
                self.infs.insert(id, v);
                Ok(Some(Scalar::Ptr(id)))
            }
            SYMBOL_INF_NEGATIVE => {
                let Scalar::Ptr(id) = args[1] else { panic!() };
                Ok(Some(Scalar::I8(i8::from(self.infs[&id] < 0))))
            }
            SYMBOL_INF_PACK => {
                let (Scalar::Ptr(id), Scalar::I64(w), Scalar::I32(r)) = (args[1], args[2], args[3])
                else {
                    panic!()
                };
                let v = self.infs[&id];
                if v < 0 {
                    return Ok(Some(Scalar::Ptr(0)));
                }
                let f = match r {
                    16 => format!("{v:x}"),
                    8 => format!("{v:o}"),
                    2 => format!("{v:b}"),
                    _ => panic!(),
                };
                if f.len() > w as usize {
                    return Ok(Some(Scalar::Ptr(0)));
                }
                let padded = format!("{f:0>width$}", width = w as usize);
                Ok(Some(Scalar::Ptr(self.put_text(mem, &padded))))
            }
            SYMBOL_ARRAY_NEW => {
                let id = self.put_array(Vec::new());
                self.last_array = Some(Vec::new());
                Ok(Some(Scalar::Ptr(id)))
            }
            SYMBOL_ARRAY_PUSH => {
                let (Scalar::Ptr(id), Scalar::I64(v)) = (args[1], args[2]) else {
                    panic!()
                };
                let arr = self.arrays.get_mut(&id).unwrap();
                arr.push(v);
                self.last_array = Some(arr.clone());
                Ok(Some(Scalar::Ptr(id)))
            }
            SYMBOL_ARRAY_LENGTH => {
                let Scalar::Ptr(id) = args[1] else { panic!() };
                Ok(Some(Scalar::I64(self.arrays[&id].len() as i64)))
            }
            SYMBOL_ARRAY_GET => {
                let (Scalar::Ptr(id), Scalar::I64(idx)) = (args[1], args[2]) else {
                    panic!()
                };
                Ok(Some(Scalar::I64(self.arrays[&id][idx as usize])))
            }
            SYMBOL_VALOR_IS => {
                let (Scalar::Ptr(id), Scalar::I32(cls)) = (args[1], args[2]) else {
                    panic!()
                };
                let ok = matches!(
                    (self.vals.get(&id), cls as u32),
                    (Some(MockVal::Nil), VALOR_CLASS_NIHIL)
                        | (Some(MockVal::Bool(_)), VALOR_CLASS_BIVALENS)
                        | (Some(MockVal::Int(_) | MockVal::BigInt), VALOR_CLASS_NUMERUS)
                        | (Some(MockVal::Float(_)), VALOR_CLASS_FRACTUS)
                        | (Some(MockVal::Text(_)), VALOR_CLASS_TEXTUS)
                        | (Some(MockVal::List(_)), VALOR_CLASS_LISTA)
                        | (Some(MockVal::Map(_)), VALOR_CLASS_TABULA)
                        | (Some(MockVal::Struct(_)), VALOR_CLASS_GENUS)
                );
                Ok(Some(Scalar::I8(i8::from(ok))))
            }
            SYMBOL_VALOR_GET_I64_OR => {
                let (Scalar::Ptr(id), Scalar::I64(fb)) = (args[1], args[2]) else {
                    panic!()
                };
                Ok(Some(Scalar::I64(match self.vals.get(&id) {
                    Some(MockVal::Int(n)) => *n,
                    _ => fb,
                })))
            }
            SYMBOL_VALOR_GET_F64_OR => {
                let (Scalar::Ptr(id), Scalar::F64(fb)) = (args[1], args[2]) else {
                    panic!()
                };
                Ok(Some(Scalar::F64(match self.vals.get(&id) {
                    Some(MockVal::Float(f)) => *f,
                    _ => fb,
                })))
            }
            SYMBOL_VALOR_GET_I1_OR => {
                let (Scalar::Ptr(id), Scalar::I8(fb)) = (args[1], args[2]) else {
                    panic!()
                };
                Ok(Some(Scalar::I8(match self.vals.get(&id) {
                    Some(MockVal::Bool(b)) => *b,
                    _ => fb,
                })))
            }
            SYMBOL_VALOR_GET_TEXT_OR => {
                let (Scalar::Ptr(id), Scalar::Ptr(fb)) = (args[1], args[2]) else {
                    panic!()
                };
                let p = match self.vals.get(&id).cloned() {
                    Some(MockVal::Text(s)) => self.put_text(mem, &s),
                    _ => fb,
                };
                Ok(Some(Scalar::Ptr(p)))
            }
            SYMBOL_VALOR_GET_ASCII_OR => {
                let (Scalar::Ptr(id), Scalar::Ptr(fb)) = (args[1], args[2]) else {
                    panic!()
                };
                let p = match self.vals.get(&id).cloned() {
                    Some(MockVal::Text(s)) if s.bytes().all(|b| b != 0 && b < 128) => {
                        let addr = mem.alloc_bytes(s.len() + 1, 1);
                        if !s.is_empty() {
                            mem.write(addr, s.as_bytes()).unwrap();
                        }
                        mem.write(addr + s.len() as u64, &[0]).unwrap();
                        addr
                    }
                    _ => fb,
                };
                Ok(Some(Scalar::Ptr(p)))
            }
            SYMBOL_VALOR_GET_OCTETI_OR => {
                let (Scalar::Ptr(id), Scalar::Ptr(fb)) = (args[1], args[2]) else {
                    panic!()
                };
                let p = match self.vals.get(&id).cloned() {
                    Some(MockVal::Bytes(b)) => {
                        let addr = mem.alloc_bytes(8 + b.len(), 8);
                        mem.write(addr, &(b.len() as i64).to_le_bytes()).unwrap();
                        if !b.is_empty() {
                            mem.write(addr + 8, &b).unwrap();
                        }
                        addr
                    }
                    _ => fb,
                };
                Ok(Some(Scalar::Ptr(p)))
            }
            SYMBOL_VALOR_GET_ARRAY_OR => {
                let (Scalar::Ptr(id), Scalar::Ptr(fb)) = (args[1], args[2]) else {
                    panic!()
                };
                let p = match self.vals.get(&id).cloned() {
                    Some(MockVal::List(items)) => {
                        self.put_array(items.into_iter().map(|v| v as i64).collect())
                    }
                    _ => fb,
                };
                Ok(Some(Scalar::Ptr(p)))
            }
            SYMBOL_MAP_NEW => {
                let (Scalar::I32(kk), Scalar::I32(vk)) = (args[1], args[2]) else {
                    panic!()
                };
                self.map_new_calls += 1;
                let id = self.alloc_id();
                self.map_fallbacks.insert(id, (kk, vk));
                self.maps.insert(id, Vec::new());
                Ok(Some(Scalar::Ptr(id)))
            }
            SYMBOL_MAP_PUT => {
                let (Scalar::Ptr(id), Scalar::I64(k), Scalar::I64(v)) = (args[1], args[2], args[3])
                else {
                    panic!()
                };
                let m = self.maps.entry(id).or_default();
                if let Some(slot) = m.iter_mut().find(|(ek, _)| *ek == k) {
                    slot.1 = v;
                } else {
                    m.push((k, v));
                }
                Ok(Some(Scalar::Ptr(id)))
            }
            SYMBOL_MAP_CONTAINS => {
                let (Scalar::Ptr(id), Scalar::I64(k)) = (args[1], args[2]) else {
                    panic!()
                };
                let k_txt = Self::read_text(mem, k as u64);
                let found = self.maps.get(&id).is_some_and(|m| {
                    m.iter().any(|(ek, _)| match self.vals.get(&(*ek as u64)) {
                        Some(MockVal::Text(s)) => s == &k_txt,
                        _ => Self::read_text(mem, *ek as u64) == k_txt,
                    })
                });
                Ok(Some(Scalar::I8(i8::from(found))))
            }
            SYMBOL_MAP_GET => {
                let (Scalar::Ptr(id), Scalar::I64(k)) = (args[1], args[2]) else {
                    panic!()
                };
                let k_txt = Self::read_text(mem, k as u64);
                let v = self.maps[&id]
                    .iter()
                    .find(|(ek, _)| match self.vals.get(&(*ek as u64)) {
                        Some(MockVal::Text(s)) => s == &k_txt,
                        _ => Self::read_text(mem, *ek as u64) == k_txt,
                    })
                    .expect("key present")
                    .1;
                Ok(Some(Scalar::I64(v)))
            }
            SYMBOL_MAP_KEYS => {
                let Scalar::Ptr(id) = args[1] else { panic!() };
                let ks: Vec<i64> = self
                    .maps
                    .get(&id)
                    .map(|m| m.iter().map(|(k, _)| *k).collect())
                    .unwrap_or_default();
                Ok(Some(Scalar::Ptr(self.put_array(ks))))
            }
            SYMBOL_MAP_VALUES => {
                let Scalar::Ptr(id) = args[1] else { panic!() };
                let vs: Vec<i64> = self
                    .maps
                    .get(&id)
                    .map(|m| m.iter().map(|(_, v)| *v).collect())
                    .unwrap_or_default();
                Ok(Some(Scalar::Ptr(self.put_array(vs))))
            }
            SYMBOL_VALOR_GET_MAP => {
                let (Scalar::Ptr(id), Scalar::I32(kk), Scalar::I32(vk)) =
                    (args[1], args[2], args[3])
                else {
                    panic!()
                };
                self.last_map_fb_kinds = Some((kk, vk));
                Ok(Some(Scalar::Ptr(match self.vals.get(&id) {
                    Some(MockVal::Map(m) | MockVal::Struct(m)) => *m,
                    _ => 0,
                })))
            }
            SYMBOL_VALOR_GET_MAP_OR => {
                let (Scalar::Ptr(id), Scalar::Ptr(fb)) = (args[1], args[2]) else {
                    panic!()
                };
                self.last_map_fb_kinds = self.map_fallbacks.get(&fb).copied();
                Ok(Some(Scalar::Ptr(match self.vals.get(&id) {
                    Some(MockVal::Map(m) | MockVal::Struct(m)) => *m,
                    _ => fb,
                })))
            }
            SYMBOL_F16_TO_BITS => {
                let Scalar::F64(f) = args[1] else { panic!() };
                Ok(Some(Scalar::I64(i64::from(mock_f64_to_f16_bits(f)))))
            }
            SYMBOL_F16_FROM_BITS => {
                let Scalar::I64(b) = args[1] else { panic!() };
                Ok(Some(Scalar::F64(mock_f16_bits_to_f64(b as u16))))
            }
            SYMBOL_PARAM_FLOAT_TO_BITS => {
                let Scalar::F64(f) = args[1] else { panic!() };
                Ok(Some(Scalar::I64(i64::from(
                    ((f as f32).to_bits() >> 16) as u16,
                ))))
            }
            SYMBOL_PARAM_FLOAT_FROM_BITS => {
                let Scalar::I64(b) = args[1] else { panic!() };
                Ok(Some(Scalar::F64(f64::from(f32::from_bits(
                    (b as u32) << 16,
                )))))
            }
            radix_abi::SYMBOL_VALOR_I64 => {
                let Scalar::I64(v) = args[1] else { panic!() };
                let id = self.alloc_id();
                self.vals.insert(id, MockVal::Int(v));
                Ok(Some(Scalar::Ptr(id)))
            }
            radix_abi::SYMBOL_VALOR_ARRAY => {
                let Scalar::Ptr(arr_id) = args[1] else {
                    panic!()
                };
                let items: Vec<u64> = self.arrays[&arr_id].iter().map(|&v| v as u64).collect();
                let id = self.alloc_id();
                self.vals.insert(id, MockVal::List(items));
                Ok(Some(Scalar::Ptr(id)))
            }
            radix_abi::SYMBOL_VALOR_MAP => {
                let Scalar::Ptr(map_id) = args[1] else {
                    panic!()
                };
                let id = self.alloc_id();
                self.vals.insert(id, MockVal::Map(map_id));
                Ok(Some(Scalar::Ptr(id)))
            }
            SYMBOL_TRAP | SYMBOL_BOUNDED_ARRAY_TRAP => {
                let Scalar::Ptr(p) = args[1] else { panic!() };
                self.traps.push(Self::read_text(mem, p));
                Ok(None)
            }
            SYMBOL_TRAP_CONVERSION_STATUS => Ok(None),
            other => panic!("unexpected import: {other}"),
        }
    }
}

#[test]
fn same_width_bits_float_and_int_with_recovery_bitcast_losslessly() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let b32_t = MirType::semantic(types.bits(BitsWidth::B32));
    let f32_t = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let b8_t = MirType::semantic(types.bits(BitsWidth::B8));
    let i8_t = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I8));

    let p = mk_fn(
        vec![param(0, b32_t), param(1, f32_t)],
        vec![local(2, f32_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(2)),
            place(0),
            b32_t,
            f32_t,
            vec![],
            Some(place(1)),
        )],
        Some(place(2)),
        f32_t,
    );
    let lir = lower_decode(&types, &interner, p);
    let mut host = ExtraHost::default();
    let out = run_decoded(
        &lir,
        &[Scalar::I32(0x7F80_0001_u32 as i32), Scalar::F32(0.0)],
        &mut host,
    );
    assert!(
        matches!(out, Outcome::Returned(v) if matches!(v.as_slice(), [Scalar::F32(f)] if f.to_bits() == 0x7F80_0001))
    );

    let p2 = mk_fn(
        vec![param(0, f32_t), param(1, b32_t)],
        vec![local(2, b32_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(2)),
            place(0),
            f32_t,
            b32_t,
            vec![],
            Some(place(1)),
        )],
        Some(place(2)),
        b32_t,
    );
    let lir2 = lower_decode(&types, &interner, p2);
    let out2 = run_decoded(&lir2, &[Scalar::F32(-0.0), Scalar::I32(0)], &mut host);
    assert!(
        matches!(out2, Outcome::Returned(v) if matches!(v.as_slice(), [Scalar::I32(x)] if (*x as u32) == 0x8000_0000))
    );

    let p3 = mk_fn(
        vec![param(0, b8_t), param(1, i8_t)],
        vec![local(2, i8_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(2)),
            place(0),
            b8_t,
            i8_t,
            vec![],
            Some(place(1)),
        )],
        Some(place(2)),
        i8_t,
    );
    let lir3 = lower_decode(&types, &interner, p3);
    assert_eq!(
        run_decoded(&lir3, &[Scalar::I8(-1), Scalar::I8(0)], &mut host),
        Outcome::Returned(vec![Scalar::I8(-1)])
    );
}

#[test]
fn text_and_ascii_to_bool_match_active_locale_words() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let t_lit = interner.intern("true");
    let f_lit = interner.intern("false");
    let bad_lit = interner.intern("salve");
    let str_t = MirType::semantic(types.primitive(Primitive::String));
    let ascii_t = MirType::semantic(types.primitive(Primitive::Ascii));
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));

    for (src, expect) in [
        (
            MirOperand::Constant(MirConstant::String(t_lit)),
            Outcome::Returned(vec![Scalar::I8(1)]),
        ),
        (
            MirOperand::Constant(MirConstant::String(f_lit)),
            Outcome::Returned(vec![Scalar::I8(0)]),
        ),
    ] {
        let p = mk_fn(
            vec![],
            vec![local(0, bool_t)],
            vec![mk_convert(
                MirPlace::local(MirLocalId(0)),
                src,
                str_t,
                bool_t,
                vec![],
                None,
            )],
            Some(place(0)),
            bool_t,
        );
        let lir = lower_decode(&types, &interner, p);
        assert_eq!(run_decoded(&lir, &[], &mut ExtraHost::default()), expect);
    }

    let p_bad = mk_fn(
        vec![],
        vec![local(0, bool_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(0)),
            MirOperand::Constant(MirConstant::String(bad_lit)),
            str_t,
            bool_t,
            vec![],
            None,
        )],
        Some(place(0)),
        bool_t,
    );
    let lir_bad = lower_decode(&types, &interner, p_bad);
    assert!(matches!(
        run_decoded(&lir_bad, &[], &mut ExtraHost::default()),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));

    // Ascii goes through `text_from_ascii`
    let p_asc = mk_fn(
        vec![],
        vec![local(0, bool_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(0)),
            MirOperand::Constant(MirConstant::Ascii(t_lit)),
            ascii_t,
            bool_t,
            vec![],
            Some(MirOperand::Constant(MirConstant::Bool(false))),
        )],
        Some(place(0)),
        bool_t,
    );
    let lir_asc = lower_decode(&types, &interner, p_asc);
    let mut host = ExtraHost::default();
    assert_eq!(
        run_decoded(&lir_asc, &[], &mut host),
        Outcome::Returned(vec![Scalar::I8(1)])
    );
    assert!(host.saw_text_from_ascii);
}

#[test]
fn int_u64_and_inf_pack_to_bounded_ascii() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let hex = interner.intern("hex");
    let bin = interner.intern("bin");
    let oct = interner.intern("oct");
    let fb = interner.intern("00");
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let u64_t = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
    let inf_t = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::Inf));
    let c2 = types.intern_index(IndexExpr::Literal(2));
    let c3 = types.intern_index(IndexExpr::Literal(3));
    let c8 = types.intern_index(IndexExpr::Literal(8));
    let c16 = types.intern_index(IndexExpr::Literal(16));
    let a2_t = MirType::semantic(types.intern(Type::BoundedAscii { capacity: c2 }));
    let a3_t = MirType::semantic(types.intern(Type::BoundedAscii { capacity: c3 }));
    let a8_t = MirType::semantic(types.intern(Type::BoundedAscii { capacity: c8 }));
    let a16_t = MirType::semantic(types.intern(Type::BoundedAscii { capacity: c16 }));
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));
    let str_t = MirType::semantic(types.primitive(Primitive::String));

    for (dst, hint, val, expect) in [
        (a2_t, hex, 255i64, "ff"),
        (a8_t, hex, 37, "00000025"),
        (a8_t, bin, 255, "11111111"),
        (a3_t, oct, 255, "377"),
    ] {
        let p = mk_fn(
            vec![param(0, i64_t)],
            vec![local(1, dst)],
            vec![mk_convert(
                MirPlace::local(MirLocalId(1)),
                place(0),
                i64_t,
                dst,
                vec![hint],
                None,
            )],
            Some(place(1)),
            dst,
        );
        let lir = lower_decode(&types, &interner, p);
        let mut host = ExtraHost::default();
        assert!(matches!(
            run_decoded(&lir, &[Scalar::I64(val)], &mut host),
            Outcome::Returned(_)
        ));
        assert_eq!(host.last_ascii.as_deref(), Some(expect));
    }

    // Negative / overflow recovery
    let p_rec = mk_fn(
        vec![param(0, i64_t)],
        vec![local(1, a2_t), local(2, bool_t)],
        vec![
            mk_convert(
                MirPlace::local(MirLocalId(1)),
                place(0),
                i64_t,
                a2_t,
                vec![hex],
                Some(MirOperand::Constant(MirConstant::Ascii(fb))),
            ),
            mk_convert(
                MirPlace::local(MirLocalId(2)),
                place(1),
                a2_t,
                bool_t,
                vec![],
                Some(MirOperand::Constant(MirConstant::Bool(false))),
            ),
        ],
        Some(place(2)),
        bool_t,
    );
    let lir_rec = lower_decode(&types, &interner, p_rec);
    for bad in [-1i64, 256] {
        let mut host = ExtraHost::default();
        let _ = run_decoded(&lir_rec, &[Scalar::I64(bad)], &mut host);
        assert_eq!(host.last_ascii.as_deref(), Some("00"));
    }

    // u64::MAX pure-LIR path (convert back via `text_from_ascii` to inspect string)
    let p_u64 = mk_fn(
        vec![param(0, u64_t)],
        vec![local(1, a16_t), local(2, str_t)],
        vec![
            mk_convert(
                MirPlace::local(MirLocalId(1)),
                place(0),
                u64_t,
                a16_t,
                vec![hex],
                None,
            ),
            mk_convert(
                MirPlace::local(MirLocalId(2)),
                place(1),
                a16_t,
                str_t,
                vec![],
                None,
            ),
        ],
        Some(place(2)),
        str_t,
    );
    let lir_u64 = lower_decode(&types, &interner, p_u64);
    let mut host = ExtraHost::default();
    assert!(matches!(
        run_decoded(&lir_u64, &[Scalar::I64(-1)], &mut host),
        Outcome::Returned(_)
    ));
    assert_eq!(host.last_ascii.as_deref(), Some("ffffffffffffffff"));

    // Inf -> BoundedAscii via hex is handed off by `inf_convert.rs` to `extra_converts.rs`.
    let p_inf = mk_fn(
        vec![param(0, inf_t)],
        vec![local(1, a2_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            inf_t,
            a2_t,
            vec![hex],
            None,
        )],
        Some(place(1)),
        a2_t,
    );
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(p_inf, ctx).expect("valid MIR");
    let lir_inf = lower_program(&validated).expect("inf -> ascii pack lowers");
    let checked = validate(&lir_inf).expect("LIR validates");
    let encoded = sexp::encode(&lir_inf).to_string_pretty();
    let decoded = sexp::decode(&encoded).expect("decode LIR");
    drop(checked);
    let mut host = ExtraHost::default();
    let inf_id = host.alloc_id();
    host.infs.insert(inf_id, 0xAB);
    assert!(matches!(
        run_decoded(&decoded, &[Scalar::Ptr(inf_id)], &mut host),
        Outcome::Returned(_)
    ));
    assert_eq!(host.last_ascii.as_deref(), Some("ab"));
}

#[test]
fn utf8_utf16_utf32_encode_decode_roundtrip_and_reject_invalid() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sample = "Aé€😀";
    let sample_sym = interner.intern(sample);
    let qmark = interner.intern("?");
    let str_t = MirType::semantic(types.primitive(Primitive::String));
    let b8_t = types.bits(BitsWidth::B8);
    let b16_t = types.bits(BitsWidth::B16);
    let b32_t = types.bits(BitsWidth::B32);
    let lb8_t = MirType::semantic(types.intern(Type::Array(b8_t)));
    let lb16_t = MirType::semantic(types.intern(Type::Array(b16_t)));
    let lb32_t = MirType::semantic(types.intern(Type::Array(b32_t)));

    for (list_t, expected_units) in [
        (lb16_t, vec![0x0041i64, 0x00E9, 0x20AC, 0xD83D, 0xDE00]),
        (lb32_t, vec![0x0041i64, 0x00E9, 0x20AC, 0x1F600]),
    ] {
        let p = mk_fn(
            vec![],
            vec![local(0, list_t), local(1, str_t)],
            vec![
                mk_convert(
                    MirPlace::local(MirLocalId(0)),
                    MirOperand::Constant(MirConstant::String(sample_sym)),
                    str_t,
                    list_t,
                    vec![],
                    None,
                ),
                mk_convert(
                    MirPlace::local(MirLocalId(1)),
                    place(0),
                    list_t,
                    str_t,
                    vec![],
                    Some(MirOperand::Constant(MirConstant::String(qmark))),
                ),
            ],
            Some(place(1)),
            str_t,
        );
        let lir = lower_decode(&types, &interner, p);
        let mut host = ExtraHost::default();
        assert!(matches!(
            run_decoded(&lir, &[], &mut host),
            Outcome::Returned(_)
        ));
        assert_eq!(host.last_array.as_deref(), Some(expected_units.as_slice()));
        assert_eq!(host.last_text.as_deref(), Some(sample));
    }

    // Invalid UTF-8, UTF-16, UTF-32 take recovery "?" (never reach `text_from_bytes`)
    for (list_t, bad_items) in [
        (lb8_t, vec![0xFFi64]),
        (lb8_t, vec![0xC0, 0xAF]),
        (lb8_t, vec![0xED, 0xA0, 0x80]),
        (lb16_t, vec![0xD800]),
        (lb16_t, vec![0xDC00]),
        (lb32_t, vec![0x11_0000]),
        (lb32_t, vec![0xD800]),
    ] {
        let p = mk_fn(
            vec![param(0, list_t)],
            vec![local(1, str_t)],
            vec![mk_convert(
                MirPlace::local(MirLocalId(1)),
                place(0),
                list_t,
                str_t,
                vec![],
                Some(MirOperand::Constant(MirConstant::String(qmark))),
            )],
            Some(place(1)),
            str_t,
        );
        let lir = lower_decode(&types, &interner, p);
        let mut host = ExtraHost::default();
        let id = host.put_array(bad_items);
        assert!(matches!(
            run_decoded(&lir, &[Scalar::Ptr(id)], &mut host),
            Outcome::Returned(_)
        ));
        assert!(
            host.last_text.is_none(),
            "invalid sequence must not call text_from_bytes"
        );
    }
}

#[test]
fn bounded_array_roundtrip_and_overflow_trap() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int_t = types.primitive(Primitive::Int);
    let list_t = MirType::semantic(types.intern(Type::Array(int_t)));
    let c8 = types.intern_index(IndexExpr::Literal(8));
    let c2 = types.intern_index(IndexExpr::Literal(2));
    let b8_t = MirType::semantic(types.intern(Type::BoundedArray {
        element: int_t,
        capacity: c8,
    }));
    let b2_t = MirType::semantic(types.intern(Type::BoundedArray {
        element: int_t,
        capacity: c2,
    }));

    let p = mk_fn(
        vec![param(0, list_t)],
        vec![local(1, b8_t), local(2, b2_t), local(3, list_t)],
        vec![
            mk_convert(
                MirPlace::local(MirLocalId(1)),
                place(0),
                list_t,
                b8_t,
                vec![],
                None,
            ),
            mk_convert(
                MirPlace::local(MirLocalId(2)),
                place(1),
                b8_t,
                b2_t,
                vec![],
                None,
            ),
            mk_convert(
                MirPlace::local(MirLocalId(3)),
                place(2),
                b2_t,
                list_t,
                vec![],
                None,
            ),
        ],
        Some(place(3)),
        list_t,
    );
    let lir = lower_decode(&types, &interner, p);
    let mut host = ExtraHost::default();
    let ok_id = host.put_array(vec![10, 20]);
    assert!(matches!(
        run_decoded(&lir, &[Scalar::Ptr(ok_id)], &mut host),
        Outcome::Returned(_)
    ));
    assert_eq!(host.last_array.as_deref(), Some(&[10, 20][..]));

    let big_id = host.put_array(vec![1, 2, 3]);
    assert!(matches!(
        run_decoded(&lir, &[Scalar::Ptr(big_id)], &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
}

#[test]
fn bytes_list_and_endian_scalar_pack_unpack() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let be = interner.intern("be");
    let le = interner.intern("le");
    let bytes_lit = b"\xde\xad\xbe\xef".to_vec();
    let short_lit = b"\x01\x02\x03".to_vec();
    let bytes_t = MirType::semantic(types.primitive(Primitive::Bytes));
    let b8_ty = types.bits(BitsWidth::B8);
    let lb8_t = MirType::semantic(types.intern(Type::Array(b8_ty)));
    let u16_t = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U16));
    let u32_t = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let f32_t = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));

    for (hint, expect) in [(be, 0xDEAD_BEEFu32 as i32), (le, 0xEFBE_ADDEu32 as i32)] {
        let p = mk_fn(
            vec![],
            vec![local(0, u32_t)],
            vec![mk_convert(
                MirPlace::local(MirLocalId(0)),
                MirOperand::Constant(MirConstant::Bytes(bytes_lit.clone())),
                bytes_t,
                u32_t,
                vec![hint],
                None,
            )],
            Some(place(0)),
            u32_t,
        );
        let lir = lower_decode(&types, &interner, p);
        assert_eq!(
            run_decoded(&lir, &[], &mut ExtraHost::default()),
            Outcome::Returned(vec![Scalar::I32(expect)])
        );
    }

    let p_short = mk_fn(
        vec![],
        vec![local(0, u32_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(0)),
            MirOperand::Constant(MirConstant::Bytes(short_lit)),
            bytes_t,
            u32_t,
            vec![be],
            Some(MirOperand::Constant(MirConstant::Int(99))),
        )],
        Some(place(0)),
        u32_t,
    );
    let lir_short = lower_decode(&types, &interner, p_short);
    assert_eq!(
        run_decoded(&lir_short, &[], &mut ExtraHost::default()),
        Outcome::Returned(vec![Scalar::I32(99)])
    );

    let p_wr = mk_fn(
        vec![param(0, u16_t)],
        vec![local(1, bytes_t), local(2, lb8_t)],
        vec![
            mk_convert(
                MirPlace::local(MirLocalId(1)),
                place(0),
                u16_t,
                bytes_t,
                vec![le],
                None,
            ),
            mk_convert(
                MirPlace::local(MirLocalId(2)),
                place(1),
                bytes_t,
                lb8_t,
                vec![],
                None,
            ),
        ],
        Some(place(2)),
        lb8_t,
    );
    let lir_wr = lower_decode(&types, &interner, p_wr);
    let mut host = ExtraHost::default();
    assert!(matches!(
        run_decoded(&lir_wr, &[Scalar::I16(258)], &mut host),
        Outcome::Returned(_)
    ));
    assert_eq!(host.last_array.as_deref(), Some(&[2, 1][..]));

    let p_f32 = mk_fn(
        vec![param(0, f32_t)],
        vec![local(1, lb8_t), local(2, f32_t)],
        vec![
            mk_convert(
                MirPlace::local(MirLocalId(1)),
                place(0),
                f32_t,
                lb8_t,
                vec![le],
                None,
            ),
            mk_convert(
                MirPlace::local(MirLocalId(2)),
                place(1),
                lb8_t,
                f32_t,
                vec![le],
                None,
            ),
        ],
        Some(place(2)),
        f32_t,
    );
    let lir_f32 = lower_decode(&types, &interner, p_f32);
    assert_eq!(
        run_decoded(&lir_f32, &[Scalar::F32(1.5)], &mut host),
        Outcome::Returned(vec![Scalar::F32(1.5)])
    );
}

#[test]
fn valor_extractions_without_recovery_and_bounded() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let no_ascii = interner.intern("no");
    let val_t = MirType::semantic(types.primitive(Primitive::Value));
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));
    let u8_t = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U8));
    let f64_t = MirType::semantic(types.primitive(Primitive::Float));
    let str_t = MirType::semantic(types.primitive(Primitive::String));
    let c2 = types.intern_index(IndexExpr::Literal(2));
    let c3 = types.intern_index(IndexExpr::Literal(3));
    let s2_t = MirType::semantic(types.intern(Type::BoundedString { capacity: c2 }));
    let a3_t = MirType::semantic(types.intern(Type::BoundedAscii { capacity: c3 }));
    let str_id = types.primitive(Primitive::String);
    let int_t = types.primitive(Primitive::Int);
    let map_t = MirType::semantic(types.intern(Type::Map(str_id, int_t)));

    let mut host = ExtraHost::default();
    let (vb, vi, vi_big, vf, vs, mp_raw, vm) = (
        host.alloc_id(),
        host.alloc_id(),
        host.alloc_id(),
        host.alloc_id(),
        host.alloc_id(),
        host.alloc_id(),
        host.alloc_id(),
    );
    host.vals.insert(vb, MockVal::Bool(1));
    host.vals.insert(vi, MockVal::Int(42));
    host.vals.insert(vi_big, MockVal::Int(300));
    host.vals.insert(vf, MockVal::Float(2.5));
    host.vals.insert(vs, MockVal::Text("hi".to_owned()));
    host.vals.insert(vm, MockVal::Map(mp_raw));

    let p_bool = mk_fn(
        vec![param(0, val_t)],
        vec![local(1, bool_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            val_t,
            bool_t,
            vec![],
            None,
        )],
        Some(place(1)),
        bool_t,
    );
    let lir_bool = lower_decode(&types, &interner, p_bool);
    assert_eq!(
        run_decoded(&lir_bool, &[Scalar::Ptr(vb)], &mut host),
        Outcome::Returned(vec![Scalar::I8(1)])
    );
    assert!(matches!(
        run_decoded(&lir_bool, &[Scalar::Ptr(vs)], &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
    assert_eq!(
        host.traps.last().map(String::as_str),
        Some("value to bool conversion failed")
    );

    let p_u8 = mk_fn(
        vec![param(0, val_t)],
        vec![local(1, u8_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            val_t,
            u8_t,
            vec![],
            None,
        )],
        Some(place(1)),
        u8_t,
    );
    let lir_u8 = lower_decode(&types, &interner, p_u8);
    assert_eq!(
        run_decoded(&lir_u8, &[Scalar::Ptr(vi)], &mut host),
        Outcome::Returned(vec![Scalar::I8(42)])
    );
    assert!(matches!(
        run_decoded(&lir_u8, &[Scalar::Ptr(vi_big)], &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));

    let p_f64 = mk_fn(
        vec![param(0, val_t)],
        vec![local(1, f64_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            val_t,
            f64_t,
            vec![],
            None,
        )],
        Some(place(1)),
        f64_t,
    );
    let lir_f64 = lower_decode(&types, &interner, p_f64);
    assert_eq!(
        run_decoded(&lir_f64, &[Scalar::Ptr(vf)], &mut host),
        Outcome::Returned(vec![Scalar::F64(2.5)])
    );

    let p_s2 = mk_fn(
        vec![param(0, val_t)],
        vec![local(1, s2_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            val_t,
            s2_t,
            vec![],
            None,
        )],
        Some(place(1)),
        s2_t,
    );
    let lir_s2 = lower_decode(&types, &interner, p_s2);
    assert!(matches!(
        run_decoded(&lir_s2, &[Scalar::Ptr(vs)], &mut host),
        Outcome::Returned(_)
    ));

    let p_a3 = mk_fn(
        vec![param(0, val_t)],
        vec![local(1, a3_t), local(2, str_t)],
        vec![
            mk_convert(
                MirPlace::local(MirLocalId(1)),
                place(0),
                val_t,
                a3_t,
                vec![],
                Some(MirOperand::Constant(MirConstant::Ascii(no_ascii))),
            ),
            mk_convert(
                MirPlace::local(MirLocalId(2)),
                place(1),
                a3_t,
                str_t,
                vec![],
                None,
            ),
        ],
        Some(place(2)),
        str_t,
    );
    let lir_a3 = lower_decode(&types, &interner, p_a3);
    let _ = run_decoded(&lir_a3, &[Scalar::Ptr(vs)], &mut host);
    assert_eq!(host.last_ascii.as_deref(), Some("no"));

    let p_map = mk_fn(
        vec![param(0, val_t)],
        vec![local(1, map_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            val_t,
            map_t,
            vec![],
            None,
        )],
        Some(place(1)),
        map_t,
    );
    let lir_map = lower_decode(&types, &interner, p_map);
    let Outcome::Returned(vals) = run_decoded(&lir_map, &[Scalar::Ptr(vm)], &mut host) else {
        panic!("expected returned map");
    };
    let Scalar::Ptr(out_mp) = vals[0] else {
        panic!("expected map ptr");
    };
    assert!(host.maps[&out_mp].is_empty());
    assert!(matches!(
        run_decoded(&lir_map, &[Scalar::Ptr(vi)], &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
}

#[test]
fn valor_ascii_bytes_map_normalization_and_ranged_scalar_guard() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let x_ascii = interner.intern("x");
    let val_t = MirType::semantic(types.primitive(Primitive::Value));
    let ascii_t = MirType::semantic(types.primitive(Primitive::Ascii));
    let str_t = MirType::semantic(types.primitive(Primitive::String));
    let bytes_t = MirType::semantic(types.primitive(Primitive::Bytes));
    let str_id = types.primitive(Primitive::String);
    let val_id = types.primitive(Primitive::Value);
    let map_val_t = MirType::semantic(types.intern(Type::Map(str_id, val_id)));
    let ranged_t = MirType::semantic(types.intern(Type::RangedInt {
        policy: radix_types::IntPolicy::Trapping,
        width: NumericWidth::I64,
        lo: 1,
        hi: 10,
    }));

    let mut host = ExtraHost::default();
    let (v_non_ascii, v_nul, v_ok_ascii, v_bytes, mp_raw, vm) = (
        host.alloc_id(),
        host.alloc_id(),
        host.alloc_id(),
        host.alloc_id(),
        host.alloc_id(),
        host.alloc_id(),
    );
    host.vals
        .insert(v_non_ascii, MockVal::Text("héllo".to_owned()));
    host.vals.insert(v_nul, MockVal::Text("a\0b".to_owned()));
    host.vals.insert(v_ok_ascii, MockVal::Text("ok".to_owned()));
    host.vals.insert(v_bytes, MockVal::Bytes(vec![7, 8]));
    host.vals.insert(vm, MockVal::Map(mp_raw));

    // Bug 2: `valor("héllo") ↦ ascii ⊥ "x"` and embedded NUL must reject via `valor_get_ascii_or`.
    let p_asc = mk_fn(
        vec![param(0, val_t)],
        vec![local(1, ascii_t), local(2, str_t)],
        vec![
            mk_convert(
                MirPlace::local(MirLocalId(1)),
                place(0),
                val_t,
                ascii_t,
                vec![],
                Some(MirOperand::Constant(MirConstant::Ascii(x_ascii))),
            ),
            mk_convert(
                MirPlace::local(MirLocalId(2)),
                place(1),
                ascii_t,
                str_t,
                vec![],
                None,
            ),
        ],
        Some(place(2)),
        str_t,
    );
    let lir_asc = lower_decode(&types, &interner, p_asc);
    for (id, expect) in [(v_non_ascii, "x"), (v_nul, "x"), (v_ok_ascii, "ok")] {
        let _ = run_decoded(&lir_asc, &[Scalar::Ptr(id)], &mut host);
        assert_eq!(host.last_ascii.as_deref(), Some(expect));
    }

    // Bonus: `valor -> bytes` via `valor_get_octeti_or`
    let p_bytes = mk_fn(
        vec![param(0, val_t)],
        vec![local(1, bytes_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            val_t,
            bytes_t,
            vec![],
            None,
        )],
        Some(place(1)),
        bytes_t,
    );
    let lir_bytes = lower_decode(&types, &interner, p_bytes);
    assert!(matches!(
        run_decoded(&lir_bytes, &[Scalar::Ptr(v_bytes)], &mut host),
        Outcome::Returned(_)
    ));
    assert!(matches!(
        run_decoded(&lir_bytes, &[Scalar::Ptr(v_ok_ascii)], &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));

    // Bug 1: `valor -> map<string, value>` must pass a typed empty fallback map to `valor_get_map_or`.
    let p_map_val = mk_fn(
        vec![param(0, val_t)],
        vec![local(1, map_val_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            val_t,
            map_val_t,
            vec![],
            None,
        )],
        Some(place(1)),
        map_val_t,
    );
    let lir_map_val = lower_decode(&types, &interner, p_map_val);
    host.last_map_fb_kinds = None;
    assert_eq!(
        run_decoded(&lir_map_val, &[Scalar::Ptr(vm)], &mut host),
        Outcome::Returned(vec![Scalar::Ptr(mp_raw)])
    );
    assert_eq!(
        host.last_map_fb_kinds,
        Some((VALUE_KIND_TEXT as i32, VALUE_KIND_VALOR as i32))
    );

    // Bug 3: `valor -> RangedInt` must decline rather than silently ignoring `[lo, hi]`.
    let p_ranged = mk_fn(
        vec![param(0, val_t)],
        vec![local(1, ranged_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            val_t,
            ranged_t,
            vec![],
            None,
        )],
        Some(place(1)),
        ranged_t,
    );
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(p_ranged, ctx).expect("valid MIR");
    assert!(
        lower_program(&validated).is_err(),
        "valor -> RangedInt must be declined instead of ignoring [lo, hi]"
    );
}

fn mock_f64_to_f16_bits(f: f64) -> u16 {
    let f32b = (f as f32).to_bits();
    let sign = ((f32b >> 16) & 0x8000) as u16;
    let exp = ((f32b >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = f32b & 0x007F_FFFF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

fn mock_f16_bits_to_f64(h: u16) -> f64 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        sign
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
    };
    f64::from(f32::from_bits(bits))
}

fn cv_fn(
    src_t: MirType,
    dst_t: MirType,
    ps: Vec<radix_lexer::Symbol>,
    rec: Option<MirOperand>,
) -> MirProgram {
    mk_fn(
        vec![param(0, src_t)],
        vec![local(1, dst_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            src_t,
            dst_t,
            ps,
            rec,
        )],
        Some(place(1)),
        dst_t,
    )
}

#[test]
fn wave7b_regression_bounded_bytes_and_valor_int_to_float() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let val_t = MirType::semantic(types.primitive(Primitive::Value));
    let f64_t = MirType::semantic(types.primitive(Primitive::Float));
    let f32_t = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let bytes_t = MirType::semantic(types.primitive(Primitive::Bytes));
    let b8_id = types.bits(BitsWidth::B8);
    let lb8_t = MirType::semantic(types.array(b8_id));
    let c8 = types.intern_index(IndexExpr::Literal(8));
    let bb8_t = MirType::semantic(types.intern(Type::BoundedBytes { capacity: c8 }));
    let c2 = types.intern_index(IndexExpr::Literal(2));
    let bb2_t = MirType::semantic(types.intern(Type::BoundedBytes { capacity: c2 }));

    // (a) Regression: Value -> Value with constant Bool arg must not hit expect_handle_ptr.
    let p_vv = mk_fn(
        vec![],
        vec![local(0, val_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(0)),
            MirOperand::Constant(MirConstant::Bool(true)),
            val_t,
            val_t,
            vec![],
            None,
        )],
        Some(place(0)),
        val_t,
    );
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let _ = lower_program(&ValidatedMir::new(p_vv, ctx).expect("valid MIR"));

    // (b) BoundedBytes: shorter than capacity succeeds (2 <= 8), overflow traps (3 > 2).
    let p_bb_ok = mk_fn(
        vec![param(0, bytes_t)],
        vec![local(1, bb8_t), local(2, lb8_t)],
        vec![
            mk_convert(
                MirPlace::local(MirLocalId(1)),
                place(0),
                bytes_t,
                bb8_t,
                vec![],
                None,
            ),
            mk_convert(
                MirPlace::local(MirLocalId(2)),
                place(1),
                bb8_t,
                lb8_t,
                vec![],
                None,
            ),
        ],
        Some(place(2)),
        lb8_t,
    );
    let _ = lower_decode(&types, &interner, p_bb_ok);
    let mut host = ExtraHost::default();
    let v_two = host.alloc_id();
    host.vals.insert(v_two, MockVal::Bytes(vec![0x61, 0x62]));
    let lir_vbb = lower_decode(&types, &interner, cv_fn(val_t, bb8_t, vec![], None));
    assert!(matches!(
        run_decoded(&lir_vbb, &[Scalar::Ptr(v_two)], &mut host),
        Outcome::Returned(_)
    ));
    let (a2, a3) = (
        host.put_array(vec![0x61, 0x62]),
        host.put_array(vec![0x61, 0x62, 0x63]),
    );
    let lir_lb_ok = lower_decode(&types, &interner, cv_fn(lb8_t, bb8_t, vec![], None));
    assert!(matches!(
        run_decoded(&lir_lb_ok, &[Scalar::Ptr(a2)], &mut host),
        Outcome::Returned(_)
    ));
    let lir_lb_ovf = lower_decode(&types, &interner, cv_fn(lb8_t, bb2_t, vec![], None));
    assert!(matches!(
        run_decoded(&lir_lb_ovf, &[Scalar::Ptr(a3)], &mut host),
        Outcome::Trapped { .. }
    ));

    // (c) valor(int) -> f64/f32 widen; out-of-i64-range NUMERUS fails via sentinel check.
    let (vi7, vbig) = (host.alloc_id(), host.alloc_id());
    host.vals.insert(vi7, MockVal::Int(7));
    host.vals.insert(vbig, MockVal::BigInt);
    for (ft, exp) in [(f64_t, Scalar::F64(7.0)), (f32_t, Scalar::F32(7.0))] {
        let lir = lower_decode(&types, &interner, cv_fn(val_t, ft, vec![], None));
        assert_eq!(
            run_decoded(&lir, &[Scalar::Ptr(vi7)], &mut host),
            Outcome::Returned(vec![exp])
        );
        assert!(matches!(
            run_decoded(&lir, &[Scalar::Ptr(vbig)], &mut host),
            Outcome::Trapped {
                kind: TrapKind::ConversionFailed,
                ..
            }
        ));
    }
}

#[test]
fn wave7b_via_code_and_half_float_endian() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let (code, le, be, fb_q) = (
        interner.intern("code"),
        interner.intern("le"),
        interner.intern("be"),
        interner.intern("?"),
    );
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let b8_id = types.bits(BitsWidth::B8);
    let b8_t = MirType::semantic(b8_id);
    let c1 = types.intern_index(IndexExpr::Literal(1));
    let s1_t = MirType::semantic(types.intern(Type::BoundedString { capacity: c1 }));
    let a1_t = MirType::semantic(types.intern(Type::BoundedAscii { capacity: c1 }));

    // (d) via code: Kelvin u(8490), long s u(383), surrogate/OOB fallback, ascii[1] > 127 fallback, raw bits declined.
    let lir_sc = lower_decode(
        &types,
        &interner,
        cv_fn(
            i64_t,
            s1_t,
            vec![code],
            Some(MirOperand::Constant(MirConstant::String(fb_q))),
        ),
    );
    let mut host = ExtraHost::default();
    let _ = run_decoded(&lir_sc, &[Scalar::I64(8490)], &mut host);
    assert_eq!(host.last_text.as_deref(), Some("\u{212A}"));
    let _ = run_decoded(&lir_sc, &[Scalar::I64(383)], &mut host);
    assert_eq!(host.last_text.as_deref(), Some("\u{017F}"));
    host.last_text = None;
    let _ = run_decoded(&lir_sc, &[Scalar::I64(0xD800)], &mut host);
    assert_eq!(host.last_text, None);
    let _ = run_decoded(&lir_sc, &[Scalar::I64(0x11_0000)], &mut host);
    assert_eq!(host.last_text, None);

    let lir_ac = lower_decode(
        &types,
        &interner,
        cv_fn(
            i64_t,
            a1_t,
            vec![code],
            Some(MirOperand::Constant(MirConstant::Ascii(fb_q))),
        ),
    );
    let _ = run_decoded(&lir_ac, &[Scalar::I64(65)], &mut host);
    assert_eq!(host.last_ascii.as_deref(), Some("A"));
    host.last_ascii = None;
    let _ = run_decoded(&lir_ac, &[Scalar::I64(128)], &mut host);
    assert_eq!(host.last_ascii, None);

    let mut bctx = MirValidationContext::new(&types);
    bctx.interner = MirInterner::Borrowed(&interner);
    let b8_lir = lower_program(
        &ValidatedMir::new(cv_fn(b8_t, s1_t, vec![code], None), bctx).expect("valid MIR"),
    )
    .expect("falls back to text_bits formatting");
    assert!(
        b8_lir
            .imports
            .iter()
            .all(|i| i.name != SYMBOL_TEXT_FROM_BYTES),
        "raw bits must not be routed through xconv_int_to_char"
    );

    // (f1) half-float f16 & bf16 endian round-trip LE & BE.
    let lb8_t = MirType::semantic(types.array(b8_id));
    let f16_t = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F16));
    let bf16_t = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::BF16));
    for (ht, order, expected) in [
        (f16_t, le, [0x00, 0x3e]),
        (f16_t, be, [0x3e, 0x00]),
        (bf16_t, le, [0xc0, 0x3f]),
        (bf16_t, be, [0x3f, 0xc0]),
    ] {
        let p_rt = mk_fn(
            vec![param(0, ht)],
            vec![local(1, lb8_t), local(2, ht)],
            vec![
                mk_convert(
                    MirPlace::local(MirLocalId(1)),
                    place(0),
                    ht,
                    lb8_t,
                    vec![order],
                    None,
                ),
                mk_convert(
                    MirPlace::local(MirLocalId(2)),
                    place(1),
                    lb8_t,
                    ht,
                    vec![order],
                    None,
                ),
            ],
            Some(place(2)),
            ht,
        );
        let lir_rt = lower_decode(&types, &interner, p_rt);
        let mut h = ExtraHost::default();
        assert_eq!(
            run_decoded(&lir_rt, &[Scalar::F64(1.5)], &mut h),
            Outcome::Returned(vec![Scalar::F64(1.5)])
        );
        assert_eq!(h.last_array.as_deref(), Some(&expected[..]));
    }
}

#[test]
fn wave7b_valor_list_map_and_genus() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let (k_id, k_count, k_note, k_child) = (
        interner.intern("id"),
        interner.intern("count"),
        interner.intern("note"),
        interner.intern("child"),
    );
    let val_t = MirType::semantic(types.primitive(Primitive::Value));
    let json_t = MirType::semantic(types.primitive(Primitive::Json));
    let str_id = types.primitive(Primitive::String);
    let i64_id = types.primitive(Primitive::Int);
    let f64_id = types.primitive(Primitive::Float);
    let opt_i64_id = types.intern(Type::Option(i64_id));
    let c2 = types.intern_index(IndexExpr::Literal(2));
    let s2_id = types.intern(Type::BoundedString { capacity: c2 });
    let li64_t = MirType::semantic(types.array(i64_id));
    let lf64_t = MirType::semantic(types.array(f64_id));
    let rng_t = MirType::semantic(types.ranged_array(i64_id, 2, Some(3)));
    let ls2_t = MirType::semantic(types.array(s2_id));
    let mi64_t = MirType::semantic(types.map(str_id, i64_id));
    let mf64_t = MirType::semantic(types.map(str_id, f64_id));

    let mut host = ExtraHost::default();
    let (vi10, vs_bad, vs_ab, vs_abc) = (
        host.alloc_id(),
        host.alloc_id(),
        host.alloc_id(),
        host.alloc_id(),
    );
    host.vals.insert(vi10, MockVal::Int(10));
    host.vals.insert(vs_bad, MockVal::Text("wrong".into()));
    host.vals.insert(vs_ab, MockVal::Text("ab".into()));
    host.vals.insert(vs_abc, MockVal::Text("abc".into()));
    let (vl1, vl2, vl4, vl_bad) = (
        host.alloc_id(),
        host.alloc_id(),
        host.alloc_id(),
        host.alloc_id(),
    );
    host.vals.insert(vl1, MockVal::List(vec![vi10]));
    host.vals.insert(vl2, MockVal::List(vec![vi10, vi10]));
    host.vals
        .insert(vl4, MockVal::List(vec![vi10, vi10, vi10, vi10]));
    host.vals.insert(vl_bad, MockVal::List(vec![vi10, vs_bad]));
    let (vls_ok, vls_bad) = (host.alloc_id(), host.alloc_id());
    host.vals.insert(vls_ok, MockVal::List(vec![vs_ab]));
    host.vals.insert(vls_bad, MockVal::List(vec![vs_abc]));

    // (e1) valor -> list<int>, list<float>, RangedArray[2..=3], nested BoundedString[2].
    let lir_li = lower_decode(&types, &interner, cv_fn(val_t, li64_t, vec![], None));
    assert!(matches!(
        run_decoded(&lir_li, &[Scalar::Ptr(vl2)], &mut host),
        Outcome::Returned(_)
    ));
    assert_eq!(host.last_array.as_deref(), Some(&[10, 10][..]));
    assert!(matches!(
        run_decoded(&lir_li, &[Scalar::Ptr(vl_bad)], &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
    let lir_lf = lower_decode(&types, &interner, cv_fn(val_t, lf64_t, vec![], None));
    let f10 = 10.0f64.to_bits() as i64;
    assert!(matches!(
        run_decoded(&lir_lf, &[Scalar::Ptr(vl2)], &mut host),
        Outcome::Returned(_)
    ));
    assert_eq!(host.last_array.as_deref(), Some(&[f10, f10][..]));
    let lir_rng = lower_decode(&types, &interner, cv_fn(val_t, rng_t, vec![], None));
    assert!(matches!(
        run_decoded(&lir_rng, &[Scalar::Ptr(vl1)], &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
    assert!(matches!(
        run_decoded(&lir_rng, &[Scalar::Ptr(vl2)], &mut host),
        Outcome::Returned(_)
    ));
    assert!(matches!(
        run_decoded(&lir_rng, &[Scalar::Ptr(vl4)], &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
    let lir_ls2 = lower_decode(&types, &interner, cv_fn(val_t, ls2_t, vec![], None));
    assert!(matches!(
        run_decoded(&lir_ls2, &[Scalar::Ptr(vls_ok)], &mut host),
        Outcome::Returned(_)
    ));
    assert!(matches!(
        run_decoded(&lir_ls2, &[Scalar::Ptr(vls_bad)], &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
    // Unsupported element type (RangedInt) in a RangedArray must still fail when out-of-range.
    let ri_id = types.intern(Type::RangedInt {
        policy: radix_types::IntPolicy::Trapping,
        width: NumericWidth::I64,
        lo: 0,
        hi: 10,
    });
    let rng_ri_t = MirType::semantic(types.ranged_array(ri_id, 2, Some(3)));
    let lir_rng_ri = lower_decode(&types, &interner, cv_fn(val_t, rng_ri_t, vec![], None));
    assert!(matches!(
        run_decoded(&lir_rng_ri, &[Scalar::Ptr(vl1)], &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));

    // (f2) value-integer-map-element-invalid + (f3) a-boxed-tabula widening.
    let lir_mi = lower_decode(&types, &interner, cv_fn(val_t, mi64_t, vec![], None));
    let (m_bad, m_ok) = (0x5000u64, 0x5100u64);
    host.maps.insert(m_bad, vec![(0x9000, vs_bad as i64)]);
    host.maps.insert(m_ok, vec![(0x9000, vi10 as i64)]);
    let (vm_bad, vm_ok) = (host.alloc_id(), host.alloc_id());
    host.vals.insert(vm_bad, MockVal::Map(m_bad));
    host.vals.insert(vm_ok, MockVal::Map(m_ok));
    assert!(matches!(
        run_decoded(&lir_mi, &[Scalar::Ptr(vm_bad)], &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
    let Outcome::Returned(mr) = run_decoded(&lir_mi, &[Scalar::Ptr(vm_ok)], &mut host) else {
        panic!("expected valid signed map")
    };
    let Scalar::Ptr(mi_out) = mr[0] else { panic!() };
    assert_eq!(host.maps[&mi_out], vec![(0x9000, 10)]);
    let lir_mf = lower_decode(&types, &interner, cv_fn(val_t, mf64_t, vec![], None));
    let Outcome::Returned(mfr) = run_decoded(&lir_mf, &[Scalar::Ptr(vm_ok)], &mut host) else {
        panic!("expected widened float map")
    };
    let Scalar::Ptr(mf_out) = mfr[0] else {
        panic!()
    };
    assert_eq!(host.maps[&mf_out], vec![(0x9000, f10)]);

    // (e2) valor/json -> genus, missing nested struct fails, and nested struct honors struct_defaults.
    let (sdef, parent_def, child_def) = (
        radix_hir::DefId(77),
        radix_hir::DefId(78),
        radix_hir::DefId(79),
    );
    let (st_t, parent_t, child_id) = (
        MirType::semantic(types.intern(Type::Struct(sdef))),
        MirType::semantic(types.intern(Type::Struct(parent_def))),
        types.intern(Type::Struct(child_def)),
    );
    let st_id = st_t.semantic_id();
    let lst_t = MirType::semantic(types.array(st_id));
    let mst_t = MirType::semantic(types.map(str_id, st_id));
    let opt_st_id = types.intern(Type::Option(st_id));
    let lopt_st_t = MirType::semantic(types.array(opt_st_id));
    let lchild_t = MirType::semantic(types.array(child_id));
    let empty_m = host.alloc_id();
    host.maps.insert(empty_m, vec![]);
    let (v_empty_m, v_list_empty_m, v_nil) = (host.alloc_id(), host.alloc_id(), host.alloc_id());
    host.vals.insert(v_empty_m, MockVal::Map(empty_m));
    host.vals
        .insert(v_list_empty_m, MockVal::List(vec![v_empty_m]));
    host.vals.insert(v_nil, MockVal::Nil);
    let m_of_empty_m = host.alloc_id();
    host.maps
        .insert(m_of_empty_m, vec![(0x9000, v_empty_m as i64)]);
    let v_map_empty_m = host.alloc_id();
    host.vals.insert(v_map_empty_m, MockVal::Map(m_of_empty_m));
    assert!(matches!(host.vals.get(&v_nil), Some(MockVal::Nil)));

    let run_s =
        |src_t, dst_t, conv_d: Vec<radix_mir::MirStructFieldDefaults>, arg_v, h: &mut ExtraHost| {
            let mut ctx = MirValidationContext::new(&types);
            ctx.interner = MirInterner::Borrowed(&interner);
            ctx.struct_field_order
                .insert(sdef, vec![k_id, k_count, k_note]);
            let fm = ctx.struct_fields.entry(sdef).or_default();
            fm.insert(k_id, MirType::semantic(str_id));
            fm.insert(k_count, MirType::semantic(i64_id));
            fm.insert(k_note, MirType::semantic(opt_i64_id));
            ctx.struct_field_order.insert(parent_def, vec![k_child]);
            ctx.struct_fields
                .entry(parent_def)
                .or_default()
                .insert(k_child, MirType::semantic(child_id));
            ctx.struct_field_order.insert(child_def, vec![k_count]);
            ctx.struct_fields
                .entry(child_def)
                .or_default()
                .insert(k_count, MirType::semantic(i64_id));
            let p = mk_fn(
                vec![param(0, src_t)],
                vec![local(1, dst_t)],
                vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                store: None,
                                flavor: MirConversionFlavor::Runtime,
                                source_ty: src_t,
                                target_ty: dst_t,
                                params: vec![],
                                recovery: None,
                                recovery_block: None,
                                struct_defaults: conv_d,
                            }),
                            args: vec![place(0)],
                            return_ty: dst_t,
                        },
                    },
                    span: span(),
                }],
                Some(place(1)),
                dst_t,
            );
            let lir = sexp::decode(
                &sexp::encode(
                    &lower_program(&ValidatedMir::new(p, ctx).expect("valid MIR")).expect("lower"),
                )
                .to_string_pretty(),
            )
            .expect("decode");
            run_decoded(&lir, &[Scalar::Ptr(arg_v)], h)
        };
    assert!(matches!(
        run_s(val_t, st_t, vec![], v_empty_m, &mut host),
        Outcome::Returned(_)
    ));
    assert!(matches!(
        run_s(json_t, st_t, vec![], v_empty_m, &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
    assert_eq!(
        host.traps.last().map(String::as_str),
        Some("value to record conversion failed")
    );
    // Nested json -> list<genus>, map<string, genus>, list<option<genus>> fail closed on missing required fields,
    // while valor -> ... continues to apply natural defaults.
    assert!(matches!(
        run_s(val_t, lst_t, vec![], v_list_empty_m, &mut host),
        Outcome::Returned(_)
    ));
    assert!(matches!(
        run_s(json_t, lst_t, vec![], v_list_empty_m, &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
    assert!(matches!(
        run_s(val_t, mst_t, vec![], v_map_empty_m, &mut host),
        Outcome::Returned(_)
    ));
    assert!(matches!(
        run_s(json_t, mst_t, vec![], v_map_empty_m, &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
    assert!(matches!(
        run_s(val_t, lopt_st_t, vec![], v_list_empty_m, &mut host),
        Outcome::Returned(_)
    ));
    assert!(matches!(
        run_s(json_t, lopt_st_t, vec![], v_list_empty_m, &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
    assert!(matches!(
        run_s(val_t, parent_t, vec![], v_empty_m, &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
    let nested_defs = vec![radix_mir::MirStructFieldDefaults {
        def_id: child_def,
        fields: vec![radix_mir::MirNamedOperand {
            name: k_count,
            value: MirOperand::Constant(MirConstant::Int(42)),
        }],
    }];
    assert!(matches!(
        run_s(val_t, lchild_t, nested_defs, v_list_empty_m, &mut host),
        Outcome::Returned(_)
    ));
    let box_ptr = host.last_array.as_ref().expect("list")[0] as u64;
    let _ = box_ptr;

    // 4 nested element/field failure assertions proving traps (never partial results):
    // 4. valor -> Parent where nested Child has "wrong" for int field `count`
    let (vk_child, vk_count) = (host.alloc_id(), host.alloc_id());
    host.vals.insert(vk_child, MockVal::Text("child".into()));
    host.vals.insert(vk_count, MockVal::Text("count".into()));
    let (m_child_bad, m_parent_bad) = (host.alloc_id(), host.alloc_id());
    host.maps
        .insert(m_child_bad, vec![(vk_count as i64, vs_bad as i64)]);
    let v_child_bad = host.alloc_id();
    host.vals.insert(v_child_bad, MockVal::Map(m_child_bad));
    host.maps
        .insert(m_parent_bad, vec![(vk_child as i64, v_child_bad as i64)]);
    let v_parent_bad = host.alloc_id();
    host.vals.insert(v_parent_bad, MockVal::Map(m_parent_bad));
    assert!(matches!(
        run_s(val_t, parent_t, vec![], v_parent_bad, &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
    // 1. valor -> list<list<int>> where [0]=[10,10], [1]=[10,"wrong"]
    let li64_id = types.array(i64_id);
    let lli64_t = MirType::semantic(types.array(li64_id));
    let v_nested_bad = host.alloc_id();
    host.vals
        .insert(v_nested_bad, MockVal::List(vec![vl2, vl_bad]));
    let lir_lli = lower_decode(&types, &interner, cv_fn(val_t, lli64_t, vec![], None));
    assert!(matches!(
        run_decoded(&lir_lli, &[Scalar::Ptr(v_nested_bad)], &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
    // 2. valor -> map<string, list<int>> where "ok"->[10], "bad"->[10,"wrong"]
    let mli64_t = MirType::semantic(types.map(str_id, li64_id));
    let m_list_bad = host.alloc_id();
    host.maps.insert(
        m_list_bad,
        vec![(0x9001, vl1 as i64), (0x9002, vl_bad as i64)],
    );
    let vm_list_bad = host.alloc_id();
    host.vals.insert(vm_list_bad, MockVal::Map(m_list_bad));
    let lir_mli = lower_decode(&types, &interner, cv_fn(val_t, mli64_t, vec![], None));
    assert!(matches!(
        run_decoded(&lir_mli, &[Scalar::Ptr(vm_list_bad)], &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
    // 3. valor -> list<RangedInt> (non-empty [10], hits decode_valor_to_repr == Ok(None))
    let lri_t = MirType::semantic(types.array(ri_id));
    let lir_lri = lower_decode(&types, &interner, cv_fn(val_t, lri_t, vec![], None));
    assert!(matches!(
        run_decoded(&lir_lri, &[Scalar::Ptr(vl1)], &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
}

#[test]
fn wave_9d_bounded_array_to_valor_and_valor_collection_strictness() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let val_id = types.primitive(Primitive::Value);
    let str_id = types.primitive(Primitive::String);
    let int_id = types.primitive(Primitive::Int);
    let c2 = types.intern_index(IndexExpr::Literal(2));
    let ba2_i = types.intern(Type::BoundedArray {
        element: int_id,
        capacity: c2,
    });
    let ba2_ba2_i = types.intern(Type::BoundedArray {
        element: ba2_i,
        capacity: c2,
    });
    let list_val_t = MirType::semantic(types.array(val_id));
    let list_int_t = MirType::semantic(types.array(int_id));
    let map_val_t = MirType::semantic(types.map(str_id, val_id));
    let map_int_t = MirType::semantic(types.map(str_id, int_id));
    let val_t = MirType::semantic(val_id);

    // 1. Nested BoundedArray<BoundedArray<int, 2>, 2> -> valor boxes cleanly.
    let nested_fn = mk_fn(
        vec![],
        vec![
            local(0, MirType::semantic(ba2_i)),
            local(1, MirType::semantic(ba2_ba2_i)),
            local(2, val_t),
        ],
        vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: MirType::semantic(ba2_i),
                        fields: MirAggregateFields::Ordered(vec![
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(1))),
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(2))),
                        ]),
                    },
                },
                span: span(),
            },
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(1)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: MirType::semantic(ba2_ba2_i),
                        fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                            place(0),
                        )]),
                    },
                },
                span: span(),
            },
            mk_convert(
                MirPlace::local(MirLocalId(2)),
                place(1),
                MirType::semantic(ba2_ba2_i),
                val_t,
                vec![],
                None,
            ),
        ],
        Some(place(2)),
        val_t,
    );
    let lir_nested = lower_decode(&types, &interner, nested_fn);
    let mut host = ExtraHost::default();
    let Outcome::Returned(res) = run_decoded(&lir_nested, &[], &mut host) else {
        panic!("expected boxed nested valor array")
    };
    let Scalar::Ptr(outer_id) = res[0] else {
        panic!()
    };
    let Some(MockVal::List(outer)) = host.vals.get(&outer_id) else {
        panic!("expected outer MockVal::List")
    };
    assert_eq!(outer.len(), 1);
    let Some(MockVal::List(inner)) = host.vals.get(&outer[0]) else {
        panic!("expected inner MockVal::List")
    };
    assert_eq!(inner.len(), 2);
    assert!(matches!(host.vals.get(&inner[0]), Some(MockVal::Int(1))));
    assert!(matches!(host.vals.get(&inner[1]), Some(MockVal::Int(2))));

    // 2. list<valor> -> list<int> preserves dynamic per-element strictness.
    let v5 = host.alloc_id();
    let vs5 = host.alloc_id();
    host.vals.insert(v5, MockVal::Int(5));
    host.vals.insert(vs5, MockVal::Text("5".into()));
    let good_lv = host.put_array(vec![v5 as i64]);
    let bad_lv = host.put_array(vec![vs5 as i64]);
    let lir_lv = lower_decode(
        &types,
        &interner,
        cv_fn(list_val_t, list_int_t, vec![], None),
    );
    assert!(matches!(
        run_decoded(&lir_lv, &[Scalar::Ptr(good_lv)], &mut host),
        Outcome::Returned(_)
    ));
    assert_eq!(host.last_array.as_deref(), Some(&[5][..]));
    assert!(matches!(
        run_decoded(&lir_lv, &[Scalar::Ptr(bad_lv)], &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));

    // 3. map<string, valor> -> map<string, int> preserves dynamic per-value strictness.
    let (m_good, m_bad) = (host.alloc_id(), host.alloc_id());
    host.maps.insert(m_good, vec![(0x9000, v5 as i64)]);
    host.maps.insert(m_bad, vec![(0x9000, vs5 as i64)]);
    let lir_mv = lower_decode(&types, &interner, cv_fn(map_val_t, map_int_t, vec![], None));
    let Outcome::Returned(mr) = run_decoded(&lir_mv, &[Scalar::Ptr(m_good)], &mut host) else {
        panic!("expected valid signed map")
    };
    let Scalar::Ptr(out_m) = mr[0] else { panic!() };
    assert_eq!(host.maps[&out_m], vec![(0x9000, 5)]);
    assert!(matches!(
        run_decoded(&lir_mv, &[Scalar::Ptr(m_bad)], &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
}

#[test]
fn valor_map_extraction_reuses_recovery_and_skips_alloc_on_mismatch() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let val_t = MirType::semantic(types.primitive(Primitive::Value));
    let str_t = MirType::semantic(types.primitive(Primitive::String));
    let i64_t = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64));
    let map_val_t =
        MirType::semantic(types.intern(Type::Map(str_t.semantic_id(), val_t.semantic_id())));
    let map_int_t =
        MirType::semantic(types.intern(Type::Map(str_t.semantic_id(), i64_t.semantic_id())));

    let mut host = ExtraHost::default();
    let mp_raw = host.alloc_id();
    host.maps.insert(mp_raw, Vec::new());
    let vm = host.alloc_id();
    host.vals.insert(vm, MockVal::Map(mp_raw));
    let v_int = host.alloc_id();
    host.vals.insert(v_int, MockVal::Int(42));

    // 1. `valor -> map<string, value>` with an already-materialized matching recovery map
    //    must reuse that handle as the `valor_get_map_or` fallback (1 `map_new`, not 2).
    let empty_map_stmt = MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(1)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Map,
                ty: map_val_t,
                fields: MirAggregateFields::Keyed(vec![]),
            },
        },
        span: span(),
    };
    let p_reuse = mk_fn(
        vec![param(0, val_t)],
        vec![local(1, map_val_t), local(2, map_val_t)],
        vec![
            empty_map_stmt,
            mk_convert(
                MirPlace::local(MirLocalId(2)),
                place(0),
                val_t,
                map_val_t,
                vec![],
                Some(place(1)),
            ),
        ],
        Some(place(2)),
        map_val_t,
    );
    let lir_reuse = lower_decode(&types, &interner, p_reuse);
    host.map_new_calls = 0;
    host.last_map_fb_kinds = None;
    assert_eq!(
        run_decoded(&lir_reuse, &[Scalar::Ptr(vm)], &mut host),
        Outcome::Returned(vec![Scalar::Ptr(mp_raw)])
    );
    assert_eq!(
        host.map_new_calls, 1,
        "expected recovery map to be reused as valor_get_map_or fallback"
    );
    assert_eq!(
        host.last_map_fb_kinds,
        Some((VALUE_KIND_TEXT as i32, VALUE_KIND_VALOR as i32))
    );

    // 2. `valor -> map<string, signed>` on a non-map must allocate 0 maps before trapping.
    let p_int_map = mk_fn(
        vec![param(0, val_t)],
        vec![local(1, map_int_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            val_t,
            map_int_t,
            vec![],
            None,
        )],
        Some(place(1)),
        map_int_t,
    );
    let lir_int_map = lower_decode(&types, &interner, p_int_map);
    host.map_new_calls = 0;
    assert!(matches!(
        run_decoded(&lir_int_map, &[Scalar::Ptr(v_int)], &mut host),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            ..
        }
    ));
    assert_eq!(
        host.map_new_calls, 0,
        "failing valor -> map extraction must not allocate output map before type check"
    );

    // 3. `valor -> map<string, value>` with deferred `recovery_block` (`⊥ empty`) must
    //    allocate 0 maps on the happy path and 1 map only on the mismatch path.
    let deferred_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, val_t)],
        locals: vec![local(1, map_val_t)],
        temps: vec![
            radix_mir::MirTemp {
                id: radix_mir::MirTempId(0),
                ty: map_val_t,
                span: span(),
            },
            radix_mir::MirTemp {
                id: radix_mir::MirTempId(1),
                ty: map_val_t,
                span: span(),
            },
        ],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(radix_mir::MirTempId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                store: None,
                                flavor: MirConversionFlavor::Runtime,
                                source_ty: val_t,
                                target_ty: map_val_t,
                                params: vec![],
                                recovery: Some(MirOperand::Temp(radix_mir::MirTempId(1))),
                                recovery_block: Some(MirBlockId(1)),
                                struct_defaults: vec![],
                            }),
                            args: vec![place(0)],
                            return_ty: map_val_t,
                        },
                    },
                    span: span(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(2)),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::temp(radix_mir::MirTempId(1)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Map,
                                ty: map_val_t,
                                fields: MirAggregateFields::Keyed(vec![]),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(radix_mir::MirTempId(0)),
                            value: radix_mir::MirValue {
                                id: radix_mir::MirValueId(0),
                                kind: radix_mir::MirValueKind::Operand(MirOperand::Temp(
                                    radix_mir::MirTempId(1),
                                )),
                                ty: map_val_t,
                                span: span(),
                            },
                        },
                        span: span(),
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(2)),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: radix_mir::MirValue {
                            id: radix_mir::MirValueId(1),
                            kind: radix_mir::MirValueKind::Operand(MirOperand::Temp(
                                radix_mir::MirTempId(0),
                            )),
                            ty: map_val_t,
                            span: span(),
                        },
                    },
                    span: span(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(place(1))),
                    span: span(),
                },
                span: span(),
            },
        ],
        return_ty: map_val_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let lir_deferred = lower_decode(
        &types,
        &interner,
        MirProgram {
            functions: vec![deferred_fn],
            ..MirProgram::default()
        },
    );
    host.map_new_calls = 0;
    host.last_map_fb_kinds = None;
    assert_eq!(
        run_decoded(&lir_deferred, &[Scalar::Ptr(vm)], &mut host),
        Outcome::Returned(vec![Scalar::Ptr(mp_raw)])
    );
    assert_eq!(
        host.map_new_calls, 0,
        "happy-path valor -> map<string, value> with deferred recovery must allocate 0 maps"
    );
    assert_eq!(
        host.last_map_fb_kinds,
        Some((VALUE_KIND_TEXT as i32, VALUE_KIND_VALOR as i32))
    );

    host.map_new_calls = 0;
    let Outcome::Returned(fail_out) = run_decoded(&lir_deferred, &[Scalar::Ptr(v_int)], &mut host)
    else {
        panic!("expected deferred recovery to return empty map on mismatch");
    };
    assert_eq!(
        host.map_new_calls, 1,
        "failure path must materialize the deferred recovery map once"
    );
    let Scalar::Ptr(fb_map) = fail_out[0] else {
        panic!("expected map pointer");
    };
    assert_eq!(host.maps[&fb_map], Vec::new());
}

#[test]
fn valor_struct_converts_to_map_without_breaking_tabula_check() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let val_t = MirType::semantic(types.primitive(Primitive::Value));
    let str_t = MirType::semantic(types.primitive(Primitive::String));
    let i64_t = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64));
    let map_val_t =
        MirType::semantic(types.intern(Type::Map(str_t.semantic_id(), val_t.semantic_id())));
    let map_int_t =
        MirType::semantic(types.intern(Type::Map(str_t.semantic_id(), i64_t.semantic_id())));

    let mut host = ExtraHost::default();
    let mp_struct = host.alloc_id();
    let k_x = host.alloc_id();
    host.vals.insert(k_x, MockVal::Text("x".to_owned()));
    let v_x = host.alloc_id();
    host.vals.insert(v_x, MockVal::Int(42));
    host.maps.insert(mp_struct, vec![(k_x as i64, v_x as i64)]);

    let v_struct = host.alloc_id();
    host.vals.insert(v_struct, MockVal::Struct(mp_struct));

    // 1. `valor -> map<string, value>` accepts `TAG_STRUCT` (`VALOR_CLASS_GENUS`).
    let p_map_val = mk_fn(
        vec![param(0, val_t)],
        vec![local(1, map_val_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            val_t,
            map_val_t,
            vec![],
            None,
        )],
        Some(place(1)),
        map_val_t,
    );
    let lir_map_val = lower_decode(&types, &interner, p_map_val);
    assert_eq!(
        run_decoded(&lir_map_val, &[Scalar::Ptr(v_struct)], &mut host),
        Outcome::Returned(vec![Scalar::Ptr(mp_struct)])
    );

    // 2. `valor -> map<string, signed>` accepts `TAG_STRUCT` and extracts field integers.
    let p_map_int = mk_fn(
        vec![param(0, val_t)],
        vec![local(1, map_int_t)],
        vec![mk_convert(
            MirPlace::local(MirLocalId(1)),
            place(0),
            val_t,
            map_int_t,
            vec![],
            None,
        )],
        Some(place(1)),
        map_int_t,
    );
    let lir_map_int = lower_decode(&types, &interner, p_map_int);
    let Outcome::Returned(out_int) = run_decoded(&lir_map_int, &[Scalar::Ptr(v_struct)], &mut host)
    else {
        panic!("expected TAG_STRUCT -> map<string, signed> to succeed");
    };
    let Scalar::Ptr(out_mp) = out_int[0] else {
        panic!("expected map pointer");
    };
    assert_eq!(host.maps[&out_mp], vec![(k_x as i64, 42)]);
}
