//! Decoded-LIR oracle tests for `interface.rs`:
//! - `Type::Interface` & `Type::Intersection` classification, widening, narrowing, and `TypeCheck`
//! - `inf-est` dynamic `valor` integer tag checks (`is int`, `is u64`, `is inf`, `is not inf`)
//! - `IoFault` panic text formatting including variant payload fields
//! - Empty `¶ ""` format spec routing for floats (`-∞`, not `-inf`)
//! - `BoxedStruct` / `list<BoxedStruct>` / `list<list<BoxedStruct>>` boxing into `valor`

use super::{classify_interface, classify_intersection};
use crate::layout::{AggregateLayoutKind, HandleKind, ValueRepr};
use crate::{lower_program, sexp, validate};
use radix_abi::{
    SYMBOL_ARENA_ALLOC, SYMBOL_ARRAY_GET, SYMBOL_ARRAY_LENGTH, SYMBOL_ARRAY_NEW, SYMBOL_ARRAY_PUSH,
    SYMBOL_FORMAT_FLOAT_SPEC, SYMBOL_INSTANS_FROM_TEXT, SYMBOL_INSTANS_GET_TEXT, SYMBOL_LEDGER_NEW,
    SYMBOL_MAP_CONTAINS, SYMBOL_MAP_GET, SYMBOL_MAP_KEYS, SYMBOL_MAP_NEW, SYMBOL_MAP_PUT,
    SYMBOL_MAP_VALUES, SYMBOL_TEXT_BITS, SYMBOL_TEXT_CONCAT, SYMBOL_TEXT_DEBUG, SYMBOL_TEXT_I64,
    SYMBOL_TRAP, SYMBOL_VALOR_ARRAY, SYMBOL_VALOR_GET_ARRAY_OR, SYMBOL_VALOR_GET_I64_OR,
    SYMBOL_VALOR_GET_MAP, SYMBOL_VALOR_GET_MAP_OR, SYMBOL_VALOR_GET_STRUCT_MAP_OR,
    SYMBOL_VALOR_I64, SYMBOL_VALOR_IS, SYMBOL_VALOR_IS_GENUS_OR_MAP, SYMBOL_VALOR_MAP,
    SYMBOL_VALOR_NIHIL, SYMBOL_VALOR_STRUCT_FROM_LEDGER, SYMBOL_VALOR_TEXT, VALOR_CLASS_GENUS,
    VALOR_CLASS_LISTA, VALOR_CLASS_NUMERUS, VALOR_CLASS_TABULA,
};
use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{FuncId, Import, Program, TrapKind};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
    MirConstant, MirConversion, MirConversionFlavor, MirFunction, MirFunctionId, MirInterner,
    MirIntrinsic, MirLocal, MirLocalId, MirNamedOperand, MirOperand, MirParam, MirParamMode,
    MirPlace, MirProgram, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator,
    MirTerminatorKind, MirType, MirTypeCheckOp, MirValidationContext, MirValue, MirValueId,
    MirValueKind, ValidatedMir,
};
use radix_types::{NumericWidth, Primitive, Type, TypeTable};
use std::collections::BTreeMap;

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

fn param(id: u32, ty: MirType, mode: MirParamMode) -> MirParam {
    MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode,
        span: span(),
    }
}

fn blk(id: u32, statements: Vec<MirStatement>, terminator: MirTerminator) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator,
        span: span(),
    }
}

fn assign(dst: u32, vid: u32, kind: MirValueKind, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(dst)),
            value: MirValue {
                id: MirValueId(vid),
                kind,
                ty,
                span: span(),
            },
        },
        span: span(),
    }
}

fn construct(dst: u32, aggregate: MirAggregate) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(dst)),
            aggregate,
        },
        span: span(),
    }
}

fn ret(op: Option<MirOperand>) -> MirTerminator {
    MirTerminator {
        kind: MirTerminatorKind::Return(op),
        span: span(),
    }
}

fn s_i64(s: Scalar) -> i64 {
    match s {
        Scalar::I64(v) => v,
        other => panic!("expected Scalar::I64, got {other:?}"),
    }
}

fn s_i32(s: Scalar) -> i32 {
    match s {
        Scalar::I32(v) => v,
        other => panic!("expected Scalar::I32, got {other:?}"),
    }
}

fn s_i8(s: Scalar) -> i8 {
    match s {
        Scalar::I8(v) => v,
        other => panic!("expected Scalar::I8, got {other:?}"),
    }
}

fn s_f64(s: Scalar) -> f64 {
    match s {
        Scalar::F64(v) => v,
        other => panic!("expected Scalar::F64, got {other:?}"),
    }
}

fn s_ptr(s: Scalar) -> u64 {
    match s {
        Scalar::Ptr(v) => v,
        other => panic!("expected Scalar::Ptr, got {other:?}"),
    }
}

fn lower_decode_run(
    prog: MirProgram,
    ctx: MirValidationContext<'_>,
    args: &[Scalar],
    host: &mut InterfaceHost,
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
    (dec, out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum MockVal {
    Int(i64),
    BigInt,
    Float,
    Text(String),
    Array(Vec<i64>),
    Ledger(Vec<(String, i64)>),
    Struct {
        name: String,
        fields: Vec<(String, i64)>,
    },
    Nil,
}

#[derive(Default)]
struct InterfaceHost {
    next_ptr: u64,
    values: BTreeMap<u64, MockVal>,
    arrays: BTreeMap<u64, Vec<i64>>,
    ledgers: BTreeMap<u64, Vec<(String, i64)>>,
    traps: Vec<(String, i32)>,
    float_spec_calls: Vec<(f64, i32, String)>,
    valor_is_calls: Vec<u32>,
}

impl InterfaceHost {
    fn alloc_val_ptr(&mut self, val: MockVal) -> u64 {
        self.next_ptr += 8;
        let addr = 0x10_000 + self.next_ptr;
        self.values.insert(addr, val);
        addr
    }

    fn read_rt_text(mem: &OracleMemory, ptr: u64) -> String {
        let len_bytes = mem.read(ptr, 8).expect("text len");
        let len = usize::try_from(u64::from_le_bytes(len_bytes.try_into().expect("8 bytes")))
            .expect("len");
        let bytes = mem.read(ptr + 8, len).expect("text bytes");
        String::from_utf8(bytes.to_vec()).expect("utf8")
    }

    fn write_rt_text(mem: &mut OracleMemory, text: &str) -> u64 {
        let bytes = text.as_bytes();
        let addr = mem.alloc_bytes(bytes.len() + 8, 8);
        mem.write(addr, &(bytes.len() as u64).to_le_bytes())
            .expect("write len");
        mem.write(addr + 8, bytes).expect("write body");
        addr
    }

    fn alloc_handle(&mut self, mem: &mut OracleMemory) -> (u64, u64) {
        self.next_ptr += 1;
        let id = self.next_ptr;
        let ptr = mem.alloc_bytes(8, 8);
        mem.write(ptr, &id.to_le_bytes()).expect("handle id");
        (id, ptr)
    }

    fn handle_id(mem: &OracleMemory, ptr: u64) -> u64 {
        let bytes = mem.read(ptr, 8).expect("handle id");
        u64::from_le_bytes(bytes.try_into().expect("8 bytes"))
    }
}

impl RuntimeHost for InterfaceHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        match import.name.as_str() {
            SYMBOL_ARENA_ALLOC => {
                let sz = usize::try_from(s_i64(args[1])).unwrap_or(1);
                let al = usize::try_from(s_i64(args[2])).unwrap_or(1);
                Ok(Some(Scalar::Ptr(mem.alloc_bytes(sz, al))))
            }
            SYMBOL_VALOR_I64 => Ok(Some(Scalar::Ptr(
                self.alloc_val_ptr(MockVal::Int(s_i64(args[1]))),
            ))),
            SYMBOL_INSTANS_FROM_TEXT => {
                let s = Self::read_rt_text(mem, s_ptr(args[1]));
                Ok(Some(Scalar::Ptr(Self::write_rt_text(mem, &s))))
            }
            SYMBOL_INSTANS_GET_TEXT => {
                let s = Self::read_rt_text(mem, s_ptr(args[1]));
                Ok(Some(Scalar::Ptr(Self::write_rt_text(mem, &s))))
            }
            SYMBOL_VALOR_TEXT => {
                let s = Self::read_rt_text(mem, s_ptr(args[1]));
                Ok(Some(Scalar::Ptr(self.alloc_val_ptr(MockVal::Text(s)))))
            }
            SYMBOL_VALOR_NIHIL => Ok(Some(Scalar::Ptr(self.alloc_val_ptr(MockVal::Nil)))),
            SYMBOL_VALOR_GET_I64_OR => {
                let vp = s_ptr(args[1]);
                let fb = s_i64(args[2]);
                let out = match self.values.get(&vp) {
                    Some(MockVal::Int(n)) => *n,
                    _ => fb,
                };
                Ok(Some(Scalar::I64(out)))
            }
            SYMBOL_VALOR_IS => {
                let vp = s_ptr(args[1]);
                let cls = u32::try_from(s_i32(args[2])).unwrap_or(0);
                self.valor_is_calls.push(cls);
                let hit = match (self.values.get(&vp), cls) {
                    (Some(MockVal::Int(_) | MockVal::BigInt), VALOR_CLASS_NUMERUS) => 1,
                    (Some(MockVal::Array(_)), VALOR_CLASS_LISTA) => 1,
                    (Some(MockVal::Ledger(_)), VALOR_CLASS_TABULA) => 1,
                    (Some(MockVal::Struct { .. }), VALOR_CLASS_GENUS) => 1,
                    _ => 0,
                };
                Ok(Some(Scalar::I8(hit)))
            }
            SYMBOL_TRAP => {
                let msg = Self::read_rt_text(mem, s_ptr(args[1]));
                let kind = s_i32(args[2]);
                self.traps.push((msg, kind));
                Ok(None)
            }
            SYMBOL_TEXT_CONCAT => {
                let a = Self::read_rt_text(mem, s_ptr(args[1]));
                let b = Self::read_rt_text(mem, s_ptr(args[2]));
                Ok(Some(Scalar::Ptr(Self::write_rt_text(
                    mem,
                    &format!("{a}{b}"),
                ))))
            }
            SYMBOL_TEXT_DEBUG => {
                let s = Self::read_rt_text(mem, s_ptr(args[1]));
                Ok(Some(Scalar::Ptr(Self::write_rt_text(
                    mem,
                    &format!("{s:?}"),
                ))))
            }
            SYMBOL_TEXT_I64 => {
                let n = s_i64(args[1]);
                Ok(Some(Scalar::Ptr(Self::write_rt_text(mem, &n.to_string()))))
            }
            SYMBOL_TEXT_BITS => {
                let bits = u64::from_ne_bytes(s_i64(args[1]).to_ne_bytes());
                let width = s_i32(args[2]);
                let digits = usize::try_from((width + 3) / 4).unwrap_or(2);
                Ok(Some(Scalar::Ptr(Self::write_rt_text(
                    mem,
                    &format!("0x{bits:0digits$x}"),
                ))))
            }
            SYMBOL_FORMAT_FLOAT_SPEC => {
                let v = s_f64(args[1]);
                let narrow = s_i32(args[2]);
                let spec = Self::read_rt_text(mem, s_ptr(args[3]));
                self.float_spec_calls.push((v, narrow, spec));
                let rendered = if v.is_infinite() {
                    if v.is_sign_negative() { "-∞" } else { "∞" }
                } else {
                    "finite"
                };
                Ok(Some(Scalar::Ptr(Self::write_rt_text(mem, rendered))))
            }
            SYMBOL_MAP_KEYS => {
                let id = Self::handle_id(mem, s_ptr(args[1]));
                let entries = self.ledgers.get(&id).cloned().unwrap_or_default();
                let words = entries
                    .into_iter()
                    .map(|(k, _)| Self::write_rt_text(mem, &k) as i64)
                    .collect();
                let (aid, ptr) = self.alloc_handle(mem);
                self.arrays.insert(aid, words);
                Ok(Some(Scalar::Ptr(ptr)))
            }
            SYMBOL_MAP_VALUES => {
                let id = Self::handle_id(mem, s_ptr(args[1]));
                let words = self
                    .ledgers
                    .get(&id)
                    .cloned()
                    .unwrap_or_default()
                    .into_iter()
                    .map(|(_, v)| v)
                    .collect();
                let (aid, ptr) = self.alloc_handle(mem);
                self.arrays.insert(aid, words);
                Ok(Some(Scalar::Ptr(ptr)))
            }
            SYMBOL_MAP_NEW => {
                let (id, ptr) = self.alloc_handle(mem);
                self.ledgers.insert(id, Vec::new());
                Ok(Some(Scalar::Ptr(ptr)))
            }
            SYMBOL_MAP_CONTAINS => {
                let id = Self::handle_id(mem, s_ptr(args[1]));
                let k_ptr = u64::from_ne_bytes(s_i64(args[2]).to_ne_bytes());
                let key = Self::read_rt_text(mem, k_ptr);
                let hit = self
                    .ledgers
                    .get(&id)
                    .is_some_and(|es| es.iter().any(|(k, _)| k == &key));
                Ok(Some(Scalar::I8(i8::from(hit))))
            }
            SYMBOL_MAP_GET => {
                let id = Self::handle_id(mem, s_ptr(args[1]));
                let k_ptr = u64::from_ne_bytes(s_i64(args[2]).to_ne_bytes());
                let key = Self::read_rt_text(mem, k_ptr);
                let val = self
                    .ledgers
                    .get(&id)
                    .and_then(|es| es.iter().find(|(k, _)| k == &key).map(|(_, v)| *v))
                    .unwrap_or(0);
                Ok(Some(Scalar::I64(val)))
            }
            SYMBOL_VALOR_GET_MAP => {
                let vp = s_ptr(args[1]);
                let out = match self.values.get(&vp).cloned() {
                    Some(MockVal::Ledger(entries)) => {
                        let (id, ptr) = self.alloc_handle(mem);
                        self.ledgers.insert(id, entries);
                        ptr
                    }
                    _ => 0,
                };
                Ok(Some(Scalar::Ptr(out)))
            }
            SYMBOL_VALOR_GET_MAP_OR => {
                let vp = s_ptr(args[1]);
                let fb = s_ptr(args[2]);
                let out = match self.values.get(&vp).cloned() {
                    Some(MockVal::Ledger(entries)) => {
                        let (id, ptr) = self.alloc_handle(mem);
                        self.ledgers.insert(id, entries);
                        ptr
                    }
                    _ => fb,
                };
                Ok(Some(Scalar::Ptr(out)))
            }
            SYMBOL_VALOR_GET_ARRAY_OR => {
                let vp = s_ptr(args[1]);
                let fb = s_ptr(args[2]);
                let out = match self.values.get(&vp).cloned() {
                    Some(MockVal::Array(items)) => {
                        let (id, ptr) = self.alloc_handle(mem);
                        self.arrays.insert(id, items);
                        ptr
                    }
                    _ => fb,
                };
                Ok(Some(Scalar::Ptr(out)))
            }
            SYMBOL_LEDGER_NEW => {
                let (id, ptr) = self.alloc_handle(mem);
                self.ledgers.insert(id, Vec::new());
                Ok(Some(Scalar::Ptr(ptr)))
            }
            SYMBOL_MAP_PUT => {
                let h = s_ptr(args[1]);
                let id = Self::handle_id(mem, h);
                let k_ptr = u64::from_ne_bytes(s_i64(args[2]).to_ne_bytes());
                let v_word = s_i64(args[3]);
                let key = Self::read_rt_text(mem, k_ptr);
                if let Some(entries) = self.ledgers.get_mut(&id) {
                    entries.push((key, v_word));
                }
                Ok(Some(Scalar::Ptr(h)))
            }
            SYMBOL_VALOR_MAP => {
                let id = Self::handle_id(mem, s_ptr(args[1]));
                let entries = self.ledgers.get(&id).cloned().unwrap_or_default();
                Ok(Some(Scalar::Ptr(
                    self.alloc_val_ptr(MockVal::Ledger(entries)),
                )))
            }
            SYMBOL_VALOR_STRUCT_FROM_LEDGER => {
                let name = Self::read_rt_text(mem, s_ptr(args[1]));
                let id = Self::handle_id(mem, s_ptr(args[2]));
                let fields = self.ledgers.get(&id).cloned().unwrap_or_default();
                Ok(Some(Scalar::Ptr(
                    self.alloc_val_ptr(MockVal::Struct { name, fields }),
                )))
            }
            SYMBOL_VALOR_IS_GENUS_OR_MAP => {
                let vp = s_ptr(args[1]);
                let expected = Self::read_rt_text(mem, s_ptr(args[2]));
                let ok = match self.values.get(&vp) {
                    Some(MockVal::Struct { name, .. }) => name == &expected,
                    Some(MockVal::Ledger(_)) => true,
                    _ => false,
                };
                Ok(Some(Scalar::I8(i8::from(ok))))
            }
            SYMBOL_VALOR_GET_STRUCT_MAP_OR => {
                let vp = s_ptr(args[1]);
                let expected = Self::read_rt_text(mem, s_ptr(args[2]));
                let fb = s_ptr(args[3]);
                let out = match self.values.get(&vp).cloned() {
                    Some(MockVal::Struct { name, fields }) if name == expected => {
                        let (id, ptr) = self.alloc_handle(mem);
                        self.ledgers.insert(id, fields);
                        ptr
                    }
                    Some(MockVal::Ledger(fields)) => {
                        let (id, ptr) = self.alloc_handle(mem);
                        self.ledgers.insert(id, fields);
                        ptr
                    }
                    _ => fb,
                };
                Ok(Some(Scalar::Ptr(out)))
            }
            SYMBOL_ARRAY_NEW => {
                let (id, ptr) = self.alloc_handle(mem);
                self.arrays.insert(id, Vec::new());
                Ok(Some(Scalar::Ptr(ptr)))
            }
            SYMBOL_ARRAY_PUSH => {
                let h = s_ptr(args[1]);
                let id = Self::handle_id(mem, h);
                let word = s_i64(args[2]);
                if let Some(items) = self.arrays.get_mut(&id) {
                    items.push(word);
                }
                Ok(Some(Scalar::Ptr(h)))
            }
            SYMBOL_ARRAY_LENGTH => {
                let id = Self::handle_id(mem, s_ptr(args[1]));
                let len = self.arrays.get(&id).map_or(0, Vec::len);
                Ok(Some(Scalar::I64(i64::try_from(len).unwrap_or(0))))
            }
            SYMBOL_ARRAY_GET => {
                let id = Self::handle_id(mem, s_ptr(args[1]));
                let idx =
                    usize::try_from(s_i64(args[2])).map_err(|_| TrapKind::IndexOutOfBounds)?;
                let word = self
                    .arrays
                    .get(&id)
                    .and_then(|items| items.get(idx).copied())
                    .ok_or(TrapKind::IndexOutOfBounds)?;
                Ok(Some(Scalar::I64(word)))
            }
            SYMBOL_VALOR_ARRAY => {
                let id = Self::handle_id(mem, s_ptr(args[1]));
                let items = self.arrays.get(&id).cloned().unwrap_or_default();
                Ok(Some(Scalar::Ptr(self.alloc_val_ptr(MockVal::Array(items)))))
            }
            _ => Err(TrapKind::ProgramLogic),
        }
    }
}

#[test]
fn classify_interface_and_intersection_shapes() {
    let mut types = TypeTable::new();
    let c_a = DefId(10);
    let c_b = DefId(11);
    let c_empty = DefId(12);
    let s1 = DefId(20);
    let s2 = DefId(21);
    let s3 = DefId(22);
    let _s1_ty = types.intern(Type::Struct(s1));
    let _s2_ty = types.intern(Type::Struct(s2));
    let _s3_ty = types.intern(Type::Struct(s3));
    let ia = types.intern(Type::Interface(c_a));
    let ib = types.intern(Type::Interface(c_b));

    let mut ctx = MirValidationContext::new(&types);
    ctx.struct_contracts
        .insert(s1, [c_a, c_b].into_iter().collect());
    ctx.struct_contracts.insert(s2, [c_a].into_iter().collect());
    ctx.struct_contracts.insert(s3, [c_b].into_iter().collect());

    assert_eq!(
        classify_interface(&ctx, c_empty, "test").expect("empty"),
        ValueRepr::Handle(HandleKind::BoxedStruct(c_empty))
    );
    let multi = classify_interface(&ctx, c_a, "test").expect("multi");
    let ValueRepr::Physical(layout) = multi else {
        panic!("expected Physical Union, got {multi:?}");
    };
    assert_eq!((layout.size, layout.align), (16, 8));
    let AggregateLayoutKind::Union {
        payload_offset,
        members,
    } = layout.kind
    else {
        panic!("expected Union kind");
    };
    assert_eq!(payload_offset, 8);
    assert_eq!(members.len(), 2);
    assert_eq!(
        members[0].repr,
        ValueRepr::Handle(HandleKind::BoxedStruct(s1))
    );
    assert_eq!(
        members[1].repr,
        ValueRepr::Handle(HandleKind::BoxedStruct(s2))
    );

    assert_eq!(
        classify_intersection(&ctx, &[ia, ib], "test").expect("inter"),
        ValueRepr::Handle(HandleKind::BoxedStruct(s1))
    );
}

#[test]
fn interface_widen_type_check_and_narrow_roundtrip() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let x_sym = interner.intern("x");
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let iface_def = DefId(100);
    let s1_def = DefId(101);
    let s2_def = DefId(102);
    let s1_ty = MirType::semantic(types.intern(Type::Struct(s1_def)));
    let s2_ty = MirType::semantic(types.intern(Type::Struct(s2_def)));
    let iface_ty = MirType::semantic(types.intern(Type::Interface(iface_def)));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    for d in [s1_def, s2_def] {
        ctx.struct_field_order.insert(d, vec![x_sym]);
        let fm = Default::default();
        ctx.struct_fields.insert(d, fm);
        ctx.struct_fields
            .get_mut(&d)
            .expect("fields")
            .insert(x_sym, int_ty);
        ctx.struct_contracts
            .insert(d, [iface_def].into_iter().collect());
    }

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, int_ty, MirParamMode::Owned)],
        locals: vec![
            local(0, int_ty),
            local(1, s1_ty),
            local(2, iface_ty),
            local(3, bool_ty),
            local(4, bool_ty),
        ],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![
                construct(
                    1,
                    MirAggregate {
                        kind: MirAggregateKind::Struct(s1_def),
                        ty: s1_ty,
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: x_sym,
                            value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        }]),
                    },
                ),
                assign(
                    2,
                    1,
                    MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                    iface_ty,
                ),
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::TypeCheck(MirTypeCheckOp {
                                positive: true,
                                ty: s1_ty,
                            }),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                            return_ty: bool_ty,
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(4))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::TypeCheck(MirTypeCheckOp {
                                positive: true,
                                ty: s2_ty,
                            }),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                            return_ty: bool_ty,
                        },
                    },
                    span: span(),
                },
            ],
            ret(Some(MirOperand::Place(MirPlace::local(MirLocalId(4))))),
        )],
        return_ty: bool_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let mut host = InterfaceHost::default();
    let (_, outcome) = lower_decode_run(
        MirProgram {
            functions: vec![func],
        },
        ctx,
        &[Scalar::I64(42)],
        &mut host,
    );
    assert_eq!(outcome, Outcome::Returned(vec![Scalar::I8(0)]));
}

#[test]
fn applied_interface_target_matches_implementor() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let x_sym = interner.intern("x");
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let iface_def = DefId(100);
    let s1_def = DefId(101);
    let s2_def = DefId(102);
    let s1_ty = MirType::semantic(types.intern(Type::Struct(s1_def)));
    types.intern(Type::Struct(s2_def));
    let iface_base = types.intern(Type::Interface(iface_def));
    let iface_ty = MirType::semantic(iface_base);
    let applied_iface_ty = MirType::semantic(types.intern(Type::Applied(iface_base, vec![])));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    for d in [s1_def, s2_def] {
        ctx.struct_field_order.insert(d, vec![x_sym]);
        let fm = Default::default();
        ctx.struct_fields.insert(d, fm);
        ctx.struct_fields
            .get_mut(&d)
            .expect("fields")
            .insert(x_sym, int_ty);
        ctx.struct_contracts
            .insert(d, [iface_def].into_iter().collect());
    }

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, int_ty, MirParamMode::Owned)],
        locals: vec![
            local(0, int_ty),
            local(1, s1_ty),
            local(2, iface_ty),
            local(3, bool_ty),
            local(4, bool_ty),
        ],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![
                construct(
                    1,
                    MirAggregate {
                        kind: MirAggregateKind::Struct(s1_def),
                        ty: s1_ty,
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: x_sym,
                            value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        }]),
                    },
                ),
                assign(
                    2,
                    1,
                    MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                    iface_ty,
                ),
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::TypeCheck(MirTypeCheckOp {
                                positive: true,
                                ty: s1_ty,
                            }),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                            return_ty: bool_ty,
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(4))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::TypeCheck(MirTypeCheckOp {
                                positive: true,
                                ty: applied_iface_ty,
                            }),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                            return_ty: bool_ty,
                        },
                    },
                    span: span(),
                },
            ],
            ret(Some(MirOperand::Place(MirPlace::local(MirLocalId(4))))),
        )],
        return_ty: bool_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let mut host = InterfaceHost::default();
    let (_, outcome) = lower_decode_run(
        MirProgram {
            functions: vec![func],
        },
        ctx,
        &[Scalar::I64(42)],
        &mut host,
    );
    assert_eq!(outcome, Outcome::Returned(vec![Scalar::I8(1)]));
}

#[test]
fn inf_est_value_type_checks_distinguish_int_u64_and_inf() {
    let mut types = TypeTable::new();
    let val_ty = MirType::semantic(types.primitive(Primitive::Value));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let u64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let inf_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::Inf)));

    let run_check = |target_ty: MirType, mock: MockVal| -> (i8, InterfaceHost) {
        let func = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, val_ty, MirParamMode::Owned)],
            locals: vec![local(0, val_ty), local(1, bool_ty)],
            temps: vec![],
            blocks: vec![blk(
                0,
                vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::TypeCheck(MirTypeCheckOp {
                                positive: true,
                                ty: target_ty,
                            }),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            return_ty: bool_ty,
                        },
                    },
                    span: span(),
                }],
                ret(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
            )],
            return_ty: bool_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        };
        let mut host = InterfaceHost::default();
        let vp = host.alloc_val_ptr(mock);
        let (_, out) = lower_decode_run(
            MirProgram {
                functions: vec![func],
            },
            MirValidationContext::new(&types),
            &[Scalar::Ptr(vp)],
            &mut host,
        );
        let Outcome::Returned(vals) = out else {
            panic!("expected return, got {out:?}");
        };
        (s_i8(vals[0]), host)
    };

    assert_eq!(run_check(int_ty, MockVal::Int(7)).0, 1);
    assert_eq!(run_check(u64_ty, MockVal::Int(7)).0, 1);
    assert_eq!(run_check(inf_ty, MockVal::Int(7)).0, 1);
    assert_eq!(run_check(int_ty, MockVal::BigInt).0, 0);
    assert_eq!(run_check(u64_ty, MockVal::BigInt).0, 0);
    let (inf_hit, host) = run_check(inf_ty, MockVal::BigInt);
    assert_eq!(inf_hit, 1);
    assert_eq!(host.valor_is_calls, vec![VALOR_CLASS_NUMERUS]);
    assert_eq!(run_check(int_ty, MockVal::Float).0, 0);
    assert_eq!(run_check(inf_ty, MockVal::Float).0, 0);
    assert_eq!(run_check(int_ty, MockVal::Text("7".into())).0, 0);
}

#[test]
fn io_fault_panic_text_includes_payload_fields() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let path_sym = interner.intern("path");
    let msg_sym = interner.intern("refused item");
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let never_ty = MirType::semantic(types.primitive(Primitive::Never));
    let enum_def = DefId(200);
    let var_io = DefId(201);
    let var_nf = DefId(202);
    let enum_ty = MirType::semantic(types.intern(Type::Enum(enum_def)));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.enum_variants.insert(enum_def, vec![var_nf, var_io]);
    ctx.variant_parents.insert(var_nf, enum_def);
    ctx.variant_parents.insert(var_io, enum_def);
    ctx.variant_positions.insert(var_nf, 0);
    ctx.variant_positions.insert(var_io, 1);
    ctx.variant_fields.insert(var_nf, Default::default());
    ctx.variant_field_order.insert(var_nf, vec![]);
    ctx.variant_fields.insert(var_io, Default::default());
    ctx.variant_fields
        .get_mut(&var_io)
        .expect("io fields")
        .insert(path_sym, str_ty);
    ctx.variant_field_order.insert(var_io, vec![path_sym]);
    ctx.display_names.insert(enum_def, "IoFault".into());
    ctx.display_names.insert(var_nf, "IoFault.NotFound".into());
    ctx.display_names.insert(var_io, "IoFault.Io".into());

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, enum_ty)],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![
                construct(
                    0,
                    MirAggregate {
                        kind: MirAggregateKind::EnumVariant(var_io),
                        ty: enum_ty,
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: path_sym,
                            value: MirOperand::Constant(MirConstant::String(msg_sym)),
                        }]),
                    },
                ),
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Panic,
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            return_ty: never_ty,
                        },
                    },
                    span: span(),
                },
            ],
            MirTerminator {
                kind: MirTerminatorKind::Unreachable,
                span: span(),
            },
        )],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let mut host = InterfaceHost::default();
    let (_, out) = lower_decode_run(
        MirProgram {
            functions: vec![func],
        },
        ctx,
        &[],
        &mut host,
    );
    assert!(matches!(out, Outcome::Trapped { .. }));
    assert_eq!(host.traps.len(), 1);
    assert_eq!(
        host.traps[0].0,
        "ERR011 IoFault.Io { path = \"refused item\" }"
    );
}

#[test]
fn empty_pilcrow_spec_renders_unicode_infinities_for_floats() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let empty_sym = interner.intern("");
    let f64_ty = MirType::semantic(types.primitive(Primitive::Float));
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let never_ty = MirType::semantic(types.primitive(Primitive::Never));

    let run_fmt = |val: f64| -> String {
        let func = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, f64_ty, MirParamMode::Owned)],
            locals: vec![local(0, f64_ty), local(1, str_ty)],
            temps: vec![],
            blocks: vec![blk(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(1))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::FormatValue { spec: empty_sym },
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                return_ty: str_ty,
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Panic,
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                                return_ty: never_ty,
                            },
                        },
                        span: span(),
                    },
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Unreachable,
                    span: span(),
                },
            )],
            return_ty: str_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        };
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let mut host = InterfaceHost::default();
        let (decoded, out) = lower_decode_run(
            MirProgram {
                functions: vec![func],
            },
            ctx,
            &[Scalar::F64(val)],
            &mut host,
        );
        assert!(matches!(out, Outcome::Trapped { .. }));
        assert!(
            !decoded
                .imports
                .iter()
                .any(|i| i.name == SYMBOL_FORMAT_FLOAT_SPEC),
            "empty spec must not introduce format_float_spec import"
        );
        host.traps[0].0.clone()
    };

    assert_eq!(run_fmt(f64::NEG_INFINITY), "-∞");
    assert_eq!(run_fmt(f64::INFINITY), "∞");
}

#[test]
fn boxed_struct_and_list_box_into_valor_ledger_in_declaration_order() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let x_sym = interner.intern("x");
    let y_sym = interner.intern("y");
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let val_ty = MirType::semantic(types.primitive(Primitive::Value));
    let p_def = DefId(300);
    let p_ty = MirType::semantic(types.intern(Type::Struct(p_def)));
    let list_ty = MirType::semantic(types.intern(Type::Array(p_ty.semantic_id())));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.struct_field_order.insert(p_def, vec![x_sym, y_sym]);
    ctx.struct_fields.insert(p_def, Default::default());
    let fm = ctx.struct_fields.get_mut(&p_def).expect("fields");
    fm.insert(x_sym, int_ty);
    fm.insert(y_sym, int_ty);

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, p_ty), local(1, list_ty), local(2, val_ty)],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![
                construct(
                    0,
                    MirAggregate {
                        kind: MirAggregateKind::Struct(p_def),
                        ty: p_ty,
                        fields: MirAggregateFields::Named(vec![
                            MirNamedOperand {
                                name: x_sym,
                                value: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            MirNamedOperand {
                                name: y_sym,
                                value: MirOperand::Constant(MirConstant::Int(2)),
                            },
                        ]),
                    },
                ),
                construct(
                    1,
                    MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: list_ty,
                        fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        )]),
                    },
                ),
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                flavor: MirConversionFlavor::Runtime,
                                source_ty: list_ty,
                                target_ty: val_ty,
                                params: vec![],
                                recovery: None,
                                recovery_block: None,
                                struct_defaults: vec![],
                                store: None,
                            }),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                            return_ty: val_ty,
                        },
                    },
                    span: span(),
                },
            ],
            ret(Some(MirOperand::Place(MirPlace::local(MirLocalId(2))))),
        )],
        return_ty: val_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let mut host = InterfaceHost::default();
    let (_, out) = lower_decode_run(
        MirProgram {
            functions: vec![func],
        },
        ctx,
        &[],
        &mut host,
    );
    let Outcome::Returned(vals) = out else {
        panic!("expected return, got {out:?}");
    };
    let arr_ptr = s_ptr(vals[0]);
    let Some(MockVal::Array(elems)) = host.values.get(&arr_ptr) else {
        panic!("expected MockVal::Array");
    };
    assert_eq!(elems.len(), 1);
    let obj_ptr = u64::from_ne_bytes(elems[0].to_ne_bytes());
    let Some(MockVal::Ledger(entries)) = host.values.get(&obj_ptr) else {
        panic!(
            "expected MockVal::Ledger, got {:?}",
            host.values.get(&obj_ptr)
        );
    };
    let keys: Vec<&str> = entries.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(keys, vec!["x", "y"]);
    let x_ptr = u64::from_ne_bytes(entries[0].1.to_ne_bytes());
    let y_ptr = u64::from_ne_bytes(entries[1].1.to_ne_bytes());
    assert_eq!(host.values.get(&x_ptr), Some(&MockVal::Int(1)));
    assert_eq!(host.values.get(&y_ptr), Some(&MockVal::Int(2)));
}

#[test]
fn nested_list_of_boxed_structs_boxes_recursively() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let x_sym = interner.intern("x");
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let val_ty = MirType::semantic(types.primitive(Primitive::Value));
    let p_def = DefId(310);
    let p_ty = MirType::semantic(types.intern(Type::Struct(p_def)));
    let inner_list_ty = MirType::semantic(types.intern(Type::Array(p_ty.semantic_id())));
    let outer_list_ty = MirType::semantic(types.intern(Type::Array(inner_list_ty.semantic_id())));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.struct_field_order.insert(p_def, vec![x_sym]);
    ctx.struct_fields.insert(p_def, Default::default());
    ctx.struct_fields
        .get_mut(&p_def)
        .expect("fields")
        .insert(x_sym, int_ty);

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![
            local(0, p_ty),
            local(1, inner_list_ty),
            local(2, outer_list_ty),
            local(3, val_ty),
        ],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![
                construct(
                    0,
                    MirAggregate {
                        kind: MirAggregateKind::Struct(p_def),
                        ty: p_ty,
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: x_sym,
                            value: MirOperand::Constant(MirConstant::Int(9)),
                        }]),
                    },
                ),
                construct(
                    1,
                    MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: inner_list_ty,
                        fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        )]),
                    },
                ),
                construct(
                    2,
                    MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: outer_list_ty,
                        fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        )]),
                    },
                ),
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                flavor: MirConversionFlavor::Runtime,
                                source_ty: outer_list_ty,
                                target_ty: val_ty,
                                params: vec![],
                                recovery: None,
                                recovery_block: None,
                                struct_defaults: vec![],
                                store: None,
                            }),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                            return_ty: val_ty,
                        },
                    },
                    span: span(),
                },
            ],
            ret(Some(MirOperand::Place(MirPlace::local(MirLocalId(3))))),
        )],
        return_ty: val_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let mut host = InterfaceHost::default();
    let (_, out) = lower_decode_run(
        MirProgram {
            functions: vec![func],
        },
        ctx,
        &[],
        &mut host,
    );
    let Outcome::Returned(vals) = out else {
        panic!("expected return, got {out:?}");
    };
    let outer_ptr = s_ptr(vals[0]);
    let Some(MockVal::Array(outer)) = host.values.get(&outer_ptr) else {
        panic!("expected outer array");
    };
    assert_eq!(outer.len(), 1);
    let inner_ptr = u64::from_ne_bytes(outer[0].to_ne_bytes());
    let Some(MockVal::Array(inner)) = host.values.get(&inner_ptr) else {
        panic!("expected inner array");
    };
    assert_eq!(inner.len(), 1);
    let obj_ptr = u64::from_ne_bytes(inner[0].to_ne_bytes());
    let Some(MockVal::Ledger(entries)) = host.values.get(&obj_ptr) else {
        panic!("expected ledger object");
    };
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].0, "x");
    let x_ptr = u64::from_ne_bytes(entries[0].1.to_ne_bytes());
    assert_eq!(host.values.get(&x_ptr), Some(&MockVal::Int(9)));
}

#[test]
fn classify_ref_allows_mut_interface_union_of_boxed_structs() {
    use radix_types::SemanticMutability;

    let mut types = TypeTable::new();
    let iface = DefId(400);
    let s1 = DefId(401);
    let s2 = DefId(402);
    let _s1_ty = types.intern(Type::Struct(s1));
    let _s2_ty = types.intern(Type::Struct(s2));
    let iface_ty = types.intern(Type::Interface(iface));
    let mut_iface_ty = types.intern(Type::Ref(SemanticMutability::Mutable, iface_ty));

    let mut ctx = MirValidationContext::new(&types);
    ctx.struct_contracts
        .insert(s1, [iface].into_iter().collect());
    ctx.struct_contracts
        .insert(s2, [iface].into_iter().collect());

    let repr = crate::layout::classify_repr(&ctx, MirType::semantic(mut_iface_ty), "test")
        .expect("mut interface with 2 implementors classifies");
    let ValueRepr::Physical(layout) = repr else {
        panic!("expected Physical Union, got {repr:?}");
    };
    assert_eq!((layout.size, layout.align), (16, 8));
    let AggregateLayoutKind::Union { members, .. } = layout.kind else {
        panic!("expected Union kind");
    };
    assert_eq!(members.len(), 2);
}

#[test]
fn bytes_handle_display_formats_hex_bytes_and_empty() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let tmpl = interner.intern("§");
    let bytes_ty = MirType::semantic(types.primitive(Primitive::Bytes));
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let never_ty = MirType::semantic(types.primitive(Primitive::Never));

    let run_display = |raw: &[u8]| -> String {
        let func = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, bytes_ty), local(1, str_ty)],
            temps: vec![],
            blocks: vec![blk(
                0,
                vec![
                    assign(
                        0,
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Bytes(
                            raw.to_vec(),
                        ))),
                        bytes_ty,
                    ),
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(1))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::FormatString { template: tmpl },
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                return_ty: str_ty,
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Panic,
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                                return_ty: never_ty,
                            },
                        },
                        span: span(),
                    },
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Unreachable,
                    span: span(),
                },
            )],
            return_ty: str_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        };
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let mut host = InterfaceHost::default();
        let (_, out) = lower_decode_run(
            MirProgram {
                functions: vec![func],
            },
            ctx,
            &[],
            &mut host,
        );
        assert!(matches!(out, Outcome::Trapped { .. }));
        host.traps[0].0.clone()
    };

    assert_eq!(run_display(&[0x00, 0x0a, 0xff]), "[0x00, 0x0a, 0xff]");
    assert_eq!(run_display(&[]), "[]");
}

#[test]
fn box_struct_uses_json_wire_keys_and_formats_instant_as_text() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let event_def = DefId(910);
    let at_sym = interner.intern("at");
    let count_sym = interner.intern("count");
    let event_ty = MirType::semantic(types.intern(Type::Struct(event_def)));
    let ins_ty = MirType::semantic(types.primitive(Primitive::Instant));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let json_ty = MirType::semantic(types.primitive(Primitive::Json));

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![
            local(0, str_ty),
            local(1, event_ty),
            local(2, json_ty),
            local(3, ins_ty),
        ],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![
                assign(
                    0,
                    0,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::String(
                        interner.intern("1979-05-27T07:32:00Z"),
                    ))),
                    str_ty,
                ),
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                source_ty: str_ty,
                                target_ty: ins_ty,
                                params: vec![],
                                recovery: None,
                                recovery_block: None,
                                flavor: MirConversionFlavor::Runtime,
                                struct_defaults: vec![],
                                store: None,
                            }),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            return_ty: ins_ty,
                        },
                    },
                    span: span(),
                },
                construct(
                    1,
                    MirAggregate {
                        kind: MirAggregateKind::Struct(event_def),
                        ty: event_ty,
                        fields: MirAggregateFields::Named(vec![
                            MirNamedOperand {
                                name: at_sym,
                                value: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                            },
                            MirNamedOperand {
                                name: count_sym,
                                value: MirOperand::Constant(MirConstant::Int(7)),
                            },
                        ]),
                    },
                ),
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                source_ty: event_ty,
                                target_ty: json_ty,
                                params: vec![],
                                recovery: None,
                                recovery_block: None,
                                flavor: MirConversionFlavor::Runtime,
                                struct_defaults: vec![],
                                store: None,
                            }),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                            return_ty: json_ty,
                        },
                    },
                    span: span(),
                },
            ],
            ret(Some(MirOperand::Place(MirPlace::local(MirLocalId(2))))),
        )],
        return_ty: json_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.struct_fields.insert(
        event_def,
        [(at_sym, ins_ty), (count_sym, int_ty)]
            .into_iter()
            .collect(),
    );
    ctx.struct_field_order
        .insert(event_def, vec![at_sym, count_sym]);
    ctx.json_struct_field_keys.insert(
        event_def,
        [(at_sym, "occurred \"at\"".to_owned())]
            .into_iter()
            .collect(),
    );

    let mut host = InterfaceHost::default();
    let (dec, out) = lower_decode_run(
        MirProgram {
            functions: vec![func],
        },
        ctx,
        &[],
        &mut host,
    );
    assert!(
        dec.imports
            .iter()
            .any(|i| i.name == SYMBOL_INSTANS_GET_TEXT),
        "expected instans_get_text import for instant field boxing"
    );
    assert!(
        dec.imports.iter().any(|i| i.name == SYMBOL_VALOR_TEXT),
        "expected valor_text import for instant wire text"
    );
    let Outcome::Returned(vals) = out else {
        panic!("expected Returned, got {out:?}");
    };
    let ptr = s_ptr(vals[0]);
    let Some(MockVal::Ledger(entries)) = host.values.get(&ptr) else {
        panic!("expected Ledger value, got {:?}", host.values.get(&ptr));
    };
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].0, "occurred \"at\"");
    assert_eq!(
        host.values.get(&(entries[0].1 as u64)),
        Some(&MockVal::Text("1979-05-27T07:32:00Z".to_owned()))
    );
    assert_eq!(entries[1].0, "count");
    assert_eq!(
        host.values.get(&(entries[1].1 as u64)),
        Some(&MockVal::Int(7))
    );
}

#[test]
fn json_nested_missing_field_in_list_and_map_triggers_recovery() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let leaf_def = DefId(920);
    let cfg_def = DefId(921);
    let ratio_sym = interner.intern("ratio");
    let leaves_sym = interner.intern("leaves");
    let index_sym = interner.intern("index");
    let ok_sym = interner.intern("ok");
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let json_ty = MirType::semantic(types.primitive(Primitive::Json));
    let leaf_ty = MirType::semantic(types.intern(Type::Struct(leaf_def)));
    let list_leaf_ty = MirType::semantic(types.intern(Type::Array(leaf_ty.semantic_id())));
    let map_leaf_ty =
        MirType::semantic(types.intern(Type::Map(str_ty.semantic_id(), leaf_ty.semantic_id())));
    let cfg_ty = MirType::semantic(types.intern(Type::Struct(cfg_def)));

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, json_ty, MirParamMode::Owned)],
        locals: vec![
            local(0, json_ty),
            local(1, cfg_ty),
            local(2, cfg_ty),
            local(3, int_ty),
            local(4, list_leaf_ty),
            local(5, map_leaf_ty),
        ],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![
                construct(
                    4,
                    MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: list_leaf_ty,
                        fields: MirAggregateFields::Ordered(vec![]),
                    },
                ),
                construct(
                    5,
                    MirAggregate {
                        kind: MirAggregateKind::Map,
                        ty: map_leaf_ty,
                        fields: MirAggregateFields::Keyed(vec![]),
                    },
                ),
                construct(
                    1,
                    MirAggregate {
                        kind: MirAggregateKind::Struct(cfg_def),
                        ty: cfg_ty,
                        fields: MirAggregateFields::Named(vec![
                            MirNamedOperand {
                                name: ok_sym,
                                value: MirOperand::Constant(MirConstant::Int(99)),
                            },
                            MirNamedOperand {
                                name: leaves_sym,
                                value: MirOperand::Place(MirPlace::local(MirLocalId(4))),
                            },
                            MirNamedOperand {
                                name: index_sym,
                                value: MirOperand::Place(MirPlace::local(MirLocalId(5))),
                            },
                        ]),
                    },
                ),
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                source_ty: json_ty,
                                target_ty: cfg_ty,
                                params: vec![],
                                recovery: Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                                recovery_block: None,
                                flavor: MirConversionFlavor::Runtime,
                                struct_defaults: vec![],
                                store: None,
                            }),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            return_ty: cfg_ty,
                        },
                    },
                    span: span(),
                },
                assign(
                    3,
                    0,
                    MirValueKind::Operand(MirOperand::Place(MirPlace {
                        base: radix_mir::MirPlaceBase::Local(MirLocalId(2)),
                        projections: vec![radix_mir::MirProjection::Field(ok_sym)],
                    })),
                    int_ty,
                ),
            ],
            ret(Some(MirOperand::Place(MirPlace::local(MirLocalId(3))))),
        )],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let make_ctx = || {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx.struct_fields
            .insert(leaf_def, [(ratio_sym, int_ty)].into_iter().collect());
        ctx.struct_field_order.insert(leaf_def, vec![ratio_sym]);
        ctx.struct_fields.insert(
            cfg_def,
            [
                (ok_sym, int_ty),
                (leaves_sym, list_leaf_ty),
                (index_sym, map_leaf_ty),
            ]
            .into_iter()
            .collect(),
        );
        ctx.struct_field_order
            .insert(cfg_def, vec![ok_sym, leaves_sym, index_sym]);
        ctx
    };

    let run_case = |missing_in_list: bool, missing_in_map: bool| -> i64 {
        let mut host = InterfaceHost::default();
        let ratio_ptr = host.alloc_val_ptr(MockVal::Int(5));
        let good_leaf = host.alloc_val_ptr(MockVal::Ledger(vec![(
            "ratio".to_owned(),
            ratio_ptr as i64,
        )]));
        let empty_leaf = host.alloc_val_ptr(MockVal::Ledger(vec![]));
        let list_ptr = host.alloc_val_ptr(MockVal::Array(vec![if missing_in_list {
            empty_leaf as i64
        } else {
            good_leaf as i64
        }]));
        let map_ptr = host.alloc_val_ptr(MockVal::Ledger(vec![(
            "k".to_owned(),
            if missing_in_map {
                empty_leaf as i64
            } else {
                good_leaf as i64
            },
        )]));
        let ok_ptr = host.alloc_val_ptr(MockVal::Int(1));
        let root_ptr = host.alloc_val_ptr(MockVal::Ledger(vec![
            ("ok".to_owned(), ok_ptr as i64),
            ("leaves".to_owned(), list_ptr as i64),
            ("index".to_owned(), map_ptr as i64),
        ]));
        let (_, out) = lower_decode_run(
            MirProgram {
                functions: vec![func.clone()],
            },
            make_ctx(),
            &[Scalar::Ptr(root_ptr)],
            &mut host,
        );
        let Outcome::Returned(vals) = out else {
            panic!("expected Returned, got {out:?}");
        };
        s_i64(vals[0])
    };

    assert_eq!(run_case(false, false), 1);
    assert_eq!(run_case(true, false), 99);
    assert_eq!(run_case(false, true), 99);
}

#[test]
fn box_nested_list_recursively_boxes_inner_lists_to_valor() {
    let mut types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let list_int_ty = MirType::semantic(types.intern(Type::Array(int_ty.semantic_id())));
    let list_list_ty = MirType::semantic(types.intern(Type::Array(list_int_ty.semantic_id())));
    let value_ty = MirType::semantic(types.primitive(Primitive::Value));
    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: list_int_ty,
                mutable: false,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: list_int_ty,
                mutable: false,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: list_list_ty,
                mutable: false,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: value_ty,
                mutable: false,
                span: span(),
            },
        ],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: radix_mir::MirAggregate {
                            ty: list_int_ty,
                            kind: radix_mir::MirAggregateKind::Array,
                            fields: radix_mir::MirAggregateFields::Ordered(vec![
                                radix_mir::MirAggregateItem::Operand(MirOperand::Constant(
                                    MirConstant::Int(1),
                                )),
                            ]),
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(1)),
                        aggregate: radix_mir::MirAggregate {
                            ty: list_int_ty,
                            kind: radix_mir::MirAggregateKind::Array,
                            fields: radix_mir::MirAggregateFields::Ordered(vec![
                                radix_mir::MirAggregateItem::Operand(MirOperand::Constant(
                                    MirConstant::Int(2),
                                )),
                                radix_mir::MirAggregateItem::Operand(MirOperand::Constant(
                                    MirConstant::Int(3),
                                )),
                            ]),
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(2)),
                        aggregate: radix_mir::MirAggregate {
                            ty: list_list_ty,
                            kind: radix_mir::MirAggregateKind::Array,
                            fields: radix_mir::MirAggregateFields::Ordered(vec![
                                radix_mir::MirAggregateItem::Operand(MirOperand::Place(
                                    MirPlace::local(MirLocalId(0)),
                                )),
                                radix_mir::MirAggregateItem::Operand(MirOperand::Place(
                                    MirPlace::local(MirLocalId(1)),
                                )),
                            ]),
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                store: None,
                                flavor: MirConversionFlavor::Runtime,
                                source_ty: list_list_ty,
                                target_ty: value_ty,
                                params: vec![],
                                recovery: None,
                                recovery_block: None,
                                struct_defaults: vec![],
                            }),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                            return_ty: value_ty,
                        },
                    },
                    span: span(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(3),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: value_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };
    let mut host = InterfaceHost::default();
    let (_, out) = lower_decode_run(
        MirProgram {
            functions: vec![func],
        },
        MirValidationContext::new(&types),
        &[],
        &mut host,
    );
    let Outcome::Returned(vals) = out else {
        panic!("expected Returned, got {out:?}");
    };
    let boxed_ptr = match vals[0] {
        Scalar::Ptr(p) => p,
        other => panic!("expected Ptr, got {other:?}"),
    };
    let outer_val = host
        .values
        .get(&boxed_ptr)
        .cloned()
        .expect("outer boxed value");
    let MockVal::Array(inner_ptrs) = outer_val else {
        panic!("expected outer MockVal::Array, got {outer_val:?}");
    };
    assert_eq!(inner_ptrs.len(), 2);
    let decode_inner = |p: i64| -> Vec<i64> {
        let v = host
            .values
            .get(&(p as u64))
            .cloned()
            .expect("inner boxed value");
        let MockVal::Array(elems) = v else {
            panic!("expected inner MockVal::Array, got {v:?}");
        };
        elems
    };
    assert_eq!(decode_inner(inner_ptrs[0]), vec![1]);
    assert_eq!(decode_inner(inner_ptrs[1]), vec![2, 3]);
}

#[test]
fn nominal_valor_genus_boxes_checks_round_trips_and_recovers() {
    check_nominal_valor_genus(false);
}

#[test]
fn nominal_struct_literal_in_valor_array_round_trips() {
    check_nominal_valor_genus(true);
}

fn check_nominal_valor_genus(literal_in_array: bool) {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_x = interner.intern("x");
    let sym_y = interner.intern("y");
    let sym_id = interner.intern("id");
    let punctum_def = DefId(950);
    let other_def = DefId(951);
    let int_id = types.primitive(Primitive::Int);
    let str_id = types.primitive(Primitive::String);
    let val_id = types.primitive(Primitive::Value);
    let int_ty = MirType::semantic(int_id);
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let val_ty = MirType::semantic(val_id);
    let map_sv_ty = MirType::semantic(types.intern(Type::Map(str_id, val_id)));
    let punctum_ty = MirType::semantic(types.intern(Type::Struct(punctum_def)));
    let other_ty = MirType::semantic(types.intern(Type::Struct(other_def)));

    let make_ctx = || {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx.display_names.insert(punctum_def, "Punctum".to_owned());
        ctx.display_names.insert(other_def, "Other".to_owned());
        ctx.struct_field_order
            .insert(punctum_def, vec![sym_x, sym_y]);
        ctx.struct_fields.insert(
            punctum_def,
            [(sym_x, int_ty), (sym_y, int_ty)].into_iter().collect(),
        );
        ctx.struct_field_order.insert(other_def, vec![sym_id]);
        ctx.struct_fields
            .insert(other_def, [(sym_id, int_ty)].into_iter().collect());
        ctx
    };

    // 1. Box Punctum { x = 3, y = 4 } -> value via valor_struct_from_ledger.
    let box_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, punctum_ty), local(1, val_ty)],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![
                construct(
                    0,
                    MirAggregate {
                        kind: MirAggregateKind::Struct(punctum_def),
                        ty: punctum_ty,
                        fields: MirAggregateFields::Named(vec![
                            MirNamedOperand {
                                name: sym_x,
                                value: MirOperand::Constant(MirConstant::Int(3)),
                            },
                            MirNamedOperand {
                                name: sym_y,
                                value: MirOperand::Constant(MirConstant::Int(4)),
                            },
                        ]),
                    },
                ),
                if literal_in_array {
                    construct(
                        1,
                        MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: val_ty,
                            fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            )]),
                        },
                    )
                } else {
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(1))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Convert(MirConversion {
                                    store: None,
                                    flavor: MirConversionFlavor::Runtime,
                                    source_ty: punctum_ty,
                                    target_ty: val_ty,
                                    params: vec![],
                                    recovery: None,
                                    recovery_block: None,
                                    struct_defaults: vec![],
                                }),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                return_ty: val_ty,
                            },
                        },
                        span: span(),
                    }
                },
            ],
            ret(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
        )],
        return_ty: val_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let mut host = InterfaceHost::default();
    let (dec_box, out_box) = lower_decode_run(
        MirProgram {
            functions: vec![box_fn],
        },
        make_ctx(),
        &[],
        &mut host,
    );
    assert!(
        dec_box
            .imports
            .iter()
            .any(|i| i.name == SYMBOL_VALOR_STRUCT_FROM_LEDGER),
        "expected valor_struct_from_ledger import"
    );
    let Outcome::Returned(vals) = out_box else {
        panic!("expected Returned, got {out_box:?}");
    };
    let g_ptr = if literal_in_array {
        let Some(MockVal::Array(items)) = host.values.get(&s_ptr(vals[0])) else {
            panic!("expected valor array");
        };
        assert_eq!(items.len(), 1);
        u64::from_ne_bytes(items[0].to_ne_bytes())
    } else {
        s_ptr(vals[0])
    };
    let Some(MockVal::Struct { name, fields }) = host.values.get(&g_ptr).cloned() else {
        panic!(
            "expected MockVal::Struct, got {:?}",
            host.values.get(&g_ptr)
        );
    };
    assert_eq!(name, "Punctum");
    assert_eq!(fields.len(), 2);
    assert_eq!(fields[0].0, "x");
    assert_eq!(
        host.values.get(&(fields[0].1 as u64)),
        Some(&MockVal::Int(3))
    );
    assert_eq!(fields[1].0, "y");
    assert_eq!(
        host.values.get(&(fields[1].1 as u64)),
        Some(&MockVal::Int(4))
    );

    // 2. Round-trip g -> Punctum returns x == 3 (field 0).
    let unbox_punctum_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, val_ty, MirParamMode::Owned)],
        locals: vec![local(0, val_ty), local(1, punctum_ty)],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(MirConversion {
                            store: None,
                            flavor: MirConversionFlavor::Runtime,
                            source_ty: val_ty,
                            target_ty: punctum_ty,
                            params: vec![],
                            recovery: None,
                            recovery_block: None,
                            struct_defaults: vec![],
                        }),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: punctum_ty,
                    },
                },
                span: span(),
            }],
            ret(Some(MirOperand::Place(MirPlace {
                base: radix_mir::MirPlaceBase::Local(MirLocalId(1)),
                projections: vec![radix_mir::MirProjection::Field(sym_x)],
            }))),
        )],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let (dec_rt, out_rt) = lower_decode_run(
        MirProgram {
            functions: vec![unbox_punctum_fn.clone()],
        },
        make_ctx(),
        &[Scalar::Ptr(g_ptr)],
        &mut host,
    );
    assert!(
        dec_rt
            .imports
            .iter()
            .any(|i| i.name == SYMBOL_VALOR_IS_GENUS_OR_MAP)
    );
    assert!(
        dec_rt
            .imports
            .iter()
            .any(|i| i.name == SYMBOL_VALOR_GET_STRUCT_MAP_OR)
    );
    let Outcome::Returned(rt_vals) = out_rt else {
        panic!("expected Returned, got {out_rt:?}");
    };
    assert_eq!(s_i64(rt_vals[0]), 3);

    // 3. Converting TAG_MAP {"x": 10} -> Punctum still succeeds with default y = 0.
    let x_val_ptr = host.alloc_val_ptr(MockVal::Int(10));
    let map_val_ptr = host.alloc_val_ptr(MockVal::Ledger(vec![("x".to_owned(), x_val_ptr as i64)]));
    let (_, out_map) = lower_decode_run(
        MirProgram {
            functions: vec![unbox_punctum_fn],
        },
        make_ctx(),
        &[Scalar::Ptr(map_val_ptr)],
        &mut host,
    );
    let Outcome::Returned(map_vals) = out_map else {
        panic!("expected Returned, got {out_map:?}");
    };
    assert_eq!(s_i64(map_vals[0]), 10);

    // 4. Converting g (Punctum) -> Other ⊥ Other { id = 99 } fails valor_is_genus_or_map and returns 99.
    let recover_other_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, val_ty, MirParamMode::Owned)],
        locals: vec![local(0, val_ty), local(1, other_ty), local(2, other_ty)],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![
                construct(
                    1,
                    MirAggregate {
                        kind: MirAggregateKind::Struct(other_def),
                        ty: other_ty,
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: sym_id,
                            value: MirOperand::Constant(MirConstant::Int(99)),
                        }]),
                    },
                ),
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                store: None,
                                flavor: MirConversionFlavor::Runtime,
                                source_ty: val_ty,
                                target_ty: other_ty,
                                params: vec![],
                                recovery: Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                                recovery_block: None,
                                struct_defaults: vec![],
                            }),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            return_ty: other_ty,
                        },
                    },
                    span: span(),
                },
            ],
            ret(Some(MirOperand::Place(MirPlace {
                base: radix_mir::MirPlaceBase::Local(MirLocalId(2)),
                projections: vec![radix_mir::MirProjection::Field(sym_id)],
            }))),
        )],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let (_, out_rec) = lower_decode_run(
        MirProgram {
            functions: vec![recover_other_fn],
        },
        make_ctx(),
        &[Scalar::Ptr(g_ptr)],
        &mut host,
    );
    let Outcome::Returned(rec_vals) = out_rec else {
        panic!("expected Returned, got {out_rec:?}");
    };
    assert_eq!(s_i64(rec_vals[0]), 99);

    // 5. Type checks: g ⊨ Punctum == true, g ⊨ Other == false, g ⊨ map<string, value> == false, g ⊨ int == false.
    let mut run_check = |target_ty: MirType| -> i8 {
        let chk_fn = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, val_ty, MirParamMode::Owned)],
            locals: vec![local(0, val_ty), local(1, bool_ty)],
            temps: vec![],
            blocks: vec![blk(
                0,
                vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::TypeCheck(MirTypeCheckOp {
                                ty: target_ty,
                                positive: true,
                            }),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            return_ty: bool_ty,
                        },
                    },
                    span: span(),
                }],
                ret(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
            )],
            return_ty: bool_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        };
        let (_, out) = lower_decode_run(
            MirProgram {
                functions: vec![chk_fn],
            },
            make_ctx(),
            &[Scalar::Ptr(g_ptr)],
            &mut host,
        );
        let Outcome::Returned(vs) = out else {
            panic!("expected Returned, got {out:?}");
        };
        s_i8(vs[0])
    };
    assert_eq!(run_check(punctum_ty), 1);
    assert_eq!(run_check(other_ty), 0);
    assert_eq!(run_check(map_sv_ty), 0);
    assert_eq!(run_check(int_ty), 0);
}
