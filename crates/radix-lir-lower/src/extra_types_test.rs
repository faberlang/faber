//! Decoded-LIR oracle tests for DAG memoization, `Primitive::Unknown`,
//! `Type::Ref`, `Primitive::Signed`/`Unsigned`, `Type::BoundedBytes`, and
//! `Type::Queue`/`Stack`/`BoundedQueue`/`BoundedStack`.

use crate::layout::{HandleKind, ValueRepr, classify_repr};
use crate::{LowerError, ScalarPolicy, lower_program, sexp, validate};
use radix_abi::{
    SYMBOL_ARENA_ALLOC, SYMBOL_ARRAY_GET, SYMBOL_ARRAY_IS_EMPTY, SYMBOL_ARRAY_LENGTH,
    SYMBOL_ARRAY_NEW, SYMBOL_ARRAY_OPT_OUT, SYMBOL_ARRAY_PUSH, SYMBOL_ASCII_FROM_TEXT,
    SYMBOL_INTERVAL_END, SYMBOL_INTERVAL_INCLUSIVE, SYMBOL_INTERVAL_NEW,
    SYMBOL_INTERVAL_NEW_STEPPED, SYMBOL_INTERVAL_START, SYMBOL_INTERVAL_STEP,
    SYMBOL_NUMERIC_PARSE_STATUS, SYMBOL_PARSE_STATUS, SYMBOL_TEXT_EQ, SYMBOL_TEXT_FROM_ASCII,
    SYMBOL_TEXT_INDEX, SYMBOL_TEXT_INDEX_OPT, SYMBOL_TRAP, SYMBOL_WIDE_LIMBS_FROM_I128,
    SYMBOL_WIDE_LIMBS_STORE, SYMBOL_WIDE_LIMBS_TO_NARROW_STORE, TRAP_KIND_PROGRAM_LOGIC,
};
use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{FuncId, Import, Program, TrapKind, Ty};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirConstant, MirFunction, MirFunctionId, MirInterner, MirIntrinsic, MirLocal,
    MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirProgram, MirRuntimeCall,
    MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValue, MirValueId, MirValueKind, ValidatedMir,
};
use radix_types::{BitsWidth, MirCollectionOp, Primitive, SemanticMutability, Type, TypeTable};
use std::collections::BTreeMap;
use std::time::Instant;

#[test]
fn canonical_nested_handle_layout_and_runtime_array_abi() {
    use crate::layout::{AggregateLayoutKind, repr_abi_value_kind};
    use radix_abi::{VALUE_KIND_PTR, VALUE_KIND_TEXT};

    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let byte = types.primitive(Primitive::Bool);
    let optional = types.intern(Type::Option(text));
    let tuple = types.intern(Type::Tuple(vec![byte, optional, text]));
    let capacity = types.intern_index(radix_types::IndexExpr::Literal(2));
    let bounded = types.intern(Type::BoundedArray {
        element: tuple,
        capacity,
    });
    let array = types.intern(Type::Array(text));
    let ctx = MirValidationContext::new(&types);

    let ValueRepr::Physical(layout) =
        classify_repr(&ctx, MirType::semantic(tuple), "test").unwrap()
    else {
        panic!("tuple layout")
    };
    assert_eq!((layout.size, layout.align), (32, 8));
    let AggregateLayoutKind::Tuple(members) = layout.kind else {
        panic!("tuple")
    };
    assert_eq!(
        members.iter().map(|m| m.offset).collect::<Vec<_>>(),
        vec![0, 8, 24]
    );
    let ValueRepr::Physical(option) = &members[1].repr else {
        panic!("option")
    };
    assert_eq!((option.size, option.align), (16, 8));
    assert!(matches!(
        option.kind,
        AggregateLayoutKind::Option {
            payload_offset: 8,
            ..
        }
    ));
    assert_eq!(members[2].repr.storage_size(), 8);
    assert_eq!(Ty::Ptr.byte_size(4), 4);

    let ValueRepr::Physical(layout) =
        classify_repr(&ctx, MirType::semantic(bounded), "test").unwrap()
    else {
        panic!("bounded layout")
    };
    assert_eq!((layout.size, layout.align), (72, 8));
    assert!(matches!(
        layout.kind,
        AggregateLayoutKind::BoundedArray {
            elem_stride: 32,
            data_offset: 8,
            capacity: 2,
            ..
        }
    ));
    let ValueRepr::RuntimeArray(info) =
        classify_repr(&ctx, MirType::semantic(array), "test").unwrap()
    else {
        panic!("runtime array")
    };
    assert_eq!(info.value_kind, VALUE_KIND_TEXT);
    assert_eq!(
        repr_abi_value_kind(&ValueRepr::Handle(HandleKind::Tensor)),
        VALUE_KIND_PTR
    );
}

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

fn assign(dst: MirPlace, vid: u32, kind: MirValueKind, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: dst,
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

fn coll_stmt(
    dst: Option<MirPlace>,
    op: MirCollectionOp,
    args: Vec<MirOperand>,
    return_ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: dst,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args,
                return_ty,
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

fn simple_fn(
    id: u32,
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    return_ty: MirType,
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
        is_arena: false,
        shader_stage: None,
        span: span(),
    }
}

#[derive(Default)]
struct ExtraHost {
    arrays: BTreeMap<u64, Vec<i64>>,
    intervals: BTreeMap<u64, (i64, i64, i32, i64)>,
    next_id: u64,
    parse_status: i32,
    traps: Vec<(String, i32)>,
    text_from_ascii_calls: usize,
    text_index_calls: Vec<i64>,
    text_index_opt_calls: Vec<i64>,
    text_index_outputs: Vec<String>,
    ascii_from_text_outputs: Vec<Vec<u8>>,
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

fn s_ptr(s: Scalar) -> u64 {
    match s {
        Scalar::Ptr(v) => v,
        other => panic!("expected Scalar::Ptr, got {other:?}"),
    }
}

impl ExtraHost {
    fn alloc_array(&mut self, mem: &mut OracleMemory) -> u64 {
        self.next_id += 1;
        let ptr = mem.alloc_bytes(8, 8);
        mem.write(ptr, &self.next_id.to_le_bytes()).unwrap();
        self.arrays.insert(self.next_id, Vec::new());
        ptr
    }

    fn array_id(&self, mem: &OracleMemory, ptr: u64) -> u64 {
        let bytes = mem.read(ptr, 8).unwrap();
        u64::from_le_bytes(bytes.try_into().unwrap())
    }

    fn read_bytes(mem: &OracleMemory, ptr: u64) -> Vec<u8> {
        let len_b = mem.read(ptr, 8).unwrap();
        let len = usize::try_from(u64::from_le_bytes(len_b.try_into().unwrap())).unwrap_or(0);
        mem.read(ptr + 8, len).unwrap().to_vec()
    }
}

impl RuntimeHost for ExtraHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        // Leading arg `args[0]` is canonical `arena: Ptr`.
        match import.name.as_str() {
            SYMBOL_ARENA_ALLOC => {
                let sz = usize::try_from(s_i64(args[1])).unwrap_or(1);
                let al = usize::try_from(s_i64(args[2])).unwrap_or(1);
                Ok(Some(Scalar::Ptr(mem.alloc_bytes(sz, al))))
            }
            SYMBOL_ARRAY_NEW => Ok(Some(Scalar::Ptr(self.alloc_array(mem)))),
            SYMBOL_ARRAY_PUSH => {
                let ptr = s_ptr(args[1]);
                let val = s_i64(args[2]);
                let id = self.array_id(mem, ptr);
                self.arrays.get_mut(&id).unwrap().push(val);
                Ok(Some(Scalar::Ptr(ptr)))
            }
            SYMBOL_ARRAY_LENGTH => {
                let id = self.array_id(mem, s_ptr(args[1]));
                let len = self.arrays.get(&id).map_or(0, |v| v.len() as i64);
                Ok(Some(Scalar::I64(len)))
            }
            SYMBOL_ARRAY_IS_EMPTY => {
                let id = self.array_id(mem, s_ptr(args[1]));
                let empty = self.arrays.get(&id).is_none_or(Vec::is_empty);
                Ok(Some(Scalar::I8(i8::from(empty))))
            }
            SYMBOL_ARRAY_GET => {
                let id = self.array_id(mem, s_ptr(args[1]));
                let idx =
                    usize::try_from(s_i64(args[2])).map_err(|_| TrapKind::IndexOutOfBounds)?;
                let val = self
                    .arrays
                    .get(&id)
                    .and_then(|v| v.get(idx))
                    .copied()
                    .ok_or(TrapKind::IndexOutOfBounds)?;
                Ok(Some(Scalar::I64(val)))
            }
            SYMBOL_ARRAY_OPT_OUT => {
                let id = self.array_id(mem, s_ptr(args[1]));
                let mode = s_i32(args[2]);
                let out_slot = s_ptr(args[4]);
                let arr = self.arrays.get_mut(&id).ok_or(TrapKind::ProgramLogic)?;
                let popped = match mode {
                    x if x == radix_abi::ARRAY_OPTION_INDEX as i32 => {
                        usize::try_from(s_i64(args[3]))
                            .ok()
                            .and_then(|i| arr.get(i).copied())
                    }
                    x if x == radix_abi::ARRAY_OPTION_FIRST as i32 => arr.first().copied(),
                    x if x == radix_abi::ARRAY_OPTION_LAST as i32 => arr.last().copied(),
                    x if x == radix_abi::ARRAY_OPTION_REMOVE_FIRST as i32 => {
                        if arr.is_empty() {
                            None
                        } else {
                            Some(arr.remove(0))
                        }
                    }
                    x if x == radix_abi::ARRAY_OPTION_REMOVE_LAST as i32 => arr.pop(),
                    _ => return Err(TrapKind::ProgramLogic),
                };
                if let Some(v) = popped {
                    mem.write(out_slot, &(v as u64).to_le_bytes())
                        .map_err(|_| TrapKind::ProgramLogic)?;
                    Ok(Some(Scalar::I8(1)))
                } else {
                    Ok(Some(Scalar::I8(0)))
                }
            }
            SYMBOL_INTERVAL_NEW | SYMBOL_INTERVAL_NEW_STEPPED => {
                let start = s_i64(args[1]);
                let end = s_i64(args[2]);
                let inclusive = s_i32(args[3]);
                let step = if import.name == SYMBOL_INTERVAL_NEW_STEPPED {
                    s_i64(args[4])
                } else {
                    1
                };
                self.next_id += 1;
                let id = self.next_id;
                let ptr = mem.alloc_bytes(8, 8);
                mem.write(ptr, &id.to_le_bytes()).unwrap();
                self.intervals.insert(id, (start, end, inclusive, step));
                Ok(Some(Scalar::Ptr(ptr)))
            }
            SYMBOL_INTERVAL_START => {
                let id = self.array_id(mem, s_ptr(args[1]));
                Ok(Some(Scalar::I64(self.intervals[&id].0)))
            }
            SYMBOL_INTERVAL_END => {
                let id = self.array_id(mem, s_ptr(args[1]));
                Ok(Some(Scalar::I64(self.intervals[&id].1)))
            }
            SYMBOL_INTERVAL_INCLUSIVE => {
                let id = self.array_id(mem, s_ptr(args[1]));
                Ok(Some(Scalar::I32(self.intervals[&id].2)))
            }
            SYMBOL_INTERVAL_STEP => {
                let id = self.array_id(mem, s_ptr(args[1]));
                Ok(Some(Scalar::I64(self.intervals[&id].3)))
            }
            SYMBOL_WIDE_LIMBS_FROM_I128 => {
                let dst = s_ptr(args[1]);
                let lo = s_i64(args[2]) as u64;
                let hi = s_i64(args[3]) as u64;
                let val = ((u128::from(hi) << 64) | u128::from(lo)) as i128;
                mem.write(dst + 8, &val.to_le_bytes()).unwrap();
                Ok(None)
            }
            SYMBOL_WIDE_LIMBS_STORE => {
                let dst = s_ptr(args[1]);
                let src = s_ptr(args[2]);
                let raw: [u8; 16] = mem.read(src + 8, 16).unwrap().try_into().unwrap();
                mem.write(dst + 8, &raw).unwrap();
                self.parse_status = 0;
                Ok(None)
            }
            SYMBOL_WIDE_LIMBS_TO_NARROW_STORE => {
                let operand = s_ptr(args[1]);
                let lo_lo = s_i64(args[2]) as u64;
                let lo_hi = s_i64(args[3]) as u64;
                let hi_lo = s_i64(args[4]) as u64;
                let hi_hi = s_i64(args[5]) as u64;
                let lo = ((u128::from(lo_hi) << 64) | u128::from(lo_lo)) as i128;
                let hi = ((u128::from(hi_hi) << 64) | u128::from(hi_lo)) as i128;
                let raw: [u8; 16] = mem.read(operand + 8, 16).unwrap().try_into().unwrap();
                let val = i128::from_le_bytes(raw);
                if val >= lo && val <= hi {
                    self.parse_status = 0;
                    Ok(Some(Scalar::I64(val as i64)))
                } else {
                    self.parse_status = 1;
                    Ok(Some(Scalar::I64(0)))
                }
            }
            SYMBOL_NUMERIC_PARSE_STATUS | SYMBOL_PARSE_STATUS => {
                Ok(Some(Scalar::I32(self.parse_status)))
            }
            SYMBOL_TEXT_FROM_ASCII => {
                self.text_from_ascii_calls += 1;
                let src = s_ptr(args[1]);
                let mut raw = Vec::new();
                let mut off = 0_u64;
                loop {
                    let b = mem.read(src + off, 1).unwrap()[0];
                    if b == 0 {
                        break;
                    }
                    raw.push(b);
                    off += 1;
                }
                let dst = mem.alloc_bytes(8 + raw.len(), 8);
                mem.write(dst, &(raw.len() as u64).to_le_bytes()).unwrap();
                mem.write(dst + 8, &raw).unwrap();
                Ok(Some(Scalar::Ptr(dst)))
            }
            SYMBOL_ASCII_FROM_TEXT => {
                let raw = Self::read_bytes(mem, s_ptr(args[1]));
                self.ascii_from_text_outputs.push(raw.clone());
                let dst = mem.alloc_bytes(raw.len() + 1, 1);
                mem.write(dst, &raw).unwrap();
                mem.write(dst + raw.len() as u64, &[0]).unwrap();
                Ok(Some(Scalar::Ptr(dst)))
            }
            SYMBOL_TEXT_INDEX => {
                let idx = s_i64(args[2]);
                self.text_index_calls.push(idx);
                if idx < 0 {
                    self.traps.push((
                        radix_runtime_contract::trap::text::NEGATIVE_INDEX.to_owned(),
                        TRAP_KIND_PROGRAM_LOGIC,
                    ));
                    return Err(TrapKind::ProgramLogic);
                }
                let raw = Self::read_bytes(mem, s_ptr(args[1]));
                let s = std::str::from_utf8(&raw).unwrap();
                let Some(ch) = usize::try_from(idx).ok().and_then(|i| s.chars().nth(i)) else {
                    self.traps.push((
                        radix_runtime_contract::trap::text::TEXT_INDEX_OUT_OF_BOUNDS.to_owned(),
                        TRAP_KIND_PROGRAM_LOGIC,
                    ));
                    return Err(TrapKind::ProgramLogic);
                };
                let mut buf = [0_u8; 4];
                let ch_bytes = ch.encode_utf8(&mut buf).as_bytes();
                self.text_index_outputs.push(ch.to_string());
                let dst = mem.alloc_bytes(8 + ch_bytes.len(), 8);
                mem.write(dst, &(ch_bytes.len() as u64).to_le_bytes())
                    .unwrap();
                mem.write(dst + 8, ch_bytes).unwrap();
                Ok(Some(Scalar::Ptr(dst)))
            }
            SYMBOL_TEXT_INDEX_OPT => {
                let idx = s_i64(args[2]);
                self.text_index_opt_calls.push(idx);
                let raw = Self::read_bytes(mem, s_ptr(args[1]));
                let s = std::str::from_utf8(&raw).unwrap();
                let Some(ch) = usize::try_from(idx).ok().and_then(|i| s.chars().nth(i)) else {
                    return Ok(Some(Scalar::Ptr(0)));
                };
                let mut buf = [0_u8; 4];
                let ch_bytes = ch.encode_utf8(&mut buf).as_bytes();
                self.text_index_outputs.push(ch.to_string());
                let dst = mem.alloc_bytes(8 + ch_bytes.len(), 8);
                mem.write(dst, &(ch_bytes.len() as u64).to_le_bytes())
                    .unwrap();
                mem.write(dst + 8, ch_bytes).unwrap();
                Ok(Some(Scalar::Ptr(dst)))
            }
            SYMBOL_TEXT_EQ => {
                let a = Self::read_bytes(mem, s_ptr(args[1]));
                let b = Self::read_bytes(mem, s_ptr(args[2]));
                Ok(Some(Scalar::I8(i8::from(a == b))))
            }
            SYMBOL_TRAP => {
                let bytes = Self::read_bytes(mem, s_ptr(args[1]));
                let msg = String::from_utf8_lossy(&bytes).into_owned();
                let kind = s_i32(args[2]);
                self.traps.push((msg, kind));
                Ok(None)
            }
            other => panic!("unexpected import in ExtraHost: {other}"),
        }
    }
}

fn lower_decode_run(
    prog: MirProgram,
    ctx: MirValidationContext<'_>,
    args: &[Scalar],
    host: &mut ExtraHost,
) -> (Program, Outcome) {
    let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("LIR lowering succeeds");
    let enc = sexp::encode(&lir).to_string_pretty();
    let dec = sexp::decode(&enc).expect("LIR decode");
    assert_eq!(enc, sexp::encode(&dec).to_string_pretty());
    let checked = validate(&dec).expect("decoded LIR validates");
    let mut full_args = Vec::with_capacity(args.len() + 1);
    full_args.push(Scalar::Ptr(0)); // canonical `arena: Ptr`
    full_args.extend_from_slice(args);
    let out = run(&checked, FuncId(0), &full_args, host).expect("oracle run");
    (lir, out)
}

#[test]
fn dag_35_level_binary_diamond_struct_validates_in_milliseconds() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f_val = interner.intern("value");
    let f_left = interner.intern("left");
    let f_right = interner.intern("right");
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));

    let cell_def = DefId(10_000);
    let mut prev_id = types.intern(Type::Struct(cell_def));
    let mut orders = vec![(cell_def, vec![f_val])];
    let mut fields = vec![(cell_def, vec![(f_val, i64_t)])];

    for level in 1..=35_u32 {
        let def = DefId(10_000 + level);
        let ty = types.intern(Type::Struct(def));
        let prev_mt = MirType::semantic(prev_id);
        orders.push((def, vec![f_left, f_right]));
        fields.push((def, vec![(f_left, prev_mt), (f_right, prev_mt)]));
        prev_id = ty;
    }

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    for (def, o) in orders {
        ctx.struct_field_order.insert(def, o);
    }
    for (def, f) in fields {
        ctx.struct_fields.insert(def, f.into_iter().collect());
    }

    let root_mt = MirType::semantic(prev_id);
    let prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![param(0, root_mt, MirParamMode::Owned)],
            vec![local(0, root_mt)],
            i64_t,
            vec![blk(
                0,
                vec![],
                ret(MirOperand::Constant(MirConstant::Int(42))),
            )],
        )],
        ..MirProgram::default()
    };

    let start = Instant::now();
    let (_, out) = lower_decode_run(prog, ctx, &[Scalar::Ptr(0)], &mut ExtraHost::default());
    let elapsed = start.elapsed();
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(42)]));
    assert!(
        elapsed.as_secs() < 2,
        "35-level binary diamond struct DAG took {elapsed:?}"
    );
}

#[test]
fn dag_35_level_binary_diamond_enum_validates_in_milliseconds() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f_left = interner.intern("left");
    let f_right = interner.intern("right");
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));

    let leaf_def = DefId(20_000);
    let leaf_var = DefId(21_000);
    let mut prev_id = types.intern(Type::Enum(leaf_def));
    let mut variants = vec![(leaf_def, vec![leaf_var])];
    let mut orders = vec![(leaf_var, vec![f_left])];
    let mut fields = vec![(leaf_var, vec![(f_left, i64_t)])];

    for level in 1..=35_u32 {
        let edef = DefId(20_000 + level);
        let vdef = DefId(21_000 + level);
        let ty = types.intern(Type::Enum(edef));
        let prev_mt = MirType::semantic(prev_id);
        variants.push((edef, vec![vdef]));
        orders.push((vdef, vec![f_left, f_right]));
        fields.push((vdef, vec![(f_left, prev_mt), (f_right, prev_mt)]));
        prev_id = ty;
    }

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    for (edef, vs) in variants {
        ctx.enum_variants.insert(edef, vs);
    }
    for (vdef, o) in orders {
        ctx.variant_field_order.insert(vdef, o);
    }
    for (vdef, f) in fields {
        ctx.variant_fields.insert(vdef, f.into_iter().collect());
    }

    let root_mt = MirType::semantic(prev_id);
    let start = Instant::now();
    let res = classify_repr(&ctx, root_mt, "enum-dag");
    let elapsed = start.elapsed();
    // Inline 35-level binary diamond enum legitimately overflows MAX_PHYSICAL_LAYOUT_BYTES,
    // and must fail fast in O(V + E) instead of hanging for 2^35 visits.
    assert!(matches!(
        res,
        Err(LowerError::Unsupported {
            feature: "aggregate-layout-overflow",
            ..
        })
    ));
    assert!(
        elapsed.as_secs() < 2,
        "35-level binary diamond enum DAG took {elapsed:?}"
    );
}

#[test]
fn unknown_dead_catch_lowers_and_runs() {
    let types = TypeTable::new();
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let unk_t = MirType::semantic(types.primitive(Primitive::Unknown));

    let prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![],
            vec![local(0, i64_t), local(1, unk_t)],
            i64_t,
            vec![
                blk(
                    0,
                    vec![assign(
                        MirPlace::local(MirLocalId(0)),
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(99))),
                        i64_t,
                    )],
                    MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(2)),
                        span: span(),
                    },
                ),
                // Dead catch handler binding `err: Unknown`.
                blk(
                    1,
                    vec![assign(
                        MirPlace::local(MirLocalId(0)),
                        1,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(-1))),
                        i64_t,
                    )],
                    MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(2)),
                        span: span(),
                    },
                ),
                blk(
                    2,
                    vec![],
                    ret(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                ),
            ],
        )],
        ..MirProgram::default()
    };
    let ctx = MirValidationContext::new(&types);
    let (_, out) = lower_decode_run(prog, ctx, &[], &mut ExtraHost::default());
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(99)]));
}

#[test]
fn ref_immutable_and_mutable_handle_borrows_classify_and_refuse_mut_scalar() {
    let mut types = TypeTable::new();
    let i64_id = types.primitive(Primitive::Int);
    let str_id = types.primitive(Primitive::String);
    let b8_id = types.intern(Type::Bits(BitsWidth::B8));
    let arr_b8 = types.intern(Type::Array(b8_id));
    let arr_i64 = types.intern(Type::Array(i64_id));
    let bytes_id = types.primitive(Primitive::Bytes);
    let map_id = types.intern(Type::Map(str_id, i64_id));
    let set_id = types.intern(Type::Set(i64_id));
    let sdef = DefId(30_000);
    let struct_id = types.intern(Type::Struct(sdef));

    let imm_i64 = MirType::semantic(types.intern(Type::Ref(SemanticMutability::Immutable, i64_id)));
    let imm_str = MirType::semantic(types.intern(Type::Ref(SemanticMutability::Immutable, str_id)));
    let imm_arr_b8 =
        MirType::semantic(types.intern(Type::Ref(SemanticMutability::Immutable, arr_b8)));
    let mut_arr = MirType::semantic(types.intern(Type::Ref(SemanticMutability::Mutable, arr_i64)));
    let mut_bytes =
        MirType::semantic(types.intern(Type::Ref(SemanticMutability::Mutable, bytes_id)));
    let mut_map = MirType::semantic(types.intern(Type::Ref(SemanticMutability::Mutable, map_id)));
    let mut_set = MirType::semantic(types.intern(Type::Ref(SemanticMutability::Mutable, set_id)));
    let mut_struct =
        MirType::semantic(types.intern(Type::Ref(SemanticMutability::Mutable, struct_id)));
    let mut_i64 = MirType::semantic(types.intern(Type::Ref(SemanticMutability::Mutable, i64_id)));

    let mut ctx = MirValidationContext::new(&types);
    ctx.struct_field_order.insert(sdef, vec![]);
    ctx.struct_fields.insert(sdef, Default::default());

    assert!(matches!(
        classify_repr(&ctx, imm_i64, "imm-i64").unwrap(),
        ValueRepr::Scalar(s) if s.ty == Ty::I64
    ));
    assert!(matches!(
        classify_repr(&ctx, imm_str, "imm-str").unwrap(),
        ValueRepr::Handle(HandleKind::Text)
    ));
    assert!(matches!(
        classify_repr(&ctx, imm_arr_b8, "imm-arr-b8").unwrap(),
        ValueRepr::RuntimeArray(_)
    ));
    assert!(matches!(
        classify_repr(&ctx, mut_arr, "mut-arr").unwrap(),
        ValueRepr::RuntimeArray(_)
    ));
    assert!(matches!(
        classify_repr(&ctx, mut_bytes, "mut-bytes").unwrap(),
        ValueRepr::Handle(HandleKind::Bytes)
    ));
    assert!(matches!(
        classify_repr(&ctx, mut_map, "mut-map").unwrap(),
        ValueRepr::Handle(HandleKind::Map)
    ));
    assert!(matches!(
        classify_repr(&ctx, mut_set, "mut-set").unwrap(),
        ValueRepr::Handle(HandleKind::Set)
    ));
    assert!(matches!(
        classify_repr(&ctx, mut_struct, "mut-struct").unwrap(),
        ValueRepr::Handle(HandleKind::BoxedStruct(d)) if d == sdef
    ));
    assert!(matches!(
        classify_repr(&ctx, mut_i64, "mut-i64"),
        Err(LowerError::Unsupported {
            feature: "non-scalar-type",
            ..
        })
    ));
}

#[test]
fn signed_and_unsigned_bare_primitives_run_with_exact_signedness() {
    let types = TypeTable::new();
    let signed_t = MirType::semantic(types.primitive(Primitive::Signed));
    let unsigned_t = MirType::semantic(types.primitive(Primitive::Unsigned));
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));

    let ctx = MirValidationContext::new(&types);
    assert!(matches!(
        classify_repr(&ctx, signed_t, "signed").unwrap(),
        ValueRepr::Scalar(s) if s.ty == Ty::I64 && s.policy == ScalarPolicy::TrappingSigned && s.bit_width == 64
    ));
    assert!(matches!(
        classify_repr(&ctx, unsigned_t, "unsigned").unwrap(),
        ValueRepr::Scalar(s) if s.ty == Ty::I64 && s.policy == ScalarPolicy::TrappingUnsigned && s.bit_width == 64
    ));

    // Verify u64 comparison: (u64::MAX > 1) is true (unsigned, NOT -1 > 1!).
    let prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![
                param(0, unsigned_t, MirParamMode::Owned),
                param(1, unsigned_t, MirParamMode::Owned),
            ],
            vec![local(0, unsigned_t), local(1, unsigned_t), local(2, bool_t)],
            bool_t,
            vec![blk(
                0,
                vec![assign(
                    MirPlace::local(MirLocalId(2)),
                    0,
                    MirValueKind::Binary {
                        op: MirBinOp::Gt,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    },
                    bool_t,
                )],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
            )],
        )],
        ..MirProgram::default()
    };
    let (_, out) = lower_decode_run(
        prog,
        MirValidationContext::new(&types),
        &[Scalar::I64(u64::MAX as i64), Scalar::I64(1)],
        &mut ExtraHost::default(),
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::I8(1)]));
}

#[test]
fn bounded_bytes_length_empty_index_opt_first_last_and_oob_trap() {
    let mut types = TypeTable::new();
    // Ensure `u8` is interned so MIR validation resolves `Type::BoundedBytes` element type.
    let u8_t =
        MirType::semantic(types.sized_numeric(Primitive::Int, radix_types::NumericWidth::U8));
    let cap = types.intern_index(radix_types::IndexExpr::Literal(4));
    let bb_t = MirType::semantic(types.intern(Type::BoundedBytes { capacity: cap }));
    let opt_u8_t = MirType::semantic(types.intern(Type::Option(u8_t.semantic_id())));
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));

    let ctx = MirValidationContext::new(&types);
    assert!(matches!(
        classify_repr(&ctx, bb_t, "bounded-bytes").unwrap(),
        ValueRepr::Handle(HandleKind::Bytes)
    ));

    // fn 0(idx: i64) -> i64
    let prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![param(0, i64_t, MirParamMode::Owned)],
            vec![
                local(0, i64_t),
                local(1, bb_t),
                local(2, i64_t),
                local(3, bool_t),
                local(4, u8_t),
                local(5, opt_u8_t),
            ],
            i64_t,
            vec![blk(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(1)),
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Bytes(vec![
                            0x10, 0x20, 0x30,
                        ]))),
                        bb_t,
                    ),
                    coll_stmt(
                        Some(MirPlace::local(MirLocalId(2))),
                        MirCollectionOp::Length,
                        vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                        i64_t,
                    ),
                    coll_stmt(
                        Some(MirPlace::local(MirLocalId(3))),
                        MirCollectionOp::IsEmpty,
                        vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                        bool_t,
                    ),
                    coll_stmt(
                        Some(MirPlace::local(MirLocalId(4))),
                        MirCollectionOp::Index,
                        vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        ],
                        u8_t,
                    ),
                    coll_stmt(
                        Some(MirPlace::local(MirLocalId(5))),
                        MirCollectionOp::Last,
                        vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                        opt_u8_t,
                    ),
                ],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
            )],
        )],
        ..MirProgram::default()
    };

    let (_, ok) = lower_decode_run(
        prog.clone(),
        MirValidationContext::new(&types),
        &[Scalar::I64(1)],
        &mut ExtraHost::default(),
    );
    assert_eq!(ok, Outcome::Returned(vec![Scalar::I64(3)]));

    let (_, oob) = lower_decode_run(
        prog,
        MirValidationContext::new(&types),
        &[Scalar::I64(3)],
        &mut ExtraHost::default(),
    );
    assert_eq!(
        oob,
        Outcome::Trapped {
            kind: TrapKind::IndexOutOfBounds,
            site: 0
        }
    );
}

#[test]
fn queue_stack_fifo_lifo_and_bounded_capacity_trap() {
    let mut types = TypeTable::new();
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));
    let opt_i64_t = MirType::semantic(types.intern(Type::Option(i64_t.semantic_id())));
    let cap2 = types.intern_index(radix_types::IndexExpr::Literal(2));
    let bq_t = MirType::semantic(types.intern(Type::BoundedQueue {
        element: i64_t.semantic_id(),
        capacity: cap2,
    }));
    let bs_t = MirType::semantic(types.intern(Type::BoundedStack {
        element: i64_t.semantic_id(),
        capacity: cap2,
    }));
    let q_t = MirType::semantic(types.intern(Type::Queue(i64_t.semantic_id())));
    let s_t = MirType::semantic(types.intern(Type::Stack(i64_t.semantic_id())));
    let void_t = MirType::semantic(types.primitive(Primitive::Void));

    let ctx = MirValidationContext::new(&types);
    for t in [q_t, s_t, bq_t, bs_t] {
        assert!(matches!(
            classify_repr(&ctx, t, "q/s").unwrap(),
            ValueRepr::RuntimeArray(_)
        ));
    }

    let prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![param(0, bool_t, MirParamMode::Owned)],
            vec![
                local(0, bool_t),
                local(1, bq_t),
                local(2, opt_i64_t),
                local(3, i64_t),
            ],
            i64_t,
            vec![
                blk(
                    0,
                    vec![
                        MirStatement {
                            kind: MirStatementKind::Construct {
                                destination: MirPlace::local(MirLocalId(1)),
                                aggregate: MirAggregate {
                                    kind: MirAggregateKind::Array,
                                    ty: bq_t,
                                    fields: MirAggregateFields::Ordered(vec![
                                        MirAggregateItem::Operand(MirOperand::Constant(
                                            MirConstant::Int(10),
                                        )),
                                    ]),
                                },
                            },
                            span: span(),
                        },
                        coll_stmt(
                            None,
                            MirCollectionOp::Append,
                            vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                MirOperand::Constant(MirConstant::Int(20)),
                            ],
                            void_t,
                        ),
                    ],
                    MirTerminator {
                        kind: MirTerminatorKind::Branch {
                            condition: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            then_block: MirBlockId(1),
                            else_block: MirBlockId(2),
                        },
                        span: span(),
                    },
                ),
                blk(
                    1,
                    vec![coll_stmt(
                        None,
                        MirCollectionOp::Append,
                        vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Constant(MirConstant::Int(30)),
                        ],
                        void_t,
                    )],
                    MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(2)),
                        span: span(),
                    },
                ),
                blk(
                    2,
                    vec![
                        coll_stmt(
                            Some(MirPlace::local(MirLocalId(2))),
                            MirCollectionOp::RemoveFirst,
                            vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                            opt_i64_t,
                        ),
                        coll_stmt(
                            Some(MirPlace::local(MirLocalId(3))),
                            MirCollectionOp::Length,
                            vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                            i64_t,
                        ),
                    ],
                    ret(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
                ),
            ],
        )],
        ..MirProgram::default()
    };

    let (_, fit) = lower_decode_run(
        prog.clone(),
        MirValidationContext::new(&types),
        &[Scalar::I8(0)],
        &mut ExtraHost::default(),
    );
    assert_eq!(fit, Outcome::Returned(vec![Scalar::I64(1)]));

    let mut trap_host = ExtraHost::default();
    let (_, trapped) = lower_decode_run(
        prog,
        MirValidationContext::new(&types),
        &[Scalar::I8(1)],
        &mut trap_host,
    );
    assert_eq!(
        trapped,
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            site: 0
        }
    );
    assert_eq!(
        trap_host.traps,
        vec![(
            radix_runtime_contract::trap::text::BOUNDED_COLLECTION_PUSH_AT_CAPACITY.to_owned(),
            TRAP_KIND_PROGRAM_LOGIC,
        )]
    );
}

#[test]
fn bounded_bytes_u64_high_index_returns_none_and_traps_direct() {
    let mut types = TypeTable::new();
    let u8_t =
        MirType::semantic(types.sized_numeric(Primitive::Int, radix_types::NumericWidth::U8));
    let u64_t =
        MirType::semantic(types.sized_numeric(Primitive::Int, radix_types::NumericWidth::U64));
    let cap = types.intern_index(radix_types::IndexExpr::Literal(4));
    let bb_t = MirType::semantic(types.intern(Type::BoundedBytes { capacity: cap }));
    let opt_u8_t = MirType::semantic(types.intern(Type::Option(u8_t.semantic_id())));
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));

    // Note: `radix_mir::validate::type::require_numerus_index` accepts `u64` (rejecting `u128`
    // on bytes). Verify high `u64` indices (> `i64::MAX`, including `u64::MAX`) yield `none`
    // on `Option` index and trap `IndexOutOfBounds` on direct index.
    let opt_prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![param(0, u64_t, MirParamMode::Owned)],
            vec![
                local(0, u64_t),
                local(1, bb_t),
                local(2, opt_u8_t),
                local(3, bool_t),
            ],
            bool_t,
            vec![blk(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(1)),
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Bytes(vec![
                            0x41, 0x42, 0x43,
                        ]))),
                        bb_t,
                    ),
                    coll_stmt(
                        Some(MirPlace::local(MirLocalId(2))),
                        MirCollectionOp::Index,
                        vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        ],
                        opt_u8_t,
                    ),
                    assign(
                        MirPlace::local(MirLocalId(3)),
                        1,
                        MirValueKind::Option(radix_mir::MirOptionOp::IsNotNil(MirOperand::Place(
                            MirPlace::local(MirLocalId(2)),
                        ))),
                        bool_t,
                    ),
                ],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
            )],
        )],
        ..MirProgram::default()
    };

    for hi in [u64::MAX, 1_u64 << 63] {
        let (_, is_some_hi) = lower_decode_run(
            opt_prog.clone(),
            MirValidationContext::new(&types),
            &[Scalar::I64(hi as i64)],
            &mut ExtraHost::default(),
        );
        assert_eq!(is_some_hi, Outcome::Returned(vec![Scalar::I8(0)]));
    }

    let (_, is_some_zero) = lower_decode_run(
        opt_prog,
        MirValidationContext::new(&types),
        &[Scalar::I64(0)],
        &mut ExtraHost::default(),
    );
    assert_eq!(is_some_zero, Outcome::Returned(vec![Scalar::I8(1)]));

    let direct_prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![param(0, u64_t, MirParamMode::Owned)],
            vec![local(0, u64_t), local(1, bb_t), local(2, u8_t)],
            u8_t,
            vec![blk(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(1)),
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Bytes(vec![
                            0x41, 0x42, 0x43,
                        ]))),
                        bb_t,
                    ),
                    coll_stmt(
                        Some(MirPlace::local(MirLocalId(2))),
                        MirCollectionOp::Index,
                        vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        ],
                        u8_t,
                    ),
                ],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
            )],
        )],
        ..MirProgram::default()
    };

    let (_, oob) = lower_decode_run(
        direct_prog,
        MirValidationContext::new(&types),
        &[Scalar::I64((1_u64 << 63) as i64)],
        &mut ExtraHost::default(),
    );
    assert_eq!(
        oob,
        Outcome::Trapped {
            kind: TrapKind::IndexOutOfBounds,
            site: 0
        }
    );
}

#[test]
fn mut_ref_bounded_stack_push_traps_at_capacity() {
    let mut types = TypeTable::new();
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let void_t = MirType::semantic(types.primitive(Primitive::Void));
    let cap1 = types.intern_index(radix_types::IndexExpr::Literal(1));
    let bs_id = types.intern(Type::BoundedStack {
        element: i64_t.semantic_id(),
        capacity: cap1,
    });
    let bs_t = MirType::semantic(bs_id);
    let mut_ref_bs_t =
        MirType::semantic(types.intern(Type::Ref(SemanticMutability::Mutable, bs_id)));

    // fn 0 constructs `BoundedStack<i64, 1>` and calls fn 1(`&mut s`), which pushes twice.
    // The 1st push fits; the 2nd push must trap with `BOUNDED_COLLECTION_PUSH_AT_CAPACITY`.
    let prog = MirProgram {
        functions: vec![
            simple_fn(
                0,
                vec![],
                vec![local(0, bs_t), local(1, mut_ref_bs_t), local(2, i64_t)],
                i64_t,
                vec![blk(
                    0,
                    vec![
                        MirStatement {
                            kind: MirStatementKind::Construct {
                                destination: MirPlace::local(MirLocalId(0)),
                                aggregate: MirAggregate {
                                    kind: MirAggregateKind::Array,
                                    ty: bs_t,
                                    fields: MirAggregateFields::Ordered(vec![]),
                                },
                            },
                            span: span(),
                        },
                        assign(
                            MirPlace::local(MirLocalId(1)),
                            0,
                            MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(
                                0,
                            )))),
                            mut_ref_bs_t,
                        ),
                        MirStatement {
                            kind: MirStatementKind::Call {
                                destination: Some(MirPlace::local(MirLocalId(2))),
                                callee: radix_mir::MirCallee::Function(MirFunctionId(1)),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                            },
                            span: span(),
                        },
                    ],
                    ret(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                )],
            ),
            simple_fn(
                1,
                vec![param(0, mut_ref_bs_t, MirParamMode::MutRef)],
                vec![local(0, mut_ref_bs_t), local(1, i64_t)],
                i64_t,
                vec![blk(
                    0,
                    vec![
                        coll_stmt(
                            None,
                            MirCollectionOp::Append,
                            vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Constant(MirConstant::Int(10)),
                            ],
                            void_t,
                        ),
                        coll_stmt(
                            None,
                            MirCollectionOp::Append,
                            vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Constant(MirConstant::Int(20)),
                            ],
                            void_t,
                        ),
                        coll_stmt(
                            Some(MirPlace::local(MirLocalId(1))),
                            MirCollectionOp::Length,
                            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            i64_t,
                        ),
                    ],
                    ret(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                )],
            ),
        ],
        ..MirProgram::default()
    };

    let mut host = ExtraHost::default();
    let (_, trapped) = lower_decode_run(prog, MirValidationContext::new(&types), &[], &mut host);
    assert_eq!(
        trapped,
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            site: 0
        }
    );
    assert_eq!(
        host.traps,
        vec![(
            radix_runtime_contract::trap::text::BOUNDED_COLLECTION_PUSH_AT_CAPACITY.to_owned(),
            TRAP_KIND_PROGRAM_LOGIC,
        )]
    );
}

#[test]
fn bytes_projection_index_read_write_and_oob_traps() {
    use radix_mir::MirProjection;
    let mut types = TypeTable::new();
    let cap4 = types.intern_index(radix_types::IndexExpr::Literal(4));
    let bb_t = MirType::semantic(types.intern(Type::BoundedBytes { capacity: cap4 }));
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let u8_t = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::U8,
    )));
    let b8_t = MirType::semantic(types.intern(Type::Bits(BitsWidth::B8)));

    let bytes_t = MirType::semantic(types.primitive(Primitive::Bytes));
    let step1 = types.intern_index(radix_types::IndexExpr::Literal(1));
    let range_t = MirType::semantic(types.intern(Type::Range(i64_t.semantic_id(), step1)));
    let _ = b8_t;

    // Copy literal bytes into a mutable arena buffer via `[0..3]`, write `w[0] = 0x5A`,
    // then read `w[idx]` via `MirProjection::Index`.
    let make_prog = |idx_ty: MirType| MirProgram {
        functions: vec![simple_fn(
            0,
            vec![param(0, idx_ty, MirParamMode::Owned)],
            vec![
                local(0, idx_ty),
                local(1, bb_t),
                local(2, range_t),
                local(3, bytes_t),
                local(4, u8_t),
            ],
            u8_t,
            vec![blk(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(1)),
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Bytes(vec![
                            0x11, 0x22, 0x33,
                        ]))),
                        bb_t,
                    ),
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(2)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Interval { inclusive: false },
                                ty: range_t,
                                fields: MirAggregateFields::Ordered(vec![
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(0),
                                    )),
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(3),
                                    )),
                                ]),
                            },
                        },
                        span: span(),
                    },
                    coll_stmt(
                        Some(MirPlace::local(MirLocalId(3))),
                        MirCollectionOp::Index,
                        vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Place(MirPlace::local(MirLocalId(2))),
                        ],
                        bytes_t,
                    ),
                    assign(
                        MirPlace {
                            base: radix_mir::MirPlaceBase::Local(MirLocalId(3)),
                            projections: vec![MirProjection::Index(MirOperand::Constant(
                                MirConstant::Int(0),
                            ))],
                        },
                        1,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(0x5A))),
                        u8_t,
                    ),
                    assign(
                        MirPlace::local(MirLocalId(4)),
                        2,
                        MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: radix_mir::MirPlaceBase::Local(MirLocalId(3)),
                            projections: vec![MirProjection::Index(MirOperand::Place(
                                MirPlace::local(MirLocalId(0)),
                            ))],
                        })),
                        u8_t,
                    ),
                ],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(4)))),
            )],
        )],
        ..MirProgram::default()
    };

    let (_, r0) = lower_decode_run(
        make_prog(i64_t),
        MirValidationContext::new(&types),
        &[Scalar::I64(0)],
        &mut ExtraHost::default(),
    );
    assert_eq!(r0, Outcome::Returned(vec![Scalar::I8(0x5A)]));

    let (_, r1) = lower_decode_run(
        make_prog(i64_t),
        MirValidationContext::new(&types),
        &[Scalar::I64(2)],
        &mut ExtraHost::default(),
    );
    assert_eq!(r1, Outcome::Returned(vec![Scalar::I8(0x33)]));

    let (_, neg) = lower_decode_run(
        make_prog(i64_t),
        MirValidationContext::new(&types),
        &[Scalar::I64(-1)],
        &mut ExtraHost::default(),
    );
    assert_eq!(
        neg,
        Outcome::Trapped {
            kind: TrapKind::IndexOutOfBounds,
            site: 0
        }
    );

    let (_, hi) = lower_decode_run(
        make_prog(i64_t),
        MirValidationContext::new(&types),
        &[Scalar::I64(3)],
        &mut ExtraHost::default(),
    );
    assert_eq!(
        hi,
        Outcome::Trapped {
            kind: TrapKind::IndexOutOfBounds,
            site: 0
        }
    );

    let u64_t = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::U64,
    )));
    let (_, oob_u64) = lower_decode_run(
        make_prog(u64_t),
        MirValidationContext::new(&types),
        &[Scalar::I64((1_u64 << 63) as i64)],
        &mut ExtraHost::default(),
    );
    assert_eq!(
        oob_u64,
        Outcome::Trapped {
            kind: TrapKind::IndexOutOfBounds,
            site: 0
        }
    );
}

#[test]
fn bytes_interval_window_exclusive_inclusive_stepped_empty_and_oob() {
    let mut types = TypeTable::new();
    let cap5 = types.intern_index(radix_types::IndexExpr::Literal(5));
    let bb_t = MirType::semantic(types.intern(Type::BoundedBytes { capacity: cap5 }));
    let bytes_t = MirType::semantic(types.primitive(Primitive::Bytes));
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let u8_t = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::U8,
    )));
    let step1 = types.intern_index(radix_types::IndexExpr::Literal(1));
    let range_t = MirType::semantic(types.intern(Type::Range(i64_t.semantic_id(), step1)));

    // Slice `[10, 20, 30, 40, 50]` with interval `(start, end, inclusive, step)`,
    // then return `window[pick]` (when `pick >= 0`) or `window.length()` (when `pick < 0`).
    let make_prog = |inclusive: bool, step: Option<i64>, pick: i64| {
        let mut fields = vec![
            MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
            MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
        ];
        if let Some(s) = step {
            fields.push(MirAggregateItem::Operand(MirOperand::Constant(
                MirConstant::Int(s),
            )));
        }
        let ret_ty = if pick < 0 { i64_t } else { u8_t };
        let mut stmts = vec![
            assign(
                MirPlace::local(MirLocalId(2)),
                0,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Bytes(vec![
                    10, 20, 30, 40, 50,
                ]))),
                bb_t,
            ),
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(3)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Interval { inclusive },
                        ty: range_t,
                        fields: MirAggregateFields::Ordered(fields),
                    },
                },
                span: span(),
            },
            coll_stmt(
                Some(MirPlace::local(MirLocalId(4))),
                MirCollectionOp::Index,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    MirOperand::Place(MirPlace::local(MirLocalId(3))),
                ],
                bytes_t,
            ),
        ];
        let ret_local = if pick < 0 {
            stmts.push(coll_stmt(
                Some(MirPlace::local(MirLocalId(5))),
                MirCollectionOp::Length,
                vec![MirOperand::Place(MirPlace::local(MirLocalId(4)))],
                i64_t,
            ));
            MirLocalId(5)
        } else {
            stmts.push(coll_stmt(
                Some(MirPlace::local(MirLocalId(6))),
                MirCollectionOp::Index,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(4))),
                    MirOperand::Constant(MirConstant::Int(pick)),
                ],
                u8_t,
            ));
            MirLocalId(6)
        };
        MirProgram {
            functions: vec![simple_fn(
                0,
                vec![
                    param(0, i64_t, MirParamMode::Owned),
                    param(1, i64_t, MirParamMode::Owned),
                ],
                vec![
                    local(0, i64_t),
                    local(1, i64_t),
                    local(2, bb_t),
                    local(3, range_t),
                    local(4, bytes_t),
                    local(5, i64_t),
                    local(6, u8_t),
                ],
                ret_ty,
                vec![blk(
                    0,
                    stmts,
                    ret(MirOperand::Place(MirPlace::local(ret_local))),
                )],
            )],
            ..MirProgram::default()
        }
    };

    let (_, empty) = lower_decode_run(
        make_prog(false, None, -1),
        MirValidationContext::new(&types),
        &[Scalar::I64(2), Scalar::I64(2)],
        &mut ExtraHost::default(),
    );
    assert_eq!(empty, Outcome::Returned(vec![Scalar::I64(0)]));

    let (_, exc) = lower_decode_run(
        make_prog(false, None, 1),
        MirValidationContext::new(&types),
        &[Scalar::I64(1), Scalar::I64(3)],
        &mut ExtraHost::default(),
    );
    assert_eq!(exc, Outcome::Returned(vec![Scalar::I8(30)]));

    let (_, inc) = lower_decode_run(
        make_prog(true, None, 2),
        MirValidationContext::new(&types),
        &[Scalar::I64(1), Scalar::I64(3)],
        &mut ExtraHost::default(),
    );
    assert_eq!(inc, Outcome::Returned(vec![Scalar::I8(40)]));

    let (_, stepped) = lower_decode_run(
        make_prog(false, Some(2), 2),
        MirValidationContext::new(&types),
        &[Scalar::I64(0), Scalar::I64(5)],
        &mut ExtraHost::default(),
    );
    assert_eq!(stepped, Outcome::Returned(vec![Scalar::I8(50)]));

    let mut host = ExtraHost::default();
    let (_, oob) = lower_decode_run(
        make_prog(false, None, 0),
        MirValidationContext::new(&types),
        &[Scalar::I64(0), Scalar::I64(6)],
        &mut host,
    );
    assert_eq!(
        oob,
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            site: 0
        }
    );
    assert_eq!(
        host.traps,
        vec![(
            radix_runtime_contract::trap::text::LIST_WINDOW_OUT_OF_BOUNDS.to_owned(),
            TRAP_KIND_PROGRAM_LOGIC,
        )]
    );

    let mut neg_host = ExtraHost::default();
    let (_, neg) = lower_decode_run(
        make_prog(false, None, 0),
        MirValidationContext::new(&types),
        &[Scalar::I64(-1), Scalar::I64(2)],
        &mut neg_host,
    );
    assert_eq!(
        neg,
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            site: 0
        }
    );
    assert_eq!(
        neg_host.traps,
        vec![(
            radix_runtime_contract::trap::text::NEGATIVE_INDEX.to_owned(),
            TRAP_KIND_PROGRAM_LOGIC,
        )]
    );
}

#[test]
fn wide_and_i128_indices_check_full_width_on_runtime_and_bounded_arrays() {
    use radix_mir::MirProjection;
    let mut types = TypeTable::new();
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let i128_t = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::SignedBits(128),
    )));
    let w129_t = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::SignedBits(129),
    )));
    let list_t = MirType::semantic(types.intern(Type::Array(i64_t.semantic_id())));
    let cap2 = types.intern_index(radix_types::IndexExpr::Literal(2));
    let barr_t = MirType::semantic(types.intern(Type::BoundedArray {
        element: i64_t.semantic_id(),
        capacity: cap2,
    }));
    let opt_i64_t = MirType::semantic(types.intern(Type::Option(i64_t.semantic_id())));

    // 1. RuntimeArray indexed by `signed[129]` (via MirProjection::Index)
    let make_rt_prog = || MirProgram {
        functions: vec![simple_fn(
            0,
            vec![param(0, i128_t, MirParamMode::Owned)],
            vec![
                local(0, i128_t),
                local(1, w129_t),
                local(2, list_t),
                local(3, i64_t),
            ],
            i64_t,
            vec![blk(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(1)),
                        0,
                        MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                        w129_t,
                    ),
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(2)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Array,
                                ty: list_t,
                                fields: MirAggregateFields::Ordered(vec![
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(42),
                                    )),
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(99),
                                    )),
                                ]),
                            },
                        },
                        span: span(),
                    },
                    assign(
                        MirPlace::local(MirLocalId(3)),
                        1,
                        MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: radix_mir::MirPlaceBase::Local(MirLocalId(2)),
                            projections: vec![MirProjection::Index(MirOperand::Place(
                                MirPlace::local(MirLocalId(1)),
                            ))],
                        })),
                        i64_t,
                    ),
                ],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
            )],
        )],
        ..MirProgram::default()
    };

    let (_, ok) = lower_decode_run(
        make_rt_prog(),
        MirValidationContext::new(&types),
        &[Scalar::I128(1)],
        &mut ExtraHost::default(),
    );
    assert_eq!(ok, Outcome::Returned(vec![Scalar::I64(99)]));

    let mut rt_host = ExtraHost::default();
    let (_, trapped) = lower_decode_run(
        make_rt_prog(),
        MirValidationContext::new(&types),
        &[Scalar::I128(1_i128 << 64)],
        &mut rt_host,
    );
    assert_eq!(
        trapped,
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            site: 0
        }
    );
    assert_eq!(
        rt_host.traps,
        vec![(
            radix_runtime_contract::trap::text::INTEGER_INDEX_OUT_OF_RANGE.to_owned(),
            TRAP_KIND_PROGRAM_LOGIC,
        )]
    );

    // 2. Option-returning RuntimeArray `MirCollectionOp::Index` with `signed[129]` = 2^64 yields None.
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));
    let opt_prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![param(0, i128_t, MirParamMode::Owned)],
            vec![
                local(0, i128_t),
                local(1, w129_t),
                local(2, list_t),
                local(3, opt_i64_t),
                local(4, bool_t),
            ],
            bool_t,
            vec![blk(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(1)),
                        0,
                        MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                        w129_t,
                    ),
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(2)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Array,
                                ty: list_t,
                                fields: MirAggregateFields::Ordered(vec![
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(42),
                                    )),
                                ]),
                            },
                        },
                        span: span(),
                    },
                    coll_stmt(
                        Some(MirPlace::local(MirLocalId(3))),
                        MirCollectionOp::Index,
                        vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        ],
                        opt_i64_t,
                    ),
                    assign(
                        MirPlace::local(MirLocalId(4)),
                        1,
                        MirValueKind::Option(radix_mir::MirOptionOp::IsNotNil(MirOperand::Place(
                            MirPlace::local(MirLocalId(3)),
                        ))),
                        bool_t,
                    ),
                ],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(4)))),
            )],
        )],
        ..MirProgram::default()
    };
    let (_, none_out) = lower_decode_run(
        opt_prog,
        MirValidationContext::new(&types),
        &[Scalar::I128(1_i128 << 64)],
        &mut ExtraHost::default(),
    );
    assert_eq!(none_out, Outcome::Returned(vec![Scalar::I8(0)]));

    // 3. BoundedArray indexed by `u64` = 2^63 must trap `IndexOutOfBounds` (not wrap negative).
    let u64_t = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::U64,
    )));
    let barr_prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![param(0, u64_t, MirParamMode::Owned)],
            vec![local(0, u64_t), local(1, barr_t), local(2, i64_t)],
            i64_t,
            vec![blk(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(1)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Array,
                                ty: barr_t,
                                fields: MirAggregateFields::Ordered(vec![
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(7),
                                    )),
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(8),
                                    )),
                                ]),
                            },
                        },
                        span: span(),
                    },
                    assign(
                        MirPlace::local(MirLocalId(2)),
                        0,
                        MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: radix_mir::MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![MirProjection::Index(MirOperand::Place(
                                MirPlace::local(MirLocalId(0)),
                            ))],
                        })),
                        i64_t,
                    ),
                ],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
            )],
        )],
        ..MirProgram::default()
    };
    let mut b_host = ExtraHost::default();
    let (_, b_oob) = lower_decode_run(
        barr_prog,
        MirValidationContext::new(&types),
        &[Scalar::I64((1_u64 << 63) as i64)],
        &mut b_host,
    );
    assert_eq!(
        b_oob,
        Outcome::Trapped {
            kind: TrapKind::IndexOutOfBounds,
            site: 0
        }
    );
}

#[test]
fn wide_and_i128_indices_on_text_and_ascii() {
    use radix_mir::MirProjection;
    use radix_runtime_contract::trap::text::{
        INTEGER_INDEX_OUT_OF_RANGE, NEGATIVE_INDEX, TEXT_INDEX_OUT_OF_BOUNDS,
    };

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let abc = interner.intern("abc");
    let text_t = MirType::semantic(types.primitive(Primitive::String));
    let ascii_t = MirType::semantic(types.primitive(Primitive::Ascii));
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));
    let opt_text_t = MirType::semantic(types.intern(Type::Option(text_t.semantic_id())));
    let opt_ascii_t = MirType::semantic(types.intern(Type::Option(ascii_t.semantic_id())));
    let cap1 = types.intern_index(radix_types::IndexExpr::Literal(1));
    let cap3 = types.intern_index(radix_types::IndexExpr::Literal(3));
    let bstr1_t = MirType::semantic(types.intern(Type::BoundedString { capacity: cap1 }));
    let bstr3_t = MirType::semantic(types.intern(Type::BoundedString { capacity: cap3 }));
    let bascii1_t = MirType::semantic(types.intern(Type::BoundedAscii { capacity: cap1 }));
    let bascii3_t = MirType::semantic(types.intern(Type::BoundedAscii { capacity: cap3 }));
    let opt_bstr1_t = MirType::semantic(types.intern(Type::Option(bstr1_t.semantic_id())));
    let opt_bascii1_t = MirType::semantic(types.intern(Type::Option(bascii1_t.semantic_id())));
    let i128_t = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::SignedBits(128),
    )));
    let u128_t = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::UnsignedBits(128),
    )));
    let w129_t = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::SignedBits(129),
    )));

    let make_proj_prog_typed =
        |recv_t: MirType, out_t: MirType, recv_const: MirConstant, idx_t: MirType, wide: bool| {
            let idx_local = if wide { MirLocalId(1) } else { MirLocalId(0) };
            let recv_local = MirLocalId(2);
            let out_local = MirLocalId(3);
            let mut stmts = Vec::new();
            if wide {
                stmts.push(assign(
                    MirPlace::local(MirLocalId(1)),
                    0,
                    MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                    w129_t,
                ));
            }
            stmts.push(assign(
                MirPlace::local(recv_local),
                1,
                MirValueKind::Operand(MirOperand::Constant(recv_const)),
                recv_t,
            ));
            stmts.push(assign(
                MirPlace::local(out_local),
                2,
                MirValueKind::Operand(MirOperand::Place(MirPlace {
                    base: radix_mir::MirPlaceBase::Local(recv_local),
                    projections: vec![MirProjection::Index(MirOperand::Place(MirPlace::local(
                        idx_local,
                    )))],
                })),
                out_t,
            ));
            MirProgram {
                functions: vec![simple_fn(
                    0,
                    vec![param(0, idx_t, MirParamMode::Owned)],
                    vec![
                        local(0, idx_t),
                        local(1, w129_t),
                        local(2, recv_t),
                        local(3, out_t),
                    ],
                    out_t,
                    vec![blk(
                        0,
                        stmts,
                        ret(MirOperand::Place(MirPlace::local(out_local))),
                    )],
                )],
                ..MirProgram::default()
            }
        };

    let make_proj_prog = |recv_t: MirType, recv_const: MirConstant, idx_t: MirType, wide: bool| {
        make_proj_prog_typed(recv_t, recv_t, recv_const, idx_t, wide)
    };

    let make_coll_prog = |recv_t: MirType,
                          recv_const: MirConstant,
                          idx_t: MirType,
                          wide: bool,
                          ret_t: MirType,
                          is_opt: bool| {
        let idx_local = if wide { MirLocalId(1) } else { MirLocalId(0) };
        let mut stmts = Vec::new();
        if wide {
            stmts.push(assign(
                MirPlace::local(MirLocalId(1)),
                0,
                MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                w129_t,
            ));
        }
        stmts.push(assign(
            MirPlace::local(MirLocalId(2)),
            1,
            MirValueKind::Operand(MirOperand::Constant(recv_const)),
            recv_t,
        ));
        stmts.push(coll_stmt(
            Some(MirPlace::local(MirLocalId(3))),
            MirCollectionOp::Index,
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(2))),
                MirOperand::Place(MirPlace::local(idx_local)),
            ],
            ret_t,
        ));
        let (fn_ret, term) = if is_opt {
            stmts.push(assign(
                MirPlace::local(MirLocalId(4)),
                2,
                MirValueKind::Option(radix_mir::MirOptionOp::IsNotNil(MirOperand::Place(
                    MirPlace::local(MirLocalId(3)),
                ))),
                bool_t,
            ));
            (
                bool_t,
                ret(MirOperand::Place(MirPlace::local(MirLocalId(4)))),
            )
        } else {
            (
                ret_t,
                ret(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
            )
        };
        MirProgram {
            functions: vec![simple_fn(
                0,
                vec![param(0, idx_t, MirParamMode::Owned)],
                vec![
                    local(0, idx_t),
                    local(1, w129_t),
                    local(2, recv_t),
                    local(3, ret_t),
                    local(4, bool_t),
                ],
                fn_ret,
                vec![blk(0, stmts, term)],
            )],
            ..MirProgram::default()
        }
    };

    let make_ctx = || {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx
    };

    let run_checked_trap = |prog: MirProgram, idx: i128, expected_msg: &str| {
        let mut host = ExtraHost::default();
        let (_, out) = lower_decode_run(prog, make_ctx(), &[Scalar::I128(idx)], &mut host);
        assert_eq!(
            out,
            Outcome::Trapped {
                kind: TrapKind::ProgramLogic,
                site: 0
            }
        );
        assert_eq!(
            host.traps,
            vec![(expected_msg.to_owned(), TRAP_KIND_PROGRAM_LOGIC)]
        );
        host
    };

    // 1. Text projection indexing: I128 signed, U128 unsigned, and signed[129] WideLimbs
    let mut host = ExtraHost::default();
    let (_, ok) = lower_decode_run(
        make_proj_prog(text_t, MirConstant::String(abc), i128_t, false),
        make_ctx(),
        &[Scalar::I128(1)],
        &mut host,
    );
    assert!(matches!(ok, Outcome::Returned(_)));
    assert_eq!(host.text_index_calls, vec![1]);
    assert_eq!(host.text_index_outputs, vec!["b"]);

    let host = run_checked_trap(
        make_proj_prog(text_t, MirConstant::String(abc), i128_t, false),
        1_i128 << 64,
        INTEGER_INDEX_OUT_OF_RANGE,
    );
    assert!(host.text_index_calls.is_empty());

    let host = run_checked_trap(
        make_proj_prog(text_t, MirConstant::String(abc), i128_t, false),
        -(1_i128 << 64),
        INTEGER_INDEX_OUT_OF_RANGE,
    );
    assert!(host.text_index_calls.is_empty());

    let host = run_checked_trap(
        make_proj_prog(text_t, MirConstant::String(abc), i128_t, false),
        -1,
        NEGATIVE_INDEX,
    );
    assert_eq!(host.text_index_calls, vec![-1]);

    let mut host = ExtraHost::default();
    let (_, ok) = lower_decode_run(
        make_proj_prog(text_t, MirConstant::String(abc), u128_t, false),
        make_ctx(),
        &[Scalar::I128(2)],
        &mut host,
    );
    assert!(matches!(ok, Outcome::Returned(_)));
    assert_eq!(host.text_index_calls, vec![2]);
    assert_eq!(host.text_index_outputs, vec!["c"]);

    let host = run_checked_trap(
        make_proj_prog(text_t, MirConstant::String(abc), u128_t, false),
        1_i128 << 64,
        INTEGER_INDEX_OUT_OF_RANGE,
    );
    assert!(host.text_index_calls.is_empty());

    let mut host = ExtraHost::default();
    let (_, ok) = lower_decode_run(
        make_proj_prog(text_t, MirConstant::String(abc), i128_t, true),
        make_ctx(),
        &[Scalar::I128(0)],
        &mut host,
    );
    assert!(matches!(ok, Outcome::Returned(_)));
    assert_eq!(host.text_index_calls, vec![0]);
    assert_eq!(host.text_index_outputs, vec!["a"]);

    let host = run_checked_trap(
        make_proj_prog(text_t, MirConstant::String(abc), i128_t, true),
        1_i128 << 64,
        INTEGER_INDEX_OUT_OF_RANGE,
    );
    assert!(host.text_index_calls.is_empty());

    let host = run_checked_trap(
        make_proj_prog(text_t, MirConstant::String(abc), i128_t, true),
        -1,
        NEGATIVE_INDEX,
    );
    assert_eq!(host.text_index_calls, vec![-1]);

    // 2. Ascii projection indexing: I128 and signed[129]
    let mut host = ExtraHost::default();
    let (_, ok) = lower_decode_run(
        make_proj_prog(ascii_t, MirConstant::Ascii(abc), i128_t, false),
        make_ctx(),
        &[Scalar::I128(1)],
        &mut host,
    );
    assert!(matches!(ok, Outcome::Returned(_)));
    assert_eq!(host.text_from_ascii_calls, 1);
    assert_eq!(host.text_index_calls, vec![1]);
    assert_eq!(host.ascii_from_text_outputs, vec![b"b".to_vec()]);

    let host = run_checked_trap(
        make_proj_prog(ascii_t, MirConstant::Ascii(abc), i128_t, false),
        1_i128 << 64,
        INTEGER_INDEX_OUT_OF_RANGE,
    );
    assert!(host.text_index_calls.is_empty());

    let mut host = ExtraHost::default();
    let (_, ok) = lower_decode_run(
        make_proj_prog(ascii_t, MirConstant::Ascii(abc), i128_t, true),
        make_ctx(),
        &[Scalar::I128(2)],
        &mut host,
    );
    assert!(matches!(ok, Outcome::Returned(_)));
    assert_eq!(host.text_from_ascii_calls, 1);
    assert_eq!(host.text_index_calls, vec![2]);
    assert_eq!(host.ascii_from_text_outputs, vec![b"c".to_vec()]);

    let host = run_checked_trap(
        make_proj_prog(ascii_t, MirConstant::Ascii(abc), i128_t, true),
        1_i128 << 64,
        INTEGER_INDEX_OUT_OF_RANGE,
    );
    assert!(host.text_index_calls.is_empty());

    // 3. Collection indexing returning Text (checked)
    let mut host = ExtraHost::default();
    let (_, ok) = lower_decode_run(
        make_coll_prog(
            text_t,
            MirConstant::String(abc),
            i128_t,
            true,
            text_t,
            false,
        ),
        make_ctx(),
        &[Scalar::I128(2)],
        &mut host,
    );
    assert!(matches!(ok, Outcome::Returned(_)));
    assert_eq!(host.text_index_calls, vec![2]);
    assert_eq!(host.text_index_outputs, vec!["c"]);

    let host = run_checked_trap(
        make_coll_prog(
            text_t,
            MirConstant::String(abc),
            i128_t,
            true,
            text_t,
            false,
        ),
        1_i128 << 64,
        INTEGER_INDEX_OUT_OF_RANGE,
    );
    assert!(host.text_index_calls.is_empty());

    let host = run_checked_trap(
        make_coll_prog(
            text_t,
            MirConstant::String(abc),
            i128_t,
            true,
            text_t,
            false,
        ),
        -1,
        NEGATIVE_INDEX,
    );
    assert_eq!(host.text_index_calls, vec![-1]);

    let host = run_checked_trap(
        make_coll_prog(
            text_t,
            MirConstant::String(abc),
            i128_t,
            true,
            text_t,
            false,
        ),
        3,
        TEXT_INDEX_OUT_OF_BOUNDS,
    );
    assert_eq!(host.text_index_calls, vec![3]);

    // 4. Collection indexing returning Option<Text> and Option<Ascii>
    for (idx_t, wide, idx, expect_some, expect_passed) in [
        (i128_t, false, 1_i128, 1_i8, 1_i64),
        (i128_t, false, 1_i128 << 64, 0, -1),
        (i128_t, false, -1, 0, -1),
        (u128_t, false, 0, 1, 0),
        (u128_t, false, 1_i128 << 64, 0, -1),
        (i128_t, true, 2, 1, 2),
        (i128_t, true, 1_i128 << 64, 0, -1),
        (i128_t, true, -1, 0, -1),
    ] {
        let mut host = ExtraHost::default();
        let (_, out) = lower_decode_run(
            make_coll_prog(
                text_t,
                MirConstant::String(abc),
                idx_t,
                wide,
                opt_text_t,
                true,
            ),
            make_ctx(),
            &[Scalar::I128(idx)],
            &mut host,
        );
        assert_eq!(out, Outcome::Returned(vec![Scalar::I8(expect_some)]));
        assert_eq!(host.text_index_opt_calls, vec![expect_passed]);
    }

    let mut host = ExtraHost::default();
    let (_, some_ascii) = lower_decode_run(
        make_coll_prog(
            ascii_t,
            MirConstant::Ascii(abc),
            i128_t,
            true,
            opt_ascii_t,
            true,
        ),
        make_ctx(),
        &[Scalar::I128(1)],
        &mut host,
    );
    assert_eq!(some_ascii, Outcome::Returned(vec![Scalar::I8(1)]));
    assert_eq!(host.ascii_from_text_outputs, vec![b"b".to_vec()]);

    let mut host = ExtraHost::default();
    let (_, none_ascii) = lower_decode_run(
        make_coll_prog(
            ascii_t,
            MirConstant::Ascii(abc),
            i128_t,
            true,
            opt_ascii_t,
            true,
        ),
        make_ctx(),
        &[Scalar::I128(1_i128 << 64)],
        &mut host,
    );
    assert_eq!(none_ascii, Outcome::Returned(vec![Scalar::I8(0)]));
    assert_eq!(host.text_index_opt_calls, vec![-1]);
    assert!(host.ascii_from_text_outputs.is_empty());

    // 5. Bounded string/ascii receivers: I128 and signed[129] indices (projection, checked collection, Option)
    for (recv_t, out_t, opt_out_t, recv_const, is_ascii) in [
        (
            bstr3_t,
            bstr1_t,
            opt_bstr1_t,
            MirConstant::String(abc),
            false,
        ),
        (
            bascii3_t,
            bascii1_t,
            opt_bascii1_t,
            MirConstant::Ascii(abc),
            true,
        ),
    ] {
        for wide in [false, true] {
            let mut host = ExtraHost::default();
            let (_, ok) = lower_decode_run(
                make_proj_prog_typed(recv_t, out_t, recv_const.clone(), i128_t, wide),
                make_ctx(),
                &[Scalar::I128(1)],
                &mut host,
            );
            assert!(matches!(ok, Outcome::Returned(_)));
            assert_eq!(host.text_index_calls, vec![1]);
            if is_ascii {
                assert_eq!(host.text_from_ascii_calls, 1);
                assert_eq!(host.ascii_from_text_outputs, vec![b"b".to_vec()]);
            } else {
                assert_eq!(host.text_index_outputs, vec!["b"]);
            }

            let host = run_checked_trap(
                make_proj_prog_typed(recv_t, out_t, recv_const.clone(), i128_t, wide),
                1_i128 << 64,
                INTEGER_INDEX_OUT_OF_RANGE,
            );
            assert!(host.text_index_calls.is_empty());

            let host = run_checked_trap(
                make_proj_prog_typed(recv_t, out_t, recv_const.clone(), i128_t, wide),
                -1,
                NEGATIVE_INDEX,
            );
            assert_eq!(host.text_index_calls, vec![-1]);

            let mut host = ExtraHost::default();
            let (_, ok) = lower_decode_run(
                make_coll_prog(recv_t, recv_const.clone(), i128_t, wide, out_t, false),
                make_ctx(),
                &[Scalar::I128(2)],
                &mut host,
            );
            assert!(matches!(ok, Outcome::Returned(_)));
            assert_eq!(host.text_index_calls, vec![2]);
            if is_ascii {
                assert_eq!(host.text_from_ascii_calls, 1);
                assert_eq!(host.ascii_from_text_outputs, vec![b"c".to_vec()]);
            } else {
                assert_eq!(host.text_index_outputs, vec!["c"]);
            }

            let host = run_checked_trap(
                make_coll_prog(recv_t, recv_const.clone(), i128_t, wide, out_t, false),
                1_i128 << 64,
                INTEGER_INDEX_OUT_OF_RANGE,
            );
            assert!(host.text_index_calls.is_empty());

            let host = run_checked_trap(
                make_coll_prog(recv_t, recv_const.clone(), i128_t, wide, out_t, false),
                -1,
                NEGATIVE_INDEX,
            );
            assert_eq!(host.text_index_calls, vec![-1]);

            for (idx, expect_some, expect_passed) in
                [(1_i128, 1_i8, 1_i64), (1_i128 << 64, 0, -1), (-1, 0, -1)]
            {
                let mut host = ExtraHost::default();
                let (_, out) = lower_decode_run(
                    make_coll_prog(recv_t, recv_const.clone(), i128_t, wide, opt_out_t, true),
                    make_ctx(),
                    &[Scalar::I128(idx)],
                    &mut host,
                );
                assert_eq!(out, Outcome::Returned(vec![Scalar::I8(expect_some)]));
                assert_eq!(host.text_index_opt_calls, vec![expect_passed]);
                if is_ascii && expect_some == 1 {
                    assert_eq!(host.ascii_from_text_outputs, vec![b"b".to_vec()]);
                } else {
                    assert!(host.ascii_from_text_outputs.is_empty());
                }
            }
        }
    }
}

#[test]
fn write_resolved_place_coerces_ascii_to_text_slot() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let salve = interner.intern("salve");
    let ascii_t = MirType::semantic(types.primitive(Primitive::Ascii));
    let text_t = MirType::semantic(types.primitive(Primitive::String));
    let prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![],
            vec![local(0, ascii_t), local(1, text_t)],
            text_t,
            vec![blk(
                0,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Ascii(salve))),
                        ascii_t,
                    ),
                    assign(
                        MirPlace::local(MirLocalId(1)),
                        1,
                        MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                        text_t,
                    ),
                ],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
            )],
        )],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mut host = ExtraHost::default();
    let (_, out) = lower_decode_run(prog, ctx, &[], &mut host);
    assert!(matches!(out, Outcome::Returned(ref v) if v.len() == 1));
    assert_eq!(host.text_from_ascii_calls, 1);
}

#[derive(Default)]
struct Wave10CHost {
    map_new_kinds: Vec<(i32, i32)>,
    map_key_descs: Vec<Vec<u8>>,
    inf_ints: Vec<i64>,
    map_entries: BTreeMap<i64, i64>,
    arrays: BTreeMap<u64, Vec<i64>>,
    range_calls: Vec<(i32, i64, i64)>,
    last_text: Option<String>,
    next_id: u64,
}

impl Wave10CHost {
    fn alloc_id(&mut self, mem: &mut OracleMemory) -> u64 {
        self.next_id += 1;
        let id = self.next_id;
        let ptr = mem.alloc_bytes(8, 8);
        mem.write(ptr, &id.to_le_bytes()).unwrap();
        ptr
    }

    fn handle_id(mem: &OracleMemory, ptr: u64) -> u64 {
        let raw: [u8; 8] = mem.read(ptr, 8).unwrap().try_into().unwrap();
        u64::from_le_bytes(raw)
    }

    fn read_rt_text(mem: &OracleMemory, ptr: u64) -> String {
        let len_raw: [u8; 8] = mem.read(ptr, 8).unwrap().try_into().unwrap();
        let len = u64::from_le_bytes(len_raw) as usize;
        let bytes = mem.read(ptr + 8, len).unwrap();
        String::from_utf8(bytes.to_vec()).unwrap()
    }
}

impl RuntimeHost for Wave10CHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        match import.name.as_str() {
            radix_abi::SYMBOL_MAP_NEW => {
                self.map_new_kinds.push((s_i32(args[1]), s_i32(args[2])));
                Ok(Some(Scalar::Ptr(self.alloc_id(mem))))
            }
            radix_abi::SYMBOL_MAP_SET_KEY_DESC => {
                let bytes = mem
                    .read(s_ptr(args[2]), 4)
                    .map_err(|_| TrapKind::ProgramLogic)?
                    .to_vec();
                self.map_key_descs.push(bytes);
                Ok(Some(Scalar::Ptr(s_ptr(args[1]))))
            }
            radix_abi::SYMBOL_INF_INT => {
                let n = s_i64(args[1]);
                self.inf_ints.push(n);
                Ok(Some(Scalar::Ptr(0x9000 + (n as u64))))
            }
            radix_abi::SYMBOL_MAP_PUT => {
                self.map_entries.insert(s_i64(args[2]), s_i64(args[3]));
                Ok(Some(Scalar::Ptr(s_ptr(args[1]))))
            }
            radix_abi::SYMBOL_MAP_GET => {
                let k = s_i64(args[2]);
                let val = *self.map_entries.get(&k).unwrap_or(&0);
                if val > 0
                    && let Ok(raw) = mem.read(val as u64, 8)
                {
                    let len = u64::from_le_bytes(raw.try_into().unwrap()) as usize;
                    if len < 256 && mem.read(val as u64 + 8, len).is_ok() {
                        self.last_text = Some(Self::read_rt_text(mem, val as u64));
                    }
                }
                Ok(Some(Scalar::I64(val)))
            }
            SYMBOL_ARRAY_NEW => {
                let ptr = self.alloc_id(mem);
                let id = Self::handle_id(mem, ptr);
                self.arrays.insert(id, Vec::new());
                Ok(Some(Scalar::Ptr(ptr)))
            }
            SYMBOL_ARRAY_PUSH => {
                let ptr = s_ptr(args[1]);
                let id = Self::handle_id(mem, ptr);
                self.arrays.get_mut(&id).unwrap().push(s_i64(args[2]));
                Ok(Some(Scalar::Ptr(ptr)))
            }
            SYMBOL_ARRAY_LENGTH => {
                let id = Self::handle_id(mem, s_ptr(args[1]));
                Ok(Some(Scalar::I64(self.arrays[&id].len() as i64)))
            }
            SYMBOL_ARRAY_GET => {
                let id = Self::handle_id(mem, s_ptr(args[1]));
                let idx = s_i64(args[2]) as usize;
                Ok(Some(Scalar::I64(self.arrays[&id][idx])))
            }
            radix_abi::SYMBOL_ARRAY_RANGE => {
                let src_id = Self::handle_id(mem, s_ptr(args[1]));
                let mode = s_i32(args[2]);
                let a = s_i64(args[3]);
                let b = s_i64(args[4]);
                self.range_calls.push((mode, a, b));
                let items = &self.arrays[&src_id];
                let sliced = if mode == radix_abi::ARRAY_RANGE_SLICE as i32 {
                    items[a as usize..b as usize].to_vec()
                } else if mode == radix_abi::ARRAY_RANGE_TAKE as i32 {
                    items.iter().copied().take(a as usize).collect()
                } else if mode == radix_abi::ARRAY_RANGE_TAKE_LAST as i32 {
                    let n = a as usize;
                    items[items.len().saturating_sub(n)..].to_vec()
                } else {
                    items[a as usize..].to_vec()
                };
                let dst_ptr = self.alloc_id(mem);
                let dst_id = Self::handle_id(mem, dst_ptr);
                self.arrays.insert(dst_id, sliced);
                Ok(Some(Scalar::Ptr(dst_ptr)))
            }
            SYMBOL_TEXT_EQ => {
                let a = Self::read_rt_text(mem, s_ptr(args[1]));
                let b = Self::read_rt_text(mem, s_ptr(args[2]));
                Ok(Some(Scalar::I8(i8::from(a == b))))
            }
            SYMBOL_TRAP => Err(TrapKind::ProgramLogic),
            other => panic!("unexpected Wave10CHost import: {other}"),
        }
    }
}

fn lower_decode_run_wave10c(
    prog: MirProgram,
    ctx: MirValidationContext<'_>,
    args: &[Scalar],
    host: &mut Wave10CHost,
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
fn map_inf_key_index_and_construct_promote_bounded_i64_to_inf_handle() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let five_sym = interner.intern("five");
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let inf_t = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::Inf,
    )));
    let text_t = MirType::semantic(types.primitive(Primitive::String));
    let map_t =
        MirType::semantic(types.intern(Type::Map(inf_t.semantic_id(), text_t.semantic_id())));

    // 1. Indexing: m[5] = "five"; return m[5]
    let idx_prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![],
            vec![local(0, map_t), local(1, i64_t), local(2, text_t)],
            text_t,
            vec![blk(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Map,
                                ty: map_t,
                                fields: MirAggregateFields::Keyed(vec![]),
                            },
                        },
                        span: span(),
                    },
                    assign(
                        MirPlace::local(MirLocalId(1)),
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(5))),
                        i64_t,
                    ),
                    assign(
                        MirPlace {
                            base: radix_mir::MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![radix_mir::MirProjection::Index(MirOperand::Place(
                                MirPlace::local(MirLocalId(1)),
                            ))],
                        },
                        1,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::String(five_sym))),
                        text_t,
                    ),
                    assign(
                        MirPlace::local(MirLocalId(2)),
                        2,
                        MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: radix_mir::MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![radix_mir::MirProjection::Index(MirOperand::Place(
                                MirPlace::local(MirLocalId(1)),
                            ))],
                        })),
                        text_t,
                    ),
                ],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
            )],
        )],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mut host = Wave10CHost::default();
    let (_, out) = lower_decode_run_wave10c(idx_prog, ctx, &[], &mut host);
    assert!(matches!(out, Outcome::Returned(ref v) if v.len() == 1));
    assert_eq!(
        host.map_new_kinds,
        vec![(
            radix_abi::VALUE_KIND_MAGNUS as i32,
            radix_abi::VALUE_KIND_TEXT as i32
        )]
    );
    assert_eq!(host.inf_ints, vec![5, 5]);
    assert!(host.map_key_descs.iter().all(|d| d == &5u32.to_le_bytes()));
    assert!(host.map_entries.contains_key(&(0x9005_i64)));
    assert_eq!(host.last_text.as_deref(), Some("five"));

    // 2. Map literal construct with `inf` key promoted from bounded `i64`:
    let lit_prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![],
            vec![local(0, map_t)],
            map_t,
            vec![blk(
                0,
                vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Map,
                            ty: map_t,
                            fields: MirAggregateFields::Keyed(vec![
                                radix_mir::MirKeyValueOperand {
                                    key: MirOperand::Constant(MirConstant::Int(5)),
                                    value: MirOperand::Constant(MirConstant::String(five_sym)),
                                },
                            ]),
                        },
                    },
                    span: span(),
                }],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
            )],
        )],
        ..MirProgram::default()
    };
    let mut ctx2 = MirValidationContext::new(&types);
    ctx2.interner = MirInterner::Borrowed(&interner);
    let mut host2 = Wave10CHost::default();
    let (_, out2) = lower_decode_run_wave10c(lit_prog, ctx2, &[], &mut host2);
    assert!(matches!(out2, Outcome::Returned(ref v) if v.len() == 1));
    assert_eq!(host2.inf_ints, vec![5]);
    assert_eq!(host2.map_key_descs, vec![5u32.to_le_bytes().to_vec()]);
    assert!(host2.map_entries.contains_key(&(0x9005_i64)));
}

#[test]
fn direct_fault_enum_nuntius_projection_returns_carrier_text() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let nuntius_sym = interner.intern("nuntius");
    let fault_def = DefId(9001);
    let neg_def = DefId(9002);
    let oob_def = DefId(9003);
    let fault_t = MirType::semantic(types.intern(Type::Enum(fault_def)));
    let text_t = MirType::semantic(types.primitive(Primitive::String));
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));
    let expected =
        radix_runtime_contract::trap::Trap::carrier_text("IndexFault", "NegativeIndex", "", "")
            .unwrap();
    let expected_sym = interner.intern(&expected);

    let prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![],
            vec![local(0, fault_t), local(1, text_t), local(2, bool_t)],
            bool_t,
            vec![blk(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::EnumVariant(neg_def),
                                ty: fault_t,
                                fields: MirAggregateFields::Named(vec![]),
                            },
                        },
                        span: span(),
                    },
                    assign(
                        MirPlace::local(MirLocalId(1)),
                        0,
                        MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: radix_mir::MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![radix_mir::MirProjection::Field(nuntius_sym)],
                        })),
                        text_t,
                    ),
                    assign(
                        MirPlace::local(MirLocalId(2)),
                        1,
                        MirValueKind::Binary {
                            op: MirBinOp::Eq,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            rhs: MirOperand::Constant(MirConstant::String(expected_sym)),
                        },
                        bool_t,
                    ),
                ],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
            )],
        )],
        ..MirProgram::default()
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.enum_variants.insert(fault_def, vec![neg_def, oob_def]);
    ctx.variant_parents.insert(neg_def, fault_def);
    ctx.variant_parents.insert(oob_def, fault_def);
    ctx.variant_field_order.insert(neg_def, vec![]);
    ctx.variant_field_order.insert(oob_def, vec![]);
    ctx.variant_fields.insert(neg_def, Default::default());
    ctx.variant_fields.insert(oob_def, Default::default());
    ctx.display_names.insert(fault_def, "IndexFault".to_owned());
    ctx.display_names
        .insert(neg_def, "IndexFault.NegativeIndex".to_owned());
    ctx.display_names
        .insert(oob_def, "IndexFault.ListWindowOutOfBounds".to_owned());

    let mut host = Wave10CHost::default();
    let (_, out) = lower_decode_run_wave10c(prog, ctx, &[], &mut host);
    assert_eq!(out, Outcome::Returned(vec![Scalar::I8(1)]));
}

#[test]
fn map_dot_key_lookup_reads_string_key_via_map_get() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let anything_sym = interner.intern("anything");
    let text_t = MirType::semantic(types.primitive(Primitive::String));
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let map_t =
        MirType::semantic(types.intern(Type::Map(text_t.semantic_id(), i64_t.semantic_id())));

    let prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![param(0, map_t, MirParamMode::Owned)],
            vec![local(0, map_t)],
            i64_t,
            vec![blk(
                0,
                vec![],
                ret(MirOperand::Place(MirPlace {
                    base: radix_mir::MirPlaceBase::Local(MirLocalId(0)),
                    projections: vec![radix_mir::MirProjection::Field(anything_sym)],
                })),
            )],
        )],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("map dot-key lookup should lower");
    let sexp_text = sexp::encode(&lir).to_string_pretty();
    assert!(
        sexp_text.contains(radix_abi::SYMBOL_MAP_GET),
        "expected map_get import for dot-key lookup"
    );
    assert!(
        lir.data.iter().any(|d| d.bytes.ends_with(b"anything")),
        "expected interned text key `anything` in LIR data"
    );
}

#[test]
fn bounded_array_slice_and_bytes_eq_execute_via_oracle() {
    let mut types = TypeTable::new();
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let cap4 = types.intern_index(radix_types::IndexExpr::Literal(4));
    let barr_t = MirType::semantic(types.intern(Type::BoundedArray {
        element: i64_t.semantic_id(),
        capacity: cap4,
    }));
    let list_t = MirType::semantic(types.intern(Type::Array(i64_t.semantic_id())));

    let slice_prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![],
            vec![local(0, barr_t), local(1, list_t)],
            list_t,
            vec![blk(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Array,
                                ty: barr_t,
                                fields: MirAggregateFields::Ordered(
                                    [10_i64, 20, 30, 40]
                                        .into_iter()
                                        .map(|n| {
                                            MirAggregateItem::Operand(MirOperand::Constant(
                                                MirConstant::Int(n),
                                            ))
                                        })
                                        .collect(),
                                ),
                            },
                        },
                        span: span(),
                    },
                    coll_stmt(
                        Some(MirPlace::local(MirLocalId(1))),
                        MirCollectionOp::Slice,
                        vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Constant(MirConstant::Int(1)),
                            MirOperand::Constant(MirConstant::Int(3)),
                        ],
                        list_t,
                    ),
                ],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
            )],
        )],
        ..MirProgram::default()
    };
    let mut host = Wave10CHost::default();
    let (_, out) = lower_decode_run_wave10c(
        slice_prog,
        MirValidationContext::new(&types),
        &[],
        &mut host,
    );
    let Outcome::Returned(vals) = out else {
        panic!("expected return, got {out:?}");
    };
    let Scalar::Ptr(out_ptr) = vals[0] else {
        panic!("expected ptr, got {:?}", vals[0]);
    };
    assert_eq!(host.arrays[&host.next_id], vec![20, 30]);
    assert!(out_ptr != 0);
    assert_eq!(
        host.range_calls,
        vec![(radix_abi::ARRAY_RANGE_SLICE as i32, 1, 3)]
    );

    // HandleKind::Bytes equality (`==` and `!=`)
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));
    for (a, b, op, want) in [
        (b"ab".to_vec(), b"ab".to_vec(), MirBinOp::Eq, 1_i8),
        (b"ab".to_vec(), b"ac".to_vec(), MirBinOp::Eq, 0_i8),
        (b"ab".to_vec(), b"abc".to_vec(), MirBinOp::Eq, 0_i8),
        (b"ab".to_vec(), b"ab".to_vec(), MirBinOp::NotEq, 0_i8),
        (b"ab".to_vec(), b"ac".to_vec(), MirBinOp::NotEq, 1_i8),
    ] {
        let prog = MirProgram {
            functions: vec![simple_fn(
                0,
                vec![],
                vec![local(0, bool_t)],
                bool_t,
                vec![blk(
                    0,
                    vec![assign(
                        MirPlace::local(MirLocalId(0)),
                        0,
                        MirValueKind::Binary {
                            op,
                            lhs: MirOperand::Constant(MirConstant::Bytes(a)),
                            rhs: MirOperand::Constant(MirConstant::Bytes(b)),
                        },
                        bool_t,
                    )],
                    ret(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                )],
            )],
            ..MirProgram::default()
        };
        let mut h = Wave10CHost::default();
        let (_, res) =
            lower_decode_run_wave10c(prog, MirValidationContext::new(&types), &[], &mut h);
        assert_eq!(res, Outcome::Returned(vec![Scalar::I8(want)]));
    }
}

#[derive(Default)]
struct Wave11DHost {
    key_desc_words: Vec<Vec<u32>>,
    tuple_keys: Vec<(String, i64)>,
    map_puts: Vec<(i64, i64)>,
    desc_at_map_put: Vec<Vec<Vec<u32>>>,
    map_vals: BTreeMap<(String, i64), i64>,
    set_items: Vec<(String, i64)>,
    set_new_kind: Vec<i32>,
    producer_step: u32,
    producer_error: u64,
    next_id: u64,
}

impl Wave11DHost {
    fn alloc_id(&mut self, mem: &mut OracleMemory) -> u64 {
        self.next_id += 1;
        let ptr = mem.alloc_bytes(8, 8);
        mem.write(ptr, &self.next_id.to_le_bytes()).unwrap();
        ptr
    }

    fn read_tuple_key(mem: &OracleMemory, key_i64: i64) -> (String, i64) {
        let addr = key_i64 as u64;
        let str_ptr = u64::from_le_bytes(mem.read(addr, 8).unwrap().try_into().unwrap());
        let num = i64::from_le_bytes(mem.read(addr + 8, 8).unwrap().try_into().unwrap());
        (Wave10CHost::read_rt_text(mem, str_ptr), num)
    }

    fn read_desc_words(mem: &OracleMemory, desc_ptr: u64, len_words: usize) -> Vec<u32> {
        let bytes = mem.read(desc_ptr, len_words * 4).unwrap();
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
}

impl RuntimeHost for Wave11DHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        match import.name.as_str() {
            radix_abi::SYMBOL_ARENA_ALLOC => {
                let size = s_i64(args[1]) as usize;
                let align = s_i64(args[2]) as usize;
                Ok(Some(Scalar::Ptr(mem.alloc_bytes(size, align))))
            }
            radix_abi::SYMBOL_MAP_NEW => Ok(Some(Scalar::Ptr(self.alloc_id(mem)))),
            radix_abi::SYMBOL_SET_NEW => {
                self.set_new_kind.push(s_i32(args[1]));
                Ok(Some(Scalar::Ptr(self.alloc_id(mem))))
            }
            radix_abi::SYMBOL_MAP_SET_KEY_DESC => {
                // `tuple<string, i64>` encodes as 8 u32 words:
                // `[KEY_DESC_STRUCT=2, count=2, off0=0, LEAF=1, TEXT=14, off1=8, LEAF=1, I64=4]`.
                self.key_desc_words
                    .push(Self::read_desc_words(mem, s_ptr(args[2]), 8));
                Ok(Some(Scalar::Ptr(s_ptr(args[1]))))
            }
            radix_abi::SYMBOL_MAP_PUT => {
                self.desc_at_map_put.push(self.key_desc_words.clone());
                let key = Self::read_tuple_key(mem, s_i64(args[2]));
                let val = s_i64(args[3]);
                self.tuple_keys.push(key.clone());
                self.map_puts.push((s_i64(args[2]), val));
                self.map_vals.insert(key, val);
                Ok(Some(Scalar::Ptr(s_ptr(args[1]))))
            }
            radix_abi::SYMBOL_MAP_CONTAINS => {
                let key = Self::read_tuple_key(mem, s_i64(args[2]));
                self.tuple_keys.push(key.clone());
                Ok(Some(Scalar::I8(i8::from(self.map_vals.contains_key(&key)))))
            }
            radix_abi::SYMBOL_MAP_DELETE => {
                let key = Self::read_tuple_key(mem, s_i64(args[2]));
                Ok(Some(Scalar::I8(i8::from(
                    self.map_vals.remove(&key).is_some(),
                ))))
            }
            radix_abi::SYMBOL_MAP_GET => {
                let key = Self::read_tuple_key(mem, s_i64(args[2]));
                self.tuple_keys.push(key.clone());
                Ok(Some(Scalar::I64(*self.map_vals.get(&key).unwrap_or(&0))))
            }
            radix_abi::SYMBOL_SET_ADD => {
                let key = Self::read_tuple_key(mem, s_i64(args[2]));
                if !self.set_items.contains(&key) {
                    self.set_items.push(key);
                }
                Ok(Some(Scalar::Ptr(s_ptr(args[1]))))
            }
            radix_abi::SYMBOL_SET_CONTAINS => {
                let key = Self::read_tuple_key(mem, s_i64(args[2]));
                Ok(Some(Scalar::I8(i8::from(self.set_items.contains(&key)))))
            }
            radix_abi::SYMBOL_SET_DELETE => {
                let key = Self::read_tuple_key(mem, s_i64(args[2]));
                let before = self.set_items.len();
                self.set_items.retain(|k| k != &key);
                Ok(Some(Scalar::I8(i8::from(self.set_items.len() < before))))
            }
            radix_abi::SYMBOL_CALL_ENTER | radix_abi::SYMBOL_CALL_LEAVE => Ok(None),
            radix_abi::SYMBOL_PRODUCER_START => Ok(Some(Scalar::I64(1))),
            radix_abi::SYMBOL_PRODUCER_FINISH => Ok(None),
            radix_abi::SYMBOL_PRODUCER_NEXT => {
                self.producer_step += 1;
                if self.producer_error != 0 {
                    Ok(Some(Scalar::I8(-1))) // NEXT_ERROR
                } else if self.producer_step == 1 {
                    mem.write(s_ptr(args[2]), &42_i64.to_le_bytes()).unwrap();
                    Ok(Some(Scalar::I8(1))) // NEXT_VALUE
                } else {
                    Ok(Some(Scalar::I8(0))) // NEXT_DONE
                }
            }
            SYMBOL_TRAP => Err(TrapKind::ProgramLogic),
            other => panic!("unexpected Wave11DHost import: {other}"),
        }
    }
}

#[test]
fn tuple_key_map_literal_attaches_desc_before_put_and_index_read() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let east_sym = interner.intern("east");
    let text_t = MirType::semantic(types.primitive(Primitive::String));
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let tup_id = types.intern(Type::Tuple(vec![text_t.semantic_id(), i64_t.semantic_id()]));
    let tup_t = MirType::semantic(tup_id);
    let map_t = MirType::semantic(types.intern(Type::Map(tup_id, i64_t.semantic_id())));
    let expected_desc = vec![2u32, 2, 0, 1, 14, 8, 1, 4];

    let map_prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![],
            vec![local(0, map_t), local(1, tup_t), local(2, i64_t)],
            i64_t,
            vec![blk(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(1)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Tuple,
                                ty: tup_t,
                                fields: MirAggregateFields::Ordered(vec![
                                    radix_mir::MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::String(east_sym),
                                    )),
                                    radix_mir::MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(2024),
                                    )),
                                ]),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Map,
                                ty: map_t,
                                fields: MirAggregateFields::Keyed(vec![
                                    radix_mir::MirKeyValueOperand {
                                        key: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                        value: MirOperand::Constant(MirConstant::Int(5)),
                                    },
                                ]),
                            },
                        },
                        span: span(),
                    },
                    assign(
                        MirPlace::local(MirLocalId(2)),
                        1,
                        MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: radix_mir::MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![radix_mir::MirProjection::Index(MirOperand::Place(
                                MirPlace::local(MirLocalId(1)),
                            ))],
                        })),
                        i64_t,
                    ),
                ],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
            )],
        )],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(map_prog, ctx).expect("valid MIR");
    let lir = crate::lower_program_with_config(&validated, crate::LowerConfig::canonical())
        .expect("lower tuple-key map");
    let enc = sexp::encode(&lir).to_string_pretty();
    let dec = sexp::decode(&enc).expect("decode LIR");
    let checked = validate(&dec).expect("validate LIR");
    let mut host = Wave11DHost::default();
    let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("oracle run");
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(5)]));
    assert!(
        !host.key_desc_words.is_empty() && host.key_desc_words.iter().all(|w| w == &expected_desc),
        "expected KEY_DESC_STRUCT words {expected_desc:?}, got {:?}",
        host.key_desc_words
    );
    assert_eq!(
        host.tuple_keys,
        vec![("east".to_owned(), 2024), ("east".to_owned(), 2024)]
    );

    assert_eq!(host.desc_at_map_put, vec![vec![expected_desc]]);
    assert_ne!(host.map_puts[0].0, 0);
}

#[test]
fn tuple_key_map_index_and_set_ops_attach_struct_key_desc_and_box_tuple() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let east_sym = interner.intern("east");
    let text_t = MirType::semantic(types.primitive(Primitive::String));
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));
    let tup_id = types.intern(Type::Tuple(vec![text_t.semantic_id(), i64_t.semantic_id()]));
    let tup_t = MirType::semantic(tup_id);
    let map_t = MirType::semantic(types.intern(Type::Map(tup_id, i64_t.semantic_id())));
    let set_t = MirType::semantic(types.intern(Type::Set(tup_id)));
    let expected_desc = vec![2u32, 2, 0, 1, 14, 8, 1, 4];

    // 1. map<tuple<string, i64>, i64>: m[["east", 2024]] = 5; return m[["east", 2024]]
    let map_prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![],
            vec![local(0, map_t), local(1, tup_t), local(2, i64_t)],
            i64_t,
            vec![blk(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Map,
                                ty: map_t,
                                fields: MirAggregateFields::Keyed(vec![]),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(1)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Tuple,
                                ty: tup_t,
                                fields: MirAggregateFields::Ordered(vec![
                                    radix_mir::MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::String(east_sym),
                                    )),
                                    radix_mir::MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(2024),
                                    )),
                                ]),
                            },
                        },
                        span: span(),
                    },
                    assign(
                        MirPlace {
                            base: radix_mir::MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![radix_mir::MirProjection::Index(MirOperand::Place(
                                MirPlace::local(MirLocalId(1)),
                            ))],
                        },
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(5))),
                        i64_t,
                    ),
                    assign(
                        MirPlace::local(MirLocalId(2)),
                        1,
                        MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: radix_mir::MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![radix_mir::MirProjection::Index(MirOperand::Place(
                                MirPlace::local(MirLocalId(1)),
                            ))],
                        })),
                        i64_t,
                    ),
                ],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
            )],
        )],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(map_prog, ctx).expect("valid MIR");
    let lir = crate::lower_program_with_config(&validated, crate::LowerConfig::canonical())
        .expect("lower tuple-key map");
    let enc = sexp::encode(&lir).to_string_pretty();
    let dec = sexp::decode(&enc).expect("decode LIR");
    let checked = validate(&dec).expect("validate LIR");
    let mut host = Wave11DHost::default();
    let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("oracle run");
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(5)]));
    assert!(
        !host.key_desc_words.is_empty() && host.key_desc_words.iter().all(|w| w == &expected_desc),
        "expected KEY_DESC_STRUCT words {expected_desc:?}, got {:?}",
        host.key_desc_words
    );
    assert_eq!(
        host.tuple_keys,
        vec![("east".to_owned(), 2024), ("east".to_owned(), 2024)]
    );

    // Method-style put and contains use the same tuple-key descriptor.
    let method_prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![],
            vec![local(0, map_t), local(1, tup_t), local(2, bool_t)],
            bool_t,
            vec![blk(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Map,
                                ty: map_t,
                                fields: MirAggregateFields::Keyed(vec![]),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(1)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Tuple,
                                ty: tup_t,
                                fields: MirAggregateFields::Ordered(vec![
                                    radix_mir::MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::String(east_sym),
                                    )),
                                    radix_mir::MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(2024),
                                    )),
                                ]),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Put),
                                args: vec![
                                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                    MirOperand::Constant(MirConstant::Int(5)),
                                ],
                                return_ty: MirType::semantic(types.primitive(Primitive::Void)),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(2))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Contains),
                                args: vec![
                                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                ],
                                return_ty: bool_t,
                            },
                        },
                        span: span(),
                    },
                ],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
            )],
        )],
        ..MirProgram::default()
    };
    let mut method_ctx = MirValidationContext::new(&types);
    method_ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(method_prog, method_ctx).expect("valid method MIR");
    let lir = crate::lower_program_with_config(&validated, crate::LowerConfig::canonical())
        .expect("lower map methods");
    let decoded = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode LIR");
    let checked = validate(&decoded).expect("validate LIR");
    let mut method_host = Wave11DHost::default();
    let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut method_host).expect("oracle run");
    assert_eq!(out, Outcome::Returned(vec![Scalar::I8(1)]));
    assert_eq!(method_host.tuple_keys, vec![("east".to_owned(), 2024); 2]);
    assert_eq!(method_host.key_desc_words, vec![expected_desc.clone(); 3]);
    assert_eq!(
        method_host.desc_at_map_put,
        vec![vec![expected_desc.clone(); 2]]
    );

    // 2. set<tuple<string, i64>>: construct empty, add, has -> true, delete -> true
    let set_prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![],
            vec![
                local(0, set_t),
                local(1, tup_t),
                local(2, bool_t),
                local(3, bool_t),
            ],
            bool_t,
            vec![blk(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Set,
                                ty: set_t,
                                fields: MirAggregateFields::Ordered(vec![]),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(1)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Tuple,
                                ty: tup_t,
                                fields: MirAggregateFields::Ordered(vec![
                                    radix_mir::MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::String(east_sym),
                                    )),
                                    radix_mir::MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(2024),
                                    )),
                                ]),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Append),
                                args: vec![
                                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                ],
                                return_ty: MirType::semantic(types.primitive(Primitive::Void)),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(2))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Contains),
                                args: vec![
                                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                ],
                                return_ty: bool_t,
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(3))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Delete),
                                args: vec![
                                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                ],
                                return_ty: bool_t,
                            },
                        },
                        span: span(),
                    },
                ],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
            )],
        )],
        ..MirProgram::default()
    };
    let mut ctx2 = MirValidationContext::new(&types);
    ctx2.interner = MirInterner::Borrowed(&interner);
    let validated2 = ValidatedMir::new(set_prog, ctx2).expect("valid MIR");
    let lir2 = crate::lower_program_with_config(&validated2, crate::LowerConfig::canonical())
        .expect("lower tuple-key set");
    let dec2 = sexp::decode(&sexp::encode(&lir2).to_string_pretty()).expect("decode LIR");
    let checked2 = validate(&dec2).expect("validate LIR");
    let mut host2 = Wave11DHost::default();
    let out2 = run(&checked2, FuncId(0), &[Scalar::Ptr(0)], &mut host2).expect("oracle run");
    assert_eq!(out2, Outcome::Returned(vec![Scalar::I8(1)]));
    assert!(host2.set_items.is_empty()); // deleted
    assert!(
        !host2.key_desc_words.is_empty()
            && host2.key_desc_words.iter().all(|w| w == &expected_desc),
        "expected set KEY_DESC_STRUCT words {expected_desc:?}, got {:?}",
        host2.key_desc_words
    );
}

fn empty_container_fn(id: u32, ty: MirType, kind: MirAggregateKind) -> MirFunction {
    let fields = match kind {
        MirAggregateKind::Map => MirAggregateFields::Keyed(vec![]),
        _ => MirAggregateFields::Ordered(vec![]),
    };
    simple_fn(
        id,
        vec![],
        vec![local(0, ty)],
        ty,
        vec![blk(
            0,
            vec![MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate { kind, ty, fields },
                },
                span: span(),
            }],
            ret(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
        )],
    )
}

/// Every `map_set_key_desc` call emitted in `func`, flagged by whether its descriptor argument
/// is the literal `Constant::NullPtr` marker.
fn map_set_key_desc_null_markers(prog: &Program, func_id: FuncId) -> Vec<bool> {
    let func = prog.function(func_id).expect("function present");
    let defs: BTreeMap<radix_lir::ValId, &radix_lir::Op> = func
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .flat_map(|inst| inst.results.iter().map(move |(v, _)| (*v, &inst.op)))
        .collect();
    let mut out = Vec::new();
    for block in &func.blocks {
        for inst in &block.insts {
            let radix_lir::Op::CallImport { import, args } = &inst.op else {
                continue;
            };
            let Some(imp) = prog.import(*import) else {
                continue;
            };
            if imp.name != radix_abi::SYMBOL_MAP_SET_KEY_DESC {
                continue;
            }
            assert_eq!(
                args.len(),
                imp.sig.params.len(),
                "map_set_key_desc arg count must match its signature"
            );
            // The descriptor is always the trailing argument (`[arena,] handle, desc`).
            let desc = *args.last().expect("map_set_key_desc takes handle + desc");
            out.push(matches!(
                defs.get(&desc),
                Some(radix_lir::Op::Const(radix_lir::Constant::NullPtr))
            ));
        }
    }
    out
}

#[test]
fn failing_structural_key_emits_null_key_desc_and_non_structural_keys_emit_none() {
    // A struct key whose field cannot be encoded into a `KEY_DESC_*` table (`bytes` is not a
    // descriptor leaf) must still emit `map_set_key_desc`, passing the explicit null marker so
    // the runtime records `key_desc_required` instead of silently keeping pointer identity.
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let bytes_id = types.primitive(Primitive::Bytes);
    let i64_id = types.primitive(Primitive::Int);
    let str_id = types.primitive(Primitive::String);
    let key_def = DefId(9411);
    let payload_sym = interner.intern("payload");
    let key_id = types.intern(Type::Struct(key_def));
    let struct_map_ty = MirType::semantic(types.intern(Type::Map(key_id, i64_id)));
    let struct_set_ty = MirType::semantic(types.intern(Type::Set(key_id)));
    let bad_enum_def = DefId(9412);
    let ok_var_def = DefId(9413);
    let raw_var_def = DefId(9414);
    let ok_val_sym = interner.intern("v");
    let bad_enum_id = types.intern(Type::Enum(bad_enum_def));
    let bad_enum_map_ty = MirType::semantic(types.intern(Type::Map(bad_enum_id, i64_id)));
    let bad_enum_set_ty = MirType::semantic(types.intern(Type::Set(bad_enum_id)));

    let structural_prog = MirProgram {
        functions: vec![
            empty_container_fn(0, struct_map_ty, MirAggregateKind::Map),
            empty_container_fn(1, struct_set_ty, MirAggregateKind::Set),
            empty_container_fn(2, bad_enum_map_ty, MirAggregateKind::Map),
            empty_container_fn(3, bad_enum_set_ty, MirAggregateKind::Set),
        ],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.struct_fields.insert(
        key_def,
        [(payload_sym, MirType::semantic(bytes_id))]
            .into_iter()
            .collect(),
    );
    ctx.struct_field_order.insert(key_def, vec![payload_sym]);
    ctx.enum_variants
        .insert(bad_enum_def, vec![ok_var_def, raw_var_def]);
    ctx.variant_parents.insert(ok_var_def, bad_enum_def);
    ctx.variant_parents.insert(raw_var_def, bad_enum_def);
    ctx.variant_field_order.insert(ok_var_def, vec![ok_val_sym]);
    ctx.variant_field_order
        .insert(raw_var_def, vec![payload_sym]);
    ctx.variant_fields.insert(
        ok_var_def,
        [(ok_val_sym, MirType::semantic(i64_id))]
            .into_iter()
            .collect(),
    );
    ctx.variant_fields.insert(
        raw_var_def,
        [(payload_sym, MirType::semantic(bytes_id))]
            .into_iter()
            .collect(),
    );
    let validated = ValidatedMir::new(structural_prog, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("lower structural-key containers");
    let decoded = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode LIR");
    validate(&decoded).expect("validate LIR");

    // Map and set construct (`maybe_attach_key_desc_ext`)
    // emit the call with the null descriptor marker for both structs and enums.
    for func_id in [FuncId(0), FuncId(1), FuncId(2), FuncId(3)] {
        let markers = map_set_key_desc_null_markers(&decoded, func_id);
        assert!(
            !markers.is_empty(),
            "expected map_set_key_desc call for structural key in function {}",
            func_id.0
        );
        assert!(
            markers.iter().all(|&null| null),
            "expected Constant::NullPtr desc arg for unencodable structural key in function {}",
            func_id.0
        );
    }

    // Scalar and string keys are non-structural: no `map_set_key_desc` import or call at all.
    let i64_map_ty = MirType::semantic(types.intern(Type::Map(i64_id, i64_id)));
    let text_map_ty = MirType::semantic(types.intern(Type::Map(str_id, i64_id)));
    let text_set_ty = MirType::semantic(types.intern(Type::Set(str_id)));
    let non_structural_prog = MirProgram {
        functions: vec![
            empty_container_fn(0, i64_map_ty, MirAggregateKind::Map),
            empty_container_fn(1, text_map_ty, MirAggregateKind::Map),
            empty_container_fn(2, text_set_ty, MirAggregateKind::Set),
        ],
        ..MirProgram::default()
    };
    let ctx2 = MirValidationContext::new(&types);
    let validated2 = ValidatedMir::new(non_structural_prog, ctx2).expect("valid MIR");
    let lir2 = lower_program(&validated2).expect("lower non-structural-key containers");
    let decoded2 = sexp::decode(&sexp::encode(&lir2).to_string_pretty()).expect("decode LIR");
    validate(&decoded2).expect("validate LIR");
    assert!(
        decoded2
            .imports
            .iter()
            .all(|i| i.name != radix_abi::SYMBOL_MAP_SET_KEY_DESC),
        "non-structural keys must not import map_set_key_desc: {:?}",
        decoded2.imports
    );
    for func_id in [FuncId(0), FuncId(1), FuncId(2)] {
        assert!(
            map_set_key_desc_null_markers(&decoded2, func_id).is_empty(),
            "non-structural key must emit no map_set_key_desc call in function {}",
            func_id.0
        );
    }
}

#[test]
fn stepped_failable_async_cursor_decodes_elem_not_runtime_array() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_id = types.primitive(Primitive::Int);
    let text_id = types.primitive(Primitive::String);
    let i64_t = MirType::semantic(i64_id);
    let text_t = MirType::semantic(text_id);
    let void_t = MirType::semantic(types.primitive(Primitive::Void));
    let arr_t = MirType::semantic(types.array(i64_id));
    let async_cursor_t = MirType::semantic(types.intern(Type::AsyncCursor(i64_id, text_id)));
    let gen_def = DefId(9101);

    // Mirrors `fn agen() stream -> int ! string` whose MIR `return_ty` is `AsyncCursor(int, string)`.
    let gen_fn = MirFunction {
        id: MirFunctionId(0),
        source: Some(gen_def),
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![radix_mir::MirTemp {
            id: radix_mir::MirTempId(0),
            ty: i64_t,
            span: span(),
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(radix_mir::MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Suspend,
                        args: vec![MirOperand::Constant(MirConstant::Int(42))],
                        return_ty: i64_t,
                    },
                },
                span: span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: async_cursor_t,
        error_ty: Some(text_t),
        is_async: true,
        is_generator: true,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // Consumer walks `agen()` via stepped cursor temp typed `Array<i64>`, reads `temp[0]` into `i64`.
    let consumer_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, i64_t), local(1, i64_t), local(2, text_t)],
        temps: vec![radix_mir::MirTemp {
            id: radix_mir::MirTempId(0),
            ty: arr_t,
            span: span(),
        }],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::temp(radix_mir::MirTempId(0))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::CursorStream(radix_mir::MirCursorStream {
                                    callee: gen_def,
                                    stepped: true,
                                }),
                                args: vec![],
                                return_ty: arr_t,
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(0))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Length),
                                args: vec![MirOperand::Place(MirPlace::temp(
                                    radix_mir::MirTempId(0),
                                ))],
                                return_ty: i64_t,
                            },
                        },
                        span: span(),
                    },
                    assign(
                        MirPlace::local(MirLocalId(1)),
                        0,
                        MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: radix_mir::MirPlaceBase::Temp(radix_mir::MirTempId(0)),
                            projections: vec![radix_mir::MirProjection::Index(
                                MirOperand::Constant(MirConstant::Int(0)),
                            )],
                        })),
                        i64_t,
                    ),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        destination: None,
                        callee: radix_mir::MirCallee::Value(MirOperand::Temp(
                            radix_mir::MirTempId(0),
                        )),
                        args: vec![],
                        ok_block: MirBlockId(1),
                        error_place: MirPlace::local(MirLocalId(2)),
                        error_block: MirBlockId(2),
                    },
                    span: span(),
                },
                span: span(),
            },
            blk(
                1,
                vec![],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
            ),
            blk(2, vec![], ret(MirOperand::Constant(MirConstant::Int(-1)))),
        ],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let _ = void_t;

    let prog = MirProgram {
        functions: vec![gen_fn, consumer_fn],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
    let lir = crate::lower_program_with_config(&validated, crate::LowerConfig::canonical())
        .expect("stepped failable AsyncCursor lowers without place-write-repr-mismatch");
    let dec = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode LIR");
    let checked = validate(&dec).expect("validate LIR");
    let mut host = Wave11DHost::default();
    let out = run(&checked, FuncId(1), &[Scalar::Ptr(0)], &mut host).expect("oracle run");
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(42)]));

    // Also exercise the error settlement path (`NEXT_ERROR` routes to `error_block`).
    let mut err_host = Wave11DHost {
        producer_error: 1,
        ..Wave11DHost::default()
    };
    let err_out =
        run(&checked, FuncId(1), &[Scalar::Ptr(0)], &mut err_host).expect("oracle run (err)");
    assert_eq!(err_out, Outcome::Returned(vec![Scalar::I64(-1)]));
}

#[test]
fn direct_fault_union_nuntius_emits_direct_traps() {
    use radix_lir::{Constant, Op, Term};

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let nuntius_sym = interner.intern("nuntius");
    let fault_def = DefId(9160);
    let neg_def = DefId(9161);
    let oob_def = DefId(9162);
    let fault_t = MirType::semantic(types.intern(Type::Enum(fault_def)));
    let text_t = MirType::semantic(types.primitive(Primitive::String));
    let union_t = MirType::semantic(types.intern(Type::Union(vec![
        text_t.semantic_id(),
        fault_t.semantic_id(),
    ])));

    let prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![param(0, union_t, MirParamMode::Owned)],
            vec![local(0, union_t), local(1, text_t)],
            text_t,
            vec![blk(
                0,
                vec![assign(
                    MirPlace::local(MirLocalId(1)),
                    0,
                    MirValueKind::Operand(MirOperand::Place(MirPlace {
                        base: radix_mir::MirPlaceBase::Local(MirLocalId(0)),
                        projections: vec![radix_mir::MirProjection::Field(nuntius_sym)],
                    })),
                    text_t,
                )],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
            )],
        )],
        ..MirProgram::default()
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.enum_variants.insert(fault_def, vec![neg_def, oob_def]);
    ctx.variant_parents.insert(neg_def, fault_def);
    ctx.variant_parents.insert(oob_def, fault_def);
    ctx.variant_field_order.insert(neg_def, vec![]);
    ctx.variant_field_order.insert(oob_def, vec![]);
    ctx.variant_fields.insert(neg_def, Default::default());
    ctx.variant_fields.insert(oob_def, Default::default());
    ctx.display_names.insert(fault_def, "IndexFault".to_owned());
    ctx.display_names
        .insert(neg_def, "IndexFault.NegativeIndex".to_owned());
    ctx.display_names
        .insert(oob_def, "IndexFault.ListWindowOutOfBounds".to_owned());

    let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("LIR lowering succeeds");
    let dec = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode LIR");
    let checked = validate(&dec).expect("validate LIR");
    let program = checked.program();
    let func = &program.functions[0];

    let trap_idx = program
        .imports
        .iter()
        .position(|imp| imp.name == SYMBOL_TRAP)
        .expect("program must import SYMBOL_TRAP");
    let trap_id = radix_lir::ImportId(u32::try_from(trap_idx).expect("import id fits in u32"));

    let mut const_i8_ones = std::collections::HashSet::new();
    let mut trap_blocks = 0;
    for b in &func.blocks {
        for inst in &b.insts {
            if matches!(inst.op, Op::Const(Constant::I8(1))) {
                const_i8_ones.extend(inst.results.iter().map(|(id, _)| *id));
            }
        }
    }
    for b in &func.blocks {
        if let Term::Branch { cond, .. } = b.term {
            assert!(
                !const_i8_ones.contains(&cond),
                "block {:?} must not branch on Constant::I8(1)",
                b.id
            );
        }
        if b.insts
            .iter()
            .any(|inst| matches!(inst.op, Op::CallImport { import, .. } if import == trap_id))
        {
            trap_blocks += 1;
            assert!(
                b.insts.last().is_some_and(
                    |inst| matches!(inst.op, Op::CallImport { import, .. } if import == trap_id)
                ),
                "__faber_rt_v1_trap must be the last instruction in block {:?}",
                b.id
            );
            assert_eq!(
                b.term,
                Term::Trap {
                    kind: TrapKind::ProgramLogic,
                    site: 0,
                }
            );
        }
    }
    assert_eq!(
        trap_blocks, 2,
        "expected direct trap blocks for both direct fault union and nested fault enum fallbacks"
    );
}

#[path = "extra_types_enum_key_test.rs"]
mod enum_key_tests;
