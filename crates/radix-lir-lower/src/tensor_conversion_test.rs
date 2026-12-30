//! Regression tests for issue #3010:
//! 1. `TensorFromFlat` / tensor conversions route zero-handle failures to conversion error
//!    channels (`textus`, `ConversioFault`) instead of trapping unconditionally, while still
//!    trapping when no error channel is declared.
//! 2. `list<b8> -> tensor<T, shape> via le|be` (and `bytes -> tensor<T, shape> via le|be`)
//!    decodes bytes through `__faber_rt_v1_tensor_from_bytes` with the requested byte order
//!    (`flags = 0` for `le`, `flags = 1` for `be`) instead of misrouting through
//!    `__faber_rt_v1_tensor_from_flat_cells`, and routes byte-count mismatches through the
//!    error channel with `trap_text::BYTES_TENSOR_LENGTH_MISMATCH`.

use super::*;
use crate::{LowerConfig, lower_program_with_config, sexp, validate};
use radix_abi::{
    SYMBOL_ARENA_ALLOC, SYMBOL_ARRAY_GET, SYMBOL_ARRAY_LENGTH, SYMBOL_ARRAY_NEW, SYMBOL_ARRAY_PUSH,
    SYMBOL_TENSOR_EMPTY, SYMBOL_TENSOR_FLAT_FAILURE, SYMBOL_TENSOR_FROM_BYTES,
    SYMBOL_TENSOR_FROM_FLAT_CELLS, SYMBOL_TENSOR_GET, SYMBOL_TENSOR_NARROW_CHECKED,
    SYMBOL_TENSOR_NARROW_FAILURE, SYMBOL_TEXT_LENGTH, SYMBOL_TRAP,
};
use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{FuncId, Import, Program, TrapKind};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirCallee, MirCollectionOp, MirConstant, MirConversion, MirConversionFlavor,
    MirFunction, MirFunctionId, MirInterner, MirIntrinsic, MirLocal, MirLocalId, MirOperand,
    MirParam, MirParamMode, MirPlace, MirProgram, MirRuntimeCall, MirStatement, MirStatementKind,
    MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId,
    MirValueKind, ValidatedMir,
};
use radix_runtime_contract::trap::text as trap_text;
use radix_types::{BitsWidth, IndexExpr, NumericWidth, Primitive, Type, TypeTable};
use std::collections::HashMap;

fn span() -> Span {
    Span::default()
}

fn loc(id: u32) -> MirOperand {
    MirOperand::Place(MirPlace::local(MirLocalId(id)))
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

fn blk(id: u32, statements: Vec<MirStatement>, terminator: MirTerminator) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator,
        span: span(),
    }
}

fn rt_call(
    dst: Option<MirPlace>,
    intrinsic: MirIntrinsic,
    args: Vec<MirOperand>,
    return_ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: dst,
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty,
            },
        },
        span: span(),
    }
}

fn make_conversio_fault_types(
    types: &mut TypeTable,
    interner: &mut Interner,
) -> (
    MirType,
    DefId,
    DefId,
    radix_lexer::Symbol,
    radix_lexer::Symbol,
    Vec<(DefId, &'static str)>,
    Vec<(DefId, Vec<DefId>)>,
    Vec<(DefId, Vec<(radix_lexer::Symbol, TypeId)>)>,
) {
    let text_id = types.primitive(Primitive::String);
    let enum_def = DefId(910);
    let failed_def = DefId(911);
    let oor_def = DefId(912);
    let from_sym = interner.intern("from");
    let to_sym = interner.intern("to");
    let enum_ty = MirType::semantic(types.intern(Type::Enum(enum_def)));
    (
        enum_ty,
        failed_def,
        oor_def,
        from_sym,
        to_sym,
        vec![
            (enum_def, "ConversioFault"),
            (failed_def, "ConversioFault.Failed"),
            (oor_def, "ConversioFault.OutOfRange"),
        ],
        vec![(enum_def, vec![failed_def, oor_def])],
        vec![
            (failed_def, vec![(from_sym, text_id), (to_sym, text_id)]),
            (oor_def, vec![(from_sym, text_id), (to_sym, text_id)]),
        ],
    )
}

fn lower_and_roundtrip(
    functions: Vec<MirFunction>,
    types: &TypeTable,
    interner: &Interner,
    display_names: Vec<(DefId, &'static str)>,
    enum_variants: Vec<(DefId, Vec<DefId>)>,
    struct_fields: Vec<(DefId, Vec<(radix_lexer::Symbol, TypeId)>)>,
) -> Program {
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
    let validated = ValidatedMir::new(MirProgram { functions }, ctx).expect("valid MIR");
    let lir = lower_program_with_config(
        &validated,
        LowerConfig {
            inline_host_rt: false,
            ..LowerConfig::default()
        },
    )
    .expect("lower to LIR");
    validate(&lir).expect("valid LIR");
    let encoded = sexp::encode(&lir).to_string_pretty();
    let decoded = sexp::decode(&encoded).expect("decode LIR");
    validate(&decoded).expect("valid decoded LIR");
    decoded
}

fn run_with_host(program: &Program, host: &mut ConversionHost) -> Outcome {
    let checked = validate(program).expect("valid LIR");
    run(&checked, FuncId(0), &[Scalar::Ptr(0x1000)], host).expect("run LIR")
}

fn read_text(mem: &OracleMemory, ptr: u64) -> String {
    if ptr == 0 {
        return String::new();
    }
    let len_bytes = mem.read(ptr, 8).expect("read text len");
    let len = i64::from_le_bytes(len_bytes.try_into().unwrap()) as usize;
    let raw = mem.read(ptr + 8, len).expect("read text body");
    String::from_utf8(raw.to_vec()).expect("utf8")
}

fn write_text(mem: &mut OracleMemory, text: &str) -> u64 {
    let bytes = text.as_bytes();
    let p = mem.alloc_bytes(8 + bytes.len(), 8);
    mem.write(p, &(bytes.len() as i64).to_le_bytes())
        .expect("write text len");
    mem.write(p + 8, bytes).expect("write text body");
    p
}

struct ConversionHost {
    next_arr: u64,
    arrays: HashMap<u64, Vec<i64>>,
    next_tensor: i64,
    tensors: HashMap<i64, (i64, Vec<i64>, Vec<u64>)>,
    last_flat_failure: Option<(usize, usize)>,
    saw_from_flat: bool,
    saw_from_bytes: Vec<i32>,
    seen_texts: Vec<String>,
    traps: Vec<(String, i32)>,
}

impl ConversionHost {
    fn new() -> Self {
        Self {
            next_arr: 0x10_000,
            arrays: HashMap::new(),
            next_tensor: 1,
            tensors: HashMap::new(),
            last_flat_failure: None,
            saw_from_flat: false,
            saw_from_bytes: Vec::new(),
            seen_texts: Vec::new(),
            traps: Vec::new(),
        }
    }

    fn new_arr(&mut self, items: Vec<i64>) -> u64 {
        let p = self.next_arr;
        self.next_arr += 0x100;
        self.arrays.insert(p, items);
        p
    }
}

impl RuntimeHost for ConversionHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        let ptr_at = |i: usize| match args[i] {
            Scalar::Ptr(p) => p,
            other => panic!("expected ptr at arg {i}, got {other:?}"),
        };
        let i32_at = |i: usize| match args[i] {
            Scalar::I32(v) => v,
            other => panic!("expected i32 at arg {i}, got {other:?}"),
        };
        let i64_at = |i: usize| match args[i] {
            Scalar::I64(v) => v,
            other => panic!("expected i64 at arg {i}, got {other:?}"),
        };
        match import.name.as_str() {
            SYMBOL_ARENA_ALLOC => {
                let size = i64_at(1).max(1) as usize;
                let align = i64_at(2).max(1) as usize;
                Ok(Some(Scalar::Ptr(mem.alloc_bytes(size, align))))
            }
            SYMBOL_ARRAY_NEW => Ok(Some(Scalar::Ptr(self.new_arr(Vec::new())))),
            SYMBOL_ARRAY_PUSH => {
                let h = ptr_at(1);
                let v = i64_at(2);
                self.arrays.entry(h).or_default().push(v);
                Ok(Some(Scalar::Ptr(h)))
            }
            SYMBOL_ARRAY_LENGTH => {
                let len = self.arrays.get(&ptr_at(1)).map_or(0, Vec::len);
                Ok(Some(Scalar::I64(len as i64)))
            }
            SYMBOL_ARRAY_GET => {
                let idx = i64_at(2) as usize;
                let v = self
                    .arrays
                    .get(&ptr_at(1))
                    .and_then(|a| a.get(idx))
                    .copied()
                    .unwrap_or(0);
                Ok(Some(Scalar::I64(v)))
            }
            SYMBOL_TENSOR_EMPTY => {
                let id = self.next_tensor;
                self.next_tensor += 1;
                self.tensors.insert(id, (DENSE_KIND_F32, vec![0], vec![]));
                Ok(Some(Scalar::I64(id)))
            }
            SYMBOL_TENSOR_FROM_FLAT_CELLS => {
                self.saw_from_flat = true;
                let flat = self.arrays.get(&ptr_at(1)).cloned().unwrap_or_default();
                let shape = self.arrays.get(&ptr_at(2)).cloned().unwrap_or_default();
                let expected: i64 = shape.iter().product();
                if i64::try_from(flat.len()).unwrap_or(-1) != expected {
                    self.last_flat_failure = Some((expected as usize, flat.len()));
                    return Ok(Some(Scalar::I64(0)));
                }
                let id = self.next_tensor;
                self.next_tensor += 1;
                let data = flat.into_iter().map(|v| v as u64).collect();
                self.tensors.insert(id, (i64_at(3), shape, data));
                Ok(Some(Scalar::I64(id)))
            }
            SYMBOL_TENSOR_FLAT_FAILURE => {
                let (expected, actual) = self.last_flat_failure.unwrap_or((0, 0));
                let msg = format!("tensor conversion expected {expected} elements, got {actual}");
                Ok(Some(Scalar::Ptr(write_text(mem, &msg))))
            }
            SYMBOL_TENSOR_NARROW_CHECKED => Ok(Some(Scalar::I64(0))),
            SYMBOL_TENSOR_NARROW_FAILURE => Ok(Some(Scalar::Ptr(write_text(
                mem,
                "tensor narrowing out of range",
            )))),
            SYMBOL_TENSOR_FROM_BYTES => {
                let bytes_ptr = ptr_at(1);
                let shape = self.arrays.get(&ptr_at(2)).cloned().unwrap_or_default();
                let kind = i64_at(3);
                let flags = i32_at(4);
                self.saw_from_bytes.push(flags);
                let len_bytes = mem.read(bytes_ptr, 8).expect("read bytes len");
                let len = i64::from_le_bytes(len_bytes.try_into().unwrap()) as usize;
                let raw = mem
                    .read(bytes_ptr + 8, len)
                    .expect("read bytes body")
                    .to_vec();
                let width = match kind {
                    DENSE_KIND_U32 | DENSE_KIND_I32 | DENSE_KIND_F32 => 4,
                    DENSE_KIND_U64 | DENSE_KIND_I64 | DENSE_KIND_F64 => 8,
                    _ => 1,
                };
                let count: usize = shape.iter().map(|&d| d as usize).product();
                if count > raw.len() / width {
                    return Ok(Some(Scalar::I64(0)));
                }
                let big = flags & 1 != 0;
                let mut data = Vec::with_capacity(count);
                for idx in 0..count {
                    let start = idx * width;
                    let mut word = 0u64;
                    for b in 0..width {
                        let pos = if big { width - 1 - b } else { b };
                        word |= u64::from(raw[start + pos]) << (8 * b);
                    }
                    data.push(word);
                }
                let id = self.next_tensor;
                self.next_tensor += 1;
                self.tensors.insert(id, (kind, shape, data));
                Ok(Some(Scalar::I64(id)))
            }
            SYMBOL_TENSOR_GET => {
                let (_, _, data) = self.tensors.get(&i64_at(1)).expect("tensor exists");
                let coords = self.arrays.get(&ptr_at(2)).cloned().unwrap_or_default();
                Ok(Some(Scalar::I64(data[coords[0] as usize] as i64)))
            }
            SYMBOL_TEXT_LENGTH => {
                let text = read_text(mem, ptr_at(1));
                let len = text.len() as i64;
                self.seen_texts.push(text);
                Ok(Some(Scalar::I64(len)))
            }
            SYMBOL_TRAP => {
                let msg = read_text(mem, ptr_at(1));
                let kind = i32_at(2);
                self.traps.push((msg, kind));
                Ok(None)
            }
            other => panic!("unexpected import {other}"),
        }
    }
}

fn build_columna_fn(
    error_ty: Option<MirType>,
    types: &mut TypeTable,
) -> (MirFunction, MirType, MirType) {
    let f64_ty = MirType::semantic(types.primitive(Primitive::Float));
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let four = types.intern_index(IndexExpr::Literal(4));
    let shape_4 = types.intern_index(IndexExpr::Tuple(vec![four]));
    let tf64_4 = MirType::semantic(types.intern(Type::Tensor(f64_ty.semantic_id(), shape_4)));
    let lf64 = MirType::semantic(types.intern(Type::Array(f64_ty.semantic_id())));
    let li64 = MirType::semantic(types.intern(Type::Array(i64_ty.semantic_id())));

    let columna = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: lf64,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, lf64), local(1, tf64_4), local(2, li64)],
        temps: vec![],
        return_ty: tf64_4,
        error_ty,
        blocks: vec![blk(
            0,
            vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(2)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: li64,
                            fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                                MirOperand::Constant(MirConstant::Int(4)),
                            )]),
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(1)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tensor,
                            ty: tf64_4,
                            fields: MirAggregateFields::Ordered(vec![]),
                        },
                    },
                    span: span(),
                },
                rt_call(
                    Some(MirPlace::local(MirLocalId(1))),
                    MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
                    vec![loc(1), loc(0), loc(2)],
                    tf64_4,
                ),
            ],
            MirTerminator {
                kind: MirTerminatorKind::Return(Some(loc(1))),
                span: span(),
            },
        )],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    (columna, lf64, tf64_4)
}

fn three_f32_array(dst: u32, lf32: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(dst)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: lf32,
                fields: MirAggregateFields::Ordered(vec![
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(1.0))),
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(2.0))),
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(3.0))),
                ]),
            },
        },
        span: span(),
    }
}

fn capture_text_len_stmt(dst: u32, text_local: u32, i64_ty: MirType) -> MirStatement {
    rt_call(
        Some(MirPlace::local(MirLocalId(dst))),
        MirIntrinsic::Collection(MirCollectionOp::Length),
        vec![loc(text_local)],
        i64_ty,
    )
}

#[test]
fn tensor_from_flat_mismatch_routes_to_error_channel_and_traps_without_channel() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));

    // 1. With declared `textus` error channel (matches columna-return-only-size-caller-mismatch).
    let (columna, lf32, tf32_4) = build_columna_fn(Some(text_ty), &mut types);
    let main_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![
            local(0, lf32),
            local(1, tf32_4),
            local(2, text_ty),
            local(3, i64_ty),
        ],
        temps: vec![],
        return_ty: i64_ty,
        error_ty: None,
        blocks: vec![
            blk(
                0,
                vec![three_f32_array(0, lf32)],
                MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![loc(0)],
                        destination: Some(MirPlace::local(MirLocalId(1))),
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
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        0,
                    )))),
                    span: span(),
                },
            ),
            blk(
                2,
                vec![capture_text_len_stmt(3, 2, i64_ty)],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        100,
                    )))),
                    span: span(),
                },
            ),
        ],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let lir = lower_and_roundtrip(
        vec![main_fn, columna],
        &types,
        &interner,
        vec![],
        vec![],
        vec![],
    );
    let encoded = sexp::encode(&lir).to_string_pretty();
    assert!(
        encoded.contains(SYMBOL_TENSOR_FLAT_FAILURE),
        "expected tensor_flat_failure call in LIR:\n{encoded}"
    );
    assert!(
        lir.functions[1]
            .blocks
            .iter()
            .all(|b| !matches!(b.term, radix_lir::Term::Trap { .. })),
        "error-channel columna must not trap on mismatch:\n{encoded}"
    );
    let mut host = ConversionHost::new();
    let outcome = run_with_host(&lir, &mut host);
    assert_eq!(outcome, Outcome::Returned(vec![Scalar::I64(100)]));
    assert!(host.saw_from_flat);
    assert!(host.traps.is_empty(), "must not trap when caught");
    assert_eq!(
        host.seen_texts,
        vec!["tensor conversion expected 4 elements, got 3"]
    );

    // 2. Real invalid-input control: without an error channel, mismatch still traps exit-65.
    let mut types_trap = TypeTable::new();
    let (columna_trap, lf32_t, tf32_t) = build_columna_fn(None, &mut types_trap);
    let main_trap = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, lf32_t), local(1, tf32_t)],
        temps: vec![],
        return_ty: tf32_t,
        error_ty: None,
        blocks: vec![blk(
            0,
            vec![
                three_f32_array(0, lf32_t),
                MirStatement {
                    kind: MirStatementKind::Call {
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![loc(0)],
                        destination: Some(MirPlace::local(MirLocalId(1))),
                    },
                    span: span(),
                },
            ],
            MirTerminator {
                kind: MirTerminatorKind::Return(Some(loc(1))),
                span: span(),
            },
        )],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let lir_trap = lower_and_roundtrip(
        vec![main_trap, columna_trap],
        &types_trap,
        &interner,
        vec![],
        vec![],
        vec![],
    );
    let mut host_trap = ConversionHost::new();
    assert_eq!(
        run_with_host(&lir_trap, &mut host_trap),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            site: 0,
        }
    );
    assert_eq!(
        host_trap.traps,
        vec![("tensor conversion expected 4 elements, got 3".to_owned(), 1)]
    );
}

#[test]
fn tensor_from_flat_mismatch_routes_conversio_fault() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let (fault_ty, _failed_def, _oor_def, _from_sym, _to_sym, names, vars, fields) =
        make_conversio_fault_types(&mut types, &mut interner);
    let (columna, lf32, tf32_4) = build_columna_fn(Some(fault_ty), &mut types);
    let main_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, lf32), local(1, tf32_4), local(2, fault_ty)],
        temps: vec![],
        return_ty: i64_ty,
        error_ty: None,
        blocks: vec![
            blk(
                0,
                vec![three_f32_array(0, lf32)],
                MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![loc(0)],
                        destination: Some(MirPlace::local(MirLocalId(1))),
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
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        0,
                    )))),
                    span: span(),
                },
            ),
            blk(
                2,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        100,
                    )))),
                    span: span(),
                },
            ),
        ],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let lir = lower_and_roundtrip(
        vec![main_fn, columna],
        &types,
        &interner,
        names,
        vars,
        fields,
    );
    assert!(
        lir.data.iter().any(|d| d.bytes.ends_with(b"lista")),
        "expected 'lista' label in lowered LIR data"
    );
    assert!(
        lir.data.iter().any(|d| d.bytes.ends_with(b"tensor")),
        "expected 'tensor' label in lowered LIR data"
    );
    assert!(
        lir.functions[1]
            .blocks
            .iter()
            .all(|b| !matches!(b.term, radix_lir::Term::Trap { .. })),
        "ConversioFault error channel must not trap"
    );
    let mut host = ConversionHost::new();
    assert_eq!(
        run_with_host(&lir, &mut host),
        Outcome::Returned(vec![Scalar::I64(100)])
    );
    assert!(host.traps.is_empty());
}

#[test]
fn byte_list_to_tensor_decodes_le_be_and_routes_short_input_error() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let le_sym = interner.intern("le");
    let be_sym = interner.intern("be");
    let (fault_ty, _failed_def, _oor_def, _from_sym, _to_sym, names, vars, fields) =
        make_conversio_fault_types(&mut types, &mut interner);

    let b8_ty = MirType::semantic(types.intern(Type::Bits(BitsWidth::B8)));
    let lb8_ty = MirType::semantic(types.intern(Type::Array(b8_ty.semantic_id())));
    let u32_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U32)));
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let one = types.intern_index(IndexExpr::Literal(1));
    let shape_1 = types.intern_index(IndexExpr::Tuple(vec![one]));
    let tu32_1 = MirType::semantic(types.intern(Type::Tensor(u32_ty.semantic_id(), shape_1)));
    let li64 = MirType::semantic(types.intern(Type::Array(i64_ty.semantic_id())));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));

    let make_decode_fn =
        |id: u32, order: radix_lexer::Symbol, err_ty: Option<MirType>| MirFunction {
            id: MirFunctionId(id),
            source: None,
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: lb8_ty,
                mode: MirParamMode::Owned,
                span: span(),
            }],
            locals: vec![local(0, lb8_ty), local(1, tu32_1)],
            temps: vec![],
            return_ty: tu32_1,
            error_ty: err_ty,
            blocks: vec![blk(
                0,
                vec![rt_call(
                    Some(MirPlace::local(MirLocalId(1))),
                    MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty: lb8_ty,
                        target_ty: tu32_1,
                        params: vec![order],
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: vec![],
                    }),
                    vec![loc(0)],
                    tu32_1,
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(loc(1))),
                    span: span(),
                },
            )],
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        };

    let make_byte_array = |dst: u32, bytes: &[u8]| MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(dst)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: lb8_ty,
                fields: MirAggregateFields::Ordered(
                    bytes
                        .iter()
                        .map(|&b| {
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                i64::from(b),
                            )))
                        })
                        .collect(),
                ),
            },
        },
        span: span(),
    };

    let main_ok = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![
            local(0, lb8_ty),
            local(1, tu32_1),
            local(2, tu32_1),
            local(3, li64),
            local(4, u32_ty),
            local(5, u32_ty),
            local(6, i64_ty),
            local(7, fault_ty),
        ],
        temps: vec![],
        return_ty: i64_ty,
        error_ty: None,
        blocks: vec![
            blk(
                0,
                vec![
                    make_byte_array(0, &[0x01, 0x02, 0x03, 0x04]),
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(3)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Array,
                                ty: li64,
                                fields: MirAggregateFields::Ordered(vec![
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(0),
                                    )),
                                ]),
                            },
                        },
                        span: span(),
                    },
                ],
                MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![loc(0)],
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        ok_block: MirBlockId(1),
                        error_place: MirPlace::local(MirLocalId(7)),
                        error_block: MirBlockId(3),
                    },
                    span: span(),
                },
            ),
            blk(
                1,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        callee: MirCallee::Function(MirFunctionId(2)),
                        args: vec![loc(0)],
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        ok_block: MirBlockId(2),
                        error_place: MirPlace::local(MirLocalId(7)),
                        error_block: MirBlockId(3),
                    },
                    span: span(),
                },
            ),
            blk(
                2,
                vec![
                    rt_call(
                        Some(MirPlace::local(MirLocalId(4))),
                        MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                        vec![loc(1), loc(3)],
                        u32_ty,
                    ),
                    rt_call(
                        Some(MirPlace::local(MirLocalId(5))),
                        MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                        vec![loc(2), loc(3)],
                        u32_ty,
                    ),
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(6)),
                            value: MirValue {
                                id: MirValueId(99),
                                ty: i64_ty,
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(4))),
                                    rhs: MirOperand::Place(MirPlace::local(MirLocalId(5))),
                                },
                                span: span(),
                            },
                        },
                        span: span(),
                    },
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(loc(6))),
                    span: span(),
                },
            ),
            blk(
                3,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        -1,
                    )))),
                    span: span(),
                },
            ),
        ],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let lir = lower_and_roundtrip(
        vec![
            main_ok,
            make_decode_fn(1, le_sym, Some(fault_ty)),
            make_decode_fn(2, be_sym, Some(fault_ty)),
        ],
        &types,
        &interner,
        names.clone(),
        vars.clone(),
        fields.clone(),
    );
    let encoded = sexp::encode(&lir).to_string_pretty();
    assert!(
        encoded.contains(SYMBOL_TENSOR_FROM_BYTES),
        "expected tensor_from_bytes import in LIR:\n{encoded}"
    );
    assert!(
        !encoded.contains(SYMBOL_TENSOR_FROM_FLAT_CELLS),
        "list<b8> -> tensor<u32, [1]> must not lower through tensor_from_flat_cells:\n{encoded}"
    );

    let mut host = ConversionHost::new();
    // 67305985 (LE: 0x04030201) + 16909060 (BE: 0x01020304) = 84215045
    assert_eq!(
        run_with_host(&lir, &mut host),
        Outcome::Returned(vec![Scalar::I64(67305985 + 16909060)])
    );
    assert_eq!(
        host.saw_from_bytes,
        vec![0, 1],
        "expected flags [le=0, be=1]"
    );
    assert!(host.traps.is_empty());

    // Real invalid-input control: 3 bytes into tensor<u32, [1]> routes ConversioFault.Failed.
    let main_short = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, lb8_ty), local(1, tu32_1), local(2, fault_ty)],
        temps: vec![],
        return_ty: i64_ty,
        error_ty: None,
        blocks: vec![
            blk(
                0,
                vec![make_byte_array(0, &[0x01, 0x02, 0x03])],
                MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![loc(0)],
                        destination: Some(MirPlace::local(MirLocalId(1))),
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
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        0,
                    )))),
                    span: span(),
                },
            ),
            blk(
                2,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        100,
                    )))),
                    span: span(),
                },
            ),
        ],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let lir_short = lower_and_roundtrip(
        vec![main_short, make_decode_fn(1, le_sym, Some(fault_ty))],
        &types,
        &interner,
        names,
        vars,
        fields,
    );
    let mut host_short = ConversionHost::new();
    assert_eq!(
        run_with_host(&lir_short, &mut host_short),
        Outcome::Returned(vec![Scalar::I64(100)])
    );
    assert!(host_short.traps.is_empty());
    assert!(
        lir_short.data.iter().any(|d| d.bytes.ends_with(b"bytes")),
        "expected 'bytes' fault label in LIR data"
    );

    // Text error channel + uncaught trap controls for short byte input.
    let main_text = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![
            local(0, lb8_ty),
            local(1, tu32_1),
            local(2, text_ty),
            local(3, i64_ty),
        ],
        temps: vec![],
        return_ty: i64_ty,
        error_ty: None,
        blocks: vec![
            blk(
                0,
                vec![make_byte_array(0, &[0x01, 0x02, 0x03])],
                MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![loc(0)],
                        destination: Some(MirPlace::local(MirLocalId(1))),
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
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        0,
                    )))),
                    span: span(),
                },
            ),
            blk(
                2,
                vec![capture_text_len_stmt(3, 2, i64_ty)],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        100,
                    )))),
                    span: span(),
                },
            ),
        ],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let lir_text = lower_and_roundtrip(
        vec![main_text, make_decode_fn(1, be_sym, Some(text_ty))],
        &types,
        &interner,
        vec![],
        vec![],
        vec![],
    );
    let mut host_text = ConversionHost::new();
    assert_eq!(
        run_with_host(&lir_text, &mut host_text),
        Outcome::Returned(vec![Scalar::I64(100)])
    );
    assert_eq!(
        host_text.seen_texts,
        vec![trap_text::BYTES_TENSOR_LENGTH_MISMATCH]
    );
    assert!(host_text.traps.is_empty());

    // Uncaught trap control (error_ty = None).
    let main_trap = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, lb8_ty), local(1, tu32_1)],
        temps: vec![],
        return_ty: tu32_1,
        error_ty: None,
        blocks: vec![blk(
            0,
            vec![
                make_byte_array(0, &[0x01, 0x02, 0x03]),
                MirStatement {
                    kind: MirStatementKind::Call {
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![loc(0)],
                        destination: Some(MirPlace::local(MirLocalId(1))),
                    },
                    span: span(),
                },
            ],
            MirTerminator {
                kind: MirTerminatorKind::Return(Some(loc(1))),
                span: span(),
            },
        )],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let lir_trap = lower_and_roundtrip(
        vec![main_trap, make_decode_fn(1, le_sym, None)],
        &types,
        &interner,
        vec![],
        vec![],
        vec![],
    );
    let mut host_trap = ConversionHost::new();
    assert_eq!(
        run_with_host(&lir_trap, &mut host_trap),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            site: 0,
        }
    );
    assert_eq!(
        host_trap.traps,
        vec![(trap_text::BYTES_TENSOR_LENGTH_MISMATCH.to_owned(), 1)]
    );
}

#[test]
fn byte_list_to_wide_tensor_without_endian_refuses() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let b8_ty = MirType::semantic(types.intern(Type::Bits(BitsWidth::B8)));
    let lb8_ty = MirType::semantic(types.intern(Type::Array(b8_ty.semantic_id())));
    let u32_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U32)));
    let one = types.intern_index(IndexExpr::Literal(1));
    let shape_1 = types.intern_index(IndexExpr::Tuple(vec![one]));
    let tu32_1 = MirType::semantic(types.intern(Type::Tensor(u32_ty.semantic_id(), shape_1)));
    let f = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: lb8_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, lb8_ty), local(1, tu32_1)],
        temps: vec![],
        return_ty: tu32_1,
        error_ty: None,
        blocks: vec![blk(
            0,
            vec![rt_call(
                Some(MirPlace::local(MirLocalId(1))),
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: lb8_ty,
                    target_ty: tu32_1,
                    params: vec![],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: vec![],
                }),
                vec![loc(0)],
                tu32_1,
            )],
            MirTerminator {
                kind: MirTerminatorKind::Return(Some(loc(1))),
                span: span(),
            },
        )],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(MirProgram { functions: vec![f] }, ctx).expect("valid MIR");
    assert!(
        lower_program_with_config(&validated, LowerConfig::default()).is_err(),
        "expected refusal when wide byte decode omits le/be"
    );
}

#[test]
fn tensor_narrow_mismatch_routes_to_text_error_channel() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let i32_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32)));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let two = types.intern_index(IndexExpr::Literal(2));
    let shape_2 = types.intern_index(IndexExpr::Tuple(vec![two]));
    let ti64_2 = MirType::semantic(types.intern(Type::Tensor(i64_ty.semantic_id(), shape_2)));
    let ti32_2 = MirType::semantic(types.intern(Type::Tensor(i32_ty.semantic_id(), shape_2)));

    let narrow_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: ti64_2,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, ti64_2), local(1, ti32_2)],
        temps: vec![],
        return_ty: ti32_2,
        error_ty: Some(text_ty),
        blocks: vec![blk(
            0,
            vec![rt_call(
                Some(MirPlace::local(MirLocalId(1))),
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: ti64_2,
                    target_ty: ti32_2,
                    params: vec![],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: vec![],
                }),
                vec![loc(0)],
                ti32_2,
            )],
            MirTerminator {
                kind: MirTerminatorKind::Return(Some(loc(1))),
                span: span(),
            },
        )],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let lir = lower_and_roundtrip(vec![narrow_fn], &types, &interner, vec![], vec![], vec![]);
    let encoded = sexp::encode(&lir).to_string_pretty();
    assert!(encoded.contains(SYMBOL_TENSOR_NARROW_CHECKED));
    assert!(encoded.contains(SYMBOL_TENSOR_NARROW_FAILURE));
    assert!(
        lir.functions[0]
            .blocks
            .iter()
            .all(|b| !matches!(b.term, radix_lir::Term::Trap { .. })),
        "error-channel tensor narrow must not trap:\n{encoded}"
    );
}
