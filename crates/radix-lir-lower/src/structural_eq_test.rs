//! Decoded-LIR oracle execution tests for whole-value structural equality,
//! `Switch` on `Handle(Text | Ascii)`, and cross-policy / cross-carrier `Option` writes.

use crate::*;
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_lir::semantics::Scalar;
use radix_lir::{Import, Program};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirInterner,
    MirLocal, MirNamedOperand, MirOptionOp, MirOptionUnwrapMode, MirPlace, MirProgram,
    MirStatement, MirSwitchCase, MirTerminator, MirValidationContext,
};
use radix_types::{AppliedArg, IndexExpr, Type, TypeTable};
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

fn block(id: u32, statements: Vec<MirStatement>, terminator: MirTerminator) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator,
        span: span(),
    }
}

fn place(id: u32) -> MirPlace {
    MirPlace::local(MirLocalId(id))
}

fn assign(dst: MirPlace, value: MirValue) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign { place: dst, value },
        span: span(),
    }
}

fn construct(dst: MirPlace, aggregate: MirAggregate) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Construct {
            destination: dst,
            aggregate,
        },
        span: span(),
    }
}

fn ret(id: u32) -> MirTerminator {
    MirTerminator {
        kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(id)))),
        span: span(),
    }
}

fn i64_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64)))
}

fn u8_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8)))
}

fn sat_u8_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::U8)))
}

fn f64_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F64)))
}

fn f32_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32)))
}

fn bool_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.primitive(Primitive::Bool))
}

fn text_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.primitive(Primitive::String))
}

fn ascii_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.primitive(Primitive::Ascii))
}

fn opt_ty(types: &mut TypeTable, inner: MirType) -> MirType {
    MirType::semantic(types.intern(Type::Option(inner.semantic_id())))
}

fn record_ty(types: &mut TypeTable, fields: Vec<(Symbol, TypeId)>) -> MirType {
    MirType::semantic(types.record(fields))
}

fn val_op(id: u32, op: MirOperand, ty: MirType) -> MirValue {
    MirValue {
        id: MirValueId(id),
        kind: MirValueKind::Operand(op),
        ty,
        span: span(),
    }
}

fn val_const(id: u32, c: MirConstant, ty: MirType) -> MirValue {
    val_op(id, MirOperand::Constant(c), ty)
}

fn val_bin(id: u32, op: MirBinOp, lhs: MirOperand, rhs: MirOperand, ty: MirType) -> MirValue {
    MirValue {
        id: MirValueId(id),
        kind: MirValueKind::Binary { op, lhs, rhs },
        ty,
        span: span(),
    }
}

fn val_opt(id: u32, op: MirOptionOp, ty: MirType) -> MirValue {
    MirValue {
        id: MirValueId(id),
        kind: MirValueKind::Option(op),
        ty,
        span: span(),
    }
}

fn make_fn(
    id: u32,
    locals: Vec<MirLocal>,
    return_ty: MirType,
    blocks: Vec<MirBlock>,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: None,
        params: vec![],
        locals,
        temps: vec![],
        blocks,
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    }
}

/// Oracle host implementing arena allocation, arrays, and Text/ASCII ops with strict
/// memory-layout assertions (`Ascii` is NUL-terminated; `Text` is `[len: i64, bytes...]`).
#[derive(Default)]
struct StructuralTestHost {
    next_arr: u64,
    arrays: HashMap<u64, Vec<i64>>,
    text_from_ascii_calls: usize,
    text_eq_calls: usize,
    ascii_eq_calls: usize,
    array_eq_calls: usize,
}

impl StructuralTestHost {
    fn new() -> Self {
        Self {
            next_arr: 0x0080_0000,
            ..Default::default()
        }
    }

    fn alloc(&mut self, mem: &mut OracleMemory, size: usize, align: usize) -> u64 {
        let addr = mem.alloc_bytes(size.max(1), align.max(1));
        let zeros = vec![0u8; size.max(1)];
        mem.write(addr, &zeros).expect("oracle alloc write");
        addr
    }

    fn read_text(mem: &OracleMemory, ptr: u64) -> Vec<u8> {
        let len_bytes = mem.read(ptr, 8).expect("read text len");
        let len = i64::from_le_bytes(len_bytes.try_into().expect("8 bytes"));
        assert!(
            (0..1_000_000).contains(&len),
            "invalid length-prefixed Text header at {ptr:#x}: len={len}"
        );
        mem.read(ptr + 8, usize::try_from(len).expect("len"))
            .expect("read text bytes")
            .to_vec()
    }

    fn read_ascii(mem: &OracleMemory, ptr: u64) -> Vec<u8> {
        let mut out = Vec::new();
        let mut off = 0u64;
        loop {
            let b = mem.read(ptr + off, 1).expect("read ascii byte")[0];
            if b == 0 {
                break;
            }
            out.push(b);
            off += 1;
            assert!(off < 1_000_000, "unterminated ASCII at {ptr:#x}");
        }
        out
    }

    fn write_text(&mut self, mem: &mut OracleMemory, bytes: &[u8]) -> u64 {
        let ptr = self.alloc(mem, 8 + bytes.len(), 8);
        let len = i64::try_from(bytes.len()).expect("len");
        mem.write(ptr, &len.to_le_bytes()).expect("write len");
        if !bytes.is_empty() {
            mem.write(ptr + 8, bytes).expect("write bytes");
        }
        ptr
    }
}

impl RuntimeHost for StructuralTestHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        let args = &args[1..]; // skip arena handle
        match import.name.as_str() {
            radix_abi::SYMBOL_ARENA_ALLOC => {
                let (Scalar::I64(sz), Scalar::I64(al)) = (args[0], args[1]) else {
                    panic!("bad arena_alloc args");
                };
                let ptr = self.alloc(
                    mem,
                    usize::try_from(sz).unwrap(),
                    usize::try_from(al).unwrap(),
                );
                Ok(Some(Scalar::Ptr(ptr)))
            }
            radix_abi::SYMBOL_ARRAY_NEW => {
                let h = self.next_arr;
                self.next_arr += 16;
                self.arrays.insert(h, Vec::new());
                Ok(Some(Scalar::Ptr(h)))
            }
            radix_abi::SYMBOL_ARRAY_PUSH => {
                let (Scalar::Ptr(h), Scalar::I64(v)) = (args[0], args[1]) else {
                    panic!("bad array_push args");
                };
                self.arrays.get_mut(&h).expect("array").push(v);
                Ok(Some(Scalar::Ptr(h)))
            }
            radix_abi::SYMBOL_ARRAY_LENGTH => {
                let Scalar::Ptr(h) = args[0] else {
                    panic!("bad array_length arg");
                };
                let len = i64::try_from(self.arrays.get(&h).expect("array").len()).unwrap();
                Ok(Some(Scalar::I64(len)))
            }
            radix_abi::SYMBOL_ARRAY_GET => {
                let (Scalar::Ptr(h), Scalar::I64(idx)) = (args[0], args[1]) else {
                    panic!("bad array_get args");
                };
                let v = self.arrays.get(&h).expect("array")[usize::try_from(idx).unwrap()];
                Ok(Some(Scalar::I64(v)))
            }
            radix_abi::SYMBOL_ARRAY_EQ => {
                self.array_eq_calls += 1;
                let (Scalar::Ptr(lh), Scalar::Ptr(rh)) = (args[0], args[1]) else {
                    panic!("bad array_eq args");
                };
                let eq = self.arrays.get(&lh).expect("l") == self.arrays.get(&rh).expect("r");
                Ok(Some(Scalar::I8(i8::from(eq))))
            }
            radix_abi::SYMBOL_TEXT_EQ => {
                self.text_eq_calls += 1;
                let (Scalar::Ptr(lp), Scalar::Ptr(rp)) = (args[0], args[1]) else {
                    panic!("bad text_eq args");
                };
                let eq = Self::read_text(mem, lp) == Self::read_text(mem, rp);
                Ok(Some(Scalar::I8(i8::from(eq))))
            }
            radix_abi::SYMBOL_ASCII_EQ => {
                self.ascii_eq_calls += 1;
                let (Scalar::Ptr(lp), Scalar::Ptr(rp)) = (args[0], args[1]) else {
                    panic!("bad ascii_eq args");
                };
                let eq = Self::read_ascii(mem, lp) == Self::read_ascii(mem, rp);
                Ok(Some(Scalar::I8(i8::from(eq))))
            }
            radix_abi::SYMBOL_TEXT_FROM_ASCII => {
                self.text_from_ascii_calls += 1;
                let Scalar::Ptr(ap) = args[0] else {
                    panic!("bad text_from_ascii arg");
                };
                let bytes = Self::read_ascii(mem, ap);
                let ptr = self.write_text(mem, &bytes);
                Ok(Some(Scalar::Ptr(ptr)))
            }
            other => panic!("unexpected import in StructuralTestHost: {other}"),
        }
    }
}

fn lower_and_decode(validated: &ValidatedMir<'_>) -> Program {
    let lir = lower_program(validated).expect("lower succeeds");
    let encoded = sexp::encode(&lir).to_string_pretty();
    let decoded = sexp::decode(&encoded).expect("decode succeeds");
    validate(&decoded).expect("decoded LIR validates");
    decoded
}

fn run_decoded(decoded: &Program, host: &mut StructuralTestHost) -> Scalar {
    let checked = validate(decoded).expect("validate");
    match run(&checked, FuncId(0), &[Scalar::Ptr(0)], host).expect("oracle run") {
        Outcome::Returned(mut vals) => {
            assert_eq!(vals.len(), 1, "expected single return value");
            vals.pop().unwrap()
        }
        other => panic!("unexpected oracle outcome: {other:?}"),
    }
}

fn run_eq_pair(
    program: MirProgram,
    types: &TypeTable,
    interner: &Interner,
    expected: bool,
) -> (Program, StructuralTestHost) {
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(interner);
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    let decoded = lower_and_decode(&validated);
    let mut host = StructuralTestHost::new();
    let got = run_decoded(&decoded, &mut host);
    assert_eq!(
        got,
        Scalar::I8(i8::from(expected)),
        "structural eq mismatch"
    );
    (decoded, host)
}

#[test]
fn record_and_nan_structural_eq_and_ne() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let a = interner.intern("a");
    let b = interner.intern("b");
    let i64_t = i64_ty(&mut types);
    let f64_t = f64_ty(&mut types);
    let bool_t = bool_ty(&mut types);
    let rec_t = record_ty(
        &mut types,
        vec![(a, i64_t.semantic_id()), (b, f64_t.semantic_id())],
    );

    let make_prog = |op: MirBinOp, av1: i64, bv1: f64, av2: i64, bv2: f64| {
        let stmts = vec![
            construct(
                place(0),
                MirAggregate {
                    kind: MirAggregateKind::Record,
                    ty: rec_t,
                    fields: MirAggregateFields::Named(vec![
                        MirNamedOperand {
                            name: a,
                            value: MirOperand::Constant(MirConstant::Int(av1)),
                        },
                        MirNamedOperand {
                            name: b,
                            value: MirOperand::Constant(MirConstant::Float(bv1)),
                        },
                    ]),
                },
            ),
            construct(
                place(1),
                MirAggregate {
                    kind: MirAggregateKind::Record,
                    ty: rec_t,
                    fields: MirAggregateFields::Named(vec![
                        MirNamedOperand {
                            name: a,
                            value: MirOperand::Constant(MirConstant::Int(av2)),
                        },
                        MirNamedOperand {
                            name: b,
                            value: MirOperand::Constant(MirConstant::Float(bv2)),
                        },
                    ]),
                },
            ),
            assign(
                place(2),
                val_bin(
                    0,
                    op,
                    MirOperand::Place(place(0)),
                    MirOperand::Place(place(1)),
                    bool_t,
                ),
            ),
        ];
        MirProgram {
            functions: vec![make_fn(
                0,
                vec![local(0, rec_t), local(1, rec_t), local(2, bool_t)],
                bool_t,
                vec![block(0, stmts, ret(2))],
            )],
        }
    };

    run_eq_pair(
        make_prog(MirBinOp::Eq, 7, 1.5, 7, 1.5),
        &types,
        &interner,
        true,
    );
    run_eq_pair(
        make_prog(MirBinOp::NotEq, 7, 1.5, 7, 1.5),
        &types,
        &interner,
        false,
    );
    run_eq_pair(
        make_prog(MirBinOp::Eq, 7, 1.5, 8, 1.5),
        &types,
        &interner,
        false,
    );
    run_eq_pair(
        make_prog(MirBinOp::NotEq, 7, 1.5, 8, 1.5),
        &types,
        &interner,
        true,
    );
    // NaN field must compare unequal to itself!
    run_eq_pair(
        make_prog(MirBinOp::Eq, 7, f64::NAN, 7, f64::NAN),
        &types,
        &interner,
        false,
    );
    run_eq_pair(
        make_prog(MirBinOp::NotEq, 7, f64::NAN, 7, f64::NAN),
        &types,
        &interner,
        true,
    );
}

#[test]
fn tuple_and_option_structural_eq() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_t = i64_ty(&mut types);
    let bool_t = bool_ty(&mut types);
    let opt_i64_t = opt_ty(&mut types, i64_t);
    let tup_t = MirType::semantic(
        types.intern(Type::Tuple(vec![i64_t.semantic_id(), bool_t.semantic_id()])),
    );

    let make_tup = |op: MirBinOp, x1: i64, y1: bool, x2: i64, y2: bool| {
        let stmts = vec![
            construct(
                place(0),
                MirAggregate {
                    kind: MirAggregateKind::Tuple,
                    ty: tup_t,
                    fields: MirAggregateFields::Ordered(vec![
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(x1))),
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Bool(y1))),
                    ]),
                },
            ),
            construct(
                place(1),
                MirAggregate {
                    kind: MirAggregateKind::Tuple,
                    ty: tup_t,
                    fields: MirAggregateFields::Ordered(vec![
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(x2))),
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Bool(y2))),
                    ]),
                },
            ),
            assign(
                place(2),
                val_bin(
                    0,
                    op,
                    MirOperand::Place(place(0)),
                    MirOperand::Place(place(1)),
                    bool_t,
                ),
            ),
        ];
        MirProgram {
            functions: vec![make_fn(
                0,
                vec![local(0, tup_t), local(1, tup_t), local(2, bool_t)],
                bool_t,
                vec![block(0, stmts, ret(2))],
            )],
        }
    };
    run_eq_pair(
        make_tup(MirBinOp::Eq, 3, true, 3, true),
        &types,
        &interner,
        true,
    );
    run_eq_pair(
        make_tup(MirBinOp::Eq, 3, true, 3, false),
        &types,
        &interner,
        false,
    );
    run_eq_pair(
        make_tup(MirBinOp::NotEq, 3, true, 3, false),
        &types,
        &interner,
        true,
    );

    let make_opt = |op: MirBinOp, l: Option<i64>, r: Option<i64>, vs_nil: bool| {
        let mut stmts = vec![match l {
            Some(v) => assign(
                place(0),
                val_opt(
                    0,
                    MirOptionOp::Some(MirOperand::Constant(MirConstant::Int(v))),
                    opt_i64_t,
                ),
            ),
            None => assign(place(0), val_const(0, MirConstant::Nil, opt_i64_t)),
        }];
        let rhs_op = if vs_nil {
            MirOperand::Constant(MirConstant::Nil)
        } else {
            stmts.push(match r {
                Some(v) => assign(
                    place(1),
                    val_opt(
                        1,
                        MirOptionOp::Some(MirOperand::Constant(MirConstant::Int(v))),
                        opt_i64_t,
                    ),
                ),
                None => assign(place(1), val_const(1, MirConstant::Nil, opt_i64_t)),
            });
            MirOperand::Place(place(1))
        };
        stmts.push(assign(
            place(2),
            val_bin(2, op, MirOperand::Place(place(0)), rhs_op, bool_t),
        ));
        MirProgram {
            functions: vec![make_fn(
                0,
                vec![local(0, opt_i64_t), local(1, opt_i64_t), local(2, bool_t)],
                bool_t,
                vec![block(0, stmts, ret(2))],
            )],
        }
    };
    run_eq_pair(
        make_opt(MirBinOp::Eq, Some(9), Some(9), false),
        &types,
        &interner,
        true,
    );
    run_eq_pair(
        make_opt(MirBinOp::Eq, Some(9), Some(10), false),
        &types,
        &interner,
        false,
    );
    run_eq_pair(
        make_opt(MirBinOp::Eq, Some(9), None, false),
        &types,
        &interner,
        false,
    );
    run_eq_pair(
        make_opt(MirBinOp::NotEq, Some(9), None, false),
        &types,
        &interner,
        true,
    );
    run_eq_pair(
        make_opt(MirBinOp::Eq, None, None, false),
        &types,
        &interner,
        true,
    );
    run_eq_pair(
        make_opt(MirBinOp::Eq, None, None, true),
        &types,
        &interner,
        true,
    );
    run_eq_pair(
        make_opt(MirBinOp::Eq, Some(9), None, true),
        &types,
        &interner,
        false,
    );
}

#[test]
fn payload_enum_and_union_structural_eq() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let i64_t = i64_ty(&mut types);
    let bool_t = bool_ty(&mut types);
    let payload_name = interner.intern("v");
    let e_def = DefId(10);
    let va_def = DefId(11);
    let vb_def = DefId(12);
    let e_ty = MirType::semantic(types.intern(Type::Enum(e_def)));

    let run_enum = |v1: (DefId, MirConstant), v2: (DefId, MirConstant), expected: bool| {
        let stmts = vec![
            construct(
                place(0),
                MirAggregate {
                    kind: MirAggregateKind::EnumVariant(v1.0),
                    ty: e_ty,
                    fields: MirAggregateFields::Named(vec![MirNamedOperand {
                        name: payload_name,
                        value: MirOperand::Constant(v1.1),
                    }]),
                },
            ),
            construct(
                place(1),
                MirAggregate {
                    kind: MirAggregateKind::EnumVariant(v2.0),
                    ty: e_ty,
                    fields: MirAggregateFields::Named(vec![MirNamedOperand {
                        name: payload_name,
                        value: MirOperand::Constant(v2.1),
                    }]),
                },
            ),
            assign(
                place(2),
                val_bin(
                    0,
                    MirBinOp::Eq,
                    MirOperand::Place(place(0)),
                    MirOperand::Place(place(1)),
                    bool_t,
                ),
            ),
        ];
        let prog = MirProgram {
            functions: vec![make_fn(
                0,
                vec![local(0, e_ty), local(1, e_ty), local(2, bool_t)],
                bool_t,
                vec![block(0, stmts, ret(2))],
            )],
        };
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx.enum_variants.insert(e_def, vec![va_def, vb_def]);
        ctx.variant_parents.insert(va_def, e_def);
        ctx.variant_parents.insert(vb_def, e_def);
        ctx.variant_field_order.insert(va_def, vec![payload_name]);
        ctx.variant_field_order.insert(vb_def, vec![payload_name]);
        ctx.variant_fields
            .insert(va_def, [(payload_name, i64_t)].into_iter().collect());
        ctx.variant_fields
            .insert(vb_def, [(payload_name, bool_t)].into_iter().collect());
        let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
        let decoded = lower_and_decode(&validated);
        let mut host = StructuralTestHost::new();
        assert_eq!(
            run_decoded(&decoded, &mut host),
            Scalar::I8(i8::from(expected))
        );
    };
    run_enum(
        (va_def, MirConstant::Int(5)),
        (va_def, MirConstant::Int(5)),
        true,
    );
    run_enum(
        (va_def, MirConstant::Int(5)),
        (va_def, MirConstant::Int(6)),
        false,
    );
    run_enum(
        (va_def, MirConstant::Int(1)),
        (vb_def, MirConstant::Bool(true)),
        false,
    );

    // Union(i64 | bool)
    let u_ty = MirType::semantic(
        types.intern(Type::Union(vec![i64_t.semantic_id(), bool_t.semantic_id()])),
    );
    let make_union = |c1: MirConstant, c2: MirConstant| {
        let stmts = vec![
            assign(place(0), val_const(0, c1, u_ty)),
            assign(place(1), val_const(1, c2, u_ty)),
            assign(
                place(2),
                val_bin(
                    2,
                    MirBinOp::Eq,
                    MirOperand::Place(place(0)),
                    MirOperand::Place(place(1)),
                    bool_t,
                ),
            ),
        ];
        MirProgram {
            functions: vec![make_fn(
                0,
                vec![local(0, u_ty), local(1, u_ty), local(2, bool_t)],
                bool_t,
                vec![block(0, stmts, ret(2))],
            )],
        }
    };
    run_eq_pair(
        make_union(MirConstant::Int(42), MirConstant::Int(42)),
        &types,
        &interner,
        true,
    );
    run_eq_pair(
        make_union(MirConstant::Int(42), MirConstant::Int(99)),
        &types,
        &interner,
        false,
    );
    run_eq_pair(
        make_union(MirConstant::Int(1), MirConstant::Bool(true)),
        &types,
        &interner,
        false,
    );
}

#[test]
fn bounded_array_and_runtime_array_record_and_f32_structural_eq() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let i64_t = i64_ty(&mut types);
    let f32_t = f32_ty(&mut types);
    let bool_t = bool_ty(&mut types);
    let cap4 = types.intern_index(IndexExpr::Literal(4));
    let b_arr_t = MirType::semantic(types.intern(Type::BoundedArray {
        element: i64_t.semantic_id(),
        capacity: cap4,
    }));

    let make_bounded = |xs: Vec<i64>, ys: Vec<i64>| {
        let stmts = vec![
            construct(
                place(0),
                MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: b_arr_t,
                    fields: MirAggregateFields::Ordered(
                        xs.into_iter()
                            .map(|x| {
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(x)))
                            })
                            .collect(),
                    ),
                },
            ),
            construct(
                place(1),
                MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: b_arr_t,
                    fields: MirAggregateFields::Ordered(
                        ys.into_iter()
                            .map(|y| {
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(y)))
                            })
                            .collect(),
                    ),
                },
            ),
            assign(
                place(2),
                val_bin(
                    0,
                    MirBinOp::Eq,
                    MirOperand::Place(place(0)),
                    MirOperand::Place(place(1)),
                    bool_t,
                ),
            ),
        ];
        MirProgram {
            functions: vec![make_fn(
                0,
                vec![local(0, b_arr_t), local(1, b_arr_t), local(2, bool_t)],
                bool_t,
                vec![block(0, stmts, ret(2))],
            )],
        }
    };
    run_eq_pair(
        make_bounded(vec![1, 2, 3], vec![1, 2, 3]),
        &types,
        &interner,
        true,
    );
    run_eq_pair(
        make_bounded(vec![1, 2], vec![1, 2, 3]),
        &types,
        &interner,
        false,
    );
    run_eq_pair(
        make_bounded(vec![1, 9, 3], vec![1, 2, 3]),
        &types,
        &interner,
        false,
    );

    // RuntimeArray<Record> must compare elementwise structurally and NOT call array_eq.
    let k = interner.intern("k");
    let rec_t = record_ty(&mut types, vec![(k, i64_t.semantic_id())]);
    let arr_rec_t = MirType::semantic(types.intern(Type::Array(rec_t.semantic_id())));
    let make_arr_rec = |xs: Vec<i64>, ys: Vec<i64>| {
        let mut stmts = Vec::new();
        let mut next_local = 0u32;
        let mut locals = Vec::new();
        let mut mk_list = |vals: Vec<i64>| {
            let mut items = Vec::new();
            for v in vals {
                let lid = next_local;
                next_local += 1;
                locals.push(local(lid, rec_t));
                stmts.push(construct(
                    place(lid),
                    MirAggregate {
                        kind: MirAggregateKind::Record,
                        ty: rec_t,
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: k,
                            value: MirOperand::Constant(MirConstant::Int(v)),
                        }]),
                    },
                ));
                items.push(MirAggregateItem::Operand(MirOperand::Place(place(lid))));
            }
            let arr_id = next_local;
            next_local += 1;
            locals.push(local(arr_id, arr_rec_t));
            stmts.push(construct(
                place(arr_id),
                MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: arr_rec_t,
                    fields: MirAggregateFields::Ordered(items),
                },
            ));
            arr_id
        };
        let l = mk_list(xs);
        let r = mk_list(ys);
        let out = next_local;
        locals.push(local(out, bool_t));
        stmts.push(assign(
            place(out),
            val_bin(
                0,
                MirBinOp::Eq,
                MirOperand::Place(place(l)),
                MirOperand::Place(place(r)),
                bool_t,
            ),
        ));
        MirProgram {
            functions: vec![make_fn(0, locals, bool_t, vec![block(0, stmts, ret(out))])],
        }
    };
    let (decoded, host) = run_eq_pair(
        make_arr_rec(vec![10, 20], vec![10, 20]),
        &types,
        &interner,
        true,
    );
    assert_eq!(host.array_eq_calls, 0);
    assert!(
        !decoded
            .imports
            .iter()
            .any(|i| i.name == radix_abi::SYMBOL_ARRAY_EQ),
        "RuntimeArray<Record> must not import array_eq"
    );
    run_eq_pair(
        make_arr_rec(vec![10, 21], vec![10, 20]),
        &types,
        &interner,
        false,
    );
    run_eq_pair(
        make_arr_rec(vec![10], vec![10, 20]),
        &types,
        &interner,
        false,
    );

    // RuntimeArray<f32> with NaN must compare unequal and NOT import array_eq.
    let arr_f32_t = MirType::semantic(types.intern(Type::Array(f32_t.semantic_id())));
    let stmts = vec![
        assign(place(3), val_const(0, MirConstant::Float(f64::NAN), f32_t)),
        construct(
            place(0),
            MirAggregate {
                kind: MirAggregateKind::Array,
                ty: arr_f32_t,
                fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                    MirOperand::Place(place(3)),
                )]),
            },
        ),
        construct(
            place(1),
            MirAggregate {
                kind: MirAggregateKind::Array,
                ty: arr_f32_t,
                fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                    MirOperand::Place(place(3)),
                )]),
            },
        ),
        assign(
            place(2),
            val_bin(
                1,
                MirBinOp::Eq,
                MirOperand::Place(place(0)),
                MirOperand::Place(place(1)),
                bool_t,
            ),
        ),
    ];
    let (decoded, host) = run_eq_pair(
        MirProgram {
            functions: vec![make_fn(
                0,
                vec![
                    local(0, arr_f32_t),
                    local(1, arr_f32_t),
                    local(2, bool_t),
                    local(3, f32_t),
                ],
                bool_t,
                vec![block(0, stmts, ret(2))],
            )],
        },
        &types,
        &interner,
        false,
    );
    assert_eq!(host.array_eq_calls, 0);
    assert!(
        !decoded
            .imports
            .iter()
            .any(|i| i.name == radix_abi::SYMBOL_ARRAY_EQ)
    );
}

#[test]
fn record_with_text_and_ascii_fields_uses_exact_helpers() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let a = interner.intern("a");
    let t = interner.intern("t");
    let text_t = text_ty(&mut types);
    let ascii_t = ascii_ty(&mut types);
    let bool_t = bool_ty(&mut types);
    let rec_t = record_ty(
        &mut types,
        vec![(a, ascii_t.semantic_id()), (t, text_t.semantic_id())],
    );
    let s_hi = interner.intern("hi");
    let s_bye = interner.intern("bye");

    let make = |a1: Symbol, t1: Symbol, a2: Symbol, t2: Symbol| {
        let stmts = vec![
            construct(
                place(0),
                MirAggregate {
                    kind: MirAggregateKind::Record,
                    ty: rec_t,
                    fields: MirAggregateFields::Named(vec![
                        MirNamedOperand {
                            name: a,
                            value: MirOperand::Constant(MirConstant::Ascii(a1)),
                        },
                        MirNamedOperand {
                            name: t,
                            value: MirOperand::Constant(MirConstant::String(t1)),
                        },
                    ]),
                },
            ),
            construct(
                place(1),
                MirAggregate {
                    kind: MirAggregateKind::Record,
                    ty: rec_t,
                    fields: MirAggregateFields::Named(vec![
                        MirNamedOperand {
                            name: a,
                            value: MirOperand::Constant(MirConstant::Ascii(a2)),
                        },
                        MirNamedOperand {
                            name: t,
                            value: MirOperand::Constant(MirConstant::String(t2)),
                        },
                    ]),
                },
            ),
            assign(
                place(2),
                val_bin(
                    0,
                    MirBinOp::Eq,
                    MirOperand::Place(place(0)),
                    MirOperand::Place(place(1)),
                    bool_t,
                ),
            ),
        ];
        MirProgram {
            functions: vec![make_fn(
                0,
                vec![local(0, rec_t), local(1, rec_t), local(2, bool_t)],
                bool_t,
                vec![block(0, stmts, ret(2))],
            )],
        }
    };
    let (_, host) = run_eq_pair(make(s_hi, s_hi, s_hi, s_hi), &types, &interner, true);
    assert_eq!(host.ascii_eq_calls, 1);
    assert_eq!(host.text_eq_calls, 1);
    assert_eq!(host.text_from_ascii_calls, 0);
    run_eq_pair(make(s_hi, s_hi, s_hi, s_bye), &types, &interner, false);
    run_eq_pair(make(s_hi, s_hi, s_bye, s_hi), &types, &interner, false);
}

#[test]
fn switch_on_text_ascii_and_mixed_ascii_vs_string_cases() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let i64_t = i64_ty(&mut types);
    let text_t = text_ty(&mut types);
    let ascii_t = ascii_ty(&mut types);
    let alpha = interner.intern("alpha");
    let beta = interner.intern("beta");
    let gamma = interner.intern("gamma");

    let run_switch =
        |scrut_ty: MirType, scrut_c: MirConstant, case1: MirConstant, case2: MirConstant| {
            let blocks = vec![
                block(
                    0,
                    vec![assign(place(0), val_const(0, scrut_c, scrut_ty))],
                    MirTerminator {
                        kind: MirTerminatorKind::Switch {
                            value: MirOperand::Place(place(0)),
                            cases: vec![
                                MirSwitchCase {
                                    value: case1,
                                    target: MirBlockId(1),
                                },
                                MirSwitchCase {
                                    value: case2,
                                    target: MirBlockId(2),
                                },
                            ],
                            default: MirBlockId(3),
                        },
                        span: span(),
                    },
                ),
                block(
                    1,
                    vec![assign(place(1), val_const(1, MirConstant::Int(11), i64_t))],
                    ret(1),
                ),
                block(
                    2,
                    vec![assign(place(1), val_const(2, MirConstant::Int(22), i64_t))],
                    ret(1),
                ),
                block(
                    3,
                    vec![assign(place(1), val_const(3, MirConstant::Int(99), i64_t))],
                    ret(1),
                ),
            ];
            let prog = MirProgram {
                functions: vec![make_fn(
                    0,
                    vec![local(0, scrut_ty), local(1, i64_t)],
                    i64_t,
                    blocks,
                )],
            };
            let mut ctx = MirValidationContext::new(&types);
            ctx.interner = MirInterner::Borrowed(&interner);
            let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
            let decoded = lower_and_decode(&validated);
            let mut host = StructuralTestHost::new();
            let val = run_decoded(&decoded, &mut host);
            (val, host)
        };

    // Handle(Text) with String cases
    let (v, h) = run_switch(
        text_t,
        MirConstant::String(alpha),
        MirConstant::String(alpha),
        MirConstant::String(beta),
    );
    assert_eq!(v, Scalar::I64(11));
    assert_eq!(h.text_eq_calls, 1);
    assert_eq!(h.text_from_ascii_calls, 0);

    let (v, _) = run_switch(
        text_t,
        MirConstant::String(beta),
        MirConstant::String(alpha),
        MirConstant::String(beta),
    );
    assert_eq!(v, Scalar::I64(22));

    let (v, _) = run_switch(
        text_t,
        MirConstant::String(gamma),
        MirConstant::String(alpha),
        MirConstant::String(beta),
    );
    assert_eq!(v, Scalar::I64(99));

    // Handle(Ascii) with Ascii cases (uses ascii_eq, zero text_from_ascii)
    let (v, h) = run_switch(
        ascii_t,
        MirConstant::Ascii(beta),
        MirConstant::Ascii(alpha),
        MirConstant::Ascii(beta),
    );
    assert_eq!(v, Scalar::I64(22));
    assert_eq!(h.ascii_eq_calls, 2);
    assert_eq!(h.text_from_ascii_calls, 0);

    // Mixed: Handle(Ascii) scrutinee with String (Text) cases -> converts ONCE before chain!
    let (v, h) = run_switch(
        ascii_t,
        MirConstant::Ascii(gamma),
        MirConstant::String(alpha),
        MirConstant::String(beta),
    );
    assert_eq!(v, Scalar::I64(99));
    assert_eq!(
        h.text_from_ascii_calls, 1,
        "must convert ascii scrutinee exactly once"
    );
    assert_eq!(h.text_eq_calls, 2);

    let (v, h) = run_switch(
        ascii_t,
        MirConstant::Ascii(beta),
        MirConstant::String(alpha),
        MirConstant::String(beta),
    );
    assert_eq!(v, Scalar::I64(22));
    assert_eq!(h.text_from_ascii_calls, 1);
    assert_eq!(h.text_eq_calls, 2);
}

#[test]
fn cross_policy_and_cross_carrier_option_write() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let bool_t = bool_ty(&mut types);
    let sat_u8 = sat_u8_ty(&mut types);
    let trap_u8 = u8_ty(&mut types);
    let opt_sat = opt_ty(&mut types, sat_u8);
    let opt_trap = opt_ty(&mut types, trap_u8);

    // Option<Saturating(u8)> -> Option<Trapping(u8)>
    let run_opt_policy = |val: Option<i64>| {
        let mut stmts = match val {
            Some(n) => vec![
                assign(place(3), val_const(0, MirConstant::Int(n), sat_u8)),
                assign(
                    place(0),
                    val_opt(1, MirOptionOp::Some(MirOperand::Place(place(3))), opt_sat),
                ),
            ],
            None => vec![assign(place(0), val_const(0, MirConstant::Nil, opt_sat))],
        };
        stmts.push(assign(
            place(1),
            val_op(2, MirOperand::Place(place(0)), opt_trap),
        ));
        let prog = if val.is_some() {
            stmts.push(assign(
                place(2),
                val_opt(
                    3,
                    MirOptionOp::Unwrap {
                        value: MirOperand::Place(place(1)),
                        mode: MirOptionUnwrapMode::Assert,
                    },
                    trap_u8,
                ),
            ));
            MirProgram {
                functions: vec![make_fn(
                    0,
                    vec![
                        local(0, opt_sat),
                        local(1, opt_trap),
                        local(2, trap_u8),
                        local(3, sat_u8),
                    ],
                    trap_u8,
                    vec![block(0, stmts, ret(2))],
                )],
            }
        } else {
            stmts.push(assign(
                place(2),
                val_opt(3, MirOptionOp::IsNil(MirOperand::Place(place(1))), bool_t),
            ));
            MirProgram {
                functions: vec![make_fn(
                    0,
                    vec![local(0, opt_sat), local(1, opt_trap), local(2, bool_t)],
                    bool_t,
                    vec![block(0, stmts, ret(2))],
                )],
            }
        };
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
        let decoded = lower_and_decode(&validated);
        let mut host = StructuralTestHost::new();
        run_decoded(&decoded, &mut host)
    };
    assert_eq!(run_opt_policy(Some(42)), Scalar::I8(42));
    assert_eq!(run_opt_policy(None), Scalar::I8(1));

    // Option<Ascii> -> Option<Text>: Some calls text_from_ascii; None does NOT.
    let ascii_t = ascii_ty(&mut types);
    let text_t = text_ty(&mut types);
    let opt_ascii = opt_ty(&mut types, ascii_t);
    let opt_text = opt_ty(&mut types, text_t);
    let hi = interner.intern("hi");

    let run_opt_ascii = |present: bool| {
        let mut stmts = if present {
            vec![
                assign(place(3), val_const(0, MirConstant::Ascii(hi), ascii_t)),
                assign(
                    place(0),
                    val_opt(1, MirOptionOp::Some(MirOperand::Place(place(3))), opt_ascii),
                ),
            ]
        } else {
            vec![assign(place(0), val_const(0, MirConstant::Nil, opt_ascii))]
        };
        stmts.push(assign(
            place(1),
            val_op(2, MirOperand::Place(place(0)), opt_text),
        ));
        if present {
            stmts.push(assign(
                place(2),
                val_bin(
                    3,
                    MirBinOp::Eq,
                    MirOperand::Place(place(1)),
                    MirOperand::Constant(MirConstant::String(hi)),
                    bool_t,
                ),
            ));
        } else {
            stmts.push(assign(
                place(2),
                val_opt(3, MirOptionOp::IsNil(MirOperand::Place(place(1))), bool_t),
            ));
        }
        let locals = if present {
            vec![
                local(0, opt_ascii),
                local(1, opt_text),
                local(2, bool_t),
                local(3, ascii_t),
            ]
        } else {
            vec![local(0, opt_ascii), local(1, opt_text), local(2, bool_t)]
        };
        let prog = MirProgram {
            functions: vec![make_fn(0, locals, bool_t, vec![block(0, stmts, ret(2))])],
        };
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
        let decoded = lower_and_decode(&validated);
        let mut host = StructuralTestHost::new();
        let val = run_decoded(&decoded, &mut host);
        (val, host)
    };
    let (v, h) = run_opt_ascii(true);
    assert_eq!(v, Scalar::I8(1));
    assert_eq!(
        h.text_from_ascii_calls, 1,
        "Some(Ascii)->Option<Text> must convert via text_from_ascii"
    );
    assert_eq!(h.text_eq_calls, 1);

    let (v, h) = run_opt_ascii(false);
    assert_eq!(v, Scalar::I8(1));
    assert_eq!(
        h.text_from_ascii_calls, 0,
        "None must NOT call text_from_ascii"
    );
}

#[test]
fn nested_generic_applied_boxed_struct_eq_in_record_and_runtime_array() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_t = interner.intern("T");
    let sym_val = interner.intern("val");
    let sym_next = interner.intern("next");
    let sym_item = interner.intern("item");

    let i64_t = i64_ty(&mut types);
    let bool_t = bool_ty(&mut types);
    let t_param = MirType::semantic(types.intern(Type::Param(sym_t)));

    let node_def = DefId(910);
    let node_base = types.intern(Type::Struct(node_def));
    let node_self_generic = types.intern(Type::Applied(
        node_base,
        vec![AppliedArg::Type(t_param.semantic_id())],
    ));
    let opt_node_self = MirType::semantic(types.intern(Type::Option(node_self_generic)));

    let node_i64 = MirType::semantic(types.intern(Type::Applied(
        node_base,
        vec![AppliedArg::Type(i64_t.semantic_id())],
    )));
    let opt_node_i64 = opt_ty(&mut types, node_i64);
    let rec_t = record_ty(&mut types, vec![(sym_item, node_i64.semantic_id())]);
    let arr_t = MirType::semantic(types.intern(Type::Array(node_i64.semantic_id())));

    let run_case = |in_array: bool, l_vals: (i64, Option<i64>), r_vals: (i64, Option<i64>)| {
        let mut stmts = Vec::new();
        let mut locals = Vec::new();
        let mut next_l = 0u32;
        let mut next_v = 0u32;

        let mut build_node = |head: i64, tail: Option<i64>| -> MirLocalId {
            let opt_id = next_l;
            next_l += 1;
            locals.push(local(opt_id, opt_node_i64));
            if let Some(t) = tail {
                let tail_id = next_l;
                next_l += 1;
                locals.push(local(tail_id, node_i64));
                let nil_id = next_l;
                next_l += 1;
                locals.push(local(nil_id, opt_node_i64));
                stmts.push(assign(
                    place(nil_id),
                    val_const(next_v, MirConstant::Nil, opt_node_i64),
                ));
                next_v += 1;
                stmts.push(construct(
                    place(tail_id),
                    MirAggregate {
                        kind: MirAggregateKind::Struct(node_def),
                        ty: node_i64,
                        fields: MirAggregateFields::Named(vec![
                            MirNamedOperand {
                                name: sym_val,
                                value: MirOperand::Constant(MirConstant::Int(t)),
                            },
                            MirNamedOperand {
                                name: sym_next,
                                value: MirOperand::Place(place(nil_id)),
                            },
                        ]),
                    },
                ));
                stmts.push(assign(
                    place(opt_id),
                    val_opt(
                        next_v,
                        MirOptionOp::Some(MirOperand::Place(place(tail_id))),
                        opt_node_i64,
                    ),
                ));
                next_v += 1;
            } else {
                stmts.push(assign(
                    place(opt_id),
                    val_const(next_v, MirConstant::Nil, opt_node_i64),
                ));
                next_v += 1;
            }
            let head_id = next_l;
            next_l += 1;
            locals.push(local(head_id, node_i64));
            stmts.push(construct(
                place(head_id),
                MirAggregate {
                    kind: MirAggregateKind::Struct(node_def),
                    ty: node_i64,
                    fields: MirAggregateFields::Named(vec![
                        MirNamedOperand {
                            name: sym_val,
                            value: MirOperand::Constant(MirConstant::Int(head)),
                        },
                        MirNamedOperand {
                            name: sym_next,
                            value: MirOperand::Place(place(opt_id)),
                        },
                    ]),
                },
            ));
            MirLocalId(head_id)
        };

        let ln = build_node(l_vals.0, l_vals.1);
        let rn = build_node(r_vals.0, r_vals.1);
        let (outer_l, outer_r) = if in_array {
            // Project through a Record field so the element operand is already
            // `Handle(BoxedStruct(node_def))` when constructing `RuntimeArray<Node<i64>>`.
            let lr = next_l;
            next_l += 1;
            locals.push(local(lr, rec_t));
            stmts.push(construct(
                place(lr),
                MirAggregate {
                    kind: MirAggregateKind::Record,
                    ty: rec_t,
                    fields: MirAggregateFields::Named(vec![MirNamedOperand {
                        name: sym_item,
                        value: MirOperand::Place(MirPlace::local(ln)),
                    }]),
                },
            ));
            let rr = next_l;
            next_l += 1;
            locals.push(local(rr, rec_t));
            stmts.push(construct(
                place(rr),
                MirAggregate {
                    kind: MirAggregateKind::Record,
                    ty: rec_t,
                    fields: MirAggregateFields::Named(vec![MirNamedOperand {
                        name: sym_item,
                        value: MirOperand::Place(MirPlace::local(rn)),
                    }]),
                },
            ));
            let l_item = MirPlace {
                base: radix_mir::MirPlaceBase::Local(MirLocalId(lr)),
                projections: vec![radix_mir::MirProjection::Field(sym_item)],
            };
            let r_item = MirPlace {
                base: radix_mir::MirPlaceBase::Local(MirLocalId(rr)),
                projections: vec![radix_mir::MirProjection::Field(sym_item)],
            };
            let la = next_l;
            next_l += 1;
            locals.push(local(la, arr_t));
            stmts.push(construct(
                place(la),
                MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: arr_t,
                    fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                        MirOperand::Place(l_item),
                    )]),
                },
            ));
            let ra = next_l;
            next_l += 1;
            locals.push(local(ra, arr_t));
            stmts.push(construct(
                place(ra),
                MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: arr_t,
                    fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                        MirOperand::Place(r_item),
                    )]),
                },
            ));
            (la, ra)
        } else {
            let lr = next_l;
            next_l += 1;
            locals.push(local(lr, rec_t));
            stmts.push(construct(
                place(lr),
                MirAggregate {
                    kind: MirAggregateKind::Record,
                    ty: rec_t,
                    fields: MirAggregateFields::Named(vec![MirNamedOperand {
                        name: sym_item,
                        value: MirOperand::Place(MirPlace::local(ln)),
                    }]),
                },
            ));
            let rr = next_l;
            next_l += 1;
            locals.push(local(rr, rec_t));
            stmts.push(construct(
                place(rr),
                MirAggregate {
                    kind: MirAggregateKind::Record,
                    ty: rec_t,
                    fields: MirAggregateFields::Named(vec![MirNamedOperand {
                        name: sym_item,
                        value: MirOperand::Place(MirPlace::local(rn)),
                    }]),
                },
            ));
            (lr, rr)
        };

        let out = next_l;
        locals.push(local(out, bool_t));
        stmts.push(assign(
            place(out),
            val_bin(
                next_v,
                MirBinOp::Eq,
                MirOperand::Place(place(outer_l)),
                MirOperand::Place(place(outer_r)),
                bool_t,
            ),
        ));

        let prog = MirProgram {
            functions: vec![make_fn(0, locals, bool_t, vec![block(0, stmts, ret(out))])],
        };
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx.struct_type_params.insert(node_def, vec![sym_t]);
        ctx.struct_field_order
            .insert(node_def, vec![sym_val, sym_next]);
        ctx.struct_fields.insert(
            node_def,
            [(sym_val, t_param), (sym_next, opt_node_self)]
                .into_iter()
                .collect(),
        );
        let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
        let decoded = lower_and_decode(&validated);
        assert!(
            decoded
                .functions
                .iter()
                .any(|f| f.name.starts_with("__faber_struct_eq_")),
            "expected cached recursive helper for BoxedStruct(Node<i64>)"
        );
        let mut host = StructuralTestHost::new();
        run_decoded(&decoded, &mut host)
    };

    // Record { item: Node<i64> }
    assert_eq!(
        run_case(false, (10, Some(20)), (10, Some(20))),
        Scalar::I8(1)
    );
    assert_eq!(
        run_case(false, (10, Some(20)), (10, Some(99))),
        Scalar::I8(0)
    );
    assert_eq!(run_case(false, (10, Some(20)), (10, None)), Scalar::I8(0));

    // RuntimeArray<Node<i64>>
    assert_eq!(
        run_case(true, (10, Some(20)), (10, Some(20))),
        Scalar::I8(1)
    );
    assert_eq!(
        run_case(true, (10, Some(20)), (10, Some(99))),
        Scalar::I8(0)
    );
}

#[test]
fn b64_switch_preserves_full_u64_max_case_value() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let b64_ty = MirType::semantic(types.intern(Type::Bits(radix_types::BitsWidth::B64)));
    let i64_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Int)));
    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![radix_mir::MirParam {
                local: MirLocalId(0),
                name: None,
                ty: b64_ty,
                mode: radix_mir::MirParamMode::Owned,
                span: span(),
            }],
            locals: vec![local(0, b64_ty)],
            temps: vec![],
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Switch {
                            value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            cases: vec![
                                MirSwitchCase {
                                    value: MirConstant::Int(0xFF),
                                    target: MirBlockId(1),
                                },
                                MirSwitchCase {
                                    value: MirConstant::UInt(u64::MAX),
                                    target: MirBlockId(2),
                                },
                            ],
                            default: MirBlockId(3),
                        },
                        span: span(),
                    },
                    span: span(),
                },
                block(
                    1,
                    vec![],
                    MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                            MirConstant::Int(1),
                        ))),
                        span: span(),
                    },
                ),
                block(
                    2,
                    vec![],
                    MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                            MirConstant::Int(2),
                        ))),
                        span: span(),
                    },
                ),
                block(
                    3,
                    vec![],
                    MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                            MirConstant::Int(0),
                        ))),
                        span: span(),
                    },
                ),
            ],
            return_ty: i64_ty,
            error_ty: None,
            is_async: false,
            is_arena: false,
            shader_stage: None,
            is_generator: false,
            span: span(),
        }],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
    let decoded = lower_and_decode(&validated);
    let checked = validate(&decoded).expect("valid LIR");
    let mut host = StructuralTestHost::new();
    for (input, expected) in [(0xFFu64, 1i64), (0xFEu64, 0i64), (u64::MAX, 2i64)] {
        let out = run(
            &checked,
            radix_lir::FuncId(0),
            &[Scalar::Ptr(0), Scalar::I64(input.cast_signed())],
            &mut host,
        )
        .expect("run");
        assert_eq!(out, Outcome::Returned(vec![Scalar::I64(expected)]));
    }
}

#[test]
fn map_with_boxed_struct_values_uses_structural_eq_loop() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let str_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::String)));
    let i64_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Int)));
    let bool_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Bool)));
    let box_def = radix_hir::DefId(77);
    let sym_val = interner.intern("value");
    let box_ty = MirType::semantic(types.intern(Type::Struct(box_def)));
    let map_ty =
        MirType::semantic(types.intern(Type::Map(str_ty.semantic_id(), box_ty.semantic_id())));
    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![
                radix_mir::MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: map_ty,
                    mode: radix_mir::MirParamMode::Owned,
                    span: span(),
                },
                radix_mir::MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty: map_ty,
                    mode: radix_mir::MirParamMode::Owned,
                    span: span(),
                },
            ],
            locals: vec![local(0, map_ty), local(1, map_ty), local(2, bool_ty)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(2)),
                        value: MirValue {
                            id: MirValueId(0),
                            ty: bool_ty,
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Eq,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            },
                            span: span(),
                        },
                    },
                    span: span(),
                }],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(2),
                    )))),
                    span: span(),
                },
            )],
            return_ty: bool_ty,
            error_ty: None,
            is_async: false,
            is_arena: false,
            shader_stage: None,
            is_generator: false,
            span: span(),
        }],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.struct_field_order.insert(box_def, vec![sym_val]);
    ctx.struct_fields
        .insert(box_def, [(sym_val, i64_ty)].into_iter().collect());
    let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
    let decoded = lower_and_decode(&validated);
    validate(&decoded).expect("valid LIR");
    let names: Vec<&str> = decoded.imports.iter().map(|i| i.name.as_str()).collect();
    assert!(names.contains(&radix_abi::SYMBOL_MAP_LENGTH));
    assert!(names.contains(&radix_abi::SYMBOL_MAP_KEYS));
    assert!(names.contains(&radix_abi::SYMBOL_MAP_CONTAINS));
    assert!(names.contains(&radix_abi::SYMBOL_MAP_GET));
    assert!(!names.contains(&radix_abi::SYMBOL_MAP_EQ));
}
