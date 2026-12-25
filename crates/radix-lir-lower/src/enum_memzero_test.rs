//! Tests for skipping or narrowing `Op::MemZero` during physical `Enum` construction.

use super::enum_variant_gap_zero_stores;
use crate::layout::{AggregateLayoutKind, FieldLayout, PhysicalLayout, ValueRepr, VariantLayout};
use crate::*;
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_lir::semantics::Scalar;
use radix_lir::{
    Block as LirBlock, CallConv, Constant, FuncId, Function, Import, ImportId, Inst, Op, Sig,
    SlotId, SlotKind, StackSlot, Term, TrapKind, Ty, ValId,
};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirInterner, MirLocal, MirNamedOperand, MirParam, MirParamMode, MirPlace, MirProgram,
    MirStatement, MirTerminator, MirValidationContext,
};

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

fn place(id: u32) -> MirPlace {
    MirPlace::local(MirLocalId(id))
}

fn i32_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32))
}

fn i64_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64))
}

fn i8_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I8))
}

fn bool_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.primitive(Primitive::Bool))
}

fn text_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.primitive(Primitive::String))
}

fn register_variant(
    ctx: &mut MirValidationContext<'_>,
    enum_def: DefId,
    variant_def: DefId,
    fields: &[(Symbol, MirType)],
) {
    let order = fields.iter().map(|&(sym, _)| sym).collect();
    let map = fields.iter().copied().collect();
    ctx.variant_parents.insert(variant_def, enum_def);
    ctx.variant_fields.insert(variant_def, map);
    ctx.variant_field_order.insert(variant_def, order);
}

fn lower_enum_ctor_program(program: MirProgram, ctx: MirValidationContext<'_>) -> Program {
    let validated = ValidatedMir::new(program, ctx).expect("validate MIR");
    let lir = lower_program_with_config(&validated, LowerConfig::canonical()).expect("lower LIR");
    validate(&lir).expect("validate LIR");
    lir
}

fn count_mem_zero(lir: &Program) -> usize {
    lir.functions
        .iter()
        .flat_map(|f| f.blocks.iter())
        .flat_map(|b| b.insts.iter())
        .filter(|inst| matches!(inst.op, Op::MemZero { .. }))
        .count()
}

/// Collect `(offset, constant)` pairs for every `Op::Store` whose value is a zero `Constant`.
fn zero_stores(lir: &Program, func_idx: usize) -> Vec<(i32, Constant)> {
    let func = &lir.functions[func_idx];
    let mut consts = std::collections::HashMap::new();
    for blk in &func.blocks {
        for inst in &blk.insts {
            if let ([(val_id, _)], Op::Const(c)) = (inst.results.as_slice(), &inst.op) {
                consts.insert(*val_id, *c);
            }
        }
    }
    let mut out = Vec::new();
    for blk in &func.blocks {
        for inst in &blk.insts {
            if let Op::Store { offset, val, .. } = inst.op
                && let Some(&c) = consts.get(&val)
                && matches!(
                    c,
                    Constant::I8(0) | Constant::I16(0) | Constant::I32(0) | Constant::I64(0)
                )
            {
                out.push((offset, c));
            }
        }
    }
    out
}

#[derive(Default)]
struct CaptureBytesHost {
    captured: Vec<u8>,
    inspect_len: usize,
}

impl RuntimeHost for CaptureBytesHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        if import.name == "test_inspect_bytes" {
            let Scalar::Ptr(ptr) = args[0] else {
                return Err(TrapKind::ProgramLogic);
            };
            self.captured = mem
                .read(ptr, self.inspect_len)
                .map_err(|_| TrapKind::ProgramLogic)?
                .to_vec();
            return Ok(None);
        }
        Err(TrapKind::ProgramLogic)
    }
}

/// Run `target_fn` (which takes `(ctx, sret, ...)` and writes an `enum_bytes`-byte enum into
/// `sret`) against a stack slot pre-filled with `0xAA` dirty bytes, capturing the resulting bytes.
fn run_with_dirty_sret(
    mut lir: Program,
    target_fn: FuncId,
    enum_bytes: u32,
    extra_args: Vec<Constant>,
) -> Vec<u8> {
    let inspect_id = ImportId(lir.imports.len() as u32);
    lir.imports.push(Import {
        id: inspect_id,
        name: "test_inspect_bytes".to_owned(),
        sig: Sig {
            params: vec![Ty::Ptr],
            rets: vec![],
            cc: CallConv::PlatformC,
        },
    });
    let wrapper_id = FuncId(lir.functions.len() as u32);
    let mut next_val = 0u32;
    let mut alloc = || {
        let v = ValId(next_val);
        next_val += 1;
        v
    };
    let ctx_val = alloc();
    let slot_addr = alloc();
    let mut insts = vec![Inst {
        results: vec![(slot_addr, Ty::Ptr)],
        op: Op::StackAddr(SlotId(0)),
    }];
    let dirty_byte = alloc();
    insts.push(Inst {
        results: vec![(dirty_byte, Ty::I8)],
        op: Op::Const(Constant::I8(0xAAu8 as i8)),
    });
    for off in 0..enum_bytes {
        insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: slot_addr,
                offset: off as i32,
                val: dirty_byte,
                flags: radix_lir::MemFlags::natural(),
            },
        });
    }
    let mut call_args = vec![ctx_val];
    for c in extra_args {
        let v = alloc();
        insts.push(Inst {
            results: vec![(v, c.ty())],
            op: Op::Const(c),
        });
        call_args.push(v);
    }
    call_args.push(slot_addr);
    insts.push(Inst {
        results: vec![],
        op: Op::Call {
            func: target_fn,
            args: call_args,
        },
    });
    insts.push(Inst {
        results: vec![],
        op: Op::CallImport {
            import: inspect_id,
            args: vec![slot_addr],
        },
    });
    lir.functions.push(Function {
        id: wrapper_id,
        name: "test_dirty_sret_wrapper".to_owned(),
        sig: Sig {
            params: vec![Ty::Ptr],
            rets: vec![],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![StackSlot {
            id: SlotId(0),
            size: enum_bytes,
            align: 8,
            kind: SlotKind::Local,
        }],
        blocks: vec![LirBlock {
            id: radix_lir::BlockId(0),
            params: vec![(ctx_val, Ty::Ptr)],
            hint: radix_lir::BlockHint::Normal,
            insts,
            term: Term::Return { vals: vec![] },
        }],
    });
    let checked = validate(&lir).expect("validate wrapped LIR");
    let mut host = CaptureBytesHost {
        captured: Vec::new(),
        inspect_len: enum_bytes as usize,
    };
    let out = run(&checked, wrapper_id, &[Scalar::Ptr(0)], &mut host).expect("run oracle");
    assert_eq!(out, Outcome::Returned(vec![]));
    host.captured
}

fn ctor_returning_enum(
    enum_ty: MirType,
    variant_def: DefId,
    fields: MirAggregateFields,
    params: Vec<MirParam>,
    param_locals: Vec<MirLocal>,
) -> MirFunction {
    let mut locals = param_locals;
    locals.push(local(10, enum_ty));
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals,
        temps: vec![],
        return_ty: enum_ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Construct {
                    destination: place(10),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::EnumVariant(variant_def),
                        fields,
                        ty: enum_ty,
                    },
                },
                span: span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(10)))),
                span: span(),
            },
            span: span(),
        }],
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    }
}

#[test]
fn dense_enum_skips_memzero_and_zero_stores() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let val_sym = interner.intern("val");
    let enum_def = DefId(100);
    let some_def = DefId(101);
    let i32_t = i32_ty(&mut types);
    let enum_t = MirType::semantic(types.intern(Type::Enum(enum_def)));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.enum_variants.insert(enum_def, vec![some_def]);
    register_variant(&mut ctx, enum_def, some_def, &[(val_sym, i32_t)]);

    let param = MirParam {
        local: MirLocalId(0),
        name: None,
        ty: i32_t,
        mode: MirParamMode::Owned,
        span: span(),
    };
    let func = ctor_returning_enum(
        enum_t,
        some_def,
        MirAggregateFields::Named(vec![MirNamedOperand {
            name: val_sym,
            value: MirOperand::Place(place(0)),
        }]),
        vec![param],
        vec![local(0, i32_t)],
    );
    let lir = lower_enum_ctor_program(
        MirProgram {
            functions: vec![func],
        },
        ctx,
    );
    assert_eq!(count_mem_zero(&lir), 0, "dense 8B enum must skip memzero");
    assert_eq!(
        zero_stores(&lir, 0),
        vec![(0, Constant::I32(0))],
        "dense 8B enum must emit only tag store (no padding zero stores)"
    );
    let bytes = run_with_dirty_sret(lir, FuncId(0), 8, vec![Constant::I32(0x1234_5678)]);
    assert_eq!(&bytes[0..4], &0i32.to_le_bytes());
    assert_eq!(&bytes[4..8], &0x1234_5678i32.to_le_bytes());
}

#[test]
fn io_fault_shaped_enum_narrows_memzero_to_single_i32_pad_store() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let path_sym = interner.intern("path");
    let enum_def = DefId(200);
    let open_def = DefId(201);
    let other_def = DefId(202);
    let text_t = text_ty(&mut types);
    let enum_t = MirType::semantic(types.intern(Type::Enum(enum_def)));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.enum_variants
        .insert(enum_def, vec![other_def, open_def]);
    register_variant(&mut ctx, enum_def, other_def, &[]);
    register_variant(&mut ctx, enum_def, open_def, &[(path_sym, text_t)]);

    let param = MirParam {
        local: MirLocalId(0),
        name: None,
        ty: text_t,
        mode: MirParamMode::Owned,
        span: span(),
    };
    let func = ctor_returning_enum(
        enum_t,
        open_def,
        MirAggregateFields::Named(vec![MirNamedOperand {
            name: path_sym,
            value: MirOperand::Place(place(0)),
        }]),
        vec![param],
        vec![local(0, text_t)],
    );
    let lir = lower_enum_ctor_program(
        MirProgram {
            functions: vec![func],
        },
        ctx,
    );
    assert_eq!(
        count_mem_zero(&lir),
        0,
        "IoFault-shaped enum must skip memzero"
    );
    assert_eq!(
        zero_stores(&lir, 0),
        vec![(4, Constant::I32(0))],
        "IoFault-shaped enum must emit exactly one i32 zero store at +4"
    );
    let bytes = run_with_dirty_sret(lir, FuncId(0), 16, vec![Constant::NullPtr]);
    assert_eq!(&bytes[0..4], &1i32.to_le_bytes());
    assert_eq!(&bytes[4..8], &[0, 0, 0, 0]);
    assert_eq!(&bytes[8..16], &0u64.to_le_bytes());
}

#[test]
fn small_unit_variant_zeroes_tail_deterministically_and_checks_eq() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let path_sym = interner.intern("path");
    let enum_def = DefId(300);
    let unit_def = DefId(301);
    let wide_def = DefId(302);
    let i64_t = i64_ty(&mut types);
    let bool_t = bool_ty(&mut types);
    let enum_t = MirType::semantic(types.intern(Type::Enum(enum_def)));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.enum_variants.insert(enum_def, vec![unit_def, wide_def]);
    register_variant(&mut ctx, enum_def, unit_def, &[]);
    register_variant(&mut ctx, enum_def, wide_def, &[(path_sym, i64_t)]);

    let ctor = ctor_returning_enum(
        enum_t,
        unit_def,
        MirAggregateFields::Ordered(vec![]),
        vec![],
        vec![],
    );
    let lir = lower_enum_ctor_program(
        MirProgram {
            functions: vec![ctor],
        },
        ctx,
    );
    assert_eq!(
        count_mem_zero(&lir),
        0,
        "16B unit variant gap [4, 16) fits in 2 stores (i32 + i64)"
    );
    assert_eq!(
        zero_stores(&lir, 0),
        vec![
            (4, Constant::I32(0)),
            (8, Constant::I64(0)),
            (0, Constant::I32(0))
        ],
    );
    let bytes = run_with_dirty_sret(lir, FuncId(0), 16, vec![]);
    assert_eq!(
        bytes,
        vec![0u8; 16],
        "all 16 bytes must be deterministically zeroed"
    );

    // Also verify structural equality between two constructed unit variants.
    let mut ctx_eq = MirValidationContext::new(&types);
    ctx_eq.interner = MirInterner::Borrowed(&interner);
    ctx_eq
        .enum_variants
        .insert(enum_def, vec![unit_def, wide_def]);
    register_variant(&mut ctx_eq, enum_def, unit_def, &[]);
    register_variant(&mut ctx_eq, enum_def, wide_def, &[(path_sym, i64_t)]);
    let eq_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(1, enum_t), local(2, enum_t), local(3, bool_t)],
        temps: vec![],
        return_ty: bool_t,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: place(1),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::EnumVariant(unit_def),
                            fields: MirAggregateFields::Ordered(vec![]),
                            ty: enum_t,
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: place(2),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::EnumVariant(unit_def),
                            fields: MirAggregateFields::Ordered(vec![]),
                            ty: enum_t,
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: place(3),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Eq,
                                lhs: MirOperand::Place(place(1)),
                                rhs: MirOperand::Place(place(2)),
                            },
                            ty: bool_t,
                            span: span(),
                        },
                    },
                    span: span(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(3)))),
                span: span(),
            },
            span: span(),
        }],
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };
    let eq_lir = lower_enum_ctor_program(
        MirProgram {
            functions: vec![eq_fn],
        },
        ctx_eq,
    );
    let checked = validate(&eq_lir).expect("validate eq LIR");
    let mut host = CaptureBytesHost::default();
    let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("run eq");
    assert_eq!(out, Outcome::Returned(vec![Scalar::I8(1)]));
}

#[test]
fn enum_fallback_cases_keep_memzero() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f_sym = interner.intern("f");
    let a_sym = interner.intern("a");
    let b_sym = interner.intern("b");
    let i8_t = i8_ty(&mut types);
    let i64_t = i64_ty(&mut types);
    let opt_i64_t = MirType::semantic(types.intern(Type::Option(i64_t.semantic_id())));

    // 1. Nested Option<i64> keeps memzero.
    let e_opt = DefId(400);
    let v_opt = DefId(401);
    let e_opt_t = MirType::semantic(types.intern(Type::Enum(e_opt)));
    let mut ctx_opt = MirValidationContext::new(&types);
    ctx_opt.interner = MirInterner::Borrowed(&interner);
    ctx_opt.enum_variants.insert(e_opt, vec![v_opt]);
    register_variant(&mut ctx_opt, e_opt, v_opt, &[(f_sym, opt_i64_t)]);
    let lir_opt = lower_enum_ctor_program(
        MirProgram {
            functions: vec![ctor_returning_enum(
                e_opt_t,
                v_opt,
                MirAggregateFields::Named(vec![MirNamedOperand {
                    name: f_sym,
                    value: MirOperand::Constant(MirConstant::Nil),
                }]),
                vec![],
                vec![],
            )],
        },
        ctx_opt,
    );
    assert!(
        count_mem_zero(&lir_opt) >= 1,
        "nested Option must keep memzero"
    );

    // 2. Nested padded record { a: i8, b: i64 } keeps memzero.
    let rec_fields = [(a_sym, i8_t.semantic_id()), (b_sym, i64_t.semantic_id())]
        .into_iter()
        .collect();
    let rec_t = MirType::semantic(types.intern(Type::Record(rec_fields)));
    let e_rec = DefId(410);
    let v_rec = DefId(411);
    let e_rec_t = MirType::semantic(types.intern(Type::Enum(e_rec)));
    let mut ctx_rec = MirValidationContext::new(&types);
    ctx_rec.interner = MirInterner::Borrowed(&interner);
    ctx_rec.enum_variants.insert(e_rec, vec![v_rec]);
    register_variant(&mut ctx_rec, e_rec, v_rec, &[(f_sym, rec_t)]);
    let rec_ctor = MirStatement {
        kind: MirStatementKind::Construct {
            destination: place(0),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Record,
                fields: MirAggregateFields::Named(vec![
                    MirNamedOperand {
                        name: a_sym,
                        value: MirOperand::Place(place(1)),
                    },
                    MirNamedOperand {
                        name: b_sym,
                        value: MirOperand::Constant(MirConstant::Int(2)),
                    },
                ]),
                ty: rec_t,
            },
        },
        span: span(),
    };
    let mut func_rec = ctor_returning_enum(
        e_rec_t,
        v_rec,
        MirAggregateFields::Named(vec![MirNamedOperand {
            name: f_sym,
            value: MirOperand::Place(place(0)),
        }]),
        vec![MirParam {
            local: MirLocalId(1),
            name: None,
            ty: i8_t,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        vec![local(0, rec_t), local(1, i8_t)],
    );
    func_rec.blocks[0].statements.insert(0, rec_ctor);
    let lir_rec = lower_enum_ctor_program(
        MirProgram {
            functions: vec![func_rec],
        },
        ctx_rec,
    );
    assert!(
        count_mem_zero(&lir_rec) >= 1,
        "nested padded record must keep memzero"
    );

    // 3. Large unit variant in a 24B enum (gap [4, 24) needs 3 stores > 2) keeps memzero.
    let e_big = DefId(420);
    let v_unit = DefId(421);
    let v_big = DefId(422);
    let e_big_t = MirType::semantic(types.intern(Type::Enum(e_big)));
    let mut ctx_big = MirValidationContext::new(&types);
    ctx_big.interner = MirInterner::Borrowed(&interner);
    ctx_big.enum_variants.insert(e_big, vec![v_unit, v_big]);
    register_variant(&mut ctx_big, e_big, v_unit, &[]);
    register_variant(
        &mut ctx_big,
        e_big,
        v_big,
        &[(a_sym, i64_t), (b_sym, i64_t)],
    );
    let lir_big = lower_enum_ctor_program(
        MirProgram {
            functions: vec![ctor_returning_enum(
                e_big_t,
                v_unit,
                MirAggregateFields::Ordered(vec![]),
                vec![],
                vec![],
            )],
        },
        ctx_big,
    );
    assert_eq!(
        count_mem_zero(&lir_big),
        1,
        "24B unit variant requiring >2 stores must fall back to memzero"
    );
}

#[test]
fn gap_helper_rejects_malformed_and_handles_byte_gaps() {
    let mut interner = Interner::new();
    let f_a = interner.intern("a");
    let f_b = interner.intern("b");
    let i8_repr = ValueRepr::Scalar(ScalarInfo {
        ty: Ty::I8,
        policy: ScalarPolicy::TrappingSigned,
        bit_width: 8,
    });
    let i64_repr = ValueRepr::Scalar(ScalarInfo {
        ty: Ty::I64,
        policy: ScalarPolicy::TrappingSigned,
        bit_width: 64,
    });
    let variant = VariantLayout {
        def: DefId(1),
        tag: 0,
        fields: vec![
            FieldLayout {
                name: f_a,
                offset: 4,
                repr: i8_repr.clone(),
            },
            FieldLayout {
                name: f_b,
                offset: 8,
                repr: i64_repr,
            },
        ],
    };
    let layout = PhysicalLayout {
        size: 16,
        align: 8,
        kind: AggregateLayoutKind::Enum {
            def: DefId(2),
            payload_offset: 4,
            variants: vec![variant.clone()],
        },
    };
    let op_a = MirNamedOperand {
        name: f_a,
        value: MirOperand::Constant(MirConstant::Int(1)),
    };
    let op_b = MirNamedOperand {
        name: f_b,
        value: MirOperand::Constant(MirConstant::Int(2)),
    };

    // Gap [5, 8) decomposes cleanly into i8 @ +5 and i16 @ +6.
    assert_eq!(
        enum_variant_gap_zero_stores(
            &layout,
            &variant,
            &MirAggregateFields::Named(vec![op_a.clone(), op_b.clone()])
        ),
        Some(vec![(5, Constant::I8(0)), (6, Constant::I16(0))])
    );
    // Missing field, duplicate field, spread, keyed, undersized, and overlap fall back.
    assert_eq!(
        enum_variant_gap_zero_stores(
            &layout,
            &variant,
            &MirAggregateFields::Named(vec![op_a.clone()])
        ),
        None
    );
    assert_eq!(
        enum_variant_gap_zero_stores(
            &layout,
            &variant,
            &MirAggregateFields::Named(vec![op_a.clone(), op_a])
        ),
        None
    );
    assert_eq!(
        enum_variant_gap_zero_stores(
            &layout,
            &variant,
            &MirAggregateFields::Ordered(vec![MirAggregateItem::Spread(MirOperand::Constant(
                MirConstant::Nil
            ))])
        ),
        None
    );
    assert_eq!(
        enum_variant_gap_zero_stores(&layout, &variant, &MirAggregateFields::Keyed(vec![])),
        None
    );
    let mut bad_size = layout.clone();
    bad_size.size = 3;
    assert_eq!(
        enum_variant_gap_zero_stores(
            &bad_size,
            &variant,
            &MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(1))),
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(2))),
            ])
        ),
        None
    );
    let mut bad_align = layout;
    bad_align.align = 6;
    assert_eq!(
        enum_variant_gap_zero_stores(
            &bad_align,
            &variant,
            &MirAggregateFields::Named(vec![op_b.clone(), op_b])
        ),
        None
    );
    let overlap_variant = VariantLayout {
        def: DefId(3),
        tag: 0,
        fields: vec![FieldLayout {
            name: f_a,
            offset: 2,
            repr: i8_repr,
        }],
    };
    let overlap_layout = PhysicalLayout {
        size: 8,
        align: 4,
        kind: AggregateLayoutKind::Enum {
            def: DefId(4),
            payload_offset: 4,
            variants: vec![overlap_variant.clone()],
        },
    };
    assert_eq!(
        enum_variant_gap_zero_stores(
            &overlap_layout,
            &overlap_variant,
            &MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(MirOperand::Constant(
                MirConstant::Int(1)
            ))])
        ),
        None
    );
}
