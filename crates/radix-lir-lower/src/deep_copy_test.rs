//! Decoded-LIR oracle tests for `HandleKind::BoxedStruct` heap-reference aliasing,
//! `nullable_struct_fields`, memoized graph-preserving `MirIntrinsic::Duplicate` deep copy,
//! `@ arena` boxed-struct promotion, `IoFault` exit-66 / `ERR001` panic mapping, and
//! `mut` union write-back trap text.

use crate::*;
use radix_abi::{
    SYMBOL_ARENA_ALLOC, SYMBOL_ARENA_DETACH, SYMBOL_ARENA_ENTER, SYMBOL_ARENA_PROMOTE,
    SYMBOL_ARENA_RELEASE, SYMBOL_ARRAY_GET, SYMBOL_ARRAY_LENGTH, SYMBOL_ARRAY_NEW,
    SYMBOL_ARRAY_PUSH, SYMBOL_INTERVAL_END, SYMBOL_INTERVAL_INCLUSIVE, SYMBOL_INTERVAL_NEW,
    SYMBOL_INTERVAL_START, SYMBOL_INTERVAL_STEP, SYMBOL_MAP_CONTAINS, SYMBOL_MAP_GET,
    SYMBOL_MAP_KEYS, SYMBOL_MAP_NEW, SYMBOL_MAP_PUT, SYMBOL_TRAP, TRAP_KIND_ABORT,
    TRAP_KIND_PROGRAM_LOGIC,
};
use radix_lexer::{Interner, Span};
use radix_lir::Import;
use radix_lir::semantics::Scalar;
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirCallee,
    MirInterner, MirIntrinsic, MirLocal, MirNamedOperand, MirOptionOp, MirOptionUnwrapMode,
    MirParam, MirParamMode, MirPlace, MirProgram, MirProjection, MirRuntimeCall, MirStatement,
    MirTerminator, MirValidationContext,
};
use radix_types::AppliedArg;
use std::collections::{BTreeMap, HashMap};

fn span() -> Span {
    Span::default()
}

fn i64_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64))
}

fn bool_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.primitive(Primitive::Bool))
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

fn place(id: u32) -> MirPlace {
    MirPlace::local(MirLocalId(id))
}

fn proj(id: u32, projections: Vec<MirProjection>) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Local(MirLocalId(id)),
        projections,
    }
}

fn assign(dst: MirPlace, id: u32, kind: MirValueKind, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: dst,
            value: MirValue {
                id: MirValueId(id),
                kind,
                ty,
                span: span(),
            },
        },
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

fn call_stmt(destination: Option<MirPlace>, func_id: u32, args: Vec<MirOperand>) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Call {
            destination,
            callee: MirCallee::Function(MirFunctionId(func_id)),
            args,
        },
        span: span(),
    }
}

fn unwrap_val(op: MirOperand) -> MirValueKind {
    MirValueKind::Option(MirOptionOp::Unwrap {
        value: op,
        mode: MirOptionUnwrapMode::Assert,
    })
}

fn ret(id: u32) -> MirTerminator {
    MirTerminator {
        kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(id)))),
        span: span(),
    }
}

fn ret_none() -> MirTerminator {
    MirTerminator {
        kind: MirTerminatorKind::Return(None),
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

fn dup_stmt(dst: MirPlace, arg: MirOperand, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(dst),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Duplicate,
                args: vec![arg],
                return_ty: ty,
            },
        },
        span: span(),
    }
}

fn s_ptr(s: Scalar) -> u64 {
    match s {
        Scalar::Ptr(p) => p,
        other => panic!("expected Ptr, got {other:?}"),
    }
}

fn s_i64(s: Scalar) -> i64 {
    match s {
        Scalar::I64(v) => v,
        other => panic!("expected I64, got {other:?}"),
    }
}

fn s_i32(s: Scalar) -> i32 {
    match s {
        Scalar::I32(v) => v,
        other => panic!("expected I32, got {other:?}"),
    }
}

/// Oracle host providing real arena allocation (backed by `OracleMemory`), arrays, maps,
/// arena detach/promote/release tracking, and trap message capture.
struct GraphHost {
    next_arena: u64,
    next_array: u64,
    next_map: u64,
    arrays: HashMap<u64, Vec<i64>>,
    maps: HashMap<u64, BTreeMap<i64, i64>>,
    detached: Vec<u64>,
    released: Vec<u64>,
    traps: Vec<(String, i32)>,
    arena_allocs: usize,
    active_child: Option<u64>,
    ptr_owner: HashMap<u64, u64>,
}

impl Default for GraphHost {
    fn default() -> Self {
        Self {
            next_arena: 0x10_0000,
            next_array: 0x20_0000,
            next_map: 0x30_0000,
            arrays: HashMap::new(),
            maps: HashMap::new(),
            detached: Vec::new(),
            released: Vec::new(),
            traps: Vec::new(),
            arena_allocs: 0,
            active_child: None,
            ptr_owner: HashMap::new(),
        }
    }
}

impl RuntimeHost for GraphHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        match import.name.as_str() {
            SYMBOL_ARENA_ALLOC => {
                let size = usize::try_from(s_i64(args[1]).max(1)).unwrap_or(1);
                let align = usize::try_from(s_i64(args[2]).max(1)).unwrap_or(1);
                let ptr = mem.alloc_bytes(size, align);
                self.arena_allocs += 1;
                if let Some(child) = self.active_child {
                    self.ptr_owner.insert(ptr, child);
                }
                Ok(Some(Scalar::Ptr(ptr)))
            }
            SYMBOL_ARENA_ENTER => {
                let id = self.next_arena;
                self.next_arena += 0x100;
                self.active_child = Some(id);
                Ok(Some(Scalar::Ptr(id)))
            }
            SYMBOL_ARENA_DETACH => {
                let id = self.active_child.take().unwrap_or_else(|| {
                    let n = self.next_arena;
                    self.next_arena += 0x100;
                    n
                });
                self.detached.push(id);
                Ok(Some(Scalar::Ptr(id)))
            }
            SYMBOL_ARENA_RELEASE => {
                self.released.push(s_ptr(args[1]));
                Ok(None)
            }
            SYMBOL_ARENA_PROMOTE => Ok(Some(Scalar::I64(s_i64(args[3])))),
            SYMBOL_ARRAY_NEW => {
                let id = self.next_array;
                self.next_array += 0x10;
                self.arrays.insert(id, Vec::new());
                Ok(Some(Scalar::Ptr(id)))
            }
            SYMBOL_ARRAY_PUSH => {
                let h = s_ptr(args[1]);
                self.arrays.entry(h).or_default().push(s_i64(args[2]));
                Ok(Some(Scalar::Ptr(h)))
            }
            SYMBOL_ARRAY_LENGTH => {
                let len = self
                    .arrays
                    .get(&s_ptr(args[1]))
                    .map_or(0, |v| v.len() as i64);
                Ok(Some(Scalar::I64(len)))
            }
            SYMBOL_ARRAY_GET => {
                let h = s_ptr(args[1]);
                let i = usize::try_from(s_i64(args[2])).map_err(|_| TrapKind::IndexOutOfBounds)?;
                let v = self
                    .arrays
                    .get(&h)
                    .and_then(|a| a.get(i))
                    .copied()
                    .ok_or(TrapKind::IndexOutOfBounds)?;
                Ok(Some(Scalar::I64(v)))
            }
            SYMBOL_MAP_NEW => {
                let id = self.next_map;
                self.next_map += 0x10;
                self.maps.insert(id, BTreeMap::new());
                Ok(Some(Scalar::Ptr(id)))
            }
            SYMBOL_MAP_CONTAINS => {
                let hit = self
                    .maps
                    .get(&s_ptr(args[1]))
                    .is_some_and(|m| m.contains_key(&s_i64(args[2])));
                Ok(Some(Scalar::I8(i8::from(hit))))
            }
            SYMBOL_MAP_GET => {
                let v = self
                    .maps
                    .get(&s_ptr(args[1]))
                    .and_then(|m| m.get(&s_i64(args[2])))
                    .copied()
                    .ok_or(TrapKind::ProgramLogic)?;
                Ok(Some(Scalar::I64(v)))
            }
            SYMBOL_MAP_PUT => {
                let h = s_ptr(args[1]);
                self.maps
                    .entry(h)
                    .or_default()
                    .insert(s_i64(args[2]), s_i64(args[3]));
                Ok(Some(Scalar::Ptr(h)))
            }
            SYMBOL_MAP_KEYS => {
                let keys: Vec<i64> = self
                    .maps
                    .get(&s_ptr(args[1]))
                    .map(|m| m.keys().copied().collect())
                    .unwrap_or_default();
                let id = self.next_array;
                self.next_array += 0x10;
                self.arrays.insert(id, keys);
                Ok(Some(Scalar::Ptr(id)))
            }
            SYMBOL_INTERVAL_NEW => {
                let ptr = mem.alloc_bytes(24, 8);
                mem.write(ptr, &s_i64(args[1]).to_le_bytes()).unwrap();
                mem.write(ptr + 8, &s_i64(args[2]).to_le_bytes()).unwrap();
                mem.write(ptr + 16, &s_i32(args[3]).to_le_bytes()).unwrap();
                Ok(Some(Scalar::Ptr(ptr)))
            }
            SYMBOL_INTERVAL_START => Ok(Some(Scalar::I64(i64::from_le_bytes(
                mem.read(s_ptr(args[1]), 8).unwrap().try_into().unwrap(),
            )))),
            SYMBOL_INTERVAL_END => Ok(Some(Scalar::I64(i64::from_le_bytes(
                mem.read(s_ptr(args[1]) + 8, 8).unwrap().try_into().unwrap(),
            )))),
            SYMBOL_INTERVAL_STEP => Ok(Some(Scalar::I64(1))),
            SYMBOL_INTERVAL_INCLUSIVE => Ok(Some(Scalar::I32(i32::from_le_bytes(
                mem.read(s_ptr(args[1]) + 16, 4)
                    .unwrap()
                    .try_into()
                    .unwrap(),
            )))),
            SYMBOL_TRAP => {
                let msg_ptr = s_ptr(args[1]);
                let kind = s_i32(args[2]);
                let len_bytes = mem.read(msg_ptr, 8).expect("read text len");
                let len = u64::from_le_bytes(len_bytes.try_into().unwrap()) as usize;
                let text_bytes = mem.read(msg_ptr + 8, len).expect("read text bytes");
                let text = String::from_utf8_lossy(text_bytes).into_owned();
                self.traps.push((text, kind));
                Err(TrapKind::ProgramLogic)
            }
            _ => Err(TrapKind::ProgramLogic),
        }
    }
}

fn roundtrip_and_run(
    prog: MirProgram,
    ctx: MirValidationContext<'_>,
    args: &[Scalar],
    host: &mut GraphHost,
) -> (Program, Outcome) {
    let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("LIR lowering succeeds");
    let enc = sexp::encode(&lir).to_string_pretty();
    let dec = sexp::decode(&enc).expect("LIR decode");
    assert_eq!(enc, sexp::encode(&dec).to_string_pretty());
    let checked = validate(&dec).expect("decoded LIR validates");
    let out = run(&checked, FuncId(0), args, host).expect("oracle run");
    (lir, out)
}

#[test]
fn boxed_struct_aliases_across_assign_method_array_and_option() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f_x = interner.intern("x");
    let i64_t = i64_ty(&mut types);
    let cell_def = DefId(9001);
    let cell_t = MirType::semantic(types.intern(Type::Struct(cell_def)));
    let arr_t = MirType::semantic(types.intern(Type::Array(cell_t.semantic_id())));
    let opt_t = MirType::semantic(types.intern(Type::Option(cell_t.semantic_id())));

    // fn 1(self: Cell, delta: i64) { self.x = delta }
    let mut_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            param(0, cell_t, MirParamMode::Owned),
            param(1, i64_t, MirParamMode::Owned),
        ],
        locals: vec![local(0, cell_t), local(1, i64_t)],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![assign(
                proj(0, vec![MirProjection::Field(f_x)]),
                0,
                MirValueKind::Operand(MirOperand::Place(place(1))),
                i64_t,
            )],
            ret_none(),
        )],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // fn 0:
    //   a = Cell { x: 1 }
    //   b = a; b.x = 5               -> a.x == 5
    //   arr = [a]; arr[0].x = 9      -> a.x == 9
    //   opt = Some(a); opt!.x = 42   -> a.x == 42
    //   mut_fn(a, 77)                -> a.x == 77
    //   return a.x
    let main_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![
            local(0, cell_t),
            local(1, cell_t),
            local(2, arr_t),
            local(3, opt_t),
            local(4, i64_t),
            local(5, cell_t),
            local(6, i64_t),
        ],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![
                construct(
                    place(0),
                    MirAggregate {
                        kind: MirAggregateKind::Struct(cell_def),
                        ty: cell_t,
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: f_x,
                            value: MirOperand::Constant(MirConstant::Int(1)),
                        }]),
                    },
                ),
                assign(
                    place(1),
                    0,
                    MirValueKind::Operand(MirOperand::Place(place(0))),
                    cell_t,
                ),
                assign(
                    proj(1, vec![MirProjection::Field(f_x)]),
                    1,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(5))),
                    i64_t,
                ),
                assign(
                    place(4),
                    2,
                    MirValueKind::Operand(MirOperand::Place(proj(
                        0,
                        vec![MirProjection::Field(f_x)],
                    ))),
                    i64_t,
                ),
                construct(
                    place(2),
                    MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: arr_t,
                        fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                            MirOperand::Place(place(0)),
                        )]),
                    },
                ),
                assign(
                    proj(
                        2,
                        vec![
                            MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))),
                            MirProjection::Field(f_x),
                        ],
                    ),
                    3,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(9))),
                    i64_t,
                ),
                assign(
                    place(3),
                    4,
                    MirValueKind::Operand(MirOperand::Place(place(0))),
                    opt_t,
                ),
                assign(place(5), 5, unwrap_val(MirOperand::Place(place(3))), cell_t),
                assign(
                    proj(5, vec![MirProjection::Field(f_x)]),
                    6,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(42))),
                    i64_t,
                ),
                call_stmt(
                    None,
                    1,
                    vec![
                        MirOperand::Place(place(0)),
                        MirOperand::Constant(MirConstant::Int(77)),
                    ],
                ),
                assign(
                    place(6),
                    7,
                    MirValueKind::Operand(MirOperand::Place(proj(
                        0,
                        vec![MirProjection::Field(f_x)],
                    ))),
                    i64_t,
                ),
            ],
            ret(6),
        )],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.struct_fields
        .entry(cell_def)
        .or_default()
        .insert(f_x, i64_t);
    ctx.struct_field_order.insert(cell_def, vec![f_x]);

    let mut host = GraphHost::default();
    let (_, out) = roundtrip_and_run(
        MirProgram {
            functions: vec![main_fn, mut_fn],
        },
        ctx,
        &[Scalar::Ptr(1)],
        &mut host,
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(77)]));
    assert_eq!(host.arena_allocs, 1);
}

#[test]
fn boxed_generic_applied_struct_and_nullable_struct_fields() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_t = interner.intern("T");
    let f_val = interner.intern("value");
    let f_note = interner.intern("note");

    let i64_t = i64_ty(&mut types);
    let bool_t = bool_ty(&mut types);
    let t_param = MirType::semantic(types.intern(Type::Param(sym_t)));
    let box_def = DefId(9010);
    let box_base = types.intern(Type::Struct(box_def));
    let box_i64 = MirType::semantic(types.intern(Type::Applied(
        box_base,
        vec![AppliedArg::Type(i64_t.semantic_id())],
    )));

    let cfg_def = DefId(9011);
    let cfg_t = MirType::semantic(types.intern(Type::Struct(cfg_def)));
    let opt_i64 = MirType::semantic(types.intern(Type::Option(i64_t.semantic_id())));

    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                local(0, box_i64),
                local(1, cfg_t),
                local(2, cfg_t),
                local(3, opt_i64),
                local(4, opt_i64),
                local(5, bool_t),
                local(6, i64_t),
                local(7, i64_t),
            ],
            temps: vec![],
            blocks: vec![blk(
                0,
                vec![
                    construct(
                        place(0),
                        MirAggregate {
                            kind: MirAggregateKind::Struct(box_def),
                            ty: box_i64,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: f_val,
                                value: MirOperand::Constant(MirConstant::Int(10)),
                            }]),
                        },
                    ),
                    // Explicit Nil in nullable field -> None (tag 0).
                    construct(
                        place(1),
                        MirAggregate {
                            kind: MirAggregateKind::Struct(cfg_def),
                            ty: cfg_t,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: f_note,
                                value: MirOperand::Constant(MirConstant::Nil),
                            }]),
                        },
                    ),
                    // Explicit Some(v) in nullable field.
                    construct(
                        place(2),
                        MirAggregate {
                            kind: MirAggregateKind::Struct(cfg_def),
                            ty: cfg_t,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: f_note,
                                value: MirOperand::Constant(MirConstant::Int(32)),
                            }]),
                        },
                    ),
                    assign(
                        place(3),
                        0,
                        MirValueKind::Operand(MirOperand::Place(proj(
                            1,
                            vec![MirProjection::Field(f_note)],
                        ))),
                        opt_i64,
                    ),
                    assign(
                        place(4),
                        1,
                        MirValueKind::Operand(MirOperand::Place(proj(
                            2,
                            vec![MirProjection::Field(f_note)],
                        ))),
                        opt_i64,
                    ),
                    assign(
                        place(5),
                        2,
                        MirValueKind::Option(MirOptionOp::IsNil(MirOperand::Place(place(3)))),
                        bool_t,
                    ),
                    assign(place(6), 3, unwrap_val(MirOperand::Place(place(4))), i64_t),
                    assign(
                        place(7),
                        4,
                        MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(proj(0, vec![MirProjection::Field(f_val)])),
                            rhs: MirOperand::Place(place(6)),
                        },
                        i64_t,
                    ),
                ],
                ret(7),
            )],
            return_ty: i64_t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };

    // Verify `layout.rs` wraps a non-Option field listed in `nullable_struct_fields` as `Option`.
    {
        let mut nctx = MirValidationContext::new(&types);
        nctx.interner = MirInterner::Borrowed(&interner);
        nctx.struct_fields
            .entry(cfg_def)
            .or_default()
            .insert(f_note, i64_t);
        nctx.struct_field_order.insert(cfg_def, vec![f_note]);
        nctx.nullable_struct_fields
            .entry(cfg_def)
            .or_default()
            .insert(f_note);
        let unboxed =
            crate::layout::classify_struct_unboxed(&nctx, cfg_def, "test", &HashSet::new())
                .expect("nullable struct field classifies as option");
        assert!(matches!(
            unboxed,
            crate::layout::ValueRepr::Physical(crate::layout::PhysicalLayout {
                kind: crate::layout::AggregateLayoutKind::Struct { ref fields, .. },
                ..
            }) if matches!(
                fields.as_slice(),
                [crate::layout::FieldLayout {
                    repr: crate::layout::ValueRepr::Physical(crate::layout::PhysicalLayout {
                        kind: crate::layout::AggregateLayoutKind::Option { .. },
                        ..
                    }),
                    ..
                }]
            )
        ));
    }

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.struct_type_params.insert(box_def, vec![sym_t]);
    ctx.struct_fields
        .entry(box_def)
        .or_default()
        .insert(f_val, t_param);
    ctx.struct_field_order.insert(box_def, vec![f_val]);
    ctx.struct_fields
        .entry(cfg_def)
        .or_default()
        .insert(f_note, opt_i64);
    ctx.struct_field_order.insert(cfg_def, vec![f_note]);
    ctx.nullable_struct_fields
        .entry(cfg_def)
        .or_default()
        .insert(f_note);

    let mut host = GraphHost::default();
    let (_, out) = roundtrip_and_run(prog, ctx, &[Scalar::Ptr(1)], &mut host);
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(42)]));
}

#[test]
fn duplicate_preserves_dag_sharing_and_isolates_original() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f_x = interner.intern("x");
    let f_left = interner.intern("left");
    let f_right = interner.intern("right");
    let i64_t = i64_ty(&mut types);

    let cell_def = DefId(9020);
    let pair_def = DefId(9021);
    let cell_t = MirType::semantic(types.intern(Type::Struct(cell_def)));
    let pair_t = MirType::semantic(types.intern(Type::Struct(pair_def)));

    // cell = Cell { x: 1 }
    // orig = Pair { left: cell, right: cell }
    // copy = duplicate(orig)
    // copy.left.x = 99
    // return copy.right.x * 100 + orig.left.x   (expects 9901)
    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                local(0, cell_t),
                local(1, pair_t),
                local(2, pair_t),
                local(3, i64_t),
                local(4, i64_t),
                local(5, i64_t),
                local(6, i64_t),
            ],
            temps: vec![],
            blocks: vec![blk(
                0,
                vec![
                    construct(
                        place(0),
                        MirAggregate {
                            kind: MirAggregateKind::Struct(cell_def),
                            ty: cell_t,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: f_x,
                                value: MirOperand::Constant(MirConstant::Int(1)),
                            }]),
                        },
                    ),
                    construct(
                        place(1),
                        MirAggregate {
                            kind: MirAggregateKind::Struct(pair_def),
                            ty: pair_t,
                            fields: MirAggregateFields::Named(vec![
                                MirNamedOperand {
                                    name: f_left,
                                    value: MirOperand::Place(place(0)),
                                },
                                MirNamedOperand {
                                    name: f_right,
                                    value: MirOperand::Place(place(0)),
                                },
                            ]),
                        },
                    ),
                    dup_stmt(place(2), MirOperand::Place(place(1)), pair_t),
                    assign(
                        proj(
                            2,
                            vec![MirProjection::Field(f_left), MirProjection::Field(f_x)],
                        ),
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(99))),
                        i64_t,
                    ),
                    assign(
                        place(3),
                        1,
                        MirValueKind::Operand(MirOperand::Place(proj(
                            2,
                            vec![MirProjection::Field(f_right), MirProjection::Field(f_x)],
                        ))),
                        i64_t,
                    ),
                    assign(
                        place(4),
                        2,
                        MirValueKind::Binary {
                            op: MirBinOp::Mul,
                            lhs: MirOperand::Place(place(3)),
                            rhs: MirOperand::Constant(MirConstant::Int(100)),
                        },
                        i64_t,
                    ),
                    assign(
                        place(5),
                        3,
                        MirValueKind::Operand(MirOperand::Place(proj(
                            1,
                            vec![MirProjection::Field(f_left), MirProjection::Field(f_x)],
                        ))),
                        i64_t,
                    ),
                    assign(
                        place(6),
                        4,
                        MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(place(4)),
                            rhs: MirOperand::Place(place(5)),
                        },
                        i64_t,
                    ),
                ],
                ret(6),
            )],
            return_ty: i64_t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.struct_fields
        .entry(cell_def)
        .or_default()
        .insert(f_x, i64_t);
    ctx.struct_field_order.insert(cell_def, vec![f_x]);
    let pf = ctx.struct_fields.entry(pair_def).or_default();
    pf.insert(f_left, cell_t);
    pf.insert(f_right, cell_t);
    ctx.struct_field_order
        .insert(pair_def, vec![f_left, f_right]);

    let mut host = GraphHost::default();
    let (_, out) = roundtrip_and_run(prog, ctx, &[Scalar::Ptr(1)], &mut host);
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(9901)]));
}

#[test]
fn duplicate_runtime_array_and_cyclic_struct_preserve_graph() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f_val = interner.intern("val");
    let f_next = interner.intern("next");
    let i64_t = i64_ty(&mut types);
    let node_def = DefId(9030);
    let node_t = MirType::semantic(types.intern(Type::Struct(node_def)));
    let opt_node = MirType::semantic(types.intern(Type::Option(node_t.semantic_id())));
    let arr_t = MirType::semantic(types.intern(Type::Array(node_t.semantic_id())));

    // n = Node { val: 7, next: None }
    // n.next = Some(n)   (self-cycle!)
    // copy_n = duplicate(n)
    // copy_n.val = 50
    // list = [n, n]
    // copy_list = duplicate(list)
    // copy_list[0].val = 33
    // return (copy_n.next!.val * 10000) + (copy_list[1].val * 100) + n.val
    //   = 50 * 10000 + 33 * 100 + 7 = 503307
    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                local(0, node_t),
                local(1, node_t),
                local(2, node_t),
                local(3, arr_t),
                local(4, arr_t),
                local(5, i64_t),
                local(6, i64_t),
                local(7, i64_t),
                local(8, i64_t),
                local(9, i64_t),
            ],
            temps: vec![],
            blocks: vec![blk(
                0,
                vec![
                    construct(
                        place(0),
                        MirAggregate {
                            kind: MirAggregateKind::Struct(node_def),
                            ty: node_t,
                            fields: MirAggregateFields::Named(vec![
                                MirNamedOperand {
                                    name: f_val,
                                    value: MirOperand::Constant(MirConstant::Int(7)),
                                },
                                MirNamedOperand {
                                    name: f_next,
                                    value: MirOperand::Constant(MirConstant::Nil),
                                },
                            ]),
                        },
                    ),
                    assign(
                        proj(0, vec![MirProjection::Field(f_next)]),
                        0,
                        MirValueKind::Operand(MirOperand::Place(place(0))),
                        opt_node,
                    ),
                    dup_stmt(place(1), MirOperand::Place(place(0)), node_t),
                    assign(
                        proj(1, vec![MirProjection::Field(f_val)]),
                        1,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(50))),
                        i64_t,
                    ),
                    assign(
                        place(2),
                        2,
                        unwrap_val(MirOperand::Place(proj(
                            1,
                            vec![MirProjection::Field(f_next)],
                        ))),
                        node_t,
                    ),
                    construct(
                        place(3),
                        MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: arr_t,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Place(place(0))),
                                MirAggregateItem::Operand(MirOperand::Place(place(0))),
                            ]),
                        },
                    ),
                    dup_stmt(place(4), MirOperand::Place(place(3)), arr_t),
                    assign(
                        proj(
                            4,
                            vec![
                                MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))),
                                MirProjection::Field(f_val),
                            ],
                        ),
                        3,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(33))),
                        i64_t,
                    ),
                    assign(
                        place(5),
                        4,
                        MirValueKind::Binary {
                            op: MirBinOp::Mul,
                            lhs: MirOperand::Place(proj(2, vec![MirProjection::Field(f_val)])),
                            rhs: MirOperand::Constant(MirConstant::Int(10000)),
                        },
                        i64_t,
                    ),
                    assign(
                        place(6),
                        5,
                        MirValueKind::Binary {
                            op: MirBinOp::Mul,
                            lhs: MirOperand::Place(proj(
                                4,
                                vec![
                                    MirProjection::Index(MirOperand::Constant(MirConstant::Int(1))),
                                    MirProjection::Field(f_val),
                                ],
                            )),
                            rhs: MirOperand::Constant(MirConstant::Int(100)),
                        },
                        i64_t,
                    ),
                    assign(
                        place(7),
                        6,
                        MirValueKind::Operand(MirOperand::Place(proj(
                            0,
                            vec![MirProjection::Field(f_val)],
                        ))),
                        i64_t,
                    ),
                    assign(
                        place(8),
                        7,
                        MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(place(5)),
                            rhs: MirOperand::Place(place(6)),
                        },
                        i64_t,
                    ),
                    assign(
                        place(9),
                        8,
                        MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(place(8)),
                            rhs: MirOperand::Place(place(7)),
                        },
                        i64_t,
                    ),
                ],
                ret(9),
            )],
            return_ty: i64_t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let nf = ctx.struct_fields.entry(node_def).or_default();
    nf.insert(f_val, i64_t);
    nf.insert(f_next, opt_node);
    ctx.struct_field_order.insert(node_def, vec![f_val, f_next]);

    let mut host = GraphHost::default();
    let (_, out) = roundtrip_and_run(prog, ctx, &[Scalar::Ptr(1)], &mut host);
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(503307)]));
}

#[test]
fn arena_fn_promotes_returned_boxed_struct() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f_x = interner.intern("x");
    let i64_t = i64_ty(&mut types);
    let cell_def = DefId(9040);
    let cell_t = MirType::semantic(types.intern(Type::Struct(cell_def)));

    let arena_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, cell_t)],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![construct(
                place(0),
                MirAggregate {
                    kind: MirAggregateKind::Struct(cell_def),
                    ty: cell_t,
                    fields: MirAggregateFields::Named(vec![MirNamedOperand {
                        name: f_x,
                        value: MirOperand::Constant(MirConstant::Int(123)),
                    }]),
                },
            )],
            ret(0),
        )],
        return_ty: cell_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: true,
        shader_stage: None,
        span: span(),
    };
    let main_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, cell_t), local(1, i64_t)],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![
                call_stmt(Some(place(0)), 1, vec![]),
                assign(
                    place(1),
                    0,
                    MirValueKind::Operand(MirOperand::Place(proj(
                        0,
                        vec![MirProjection::Field(f_x)],
                    ))),
                    i64_t,
                ),
            ],
            ret(1),
        )],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.struct_fields
        .entry(cell_def)
        .or_default()
        .insert(f_x, i64_t);
    ctx.struct_field_order.insert(cell_def, vec![f_x]);

    let mut host = GraphHost::default();
    let (_, out) = roundtrip_and_run(
        MirProgram {
            functions: vec![main_fn, arena_fn],
        },
        ctx,
        &[Scalar::Ptr(1)],
        &mut host,
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(123)]));
    assert!(!host.detached.is_empty());
    assert_eq!(host.detached, host.released);
}

#[test]
fn arena_fn_promotes_applied_boxed_struct_and_list_of_boxed_structs() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_t = interner.intern("T");
    let f_val = interner.intern("value");
    let i64_t = i64_ty(&mut types);
    let t_param = MirType::semantic(types.intern(Type::Param(sym_t)));
    let box_def = DefId(9045);
    let box_base = types.intern(Type::Struct(box_def));
    let box_i64 = MirType::semantic(types.intern(Type::Applied(
        box_base,
        vec![AppliedArg::Type(i64_t.semantic_id())],
    )));
    let list_box = MirType::semantic(types.intern(Type::Array(box_i64.semantic_id())));

    // fn 1() @ arena -> list<Box<i64>> { b = Box { value: 21 }; return [b, b] }
    let make_list = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, box_i64), local(1, list_box)],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![
                construct(
                    place(0),
                    MirAggregate {
                        kind: MirAggregateKind::Struct(box_def),
                        ty: box_i64,
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: f_val,
                            value: MirOperand::Constant(MirConstant::Int(21)),
                        }]),
                    },
                ),
                construct(
                    place(1),
                    MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: list_box,
                        fields: MirAggregateFields::Ordered(vec![
                            MirAggregateItem::Operand(MirOperand::Place(place(0))),
                            MirAggregateItem::Operand(MirOperand::Place(place(0))),
                        ]),
                    },
                ),
            ],
            ret(1),
        )],
        return_ty: list_box,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: true,
        shader_stage: None,
        span: span(),
    };

    // fn 2() @ arena -> Box<i64> { return Box { value: 100 } }
    let make_box = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, box_i64)],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![construct(
                place(0),
                MirAggregate {
                    kind: MirAggregateKind::Struct(box_def),
                    ty: box_i64,
                    fields: MirAggregateFields::Named(vec![MirNamedOperand {
                        name: f_val,
                        value: MirOperand::Constant(MirConstant::Int(100)),
                    }]),
                },
            )],
            ret(0),
        )],
        return_ty: box_i64,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: true,
        shader_stage: None,
        span: span(),
    };

    // fn 0:
    //   xs = make_list()
    //   xs[0].value = 50     (preserves DAG sharing -> xs[1].value == 50!)
    //   single = make_box()  (value == 100)
    //   return xs[1].value + single.value  (expects 150)
    let main_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, list_box), local(1, box_i64), local(2, i64_t)],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![
                call_stmt(Some(place(0)), 1, vec![]),
                assign(
                    proj(
                        0,
                        vec![
                            MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))),
                            MirProjection::Field(f_val),
                        ],
                    ),
                    0,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(50))),
                    i64_t,
                ),
                call_stmt(Some(place(1)), 2, vec![]),
                assign(
                    place(2),
                    1,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(proj(
                            0,
                            vec![
                                MirProjection::Index(MirOperand::Constant(MirConstant::Int(1))),
                                MirProjection::Field(f_val),
                            ],
                        )),
                        rhs: MirOperand::Place(proj(1, vec![MirProjection::Field(f_val)])),
                    },
                    i64_t,
                ),
            ],
            ret(2),
        )],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.struct_type_params.insert(box_def, vec![sym_t]);
    ctx.struct_fields
        .entry(box_def)
        .or_default()
        .insert(f_val, t_param);
    ctx.struct_field_order.insert(box_def, vec![f_val]);

    let mut host = GraphHost::default();
    let (_, out) = roundtrip_and_run(
        MirProgram {
            functions: vec![main_fn, make_list, make_box],
        },
        ctx,
        &[Scalar::Ptr(1)],
        &mut host,
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(150)]));
    assert_eq!(host.detached.len(), 2);
    assert_eq!(host.detached, host.released);
    // Every promoted BoxedStruct inside the returned list & single return must live outside
    // the freed child arenas: check that promoted pointers were freshly allocated in parent.
    assert!(
        host.arena_allocs >= 4,
        "expected child + parent promoted allocations, got {}",
        host.arena_allocs
    );
}

#[test]
fn duplicate_boxed_struct_works_with_thread_arena_false() {
    struct NoArenaHost {
        next_map: u64,
        maps: HashMap<u64, BTreeMap<i64, i64>>,
    }
    impl RuntimeHost for NoArenaHost {
        fn call_import(
            &mut self,
            import: &Import,
            args: &[Scalar],
            mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            match import.name.as_str() {
                SYMBOL_ARENA_ALLOC => {
                    let size = usize::try_from(s_i64(args[0]).max(1)).unwrap_or(1);
                    let align = usize::try_from(s_i64(args[1]).max(1)).unwrap_or(1);
                    Ok(Some(Scalar::Ptr(mem.alloc_bytes(size, align))))
                }
                SYMBOL_MAP_NEW => {
                    let id = self.next_map;
                    self.next_map += 0x10;
                    self.maps.insert(id, BTreeMap::new());
                    Ok(Some(Scalar::Ptr(id)))
                }
                SYMBOL_MAP_CONTAINS => {
                    let hit = self
                        .maps
                        .get(&s_ptr(args[0]))
                        .is_some_and(|m| m.contains_key(&s_i64(args[1])));
                    Ok(Some(Scalar::I8(i8::from(hit))))
                }
                SYMBOL_MAP_GET => {
                    let v = self
                        .maps
                        .get(&s_ptr(args[0]))
                        .and_then(|m| m.get(&s_i64(args[1])))
                        .copied()
                        .ok_or(TrapKind::ProgramLogic)?;
                    Ok(Some(Scalar::I64(v)))
                }
                SYMBOL_MAP_PUT => {
                    let h = s_ptr(args[0]);
                    self.maps
                        .entry(h)
                        .or_default()
                        .insert(s_i64(args[1]), s_i64(args[2]));
                    Ok(Some(Scalar::Ptr(h)))
                }
                _ => Err(TrapKind::ProgramLogic),
            }
        }
    }

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f_x = interner.intern("x");
    let i64_t = i64_ty(&mut types);
    let cell_def = DefId(9060);
    let cell_t = MirType::semantic(types.intern(Type::Struct(cell_def)));

    // orig = Cell { x: 10 }; copy = duplicate(orig); copy.x = 77; return copy.x * 100 + orig.x
    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                local(0, cell_t),
                local(1, cell_t),
                local(2, i64_t),
                local(3, i64_t),
            ],
            temps: vec![],
            blocks: vec![blk(
                0,
                vec![
                    construct(
                        place(0),
                        MirAggregate {
                            kind: MirAggregateKind::Struct(cell_def),
                            ty: cell_t,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: f_x,
                                value: MirOperand::Constant(MirConstant::Int(10)),
                            }]),
                        },
                    ),
                    dup_stmt(place(1), MirOperand::Place(place(0)), cell_t),
                    assign(
                        proj(1, vec![MirProjection::Field(f_x)]),
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(77))),
                        i64_t,
                    ),
                    assign(
                        place(2),
                        1,
                        MirValueKind::Binary {
                            op: MirBinOp::Mul,
                            lhs: MirOperand::Place(proj(1, vec![MirProjection::Field(f_x)])),
                            rhs: MirOperand::Constant(MirConstant::Int(100)),
                        },
                        i64_t,
                    ),
                    assign(
                        place(3),
                        2,
                        MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(place(2)),
                            rhs: MirOperand::Place(proj(0, vec![MirProjection::Field(f_x)])),
                        },
                        i64_t,
                    ),
                ],
                ret(3),
            )],
            return_ty: i64_t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.struct_fields
        .entry(cell_def)
        .or_default()
        .insert(f_x, i64_t);
    ctx.struct_field_order.insert(cell_def, vec![f_x]);

    let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
    let cfg = LowerConfig {
        thread_arena: false,
        ..LowerConfig::default()
    };
    let lir = lower_program_with_config(&validated, cfg).expect("LIR lowers without arena");
    let helper = lir
        .functions
        .iter()
        .find(|f| f.name.starts_with("__faber_deep_copy_"))
        .expect("deep-copy helper emitted when thread_arena=false");
    assert_eq!(helper.sig.params, vec![Ty::Ptr, Ty::Ptr]);
    let enc = sexp::encode(&lir).to_string_pretty();
    let dec = sexp::decode(&enc).expect("LIR decode");
    let checked = validate(&dec).expect("decoded LIR validates");
    let mut host = NoArenaHost {
        next_map: 0x40_0000,
        maps: HashMap::new(),
    };
    let out = run(&checked, FuncId(0), &[], &mut host).expect("oracle run");
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(7710)]));
}

#[test]
fn arena_fn_promotes_applied_boxed_error_list() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_t = interner.intern("T");
    let f_val = interner.intern("value");
    let i64_t = i64_ty(&mut types);
    let t_param = MirType::semantic(types.intern(Type::Param(sym_t)));
    let box_def = DefId(9070);
    let box_base = types.intern(Type::Struct(box_def));
    let box_i64 = MirType::semantic(types.intern(Type::Applied(
        box_base,
        vec![AppliedArg::Type(i64_t.semantic_id())],
    )));
    let list_box = MirType::semantic(types.intern(Type::Array(box_i64.semantic_id())));

    // fn 1() @ arena -> i64 ⇥ list<Box<i64>>: constructs [b, b] and returns error
    let fallible = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, box_i64), local(1, list_box)],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![
                construct(
                    place(0),
                    MirAggregate {
                        kind: MirAggregateKind::Struct(box_def),
                        ty: box_i64,
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: f_val,
                            value: MirOperand::Constant(MirConstant::Int(19)),
                        }]),
                    },
                ),
                construct(
                    place(1),
                    MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: list_box,
                        fields: MirAggregateFields::Ordered(vec![
                            MirAggregateItem::Operand(MirOperand::Place(place(0))),
                            MirAggregateItem::Operand(MirOperand::Place(place(0))),
                        ]),
                    },
                ),
            ],
            MirTerminator {
                kind: MirTerminatorKind::ReturnError(MirOperand::Place(place(1))),
                span: span(),
            },
        )],
        return_ty: i64_t,
        error_ty: Some(list_box),
        is_async: false,
        is_generator: false,
        is_arena: true,
        shader_stage: None,
        span: span(),
    };

    let caller = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, i64_t), local(1, list_box), local(2, i64_t)],
        temps: vec![],
        blocks: vec![
            blk(
                0,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        destination: Some(place(0)),
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![],
                        ok_block: MirBlockId(1),
                        error_place: place(1),
                        error_block: MirBlockId(2),
                    },
                    span: span(),
                },
            ),
            blk(1, vec![], ret(0)),
            blk(
                2,
                vec![
                    assign(
                        proj(
                            1,
                            vec![
                                MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))),
                                MirProjection::Field(f_val),
                            ],
                        ),
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(88))),
                        i64_t,
                    ),
                    assign(
                        place(2),
                        1,
                        MirValueKind::Operand(MirOperand::Place(proj(
                            1,
                            vec![
                                MirProjection::Index(MirOperand::Constant(MirConstant::Int(1))),
                                MirProjection::Field(f_val),
                            ],
                        ))),
                        i64_t,
                    ),
                ],
                ret(2),
            ),
        ],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.struct_type_params.insert(box_def, vec![sym_t]);
    ctx.struct_fields
        .entry(box_def)
        .or_default()
        .insert(f_val, t_param);
    ctx.struct_field_order.insert(box_def, vec![f_val]);

    let mut host = GraphHost::default();
    let (_, out) = roundtrip_and_run(
        MirProgram {
            functions: vec![caller, fallible],
        },
        ctx,
        &[Scalar::Ptr(1)],
        &mut host,
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(88)]));
    assert_eq!(host.detached.len(), 1);
    assert_eq!(host.detached, host.released);
    // Child box + promoted parent box (proves list<Box<i64>> was walked, not shallow-promoted).
    assert!(host.arena_allocs >= 2);
}

#[test]
fn io_fault_panic_emits_err001_and_exit_66() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let io_def = DefId(9050);
    let nf_def = DefId(9051);
    let io_t = MirType::semantic(types.intern(Type::Enum(io_def)));
    let void_t = MirType::semantic(types.primitive(Primitive::Void));
    let never_t = MirType::semantic(types.primitive(Primitive::Never));

    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, io_t)],
            temps: vec![],
            blocks: vec![blk(
                0,
                vec![
                    construct(
                        place(0),
                        MirAggregate {
                            kind: MirAggregateKind::EnumVariant(nf_def),
                            ty: io_t,
                            fields: MirAggregateFields::Ordered(vec![]),
                        },
                    ),
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Panic,
                                args: vec![MirOperand::Place(place(0))],
                                return_ty: never_t,
                            },
                        },
                        span: span(),
                    },
                ],
                ret_none(),
            )],
            return_ty: void_t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.enum_variants.insert(io_def, vec![nf_def]);
    ctx.variant_parents.insert(nf_def, io_def);
    ctx.variant_fields.insert(nf_def, Default::default());
    ctx.variant_field_order.insert(nf_def, vec![]);
    ctx.display_names.insert(io_def, "IoFault".to_owned());
    ctx.display_names
        .insert(nf_def, "IoFault.NotFound".to_owned());

    let mut host = GraphHost::default();
    let (_, out) = roundtrip_and_run(prog, ctx, &[Scalar::Ptr(1)], &mut host);
    assert!(
        matches!(
            out,
            Outcome::Trapped {
                kind: TrapKind::ProgramLogic,
                ..
            }
        ),
        "expected ProgramLogic trap, got {out:?}"
    );
    assert_eq!(host.traps.len(), 1);
    let (msg, kind) = &host.traps[0];
    assert!(msg.starts_with("ERR001 "), "got {msg:?}");
    assert_eq!(*kind, TRAP_KIND_ABORT);
    assert_eq!(radix_runtime_contract::trap::abort_exit_status(msg), 66);
    assert_eq!(
        radix_runtime_contract::trap::fault_code_kind("ERR001"),
        Some(radix_runtime_contract::trap::TrapKind::NotFound)
    );
}

#[test]
fn mut_union_writeback_mismatch_emits_contract_trap_text() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_t = i64_ty(&mut types);
    let bool_t = bool_ty(&mut types);
    let union_t = MirType::semantic(
        types.intern(Type::Union(vec![i64_t.semantic_id(), bool_t.semantic_id()])),
    );

    // fn 1(mut u: i64 | bool) { u = true }
    let callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![param(0, union_t, MirParamMode::MutRef)],
        locals: vec![local(0, union_t)],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![assign(
                place(0),
                0,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Bool(true))),
                union_t,
            )],
            ret_none(),
        )],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // fn 0: x: i64 = 1; callee(mut x); return x
    let caller = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(0, i64_t)],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![
                assign(
                    place(0),
                    0,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                    i64_t,
                ),
                call_stmt(None, 1, vec![MirOperand::Place(place(0))]),
            ],
            ret(0),
        )],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);

    let mut host = GraphHost::default();
    let (_, out) = roundtrip_and_run(
        MirProgram {
            functions: vec![caller, callee],
        },
        ctx,
        &[Scalar::Ptr(1)],
        &mut host,
    );
    assert!(
        matches!(
            out,
            Outcome::Trapped {
                kind: TrapKind::ProgramLogic,
                ..
            }
        ),
        "expected ProgramLogic trap, got {out:?}"
    );
    assert_eq!(host.traps.len(), 1);
    assert_eq!(
        host.traps[0].0,
        radix_runtime_contract::trap::text::MUT_UNION_MEMBER_CHANGED
    );
    assert_eq!(host.traps[0].1, TRAP_KIND_PROGRAM_LOGIC);
}

#[test]
fn bytes_deep_copy_allocates_independent_buffer_and_copies_bytes() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let cap4 = types.intern_index(radix_types::IndexExpr::Literal(4));
    let bb_t = MirType::semantic(types.intern(Type::BoundedBytes { capacity: cap4 }));
    let bytes_t = MirType::semantic(types.primitive(Primitive::Bytes));
    let u8_t = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U8));
    let i64_t = i64_ty(&mut types);
    let step1 = types.intern_index(radix_types::IndexExpr::Literal(1));
    let range_t = MirType::semantic(types.intern(Type::Range(i64_t.semantic_id(), step1)));
    let idx_of = |b: u32, i: i64| {
        proj(
            b,
            vec![MirProjection::Index(MirOperand::Constant(
                MirConstant::Int(i),
            ))],
        )
    };
    let mut stmts = vec![
        assign(
            place(0),
            0,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Bytes(vec![
                0x11, 0x22, 0x33,
            ]))),
            bb_t,
        ),
        construct(
            place(1),
            MirAggregate {
                kind: MirAggregateKind::Interval { inclusive: false },
                ty: range_t,
                fields: MirAggregateFields::Ordered(vec![
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(3))),
                ]),
            },
        ),
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(place(2)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(radix_mir::MirCollectionOp::Index),
                    args: vec![MirOperand::Place(place(0)), MirOperand::Place(place(1))],
                    return_ty: bytes_t,
                },
            },
            span: span(),
        },
        dup_stmt(place(3), MirOperand::Place(place(2)), bytes_t),
        // Mutate copy[0] = 0x99 and source[1] = 0x88; they must remain independent.
        assign(
            idx_of(3, 0),
            1,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(0x99))),
            u8_t,
        ),
        assign(
            idx_of(2, 1),
            2,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(0x88))),
            u8_t,
        ),
    ];
    let mut locals = vec![
        local(0, bb_t),
        local(1, range_t),
        local(2, bytes_t),
        local(3, bytes_t),
    ];
    // Pack `(src[0], src[1], copy[0], copy[1])` into local 4..=7 (`u8`), read via parameter 0 (`0..=3`).
    for (k, (buf, off)) in [(2, 0), (2, 1), (3, 0), (3, 1)].into_iter().enumerate() {
        locals.push(local(4 + k as u32, u8_t));
        stmts.push(assign(
            place(4 + k as u32),
            3 + k as u32,
            MirValueKind::Operand(MirOperand::Place(idx_of(buf, off))),
            u8_t,
        ));
    }
    let make_prog = |which: u32| {
        let mut s = stmts.clone();
        s.push(assign(
            place(4),
            10,
            MirValueKind::Operand(MirOperand::Place(place(which))),
            u8_t,
        ));
        MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: locals.clone(),
                temps: vec![],
                blocks: vec![blk(0, s, ret(4))],
                return_ty: u8_t,
                error_ty: None,
                is_async: false,
                is_arena: false,
                is_generator: false,
                shader_stage: None,
                span: span(),
            }],
        }
    };
    let expected: &[(u32, i8)] = &[(4, 0x11), (5, 0x88_u8 as i8), (6, 0x99_u8 as i8), (7, 0x22)];
    for &(slot, want) in expected {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let mut host = GraphHost::default();
        let (lir, out) = roundtrip_and_run(make_prog(slot), ctx, &[Scalar::Ptr(1)], &mut host);
        assert!(
            lir.functions[0]
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i.op, Op::MemCopy { .. })),
            "bytes deep copy must emit Op::MemCopy"
        );
        assert_eq!(out, Outcome::Returned(vec![Scalar::I8(want)]));
        assert!(host.arena_allocs >= 2);
    }
}

fn count_mem_zero(lir: &Program) -> usize {
    lir.functions[0]
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i.op, Op::MemZero { .. }))
        .count()
}

fn lower_boxed_struct_fixture(
    types: &mut TypeTable,
    fields: &[(&str, MirType)],
    init_order: &[usize],
    init_vals: Vec<MirOperand>,
    extra_locals: Vec<MirLocal>,
    extra_stmts: Vec<MirStatement>,
) -> (Program, Outcome) {
    let mut interner = Interner::new();
    let mut names = Vec::with_capacity(fields.len());
    for (name, _) in fields {
        names.push(interner.intern(name));
    }
    let s_def = DefId(9900);
    let s_t = MirType::semantic(types.intern(Type::Struct(s_def)));
    let void_t = MirType::semantic(types.primitive(Primitive::Void));
    let mut locals = vec![local(0, s_t)];
    locals.extend(extra_locals);

    let named = init_order
        .iter()
        .map(|&idx| MirNamedOperand {
            name: names[idx],
            value: init_vals[idx].clone(),
        })
        .collect();
    let mut stmts = extra_stmts;
    stmts.push(construct(
        place(0),
        MirAggregate {
            kind: MirAggregateKind::Struct(s_def),
            ty: s_t,
            fields: MirAggregateFields::Named(named),
        },
    ));
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let field_map = ctx.struct_fields.entry(s_def).or_default();
    for (sym, (_, ty)) in names.iter().zip(fields.iter()) {
        field_map.insert(*sym, *ty);
    }
    ctx.struct_field_order.insert(s_def, names);

    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals,
            temps: vec![],
            blocks: vec![blk(0, stmts, ret_none())],
            return_ty: void_t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let mut host = GraphHost::default();
    roundtrip_and_run(prog, ctx, &[Scalar::Ptr(1)], &mut host)
}

#[test]
fn boxed_struct_dense_skips_memzero_in_any_field_order() {
    let mut types = TypeTable::new();
    let i64_t = i64_ty(&mut types);
    for order in [&[0, 1][..], &[1, 0][..]] {
        let mut interner = Interner::new();
        let f_x = interner.intern("x");
        let f_y = interner.intern("y");
        let s_def = DefId(9901);
        let s_t = MirType::semantic(types.intern(Type::Struct(s_def)));
        let named = order
            .iter()
            .map(|&idx| {
                let (name, val) = if idx == 0 { (f_x, 11) } else { (f_y, 31) };
                MirNamedOperand {
                    name,
                    value: MirOperand::Constant(MirConstant::Int(val)),
                }
            })
            .collect();
        let prog = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![local(0, s_t), local(1, i64_t)],
                temps: vec![],
                blocks: vec![blk(
                    0,
                    vec![
                        construct(
                            place(0),
                            MirAggregate {
                                kind: MirAggregateKind::Struct(s_def),
                                ty: s_t,
                                fields: MirAggregateFields::Named(named),
                            },
                        ),
                        assign(
                            place(1),
                            0,
                            MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(proj(0, vec![MirProjection::Field(f_x)])),
                                rhs: MirOperand::Place(proj(0, vec![MirProjection::Field(f_y)])),
                            },
                            i64_t,
                        ),
                    ],
                    ret(1),
                )],
                return_ty: i64_t,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            }],
        };
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx.struct_fields
            .entry(s_def)
            .or_default()
            .insert(f_x, i64_t);
        ctx.struct_fields
            .entry(s_def)
            .or_default()
            .insert(f_y, i64_t);
        ctx.struct_field_order.insert(s_def, vec![f_x, f_y]);

        let mut host = GraphHost::default();
        let (lir, out) = roundtrip_and_run(prog, ctx, &[Scalar::Ptr(1)], &mut host);
        assert_eq!(
            count_mem_zero(&lir),
            0,
            "dense boxed struct must skip memzero"
        );
        assert_eq!(out, Outcome::Returned(vec![Scalar::I64(42)]));
    }
}

#[test]
fn boxed_struct_padded_and_zst_keep_memzero() {
    // 1. Interior padding: { flag: bool, x: i64 } (1 B + 7 B pad + 8 B = 16 B)
    let mut types = TypeTable::new();
    let i64_t = i64_ty(&mut types);
    let bool_t = bool_ty(&mut types);
    let (lir, _) = lower_boxed_struct_fixture(
        &mut types,
        &[("flag", bool_t), ("x", i64_t)],
        &[0, 1],
        vec![
            MirOperand::Constant(MirConstant::Bool(true)),
            MirOperand::Constant(MirConstant::Int(7)),
        ],
        vec![],
        vec![],
    );
    assert_eq!(
        count_mem_zero(&lir),
        1,
        "interior-padded struct must emit memzero"
    );

    // 2. Tail padding: { x: i64, flag: bool } (8 B + 1 B + 7 B pad = 16 B)
    let (lir, _) = lower_boxed_struct_fixture(
        &mut types,
        &[("x", i64_t), ("flag", bool_t)],
        &[0, 1],
        vec![
            MirOperand::Constant(MirConstant::Int(7)),
            MirOperand::Constant(MirConstant::Bool(true)),
        ],
        vec![],
        vec![],
    );
    assert_eq!(
        count_mem_zero(&lir),
        1,
        "tail-padded struct must emit memzero"
    );

    // 3. ZST: {} (layout.size == 0, uses static readonly 1-byte zero sentinel)
    let (lir, _) = lower_boxed_struct_fixture(&mut types, &[], &[], vec![], vec![], vec![]);
    assert_eq!(
        count_mem_zero(&lir),
        0,
        "ZST boxed struct uses a static zero sentinel and must not emit memzero"
    );
    assert!(
        lir.data.iter().any(|d| d.readonly && d.bytes == [0]),
        "ZST boxed struct must reference a readonly 1-byte zero sentinel"
    );
}

#[test]
fn boxed_struct_nested_physical_dense_vs_padded_and_option() {
    let mut types = TypeTable::new();
    let i64_t = i64_ty(&mut types);
    let bool_t = bool_ty(&mut types);
    let dense_tuple_t = MirType::semantic(
        types.intern(Type::Tuple(vec![i64_t.semantic_id(), i64_t.semantic_id()])),
    );
    let padded_tuple_t = MirType::semantic(
        types.intern(Type::Tuple(vec![bool_t.semantic_id(), i64_t.semantic_id()])),
    );
    let opt_i64_t = MirType::semantic(types.intern(Type::Option(i64_t.semantic_id())));

    // Nested dense tuple (i64, i64) covers all 16 bytes -> 0 memzero.
    let dense_tuple_ctor = construct(
        place(1),
        MirAggregate {
            kind: MirAggregateKind::Tuple,
            ty: dense_tuple_t,
            fields: MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(10))),
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(32))),
            ]),
        },
    );
    let (lir, _) = lower_boxed_struct_fixture(
        &mut types,
        &[("pair", dense_tuple_t)],
        &[0],
        vec![MirOperand::Place(place(1))],
        vec![local(1, dense_tuple_t)],
        vec![dense_tuple_ctor],
    );
    assert_eq!(
        count_mem_zero(&lir),
        0,
        "boxed struct with dense nested tuple must skip memzero"
    );

    // Nested padded tuple (bool, i64) has 7 bytes of inner padding -> keeps memzero.
    let padded_tuple_ctor = construct(
        place(1),
        MirAggregate {
            kind: MirAggregateKind::Tuple,
            ty: padded_tuple_t,
            fields: MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Bool(true))),
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(32))),
            ]),
        },
    );
    let (lir, _) = lower_boxed_struct_fixture(
        &mut types,
        &[("pair", padded_tuple_t)],
        &[0],
        vec![MirOperand::Place(place(1))],
        vec![local(1, padded_tuple_t)],
        vec![padded_tuple_ctor],
    );
    assert_eq!(
        count_mem_zero(&lir),
        1,
        "boxed struct with padded nested tuple must emit memzero"
    );

    // Option<i64> field has tag padding -> keeps memzero.
    let (lir, _) = lower_boxed_struct_fixture(
        &mut types,
        &[("opt", opt_i64_t)],
        &[0],
        vec![MirOperand::Constant(MirConstant::Nil)],
        vec![],
        vec![],
    );
    assert!(
        count_mem_zero(&lir) >= 1,
        "boxed struct with Option field must emit memzero"
    );
}

#[test]
fn layout_coverage_helper_checks_duplicates_missing_nested_structs_and_wide_limbs() {
    use crate::layout::{FieldLayout, PhysicalLayout, UnionMemberLayout, VariantLayout};
    let mut interner = Interner::new();
    let f_a = interner.intern("a");
    let f_b = interner.intern("b");
    let i64_repr = ValueRepr::Scalar(ScalarInfo {
        ty: Ty::I64,
        policy: ScalarPolicy::TrappingSigned,
        bit_width: 64,
    });
    let i8_repr = ValueRepr::Scalar(ScalarInfo {
        ty: Ty::I8,
        policy: ScalarPolicy::Bool,
        bit_width: 1,
    });
    let dense_fields = vec![
        FieldLayout {
            name: f_a,
            offset: 0,
            repr: i64_repr.clone(),
        },
        FieldLayout {
            name: f_b,
            offset: 8,
            repr: i64_repr.clone(),
        },
    ];
    let dense_layout = PhysicalLayout {
        size: 16,
        align: 8,
        kind: AggregateLayoutKind::Struct {
            def: DefId(1),
            fields: dense_fields.clone(),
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
    assert!(super::named_fields_cover_layout(
        &dense_layout,
        &dense_fields,
        &[op_b.clone(), op_a.clone()],
    ));
    // Missing field `b`
    assert!(!super::named_fields_cover_layout(
        &dense_layout,
        &dense_fields,
        &[op_a.clone()],
    ));
    // Duplicate field `a`
    assert!(!super::named_fields_cover_layout(
        &dense_layout,
        &dense_fields,
        &[op_a.clone(), op_a, op_b],
    ));

    // Nested dense vs nested padded physical struct.
    assert!(super::physical_fully_covers_bytes(&dense_layout));
    let padded_layout = PhysicalLayout {
        size: 16,
        align: 8,
        kind: AggregateLayoutKind::Struct {
            def: DefId(2),
            fields: vec![
                FieldLayout {
                    name: f_a,
                    offset: 0,
                    repr: i8_repr.clone(),
                },
                FieldLayout {
                    name: f_b,
                    offset: 8,
                    repr: i64_repr.clone(),
                },
            ],
        },
    };
    assert!(!super::physical_fully_covers_bytes(&padded_layout));

    // WideLimbs: packed 8-byte header + 4 * 8-byte limbs = 40 bytes.
    let wide_ok =
        crate::wide::wide_limbs_layout(256, true, false, crate::wide::WideIntPolicy::Trapping);
    assert!(super::physical_fully_covers_bytes(&wide_ok));
    let mut wide_bad = wide_ok;
    wide_bad.size += 8;
    assert!(!super::physical_fully_covers_bytes(&wide_bad));

    // Enum, Union, and BoundedArray stay conservative (keep memzero).
    let enum_layout = PhysicalLayout {
        size: 16,
        align: 8,
        kind: AggregateLayoutKind::Enum {
            def: DefId(3),
            payload_offset: 8,
            variants: vec![VariantLayout {
                def: DefId(4),
                tag: 0,
                fields: vec![],
            }],
        },
    };
    assert!(!super::physical_fully_covers_bytes(&enum_layout));
    let union_layout = PhysicalLayout {
        size: 16,
        align: 8,
        kind: AggregateLayoutKind::Union {
            payload_offset: 8,
            members: vec![UnionMemberLayout {
                ty: None,
                tag: 0,
                repr: i8_repr,
            }],
        },
    };
    assert!(!super::physical_fully_covers_bytes(&union_layout));
    let bounded_layout = PhysicalLayout {
        size: 24,
        align: 8,
        kind: AggregateLayoutKind::BoundedArray {
            elem: Box::new(i64_repr),
            capacity: 2,
            elem_stride: 8,
            data_offset: 8,
        },
    };
    assert!(!super::physical_fully_covers_bytes(&bounded_layout));
}

#[test]
fn boxed_zero_field_struct_uses_static_sentinel_without_arena_alloc() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let unit_def = DefId(9099);
    let unit_ty = MirType::semantic(types.intern(Type::Struct(unit_def)));
    let bool_t = bool_ty(&mut types);

    let main_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![local(1, unit_ty), local(2, unit_ty), local(3, bool_t)],
        temps: vec![],
        blocks: vec![blk(
            0,
            vec![
                construct(
                    place(1),
                    MirAggregate {
                        kind: MirAggregateKind::Struct(unit_def),
                        ty: unit_ty,
                        fields: MirAggregateFields::Named(vec![]),
                    },
                ),
                construct(
                    place(2),
                    MirAggregate {
                        kind: MirAggregateKind::Struct(unit_def),
                        ty: unit_ty,
                        fields: MirAggregateFields::Named(vec![]),
                    },
                ),
                assign(
                    place(3),
                    2,
                    MirValueKind::Binary {
                        op: MirBinOp::Eq,
                        lhs: MirOperand::Place(place(1)),
                        rhs: MirOperand::Place(place(2)),
                    },
                    bool_t,
                ),
            ],
            ret(3),
        )],
        return_ty: bool_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.struct_fields.entry(unit_def).or_default();
    ctx.struct_field_order.insert(unit_def, vec![]);

    let mut host = GraphHost::default();
    let (lir, out) = roundtrip_and_run(
        MirProgram {
            functions: vec![main_fn],
        },
        ctx,
        &[Scalar::Ptr(1)],
        &mut host,
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::I8(1)]));
    assert_eq!(
        host.arena_allocs, 0,
        "zero-field boxed struct must not allocate 1-byte arena slot"
    );
    assert!(
        lir.data.iter().any(|d| d.readonly && d.bytes == [0]),
        "expected static readonly 1-byte zero sentinel in program data"
    );
}
