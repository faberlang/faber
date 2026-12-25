//! Decoded-LIR oracle tests for `MirOptionOp::Chain` (`option-chain`) and exact
//! mixed integer/float comparisons (`lower_int_float_cmp`).

use crate::{LowerError, lower_program};
use radix_abi::{
    SYMBOL_ARENA_ALLOC, SYMBOL_ARRAY_GET, SYMBOL_ARRAY_LENGTH, SYMBOL_ARRAY_NEW, SYMBOL_ARRAY_PUSH,
    SYMBOL_INF_BINARY, SYMBOL_INF_FLOAT_COMPARE, SYMBOL_INF_INT, SYMBOL_INF_SHIFT, SYMBOL_INF_WIDE,
    SYMBOL_INT_FLOAT_COMPARE, SYMBOL_MAP_CONTAINS, SYMBOL_MAP_GET, SYMBOL_MAP_NEW, SYMBOL_MAP_PUT,
    SYMBOL_TEXT_FROM_ASCII,
};
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_lir::semantics::Scalar;
use radix_lir::{FuncId, Import, TrapKind, sexp, validate};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirCallee, MirClosureEnvironment, MirClosureEnvironmentId, MirClosureValue,
    MirConstant, MirFunction, MirFunctionId, MirInterner, MirKeyValueOperand, MirLocal, MirLocalId,
    MirNamedOperand, MirOperand, MirOptionChainLink, MirOptionOp, MirOptionUnwrapMode, MirParam,
    MirParamMode, MirPlace, MirProgram, MirStatement, MirStatementKind, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId, MirValueKind,
    ValidatedMir,
};
use radix_types::{
    FuncSig, IndexExpr, NumericWidth, ParamType, Primitive, SemanticParamMode, Type, TypeTable,
};
use std::collections::HashMap;

fn span() -> Span {
    Span::default()
}

fn place(id: u32) -> MirPlace {
    MirPlace::local(MirLocalId(id))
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

fn assign(dst: MirPlace, value: MirValue) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign { place: dst, value },
        span: span(),
    }
}

fn assign_op(dst: u32, vid: u32, ty: MirType, op: MirOperand) -> MirStatement {
    assign(
        place(dst),
        MirValue {
            id: MirValueId(vid),
            kind: MirValueKind::Operand(op),
            ty,
            span: span(),
        },
    )
}

fn block(id: u32, statements: Vec<MirStatement>, terminator: MirTerminator) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator,
        span: span(),
    }
}

fn goto(id: u32) -> MirTerminator {
    MirTerminator {
        kind: MirTerminatorKind::Goto(MirBlockId(id)),
        span: span(),
    }
}

fn branch(cond: u32, then_id: u32, else_id: u32) -> MirTerminator {
    MirTerminator {
        kind: MirTerminatorKind::Branch {
            condition: MirOperand::Place(place(cond)),
            then_block: MirBlockId(then_id),
            else_block: MirBlockId(else_id),
        },
        span: span(),
    }
}

fn ret(local_id: u32) -> MirTerminator {
    MirTerminator {
        kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(local_id)))),
        span: span(),
    }
}

fn make_fn(
    id: u32,
    source: Option<DefId>,
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    blocks: Vec<MirBlock>,
    return_ty: MirType,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(id),
        source,
        name: None,
        params,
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

fn i32_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32)))
}

fn i64_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64)))
}

fn u64_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)))
}

fn i128_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    )))
}

fn u128_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(128),
    )))
}

fn f32_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32)))
}

fn f64_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F64)))
}

fn bool_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.primitive(Primitive::Bool))
}

/// Deterministic `RuntimeHost` covering arena, arrays, maps, and exact int/inf-vs-float compares.
struct ChainAndCmpHost {
    next_array: u64,
    arrays: HashMap<u64, Vec<i64>>,
    next_map: u64,
    maps: HashMap<u64, HashMap<i64, i64>>,
    next_inf: u64,
    infs: HashMap<u64, (bool, u128)>,
    map_get_calls: usize,
    array_get_calls: usize,
    text_from_ascii_calls: usize,
    next_text: u64,
}

impl ChainAndCmpHost {
    fn new() -> Self {
        Self {
            next_array: 0x20_000,
            arrays: HashMap::new(),
            next_map: 0x30_000,
            maps: HashMap::new(),
            next_inf: 0x40_000,
            infs: HashMap::new(),
            map_get_calls: 0,
            array_get_calls: 0,
            text_from_ascii_calls: 0,
            next_text: 0x50_000,
        }
    }

    fn alloc_inf(&mut self, neg: bool, mag: u128) -> u64 {
        let h = self.next_inf;
        self.next_inf += 16;
        self.infs.insert(h, (neg, mag));
        h
    }
}

/// Exact comparison of signed magnitude `(negative, abs_val)` against `f64`.
/// Returns `-1`, `0`, `1`, or `2` (NaN).
fn cmp_mag_f64(negative: bool, mag: u128, float: f64) -> i32 {
    if float.is_nan() {
        return 2;
    }
    if float.is_infinite() {
        return if float.is_sign_positive() { -1 } else { 1 };
    }
    let abs_f = float.abs();
    let f_neg = float.is_sign_negative() && abs_f > 0.0;
    if negative && !f_neg {
        return if mag == 0 && abs_f == 0.0 { 0 } else { -1 };
    }
    if !negative && f_neg {
        return if mag == 0 && abs_f == 0.0 { 0 } else { 1 };
    }
    const TWO_128: f64 = 340_282_366_920_938_463_463_374_607_431_768_211_456.0;
    let mag_ord = if abs_f >= TWO_128 {
        std::cmp::Ordering::Less
    } else {
        let floor = abs_f.floor();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let whole = floor as u128;
        match mag.cmp(&whole) {
            std::cmp::Ordering::Less => std::cmp::Ordering::Less,
            std::cmp::Ordering::Greater => std::cmp::Ordering::Greater,
            std::cmp::Ordering::Equal => {
                if abs_f > floor {
                    std::cmp::Ordering::Less
                } else {
                    std::cmp::Ordering::Equal
                }
            }
        }
    };
    let ord = if negative { mag_ord.reverse() } else { mag_ord };
    match ord {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

fn cmp_i64_f64(int: i64, float: f64) -> i32 {
    if float.is_nan() {
        return 2;
    }
    let mag = i128::from(int).unsigned_abs();
    cmp_mag_f64(int < 0, mag, float)
}

impl RuntimeHost for ChainAndCmpHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        memory: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        let Some((Scalar::Ptr(_arena), rest)) = args.split_first() else {
            return Err(TrapKind::ProgramLogic);
        };
        match import.name.as_str() {
            SYMBOL_ARENA_ALLOC => {
                let [Scalar::I64(size), Scalar::I64(align)] = *rest else {
                    return Err(TrapKind::ProgramLogic);
                };
                let sz = usize::try_from(size.max(1)).unwrap_or(1);
                let al = usize::try_from(align.max(1)).unwrap_or(1);
                Ok(Some(Scalar::Ptr(memory.alloc_bytes(sz, al))))
            }
            SYMBOL_ARRAY_NEW => {
                let h = self.next_array;
                self.next_array += 16;
                self.arrays.insert(h, Vec::new());
                Ok(Some(Scalar::Ptr(h)))
            }
            SYMBOL_ARRAY_PUSH => {
                let [Scalar::Ptr(h), Scalar::I64(v)] = *rest else {
                    return Err(TrapKind::ProgramLogic);
                };
                self.arrays
                    .get_mut(&h)
                    .ok_or(TrapKind::ProgramLogic)?
                    .push(v);
                Ok(Some(Scalar::Ptr(h)))
            }
            SYMBOL_ARRAY_LENGTH => {
                let [Scalar::Ptr(h)] = *rest else {
                    return Err(TrapKind::ProgramLogic);
                };
                let len = self.arrays.get(&h).ok_or(TrapKind::ProgramLogic)?.len();
                Ok(Some(Scalar::I64(len as i64)))
            }
            SYMBOL_ARRAY_GET => {
                self.array_get_calls += 1;
                let [Scalar::Ptr(h), Scalar::I64(idx)] = *rest else {
                    return Err(TrapKind::ProgramLogic);
                };
                let arr = self.arrays.get(&h).ok_or(TrapKind::ProgramLogic)?;
                let i = usize::try_from(idx).map_err(|_| TrapKind::IndexOutOfBounds)?;
                Ok(Some(Scalar::I64(
                    *arr.get(i).ok_or(TrapKind::IndexOutOfBounds)?,
                )))
            }
            SYMBOL_MAP_NEW => {
                let h = self.next_map;
                self.next_map += 16;
                self.maps.insert(h, HashMap::new());
                Ok(Some(Scalar::Ptr(h)))
            }
            SYMBOL_MAP_PUT => {
                let [Scalar::Ptr(h), Scalar::I64(k), Scalar::I64(v)] = *rest else {
                    return Err(TrapKind::ProgramLogic);
                };
                self.maps
                    .get_mut(&h)
                    .ok_or(TrapKind::ProgramLogic)?
                    .insert(k, v);
                Ok(Some(Scalar::Ptr(h)))
            }
            SYMBOL_MAP_CONTAINS => {
                let [Scalar::Ptr(h), Scalar::I64(k)] = *rest else {
                    return Err(TrapKind::ProgramLogic);
                };
                let found = self
                    .maps
                    .get(&h)
                    .ok_or(TrapKind::ProgramLogic)?
                    .contains_key(&k);
                Ok(Some(Scalar::I8(i8::from(found))))
            }
            SYMBOL_MAP_GET => {
                self.map_get_calls += 1;
                let [Scalar::Ptr(h), Scalar::I64(k)] = *rest else {
                    return Err(TrapKind::ProgramLogic);
                };
                let val = *self
                    .maps
                    .get(&h)
                    .ok_or(TrapKind::ProgramLogic)?
                    .get(&k)
                    .ok_or(TrapKind::ProgramLogic)?;
                Ok(Some(Scalar::I64(val)))
            }
            SYMBOL_INT_FLOAT_COMPARE => {
                let [Scalar::I64(i), Scalar::F64(f)] = *rest else {
                    return Err(TrapKind::ProgramLogic);
                };
                Ok(Some(Scalar::I32(cmp_i64_f64(i, f))))
            }
            SYMBOL_INF_INT => {
                let [Scalar::I64(v)] = *rest else {
                    return Err(TrapKind::ProgramLogic);
                };
                let mag = i128::from(v).unsigned_abs();
                Ok(Some(Scalar::Ptr(self.alloc_inf(v < 0, mag))))
            }
            SYMBOL_INF_WIDE => {
                let [Scalar::I64(lo), Scalar::I64(hi)] = *rest else {
                    return Err(TrapKind::ProgramLogic);
                };
                let joined = ((i128::from(hi as u64)) << 64) | i128::from(lo as u64);
                Ok(Some(Scalar::Ptr(
                    self.alloc_inf(joined < 0, joined.unsigned_abs()),
                )))
            }
            SYMBOL_INF_SHIFT => {
                let [Scalar::Ptr(vh), Scalar::Ptr(ch), Scalar::I32(dir)] = *rest else {
                    return Err(TrapKind::ProgramLogic);
                };
                let &(vneg, vmag) = self.infs.get(&vh).ok_or(TrapKind::ProgramLogic)?;
                let &(_, cmag) = self.infs.get(&ch).ok_or(TrapKind::ProgramLogic)?;
                assert_eq!(dir, 0);
                Ok(Some(Scalar::Ptr(
                    self.alloc_inf(vneg, vmag << (cmag as u32)),
                )))
            }
            SYMBOL_INF_BINARY => {
                let [Scalar::Ptr(lh), Scalar::Ptr(rh), Scalar::I32(op)] = *rest else {
                    return Err(TrapKind::ProgramLogic);
                };
                assert_eq!(op, 0);
                let &(ln, lm) = self.infs.get(&lh).ok_or(TrapKind::ProgramLogic)?;
                let &(rn, rm) = self.infs.get(&rh).ok_or(TrapKind::ProgramLogic)?;
                assert!(!ln && !rn);
                Ok(Some(Scalar::Ptr(self.alloc_inf(false, lm + rm))))
            }
            SYMBOL_TEXT_FROM_ASCII => {
                self.text_from_ascii_calls += 1;
                let [_ascii] = *rest else {
                    return Err(TrapKind::ProgramLogic);
                };
                // Return a deterministic canonical Text handle for this test.
                let h = self.next_text;
                Ok(Some(Scalar::Ptr(h)))
            }
            SYMBOL_INF_FLOAT_COMPARE => {
                let [Scalar::Ptr(ih), Scalar::F64(f)] = *rest else {
                    return Err(TrapKind::ProgramLogic);
                };
                let &(neg, mag) = self.infs.get(&ih).ok_or(TrapKind::ProgramLogic)?;
                Ok(Some(Scalar::I32(cmp_mag_f64(neg, mag, f))))
            }
            other => panic!("unexpected import in ChainAndCmpHost: {other}"),
        }
    }
}

fn eval_decoded_ctx(
    program: MirProgram,
    ctx: MirValidationContext<'_>,
    args: &[Scalar],
) -> (Outcome, ChainAndCmpHost) {
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("LIR lowers");
    let enc1 = sexp::encode(&lir).to_string_pretty();
    let decoded = sexp::decode(&enc1).expect("LIR decode");
    let enc2 = sexp::encode(&decoded).to_string_pretty();
    assert_eq!(enc1, enc2, "LIR sexp roundtrip must be idempotent");
    let checked = validate(&decoded).expect("decoded LIR validates");
    let mut host = ChainAndCmpHost::new();
    let mut call_args = Vec::with_capacity(args.len() + 1);
    call_args.push(Scalar::Ptr(0));
    call_args.extend_from_slice(args);
    let out = run(&checked, FuncId(0), &call_args, &mut host).expect("oracle run");
    (out, host)
}

fn eval_decoded(
    program: MirProgram,
    types: &TypeTable,
    interner: &Interner,
    args: &[Scalar],
) -> (Outcome, ChainAndCmpHost) {
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(interner);
    eval_decoded_ctx(program, ctx, args)
}

fn register_struct(ctx: &mut MirValidationContext<'_>, def: DefId, fields: Vec<(Symbol, MirType)>) {
    ctx.struct_field_order
        .insert(def, fields.iter().map(|(s, _)| *s).collect());
    ctx.struct_fields.insert(def, fields.into_iter().collect());
}

#[test]
fn option_chain_field_inline_record_and_boxed_struct() {
    let mut interner = Interner::new();
    let k_x: Symbol = interner.intern("x");
    let k_next: Symbol = interner.intern("next");
    let mut types = TypeTable::new();
    let i64t = i64_ty(&mut types);
    let bty = bool_ty(&mut types);
    let opt_i64 = MirType::semantic(types.intern(Type::Option(i64t.semantic_id())));

    // 1. Inline Struct & Record.
    let s_def = DefId(10);
    let s_ty_id = types.intern(Type::Struct(s_def));
    let s_ty = MirType::semantic(s_ty_id);
    let opt_s = MirType::semantic(types.intern(Type::Option(s_ty_id)));
    let rec_ty_id = types.intern(Type::Record(
        vec![(k_x, i64t.semantic_id())].into_iter().collect(),
    ));
    let rec_ty = MirType::semantic(rec_ty_id);
    let opt_rec = MirType::semantic(types.intern(Type::Option(rec_ty_id)));

    for (agg_kind, agg_ty, opt_agg) in [
        (MirAggregateKind::Struct(s_def), s_ty, opt_s),
        (MirAggregateKind::Record, rec_ty, opt_rec),
    ] {
        let prog = MirProgram {
            functions: vec![make_fn(
                0,
                None,
                vec![param(0, bty)],
                vec![
                    local(0, bty),
                    local(1, agg_ty),
                    local(2, opt_agg),
                    local(3, opt_i64),
                    local(4, i64t),
                ],
                vec![
                    block(0, vec![], branch(0, 1, 2)),
                    block(
                        1,
                        vec![
                            MirStatement {
                                kind: MirStatementKind::Construct {
                                    destination: place(1),
                                    aggregate: MirAggregate {
                                        kind: agg_kind,
                                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                            name: k_x,
                                            value: MirOperand::Constant(MirConstant::Int(42)),
                                        }]),
                                        ty: agg_ty,
                                    },
                                },
                                span: span(),
                            },
                            assign(
                                place(2),
                                MirValue {
                                    id: MirValueId(0),
                                    kind: MirValueKind::Option(MirOptionOp::Some(
                                        MirOperand::Place(place(1)),
                                    )),
                                    ty: opt_agg,
                                    span: span(),
                                },
                            ),
                            assign(
                                place(3),
                                MirValue {
                                    id: MirValueId(1),
                                    kind: MirValueKind::Option(MirOptionOp::Chain {
                                        base: MirOperand::Place(place(2)),
                                        link: MirOptionChainLink::Field(k_x),
                                    }),
                                    ty: opt_i64,
                                    span: span(),
                                },
                            ),
                        ],
                        goto(3),
                    ),
                    block(
                        2,
                        vec![
                            assign(
                                place(2),
                                MirValue {
                                    id: MirValueId(2),
                                    kind: MirValueKind::Option(MirOptionOp::None),
                                    ty: opt_agg,
                                    span: span(),
                                },
                            ),
                            assign(
                                place(3),
                                MirValue {
                                    id: MirValueId(3),
                                    kind: MirValueKind::Option(MirOptionOp::Chain {
                                        base: MirOperand::Place(place(2)),
                                        link: MirOptionChainLink::Field(k_x),
                                    }),
                                    ty: opt_i64,
                                    span: span(),
                                },
                            ),
                        ],
                        goto(3),
                    ),
                    block(
                        3,
                        vec![assign(
                            place(4),
                            MirValue {
                                id: MirValueId(4),
                                kind: MirValueKind::Option(MirOptionOp::Coalesce {
                                    value: MirOperand::Place(place(3)),
                                    fallback: MirOperand::Constant(MirConstant::Int(-1)),
                                }),
                                ty: i64t,
                                span: span(),
                            },
                        )],
                        ret(4),
                    ),
                ],
                i64t,
            )],
        };
        let mut ctx_some = MirValidationContext::new(&types);
        ctx_some.interner = MirInterner::Borrowed(&interner);
        register_struct(&mut ctx_some, s_def, vec![(k_x, i64t)]);
        assert_eq!(
            eval_decoded_ctx(prog.clone(), ctx_some, &[Scalar::I8(1)]).0,
            Outcome::Returned(vec![Scalar::I64(42)])
        );

        let mut ctx_none = MirValidationContext::new(&types);
        ctx_none.interner = MirInterner::Borrowed(&interner);
        register_struct(&mut ctx_none, s_def, vec![(k_x, i64t)]);
        assert_eq!(
            eval_decoded_ctx(prog, ctx_none, &[Scalar::I8(0)]).0,
            Outcome::Returned(vec![Scalar::I64(-1)])
        );
    }

    // 2. Recursive BoxedStruct: Node { x: i64, next: Option<Node> }, chain opt_node?.x ?? -1.
    let node_def = DefId(11);
    let node_ty_id = types.intern(Type::Struct(node_def));
    let node_ty = MirType::semantic(node_ty_id);
    let opt_node = MirType::semantic(types.intern(Type::Option(node_ty_id)));
    let prog = MirProgram {
        functions: vec![make_fn(
            0,
            None,
            vec![],
            vec![
                local(0, node_ty),
                local(1, opt_node),
                local(2, opt_i64),
                local(3, i64t),
                local(4, opt_node),
            ],
            vec![block(
                0,
                vec![
                    assign(
                        place(1),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Option(MirOptionOp::None),
                            ty: opt_node,
                            span: span(),
                        },
                    ),
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: place(0),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Struct(node_def),
                                fields: MirAggregateFields::Named(vec![
                                    MirNamedOperand {
                                        name: k_x,
                                        value: MirOperand::Constant(MirConstant::Int(99)),
                                    },
                                    MirNamedOperand {
                                        name: k_next,
                                        value: MirOperand::Place(place(1)),
                                    },
                                ]),
                                ty: node_ty,
                            },
                        },
                        span: span(),
                    },
                    assign(
                        place(4),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Option(MirOptionOp::Some(MirOperand::Place(
                                place(0),
                            ))),
                            ty: opt_node,
                            span: span(),
                        },
                    ),
                    assign(
                        place(2),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Option(MirOptionOp::Chain {
                                base: MirOperand::Place(place(4)),
                                link: MirOptionChainLink::Field(k_x),
                            }),
                            ty: opt_i64,
                            span: span(),
                        },
                    ),
                    assign(
                        place(3),
                        MirValue {
                            id: MirValueId(3),
                            kind: MirValueKind::Option(MirOptionOp::Coalesce {
                                value: MirOperand::Place(place(2)),
                                fallback: MirOperand::Constant(MirConstant::Int(-1)),
                            }),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                ],
                ret(3),
            )],
            i64t,
        )],
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    register_struct(&mut ctx, node_def, vec![(k_x, i64t), (k_next, opt_node)]);
    assert_eq!(
        eval_decoded_ctx(prog, ctx, &[]).0,
        Outcome::Returned(vec![Scalar::I64(99)])
    );
}

#[test]
fn option_chain_variant_field_ok_absent_and_wrong_variant_traps() {
    let mut interner = Interner::new();
    let k_val = interner.intern("val");
    let mut types = TypeTable::new();
    let i64t = i64_ty(&mut types);
    let bty = bool_ty(&mut types);
    let opt_i64 = MirType::semantic(types.intern(Type::Option(i64t.semantic_id())));
    let enum_def = DefId(20);
    let va = DefId(21);
    let vb = DefId(22);
    let enum_ty_id = types.intern(Type::Enum(enum_def));
    let enum_ty = MirType::semantic(enum_ty_id);
    let opt_enum = MirType::semantic(types.intern(Type::Option(enum_ty_id)));

    // mode: 0 = None, 1 = Some(A(77)), 2 = Some(B)
    let prog = MirProgram {
        functions: vec![make_fn(
            0,
            None,
            vec![param(0, i64t)],
            vec![
                local(0, i64t),
                local(1, enum_ty),
                local(2, opt_enum),
                local(3, opt_i64),
                local(4, i64t),
                local(5, bty),
                local(6, bty),
            ],
            vec![
                block(
                    0,
                    vec![assign(
                        place(5),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Eq,
                                lhs: MirOperand::Place(place(0)),
                                rhs: MirOperand::Constant(MirConstant::Int(0)),
                            },
                            ty: bty,
                            span: span(),
                        },
                    )],
                    branch(5, 1, 2),
                ),
                block(
                    1,
                    vec![assign(
                        place(2),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Option(MirOptionOp::None),
                            ty: opt_enum,
                            span: span(),
                        },
                    )],
                    goto(5),
                ),
                block(
                    2,
                    vec![assign(
                        place(6),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Eq,
                                lhs: MirOperand::Place(place(0)),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty: bty,
                            span: span(),
                        },
                    )],
                    branch(6, 3, 4),
                ),
                block(
                    3,
                    vec![
                        MirStatement {
                            kind: MirStatementKind::Construct {
                                destination: place(1),
                                aggregate: MirAggregate {
                                    kind: MirAggregateKind::EnumVariant(va),
                                    fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                        name: k_val,
                                        value: MirOperand::Constant(MirConstant::Int(77)),
                                    }]),
                                    ty: enum_ty,
                                },
                            },
                            span: span(),
                        },
                        assign(
                            place(2),
                            MirValue {
                                id: MirValueId(3),
                                kind: MirValueKind::Option(MirOptionOp::Some(MirOperand::Place(
                                    place(1),
                                ))),
                                ty: opt_enum,
                                span: span(),
                            },
                        ),
                    ],
                    goto(5),
                ),
                block(
                    4,
                    vec![
                        MirStatement {
                            kind: MirStatementKind::Construct {
                                destination: place(1),
                                aggregate: MirAggregate {
                                    kind: MirAggregateKind::EnumVariant(vb),
                                    fields: MirAggregateFields::Ordered(vec![]),
                                    ty: enum_ty,
                                },
                            },
                            span: span(),
                        },
                        assign(
                            place(2),
                            MirValue {
                                id: MirValueId(4),
                                kind: MirValueKind::Option(MirOptionOp::Some(MirOperand::Place(
                                    place(1),
                                ))),
                                ty: opt_enum,
                                span: span(),
                            },
                        ),
                    ],
                    goto(5),
                ),
                block(
                    5,
                    vec![
                        assign(
                            place(3),
                            MirValue {
                                id: MirValueId(5),
                                kind: MirValueKind::Option(MirOptionOp::Chain {
                                    base: MirOperand::Place(place(2)),
                                    link: MirOptionChainLink::VariantField {
                                        variant: va,
                                        field: k_val,
                                    },
                                }),
                                ty: opt_i64,
                                span: span(),
                            },
                        ),
                        assign(
                            place(4),
                            MirValue {
                                id: MirValueId(6),
                                kind: MirValueKind::Option(MirOptionOp::Coalesce {
                                    value: MirOperand::Place(place(3)),
                                    fallback: MirOperand::Constant(MirConstant::Int(-1)),
                                }),
                                ty: i64t,
                                span: span(),
                            },
                        ),
                    ],
                    ret(4),
                ),
            ],
            i64t,
        )],
    };

    let make_ctx = || {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx.enum_variants.insert(enum_def, vec![va, vb]);
        ctx.variant_parents.insert(va, enum_def);
        ctx.variant_parents.insert(vb, enum_def);
        ctx.variant_field_order.insert(va, vec![k_val]);
        ctx.variant_fields
            .insert(va, vec![(k_val, i64t)].into_iter().collect());
        ctx.variant_field_order.insert(vb, vec![]);
        ctx.variant_fields.insert(vb, Default::default());
        ctx
    };

    assert_eq!(
        eval_decoded_ctx(prog.clone(), make_ctx(), &[Scalar::I64(0)]).0,
        Outcome::Returned(vec![Scalar::I64(-1)])
    );
    assert_eq!(
        eval_decoded_ctx(prog.clone(), make_ctx(), &[Scalar::I64(1)]).0,
        Outcome::Returned(vec![Scalar::I64(77)])
    );
    assert!(matches!(
        eval_decoded_ctx(prog, make_ctx(), &[Scalar::I64(2)]).0,
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            ..
        }
    ));
}

#[test]
fn option_chain_index_list_bool_oob_negative_and_map() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let i64t = i64_ty(&mut types);
    let bty = bool_ty(&mut types);
    let opt_bool = MirType::semantic(types.intern(Type::Option(bty.semantic_id())));
    let list_bool_ty = MirType::semantic(types.intern(Type::Array(bty.semantic_id())));
    let opt_list_bool = MirType::semantic(types.intern(Type::Option(list_bool_ty.semantic_id())));

    // List<bool> = [false, true]; returns 0 for Some(false), 1 for Some(true), -1 for None.
    let list_prog = MirProgram {
        functions: vec![make_fn(
            0,
            None,
            vec![param(0, i64t)],
            vec![
                local(0, i64t),
                local(1, list_bool_ty),
                local(2, opt_list_bool),
                local(3, opt_bool),
                local(4, bty),
                local(5, i64t),
                local(6, bty),
            ],
            vec![
                block(
                    0,
                    vec![
                        MirStatement {
                            kind: MirStatementKind::Construct {
                                destination: place(1),
                                aggregate: MirAggregate {
                                    kind: MirAggregateKind::Array,
                                    fields: MirAggregateFields::Ordered(vec![
                                        MirAggregateItem::Operand(MirOperand::Constant(
                                            MirConstant::Bool(false),
                                        )),
                                        MirAggregateItem::Operand(MirOperand::Constant(
                                            MirConstant::Bool(true),
                                        )),
                                    ]),
                                    ty: list_bool_ty,
                                },
                            },
                            span: span(),
                        },
                        assign(
                            place(2),
                            MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Option(MirOptionOp::Some(MirOperand::Place(
                                    place(1),
                                ))),
                                ty: opt_list_bool,
                                span: span(),
                            },
                        ),
                        assign(
                            place(3),
                            MirValue {
                                id: MirValueId(1),
                                kind: MirValueKind::Option(MirOptionOp::Chain {
                                    base: MirOperand::Place(place(2)),
                                    link: MirOptionChainLink::Index(MirOperand::Place(place(0))),
                                }),
                                ty: opt_bool,
                                span: span(),
                            },
                        ),
                        assign(
                            place(6),
                            MirValue {
                                id: MirValueId(2),
                                kind: MirValueKind::Option(MirOptionOp::IsNil(MirOperand::Place(
                                    place(3),
                                ))),
                                ty: bty,
                                span: span(),
                            },
                        ),
                    ],
                    branch(6, 1, 2),
                ),
                block(
                    1,
                    vec![assign_op(
                        5,
                        3,
                        i64t,
                        MirOperand::Constant(MirConstant::Int(-1)),
                    )],
                    ret(5),
                ),
                block(
                    2,
                    vec![assign(
                        place(4),
                        MirValue {
                            id: MirValueId(4),
                            kind: MirValueKind::Option(MirOptionOp::Unwrap {
                                value: MirOperand::Place(place(3)),
                                mode: MirOptionUnwrapMode::Assert,
                            }),
                            ty: bty,
                            span: span(),
                        },
                    )],
                    branch(4, 3, 4),
                ),
                block(
                    3,
                    vec![assign_op(
                        5,
                        5,
                        i64t,
                        MirOperand::Constant(MirConstant::Int(1)),
                    )],
                    ret(5),
                ),
                block(
                    4,
                    vec![assign_op(
                        5,
                        6,
                        i64t,
                        MirOperand::Constant(MirConstant::Int(0)),
                    )],
                    ret(5),
                ),
            ],
            i64t,
        )],
    };
    assert_eq!(
        eval_decoded(list_prog.clone(), &types, &interner, &[Scalar::I64(0)]).0,
        Outcome::Returned(vec![Scalar::I64(0)]) // Some(false), NOT None!
    );
    assert_eq!(
        eval_decoded(list_prog.clone(), &types, &interner, &[Scalar::I64(1)]).0,
        Outcome::Returned(vec![Scalar::I64(1)])
    );
    let (roob, h_oob) = eval_decoded(list_prog.clone(), &types, &interner, &[Scalar::I64(2)]);
    assert_eq!(roob, Outcome::Returned(vec![Scalar::I64(-1)]));
    assert_eq!(h_oob.array_get_calls, 0);
    let (rneg, h_neg) = eval_decoded(list_prog, &types, &interner, &[Scalar::I64(-1)]);
    assert_eq!(rneg, Outcome::Returned(vec![Scalar::I64(-1)]));
    assert_eq!(h_neg.array_get_calls, 0);

    // BoundedArray<i64, 3> = [10, 20, 30]
    let cap3 = types.intern_index(IndexExpr::Literal(3));
    let ba_ty = MirType::semantic(types.intern(Type::BoundedArray {
        element: i64t.semantic_id(),
        capacity: cap3,
    }));
    let opt_ba = MirType::semantic(types.intern(Type::Option(ba_ty.semantic_id())));
    let opt_i64 = MirType::semantic(types.intern(Type::Option(i64t.semantic_id())));
    let ba_prog = MirProgram {
        functions: vec![make_fn(
            0,
            None,
            vec![param(0, i64t)],
            vec![
                local(0, i64t),
                local(1, ba_ty),
                local(2, opt_ba),
                local(3, opt_i64),
                local(4, i64t),
            ],
            vec![block(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: place(1),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Array,
                                fields: MirAggregateFields::Ordered(vec![
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(10),
                                    )),
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(20),
                                    )),
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(30),
                                    )),
                                ]),
                                ty: ba_ty,
                            },
                        },
                        span: span(),
                    },
                    assign(
                        place(2),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Option(MirOptionOp::Some(MirOperand::Place(
                                place(1),
                            ))),
                            ty: opt_ba,
                            span: span(),
                        },
                    ),
                    assign(
                        place(3),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Option(MirOptionOp::Chain {
                                base: MirOperand::Place(place(2)),
                                link: MirOptionChainLink::Index(MirOperand::Place(place(0))),
                            }),
                            ty: opt_i64,
                            span: span(),
                        },
                    ),
                    assign(
                        place(4),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Option(MirOptionOp::Coalesce {
                                value: MirOperand::Place(place(3)),
                                fallback: MirOperand::Constant(MirConstant::Int(-1)),
                            }),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                ],
                ret(4),
            )],
            i64t,
        )],
    };
    assert_eq!(
        eval_decoded(ba_prog.clone(), &types, &interner, &[Scalar::I64(1)]).0,
        Outcome::Returned(vec![Scalar::I64(20)])
    );
    assert_eq!(
        eval_decoded(ba_prog.clone(), &types, &interner, &[Scalar::I64(3)]).0,
        Outcome::Returned(vec![Scalar::I64(-1)])
    );
    assert_eq!(
        eval_decoded(ba_prog, &types, &interner, &[Scalar::I64(-1)]).0,
        Outcome::Returned(vec![Scalar::I64(-1)])
    );

    // Map<i64, i64> = { 1: 0, 2: 55 }
    let map_ty = MirType::semantic(types.intern(Type::Map(i64t.semantic_id(), i64t.semantic_id())));
    let opt_map = MirType::semantic(types.intern(Type::Option(map_ty.semantic_id())));
    let map_prog = MirProgram {
        functions: vec![make_fn(
            0,
            None,
            vec![param(0, i64t)],
            vec![
                local(0, i64t),
                local(1, map_ty),
                local(2, opt_map),
                local(3, opt_i64),
                local(4, i64t),
            ],
            vec![block(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: place(1),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Map,
                                fields: MirAggregateFields::Keyed(vec![
                                    MirKeyValueOperand {
                                        key: MirOperand::Constant(MirConstant::Int(1)),
                                        value: MirOperand::Constant(MirConstant::Int(0)),
                                    },
                                    MirKeyValueOperand {
                                        key: MirOperand::Constant(MirConstant::Int(2)),
                                        value: MirOperand::Constant(MirConstant::Int(55)),
                                    },
                                ]),
                                ty: map_ty,
                            },
                        },
                        span: span(),
                    },
                    assign(
                        place(2),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Option(MirOptionOp::Some(MirOperand::Place(
                                place(1),
                            ))),
                            ty: opt_map,
                            span: span(),
                        },
                    ),
                    assign(
                        place(3),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Option(MirOptionOp::Chain {
                                base: MirOperand::Place(place(2)),
                                link: MirOptionChainLink::Index(MirOperand::Place(place(0))),
                            }),
                            ty: opt_i64,
                            span: span(),
                        },
                    ),
                    assign(
                        place(4),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Option(MirOptionOp::Coalesce {
                                value: MirOperand::Place(place(3)),
                                fallback: MirOperand::Constant(MirConstant::Int(-1)),
                            }),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                ],
                ret(4),
            )],
            i64t,
        )],
    };
    assert_eq!(
        eval_decoded(map_prog.clone(), &types, &interner, &[Scalar::I64(1)]).0,
        Outcome::Returned(vec![Scalar::I64(0)])
    );
    assert_eq!(
        eval_decoded(map_prog.clone(), &types, &interner, &[Scalar::I64(2)]).0,
        Outcome::Returned(vec![Scalar::I64(55)])
    );
    let (miss_out, miss_host) = eval_decoded(map_prog, &types, &interner, &[Scalar::I64(9)]);
    assert_eq!(miss_out, Outcome::Returned(vec![Scalar::I64(-1)]));
    assert_eq!(miss_host.map_get_calls, 0);
}

#[test]
fn option_chain_call_direct_closure_and_short_circuits() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let i64t = i64_ty(&mut types);
    let bty = bool_ty(&mut types);
    let opt_i64 = MirType::semantic(types.intern(Type::Option(i64t.semantic_id())));
    let fn_ty_id = types.function(FuncSig {
        type_params: vec![],
        params: vec![ParamType {
            ty: i64t.semantic_id(),
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: i64t.semantic_id(),
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: true,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    let fn_ty = MirType::semantic(fn_ty_id);
    let opt_fn = MirType::semantic(types.intern(Type::Option(fn_ty_id)));
    let env_id = MirClosureEnvironmentId(0);
    let helper_def = DefId(30);

    // Helper fn(1): returns x * 2
    let helper_double = make_fn(
        1,
        Some(helper_def),
        vec![param(0, i64t)],
        vec![local(0, i64t), local(1, i64t)],
        vec![block(
            0,
            vec![assign(
                place(1),
                MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Mul,
                        lhs: MirOperand::Place(place(0)),
                        rhs: MirOperand::Constant(MirConstant::Int(2)),
                    },
                    ty: i64t,
                    span: span(),
                },
            )],
            ret(1),
        )],
        i64t,
    );

    // Closure body fn(2): (env, x) -> x + 100
    let env_ty = MirType::semantic(types.primitive(Primitive::None));
    let closure_body = make_fn(
        2,
        None,
        vec![param(0, env_ty), param(1, i64t)],
        vec![local(0, env_ty), local(1, i64t), local(2, i64t)],
        vec![block(
            0,
            vec![assign(
                place(2),
                MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(place(1)),
                        rhs: MirOperand::Constant(MirConstant::Int(100)),
                    },
                    ty: i64t,
                    span: span(),
                },
            )],
            ret(2),
        )],
        i64t,
    );

    // 1. Direct call via MirCallee::Function & MirCallee::Definition.
    // On Some(21), returns 42; on None, returns -1.
    for callee in [
        MirCallee::Function(MirFunctionId(1)),
        MirCallee::Definition {
            source: helper_def,
            type_args: vec![],
        },
    ] {
        let prog = MirProgram {
            functions: vec![
                make_fn(
                    0,
                    None,
                    vec![param(0, bty)],
                    vec![
                        local(0, bty),
                        local(1, opt_i64),
                        local(2, opt_i64),
                        local(3, i64t),
                    ],
                    vec![
                        block(0, vec![], branch(0, 1, 2)),
                        block(
                            1,
                            vec![assign(
                                place(1),
                                MirValue {
                                    id: MirValueId(0),
                                    kind: MirValueKind::Option(MirOptionOp::Some(
                                        MirOperand::Constant(MirConstant::Int(21)),
                                    )),
                                    ty: opt_i64,
                                    span: span(),
                                },
                            )],
                            goto(3),
                        ),
                        block(
                            2,
                            vec![assign(
                                place(1),
                                MirValue {
                                    id: MirValueId(1),
                                    kind: MirValueKind::Option(MirOptionOp::None),
                                    ty: opt_i64,
                                    span: span(),
                                },
                            )],
                            goto(3),
                        ),
                        block(
                            3,
                            vec![
                                assign(
                                    place(2),
                                    MirValue {
                                        id: MirValueId(2),
                                        kind: MirValueKind::Option(MirOptionOp::Chain {
                                            base: MirOperand::Place(place(1)),
                                            link: MirOptionChainLink::Call {
                                                callee,
                                                args: vec![MirOperand::Constant(MirConstant::Int(
                                                    21,
                                                ))],
                                            },
                                        }),
                                        ty: opt_i64,
                                        span: span(),
                                    },
                                ),
                                assign(
                                    place(3),
                                    MirValue {
                                        id: MirValueId(3),
                                        kind: MirValueKind::Option(MirOptionOp::Coalesce {
                                            value: MirOperand::Place(place(2)),
                                            fallback: MirOperand::Constant(MirConstant::Int(-1)),
                                        }),
                                        ty: i64t,
                                        span: span(),
                                    },
                                ),
                            ],
                            ret(3),
                        ),
                    ],
                    i64t,
                ),
                helper_double.clone(),
            ],
        };
        assert_eq!(
            eval_decoded(prog.clone(), &types, &interner, &[Scalar::I8(1)]).0,
            Outcome::Returned(vec![Scalar::I64(42)])
        );
        assert_eq!(
            eval_decoded(prog, &types, &interner, &[Scalar::I8(0)]).0,
            Outcome::Returned(vec![Scalar::I64(-1)])
        );
    }

    // 2. Indirect closure call via MirCallee::Value(base) + short-circuiting proof
    // (on None, the chain skips calling the trapping helper/callee!).
    let prog = MirProgram {
        functions: vec![
            make_fn(
                0,
                None,
                vec![param(0, bty)],
                vec![
                    local(0, bty),
                    local(1, env_ty),
                    local(2, fn_ty),
                    local(3, opt_fn),
                    local(4, opt_i64),
                    local(5, i64t),
                ],
                vec![
                    block(0, vec![], branch(0, 1, 2)),
                    block(
                        1,
                        vec![
                            MirStatement {
                                kind: MirStatementKind::Construct {
                                    destination: place(1),
                                    aggregate: MirAggregate {
                                        kind: MirAggregateKind::ClosureEnvironment(env_id),
                                        fields: MirAggregateFields::Named(vec![]),
                                        ty: env_ty,
                                    },
                                },
                                span: span(),
                            },
                            assign(
                                place(2),
                                MirValue {
                                    id: MirValueId(0),
                                    kind: MirValueKind::Closure(MirClosureValue {
                                        function: MirFunctionId(2),
                                        environment_id: env_id,
                                        environment: MirOperand::Place(place(1)),
                                    }),
                                    ty: fn_ty,
                                    span: span(),
                                },
                            ),
                            assign(
                                place(3),
                                MirValue {
                                    id: MirValueId(1),
                                    kind: MirValueKind::Option(MirOptionOp::Some(
                                        MirOperand::Place(place(2)),
                                    )),
                                    ty: opt_fn,
                                    span: span(),
                                },
                            ),
                        ],
                        goto(3),
                    ),
                    block(
                        2,
                        vec![assign(
                            place(3),
                            MirValue {
                                id: MirValueId(2),
                                kind: MirValueKind::Option(MirOptionOp::None),
                                ty: opt_fn,
                                span: span(),
                            },
                        )],
                        goto(3),
                    ),
                    block(
                        3,
                        vec![
                            assign(
                                place(4),
                                MirValue {
                                    id: MirValueId(3),
                                    kind: MirValueKind::Option(MirOptionOp::Chain {
                                        base: MirOperand::Place(place(3)),
                                        link: MirOptionChainLink::Call {
                                            callee: MirCallee::Value(MirOperand::Place(place(3))),
                                            args: vec![MirOperand::Constant(MirConstant::Int(23))],
                                        },
                                    }),
                                    ty: opt_i64,
                                    span: span(),
                                },
                            ),
                            assign(
                                place(5),
                                MirValue {
                                    id: MirValueId(4),
                                    kind: MirValueKind::Option(MirOptionOp::Coalesce {
                                        value: MirOperand::Place(place(4)),
                                        fallback: MirOperand::Constant(MirConstant::Int(-1)),
                                    }),
                                    ty: i64t,
                                    span: span(),
                                },
                            ),
                        ],
                        ret(5),
                    ),
                ],
                i64t,
            ),
            helper_double,
            closure_body,
        ],
    };
    let make_ctx = || {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx.closure_environments.insert(
            env_id,
            MirClosureEnvironment {
                id: env_id,
                function: MirFunctionId(2),
                value_ty: fn_ty,
                environment_local: MirLocalId(1),
                captures: vec![],
            },
        );
        ctx
    };
    assert_eq!(
        eval_decoded_ctx(prog.clone(), make_ctx(), &[Scalar::I8(1)]).0,
        Outcome::Returned(vec![Scalar::I64(123)])
    );
    assert_eq!(
        eval_decoded_ctx(prog, make_ctx(), &[Scalar::I8(0)]).0,
        Outcome::Returned(vec![Scalar::I64(-1)])
    );

    // 3. Short-circuit proof: on None, the link call does NOT execute even if the callee traps!
    let trap_callee = make_fn(
        1,
        None,
        vec![],
        vec![local(0, i64t), local(1, i64t)],
        vec![block(
            0,
            vec![
                assign_op(0, 0, i64t, MirOperand::Constant(MirConstant::Int(1))),
                assign(
                    place(1),
                    MirValue {
                        id: MirValueId(1),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Div,
                            lhs: MirOperand::Place(place(0)),
                            rhs: MirOperand::Constant(MirConstant::Int(0)),
                        },
                        ty: i64t,
                        span: span(),
                    },
                ),
            ],
            ret(1),
        )],
        i64t,
    );
    let sc_prog = MirProgram {
        functions: vec![
            make_fn(
                0,
                None,
                vec![param(0, bty)],
                vec![
                    local(0, bty),
                    local(1, opt_i64),
                    local(2, opt_i64),
                    local(3, i64t),
                ],
                vec![
                    block(0, vec![], branch(0, 1, 2)),
                    block(
                        1,
                        vec![assign(
                            place(1),
                            MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Option(MirOptionOp::Some(
                                    MirOperand::Constant(MirConstant::Int(1)),
                                )),
                                ty: opt_i64,
                                span: span(),
                            },
                        )],
                        goto(3),
                    ),
                    block(
                        2,
                        vec![assign(
                            place(1),
                            MirValue {
                                id: MirValueId(1),
                                kind: MirValueKind::Option(MirOptionOp::None),
                                ty: opt_i64,
                                span: span(),
                            },
                        )],
                        goto(3),
                    ),
                    block(
                        3,
                        vec![
                            assign(
                                place(2),
                                MirValue {
                                    id: MirValueId(2),
                                    kind: MirValueKind::Option(MirOptionOp::Chain {
                                        base: MirOperand::Place(place(1)),
                                        link: MirOptionChainLink::Call {
                                            callee: MirCallee::Function(MirFunctionId(1)),
                                            args: vec![],
                                        },
                                    }),
                                    ty: opt_i64,
                                    span: span(),
                                },
                            ),
                            assign(
                                place(3),
                                MirValue {
                                    id: MirValueId(3),
                                    kind: MirValueKind::Option(MirOptionOp::Coalesce {
                                        value: MirOperand::Place(place(2)),
                                        fallback: MirOperand::Constant(MirConstant::Int(7)),
                                    }),
                                    ty: i64t,
                                    span: span(),
                                },
                            ),
                        ],
                        ret(3),
                    ),
                ],
                i64t,
            ),
            trap_callee,
        ],
    };
    assert_eq!(
        eval_decoded(sc_prog.clone(), &types, &interner, &[Scalar::I8(0)]).0,
        Outcome::Returned(vec![Scalar::I64(7)])
    );
    assert!(matches!(
        eval_decoded(sc_prog, &types, &interner, &[Scalar::I8(1)]).0,
        Outcome::Trapped { .. }
    ));
}

#[test]
fn mixed_int_float_cmp_exact_widths_and_nan() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let i32t = i32_ty(&mut types);
    let i64t = i64_ty(&mut types);
    let u64t = u64_ty(&mut types);
    let i128t = i128_ty(&mut types);
    let u128t = u128_ty(&mut types);
    let f32t = f32_ty(&mut types);
    let f64t = f64_ty(&mut types);
    let bty = bool_ty(&mut types);

    let run_cmp = |lhs_ty: MirType,
                   lhs_val: Scalar,
                   rhs_ty: MirType,
                   rhs_val: Scalar,
                   op: MirBinOp|
     -> bool {
        let prog = MirProgram {
            functions: vec![make_fn(
                0,
                None,
                vec![param(0, lhs_ty), param(1, rhs_ty)],
                vec![local(0, lhs_ty), local(1, rhs_ty), local(2, bty)],
                vec![block(
                    0,
                    vec![assign(
                        place(2),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op,
                                lhs: MirOperand::Place(place(0)),
                                rhs: MirOperand::Place(place(1)),
                            },
                            ty: bty,
                            span: span(),
                        },
                    )],
                    ret(2),
                )],
                bty,
            )],
        };
        let (out, _) = eval_decoded(prog, &types, &interner, &[lhs_val, rhs_val]);
        match out {
            Outcome::Returned(vs) => match vs.as_slice() {
                [Scalar::I8(b)] => *b != 0,
                other => panic!("unexpected return {other:?}"),
            },
            other => panic!("unexpected outcome {other:?}"),
        }
    };

    // 1. i64 vs f64 precision boundary: 2^53 + 1 > 2^53 as f64 (must NOT round to equal!).
    let big_i = Scalar::I64(9_007_199_254_740_993);
    let big_f = Scalar::F64(9_007_199_254_740_992.0);
    assert!(run_cmp(i64t, big_i, f64t, big_f, MirBinOp::Gt));
    assert!(!run_cmp(i64t, big_i, f64t, big_f, MirBinOp::Eq));
    assert!(run_cmp(f64t, big_f, i64t, big_i, MirBinOp::Lt));
    assert!(run_cmp(f64t, big_f, i64t, big_i, MirBinOp::LtEq));
    assert!(!run_cmp(f64t, big_f, i64t, big_i, MirBinOp::Gt));
    assert!(!run_cmp(f64t, big_f, i64t, big_i, MirBinOp::GtEq));

    // 2. f32 vs i32 (both orders).
    assert!(run_cmp(
        f32t,
        Scalar::F32(2.5),
        i32t,
        Scalar::I32(2),
        MirBinOp::Gt
    ));
    assert!(run_cmp(
        i32t,
        Scalar::I32(-3),
        f32t,
        Scalar::F32(-2.5),
        MirBinOp::Lt
    ));

    // 3. u64 > i64::MAX vs f64.
    let u64_max = Scalar::I64(u64::MAX as i64);
    assert!(run_cmp(
        u64t,
        u64_max,
        f64t,
        Scalar::F64(18_446_744_073_709_551_616.0),
        MirBinOp::Lt
    ));
    assert!(run_cmp(
        f64t,
        Scalar::F64(18_446_744_073_709_551_616.0),
        u64t,
        u64_max,
        MirBinOp::Gt
    ));
    assert!(run_cmp(
        u64t,
        u64_max,
        f64t,
        Scalar::F64(18_446_744_073_709_549_568.0),
        MirBinOp::Gt
    ));

    // 4. i128::MIN / i128::MAX / u128::MAX vs f64.
    assert!(run_cmp(
        i128t,
        Scalar::I128(i128::MIN),
        f64t,
        Scalar::F64(0.0),
        MirBinOp::Lt
    ));
    assert!(run_cmp(
        i128t,
        Scalar::I128(i128::MAX),
        f64t,
        Scalar::F64(1e30),
        MirBinOp::Gt
    ));
    assert!(run_cmp(
        u128t,
        Scalar::I128(u128::MAX as i128),
        f64t,
        Scalar::F64(1e38),
        MirBinOp::Gt
    ));
    assert!(run_cmp(
        f64t,
        Scalar::F64(1e38),
        u128t,
        Scalar::I128(u128::MAX as i128),
        MirBinOp::Lt
    ));

    // 5. NaN with all 6 comparison ops in both (int, float) and (float, int) orders.
    let nan = Scalar::F64(f64::NAN);
    for op in [
        MirBinOp::Eq,
        MirBinOp::Lt,
        MirBinOp::LtEq,
        MirBinOp::Gt,
        MirBinOp::GtEq,
    ] {
        assert!(
            !run_cmp(i64t, Scalar::I64(0), f64t, nan, op),
            "int {op:?} NaN"
        );
        assert!(
            !run_cmp(f64t, nan, i64t, Scalar::I64(0), op),
            "NaN {op:?} int"
        );
    }
    assert!(run_cmp(i64t, Scalar::I64(0), f64t, nan, MirBinOp::NotEq));
    assert!(run_cmp(f64t, nan, i64t, Scalar::I64(0), MirBinOp::NotEq));

    // 6. Mixed int/float arithmetic (+) remains refused.
    let add_prog = MirProgram {
        functions: vec![make_fn(
            0,
            None,
            vec![param(0, i64t), param(1, f64t)],
            vec![local(0, i64t), local(1, f64t), local(2, f64t)],
            vec![block(
                0,
                vec![assign(
                    place(2),
                    MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(place(0)),
                            rhs: MirOperand::Place(place(1)),
                        },
                        ty: f64t,
                        span: span(),
                    },
                )],
                ret(2),
            )],
            f64t,
        )],
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(add_prog, ctx).expect("valid MIR");
    match lower_program(&validated).expect_err("mixed int/float add refused") {
        LowerError::Unsupported { feature, .. } => assert_eq!(feature, "mixed-int-float-cmp"),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn option_chain_u128_oob_index_ascii_map_key_and_void_call() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let i64t = i64_ty(&mut types);
    let u128t = u128_ty(&mut types);
    let bty = bool_ty(&mut types);
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let opt_void = MirType::semantic(types.intern(Type::Option(void_ty.semantic_id())));
    let opt_i64 = MirType::semantic(types.intern(Type::Option(i64t.semantic_id())));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let ascii_ty = MirType::semantic(types.primitive(Primitive::Ascii));
    let list_i64 = MirType::semantic(types.intern(Type::Array(i64t.semantic_id())));
    let opt_list = MirType::semantic(types.intern(Type::Option(list_i64.semantic_id())));

    // 1. u128 index = 1 << 64 MUST NOT truncate to 0; must return None with 0 array_get calls.
    let u128_prog = MirProgram {
        functions: vec![make_fn(
            0,
            None,
            vec![param(0, u128t)],
            vec![
                local(0, u128t),
                local(1, list_i64),
                local(2, opt_list),
                local(3, opt_i64),
                local(4, i64t),
            ],
            vec![block(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: place(1),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Array,
                                fields: MirAggregateFields::Ordered(vec![
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(123),
                                    )),
                                ]),
                                ty: list_i64,
                            },
                        },
                        span: span(),
                    },
                    assign(
                        place(2),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Option(MirOptionOp::Some(MirOperand::Place(
                                place(1),
                            ))),
                            ty: opt_list,
                            span: span(),
                        },
                    ),
                    assign(
                        place(3),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Option(MirOptionOp::Chain {
                                base: MirOperand::Place(place(2)),
                                link: MirOptionChainLink::Index(MirOperand::Place(place(0))),
                            }),
                            ty: opt_i64,
                            span: span(),
                        },
                    ),
                    assign(
                        place(4),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Option(MirOptionOp::Coalesce {
                                value: MirOperand::Place(place(3)),
                                fallback: MirOperand::Constant(MirConstant::Int(-1)),
                            }),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                ],
                ret(4),
            )],
            i64t,
        )],
    };
    let (oob_out, oob_host) = eval_decoded(
        u128_prog.clone(),
        &types,
        &interner,
        &[Scalar::I128(1_i128 << 64)],
    );
    assert_eq!(oob_out, Outcome::Returned(vec![Scalar::I64(-1)]));
    assert_eq!(oob_host.array_get_calls, 0);
    let (ok_out, ok_host) = eval_decoded(u128_prog, &types, &interner, &[Scalar::I128(0)]);
    assert_eq!(ok_out, Outcome::Returned(vec![Scalar::I64(123)]));
    assert_eq!(ok_host.array_get_calls, 1);

    // 2. Map<Text, i64> indexed with an Ascii key MUST coerce via `__faber_rt_v1_text_from_ascii`.
    let map_ty =
        MirType::semantic(types.intern(Type::Map(text_ty.semantic_id(), i64t.semantic_id())));
    let opt_map = MirType::semantic(types.intern(Type::Option(map_ty.semantic_id())));
    let map_ascii_prog = MirProgram {
        functions: vec![make_fn(
            0,
            None,
            vec![param(0, text_ty), param(1, ascii_ty)],
            vec![
                local(0, text_ty),
                local(1, ascii_ty),
                local(2, map_ty),
                local(3, opt_map),
                local(4, opt_i64),
                local(5, i64t),
            ],
            vec![block(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: place(2),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Map,
                                fields: MirAggregateFields::Keyed(vec![MirKeyValueOperand {
                                    key: MirOperand::Place(place(0)),
                                    value: MirOperand::Constant(MirConstant::Int(88)),
                                }]),
                                ty: map_ty,
                            },
                        },
                        span: span(),
                    },
                    assign(
                        place(3),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Option(MirOptionOp::Some(MirOperand::Place(
                                place(2),
                            ))),
                            ty: opt_map,
                            span: span(),
                        },
                    ),
                    assign(
                        place(4),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Option(MirOptionOp::Chain {
                                base: MirOperand::Place(place(3)),
                                link: MirOptionChainLink::Index(MirOperand::Place(place(1))),
                            }),
                            ty: opt_i64,
                            span: span(),
                        },
                    ),
                    assign(
                        place(5),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Option(MirOptionOp::Coalesce {
                                value: MirOperand::Place(place(4)),
                                fallback: MirOperand::Constant(MirConstant::Int(-1)),
                            }),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                ],
                ret(5),
            )],
            i64t,
        )],
    };
    let (m_out, m_host) = eval_decoded(
        map_ascii_prog,
        &types,
        &interner,
        &[Scalar::Ptr(0x50_000), Scalar::Ptr(0x60_000)],
    );
    assert_eq!(m_out, Outcome::Returned(vec![Scalar::I64(88)]));
    assert_eq!(m_host.text_from_ascii_calls, 1);

    // 3. Void-returning chain call into Option<void>: Some sets tag=1 (IsNil==false), None keeps tag=0.
    let void_fn = make_fn(
        1,
        None,
        vec![],
        vec![],
        vec![block(
            0,
            vec![],
            MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
        )],
        void_ty,
    );
    let void_prog = MirProgram {
        functions: vec![
            make_fn(
                0,
                None,
                vec![param(0, bty)],
                vec![
                    local(0, bty),
                    local(1, opt_i64),
                    local(2, opt_void),
                    local(3, bty),
                ],
                vec![
                    block(0, vec![], branch(0, 1, 2)),
                    block(
                        1,
                        vec![assign(
                            place(1),
                            MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Option(MirOptionOp::Some(
                                    MirOperand::Constant(MirConstant::Int(1)),
                                )),
                                ty: opt_i64,
                                span: span(),
                            },
                        )],
                        goto(3),
                    ),
                    block(
                        2,
                        vec![assign(
                            place(1),
                            MirValue {
                                id: MirValueId(1),
                                kind: MirValueKind::Option(MirOptionOp::None),
                                ty: opt_i64,
                                span: span(),
                            },
                        )],
                        goto(3),
                    ),
                    block(
                        3,
                        vec![
                            assign(
                                place(2),
                                MirValue {
                                    id: MirValueId(2),
                                    kind: MirValueKind::Option(MirOptionOp::Chain {
                                        base: MirOperand::Place(place(1)),
                                        link: MirOptionChainLink::Call {
                                            callee: MirCallee::Function(MirFunctionId(1)),
                                            args: vec![],
                                        },
                                    }),
                                    ty: opt_void,
                                    span: span(),
                                },
                            ),
                            assign(
                                place(3),
                                MirValue {
                                    id: MirValueId(3),
                                    kind: MirValueKind::Option(MirOptionOp::IsNil(
                                        MirOperand::Place(place(2)),
                                    )),
                                    ty: bty,
                                    span: span(),
                                },
                            ),
                        ],
                        ret(3),
                    ),
                ],
                bty,
            ),
            void_fn,
        ],
    };
    assert_eq!(
        eval_decoded(void_prog.clone(), &types, &interner, &[Scalar::I8(1)]).0,
        Outcome::Returned(vec![Scalar::I8(0)])
    );
    assert_eq!(
        eval_decoded(void_prog, &types, &interner, &[Scalar::I8(0)]).0,
        Outcome::Returned(vec![Scalar::I8(1)])
    );
}

#[test]
fn option_chain_fault_union_and_enum_nuntius_emit_direct_traps() {
    use radix_lir::{Constant, Op, Term};

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_nuntius = interner.intern("nuntius");
    let fault_def = DefId(9150);
    let neg_def = DefId(9151);
    let oob_def = DefId(9152);

    let fault_ty = MirType::semantic(types.intern(Type::Enum(fault_def)));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let union_ty = MirType::semantic(types.intern(Type::Union(vec![
        text_ty.semantic_id(),
        fault_ty.semantic_id(),
    ])));
    let opt_union = MirType::semantic(types.intern(Type::Option(union_ty.semantic_id())));
    let opt_text = MirType::semantic(types.intern(Type::Option(text_ty.semantic_id())));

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

    let prog = MirProgram {
        functions: vec![make_fn(
            0,
            None,
            vec![param(0, opt_union)],
            vec![local(0, opt_union), local(1, opt_text)],
            vec![block(
                0,
                vec![assign(
                    place(1),
                    MirValue {
                        id: MirValueId(0),
                        ty: opt_text,
                        kind: MirValueKind::Option(MirOptionOp::Chain {
                            base: MirOperand::Place(place(0)),
                            link: MirOptionChainLink::Field(sym_nuntius),
                        }),
                        span: span(),
                    },
                )],
                ret(1),
            )],
            opt_text,
        )],
    };

    let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("LIR lowering succeeds");
    let encoded = sexp::encode(&lir).to_string_pretty();
    let decoded = sexp::decode(&encoded).expect("LIR decode");
    let checked = validate(&decoded).expect("valid LIR");
    let program = checked.program();
    let func = &program.functions[0];

    let trap_idx = program
        .imports
        .iter()
        .position(|imp| imp.name == radix_abi::SYMBOL_TRAP)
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
            assert!(
                !b.insts
                    .iter()
                    .any(|inst| matches!(inst.op, Op::Const(Constant::NullPtr))),
                "trap fallback must not emit dummy NullPtr"
            );
        }
    }
    assert_eq!(
        trap_blocks, 2,
        "expected direct trap blocks for both fault union and nested fault enum fallbacks"
    );
}
