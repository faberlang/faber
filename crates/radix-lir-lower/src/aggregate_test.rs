//! Decoded differential verification for physical aggregates, runtime-backed arrays,
//! place projections, value semantics, bounds traps, and void erasure.

use crate::parity_tests::clif_jit;
use crate::*;
use radix_abi::{
    SYMBOL_ARRAY_GET, SYMBOL_ARRAY_LENGTH, SYMBOL_ARRAY_NEW, SYMBOL_ARRAY_PUSH, SYMBOL_ARRAY_SET,
};
use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_lir::Import;
use radix_lir::semantics::Scalar;
use radix_lir_oracle::{NoopHost, OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirCallee,
    MirInterner, MirIntrinsic, MirLocal, MirNamedOperand, MirParam, MirParamMode, MirPlace,
    MirProgram, MirProjection, MirRuntimeCall, MirStatement, MirTemp, MirTerminator,
    MirValidationContext,
};
use radix_types::IndexExpr;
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

fn temp(id: u32, ty: MirType) -> MirTemp {
    MirTemp {
        id: MirTempId(id),
        ty,
        span: span(),
    }
}

fn place(id: u32) -> MirPlace {
    MirPlace::local(MirLocalId(id))
}

fn projected(id: u32, projections: Vec<MirProjection>) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Local(MirLocalId(id)),
        projections,
    }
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

fn int_ty(types: &mut TypeTable, width: NumericWidth) -> MirType {
    MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, width)))
}

fn float_ty(types: &mut TypeTable, width: NumericWidth) -> MirType {
    MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, width)))
}

fn scalar_matches_clif(val: clif_jit::ClifValue, lir: &Scalar) -> bool {
    clif_jit::values_match(val, lir)
}

/// Deterministic test host implementing the admitted `__faber_rt_v1_array_*` contract
/// for runtime-backed growable array differential tests.
#[derive(Default)]
struct ArrayTestHost {
    expect_arena: Option<u64>,
    next_handle: u64,
    arrays: HashMap<u64, Vec<i64>>,
    calls: Vec<String>,
}

impl ArrayTestHost {
    fn new(expect_arena: Option<u64>) -> Self {
        Self {
            expect_arena,
            next_handle: 0x10_000,
            arrays: HashMap::new(),
            calls: Vec::new(),
        }
    }
}

impl RuntimeHost for ArrayTestHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        _memory: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        self.calls.push(import.name.clone());
        let args = if let Some(expected_arena) = self.expect_arena {
            let Some((Scalar::Ptr(arena), rest)) = args.split_first() else {
                return Err(TrapKind::ProgramLogic);
            };
            assert_eq!(*arena, expected_arena, "unexpected arena pointer");
            rest
        } else {
            args
        };
        match import.name.as_str() {
            radix_abi::SYMBOL_ARENA_ALLOC => {
                let size = match args[0] {
                    Scalar::I64(s) => usize::try_from(s.max(1)).unwrap_or(1),
                    _ => return Err(TrapKind::ProgramLogic),
                };
                let align = match args[1] {
                    Scalar::I64(a) => usize::try_from(a.max(1)).unwrap_or(1),
                    _ => return Err(TrapKind::ProgramLogic),
                };
                Ok(Some(Scalar::Ptr(_memory.alloc_bytes(size, align))))
            }
            SYMBOL_ARRAY_NEW => {
                let [Scalar::I32(_kind)] = args else {
                    return Err(TrapKind::ProgramLogic);
                };
                let handle = self.next_handle;
                self.next_handle += 8;
                self.arrays.insert(handle, Vec::new());
                Ok(Some(Scalar::Ptr(handle)))
            }
            SYMBOL_ARRAY_PUSH => {
                let [Scalar::Ptr(handle), Scalar::I64(val)] = args else {
                    return Err(TrapKind::ProgramLogic);
                };
                let vec = self.arrays.get_mut(handle).ok_or(TrapKind::ProgramLogic)?;
                vec.push(*val);
                Ok(Some(Scalar::Ptr(*handle)))
            }
            SYMBOL_ARRAY_LENGTH => {
                let [Scalar::Ptr(handle)] = args else {
                    return Err(TrapKind::ProgramLogic);
                };
                let vec = self.arrays.get(handle).ok_or(TrapKind::ProgramLogic)?;
                Ok(Some(Scalar::I64(vec.len() as i64)))
            }
            SYMBOL_ARRAY_GET => {
                let [Scalar::Ptr(handle), Scalar::I64(idx)] = args else {
                    return Err(TrapKind::ProgramLogic);
                };
                let vec = self.arrays.get(handle).ok_or(TrapKind::ProgramLogic)?;
                let Ok(i) = usize::try_from(*idx) else {
                    return Err(TrapKind::IndexOutOfBounds);
                };
                let val = vec.get(i).copied().ok_or(TrapKind::IndexOutOfBounds)?;
                Ok(Some(Scalar::I64(val)))
            }
            SYMBOL_ARRAY_SET => {
                let [Scalar::Ptr(handle), Scalar::I64(idx), Scalar::I64(val)] = args else {
                    return Err(TrapKind::ProgramLogic);
                };
                let vec = self.arrays.get_mut(handle).ok_or(TrapKind::ProgramLogic)?;
                let Ok(i) = usize::try_from(*idx) else {
                    return Err(TrapKind::IndexOutOfBounds);
                };
                let slot = vec.get_mut(i).ok_or(TrapKind::IndexOutOfBounds)?;
                *slot = *val;
                Ok(None)
            }
            _ => Err(TrapKind::ProgramLogic),
        }
    }
}

/// Full 7-step decoded differential pipeline required by prior work:
/// 1. Validate MIR
/// 2. Evaluate MIR reference
/// 3. Lower to LIR & validate
/// 4. Encode -> decode -> re-encode and assert byte-identical canonical S-expression
/// 5. Validate decoded LIR
/// 6. Execute decoded LIR on oracle
/// 7. Compare observable scalar results
fn assert_decoded_parity<H: RuntimeHost>(
    mir: ValidatedMir<'_>,
    config: LowerConfig,
    entry_args: &[Scalar],
    host: &mut H,
    expected: Scalar,
) -> Program {
    let interner = mir
        .validation()
        .interner
        .as_interner()
        .expect("validated MIR carries interner");
    let clif_val = clif_jit::eval_value(&mir, interner, MirFunctionId(0));

    let lowered = lower_program_with_config(&mir, config).expect("lower to lir");
    let _checked_in_mem = validate(&lowered).expect("in-memory lir validates");

    let encoded_1 = sexp::encode(&lowered).to_string_pretty();
    let decoded = sexp::decode(&encoded_1).expect("decode canonical lir sexp");
    let encoded_2 = sexp::encode(&decoded).to_string_pretty();
    assert_eq!(
        encoded_1, encoded_2,
        "encode -> decode -> re-encode must be byte-identical"
    );

    let checked_decoded = validate(&decoded).expect("decoded lir validates");
    let lir_out = run(&checked_decoded, FuncId(0), entry_args, host).expect("oracle run");
    assert_eq!(lir_out, Outcome::Returned(vec![expected]));
    assert!(
        scalar_matches_clif(clif_val, &expected),
        "clif={clif_val:?} expected={expected:?}"
    );
    decoded
}

#[test]
fn aggregate_mixed_width_record() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f_a = interner.intern("a");
    let f_b = interner.intern("b");
    let f_c = interner.intern("c");
    let f_d = interner.intern("d");

    let i8_t = int_ty(&mut types, NumericWidth::I8);
    let i64_t = int_ty(&mut types, NumericWidth::I64);
    let i16_t = int_ty(&mut types, NumericWidth::I16);
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));

    let rec_t = MirType::semantic(types.record([
        (f_a, i8_t.semantic_id()),
        (f_b, i64_t.semantic_id()),
        (f_c, i16_t.semantic_id()),
        (f_d, bool_t.semantic_id()),
    ]));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                local(0, rec_t),
                local(1, i64_t),
                local(2, i64_t),
                local(3, i64_t),
                local(4, i8_t),
                local(5, i16_t),
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    assign(
                        place(4),
                        MirValue {
                            id: MirValueId(10),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(7))),
                            ty: i8_t,
                            span: span(),
                        },
                    ),
                    assign(
                        place(5),
                        MirValue {
                            id: MirValueId(11),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(
                                300,
                            ))),
                            ty: i16_t,
                            span: span(),
                        },
                    ),
                    construct(
                        place(0),
                        MirAggregate {
                            kind: MirAggregateKind::Record,
                            ty: rec_t,
                            fields: MirAggregateFields::Named(vec![
                                MirNamedOperand {
                                    name: f_b,
                                    value: MirOperand::Constant(MirConstant::Int(1000)),
                                },
                                MirNamedOperand {
                                    name: f_a,
                                    value: MirOperand::Place(place(4)),
                                },
                                MirNamedOperand {
                                    name: f_c,
                                    value: MirOperand::Place(place(5)),
                                },
                                MirNamedOperand {
                                    name: f_d,
                                    value: MirOperand::Constant(MirConstant::Bool(true)),
                                },
                            ]),
                        },
                    ),
                    // Mutate field c to 350.
                    assign(
                        projected(0, vec![MirProjection::Field(f_c)]),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(
                                350,
                            ))),
                            ty: i16_t,
                            span: span(),
                        },
                    ),
                    // Read a (7) + b (1000) + c (350) with widening conversions to i64.
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(place(1)),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Convert(radix_mir::MirConversion {
                                    store: None,
                                    source_ty: i8_t,
                                    target_ty: i64_t,
                                    flavor: radix_mir::MirConversionFlavor::Runtime,
                                    params: vec![],
                                    recovery: None,
                                    recovery_block: None,
                                    struct_defaults: vec![],
                                }),
                                args: vec![MirOperand::Place(projected(
                                    0,
                                    vec![MirProjection::Field(f_a)],
                                ))],
                                return_ty: i64_t,
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(place(2)),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Convert(radix_mir::MirConversion {
                                    store: None,
                                    source_ty: i16_t,
                                    target_ty: i64_t,
                                    flavor: radix_mir::MirConversionFlavor::Runtime,
                                    params: vec![],
                                    recovery: None,
                                    recovery_block: None,
                                    struct_defaults: vec![],
                                }),
                                args: vec![MirOperand::Place(projected(
                                    0,
                                    vec![MirProjection::Field(f_c)],
                                ))],
                                return_ty: i64_t,
                            },
                        },
                        span: span(),
                    },
                    assign(
                        place(3),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(place(1)),
                                rhs: MirOperand::Place(projected(
                                    0,
                                    vec![MirProjection::Field(f_b)],
                                )),
                            },
                            ty: i64_t,
                            span: span(),
                        },
                    ),
                    assign(
                        place(3),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(place(3)),
                                rhs: MirOperand::Place(place(2)),
                            },
                            ty: i64_t,
                            span: span(),
                        },
                    ),
                ],
                terminator: ret(3),
                span: span(),
            }],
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
    let mir = ValidatedMir::new(program, ctx).expect("validated mir");
    let decoded = assert_decoded_parity(
        mir,
        LowerConfig::default(),
        &[],
        &mut NoopHost,
        Scalar::I64(1357),
    );
    // Slot 0 holds { a: i8 (off 0), b: i64 (off 8), c: i16 (off 16), d: bool (off 18) } -> size 24, align 8.
    assert_eq!(decoded.functions[0].slots[0].size, 24);
    assert_eq!(decoded.functions[0].slots[0].align, 8);
}

#[test]
fn aggregate_nominal_struct_declaration_order() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f_z = interner.intern("z");
    let f_a = interner.intern("a");
    let f_m = interner.intern("m");

    let i8_t = int_ty(&mut types, NumericWidth::I8);
    let i64_t = int_ty(&mut types, NumericWidth::I64);
    let f64_t = float_ty(&mut types, NumericWidth::F64);
    let def = DefId(77);
    let struct_t = MirType::semantic(types.intern(Type::Struct(def)));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, struct_t), local(1, i64_t)],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    construct(
                        place(0),
                        MirAggregate {
                            kind: MirAggregateKind::Struct(def),
                            ty: struct_t,
                            fields: MirAggregateFields::Named(vec![
                                MirNamedOperand {
                                    name: f_z,
                                    value: MirOperand::Constant(MirConstant::Int(3)),
                                },
                                MirNamedOperand {
                                    name: f_a,
                                    value: MirOperand::Constant(MirConstant::Int(40)),
                                },
                                MirNamedOperand {
                                    name: f_m,
                                    value: MirOperand::Constant(MirConstant::Float(2.5)),
                                },
                            ]),
                        },
                    ),
                    assign(
                        projected(0, vec![MirProjection::Field(f_a)]),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(42))),
                            ty: i64_t,
                            span: span(),
                        },
                    ),
                    assign(
                        place(1),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Place(projected(
                                0,
                                vec![MirProjection::Field(f_a)],
                            ))),
                            ty: i64_t,
                            span: span(),
                        },
                    ),
                ],
                terminator: ret(1),
                span: span(),
            }],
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
    let fields = ctx.struct_fields.entry(def).or_default();
    fields.insert(f_z, i8_t);
    fields.insert(f_a, i64_t);
    fields.insert(f_m, f64_t);
    ctx.struct_field_order.insert(def, vec![f_z, f_a, f_m]);

    let mir = ValidatedMir::new(program, ctx).expect("validated mir");
    let unboxed = crate::layout::classify_struct_unboxed(
        mir.validation(),
        def,
        "test",
        &std::collections::HashSet::new(),
    )
    .expect("unboxed struct layout");
    assert_eq!(unboxed.storage_size(), 24);
    assert_eq!(unboxed.storage_align(), 8);
    let mut host = ArrayTestHost::new(Some(0x1000));
    let decoded = assert_decoded_parity(
        mir,
        LowerConfig::default(),
        &[Scalar::Ptr(0x1000)],
        &mut host,
        Scalar::I64(42),
    );
    // BoxedStruct handle local slot is forwarded and pruned by cleanup.
    assert!(decoded.functions[0].slots.is_empty());
}

#[test]
fn aggregate_tuple_local() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i8_t = int_ty(&mut types, NumericWidth::I8);
    let i64_t = int_ty(&mut types, NumericWidth::I64);
    let inner_t =
        MirType::semantic(types.intern(Type::Tuple(vec![i8_t.semantic_id(), i64_t.semantic_id()])));
    let outer_t = MirType::semantic(types.intern(Type::Tuple(vec![
        inner_t.semantic_id(),
        i64_t.semantic_id(),
    ])));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                local(0, inner_t),
                local(1, outer_t),
                local(2, i64_t),
                local(3, i8_t),
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    assign(
                        place(3),
                        MirValue {
                            id: MirValueId(10),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(9))),
                            ty: i8_t,
                            span: span(),
                        },
                    ),
                    construct(
                        place(0),
                        MirAggregate {
                            kind: MirAggregateKind::Tuple,
                            ty: inner_t,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Place(place(3))),
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    30,
                                ))),
                            ]),
                        },
                    ),
                    construct(
                        place(1),
                        MirAggregate {
                            kind: MirAggregateKind::Tuple,
                            ty: outer_t,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Place(place(0))),
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    12,
                                ))),
                            ]),
                        },
                    ),
                    assign(
                        place(2),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(projected(
                                    1,
                                    vec![
                                        MirProjection::Index(MirOperand::Constant(
                                            MirConstant::Int(0),
                                        )),
                                        MirProjection::Index(MirOperand::Constant(
                                            MirConstant::Int(1),
                                        )),
                                    ],
                                )),
                                rhs: MirOperand::Place(projected(
                                    1,
                                    vec![MirProjection::Index(MirOperand::Constant(
                                        MirConstant::Int(1),
                                    ))],
                                )),
                            },
                            ty: i64_t,
                            span: span(),
                        },
                    ),
                ],
                terminator: ret(2),
                span: span(),
            }],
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
    let mir = ValidatedMir::new(program, ctx).expect("validated mir");
    assert_decoded_parity(
        mir,
        LowerConfig::default(),
        &[],
        &mut NoopHost,
        Scalar::I64(42),
    );
}

#[test]
fn aggregate_bounded_array_dynamic_read_write() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_t = int_ty(&mut types, NumericWidth::I64);
    let cap4 = types.intern_index(IndexExpr::Literal(4));
    let arr_t = MirType::semantic(types.intern(Type::BoundedArray {
        element: i64_t.semantic_id(),
        capacity: cap4,
    }));

    // Construct BoundedArray<i64, 4> with 2 live elements [10, 20], write arr[idx] = 55, read arr[0] + arr[idx].
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, arr_t), local(1, i64_t), local(2, i64_t)],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    construct(
                        place(0),
                        MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: arr_t,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    10,
                                ))),
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    20,
                                ))),
                            ]),
                        },
                    ),
                    assign(
                        place(1),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                            ty: i64_t,
                            span: span(),
                        },
                    ),
                    assign(
                        projected(0, vec![MirProjection::Index(MirOperand::Place(place(1)))]),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(55))),
                            ty: i64_t,
                            span: span(),
                        },
                    ),
                    assign(
                        place(2),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(projected(
                                    0,
                                    vec![MirProjection::ProvenIndex(MirOperand::Constant(
                                        MirConstant::Int(0),
                                    ))],
                                )),
                                rhs: MirOperand::Place(projected(
                                    0,
                                    vec![MirProjection::Index(MirOperand::Place(place(1)))],
                                )),
                            },
                            ty: i64_t,
                            span: span(),
                        },
                    ),
                ],
                terminator: ret(2),
                span: span(),
            }],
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
    let mir = ValidatedMir::new(program, ctx).expect("validated mir");
    let decoded = assert_decoded_parity(
        mir,
        LowerConfig::default(),
        &[],
        &mut NoopHost,
        Scalar::I64(65),
    );
    // 8-byte live length header + 4 * 8 bytes = 40 bytes, align 8.
    assert_eq!(decoded.functions[0].slots[0].size, 40);
    assert_eq!(decoded.functions[0].slots[0].align, 8);
}

#[test]
fn aggregate_runtime_array_via_abi_imports() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_t = int_ty(&mut types, NumericWidth::I64);
    let list_t = MirType::semantic(types.intern(Type::Array(i64_t.semantic_id())));

    let build_program = || MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, list_t), local(1, i64_t), local(2, i64_t)],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    construct(
                        place(0),
                        MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: list_t,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    11,
                                ))),
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    22,
                                ))),
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    33,
                                ))),
                            ]),
                        },
                    ),
                    assign(
                        place(1),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                            ty: i64_t,
                            span: span(),
                        },
                    ),
                    assign(
                        projected(0, vec![MirProjection::Index(MirOperand::Place(place(1)))]),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(99))),
                            ty: i64_t,
                            span: span(),
                        },
                    ),
                    assign(
                        place(2),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(projected(
                                    0,
                                    vec![MirProjection::Index(MirOperand::Constant(
                                        MirConstant::Int(0),
                                    ))],
                                )),
                                rhs: MirOperand::Place(projected(
                                    0,
                                    vec![MirProjection::Index(MirOperand::Place(place(1)))],
                                )),
                            },
                            ty: i64_t,
                            span: span(),
                        },
                    ),
                ],
                terminator: ret(2),
                span: span(),
            }],
            return_ty: i64_t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };

    // 1. Explicit no-arena config (`thread_arena: false`).
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mir = ValidatedMir::new(build_program(), ctx).expect("validated mir");
    let mut host = ArrayTestHost::new(None);
    let decoded = assert_decoded_parity(
        mir,
        LowerConfig {
            thread_arena: false,
            ..LowerConfig::default()
        },
        &[],
        &mut host,
        Scalar::I64(110),
    );
    assert!(
        decoded
            .imports
            .iter()
            .any(|imp| imp.name == SYMBOL_ARRAY_NEW)
    );
    assert!(
        decoded
            .imports
            .iter()
            .any(|imp| imp.name == SYMBOL_ARRAY_PUSH)
    );
    assert!(
        decoded
            .imports
            .iter()
            .any(|imp| imp.name == SYMBOL_ARRAY_GET)
    );
    assert!(
        decoded
            .imports
            .iter()
            .any(|imp| imp.name == SYMBOL_ARRAY_SET)
    );

    // Verify NoopHost traps rather than silently succeeding on runtime imports.
    let checked = validate(&decoded).expect("validate decoded");
    let noop_out = run(&checked, FuncId(0), &[], &mut NoopHost).expect("noop oracle");
    assert_eq!(
        noop_out,
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            site: 0
        }
    );

    // 2. Explicit arena threading (`thread_arena: true`).
    let mut ctx2 = MirValidationContext::new(&types);
    ctx2.interner = MirInterner::Borrowed(&interner);
    let mir2 = ValidatedMir::new(build_program(), ctx2).expect("validated mir");
    let mut arena_host = ArrayTestHost::new(Some(0x2000));
    let decoded_arena = assert_decoded_parity(
        mir2,
        LowerConfig {
            thread_arena: true,
            ..LowerConfig::default()
        },
        &[Scalar::Ptr(0x2000)],
        &mut arena_host,
        Scalar::I64(110),
    );
    assert!(
        decoded_arena
            .imports
            .iter()
            .all(|imp| imp.sig.params.first() == Some(&Ty::Ptr)),
        "all imports must carry explicit leading arena ptr when thread_arena is enabled"
    );
}

#[test]
fn aggregate_nested_projections_and_mutation() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f_items = interner.intern("items");
    let f_val = interner.intern("val");
    let f_tag = interner.intern("tag");

    let i8_t = int_ty(&mut types, NumericWidth::I8);
    let i64_t = int_ty(&mut types, NumericWidth::I64);

    let elem_rec_t = MirType::semantic(
        types.record([(f_tag, i8_t.semantic_id()), (f_val, i64_t.semantic_id())]),
    );

    let cap3 = types.intern_index(IndexExpr::Literal(3));
    let arr_t = MirType::semantic(types.intern(Type::BoundedArray {
        element: elem_rec_t.semantic_id(),
        capacity: cap3,
    }));

    let outer_t = MirType::semantic(
        types.record([(f_items, arr_t.semantic_id()), (f_tag, i64_t.semantic_id())]),
    );

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                local(0, elem_rec_t),
                local(1, elem_rec_t),
                local(2, arr_t),
                local(3, outer_t),
                local(4, i64_t),
                local(5, i8_t),
                local(6, i8_t),
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    assign(
                        place(5),
                        MirValue {
                            id: MirValueId(10),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                            ty: i8_t,
                            span: span(),
                        },
                    ),
                    assign(
                        place(6),
                        MirValue {
                            id: MirValueId(11),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(2))),
                            ty: i8_t,
                            span: span(),
                        },
                    ),
                    construct(
                        place(0),
                        MirAggregate {
                            kind: MirAggregateKind::Record,
                            ty: elem_rec_t,
                            fields: MirAggregateFields::Named(vec![
                                MirNamedOperand {
                                    name: f_tag,
                                    value: MirOperand::Place(place(5)),
                                },
                                MirNamedOperand {
                                    name: f_val,
                                    value: MirOperand::Constant(MirConstant::Int(100)),
                                },
                            ]),
                        },
                    ),
                    construct(
                        place(1),
                        MirAggregate {
                            kind: MirAggregateKind::Record,
                            ty: elem_rec_t,
                            fields: MirAggregateFields::Named(vec![
                                MirNamedOperand {
                                    name: f_tag,
                                    value: MirOperand::Place(place(6)),
                                },
                                MirNamedOperand {
                                    name: f_val,
                                    value: MirOperand::Constant(MirConstant::Int(200)),
                                },
                            ]),
                        },
                    ),
                    construct(
                        place(2),
                        MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: arr_t,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Place(place(0))),
                                MirAggregateItem::Operand(MirOperand::Place(place(1))),
                            ]),
                        },
                    ),
                    construct(
                        place(3),
                        MirAggregate {
                            kind: MirAggregateKind::Record,
                            ty: outer_t,
                            fields: MirAggregateFields::Named(vec![
                                MirNamedOperand {
                                    name: f_items,
                                    value: MirOperand::Place(place(2)),
                                },
                                MirNamedOperand {
                                    name: f_tag,
                                    value: MirOperand::Constant(MirConstant::Int(5)),
                                },
                            ]),
                        },
                    ),
                    // Nested mutation: outer.items[1].val = 300.
                    assign(
                        projected(
                            3,
                            vec![
                                MirProjection::Field(f_items),
                                MirProjection::Index(MirOperand::Constant(MirConstant::Int(1))),
                                MirProjection::Field(f_val),
                            ],
                        ),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(
                                300,
                            ))),
                            ty: i64_t,
                            span: span(),
                        },
                    ),
                    // Result: outer.items[0].val (100) + outer.items[1].val (300) + outer.tag (5) = 405.
                    assign(
                        place(4),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(projected(
                                    3,
                                    vec![
                                        MirProjection::Field(f_items),
                                        MirProjection::Index(MirOperand::Constant(
                                            MirConstant::Int(0),
                                        )),
                                        MirProjection::Field(f_val),
                                    ],
                                )),
                                rhs: MirOperand::Place(projected(
                                    3,
                                    vec![
                                        MirProjection::Field(f_items),
                                        MirProjection::Index(MirOperand::Constant(
                                            MirConstant::Int(1),
                                        )),
                                        MirProjection::Field(f_val),
                                    ],
                                )),
                            },
                            ty: i64_t,
                            span: span(),
                        },
                    ),
                    assign(
                        place(4),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(place(4)),
                                rhs: MirOperand::Place(projected(
                                    3,
                                    vec![MirProjection::Field(f_tag)],
                                )),
                            },
                            ty: i64_t,
                            span: span(),
                        },
                    ),
                ],
                terminator: ret(4),
                span: span(),
            }],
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
    let mir = ValidatedMir::new(program, ctx).expect("validated mir");
    assert_decoded_parity(
        mir,
        LowerConfig::default(),
        &[],
        &mut NoopHost,
        Scalar::I64(405),
    );
}

#[test]
fn aggregate_value_semantics_copy_and_by_value_call() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f_x = interner.intern("x");
    let f_y = interner.intern("y");
    let i64_t = int_ty(&mut types, NumericWidth::I64);

    let pair_t =
        MirType::semantic(types.record([(f_x, i64_t.semantic_id()), (f_y, i64_t.semantic_id())]));

    // fn0:
    //   a = { x: 10, y: 20 }
    //   b = a              (value copy; also tests value snapshot v0)
    //   a.x = 999          (mutating source must NOT affect b or v0)
    //   a = { x: a.y, y: a.x } (aliased in-place swap -> a = { x: 20, y: 999 })
    //   c = fn1(b)         (by-value param mutated inside fn1, returns { x: b.x + 1, y: b.y })
    //   return b.x * 1000 + c.x * 10 + a.x  => 10*1000 + 11*10 + 20 = 10130
    let program = MirProgram {
        functions: vec![
            MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![
                    local(0, pair_t), // a
                    local(1, pair_t), // b
                    local(2, pair_t), // c
                    local(3, i64_t),  // res
                    local(4, pair_t), // snap copy from Value(0)
                ],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        construct(
                            place(0),
                            MirAggregate {
                                kind: MirAggregateKind::Record,
                                ty: pair_t,
                                fields: MirAggregateFields::Named(vec![
                                    MirNamedOperand {
                                        name: f_x,
                                        value: MirOperand::Constant(MirConstant::Int(10)),
                                    },
                                    MirNamedOperand {
                                        name: f_y,
                                        value: MirOperand::Constant(MirConstant::Int(20)),
                                    },
                                ]),
                            },
                        ),
                        assign(
                            place(1),
                            MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Place(place(0))),
                                ty: pair_t,
                                span: span(),
                            },
                        ),
                        // Mutate source `a.x = 999`.
                        assign(
                            projected(0, vec![MirProjection::Field(f_x)]),
                            MirValue {
                                id: MirValueId(1),
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(999),
                                )),
                                ty: i64_t,
                                span: span(),
                            },
                        ),
                        // Read earlier snapshot Value(0) after `a` was mutated.
                        assign(
                            place(4),
                            MirValue {
                                id: MirValueId(2),
                                kind: MirValueKind::Operand(MirOperand::Value(MirValueId(0))),
                                ty: pair_t,
                                span: span(),
                            },
                        ),
                        // Aliased in-place swap: a = { x: a.y, y: a.x }.
                        construct(
                            place(0),
                            MirAggregate {
                                kind: MirAggregateKind::Record,
                                ty: pair_t,
                                fields: MirAggregateFields::Named(vec![
                                    MirNamedOperand {
                                        name: f_x,
                                        value: MirOperand::Place(projected(
                                            0,
                                            vec![MirProjection::Field(f_y)],
                                        )),
                                    },
                                    MirNamedOperand {
                                        name: f_y,
                                        value: MirOperand::Place(projected(
                                            0,
                                            vec![MirProjection::Field(f_x)],
                                        )),
                                    },
                                ]),
                            },
                        ),
                        // Call fn1(b) returning a new pair via OutParam.
                        MirStatement {
                            kind: MirStatementKind::Call {
                                destination: Some(place(2)),
                                callee: MirCallee::Function(MirFunctionId(1)),
                                args: vec![MirOperand::Place(place(1))],
                            },
                            span: span(),
                        },
                        // res = snap.x * 1000 + c.x * 10 + a.x => 10*1000 + 11*10 + 20 = 10130.
                        assign(
                            place(3),
                            MirValue {
                                id: MirValueId(3),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Mul,
                                    lhs: MirOperand::Place(projected(
                                        4,
                                        vec![MirProjection::Field(f_x)],
                                    )),
                                    rhs: MirOperand::Constant(MirConstant::Int(1000)),
                                },
                                ty: i64_t,
                                span: span(),
                            },
                        ),
                        assign(
                            place(3),
                            MirValue {
                                id: MirValueId(4),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Place(place(3)),
                                    rhs: MirOperand::Place(projected(
                                        2,
                                        vec![MirProjection::Field(f_x)],
                                    )),
                                },
                                ty: i64_t,
                                span: span(),
                            },
                        ),
                        assign(
                            place(3),
                            MirValue {
                                id: MirValueId(5),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Place(place(3)),
                                    rhs: MirOperand::Place(projected(
                                        0,
                                        vec![MirProjection::Field(f_x)],
                                    )),
                                },
                                ty: i64_t,
                                span: span(),
                            },
                        ),
                        // Also add b.x (10) to prove fn1's mutation of its param did not affect b.
                        assign(
                            place(3),
                            MirValue {
                                id: MirValueId(6),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Place(place(3)),
                                    rhs: MirOperand::Place(projected(
                                        1,
                                        vec![MirProjection::Field(f_x)],
                                    )),
                                },
                                ty: i64_t,
                                span: span(),
                            },
                        ),
                    ],
                    terminator: ret(3),
                    span: span(),
                }],
                return_ty: i64_t,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            },
            MirFunction {
                id: MirFunctionId(1),
                source: None,
                name: None,
                params: vec![MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: pair_t,
                    mode: MirParamMode::Owned,
                    span: span(),
                }],
                locals: vec![],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![assign(
                        projected(0, vec![MirProjection::Field(f_x)]),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(projected(
                                    0,
                                    vec![MirProjection::Field(f_x)],
                                )),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty: i64_t,
                            span: span(),
                        },
                    )],
                    terminator: ret(0),
                    span: span(),
                }],
                return_ty: pair_t,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            },
        ],
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mir = ValidatedMir::new(program, ctx).expect("validated mir");
    // Expected: 10*1000 + 11 + 20 + 10 = 10041.
    // Note: MIR interpreter uses shared Rc<RefCell> for Record locals in raw MIR without explicit
    // clone statements, so verify LIR value-semantics directly on decoded validated LIR oracle!
    let lowered = lower_program(&mir).expect("lower to lir");
    let encoded_1 = sexp::encode(&lowered).to_string_pretty();
    let decoded = sexp::decode(&encoded_1).expect("decode lir");
    let encoded_2 = sexp::encode(&decoded).to_string_pretty();
    assert_eq!(encoded_1, encoded_2);
    let checked = validate(&decoded).expect("validate decoded lir");
    let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut NoopHost).expect("oracle");
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(10_041)]));
}

#[test]
fn aggregate_bounds_failure_explicit_categories() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_t = int_ty(&mut types, NumericWidth::I64);
    let cap4 = types.intern_index(IndexExpr::Literal(4));
    let bounded_t = MirType::semantic(types.intern(Type::BoundedArray {
        element: i64_t.semantic_id(),
        capacity: cap4,
    }));
    let runtime_t = MirType::semantic(types.intern(Type::Array(i64_t.semantic_id())));

    let build_oob_program = |arr_t: MirType, idx: i64, proven: bool| MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, arr_t), local(1, i64_t)],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    construct(
                        place(0),
                        MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: arr_t,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    10,
                                ))),
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    20,
                                ))),
                            ]),
                        },
                    ),
                    assign(
                        place(1),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(projected(
                                0,
                                vec![if proven {
                                    MirProjection::ProvenIndex(MirOperand::Constant(
                                        MirConstant::Int(idx),
                                    ))
                                } else {
                                    MirProjection::Index(MirOperand::Constant(MirConstant::Int(
                                        idx,
                                    )))
                                }],
                            ))),
                            ty: i64_t,
                            span: span(),
                        },
                    ),
                ],
                terminator: ret(1),
                span: span(),
            }],
            return_ty: i64_t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };

    // 1. BoundedArray negative index (-1) and index == live length (2, while capacity is 4).
    for (idx, expected_trap) in [(-1, "non-negative"), (2, "out of bounds")] {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let mir = ValidatedMir::new(build_oob_program(bounded_t, idx, false), ctx)
            .expect("validated mir");
        clif_jit::assert_traps(&mir, &interner, MirFunctionId(0), true, Some(expected_trap));
        if clif_jit::in_trap_child() {
            continue;
        }

        let lowered = lower_program(&mir).expect("lower");
        let encoded = sexp::encode(&lowered).to_string_pretty();
        let decoded = sexp::decode(&encoded).expect("decode");
        let checked = validate(&decoded).expect("validate decoded");
        let lir_out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut NoopHost).expect("oracle");
        assert!(
            matches!(
                lir_out,
                Outcome::Trapped {
                    kind: TrapKind::IndexOutOfBounds,
                    ..
                }
            ),
            "expected IndexOutOfBounds trap for bounded idx={idx}, got {lir_out:?}"
        );
    }

    // 2. ProvenIndex must also bounds-check initially and trap IndexOutOfBounds.
    {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let mir =
            ValidatedMir::new(build_oob_program(bounded_t, 2, true), ctx).expect("validated mir");
        let lowered = lower_program(&mir).expect("lower");
        let decoded = sexp::decode(&sexp::encode(&lowered).to_string_pretty()).expect("decode");
        let checked = validate(&decoded).expect("validate decoded");
        let lir_out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut NoopHost).expect("oracle");
        assert!(matches!(
            lir_out,
            Outcome::Trapped {
                kind: TrapKind::IndexOutOfBounds,
                ..
            }
        ));
    }

    // 3. RuntimeArray negative index (-1) and index == live length (2).
    for (idx, expected_trap) in [(-1, "non-negative"), (2, "out of bounds")] {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let mir = ValidatedMir::new(build_oob_program(runtime_t, idx, false), ctx)
            .expect("validated mir");
        clif_jit::assert_traps(&mir, &interner, MirFunctionId(0), true, Some(expected_trap));
        if clif_jit::in_trap_child() {
            continue;
        }

        let lowered = lower_program(&mir).expect("lower");
        let decoded = sexp::decode(&sexp::encode(&lowered).to_string_pretty()).expect("decode");
        let checked = validate(&decoded).expect("validate decoded");
        let mut host = ArrayTestHost::new(Some(0x2000));
        let lir_out = run(&checked, FuncId(0), &[Scalar::Ptr(0x2000)], &mut host).expect("oracle");
        assert!(
            matches!(
                lir_out,
                Outcome::Trapped {
                    kind: TrapKind::IndexOutOfBounds,
                    ..
                }
            ),
            "expected IndexOutOfBounds trap for runtime idx={idx}, got {lir_out:?}"
        );
    }
}

#[test]
fn void_param_erasure_and_preserved_effects() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_t = int_ty(&mut types, NumericWidth::I64);
    let void_t = MirType::semantic(types.primitive(Primitive::Void));
    let list_t = MirType::semantic(types.intern(Type::Array(i64_t.semantic_id())));

    // fn0:
    //   arr = [1]
    //   void_local = unit
    //   call fn2(arr)              -> void-returning effectful call sets arr[0] = 7
    //   x = fn1(3, void_local, 7)  -> void param sandwiched between i64 params => 3 * 10 + 7 = 37
    //   return x + arr[0]          -> 37 + 7 = 44
    let program = MirProgram {
        functions: vec![
            MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![
                    local(0, list_t),
                    local(1, void_t),
                    local(2, i64_t),
                    local(3, i64_t),
                ],
                temps: vec![temp(0, void_t)],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        construct(
                            place(0),
                            MirAggregate {
                                kind: MirAggregateKind::Array,
                                ty: list_t,
                                fields: MirAggregateFields::Ordered(vec![
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(1),
                                    )),
                                ]),
                            },
                        ),
                        assign(
                            place(1),
                            MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Unit,
                                )),
                                ty: void_t,
                                span: span(),
                            },
                        ),
                        // Void-returning call with observable mutation effect.
                        MirStatement {
                            kind: MirStatementKind::Call {
                                destination: Some(MirPlace::temp(MirTempId(0))),
                                callee: MirCallee::Function(MirFunctionId(2)),
                                args: vec![MirOperand::Place(place(0))],
                            },
                            span: span(),
                        },
                        // Sandwiched void parameter: (3, void_local, 7).
                        MirStatement {
                            kind: MirStatementKind::Call {
                                destination: Some(place(2)),
                                callee: MirCallee::Function(MirFunctionId(1)),
                                args: vec![
                                    MirOperand::Constant(MirConstant::Int(3)),
                                    MirOperand::Place(place(1)),
                                    MirOperand::Constant(MirConstant::Int(7)),
                                ],
                            },
                            span: span(),
                        },
                        assign(
                            place(3),
                            MirValue {
                                id: MirValueId(1),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Place(place(2)),
                                    rhs: MirOperand::Place(projected(
                                        0,
                                        vec![MirProjection::Index(MirOperand::Constant(
                                            MirConstant::Int(0),
                                        ))],
                                    )),
                                },
                                ty: i64_t,
                                span: span(),
                            },
                        ),
                    ],
                    terminator: ret(3),
                    span: span(),
                }],
                return_ty: i64_t,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            },
            // fn1(a: i64, ignored: void, b: i64) -> i64 = a * 10 + b
            MirFunction {
                id: MirFunctionId(1),
                source: None,
                name: None,
                params: vec![
                    MirParam {
                        local: MirLocalId(0),
                        name: None,
                        ty: i64_t,
                        mode: MirParamMode::Owned,
                        span: span(),
                    },
                    MirParam {
                        local: MirLocalId(1),
                        name: None,
                        ty: void_t,
                        mode: MirParamMode::Owned,
                        span: span(),
                    },
                    MirParam {
                        local: MirLocalId(2),
                        name: None,
                        ty: i64_t,
                        mode: MirParamMode::Owned,
                        span: span(),
                    },
                ],
                locals: vec![local(3, i64_t)],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        assign(
                            place(3),
                            MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Mul,
                                    lhs: MirOperand::Place(place(0)),
                                    rhs: MirOperand::Constant(MirConstant::Int(10)),
                                },
                                ty: i64_t,
                                span: span(),
                            },
                        ),
                        assign(
                            place(3),
                            MirValue {
                                id: MirValueId(1),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Place(place(3)),
                                    rhs: MirOperand::Place(place(2)),
                                },
                                ty: i64_t,
                                span: span(),
                            },
                        ),
                    ],
                    terminator: ret(3),
                    span: span(),
                }],
                return_ty: i64_t,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            },
            // fn2(arr: Array<i64>) -> void { arr[0] = 7; return }
            MirFunction {
                id: MirFunctionId(2),
                source: None,
                name: None,
                params: vec![MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: list_t,
                    mode: MirParamMode::Owned,
                    span: span(),
                }],
                locals: vec![],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![assign(
                        projected(
                            0,
                            vec![MirProjection::Index(MirOperand::Constant(
                                MirConstant::Int(0),
                            ))],
                        ),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(7))),
                            ty: i64_t,
                            span: span(),
                        },
                    )],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: span(),
                    },
                    span: span(),
                }],
                return_ty: void_t,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            },
        ],
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mir = ValidatedMir::new(program, ctx).expect("validated mir");
    let mut host = ArrayTestHost::new(Some(0x2000));
    let decoded = assert_decoded_parity(
        mir,
        LowerConfig::default(),
        &[Scalar::Ptr(0x2000)],
        &mut host,
        Scalar::I64(44),
    );

    // Void parameter in fn1 must be erased (leading arena + 2 LIR params, not 3).
    // Cleanup forwards and prunes the 2 scalar param slots, leaving only the list slot.
    assert_eq!(
        decoded.functions[1].sig.params,
        vec![Ty::Ptr, Ty::I64, Ty::I64]
    );
    assert_eq!(decoded.functions[1].slots.len(), 1);
    // Void return in fn2 must produce zero return lanes.
    assert!(decoded.functions[2].sig.rets.is_empty());
    // Void local and temp in fn0 contribute zero slots; cleanup also forwards
    // and prunes the remaining scalar/handle local slots.
    assert!(decoded.functions[0].slots.is_empty());
}

#[test]
fn aggregate_unsupported_carriers_classified_refusals() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f_next = interner.intern("next");
    let i64_t = int_ty(&mut types, NumericWidth::I64);
    let void_t = MirType::semantic(types.primitive(Primitive::Void));
    let never_t = MirType::semantic(types.primitive(Primitive::Never));
    let ledger_t =
        MirType::semantic(types.intern(Type::Ledger(i64_t.semantic_id(), i64_t.semantic_id())));
    let set_t = MirType::semantic(types.intern(Type::Set(i64_t.semantic_id())));
    let opaque_def = DefId(900);
    let opaque_t = MirType::semantic(types.intern(Type::Struct(opaque_def)));
    let rec_def = DefId(901);
    let rec_t = MirType::semantic(types.intern(Type::Struct(rec_def)));
    let list_t = MirType::semantic(types.intern(Type::Array(i64_t.semantic_id())));

    let check_refusal = |program: MirProgram, ctx: MirValidationContext<'_>, expected: &str| {
        let mir = ValidatedMir::new(program, ctx).expect("validated mir");
        let err = lower_program(&mir).expect_err("expected classified refusal");
        assert!(
            matches!(err, LowerError::Unsupported { feature, .. } if feature == expected),
            "expected feature `{expected}`, got {err:?}"
        );
    };

    let check_lowers = |program: MirProgram, ctx: MirValidationContext<'_>| {
        let mir = ValidatedMir::new(program, ctx).expect("validated mir");
        let lir = lower_program(&mir).expect("expected lowering to succeed");
        validate(&lir).expect("valid lir");
    };

    // Ledger local lowers cleanly.
    {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let prog = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![local(0, ledger_t)],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: span(),
                    },
                    span: span(),
                }],
                return_ty: void_t,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            }],
        };
        check_lowers(prog, ctx);
    }

    // Set local lowers cleanly.
    {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let prog = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![local(0, set_t)],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: span(),
                    },
                    span: span(),
                }],
                return_ty: void_t,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            }],
        };
        check_lowers(prog, ctx);
    }

    // Opaque struct lowers cleanly as an opaque channel handle.
    {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx.opaque_structs.insert(opaque_def);
        let prog = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![local(0, opaque_t)],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: span(),
                    },
                    span: span(),
                }],
                return_ty: void_t,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            }],
        };
        check_lowers(prog, ctx);
    }

    // Recursive struct lowers cleanly via arena-boxed self-reference (no stack overflow).
    {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx.struct_fields
            .entry(rec_def)
            .or_default()
            .insert(f_next, rec_t);
        ctx.struct_field_order.insert(rec_def, vec![f_next]);
        let prog = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![local(0, rec_t)],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: span(),
                    },
                    span: span(),
                }],
                return_ty: void_t,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            }],
        };
        check_lowers(prog, ctx);
    }

    // Never parameter must NOT be silently equated with Void.
    {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let prog = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: never_t,
                    mode: MirParamMode::Owned,
                    span: span(),
                }],
                locals: vec![],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Unreachable,
                        span: span(),
                    },
                    span: span(),
                }],
                return_ty: void_t,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            }],
        };
        check_refusal(prog, ctx, "never-param");
    }

    // Spread inside runtime array construction refused cleanly.
    {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let prog = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![local(0, list_t), local(1, list_t)],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        construct(
                            place(0),
                            MirAggregate {
                                kind: MirAggregateKind::Array,
                                ty: list_t,
                                fields: MirAggregateFields::Ordered(vec![]),
                            },
                        ),
                        construct(
                            place(1),
                            MirAggregate {
                                kind: MirAggregateKind::Array,
                                ty: list_t,
                                fields: MirAggregateFields::Ordered(vec![
                                    MirAggregateItem::Spread(MirOperand::Place(place(0))),
                                ]),
                            },
                        ),
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: span(),
                    },
                    span: span(),
                }],
                return_ty: void_t,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            }],
        };
        let mir = ValidatedMir::new(prog, ctx).expect("validated mir");
        let lir = lower_program(&mir).expect("runtime-array-spread lowers via array_extend");
        assert!(
            lir.imports
                .iter()
                .any(|imp| imp.name == radix_abi::SYMBOL_ARRAY_EXTEND),
            "expected __faber_rt_v1_array_extend import"
        );
    }
}

#[test]
fn runtime_array_bounds_checked_before_element_access() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_t = int_ty(&mut types, NumericWidth::I64);
    let u64_t = int_ty(&mut types, NumericWidth::U64);
    let u8_t = int_ty(&mut types, NumericWidth::U8);
    let array_t = MirType::semantic(types.intern(Type::Array(i64_t.semantic_id())));

    for (idx_ty, index, in_bounds) in [
        (i64_t, MirConstant::Int(-1), false),
        (i64_t, MirConstant::Int(2), false),
        (i64_t, MirConstant::Int(1), true),
        (u64_t, MirConstant::UInt(u64::MAX), false),
        (u64_t, MirConstant::UInt(2), false),
        (u8_t, MirConstant::UInt(1), true),
    ] {
        for write in [false, true] {
            for thread_arena in [false, true] {
                let element = projected(0, vec![MirProjection::Index(MirOperand::Place(place(1)))]);
                let operation = if write {
                    assign(
                        element,
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(99))),
                            ty: i64_t,
                            span: span(),
                        },
                    )
                } else {
                    assign(
                        place(2),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Place(element)),
                            ty: i64_t,
                            span: span(),
                        },
                    )
                };
                let program = MirProgram {
                    functions: vec![MirFunction {
                        id: MirFunctionId(0),
                        source: None,
                        name: None,
                        params: vec![],
                        locals: vec![local(0, array_t), local(1, idx_ty), local(2, i64_t)],
                        temps: vec![],
                        blocks: vec![MirBlock {
                            id: MirBlockId(0),
                            statements: vec![
                                construct(
                                    place(0),
                                    MirAggregate {
                                        kind: MirAggregateKind::Array,
                                        ty: array_t,
                                        fields: MirAggregateFields::Ordered(vec![
                                            MirAggregateItem::Operand(MirOperand::Constant(
                                                MirConstant::Int(10),
                                            )),
                                            MirAggregateItem::Operand(MirOperand::Constant(
                                                MirConstant::Int(20),
                                            )),
                                        ]),
                                    },
                                ),
                                assign(
                                    place(1),
                                    MirValue {
                                        id: MirValueId(0),
                                        kind: MirValueKind::Operand(MirOperand::Constant(
                                            index.clone(),
                                        )),
                                        ty: idx_ty,
                                        span: span(),
                                    },
                                ),
                                operation,
                                // Return a defined value even for a successful write.
                                assign(
                                    place(2),
                                    MirValue {
                                        id: MirValueId(2),
                                        kind: MirValueKind::Operand(MirOperand::Constant(
                                            MirConstant::Int(7),
                                        )),
                                        ty: i64_t,
                                        span: span(),
                                    },
                                ),
                            ],
                            terminator: ret(2),
                            span: span(),
                        }],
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
                let mir = ValidatedMir::new(program, ctx).expect("validated mir");
                let lowered = lower_program_with_config(
                    &mir,
                    LowerConfig {
                        thread_arena,
                        ..LowerConfig::default()
                    },
                )
                .expect("lower");
                let decoded =
                    sexp::decode(&sexp::encode(&lowered).to_string_pretty()).expect("decode");
                let checked = validate(&decoded).expect("validate lir");
                let mut host = ArrayTestHost::new(thread_arena.then_some(42));
                let args = if thread_arena {
                    vec![Scalar::Ptr(42)]
                } else {
                    vec![]
                };
                let out = run(&checked, FuncId(0), &args, &mut host).expect("oracle");
                if in_bounds {
                    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(7)]));
                    assert!(host.calls.iter().any(|name| name
                        == if write {
                            SYMBOL_ARRAY_SET
                        } else {
                            SYMBOL_ARRAY_GET
                        }));
                    assert_eq!(
                        host.arrays[&0x10_000],
                        if write { vec![10, 99] } else { vec![10, 20] }
                    );
                } else {
                    assert!(
                        matches!(
                            out,
                            Outcome::Trapped {
                                kind: TrapKind::IndexOutOfBounds,
                                ..
                            }
                        ),
                        "{index:?} write={write}: {out:?}"
                    );
                    assert!(
                        !host
                            .calls
                            .iter()
                            .any(|name| name == SYMBOL_ARRAY_GET || name == SYMBOL_ARRAY_SET),
                        "element access before trap"
                    );
                    assert_eq!(host.arrays[&0x10_000], vec![10, 20]);
                }
                assert!(host.calls.iter().any(|name| name == SYMBOL_ARRAY_LENGTH));
            }
        }
    }
}

#[test]
fn applied_struct_construct_field_access_and_nested_inline() {
    use radix_types::AppliedArg;

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_t = interner.intern("T");
    let sym_value = interner.intern("value");
    let sym_pair_a = interner.intern("A");
    let sym_pair_b = interner.intern("B");
    let sym_first = interner.intern("first");
    let sym_second = interner.intern("second");

    let i64_t = int_ty(&mut types, NumericWidth::I64);
    let f64_t = float_ty(&mut types, NumericWidth::F64);
    let t_param = MirType::semantic(types.intern(Type::Param(sym_t)));
    let a_param = MirType::semantic(types.intern(Type::Param(sym_pair_a)));
    let b_param = MirType::semantic(types.intern(Type::Param(sym_pair_b)));

    let box_def = DefId(1200);
    let box_base = types.intern(Type::Struct(box_def));
    let box_i64 = MirType::semantic(types.intern(Type::Applied(
        box_base,
        vec![AppliedArg::Type(i64_t.semantic_id())],
    )));
    let box_box_i64 = MirType::semantic(types.intern(Type::Applied(
        box_base,
        vec![AppliedArg::Type(box_i64.semantic_id())],
    )));

    let pair_def = DefId(1201);
    let pair_base = types.intern(Type::Struct(pair_def));
    let pair_i64_f64 = MirType::semantic(types.intern(Type::Applied(
        pair_base,
        vec![
            AppliedArg::Type(i64_t.semantic_id()),
            AppliedArg::Type(f64_t.semantic_id()),
        ],
    )));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.struct_type_params.insert(box_def, vec![sym_t]);
    ctx.struct_field_order.insert(box_def, vec![sym_value]);
    ctx.struct_fields
        .insert(box_def, [(sym_value, t_param)].into_iter().collect());
    ctx.struct_type_params
        .insert(pair_def, vec![sym_pair_a, sym_pair_b]);
    ctx.struct_field_order
        .insert(pair_def, vec![sym_first, sym_second]);
    ctx.struct_fields.insert(
        pair_def,
        [(sym_first, a_param), (sym_second, b_param)]
            .into_iter()
            .collect(),
    );

    // Nested Box<Box<i64>> is a BoxedStruct handle whose unboxed field is also BoxedStruct.
    let nested_repr =
        crate::layout::classify_repr(&ctx, box_box_i64, "test").expect("classify Box<Box<i64>>");
    assert_eq!(nested_repr.storage_size(), 8);
    assert!(matches!(
        nested_repr,
        crate::layout::ValueRepr::Handle(crate::layout::HandleKind::BoxedStruct(def)) if def == box_def
    ));
    let nested_unboxed = crate::layout::classify_struct_unboxed_applied(
        &ctx,
        box_box_i64.semantic_id(),
        box_def,
        &[AppliedArg::Type(box_i64.semantic_id())],
        "test",
        &std::collections::HashSet::new(),
    )
    .expect("unboxed Box<Box<i64>>");
    assert_eq!(nested_unboxed.storage_size(), 8);
    assert!(matches!(
        nested_unboxed,
        crate::layout::ValueRepr::Physical(crate::layout::PhysicalLayout {
            kind: crate::layout::AggregateLayoutKind::Struct { def, ref fields },
            ..
        }) if def == box_def
            && matches!(
                fields.as_slice(),
                [crate::layout::FieldLayout { repr: crate::layout::ValueRepr::Handle(crate::layout::HandleKind::BoxedStruct(inner)), .. }] if *inner == box_def
            )
    ));

    // Construct Box<Box<i64>> { value = Box<i64> { value = 42 } }, read outer.value.value.
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                local(0, box_i64),
                local(1, box_box_i64),
                local(2, pair_i64_f64),
                local(3, i64_t),
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    construct(
                        place(0),
                        MirAggregate {
                            kind: MirAggregateKind::Struct(box_def),
                            ty: box_i64,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: sym_value,
                                value: MirOperand::Constant(MirConstant::Int(42)),
                            }]),
                        },
                    ),
                    construct(
                        place(1),
                        MirAggregate {
                            kind: MirAggregateKind::Struct(box_def),
                            ty: box_box_i64,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: sym_value,
                                value: MirOperand::Place(place(0)),
                            }]),
                        },
                    ),
                    construct(
                        place(2),
                        MirAggregate {
                            kind: MirAggregateKind::Struct(pair_def),
                            ty: pair_i64_f64,
                            fields: MirAggregateFields::Named(vec![
                                MirNamedOperand {
                                    name: sym_first,
                                    value: MirOperand::Constant(MirConstant::Int(7)),
                                },
                                MirNamedOperand {
                                    name: sym_second,
                                    value: MirOperand::Constant(MirConstant::Float(3.5)),
                                },
                            ]),
                        },
                    ),
                    assign(
                        place(3),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(projected(
                                1,
                                vec![
                                    MirProjection::Field(sym_value),
                                    MirProjection::Field(sym_value),
                                ],
                            ))),
                            ty: i64_t,
                            span: span(),
                        },
                    ),
                ],
                terminator: ret(3),
                span: span(),
            }],
            return_ty: i64_t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let mir = ValidatedMir::new(program, ctx).expect("validated mir");
    let lir = lower_program(&mir).expect("applied struct lowers");
    let decoded = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode sexp");
    let checked = validate(&decoded).expect("validate lir");
    let mut host = ArrayTestHost::new(Some(0x1000));
    let out = run(&checked, FuncId(0), &[Scalar::Ptr(0x1000)], &mut host).expect("oracle");
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(42)]));
}

#[test]
fn applied_struct_display_format_and_valor_class() {
    use radix_abi::VALOR_CLASS_GENUS;
    use radix_types::AppliedArg;

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_t = interner.intern("T");
    let sym_value = interner.intern("value");
    let sym_tmpl = interner.intern("§");

    let i64_t = int_ty(&mut types, NumericWidth::I64);
    let text_t = MirType::semantic(types.primitive(Primitive::String));
    let val_t = MirType::semantic(types.primitive(Primitive::Value));
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));
    let t_param = MirType::semantic(types.intern(Type::Param(sym_t)));

    let box_def = DefId(1210);
    let box_base = types.intern(Type::Struct(box_def));
    let box_i64 = MirType::semantic(types.intern(Type::Applied(
        box_base,
        vec![AppliedArg::Type(i64_t.semantic_id())],
    )));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.struct_type_params.insert(box_def, vec![sym_t]);
    ctx.struct_field_order.insert(box_def, vec![sym_value]);
    ctx.struct_fields
        .insert(box_def, [(sym_value, t_param)].into_iter().collect());
    ctx.display_names.insert(box_def, "Box".to_owned());

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: val_t,
                mode: MirParamMode::Owned,
                span: span(),
            }],
            locals: vec![
                local(0, val_t),
                local(1, box_i64),
                local(2, text_t),
                local(3, bool_t),
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    construct(
                        place(1),
                        MirAggregate {
                            kind: MirAggregateKind::Struct(box_def),
                            ty: box_i64,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: sym_value,
                                value: MirOperand::Constant(MirConstant::Int(9)),
                            }]),
                        },
                    ),
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(place(2)),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::FormatString { template: sym_tmpl },
                                args: vec![MirOperand::Place(place(1))],
                                return_ty: text_t,
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(place(3)),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::TypeCheck(radix_mir::MirTypeCheckOp {
                                    ty: box_i64,
                                    positive: true,
                                }),
                                args: vec![MirOperand::Place(place(0))],
                                return_ty: bool_t,
                            },
                        },
                        span: span(),
                    },
                ],
                terminator: ret(2),
                span: span(),
            }],
            return_ty: text_t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let mir = ValidatedMir::new(program, ctx).expect("validated mir");
    let lir = lower_program(&mir).expect("applied struct display & value type-check lower");
    validate(&lir).expect("valid lir");
    let val_is_idx = lir
        .imports
        .iter()
        .find(|imp| imp.name == radix_abi::SYMBOL_VALOR_IS)
        .expect("valor_is import")
        .id;
    let found_genus = lir.functions[0].blocks.iter().flat_map(|b| &b.insts).any(|inst| {
        matches!(&inst.op, Op::CallImport { import, args } if *import == val_is_idx && args.len() == 4)
    });
    assert!(
        found_genus,
        "expected CallImport for valor_is with VALOR_CLASS_GENUS ({VALOR_CLASS_GENUS})"
    );
    let has_box_name = lir
        .data
        .iter()
        .any(|d| String::from_utf8_lossy(&d.bytes).contains("Box"));
    assert!(has_box_name, "expected display data to include struct name");
}

#[test]
fn applied_struct_recursive_self_ref_and_refusals() {
    use radix_types::AppliedArg;

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_t = interner.intern("T");
    let sym_val = interner.intern("val");
    let sym_next = interner.intern("next");

    let i64_t = int_ty(&mut types, NumericWidth::I64);
    let void_t = MirType::semantic(types.primitive(Primitive::Void));
    let t_param = MirType::semantic(types.intern(Type::Param(sym_t)));

    let node_def = DefId(1220);
    let node_base = types.intern(Type::Struct(node_def));
    let node_t = types.intern(Type::Applied(
        node_base,
        vec![AppliedArg::Type(t_param.semantic_id())],
    ));
    let opt_node_t = MirType::semantic(types.intern(Type::Option(node_t)));
    let node_i64 = MirType::semantic(types.intern(Type::Applied(
        node_base,
        vec![AppliedArg::Type(i64_t.semantic_id())],
    )));
    // Mirror `materialize_applied_class_fields`: instantiated field wrapper exists in `TypeTable`.
    let _ = types.intern(Type::Option(node_i64.semantic_id()));

    // 1. Recursive Node<T> { val: T, next: Node<T>? } lowers cleanly as Node<i64>.
    {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx.struct_type_params.insert(node_def, vec![sym_t]);
        ctx.struct_field_order
            .insert(node_def, vec![sym_val, sym_next]);
        ctx.struct_fields.insert(
            node_def,
            [(sym_val, t_param), (sym_next, opt_node_t)]
                .into_iter()
                .collect(),
        );
        let repr =
            crate::layout::classify_repr(&ctx, node_i64, "test").expect("classify Node<i64>");
        assert!(matches!(
            repr,
            crate::layout::ValueRepr::Handle(crate::layout::HandleKind::BoxedStruct(d)) if d == node_def
        ));
        let unboxed = crate::layout::classify_struct_unboxed_applied(
            &ctx,
            node_i64.semantic_id(),
            node_def,
            &[AppliedArg::Type(i64_t.semantic_id())],
            "test",
            &std::collections::HashSet::new(),
        )
        .expect("unboxed Node<i64>");
        assert!(matches!(
            unboxed,
            crate::layout::ValueRepr::Physical(crate::layout::PhysicalLayout {
                kind: crate::layout::AggregateLayoutKind::Struct { def, ref fields },
                ..
            }) if def == node_def
                && fields.len() == 2
                && matches!(
                    &fields[1].repr,
                    crate::layout::ValueRepr::Physical(crate::layout::PhysicalLayout {
                        kind: crate::layout::AggregateLayoutKind::Option { payload, .. },
                        ..
                    }) if matches!(
                        payload.as_ref(),
                        crate::layout::ValueRepr::Handle(crate::layout::HandleKind::BoxedStruct(d)) if *d == node_def
                    )
                )
        ));

        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: node_i64,
                    mode: MirParamMode::Owned,
                    span: span(),
                }],
                locals: vec![local(0, node_i64), local(1, i64_t)],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![assign(
                        place(1),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(projected(
                                0,
                                vec![MirProjection::Field(sym_val)],
                            ))),
                            ty: i64_t,
                            span: span(),
                        },
                    )],
                    terminator: ret(1),
                    span: span(),
                }],
                return_ty: i64_t,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            }],
        };
        let mir = ValidatedMir::new(program, ctx).expect("validated mir");
        let lir = lower_program(&mir).expect("recursive applied struct lowers");
        validate(&lir).expect("valid lir");
    }

    // 1b. Direct recursive generic struct projection (RecBox<i64>.next.val) derefs BoxedStruct with applied args.
    {
        let rec_def = DefId(1223);
        let rec_base = types.intern(Type::Struct(rec_def));
        let rec_t = MirType::semantic(types.intern(Type::Applied(
            rec_base,
            vec![AppliedArg::Type(t_param.semantic_id())],
        )));
        let rec_i64 = MirType::semantic(types.intern(Type::Applied(
            rec_base,
            vec![AppliedArg::Type(i64_t.semantic_id())],
        )));
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx.struct_type_params.insert(rec_def, vec![sym_t]);
        ctx.struct_field_order
            .insert(rec_def, vec![sym_val, sym_next]);
        ctx.struct_fields.insert(
            rec_def,
            [(sym_val, t_param), (sym_next, rec_t)]
                .into_iter()
                .collect(),
        );
        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: rec_i64,
                    mode: MirParamMode::Owned,
                    span: span(),
                }],
                locals: vec![local(0, rec_i64), local(1, i64_t)],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![assign(
                        place(1),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(projected(
                                0,
                                vec![
                                    MirProjection::Field(sym_next),
                                    MirProjection::Field(sym_val),
                                ],
                            ))),
                            ty: i64_t,
                            span: span(),
                        },
                    )],
                    terminator: ret(1),
                    span: span(),
                }],
                return_ty: i64_t,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            }],
        };
        let mir = ValidatedMir::new(program, ctx).expect("validated mir");
        let lir = lower_program(&mir).expect("recursive applied deref projection lowers");
        validate(&lir).expect("valid lir");
    }

    // 2. Non-nominal Applied(Primitive::Int, [i64]) is refused cleanly.
    {
        let bad_ty = MirType::semantic(types.intern(Type::Applied(
            i64_t.semantic_id(),
            vec![AppliedArg::Type(i64_t.semantic_id())],
        )));
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![local(0, bad_ty)],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: span(),
                    },
                    span: span(),
                }],
                return_ty: void_t,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            }],
        };
        let mir = ValidatedMir::new(program, ctx).expect("validated mir");
        let err = lower_program(&mir).expect_err("non-nominal applied refused");
        assert!(
            matches!(
                err,
                LowerError::Unsupported {
                    feature: "applied-type",
                    ..
                }
            ),
            "expected applied-type refusal, got {err:?}"
        );
    }

    // 3. Arity mismatch Applied(Box, [i64, i64]) is refused cleanly.
    {
        let box_def = DefId(1221);
        let box_base = types.intern(Type::Struct(box_def));
        let bad_ty = MirType::semantic(types.intern(Type::Applied(
            box_base,
            vec![
                AppliedArg::Type(i64_t.semantic_id()),
                AppliedArg::Type(i64_t.semantic_id()),
            ],
        )));
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx.struct_type_params.insert(box_def, vec![sym_t]);
        ctx.struct_field_order.insert(box_def, vec![sym_val]);
        ctx.struct_fields
            .insert(box_def, [(sym_val, t_param)].into_iter().collect());
        let err =
            crate::layout::classify_repr(&ctx, bad_ty, "test").expect_err("arity mismatch refused");
        assert!(
            matches!(
                err,
                LowerError::Unsupported {
                    feature: "applied-type",
                    ..
                }
            ),
            "expected applied-type refusal, got {err:?}"
        );
    }

    // 4. Missing struct_type_params for Applied(Box, [i64]) is refused cleanly.
    {
        let box_def = DefId(1222);
        let box_base = types.intern(Type::Struct(box_def));
        let bad_ty = MirType::semantic(types.intern(Type::Applied(
            box_base,
            vec![AppliedArg::Type(i64_t.semantic_id())],
        )));
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx.struct_field_order.insert(box_def, vec![sym_val]);
        ctx.struct_fields
            .insert(box_def, [(sym_val, t_param)].into_iter().collect());
        let err =
            crate::layout::classify_repr(&ctx, bad_ty, "test").expect_err("missing params refused");
        assert!(
            matches!(
                err,
                LowerError::Unsupported {
                    feature: "applied-type",
                    ..
                }
            ),
            "expected applied-type refusal, got {err:?}"
        );
    }
}

#[test]
fn aliased_point_construct_lowers_and_projects() {
    use radix_types::{
        SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpacePredicateExpr,
        SpaceRef,
    };

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_x = interner.intern("x");
    let sym_y = interner.intern("y");
    let i64_t = int_ty(&mut types, NumericWidth::I64);
    let space_def = DefId(9100);
    let domain_x = SpaceAxisDomain::IntRange {
        start: SpaceAxisValue::Int(0),
        end: SpaceAxisValue::Int(100),
        inclusive: true,
        step: 1,
    };
    let domain_y = SpaceAxisDomain::IntRange {
        start: SpaceAxisValue::Int(0),
        end: SpaceAxisValue::Int(100),
        inclusive: true,
        step: 1,
    };
    let extent_x = domain_x.compute_extent(&mut types).expect("x extent");
    let extent_y = domain_y.compute_extent(&mut types).expect("y extent");
    let spec = SpaceDomainSpec {
        space_def_id: space_def,
        type_param_names: Vec::new(),
        axes: vec![
            SpaceAxisSpec {
                def_id: DefId(9101),
                origin: None,
                name: sym_x,
                order: 0,
                ty: i64_t.semantic_id(),
                domain: domain_x,
                extent: extent_x,
                requires_runtime_uniqueness_check: false,
            },
            SpaceAxisSpec {
                def_id: DefId(9102),
                origin: None,
                name: sym_y,
                order: 1,
                ty: i64_t.semantic_id(),
                domain: domain_y,
                extent: extent_y,
                requires_runtime_uniqueness_check: false,
            },
        ],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    types.register_space_domain(space_def, spec);

    let point_ty = types.point(SpaceRef::Named(space_def));
    let inner_alias = types.intern(Type::Alias(DefId(9103), point_ty));
    let outer_alias = MirType::semantic(types.intern(Type::Alias(DefId(9104), inner_alias)));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: i64_t,
                    mode: MirParamMode::Owned,
                    span: span(),
                },
                MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty: i64_t,
                    mode: MirParamMode::Owned,
                    span: span(),
                },
            ],
            locals: vec![
                local(0, i64_t),
                local(1, i64_t),
                local(2, outer_alias),
                local(3, i64_t),
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    construct(
                        place(2),
                        MirAggregate {
                            kind: MirAggregateKind::Point,
                            ty: outer_alias,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Place(place(0))),
                                MirAggregateItem::Operand(MirOperand::Place(place(1))),
                            ]),
                        },
                    ),
                    assign(
                        place(3),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Sub,
                                lhs: MirOperand::Place(projected(
                                    2,
                                    vec![MirProjection::Field(sym_x)],
                                )),
                                rhs: MirOperand::Place(projected(
                                    2,
                                    vec![MirProjection::Field(sym_y)],
                                )),
                            },
                            ty: i64_t,
                            span: span(),
                        },
                    ),
                ],
                terminator: ret(3),
                span: span(),
            }],
            return_ty: i64_t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };

    // `radix-mir`'s validator rejects unpeeled `Type::Alias` wrapping `Type::Point` in
    // `validate_point_aggregate` and `project_field`, while `radix-mir-lower` can emit the
    // original aliased `point_ty` after normalizing it. Call `lower_function` directly to
    // verify `lower_construct` (and field projection) peel chained aliases end-to-end.
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let i64_info = scalar(Ty::I64, ScalarPolicy::TrappingSigned, 64);
    let i64_repr = ValueRepr::Scalar(i64_info);
    let sig_info = FnSigInfo {
        lir_id: FuncId(0),
        sig: Sig {
            params: vec![Ty::I64, Ty::I64],
            rets: vec![Ty::I64],
            cc: CallConv::FaberFast,
        },
        param_reprs: vec![i64_repr.clone(), i64_repr.clone()],
        param_by_ref: vec![false, false],
        param_tys: vec![i64_t.semantic_id(), i64_t.semantic_id()],
        ret_repr: i64_repr,
        ret_out: false,
        err_repr: None,
        err_out: false,
        has_closure_env: false,
        env_local: None,
        is_generator: false,
    };
    let fn_map = HashMap::from([(MirFunctionId(0), sig_info.clone())]);
    let def_index = HashMap::new();
    let closure_envs = HashMap::new();
    let channel_handles = HashSet::new();
    let handler_targets = HashMap::new();
    let handler_routes = HashSet::new();
    let mut aux = structural_eq_helper::AuxFuncs::new(1);
    let mut data = DataTable::new();
    let mut imports = ImportTable::new(false);
    let lowered_fn = lower_function(
        &program.functions[0],
        "aliased_point_construct".into(),
        &sig_info,
        &fn_map,
        &def_index,
        &closure_envs,
        &mut aux,
        false,
        None,
        &channel_handles,
        &handler_targets,
        &handler_routes,
        &ctx,
        &types,
        Some(&interner),
        &mut data,
        &mut imports,
        LowerConfig {
            thread_arena: false,
            inline_host_rt: false,
        },
    )
    .expect("aliased point construct lowers");
    let lir = Program {
        name: "aliased_point_test".into(),
        data: data.into_vec(),
        imports: imports.into_vec(),
        functions: vec![lowered_fn],
        entries: vec![radix_lir::Entry {
            name: "aliased_point_construct".into(),
            func: FuncId(0),
            kind: radix_lir::EntryKind::Export,
        }],
    };
    let checked = validate(&lir).expect("valid lir");
    let out = run(
        &checked,
        FuncId(0),
        &[Scalar::I64(42), Scalar::I64(10)],
        &mut NoopHost,
    )
    .expect("oracle run");
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(32)]));
}
