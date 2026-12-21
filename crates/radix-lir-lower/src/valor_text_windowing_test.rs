//! Decoded-LIR oracle tests for `Array`/`Map -> Handle(Value)` construction,
//! `ReleaseStorage` non-channel no-ops, `Text`/`Ascii` scalar indexing and
//! `Text`/`Ascii`/`RuntimeArray` interval windowing, and `Ascii -> Text` field stores.

use crate::*;
use radix_abi::{
    SYMBOL_ARRAY_GET, SYMBOL_ARRAY_LENGTH, SYMBOL_ARRAY_NEW, SYMBOL_ARRAY_OPT_OUT,
    SYMBOL_ARRAY_PUSH, SYMBOL_ARRAY_WINDOW, SYMBOL_ASCII_FROM_TEXT, SYMBOL_MAP_NEW, SYMBOL_MAP_PUT,
    SYMBOL_SERMO_RELEASE_STORAGE, SYMBOL_TEXT_FROM_ASCII, SYMBOL_TEXT_INDEX, SYMBOL_TEXT_INDEX_OPT,
    SYMBOL_TEXT_RANGE, SYMBOL_TRAP, SYMBOL_VALOR_ARRAY, SYMBOL_VALOR_ASCII, SYMBOL_VALOR_I1,
    SYMBOL_VALOR_I64, SYMBOL_VALOR_MAP, SYMBOL_VALOR_NIHIL, SYMBOL_VALOR_TEXT, VALUE_KIND_TEXT,
    VALUE_KIND_VALOR,
};
use radix_lexer::{Interner, Span};
use radix_lir::Import;
use radix_lir::semantics::Scalar;
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock,
    MirCollectionOp, MirInterner, MirIntrinsic, MirKeyValueOperand, MirLocal, MirNamedOperand,
    MirParam, MirParamMode, MirPlace, MirProgram, MirProjection, MirRuntimeCall, MirSermoOp,
    MirStatement, MirTerminator, MirValidationContext,
};
use radix_types::IndexExpr;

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

fn param(id: u32, ty: MirType) -> MirParam {
    MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode: MirParamMode::Owned,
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

fn ret_unit() -> MirTerminator {
    MirTerminator {
        kind: MirTerminatorKind::Return(None),
        span: span(),
    }
}

fn i64_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64))
}

fn interval_ty(types: &mut TypeTable, elem: MirType) -> MirType {
    let step = types.intern_index(IndexExpr::Literal(1));
    MirType::semantic(types.intern(Type::Range(elem.semantic_id(), step)))
}

fn lower_and_run(
    prog: MirProgram,
    types: TypeTable,
    interner: &Interner,
    opaque_structs: &[DefId],
    args: &[Scalar],
    host: &mut impl RuntimeHost,
) -> (Program, Outcome) {
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(interner);
    for &def in opaque_structs {
        ctx.opaque_structs.insert(def);
    }
    let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("LIR lowering succeeds");
    let encoded1 = sexp::encode(&lir).to_string_pretty();
    let decoded = sexp::decode(&encoded1).expect("LIR decode");
    assert_eq!(encoded1, sexp::encode(&decoded).to_string_pretty());
    let checked = validate(&decoded).expect("decoded LIR validates");
    let out = run(&checked, FuncId(0), args, host).expect("oracle run");
    (lir, out)
}

#[derive(Default)]
struct RecordingHost {
    calls: Vec<String>,
    map_new_args: Vec<(i32, i32)>,
    array_new_args: Vec<i32>,
    pushed: Vec<i64>,
    map_puts: Vec<(i64, i64)>,
    spread_items: Vec<i64>,
    text_indices: Vec<i64>,
    opt_array_indices: Vec<i64>,
    traps: Vec<String>,
}

impl RuntimeHost for RecordingHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        _mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        self.calls.push(import.name.clone());
        match import.name.as_str() {
            SYMBOL_ARRAY_NEW => {
                if let Some(Scalar::I32(k)) = args.get(1) {
                    self.array_new_args.push(*k);
                }
                Ok(Some(Scalar::Ptr(0x1000)))
            }
            SYMBOL_ARRAY_PUSH => {
                if let Some(Scalar::I64(v)) = args.get(2) {
                    self.pushed.push(*v);
                }
                Ok(Some(args[1]))
            }
            SYMBOL_ARRAY_LENGTH => Ok(Some(Scalar::I64(
                i64::try_from(self.spread_items.len()).unwrap_or(0),
            ))),
            SYMBOL_ARRAY_GET => {
                let idx = match args.get(2) {
                    Some(Scalar::I64(i)) => usize::try_from(*i).unwrap_or(0),
                    _ => 0,
                };
                Ok(Some(Scalar::I64(self.spread_items[idx])))
            }
            SYMBOL_ARRAY_WINDOW => Ok(Some(Scalar::Ptr(0x1500))),
            SYMBOL_ARRAY_OPT_OUT => {
                let idx = match args.get(3) {
                    Some(Scalar::I64(i)) => *i,
                    _ => panic!("expected i64 index for array_opt_out"),
                };
                self.opt_array_indices.push(idx);
                Ok(Some(Scalar::I8(0)))
            }
            SYMBOL_MAP_NEW => {
                if let (Some(Scalar::I32(k)), Some(Scalar::I32(v))) = (args.get(1), args.get(2)) {
                    self.map_new_args.push((*k, *v));
                }
                Ok(Some(Scalar::Ptr(0x2000)))
            }
            SYMBOL_MAP_PUT => {
                if let (Some(Scalar::I64(k)), Some(Scalar::I64(v))) = (args.get(2), args.get(3)) {
                    self.map_puts.push((*k, *v));
                }
                Ok(Some(args[1]))
            }
            SYMBOL_TEXT_FROM_ASCII => Ok(Some(Scalar::Ptr(0x3100))),
            SYMBOL_ASCII_FROM_TEXT => Ok(Some(Scalar::Ptr(0x3200))),
            SYMBOL_TEXT_INDEX => {
                if let Some(Scalar::I64(i)) = args.get(2) {
                    self.text_indices.push(*i);
                }
                Ok(Some(Scalar::Ptr(0x3300)))
            }
            SYMBOL_TEXT_INDEX_OPT => {
                if let Some(Scalar::I64(i)) = args.get(2) {
                    self.text_indices.push(*i);
                }
                Ok(Some(Scalar::Ptr(0x3350)))
            }
            SYMBOL_TEXT_RANGE => Ok(Some(Scalar::Ptr(0x3400))),
            SYMBOL_VALOR_I64 => Ok(Some(Scalar::Ptr(0x4100))),
            SYMBOL_VALOR_I1 => Ok(Some(Scalar::Ptr(0x4200))),
            SYMBOL_VALOR_ASCII => Ok(Some(Scalar::Ptr(0x4300))),
            SYMBOL_VALOR_TEXT => Ok(Some(Scalar::Ptr(0x4400))),
            SYMBOL_VALOR_NIHIL => Ok(Some(Scalar::Ptr(0x4500))),
            SYMBOL_VALOR_ARRAY => Ok(Some(Scalar::Ptr(0x4600))),
            SYMBOL_VALOR_MAP => Ok(Some(Scalar::Ptr(0x4700))),
            SYMBOL_SERMO_RELEASE_STORAGE => Ok(None),
            SYMBOL_TRAP => {
                if let Some(Scalar::Ptr(p)) = args.get(1) {
                    let len_bytes = _mem.read(*p, 8).unwrap_or(&[0; 8]);
                    let len =
                        i64::from_le_bytes(len_bytes.try_into().unwrap_or([0; 8])).max(0) as usize;
                    let bytes = _mem.read(*p + 8, len).unwrap_or(&[]);
                    self.traps.push(String::from_utf8_lossy(bytes).into_owned());
                }
                Ok(None)
            }
            other => panic!("unexpected import {other}"),
        }
    }
}

#[test]
fn value_array_construct_boxes_mixed_items_and_spread() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64t = i64_ty(&mut types);
    let value_ty = MirType::semantic(types.primitive(Primitive::Value));
    let arr_i64 = MirType::semantic(types.intern(Type::Array(i64t.semantic_id())));
    let mut interner = interner;
    let hi_sym = interner.intern("hi");

    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, arr_i64)],
            locals: vec![local(0, arr_i64), local(1, value_ty)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![construct(
                    place(1),
                    MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: value_ty,
                        fields: MirAggregateFields::Ordered(vec![
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Ascii(
                                hi_sym,
                            ))),
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(7))),
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Bool(
                                true,
                            ))),
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Nil)),
                            MirAggregateItem::Spread(MirOperand::Place(place(0))),
                        ]),
                    },
                )],
                ret(1),
            )],
            return_ty: value_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };

    let mut host = RecordingHost {
        spread_items: vec![10, 20],
        ..Default::default()
    };
    let (_, out) = lower_and_run(
        prog,
        types,
        &interner,
        &[],
        &[Scalar::Ptr(0), Scalar::Ptr(0x9000)],
        &mut host,
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::Ptr(0x4600)]));
    assert_eq!(
        host.array_new_args,
        vec![i32::try_from(VALUE_KIND_VALOR).unwrap()]
    );
    assert!(host.calls.contains(&SYMBOL_VALOR_ASCII.to_owned()));
    assert!(host.calls.contains(&SYMBOL_VALOR_I1.to_owned()));
    assert!(host.calls.contains(&SYMBOL_VALOR_NIHIL.to_owned()));
    assert_eq!(
        host.calls
            .iter()
            .filter(|c| c.as_str() == SYMBOL_VALOR_I64)
            .count(),
        3,
        "1 direct i64 + 2 spread i64 items must be boxed"
    );
    assert_eq!(host.pushed.len(), 6);
    assert_eq!(
        host.calls.last().map(String::as_str),
        Some(SYMBOL_VALOR_ARRAY)
    );
}

#[test]
fn value_map_construct_converts_ascii_keys_and_boxes_nested_values() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let i64t = i64_ty(&mut types);
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let value_ty = MirType::semantic(types.primitive(Primitive::Value));
    let arr_i64 = MirType::semantic(types.intern(Type::Array(i64t.semantic_id())));
    let map_ti =
        MirType::semantic(types.intern(Type::Map(text_ty.semantic_id(), i64t.semantic_id())));
    let k_ascii = interner.intern("ak");
    let k_text = interner.intern("tk");

    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, arr_i64), param(1, map_ti)],
            locals: vec![local(0, arr_i64), local(1, map_ti), local(2, value_ty)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![construct(
                    place(2),
                    MirAggregate {
                        kind: MirAggregateKind::Map,
                        ty: value_ty,
                        fields: MirAggregateFields::Keyed(vec![
                            MirKeyValueOperand {
                                key: MirOperand::Constant(MirConstant::Ascii(k_ascii)),
                                value: MirOperand::Place(place(0)),
                            },
                            MirKeyValueOperand {
                                key: MirOperand::Constant(MirConstant::String(k_text)),
                                value: MirOperand::Place(place(1)),
                            },
                        ]),
                    },
                )],
                ret(2),
            )],
            return_ty: value_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };

    let mut host = RecordingHost::default();
    let (_, out) = lower_and_run(
        prog,
        types,
        &interner,
        &[],
        &[Scalar::Ptr(0), Scalar::Ptr(0x8000), Scalar::Ptr(0x8100)],
        &mut host,
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::Ptr(0x4700)]));
    assert_eq!(
        host.map_new_args,
        vec![(
            i32::try_from(VALUE_KIND_TEXT).unwrap(),
            i32::try_from(VALUE_KIND_VALOR).unwrap(),
        )]
    );
    let conv_pos = host
        .calls
        .iter()
        .position(|c| c == SYMBOL_TEXT_FROM_ASCII)
        .expect("ascii key must convert via text_from_ascii");
    let put_pos = host
        .calls
        .iter()
        .position(|c| c == SYMBOL_MAP_PUT)
        .expect("map_put must be called");
    assert!(conv_pos < put_pos, "text_from_ascii must precede map_put");
    assert_eq!(host.map_puts[0].0, 0x3100);
    assert!(host.calls.contains(&SYMBOL_VALOR_ARRAY.to_owned()));
    assert!(host.calls.contains(&SYMBOL_VALOR_MAP.to_owned()));
    assert_eq!(host.map_puts[0].1, 0x4600);
    assert_eq!(host.map_puts[1].1, 0x4700);
}

#[test]
fn release_storage_is_noop_on_non_channels_and_calls_runtime_on_channel() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64t = i64_ty(&mut types);
    let opt_i64 = MirType::semantic(types.intern(Type::Option(i64t.semantic_id())));
    let arr_i64 = MirType::semantic(types.intern(Type::Array(i64t.semantic_id())));
    let chan_def = DefId(99);
    let chan_ty = MirType::semantic(types.intern(Type::Struct(chan_def)));
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));

    let mk_prog = |arg_ty: MirType| MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, arg_ty)],
            locals: vec![local(0, arg_ty)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Channel(MirSermoOp::ReleaseStorage),
                            args: vec![MirOperand::Place(place(0))],
                            return_ty: unit_ty,
                        },
                    },
                    span: span(),
                }],
                ret_unit(),
            )],
            return_ty: unit_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };

    let mk_local_prog = |arg_ty: MirType, init: MirStatement| MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, arg_ty)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![
                    init,
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Channel(MirSermoOp::ReleaseStorage),
                                args: vec![MirOperand::Place(place(0))],
                                return_ty: unit_ty,
                            },
                        },
                        span: span(),
                    },
                ],
                ret_unit(),
            )],
            return_ty: unit_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };

    let mut host = RecordingHost::default();
    let (lir, out) = lower_and_run(
        mk_local_prog(
            opt_i64,
            assign(
                place(0),
                MirValue {
                    id: MirValueId(0),
                    ty: opt_i64,
                    kind: MirValueKind::Option(radix_mir::MirOptionOp::None),
                    span: span(),
                },
            ),
        ),
        types.clone(),
        &interner,
        &[],
        &[Scalar::Ptr(0)],
        &mut host,
    );
    assert_eq!(out, Outcome::Returned(vec![]));
    assert!(
        !lir.imports
            .iter()
            .any(|imp| imp.name == SYMBOL_SERMO_RELEASE_STORAGE),
        "Option<i64> ReleaseStorage must not import channel_release_storage"
    );
    assert!(host.calls.is_empty());

    let mut host = RecordingHost::default();
    let (lir, out) = lower_and_run(
        mk_prog(arr_i64),
        types.clone(),
        &interner,
        &[],
        &[Scalar::Ptr(0), Scalar::Ptr(0x5000)],
        &mut host,
    );
    assert_eq!(out, Outcome::Returned(vec![]));
    assert!(
        !lir.imports
            .iter()
            .any(|imp| imp.name == SYMBOL_SERMO_RELEASE_STORAGE),
        "RuntimeArray ReleaseStorage must not import channel_release_storage"
    );
    assert!(host.calls.is_empty());

    let mut host = RecordingHost::default();
    let (lir, out) = lower_and_run(
        mk_prog(chan_ty),
        types,
        &interner,
        &[chan_def],
        &[Scalar::Ptr(0), Scalar::Ptr(0x6000)],
        &mut host,
    );
    assert_eq!(out, Outcome::Returned(vec![]));
    assert!(
        lir.imports
            .iter()
            .any(|imp| imp.name == SYMBOL_SERMO_RELEASE_STORAGE)
    );
    assert_eq!(host.calls, vec![SYMBOL_SERMO_RELEASE_STORAGE]);
}

#[test]
fn text_ascii_and_array_indexing_and_interval_windowing() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64t = i64_ty(&mut types);
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let ascii_ty = MirType::semantic(types.primitive(Primitive::Ascii));
    let arr_i64 = MirType::semantic(types.intern(Type::Array(i64t.semantic_id())));
    let iv_ty = interval_ty(&mut types, i64t);

    // 1. Text[i] via MirProjection::Index
    let mut host = RecordingHost::default();
    let proj_place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(2),
        ))],
    };
    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, text_ty)],
            locals: vec![local(0, text_ty), local(1, text_ty)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![assign(
                    place(1),
                    MirValue {
                        id: MirValueId(0),
                        ty: text_ty,
                        kind: MirValueKind::Operand(MirOperand::Place(proj_place)),
                        span: span(),
                    },
                )],
                ret(1),
            )],
            return_ty: text_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let (_, out) = lower_and_run(
        prog,
        types.clone(),
        &interner,
        &[],
        &[Scalar::Ptr(0), Scalar::Ptr(0x7000)],
        &mut host,
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::Ptr(0x3300)]));
    assert_eq!(host.calls, vec![SYMBOL_TEXT_INDEX]);
    assert_eq!(host.text_indices, vec![2]);

    // 2. Ascii[i] via MirProjection::Index (must convert text_from_ascii -> text_index -> ascii_from_text)
    let mut host = RecordingHost::default();
    let proj_place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(1),
        ))],
    };
    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, ascii_ty)],
            locals: vec![local(0, ascii_ty), local(1, ascii_ty)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![assign(
                    place(1),
                    MirValue {
                        id: MirValueId(0),
                        ty: ascii_ty,
                        kind: MirValueKind::Operand(MirOperand::Place(proj_place)),
                        span: span(),
                    },
                )],
                ret(1),
            )],
            return_ty: ascii_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let (_, out) = lower_and_run(
        prog,
        types.clone(),
        &interner,
        &[],
        &[Scalar::Ptr(0), Scalar::Ptr(0x7100)],
        &mut host,
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::Ptr(0x3200)]));
    assert_eq!(
        host.calls,
        vec![
            SYMBOL_TEXT_FROM_ASCII,
            SYMBOL_TEXT_INDEX,
            SYMBOL_ASCII_FROM_TEXT,
        ]
    );
    assert_eq!(host.text_indices, vec![1]);

    // 3. Text[a..b] via MirProjection::Index
    let mut host = RecordingHost::default();
    let proj_place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Index(MirOperand::Place(place(1)))],
    };
    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, text_ty), param(1, iv_ty)],
            locals: vec![local(0, text_ty), local(1, iv_ty), local(2, text_ty)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![assign(
                    place(2),
                    MirValue {
                        id: MirValueId(0),
                        ty: text_ty,
                        kind: MirValueKind::Operand(MirOperand::Place(proj_place)),
                        span: span(),
                    },
                )],
                ret(2),
            )],
            return_ty: text_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let (_, out) = lower_and_run(
        prog,
        types.clone(),
        &interner,
        &[],
        &[Scalar::Ptr(0), Scalar::Ptr(0x7000), Scalar::Ptr(0x7200)],
        &mut host,
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::Ptr(0x3400)]));
    assert_eq!(host.calls, vec![SYMBOL_TEXT_RANGE]);

    // 4. RuntimeArray[a..b] via MirProjection::Index
    let mut host = RecordingHost::default();
    let proj_place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Index(MirOperand::Place(place(1)))],
    };
    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, arr_i64), param(1, iv_ty)],
            locals: vec![local(0, arr_i64), local(1, iv_ty), local(2, arr_i64)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![assign(
                    place(2),
                    MirValue {
                        id: MirValueId(0),
                        ty: arr_i64,
                        kind: MirValueKind::Operand(MirOperand::Place(proj_place)),
                        span: span(),
                    },
                )],
                ret(2),
            )],
            return_ty: arr_i64,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let (_, out) = lower_and_run(
        prog,
        types.clone(),
        &interner,
        &[],
        &[Scalar::Ptr(0), Scalar::Ptr(0x7300), Scalar::Ptr(0x7200)],
        &mut host,
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::Ptr(0x1500)]));
    assert_eq!(host.calls, vec![SYMBOL_ARRAY_WINDOW]);

    // 5. RuntimeArray[a..b] via MirCollectionOp::Index
    let mut host = RecordingHost::default();
    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, arr_i64), param(1, iv_ty)],
            locals: vec![local(0, arr_i64), local(1, iv_ty), local(2, arr_i64)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(place(2)),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::Index),
                            args: vec![MirOperand::Place(place(0)), MirOperand::Place(place(1))],
                            return_ty: arr_i64,
                        },
                    },
                    span: span(),
                }],
                ret(2),
            )],
            return_ty: arr_i64,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let (_, out) = lower_and_run(
        prog,
        types.clone(),
        &interner,
        &[],
        &[Scalar::Ptr(0), Scalar::Ptr(0x7300), Scalar::Ptr(0x7200)],
        &mut host,
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::Ptr(0x1500)]));
    assert_eq!(host.calls, vec![SYMBOL_ARRAY_WINDOW]);

    // 6. Ascii[a..b] via MirCollectionOp::Index (text_from_ascii -> text_range -> ascii_from_text)
    let mut host = RecordingHost::default();
    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, ascii_ty), param(1, iv_ty)],
            locals: vec![local(0, ascii_ty), local(1, iv_ty), local(2, ascii_ty)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(place(2)),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::Index),
                            args: vec![MirOperand::Place(place(0)), MirOperand::Place(place(1))],
                            return_ty: ascii_ty,
                        },
                    },
                    span: span(),
                }],
                ret(2),
            )],
            return_ty: ascii_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let (_, out) = lower_and_run(
        prog,
        types,
        &interner,
        &[],
        &[Scalar::Ptr(0), Scalar::Ptr(0x7100), Scalar::Ptr(0x7200)],
        &mut host,
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::Ptr(0x3200)]));
    assert_eq!(
        host.calls,
        vec![
            SYMBOL_TEXT_FROM_ASCII,
            SYMBOL_TEXT_RANGE,
            SYMBOL_ASCII_FROM_TEXT,
        ]
    );
}

#[test]
fn ascii_into_text_record_field_store_converts_via_text_from_ascii() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let ascii_sym = interner.intern("hello");
    let field_sym = interner.intern("label");
    let rec_ty = MirType::semantic(types.intern(Type::Record(
        std::iter::once((field_sym, text_ty.semantic_id())).collect(),
    )));

    let field_place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Field(field_sym)],
    };
    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, rec_ty), local(1, text_ty)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![
                    construct(
                        place(0),
                        MirAggregate {
                            kind: MirAggregateKind::Record,
                            ty: rec_ty,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: field_sym,
                                value: MirOperand::Constant(MirConstant::Ascii(ascii_sym)),
                            }]),
                        },
                    ),
                    assign(
                        place(1),
                        MirValue {
                            id: MirValueId(0),
                            ty: text_ty,
                            kind: MirValueKind::Operand(MirOperand::Place(field_place)),
                            span: span(),
                        },
                    ),
                ],
                ret(1),
            )],
            return_ty: text_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };

    let mut host = RecordingHost::default();
    let (_, out) = lower_and_run(prog, types, &interner, &[], &[Scalar::Ptr(0)], &mut host);
    assert_eq!(out, Outcome::Returned(vec![Scalar::Ptr(0x3100)]));
    assert_eq!(host.calls, vec![SYMBOL_TEXT_FROM_ASCII]);
}

#[test]
fn runtime_array_u128_overflow_index_traps_or_returns_none() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64t = i64_ty(&mut types);
    let u128t =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(128)));
    let arr_i64 = MirType::semantic(types.intern(Type::Array(i64t.semantic_id())));
    let opt_i64 = MirType::semantic(types.intern(Type::Option(i64t.semantic_id())));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let huge_idx = Scalar::I128(1_i128 << 64);

    // 1. MirProjection::Index with u128 (1 << 64) must trap ProgramLogic with
    // `integer index out of range` (never wrap to 0 or report plain IndexOutOfBounds).
    let proj_place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Index(MirOperand::Place(place(1)))],
    };
    let proj_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, arr_i64), param(1, u128t)],
            locals: vec![local(0, arr_i64), local(1, u128t), local(2, i64t)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![assign(
                    place(2),
                    MirValue {
                        id: MirValueId(0),
                        ty: i64t,
                        kind: MirValueKind::Operand(MirOperand::Place(proj_place)),
                        span: span(),
                    },
                )],
                ret(2),
            )],
            return_ty: i64t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let mut host = RecordingHost {
        spread_items: vec![42],
        ..Default::default()
    };
    let (_, out) = lower_and_run(
        proj_prog,
        types.clone(),
        &interner,
        &[],
        &[Scalar::Ptr(0), Scalar::Ptr(0x7300), huge_idx],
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
        "expected ProgramLogic trap for oversized u128 index, got {out:?}"
    );
    assert_eq!(host.traps, vec!["integer index out of range".to_owned()]);
    assert!(!host.calls.contains(&SYMBOL_ARRAY_GET.to_owned()));

    // 2. Option-returning MirCollectionOp::Index with u128 (1 << 64) must pass -1 and yield None.
    let opt_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, arr_i64), param(1, u128t)],
            locals: vec![
                local(0, arr_i64),
                local(1, u128t),
                local(2, opt_i64),
                local(3, bool_ty),
            ],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(place(2)),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Index),
                                args: vec![
                                    MirOperand::Place(place(0)),
                                    MirOperand::Place(place(1)),
                                ],
                                return_ty: opt_i64,
                            },
                        },
                        span: span(),
                    },
                    assign(
                        place(3),
                        MirValue {
                            id: MirValueId(0),
                            ty: bool_ty,
                            kind: MirValueKind::Option(radix_mir::MirOptionOp::IsNil(
                                MirOperand::Place(place(2)),
                            )),
                            span: span(),
                        },
                    ),
                ],
                ret(3),
            )],
            return_ty: bool_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };
    let mut host = RecordingHost {
        spread_items: vec![42],
        ..Default::default()
    };
    let (_, out) = lower_and_run(
        opt_prog,
        types,
        &interner,
        &[],
        &[Scalar::Ptr(0), Scalar::Ptr(0x7300), huge_idx],
        &mut host,
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::I8(1)]));
    assert_eq!(host.opt_array_indices, vec![-1]);
}
