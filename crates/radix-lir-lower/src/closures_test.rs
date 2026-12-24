//! End-to-end lowering and `radix-lir-oracle` execution tests for closures,
//! shared mutable cells, indirect calls, fallible indirect `TryCall`, and
//! cross-module / monomorphized `MirCallee::Definition` resolution.

use crate::{LowerConfig, lower_program_with_config};
use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{FuncId, Import, Op, TrapKind, validate};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run, run_for_target};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirCallee, MirCaptureMode, MirClosureCallee, MirClosureCapture,
    MirClosureEnvironment, MirClosureEnvironmentId, MirClosureValue, MirConstant, MirFunction,
    MirFunctionId, MirInterner, MirLocal, MirLocalId, MirNamedOperand, MirOperand, MirParam,
    MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirProjection, MirStatement,
    MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValue, MirValueId, MirValueKind, ValidatedMir,
};
use radix_types::{FuncSig, ParamType, Primitive, SemanticParamMode, Type, TypeId, TypeTable};
use std::collections::HashMap;

struct ArenaHost;

#[test]
fn closure_capture_layout_keeps_canonical_slots_for_wasm32() {
    let types = TypeTable::new();
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let text = MirType::semantic(types.primitive(Primitive::String));
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let mut interner = Interner::new();
    let captures = [
        (boolean, MirCaptureMode::Value),
        (text, MirCaptureMode::Value),
        (int, MirCaptureMode::Shared),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (ty, mode))| MirClosureCapture {
        source: DefId(i as u32),
        name: interner.intern(&format!("capture{i}")),
        ty,
        source_place: MirPlace::local(MirLocalId(i as u32)),
        mode,
    })
    .collect();
    let env = MirClosureEnvironment {
        id: MirClosureEnvironmentId(0),
        function: MirFunctionId(0),
        value_ty: int,
        environment_local: MirLocalId(0),
        captures,
    };
    let ctx = MirValidationContext::new(&types);
    let layout = super::compute_env_layout(&env, &ctx, &Default::default(), "test").unwrap();
    assert_eq!((layout.size, layout.align), (24, 8));
    assert_eq!(
        layout.fields.iter().map(|f| f.offset).collect::<Vec<_>>(),
        vec![0, 8, 16]
    );
    assert_eq!(layout.fields[1].repr.storage_size(), 8);
    assert_eq!(layout.fields[2].repr.storage_size(), 8);
    assert_eq!(radix_lir::Ty::Ptr.byte_size(4), 4);
}

impl RuntimeHost for ArenaHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        memory: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        if import.name == radix_abi::SYMBOL_ARENA_ALLOC {
            if args.len() < 2 {
                return Err(TrapKind::ProgramLogic);
            }
            let (Scalar::I64(size), Scalar::I64(align)) =
                (args[args.len() - 2], args[args.len() - 1])
            else {
                return Err(TrapKind::ProgramLogic);
            };
            let sz = usize::try_from(size.max(1)).unwrap_or(1);
            let al = usize::try_from(align.max(1)).unwrap_or(1);
            return Ok(Some(Scalar::Ptr(memory.alloc_bytes(sz, al))));
        }
        if import.name == radix_abi::SYMBOL_CALL_ENTER
            || import.name == radix_abi::SYMBOL_CALL_LEAVE
        {
            return Ok(None);
        }
        Err(TrapKind::ProgramLogic)
    }
}

fn span() -> Span {
    Span::default()
}

fn local(id: u32, ty: MirType, mutable: bool) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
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

fn temp(id: u32, ty: MirType) -> MirTemp {
    MirTemp {
        id: MirTempId(id),
        ty,
        span: span(),
    }
}

fn assign(id: u32, local_id: u32, kind: MirValueKind, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(local_id)),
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

fn assign_place(id: u32, place: MirPlace, kind: MirValueKind, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place,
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

fn fn_type(
    types: &mut TypeTable,
    params: Vec<TypeId>,
    ret: TypeId,
    err: Option<TypeId>,
    capturing: bool,
) -> MirType {
    let id = types.function(FuncSig {
        type_params: vec![],
        params: params
            .into_iter()
            .map(|ty| ParamType {
                ty,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            })
            .collect(),
        ret,
        err,
        is_async: false,
        is_generator: false,
        is_capturing: capturing,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    MirType::semantic(id)
}

fn run_main(
    types: &TypeTable,
    interner: &Interner,
    envs: Vec<MirClosureEnvironment>,
    struct_fields: HashMap<DefId, HashMap<radix_lexer::Symbol, MirType>>,
    struct_field_order: HashMap<DefId, Vec<radix_lexer::Symbol>>,
    functions: Vec<MirFunction>,
    entry_fn: u32,
    args: &[Scalar],
) -> (radix_lir::Program, Outcome) {
    let program = MirProgram {
        functions,
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(interner);
    for env in envs {
        ctx.closure_environments.insert(env.id, env);
    }
    for (def, fields) in struct_fields {
        ctx.struct_fields.insert(def, fields.into_iter().collect());
    }
    for (def, order) in struct_field_order {
        ctx.struct_field_order.insert(def, order);
    }
    let validated =
        ValidatedMir::new(program, ctx).unwrap_or_else(|e| panic!("MIR validation failed: {e:?}"));
    let lir = lower_program_with_config(&validated, LowerConfig::canonical())
        .unwrap_or_else(|e| panic!("LIR lowering failed: {e}"));
    let valid_lir = validate(&lir).unwrap_or_else(|e| panic!("LIR validation failed: {e:?}"));
    let mut host = ArenaHost;
    let outcome = run(&valid_lir, FuncId(entry_fn), args, &mut host)
        .unwrap_or_else(|e| panic!("oracle execution failed: {e}"));
    (lir, outcome)
}

#[test]
fn lowers_and_runs_non_capturing_function_value_indirect_call() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let cb_ty = fn_type(
        &mut types,
        vec![int.semantic_id()],
        int.semantic_id(),
        None,
        false,
    );

    // fn add_ten(x: int) -> int { return x + 10 }
    let add_ten = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, int)],
        locals: vec![local(1, int, false)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![assign(
                0,
                1,
                MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    rhs: MirOperand::Constant(MirConstant::Int(10)),
                },
                int,
            )],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    // fn main(x: int) -> int { let f = add_ten; return f(x) }
    let main_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![param(0, int)],
        locals: vec![local(1, cb_ty, false), local(2, int, false)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                assign(
                    0,
                    1,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Function(
                        MirFunctionId(0),
                    ))),
                    cb_ty,
                ),
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        callee: MirCallee::Value(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    },
                    span: span(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    let (lir, outcome) = run_main(
        &types,
        &interner,
        vec![],
        HashMap::new(),
        HashMap::new(),
        vec![add_ten, main_fn],
        1,
        &[Scalar::Ptr(0), Scalar::I64(32)],
    );
    assert_eq!(outcome, Outcome::Returned(vec![Scalar::I64(42)]));
    assert!(
        lir.functions[1].blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i.op, Op::FuncAddr(_)))
    );
    assert!(
        lir.functions[1].blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i.op, Op::CallIndirect { .. }))
    );
    // Adapter shim thunk must be emitted.
    assert!(
        lir.functions
            .iter()
            .any(|f| f.name.ends_with("__fnval_shim"))
    );
}

#[test]
fn lowers_and_runs_readonly_capturing_closure_returned_and_called() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let k_sym = interner.intern("k");
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let unknown = MirType::semantic(types.primitive(Primitive::Unknown));
    let cb_ty = fn_type(
        &mut types,
        vec![int.semantic_id()],
        int.semantic_id(),
        None,
        true,
    );
    let env_id = MirClosureEnvironmentId(0);
    let k_def = DefId(10);

    // Closure body: fn(x: int) -> int { return x + env.k }
    let closure_body = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, int)],
        locals: vec![local(1, cb_ty, false), local(2, int, false)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![assign(
                0,
                2,
                MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    rhs: MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(1)),
                        projections: vec![MirProjection::ClosureCapture {
                            environment: env_id,
                            source: k_def,
                        }],
                    }),
                },
                int,
            )],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    // fn make_adder(k: int) -> (int) capture -> int { return fn(x) capture -> int { x + k } }
    let make_adder = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![param(0, int)],
        locals: vec![local(1, cb_ty, false)],
        temps: vec![temp(0, unknown)],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::temp(MirTempId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::ClosureEnvironment(env_id),
                            ty: unknown,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: k_sym,
                                value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            }]),
                        },
                    },
                    span: span(),
                },
                assign(
                    0,
                    1,
                    MirValueKind::Closure(MirClosureValue {
                        function: MirFunctionId(0),
                        environment: MirOperand::Temp(MirTempId(0)),
                        environment_id: env_id,
                    }),
                    cb_ty,
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: cb_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    // fn apply(cb: (int) capture -> int, x: int) -> int { return cb(x) }
    let apply_fn = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: None,
        params: vec![param(0, cb_ty), param(1, int)],
        locals: vec![local(2, int, false)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    callee: MirCallee::Value(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                },
                span: span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    // fn main(k: int, x: int) -> int { let f = make_adder(k); return apply(f, x) }
    let main_fn = MirFunction {
        id: MirFunctionId(3),
        source: None,
        name: None,
        params: vec![param(0, int), param(1, int)],
        locals: vec![local(2, cb_ty, false), local(3, int, false)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        callee: MirCallee::Function(MirFunctionId(2)),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        ],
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
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    let env = MirClosureEnvironment {
        id: env_id,
        function: MirFunctionId(0),
        value_ty: cb_ty,
        environment_local: MirLocalId(1),
        captures: vec![MirClosureCapture {
            source: k_def,
            name: k_sym,
            ty: int,
            source_place: MirPlace::local(MirLocalId(0)),
            mode: MirCaptureMode::Value,
        }],
    };

    let (lir, outcome) = run_main(
        &types,
        &interner,
        vec![env],
        HashMap::new(),
        HashMap::new(),
        vec![closure_body, make_adder, apply_fn, main_fn],
        3,
        &[Scalar::Ptr(0), Scalar::I64(5), Scalar::I64(37)],
    );
    assert_eq!(outcome, Outcome::Returned(vec![Scalar::I64(42)]));
    // The closure object retains canonical eight-byte field offsets even when
    // a wasm32 consumer transfers only four bytes per pointer.
    let maker = &lir.functions[1];
    let insts: Vec<_> = maker.blocks.iter().flat_map(|b| &b.insts).collect();
    let code = insts
        .iter()
        .find_map(|i| match i.op {
            Op::FuncAddr(_) => Some(i.results[0].0),
            _ => None,
        })
        .expect("closure code address");
    let object = insts
        .iter()
        .find_map(|i| match i.op {
            Op::Store {
                addr,
                offset: 0,
                val,
                ..
            } if val == code => Some(addr),
            _ => None,
        })
        .expect("closure code at offset zero");
    assert!(
        insts.iter().any(|i| matches!(i.op,
            Op::Store { addr, offset: 8, .. } if addr == object
        )),
        "environment pointer at canonical offset eight"
    );

    let valid = validate(&lir).expect("validate closure LIR");
    let mut host = ArenaHost;
    let narrow = run_for_target(
        &valid,
        &radix_lir::target::Target::wasm32(),
        FuncId(3),
        &[Scalar::Ptr(0), Scalar::I64(5), Scalar::I64(37)],
        &mut host,
    )
    .expect("wasm32 closure execution");
    assert_eq!(narrow, Outcome::Returned(vec![Scalar::I64(42)]));
}

#[test]
fn lowers_and_runs_mutable_shared_cell_capture_across_calls() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let count_sym = interner.intern("count");
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let unknown = MirType::semantic(types.primitive(Primitive::Unknown));
    let cb_ty = fn_type(
        &mut types,
        vec![int.semantic_id()],
        int.semantic_id(),
        None,
        true,
    );
    let env_id = MirClosureEnvironmentId(0);
    let count_def = DefId(20);

    let cell_content_place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(1)),
        projections: vec![
            MirProjection::ClosureCapture {
                environment: env_id,
                source: count_def,
            },
            MirProjection::SharedCell,
        ],
    };

    // Closure body: fn(delta: int) -> int { *env.count += delta; return *env.count }
    let inc_body = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, int)],
        locals: vec![local(1, cb_ty, false), local(2, int, false)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                assign(
                    0,
                    2,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(cell_content_place.clone()),
                        rhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    },
                    int,
                ),
                assign_place(
                    1,
                    cell_content_place.clone(),
                    MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                    int,
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(cell_content_place))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    // fn main(start: int) -> int {
    //   mut count = SharedCell(start);
    //   let inc = closure(inc_body, env{count});
    //   let a = inc(3);        // start + 3
    //   let b = inc_direct(4); // start + 7
    //   *count += 10;          // start + 17
    //   let c = inc(5);        // start + 22
    //   return a + b + c;
    // }
    let main_count_content = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(1)),
        projections: vec![MirProjection::SharedCell],
    };
    let main_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![param(0, int)],
        locals: vec![
            local(1, int, true), // SharedCell holding int
            local(2, cb_ty, false),
            local(3, int, false),
            local(4, int, false),
            local(5, int, false),
            local(6, int, false),
            local(7, int, false),
            local(8, int, false),
        ],
        temps: vec![temp(0, unknown)],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(1)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::SharedCell,
                            ty: int,
                            fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            )]),
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::temp(MirTempId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::ClosureEnvironment(env_id),
                            ty: unknown,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: count_sym,
                                value: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            }]),
                        },
                    },
                    span: span(),
                },
                assign(
                    0,
                    2,
                    MirValueKind::Closure(MirClosureValue {
                        function: MirFunctionId(0),
                        environment: MirOperand::Temp(MirTempId(0)),
                        environment_id: env_id,
                    }),
                    cb_ty,
                ),
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        callee: MirCallee::Value(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                        args: vec![MirOperand::Constant(MirConstant::Int(3))],
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::local(MirLocalId(4))),
                        callee: MirCallee::Closure(MirClosureCallee {
                            function: MirFunctionId(0),
                            environment: MirOperand::Temp(MirTempId(0)),
                            environment_id: env_id,
                        }),
                        args: vec![MirOperand::Constant(MirConstant::Int(4))],
                    },
                    span: span(),
                },
                assign(
                    1,
                    8,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(main_count_content.clone()),
                        rhs: MirOperand::Constant(MirConstant::Int(10)),
                    },
                    int,
                ),
                assign_place(
                    2,
                    main_count_content,
                    MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(8)))),
                    int,
                ),
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::local(MirLocalId(5))),
                        callee: MirCallee::Value(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                        args: vec![MirOperand::Constant(MirConstant::Int(5))],
                    },
                    span: span(),
                },
                assign(
                    3,
                    6,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                        rhs: MirOperand::Place(MirPlace::local(MirLocalId(4))),
                    },
                    int,
                ),
                assign(
                    4,
                    7,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(6))),
                        rhs: MirOperand::Place(MirPlace::local(MirLocalId(5))),
                    },
                    int,
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(7),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    let env = MirClosureEnvironment {
        id: env_id,
        function: MirFunctionId(0),
        value_ty: cb_ty,
        environment_local: MirLocalId(1),
        captures: vec![MirClosureCapture {
            source: count_def,
            name: count_sym,
            ty: int,
            source_place: MirPlace::local(MirLocalId(1)),
            mode: MirCaptureMode::Shared,
        }],
    };

    for n in [64, 128] {
        let mut wide_env = env.clone();
        let mut wide_main = main_fn.clone();
        let MirStatementKind::Construct { aggregate, .. } =
            &mut wide_main.blocks[0].statements[1].kind
        else {
            unreachable!()
        };
        let MirAggregateFields::Named(fields) = &mut aggregate.fields else {
            unreachable!()
        };
        for i in 1..n {
            let name = interner.intern(&format!("wide{i}"));
            let shared = i % 2 == 0;
            let local_id = if shared { 1 } else { 0 };
            wide_env.captures.push(MirClosureCapture {
                source: DefId(1000 + i as u32),
                name,
                ty: int,
                source_place: MirPlace::local(MirLocalId(local_id)),
                mode: if shared {
                    MirCaptureMode::Shared
                } else {
                    MirCaptureMode::Value
                },
            });
            fields.push(MirNamedOperand {
                name,
                value: MirOperand::Place(MirPlace::local(MirLocalId(local_id))),
            });
        }
        let ctx = MirValidationContext::new(&types);
        let layout =
            super::compute_env_layout(&wide_env, &ctx, &Default::default(), "test").unwrap();
        assert_eq!(layout.size, (n * 8) as u32);
        assert_eq!(
            layout
                .fields
                .iter()
                .map(|field| field.offset)
                .collect::<Vec<_>>(),
            (0..n).map(|i| (i * 8) as u32).collect::<Vec<_>>()
        );
        let run_wide = |main| {
            run_main(
                &types,
                &interner,
                vec![wide_env.clone()],
                HashMap::new(),
                HashMap::new(),
                vec![inc_body.clone(), main],
                1,
                &[Scalar::Ptr(0), Scalar::I64(1)],
            )
        };
        let (ordered, ordered_outcome) = run_wide(wide_main.clone());
        let MirStatementKind::Construct { aggregate, .. } =
            &mut wide_main.blocks[0].statements[1].kind
        else {
            unreachable!()
        };
        let MirAggregateFields::Named(fields) = &mut aggregate.fields else {
            unreachable!()
        };
        fields.reverse();
        let (reordered, reordered_outcome) = run_wide(wide_main);
        assert_eq!(ordered_outcome, reordered_outcome);
        assert_eq!(format!("{ordered:?}"), format!("{reordered:?}"));
    }

    // start=1 -> a=4, b=8, *count=18, c=23 -> 4+8+23 = 35
    let (_, outcome) = run_main(
        &types,
        &interner,
        vec![env],
        HashMap::new(),
        HashMap::new(),
        vec![inc_body, main_fn],
        1,
        &[Scalar::Ptr(0), Scalar::I64(1)],
    );
    assert_eq!(outcome, Outcome::Returned(vec![Scalar::I64(35)]));
}

#[test]
fn lowers_and_runs_fallible_indirect_try_call_ok_and_err_paths() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let fallible_ty = fn_type(
        &mut types,
        vec![int.semantic_id()],
        int.semantic_id(),
        Some(int.semantic_id()),
        false,
    );

    // fn checked(x: int) -> int throws int { if x < 0 { throw -x } else { return x * 2 } }
    let checked = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, int)],
        locals: vec![
            local(1, boolean, false),
            local(2, int, false),
            local(3, int, false),
        ],
        temps: vec![],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![assign(
                    0,
                    1,
                    MirValueKind::Binary {
                        op: MirBinOp::Lt,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Constant(MirConstant::Int(0)),
                    },
                    boolean,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![assign(
                    1,
                    2,
                    MirValueKind::Binary {
                        op: MirBinOp::Sub,
                        lhs: MirOperand::Constant(MirConstant::Int(100)),
                        rhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    },
                    int,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::ReturnError(MirOperand::Place(MirPlace::local(
                        MirLocalId(2),
                    ))),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![assign(
                    2,
                    3,
                    MirValueKind::Binary {
                        op: MirBinOp::Mul,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Constant(MirConstant::Int(2)),
                    },
                    int,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(3),
                    )))),
                    span: span(),
                },
                span: span(),
            },
        ],
        return_ty: int,
        error_ty: Some(int),
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    // fn caller(x: int) -> int {
    //   let f = checked;
    //   try { return f(x) } catch e { return e }
    // }
    let caller = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![param(0, int)],
        locals: vec![
            local(1, fallible_ty, false),
            local(2, int, false),
            local(3, int, false),
        ],
        temps: vec![],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![assign(
                    0,
                    1,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Function(
                        MirFunctionId(0),
                    ))),
                    fallible_ty,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        callee: MirCallee::Value(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        ok_block: MirBlockId(1),
                        error_place: MirPlace::local(MirLocalId(3)),
                        error_block: MirBlockId(2),
                    },
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(2),
                    )))),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(3),
                    )))),
                    span: span(),
                },
                span: span(),
            },
        ],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    let (_, ok_outcome) = run_main(
        &types,
        &interner,
        vec![],
        HashMap::new(),
        HashMap::new(),
        vec![checked.clone(), caller.clone()],
        1,
        &[Scalar::Ptr(0), Scalar::I64(21)],
    );
    assert_eq!(ok_outcome, Outcome::Returned(vec![Scalar::I64(42)]));

    let (_, err_outcome) = run_main(
        &types,
        &interner,
        vec![],
        HashMap::new(),
        HashMap::new(),
        vec![checked, caller],
        1,
        &[Scalar::Ptr(0), Scalar::I64(-7)],
    );
    assert_eq!(err_outcome, Outcome::Returned(vec![Scalar::I64(107)]));
}

#[test]
fn lowers_and_runs_cross_module_and_monomorphized_definition_calls() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let cross_mod_def = DefId(500);
    let mono_def = DefId(501);

    // Cross-module function reached via `MirCallee::definition(DefId(500))`.
    let add_one = MirFunction {
        id: MirFunctionId(0),
        source: Some(cross_mod_def),
        name: None,
        params: vec![param(0, int)],
        locals: vec![local(1, int, false)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![assign(
                0,
                1,
                MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                },
                int,
            )],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };
    // Monomorphized specialization reached via `MirCallee::Definition { source: DefId(501), type_args: [bool] }`.
    let id_bool = MirFunction {
        id: MirFunctionId(1),
        source: Some(mono_def),
        name: None,
        params: vec![param(0, boolean)],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: boolean,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    let caller = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: None,
        params: vec![param(0, int)],
        locals: vec![local(1, int, false), local(2, boolean, false)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        callee: MirCallee::definition(cross_mod_def),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        callee: MirCallee::Definition {
                            source: mono_def,
                            type_args: vec![boolean],
                        },
                        args: vec![MirOperand::Constant(MirConstant::Bool(true))],
                    },
                    span: span(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    let (_, outcome) = run_main(
        &types,
        &interner,
        vec![],
        HashMap::new(),
        HashMap::new(),
        vec![add_one, id_bool, caller],
        2,
        &[Scalar::Ptr(0), Scalar::I64(41)],
    );
    assert_eq!(outcome, Outcome::Returned(vec![Scalar::I64(42)]));
}

#[test]
fn lowers_and_runs_fallible_capturing_closure_called_indirectly() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let limit_sym = interner.intern("limit");
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let unknown = MirType::semantic(types.primitive(Primitive::Unknown));
    let cb_ty = fn_type(
        &mut types,
        vec![int.semantic_id()],
        int.semantic_id(),
        Some(int.semantic_id()),
        true,
    );
    let env_id = MirClosureEnvironmentId(0);
    let limit_def = DefId(600);

    let body = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, int)],
        locals: vec![
            local(1, cb_ty, false),
            local(2, boolean, false),
            local(3, int, false),
        ],
        temps: vec![],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![assign(
                    0,
                    2,
                    MirValueKind::Binary {
                        op: MirBinOp::Gt,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![MirProjection::ClosureCapture {
                                environment: env_id,
                                source: limit_def,
                            }],
                        }),
                    },
                    boolean,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::ReturnError(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(1)),
                        projections: vec![MirProjection::ClosureCapture {
                            environment: env_id,
                            source: limit_def,
                        }],
                    })),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![assign(
                    1,
                    3,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![MirProjection::ClosureCapture {
                                environment: env_id,
                                source: limit_def,
                            }],
                        }),
                    },
                    int,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(3),
                    )))),
                    span: span(),
                },
                span: span(),
            },
        ],
        return_ty: int,
        error_ty: Some(int),
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    let caller = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![param(0, int), param(1, int)],
        locals: vec![
            local(2, cb_ty, false),
            local(3, int, false),
            local(4, int, false),
        ],
        temps: vec![temp(0, unknown)],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::temp(MirTempId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::ClosureEnvironment(env_id),
                                ty: unknown,
                                fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                    name: limit_sym,
                                    value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                }]),
                            },
                        },
                        span: span(),
                    },
                    assign(
                        0,
                        2,
                        MirValueKind::Closure(MirClosureValue {
                            function: MirFunctionId(0),
                            environment: MirOperand::Temp(MirTempId(0)),
                            environment_id: env_id,
                        }),
                        cb_ty,
                    ),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        callee: MirCallee::Value(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                        ok_block: MirBlockId(1),
                        error_place: MirPlace::local(MirLocalId(4)),
                        error_block: MirBlockId(2),
                    },
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(3),
                    )))),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(4),
                    )))),
                    span: span(),
                },
                span: span(),
            },
        ],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    let env = MirClosureEnvironment {
        id: env_id,
        function: MirFunctionId(0),
        value_ty: cb_ty,
        environment_local: MirLocalId(1),
        captures: vec![MirClosureCapture {
            source: limit_def,
            name: limit_sym,
            ty: int,
            source_place: MirPlace::local(MirLocalId(0)),
            mode: MirCaptureMode::Value,
        }],
    };

    let (lir, ok) = run_main(
        &types,
        &interner,
        vec![env.clone()],
        HashMap::new(),
        HashMap::new(),
        vec![body.clone(), caller.clone()],
        1,
        &[Scalar::Ptr(0), Scalar::I64(20), Scalar::I64(15)],
    );
    assert_eq!(ok, Outcome::Returned(vec![Scalar::I64(35)]));
    assert!(
        lir.functions[1].blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i.op, Op::CallIndirect { .. }))
    );

    let (_, err) = run_main(
        &types,
        &interner,
        vec![env],
        HashMap::new(),
        HashMap::new(),
        vec![body, caller],
        1,
        &[Scalar::Ptr(0), Scalar::I64(20), Scalar::I64(25)],
    );
    assert_eq!(err, Outcome::Returned(vec![Scalar::I64(20)]));
}

#[test]
fn lowers_and_runs_closure_stored_in_struct_field() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let cb_sym = interner.intern("cb");
    let k_sym = interner.intern("k");
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let unknown = MirType::semantic(types.primitive(Primitive::Unknown));
    let cb_ty = fn_type(
        &mut types,
        vec![int.semantic_id()],
        int.semantic_id(),
        None,
        true,
    );
    let holder_def = DefId(300);
    let holder_ty = MirType::semantic(types.intern(Type::Struct(holder_def)));
    let env_id = MirClosureEnvironmentId(0);
    let k_def = DefId(301);

    let body = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, int)],
        locals: vec![local(1, cb_ty, false), local(2, int, false)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![assign(
                0,
                2,
                MirValueKind::Binary {
                    op: MirBinOp::Mul,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    rhs: MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(1)),
                        projections: vec![MirProjection::ClosureCapture {
                            environment: env_id,
                            source: k_def,
                        }],
                    }),
                },
                int,
            )],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    let main_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![param(0, int), param(1, int)],
        locals: vec![
            local(2, cb_ty, false),
            local(3, holder_ty, false),
            local(4, int, false),
        ],
        temps: vec![temp(0, unknown)],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::temp(MirTempId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::ClosureEnvironment(env_id),
                            ty: unknown,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: k_sym,
                                value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            }]),
                        },
                    },
                    span: span(),
                },
                assign(
                    0,
                    2,
                    MirValueKind::Closure(MirClosureValue {
                        function: MirFunctionId(0),
                        environment: MirOperand::Temp(MirTempId(0)),
                        environment_id: env_id,
                    }),
                    cb_ty,
                ),
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(3)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Struct(holder_def),
                            ty: holder_ty,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: cb_sym,
                                value: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            }]),
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::local(MirLocalId(4))),
                        callee: MirCallee::Value(MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(3)),
                            projections: vec![MirProjection::Field(cb_sym)],
                        })),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                    },
                    span: span(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(4),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    let env = MirClosureEnvironment {
        id: env_id,
        function: MirFunctionId(0),
        value_ty: cb_ty,
        environment_local: MirLocalId(1),
        captures: vec![MirClosureCapture {
            source: k_def,
            name: k_sym,
            ty: int,
            source_place: MirPlace::local(MirLocalId(0)),
            mode: MirCaptureMode::Value,
        }],
    };
    let mut sf = HashMap::new();
    let mut fields = HashMap::new();
    fields.insert(cb_sym, cb_ty);
    sf.insert(holder_def, fields);
    let mut sfo = HashMap::new();
    sfo.insert(holder_def, vec![cb_sym]);

    let (_, outcome) = run_main(
        &types,
        &interner,
        vec![env],
        sf,
        sfo,
        vec![body, main_fn],
        1,
        &[Scalar::Ptr(0), Scalar::I64(6), Scalar::I64(7)],
    );
    assert_eq!(outcome, Outcome::Returned(vec![Scalar::I64(42)]));
}

#[test]
fn lowers_and_runs_fallible_closure_try_call_direct() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let limit_sym = interner.intern("limit");
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let unknown = MirType::semantic(types.primitive(Primitive::Unknown));
    let cb_ty = fn_type(
        &mut types,
        vec![int.semantic_id()],
        int.semantic_id(),
        Some(int.semantic_id()),
        true,
    );
    let env_id = MirClosureEnvironmentId(0);
    let limit_def = DefId(400);

    // Closure body: fn(x) throws int { if x > env.limit { throw 99 } else { return x + env.limit } }
    let body = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, int)],
        locals: vec![
            local(1, cb_ty, false),
            local(2, boolean, false),
            local(3, int, false),
        ],
        temps: vec![],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![assign(
                    0,
                    2,
                    MirValueKind::Binary {
                        op: MirBinOp::Gt,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![MirProjection::ClosureCapture {
                                environment: env_id,
                                source: limit_def,
                            }],
                        }),
                    },
                    boolean,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::Int(
                        99,
                    ))),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![assign(
                    1,
                    3,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![MirProjection::ClosureCapture {
                                environment: env_id,
                                source: limit_def,
                            }],
                        }),
                    },
                    int,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(3),
                    )))),
                    span: span(),
                },
                span: span(),
            },
        ],
        return_ty: int,
        error_ty: Some(int),
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    let caller = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![param(0, int), param(1, int)],
        locals: vec![local(2, int, false), local(3, int, false)],
        temps: vec![temp(0, unknown)],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::temp(MirTempId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::ClosureEnvironment(env_id),
                            ty: unknown,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: limit_sym,
                                value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            }]),
                        },
                    },
                    span: span(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        callee: MirCallee::Closure(MirClosureCallee {
                            function: MirFunctionId(0),
                            environment: MirOperand::Temp(MirTempId(0)),
                            environment_id: env_id,
                        }),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                        ok_block: MirBlockId(1),
                        error_place: MirPlace::local(MirLocalId(3)),
                        error_block: MirBlockId(2),
                    },
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(2),
                    )))),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(3),
                    )))),
                    span: span(),
                },
                span: span(),
            },
        ],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };

    let env = MirClosureEnvironment {
        id: env_id,
        function: MirFunctionId(0),
        value_ty: cb_ty,
        environment_local: MirLocalId(1),
        captures: vec![MirClosureCapture {
            source: limit_def,
            name: limit_sym,
            ty: int,
            source_place: MirPlace::local(MirLocalId(0)),
            mode: MirCaptureMode::Value,
        }],
    };

    let (_, ok) = run_main(
        &types,
        &interner,
        vec![env.clone()],
        HashMap::new(),
        HashMap::new(),
        vec![body.clone(), caller.clone()],
        1,
        &[Scalar::Ptr(0), Scalar::I64(20), Scalar::I64(15)],
    );
    assert_eq!(ok, Outcome::Returned(vec![Scalar::I64(35)]));

    let (_, err) = run_main(
        &types,
        &interner,
        vec![env],
        HashMap::new(),
        HashMap::new(),
        vec![body, caller],
        1,
        &[Scalar::Ptr(0), Scalar::I64(20), Scalar::I64(25)],
    );
    assert_eq!(err, Outcome::Returned(vec![Scalar::I64(99)]));
}

#[test]
fn indirect_call_with_mut_ref_scalar_writes_back() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int_id = types.primitive(Primitive::Int);
    let void_id = types.primitive(Primitive::Void);
    let int = MirType::semantic(int_id);
    let void = MirType::semantic(void_id);
    let cb_ty = MirType::semantic(types.function(FuncSig {
        type_params: vec![],
        params: vec![ParamType {
            ty: int_id,
            mode: SemanticParamMode::MutRef,
            optional: false,
            sponte: false,
        }],
        ret: void_id,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));

    // fn bump(mut x: int) { x = x + 12 }
    let bump = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: int,
            mode: MirParamMode::MutRef,
            span: span(),
        }],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![assign(
                0,
                0,
                MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    rhs: MirOperand::Constant(MirConstant::Int(12)),
                },
                int,
            )],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: void,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // fn caller(seed: int) -> int { cb = bump; mut v = seed; cb(mut v); return v }
    let caller = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![param(0, int)],
        locals: vec![local(1, cb_ty, false), local(2, int, true)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                assign(
                    0,
                    1,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Function(
                        MirFunctionId(0),
                    ))),
                    cb_ty,
                ),
                assign(
                    1,
                    2,
                    MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                    int,
                ),
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Value(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                    },
                    span: span(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let (lir, outcome) = run_main(
        &types,
        &interner,
        vec![],
        HashMap::new(),
        HashMap::new(),
        vec![bump, caller],
        1,
        &[Scalar::Ptr(0), Scalar::I64(30)],
    );
    // Underlying function takes (arena: ptr, x: ptr).
    assert_eq!(
        lir.functions[0].sig.params,
        vec![radix_lir::Ty::Ptr, radix_lir::Ty::Ptr]
    );
    assert_eq!(outcome, Outcome::Returned(vec![Scalar::I64(42)]));
}

#[test]
fn indirect_call_with_type_ref_mutable_uses_ptr_abi() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int_id = types.primitive(Primitive::Int);
    let void_id = types.primitive(Primitive::Void);
    let int = MirType::semantic(int_id);
    let void = MirType::semantic(void_id);
    let ref_mut_int = types.intern(Type::Ref(radix_types::SemanticMutability::Mutable, int_id));
    let cb_ty = MirType::semantic(types.function(FuncSig {
        type_params: vec![],
        params: vec![ParamType {
            ty: ref_mut_int,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: void_id,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));

    // fn triple(mut x: int) { x = x * 3 }
    let triple = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: int,
            mode: MirParamMode::MutRef,
            span: span(),
        }],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![assign(
                0,
                0,
                MirValueKind::Binary {
                    op: MirBinOp::Mul,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    rhs: MirOperand::Constant(MirConstant::Int(3)),
                },
                int,
            )],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: void,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let caller = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![param(0, int)],
        locals: vec![local(1, cb_ty, false), local(2, int, true)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                assign(
                    0,
                    1,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Function(
                        MirFunctionId(0),
                    ))),
                    cb_ty,
                ),
                assign(
                    1,
                    2,
                    MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                    int,
                ),
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Value(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                    },
                    span: span(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let (_, outcome) = run_main(
        &types,
        &interner,
        vec![],
        HashMap::new(),
        HashMap::new(),
        vec![triple, caller],
        1,
        &[Scalar::Ptr(0), Scalar::I64(14)],
    );
    assert_eq!(outcome, Outcome::Returned(vec![Scalar::I64(42)]));
}

#[test]
fn closure_try_call_with_mut_ref_writes_back_on_error() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let delta_sym = interner.intern("delta");
    let delta_def = DefId(91);
    let int_id = types.primitive(Primitive::Int);
    let int = MirType::semantic(int_id);
    let unknown = MirType::semantic(types.primitive(Primitive::Unknown));
    let env_id = MirClosureEnvironmentId(7);
    let cb_ty = MirType::semantic(types.function(FuncSig {
        type_params: vec![],
        params: vec![ParamType {
            ty: int_id,
            mode: SemanticParamMode::MutRef,
            optional: false,
            sponte: false,
        }],
        ret: int_id,
        err: Some(int_id),
        is_async: false,
        is_generator: false,
        is_capturing: true,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));

    // closure(env, mut x: int) -> int ! int { x = x + env.delta; throw 9 }
    let body = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: int,
            mode: MirParamMode::MutRef,
            span: span(),
        }],
        locals: vec![local(1, unknown, false), local(2, int, false)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                assign(
                    0,
                    2,
                    MirValueKind::Operand(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(1)),
                        projections: vec![MirProjection::ClosureCapture {
                            environment: env_id,
                            source: delta_def,
                        }],
                    })),
                    int,
                ),
                assign(
                    1,
                    0,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    },
                    int,
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::Int(9))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int,
        error_ty: Some(int),
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // caller(delta: int, x: int) -> int { try closure(mut x) catch e => return x + e }
    let caller = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![param(0, int), param(1, int)],
        locals: vec![
            local(2, int, false),
            local(3, int, false),
            local(4, int, false),
        ],
        temps: vec![temp(0, unknown)],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::temp(MirTempId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::ClosureEnvironment(env_id),
                            ty: unknown,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: delta_sym,
                                value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            }]),
                        },
                    },
                    span: span(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        callee: MirCallee::Closure(MirClosureCallee {
                            function: MirFunctionId(0),
                            environment: MirOperand::Temp(MirTempId(0)),
                            environment_id: env_id,
                        }),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                        ok_block: MirBlockId(1),
                        error_place: MirPlace::local(MirLocalId(3)),
                        error_block: MirBlockId(2),
                    },
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(2),
                    )))),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![assign(
                    2,
                    4,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        rhs: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                    },
                    int,
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(4),
                    )))),
                    span: span(),
                },
                span: span(),
            },
        ],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let env = MirClosureEnvironment {
        id: env_id,
        function: MirFunctionId(0),
        value_ty: cb_ty,
        environment_local: MirLocalId(1),
        captures: vec![MirClosureCapture {
            source: delta_def,
            name: delta_sym,
            ty: int,
            source_place: MirPlace::local(MirLocalId(0)),
            mode: MirCaptureMode::Value,
        }],
    };

    let (_, outcome) = run_main(
        &types,
        &interner,
        vec![env],
        HashMap::new(),
        HashMap::new(),
        vec![body, caller],
        1,
        &[Scalar::Ptr(0), Scalar::I64(20), Scalar::I64(13)],
    );
    // x = 13 + 20 = 33, e = 9, return 33 + 9 = 42.
    assert_eq!(outcome, Outcome::Returned(vec![Scalar::I64(42)]));
}

#[test]
fn capture_field_index_first_wins_and_bounds_work() {
    for n in [64, 128] {
        let mut interner = Interner::new();
        let names: Vec<_> = (0..n)
            .map(|i| interner.intern(&format!("field{i}")))
            .collect();
        let mut supplied: Vec<_> = names
            .iter()
            .enumerate()
            .map(|(i, &name)| MirNamedOperand {
                name,
                value: MirOperand::Constant(MirConstant::Int(i as i64)),
            })
            .collect();
        supplied.push(MirNamedOperand {
            name: names[0],
            value: MirOperand::Constant(MirConstant::Int(-1)),
        });
        let index = super::CaptureFields::new(&supplied);
        for (i, &name) in names.iter().enumerate() {
            assert_eq!(
                index.get(name, "test").unwrap().value,
                MirOperand::Constant(MirConstant::Int(i as i64))
            );
        }
        assert!(matches!(
            index.get(interner.intern("missing"), "test"),
            Err(crate::LowerError::Unsupported {
                feature: "closure-capture-missing",
                ..
            })
        ));
        assert!(index.work.get() <= supplied.len() + names.len() + 1);
    }
}
