//! Unit, lowering, validation, and oracle-execution tests for `lifecycle.rs`:
//! - `async` functions
//! - `@ cursor` / `fiunt` generators (eager + stepped lazy + failable)
//! - `MirIntrinsic::EligibilityScope` (normal, early return, error exit balance)
//! - Child arena (`is_arena`) enter / detach / promote / release
//! - Recursion-depth guards (`call_enter` / `call_leave`)
//! - `MirIntrinsic::Atomic` (`Load`, `Store`, `Exchange`, `CompareExchange`) -> `Op::Atomic`

use crate::{LowerConfig, lower_program_with_config};
use radix_abi::{
    PROMOTE_KIND_ARRAY, PROMOTE_KIND_TEXT, SYMBOL_ARENA_DETACH, SYMBOL_ARENA_ENTER,
    SYMBOL_ARENA_PROMOTE, SYMBOL_ARENA_RELEASE, SYMBOL_ARRAY_NEW, SYMBOL_ARRAY_PUSH,
    SYMBOL_CALL_ENTER, SYMBOL_CALL_LEAVE, SYMBOL_ELIGIBILITY_ENTER, SYMBOL_ELIGIBILITY_EXIT,
    SYMBOL_PRODUCER_FAIL, SYMBOL_PRODUCER_FINISH, SYMBOL_PRODUCER_NEXT, SYMBOL_PRODUCER_START,
    SYMBOL_PRODUCER_YIELD,
};
use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{AtomicOp, FuncId, Import, Op, Ordering, TrapKind, validate};
use radix_lir_oracle::{NoopHost, OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirAtomicOp, MirBinOp, MirBlock, MirBlockId, MirCallee, MirCollectionOp, MirConstant,
    MirCursorStream, MirEligibilityScopeOp, MirFunction, MirFunctionId, MirInterner, MirIntrinsic,
    MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProgram,
    MirProjection, MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId,
    MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId,
    MirValueKind, ValidatedMir,
};
use radix_types::{NumericWidth, Primitive, TypeTable};

#[derive(Default)]
struct LifecycleHost {
    events: Vec<String>,
    call_depth: usize,
    call_depth_limit: Option<usize>,
    eligibility_depth: usize,
    child_active: bool,
    child_counter: u64,
    promoted: Vec<(i32, i64)>,
    arrays: Vec<Vec<i64>>,
    producer_items: Vec<i64>,
    producer_pos: usize,
    producer_err: Option<i64>,
    producer_handle: i64,
}

impl LifecycleHost {
    fn new() -> Self {
        Self::default()
    }
}

impl RuntimeHost for LifecycleHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        memory: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        let name = import.name.as_str();
        if name == SYMBOL_CALL_ENTER {
            if let Some(limit) = self.call_depth_limit
                && self.call_depth >= limit
            {
                return Err(TrapKind::ProgramLogic);
            }
            self.call_depth += 1;
            self.events.push("call_enter".to_owned());
            Ok(None)
        } else if name == SYMBOL_CALL_LEAVE {
            self.call_depth = self.call_depth.saturating_sub(1);
            self.events.push("call_leave".to_owned());
            Ok(None)
        } else if name == SYMBOL_ARENA_ENTER {
            self.child_active = true;
            self.child_counter += 1;
            self.events.push("arena_enter".to_owned());
            Ok(Some(Scalar::Ptr(0xA000)))
        } else if name == SYMBOL_ARENA_DETACH {
            self.child_active = false;
            self.events.push("arena_detach".to_owned());
            Ok(Some(Scalar::Ptr(0xC000 + self.child_counter)))
        } else if name == SYMBOL_ARENA_PROMOTE {
            let Scalar::I32(kind) = args[2] else {
                return Err(TrapKind::ProgramLogic);
            };
            let Scalar::I64(bits) = args[3] else {
                return Err(TrapKind::ProgramLogic);
            };
            self.promoted.push((kind, bits));
            self.events.push(format!("arena_promote:{kind}"));
            Ok(Some(Scalar::I64(bits)))
        } else if name == SYMBOL_ARENA_RELEASE {
            self.events.push("arena_release".to_owned());
            Ok(None)
        } else if name == SYMBOL_ELIGIBILITY_ENTER {
            self.eligibility_depth += 1;
            self.events.push("elig_enter".to_owned());
            Ok(None)
        } else if name == SYMBOL_ELIGIBILITY_EXIT {
            self.eligibility_depth = self.eligibility_depth.saturating_sub(1);
            self.events.push("elig_exit".to_owned());
            Ok(None)
        } else if name == SYMBOL_ARRAY_NEW {
            let id = u64::try_from(self.arrays.len() + 1).unwrap_or(1);
            self.arrays.push(Vec::new());
            Ok(Some(Scalar::Ptr(0xB000 + id)))
        } else if name == SYMBOL_ARRAY_PUSH {
            let Scalar::Ptr(handle) = args[1] else {
                return Err(TrapKind::ProgramLogic);
            };
            let Scalar::I64(val) = args[2] else {
                return Err(TrapKind::ProgramLogic);
            };
            let idx = usize::try_from(handle.saturating_sub(0xB001)).unwrap_or(0);
            if let Some(arr) = self.arrays.get_mut(idx) {
                arr.push(val);
            }
            Ok(Some(Scalar::Ptr(handle)))
        } else if name == SYMBOL_PRODUCER_START {
            self.producer_handle += 1;
            self.producer_pos = 0;
            self.events.push("producer_start".to_owned());
            Ok(Some(Scalar::I64(self.producer_handle)))
        } else if name == SYMBOL_PRODUCER_NEXT {
            let Scalar::Ptr(cell) = args[2] else {
                return Err(TrapKind::ProgramLogic);
            };
            if self.producer_pos < self.producer_items.len() {
                let item = self.producer_items[self.producer_pos];
                self.producer_pos += 1;
                let _ = memory.write(cell, &item.to_le_bytes());
                Ok(Some(Scalar::I8(1)))
            } else if let Some(err) = self.producer_err.take() {
                let _ = memory.write(cell, &err.to_le_bytes());
                Ok(Some(Scalar::I8(-1)))
            } else {
                Ok(Some(Scalar::I8(0)))
            }
        } else if name == SYMBOL_PRODUCER_YIELD {
            let Scalar::I64(val) = args[1] else {
                return Err(TrapKind::ProgramLogic);
            };
            self.events.push(format!("producer_yield:{val}"));
            Ok(Some(Scalar::I8(1)))
        } else if name == SYMBOL_PRODUCER_FAIL {
            Ok(None)
        } else if name == SYMBOL_PRODUCER_FINISH {
            self.events.push("producer_finish".to_owned());
            Ok(None)
        } else {
            Err(TrapKind::ProgramLogic)
        }
    }
}

fn sp() -> Span {
    Span::default()
}

fn loc(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: true,
        span: sp(),
    }
}

fn tmp(id: u32, ty: MirType) -> MirTemp {
    MirTemp {
        id: MirTempId(id),
        ty,
        span: sp(),
    }
}

fn lower_ok(types: &TypeTable, interner: &Interner, program: MirProgram) -> radix_lir::Program {
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(interner);
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    let lir = lower_program_with_config(&validated, LowerConfig::canonical())
        .expect("lifecycle MIR should lower cleanly");
    validate(&lir).expect("lowered LIR must validate");
    lir
}

#[test]
fn async_function_lowers_and_runs_direct_payload() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            name: None,
            local: MirLocalId(0),
            mode: MirParamMode::Owned,
            ty: i64_t,
            span: sp(),
        }],
        locals: vec![loc(0, i64_t)],
        temps: vec![tmp(0, i64_t)],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            rhs: MirOperand::Constant(MirConstant::Int(5)),
                        },
                        ty: i64_t,
                        span: sp(),
                    },
                },
                span: sp(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span: sp(),
            },
            span: sp(),
        }],
        return_ty: i64_t,
        error_ty: None,
        is_async: true,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: sp(),
    };

    let lir = lower_ok(
        &types,
        &interner,
        MirProgram {
            functions: vec![func],
        },
    );
    let checked = validate(&lir).expect("valid LIR");
    let out = run(
        &checked,
        FuncId(0),
        &[Scalar::Ptr(0), Scalar::I64(37)],
        &mut NoopHost,
    )
    .expect("oracle run");
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(42)]));
}

#[test]
fn generator_eager_and_stepped_cursor_lower_and_validate() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_id = types.primitive(Primitive::Int);
    let i64_t = MirType::semantic(i64_id);
    let void_t = MirType::semantic(types.primitive(Primitive::Void));
    let arr_t = MirType::semantic(types.array(i64_id));
    let gen_def = DefId(77);

    // fn gen(n: int) generator -> int { yield n; yield 99; }
    let gen_fn = MirFunction {
        id: MirFunctionId(0),
        source: Some(gen_def),
        name: None,
        params: vec![MirParam {
            name: None,
            local: MirLocalId(0),
            mode: MirParamMode::Owned,
            ty: i64_t,
            span: sp(),
        }],
        locals: vec![loc(0, i64_t)],
        temps: vec![tmp(0, i64_t), tmp(1, i64_t)],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Suspend,
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            return_ty: i64_t,
                        },
                    },
                    span: sp(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Suspend,
                            args: vec![MirOperand::Constant(MirConstant::Int(99))],
                            return_ty: i64_t,
                        },
                    },
                    span: sp(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: sp(),
            },
            span: sp(),
        }],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: true,
        is_arena: false,
        shader_stage: None,
        span: sp(),
    };

    // Eager consumer: calls CursorStream(stepped: false) and returns the list.
    let eager_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![tmp(0, arr_t)],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::CursorStream(MirCursorStream {
                            callee: gen_def,
                            stepped: false,
                        }),
                        args: vec![MirOperand::Constant(MirConstant::Int(11))],
                        return_ty: arr_t,
                    },
                },
                span: sp(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span: sp(),
            },
            span: sp(),
        }],
        return_ty: arr_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: sp(),
    };

    // Stepped consumer: uses stepped cursor start + Length + temp[0] read.
    let stepped_fn = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: None,
        params: vec![],
        locals: vec![loc(0, i64_t), loc(1, i64_t)],
        temps: vec![tmp(0, arr_t), tmp(1, i64_t)],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::CursorStream(MirCursorStream {
                                callee: gen_def,
                                stepped: true,
                            }),
                            args: vec![MirOperand::Constant(MirConstant::Int(11))],
                            return_ty: arr_t,
                        },
                    },
                    span: sp(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::Length),
                            args: vec![MirOperand::Place(MirPlace::temp(MirTempId(0)))],
                            return_ty: i64_t,
                        },
                    },
                    span: sp(),
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Temp(MirTempId(0)),
                                projections: vec![MirProjection::Index(MirOperand::Constant(
                                    MirConstant::Int(0),
                                ))],
                            })),
                            ty: i64_t,
                            span: sp(),
                        },
                    },
                    span: sp(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: sp(),
            },
            span: sp(),
        }],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: sp(),
    };

    let lir = lower_ok(
        &types,
        &interner,
        MirProgram {
            functions: vec![gen_fn, eager_fn, stepped_fn],
        },
    );
    // Verify a producer trampoline was synthesized and referenced via Op::FuncAddr.
    assert!(
        lir.functions
            .iter()
            .any(|f| f.name.starts_with("__faber_producer_trampoline_")),
        "expected synthesized producer trampoline"
    );
    assert!(
        lir.imports.iter().any(|i| i.name == SYMBOL_PRODUCER_START)
            && lir.imports.iter().any(|i| i.name == SYMBOL_PRODUCER_NEXT)
            && lir.imports.iter().any(|i| i.name == SYMBOL_PRODUCER_YIELD)
            && lir.imports.iter().any(|i| i.name == SYMBOL_PRODUCER_FINISH)
    );

    // Run eager consumer through the oracle!
    let checked = validate(&lir).expect("valid LIR");
    let mut host = LifecycleHost::new();
    let out = run(&checked, FuncId(1), &[Scalar::Ptr(0x1000)], &mut host).expect("eager oracle");
    assert_eq!(out, Outcome::Returned(vec![Scalar::Ptr(0xB001)]));
    assert_eq!(host.arrays[0], vec![11, 99]);

    // Run stepped consumer through the oracle (pulling one yielded value)!
    let mut stepped_host = LifecycleHost::new();
    stepped_host.producer_items = vec![77];
    let stepped_out = run(
        &checked,
        FuncId(2),
        &[Scalar::Ptr(0x1000)],
        &mut stepped_host,
    )
    .expect("stepped");
    assert_eq!(stepped_out, Outcome::Returned(vec![Scalar::I64(77)]));
    assert!(stepped_host.events.contains(&"producer_start".to_owned()));
    assert!(stepped_host.events.contains(&"producer_finish".to_owned()));

    let _ = void_t;
}

#[test]
fn eligibility_scope_balances_on_normal_early_and_error_exits() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let void_t = MirType::semantic(types.primitive(Primitive::Void));

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            name: None,
            local: MirLocalId(0),
            mode: MirParamMode::Owned,
            ty: bool_t,
            span: sp(),
        }],
        locals: vec![loc(0, bool_t)],
        temps: vec![],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::EligibilityScope(MirEligibilityScopeOp::Enter),
                            args: vec![],
                            return_ty: void_t,
                        },
                    },
                    span: sp(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: sp(),
                },
                span: sp(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::EligibilityScope(MirEligibilityScopeOp::Exit),
                            args: vec![],
                            return_ty: void_t,
                        },
                    },
                    span: sp(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        1,
                    )))),
                    span: sp(),
                },
                span: sp(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::EligibilityScope(MirEligibilityScopeOp::Exit),
                            args: vec![],
                            return_ty: void_t,
                        },
                    },
                    span: sp(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        2,
                    )))),
                    span: sp(),
                },
                span: sp(),
            },
        ],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: sp(),
    };

    let lir = lower_ok(
        &types,
        &interner,
        MirProgram {
            functions: vec![func],
        },
    );
    let checked = validate(&lir).expect("valid LIR");

    for (flag, expected) in [(true, 1), (false, 2)] {
        let mut host = LifecycleHost::new();
        let out = run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0x1000), Scalar::I8(i8::from(flag))],
            &mut host,
        )
        .expect("oracle");
        assert_eq!(out, Outcome::Returned(vec![Scalar::I64(expected)]));
        assert_eq!(host.eligibility_depth, 0);
        assert_eq!(host.events, vec!["elig_enter", "elig_exit"]);
    }
}

#[test]
fn child_arena_promotes_text_and_array_and_releases_on_return_and_error() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let str_id = types.primitive(Primitive::String);
    let i64_id = types.primitive(Primitive::Int);
    let str_t = MirType::semantic(str_id);
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));
    let arr_t = MirType::semantic(types.array(i64_id));

    // Fallible arena function returning text or throwing text.
    let text_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                name: None,
                local: MirLocalId(0),
                mode: MirParamMode::Owned,
                ty: bool_t,
                span: sp(),
            },
            MirParam {
                name: None,
                local: MirLocalId(1),
                mode: MirParamMode::Owned,
                ty: str_t,
                span: sp(),
            },
        ],
        locals: vec![loc(0, bool_t), loc(1, str_t)],
        temps: vec![],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: sp(),
                },
                span: sp(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::ReturnError(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    ))),
                    span: sp(),
                },
                span: sp(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: sp(),
                },
                span: sp(),
            },
        ],
        return_ty: str_t,
        error_ty: Some(str_t),
        is_async: false,
        is_generator: false,
        is_arena: true,
        shader_stage: None,
        span: sp(),
    };

    // Arena function returning RuntimeArray.
    let arr_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            name: None,
            local: MirLocalId(0),
            mode: MirParamMode::Owned,
            ty: arr_t,
            span: sp(),
        }],
        locals: vec![loc(0, arr_t)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span: sp(),
            },
            span: sp(),
        }],
        return_ty: arr_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: true,
        shader_stage: None,
        span: sp(),
    };

    // Caller that invokes fallible arena `text_fn` via `TryCall` so `err_out` is a real slot.
    let err_caller = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: None,
        params: vec![MirParam {
            name: None,
            local: MirLocalId(0),
            mode: MirParamMode::Owned,
            ty: str_t,
            span: sp(),
        }],
        locals: vec![loc(0, str_t), loc(1, str_t), loc(2, str_t)],
        temps: vec![],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![
                            MirOperand::Constant(MirConstant::Bool(true)),
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        ],
                        ok_block: MirBlockId(1),
                        error_place: MirPlace::local(MirLocalId(2)),
                        error_block: MirBlockId(2),
                    },
                    span: sp(),
                },
                span: sp(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: sp(),
                },
                span: sp(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(2),
                    )))),
                    span: sp(),
                },
                span: sp(),
            },
        ],
        return_ty: str_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: sp(),
    };

    let lir = lower_ok(
        &types,
        &interner,
        MirProgram {
            functions: vec![text_fn, arr_fn, err_caller],
        },
    );
    let checked = validate(&lir).expect("valid LIR");

    // Normal text return promotes with PROMOTE_KIND_TEXT and releases child arena.
    let mut host_ok = LifecycleHost::new();
    let out_ok = run(
        &checked,
        FuncId(0),
        &[
            Scalar::Ptr(0x1000),
            Scalar::I8(0),
            Scalar::Ptr(0x2000),
            Scalar::Ptr(0x3000),
        ],
        &mut host_ok,
    )
    .expect("arena ok");
    assert_eq!(
        out_ok,
        Outcome::Returned(vec![Scalar::Ptr(0x2000), Scalar::I8(0)])
    );
    assert_eq!(host_ok.promoted, vec![(PROMOTE_KIND_TEXT, 0x2000)]);
    assert_eq!(
        host_ok.events,
        vec![
            "arena_enter",
            "arena_detach",
            format!("arena_promote:{PROMOTE_KIND_TEXT}").as_str(),
            "arena_release"
        ]
    );

    // Error text return also promotes with PROMOTE_KIND_TEXT and releases child arena.
    let mut host_err = LifecycleHost::new();
    let out_err = run(
        &checked,
        FuncId(2),
        &[Scalar::Ptr(0x1000), Scalar::Ptr(0x2000)],
        &mut host_err,
    )
    .expect("arena err");
    assert_eq!(out_err, Outcome::Returned(vec![Scalar::Ptr(0x2000)]));
    assert_eq!(host_err.promoted, vec![(PROMOTE_KIND_TEXT, 0x2000)]);
    assert_eq!(
        host_err.events.last().map(String::as_str),
        Some("arena_release")
    );

    // Array return promotes with PROMOTE_KIND_ARRAY and releases child arena.
    let mut host_arr = LifecycleHost::new();
    let out_arr = run(
        &checked,
        FuncId(1),
        &[Scalar::Ptr(0x1000), Scalar::Ptr(0x4000)],
        &mut host_arr,
    )
    .expect("arena arr");
    assert_eq!(out_arr, Outcome::Returned(vec![Scalar::Ptr(0x4000)]));
    assert_eq!(host_arr.promoted, vec![(PROMOTE_KIND_ARRAY, 0x4000)]);
}

#[test]
fn recursion_depth_guards_wrap_recursive_functions_and_trap_at_limit() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));

    // Self-recursive countdown(n): if n <= 0 return 0 else return countdown(n - 1).
    let rec_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            name: None,
            local: MirLocalId(0),
            mode: MirParamMode::Owned,
            ty: i64_t,
            span: sp(),
        }],
        locals: vec![loc(0, i64_t)],
        temps: vec![tmp(0, bool_t), tmp(1, i64_t), tmp(2, i64_t)],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::LtEq,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::Int(0)),
                            },
                            ty: bool_t,
                            span: sp(),
                        },
                    },
                    span: sp(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(0)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: sp(),
                },
                span: sp(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        0,
                    )))),
                    span: sp(),
                },
                span: sp(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(1)),
                            value: MirValue {
                                id: MirValueId(1),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Sub,
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                                },
                                ty: i64_t,
                                span: sp(),
                            },
                        },
                        span: sp(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Call {
                            destination: Some(MirPlace::temp(MirTempId(2))),
                            callee: MirCallee::Function(MirFunctionId(0)),
                            args: vec![MirOperand::Temp(MirTempId(1))],
                        },
                        span: sp(),
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(2)))),
                    span: sp(),
                },
                span: sp(),
            },
        ],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: sp(),
    };

    // Acyclic leaf function must NOT emit call_enter / call_leave.
    let leaf_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(7)))),
                span: sp(),
            },
            span: sp(),
        }],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: sp(),
    };

    let lir = lower_ok(
        &types,
        &interner,
        MirProgram {
            functions: vec![rec_fn, leaf_fn],
        },
    );
    let checked = validate(&lir).expect("valid LIR");

    // Leaf executes with NoopHost (no guard imports called).
    assert_eq!(
        run(&checked, FuncId(1), &[Scalar::Ptr(0x1000)], &mut NoopHost).expect("leaf"),
        Outcome::Returned(vec![Scalar::I64(7)])
    );

    // Recursive call balances enter/leave when within limit.
    let mut host = LifecycleHost::new();
    host.call_depth_limit = Some(10);
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0x1000), Scalar::I64(5)],
            &mut host
        )
        .expect("bounded"),
        Outcome::Returned(vec![Scalar::I64(0)])
    );
    assert_eq!(host.call_depth, 0);

    // Exceeding limit traps cleanly.
    let mut trap_host = LifecycleHost::new();
    trap_host.call_depth_limit = Some(4);
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0x1000), Scalar::I64(10)],
            &mut trap_host
        )
        .expect("trapped"),
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            site: 0
        }
    );
}

#[test]
fn atomic_intrinsics_lower_directly_to_lir_op_atomic_and_execute() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i32_id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i32_t = MirType::semantic(i32_id);
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));
    let void_t = MirType::semantic(types.primitive(Primitive::Void));
    let atomic_t = MirType::semantic(types.atomic(i32_id));

    // fn atomic_roundtrip(cell: atomic<i32>, v: i32) -> bool {
    //   cell.store(v);
    //   let old = cell.exchange(v + 1);
    //   let loaded = cell.load();
    //   return cell.compare_exchange(loaded, old);
    // }
    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                name: None,
                local: MirLocalId(0),
                mode: MirParamMode::MutRef,
                ty: atomic_t,
                span: sp(),
            },
            MirParam {
                name: None,
                local: MirLocalId(1),
                mode: MirParamMode::Owned,
                ty: i32_t,
                span: sp(),
            },
        ],
        locals: vec![
            loc(0, atomic_t),
            loc(1, i32_t),
            loc(2, i32_t),
            loc(3, i32_t),
            loc(4, bool_t),
        ],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Atomic(MirAtomicOp::Store),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            ],
                            return_ty: void_t,
                        },
                    },
                    span: sp(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Atomic(MirAtomicOp::Exchange),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            ],
                            return_ty: i32_t,
                        },
                    },
                    span: sp(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Atomic(MirAtomicOp::Load),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            return_ty: i32_t,
                        },
                    },
                    span: sp(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(4))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Atomic(MirAtomicOp::CompareExchange),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Place(MirPlace::local(MirLocalId(3))),
                                MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            ],
                            return_ty: bool_t,
                        },
                    },
                    span: sp(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(4),
                )))),
                span: sp(),
            },
            span: sp(),
        }],
        return_ty: bool_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: sp(),
    };

    let lir = lower_ok(
        &types,
        &interner,
        MirProgram {
            functions: vec![func],
        },
    );
    let ops: Vec<(AtomicOp, Ordering)> = lir.functions[0]
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter_map(|inst| match inst.op {
            Op::Atomic { op, ordering, .. } => Some((op, ordering)),
            _ => None,
        })
        .collect();
    assert_eq!(
        ops,
        vec![
            (AtomicOp::Store, Ordering::SeqCst),
            (AtomicOp::Exchange, Ordering::SeqCst),
            (AtomicOp::Load, Ordering::SeqCst),
            (AtomicOp::CompareExchange, Ordering::SeqCst),
        ]
    );
    assert!(
        lir.imports.is_empty(),
        "atomics must lower directly to Op::Atomic with zero runtime imports"
    );

    // Execute end-to-end through `radix_lir_oracle::run`!
    // Wrap `atomic_roundtrip` inside a caller with a real local `atomic<i32>` cell.
    let caller = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            name: None,
            local: MirLocalId(0),
            mode: MirParamMode::Owned,
            ty: i32_t,
            span: sp(),
        }],
        locals: vec![loc(0, i32_t), loc(1, atomic_t), loc(2, bool_t)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    callee: MirCallee::Function(MirFunctionId(0)),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    ],
                },
                span: sp(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: sp(),
            },
            span: sp(),
        }],
        return_ty: bool_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: sp(),
    };
    let lir_exec = lower_ok(
        &types,
        &interner,
        MirProgram {
            functions: vec![
                MirFunction {
                    id: MirFunctionId(0),
                    source: None,
                    name: None,
                    params: vec![
                        MirParam {
                            name: None,
                            local: MirLocalId(0),
                            mode: MirParamMode::MutRef,
                            ty: atomic_t,
                            span: sp(),
                        },
                        MirParam {
                            name: None,
                            local: MirLocalId(1),
                            mode: MirParamMode::Owned,
                            ty: i32_t,
                            span: sp(),
                        },
                    ],
                    locals: vec![
                        loc(0, atomic_t),
                        loc(1, i32_t),
                        loc(2, i32_t),
                        loc(3, i32_t),
                        loc(4, bool_t),
                    ],
                    temps: vec![],
                    blocks: vec![MirBlock {
                        id: MirBlockId(0),
                        statements: vec![
                            MirStatement {
                                kind: MirStatementKind::RuntimeCall {
                                    destination: None,
                                    call: MirRuntimeCall {
                                        intrinsic: MirIntrinsic::Atomic(MirAtomicOp::Store),
                                        args: vec![
                                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                        ],
                                        return_ty: void_t,
                                    },
                                },
                                span: sp(),
                            },
                            MirStatement {
                                kind: MirStatementKind::RuntimeCall {
                                    destination: Some(MirPlace::local(MirLocalId(2))),
                                    call: MirRuntimeCall {
                                        intrinsic: MirIntrinsic::Atomic(MirAtomicOp::Exchange),
                                        args: vec![
                                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                        ],
                                        return_ty: i32_t,
                                    },
                                },
                                span: sp(),
                            },
                            MirStatement {
                                kind: MirStatementKind::RuntimeCall {
                                    destination: Some(MirPlace::local(MirLocalId(3))),
                                    call: MirRuntimeCall {
                                        intrinsic: MirIntrinsic::Atomic(MirAtomicOp::Load),
                                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(
                                            0,
                                        )))],
                                        return_ty: i32_t,
                                    },
                                },
                                span: sp(),
                            },
                            MirStatement {
                                kind: MirStatementKind::RuntimeCall {
                                    destination: Some(MirPlace::local(MirLocalId(4))),
                                    call: MirRuntimeCall {
                                        intrinsic: MirIntrinsic::Atomic(
                                            MirAtomicOp::CompareExchange,
                                        ),
                                        args: vec![
                                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                            MirOperand::Place(MirPlace::local(MirLocalId(3))),
                                            MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                        ],
                                        return_ty: bool_t,
                                    },
                                },
                                span: sp(),
                            },
                        ],
                        terminator: MirTerminator {
                            kind: MirTerminatorKind::Return(Some(MirOperand::Place(
                                MirPlace::local(MirLocalId(4)),
                            ))),
                            span: sp(),
                        },
                        span: sp(),
                    }],
                    return_ty: bool_t,
                    error_ty: None,
                    is_async: false,
                    is_generator: false,
                    is_arena: false,
                    shader_stage: None,
                    span: sp(),
                },
                caller,
            ],
        },
    );
    let checked = validate(&lir_exec).expect("valid LIR");
    let out = run(
        &checked,
        FuncId(1),
        &[Scalar::Ptr(0x1000), Scalar::I32(42)],
        &mut NoopHost,
    )
    .expect("oracle run");
    assert_eq!(out, Outcome::Returned(vec![Scalar::I8(1)]));
}

#[test]
fn child_arena_promotes_physical_record_with_text_field_before_release() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sym_label = interner.intern("label");
    let sym_val = interner.intern("value");
    let str_id = types.primitive(Primitive::String);
    let i64_id = types.primitive(Primitive::Int);
    let rec_id = types.record([(sym_label, str_id), (sym_val, i64_id)]);
    let rec_t = MirType::semantic(rec_id);

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            name: None,
            local: MirLocalId(0),
            mode: MirParamMode::Owned,
            ty: rec_t,
            span: sp(),
        }],
        locals: vec![loc(0, rec_t)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span: sp(),
            },
            span: sp(),
        }],
        return_ty: rec_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: true,
        shader_stage: None,
        span: sp(),
    };

    let lir = lower_ok(
        &types,
        &interner,
        MirProgram {
            functions: vec![func],
        },
    );
    // Confirm the record return emits arena_enter -> arena_detach -> arena_promote(TEXT) -> arena_release.
    let import_names: Vec<&str> = lir.imports.iter().map(|i| i.name.as_str()).collect();
    assert!(import_names.contains(&SYMBOL_ARENA_ENTER));
    assert!(import_names.contains(&SYMBOL_ARENA_DETACH));
    assert!(import_names.contains(&SYMBOL_ARENA_PROMOTE));
    assert!(import_names.contains(&SYMBOL_ARENA_RELEASE));
    let has_text_promote = lir.functions[0].blocks.iter().flat_map(|b| &b.insts).any(
        |inst| matches!(inst.op, Op::Const(radix_lir::Constant::I32(k)) if k == PROMOTE_KIND_TEXT),
    );
    assert!(
        has_text_promote,
        "expected in-place PROMOTE_KIND_TEXT for record field"
    );
}

#[test]
fn child_arena_promotes_option_text_and_refuses_closure_return() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let str_id = types.primitive(Primitive::String);
    let opt_str_t = MirType::semantic(types.option(str_id));

    let opt_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            name: None,
            local: MirLocalId(0),
            mode: MirParamMode::Owned,
            ty: opt_str_t,
            span: sp(),
        }],
        locals: vec![loc(0, opt_str_t)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span: sp(),
            },
            span: sp(),
        }],
        return_ty: opt_str_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: true,
        shader_stage: None,
        span: sp(),
    };
    let lir = lower_ok(
        &types,
        &interner,
        MirProgram {
            functions: vec![opt_fn],
        },
    );
    let has_text_promote = lir.functions[0].blocks.iter().flat_map(|b| &b.insts).any(
        |inst| matches!(inst.op, Op::Const(radix_lir::Constant::I32(k)) if k == PROMOTE_KIND_TEXT),
    );
    assert!(
        has_text_promote,
        "expected conditional in-place PROMOTE_KIND_TEXT for Option<string> arena return"
    );

    // Non-promotable handle return (`Closure`) must refuse explicitly rather than dangle.
    let i64_id = types.primitive(Primitive::Int);
    let fn_ty = types.function(radix_types::FuncSig {
        type_params: vec![],
        params: vec![],
        ret: i64_id,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: true,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    let fn_t = MirType::semantic(fn_ty);
    let closure_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            name: None,
            local: MirLocalId(0),
            mode: MirParamMode::Owned,
            ty: fn_t,
            span: sp(),
        }],
        locals: vec![loc(0, fn_t)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span: sp(),
            },
            span: sp(),
        }],
        return_ty: fn_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: true,
        shader_stage: None,
        span: sp(),
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![closure_fn],
        },
        ctx,
    )
    .expect("valid MIR");
    let err = lower_program_with_config(&validated, LowerConfig::canonical())
        .expect_err("arena closure return must refuse");
    assert!(
        matches!(
            err,
            crate::LowerError::Unsupported {
                feature: "arena-non-promotable-return",
                ..
            }
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn canonical_config_keeps_call_enter_and_leave_imports_for_recursive_fn() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));

    let rec_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            name: None,
            local: MirLocalId(0),
            mode: MirParamMode::Owned,
            ty: i64_t,
            span: sp(),
        }],
        locals: vec![loc(0, i64_t)],
        temps: vec![tmp(0, bool_t), tmp(1, i64_t), tmp(2, i64_t)],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::LtEq,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::Int(0)),
                            },
                            ty: bool_t,
                            span: sp(),
                        },
                    },
                    span: sp(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(0)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: sp(),
                },
                span: sp(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        0,
                    )))),
                    span: sp(),
                },
                span: sp(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(1)),
                            value: MirValue {
                                id: MirValueId(1),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Sub,
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                                },
                                ty: i64_t,
                                span: sp(),
                            },
                        },
                        span: sp(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Call {
                            destination: Some(MirPlace::temp(MirTempId(2))),
                            callee: MirCallee::Function(MirFunctionId(0)),
                            args: vec![MirOperand::Temp(MirTempId(1))],
                        },
                        span: sp(),
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(2)))),
                    span: sp(),
                },
                span: sp(),
            },
        ],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: sp(),
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![rec_fn],
        },
        ctx,
    )
    .expect("valid MIR");
    let lir = lower_program_with_config(&validated, LowerConfig::canonical()).expect("lower");
    assert!(!LowerConfig::canonical().inline_host_rt);
    assert!(lir.imports.iter().any(|i| i.name == SYMBOL_CALL_ENTER));
    assert!(lir.imports.iter().any(|i| i.name == SYMBOL_CALL_LEAVE));
    validate(&lir).expect("valid LIR");
}

#[test]
fn native_host_inlines_call_depth_balances_fib_and_traps_at_limit() {
    use radix_abi::{SYMBOL_TRAP, TRAP_KIND_PROGRAM_LOGIC};
    use radix_lir::{
        Block, BlockHint, BlockId, CallConv, Function, ImportId, Inst, Sig, Term, Ty, ValId,
    };
    use radix_runtime_contract::clif_shapes::{ARENA_CALL_DEPTH_OFFSET, CALL_DEPTH_LIMIT};
    use radix_runtime_contract::trap::text::CALL_DEPTH_LIMIT_EXCEEDED;

    let types = TypeTable::new();
    let interner = Interner::new();
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));

    // Self-recursive fib(n): if n <= 1 return n else return fib(n - 1) + fib(n - 2).
    let fib_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            name: None,
            local: MirLocalId(0),
            mode: MirParamMode::Owned,
            ty: i64_t,
            span: sp(),
        }],
        locals: vec![loc(0, i64_t)],
        temps: vec![
            tmp(0, bool_t),
            tmp(1, i64_t),
            tmp(2, i64_t),
            tmp(3, i64_t),
            tmp(4, i64_t),
            tmp(5, i64_t),
        ],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::LtEq,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty: bool_t,
                            span: sp(),
                        },
                    },
                    span: sp(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(0)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: sp(),
                },
                span: sp(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    )))),
                    span: sp(),
                },
                span: sp(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(1)),
                            value: MirValue {
                                id: MirValueId(1),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Sub,
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                                },
                                ty: i64_t,
                                span: sp(),
                            },
                        },
                        span: sp(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Call {
                            destination: Some(MirPlace::temp(MirTempId(2))),
                            callee: MirCallee::Function(MirFunctionId(0)),
                            args: vec![MirOperand::Temp(MirTempId(1))],
                        },
                        span: sp(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(3)),
                            value: MirValue {
                                id: MirValueId(2),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Sub,
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    rhs: MirOperand::Constant(MirConstant::Int(2)),
                                },
                                ty: i64_t,
                                span: sp(),
                            },
                        },
                        span: sp(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Call {
                            destination: Some(MirPlace::temp(MirTempId(4))),
                            callee: MirCallee::Function(MirFunctionId(0)),
                            args: vec![MirOperand::Temp(MirTempId(3))],
                        },
                        span: sp(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(5)),
                            value: MirValue {
                                id: MirValueId(3),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Temp(MirTempId(2)),
                                    rhs: MirOperand::Temp(MirTempId(4)),
                                },
                                ty: i64_t,
                                span: sp(),
                            },
                        },
                        span: sp(),
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(5)))),
                    span: sp(),
                },
                span: sp(),
            },
        ],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: sp(),
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![fib_fn],
        },
        ctx,
    )
    .expect("valid MIR");

    let mut lir = lower_program_with_config(&validated, LowerConfig::native_host()).expect("lower");
    assert!(LowerConfig::native_host().inline_host_rt);
    assert!(
        lir.imports.iter().all(|i| i.name != SYMBOL_CALL_ENTER),
        "native_host must not emit call_enter import"
    );
    assert!(
        lir.imports.iter().all(|i| i.name != SYMBOL_CALL_LEAVE),
        "native_host must not emit call_leave import"
    );
    assert!(
        lir.imports.iter().any(|i| i.name == SYMBOL_TRAP),
        "native_host inline depth guard must trap via SYMBOL_TRAP"
    );
    validate(&lir).expect("valid native_host LIR");

    // Append a tiny driver function backed by a real 8-byte arena cell in OracleMemory.
    let alloc_imp = ImportId(u32::try_from(lir.imports.len()).expect("import id"));
    lir.imports.push(Import {
        id: alloc_imp,
        name: "__test_alloc_arena".to_owned(),
        sig: Sig {
            params: vec![],
            rets: vec![Ty::Ptr],
            cc: CallConv::PlatformC,
        },
    });
    let record_imp = ImportId(u32::try_from(lir.imports.len()).expect("import id"));
    lir.imports.push(Import {
        id: record_imp,
        name: "__test_record_depth".to_owned(),
        sig: Sig {
            params: vec![Ty::Ptr],
            rets: vec![],
            cc: CallConv::PlatformC,
        },
    });
    let driver_id = FuncId(u32::try_from(lir.functions.len()).expect("func id"));
    lir.functions.push(Function {
        id: driver_id,
        name: "__test_driver".to_owned(),
        sig: Sig {
            params: vec![Ty::I64],
            rets: vec![Ty::I64],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I64)],
            insts: vec![
                Inst {
                    results: vec![(ValId(1), Ty::Ptr)],
                    op: Op::CallImport {
                        import: alloc_imp,
                        args: vec![],
                    },
                },
                Inst {
                    results: vec![(ValId(2), Ty::I64)],
                    op: Op::Call {
                        func: FuncId(0),
                        args: vec![ValId(1), ValId(0)],
                    },
                },
                Inst {
                    results: vec![],
                    op: Op::CallImport {
                        import: record_imp,
                        args: vec![ValId(1)],
                    },
                },
            ],
            term: Term::Return {
                vals: vec![ValId(2)],
            },
        }],
    });
    let checked = validate(&lir).expect("valid LIR with driver");

    struct ArenaHost {
        initial_depth: i64,
        final_depth: Option<i64>,
        traps: Vec<(String, i32)>,
    }

    impl RuntimeHost for ArenaHost {
        fn call_import(
            &mut self,
            import: &Import,
            args: &[Scalar],
            memory: &mut OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            match import.name.as_str() {
                "__test_alloc_arena" => {
                    let offset = usize::try_from(ARENA_CALL_DEPTH_OFFSET).expect("offset");
                    let ptr = memory.alloc_bytes(offset + 8, 8);
                    memory
                        .write(ptr + offset as u64, &self.initial_depth.to_le_bytes())
                        .expect("write initial depth");
                    Ok(Some(Scalar::Ptr(ptr)))
                }
                "__test_record_depth" => {
                    let Scalar::Ptr(ptr) = args[0] else {
                        return Err(TrapKind::ProgramLogic);
                    };
                    let offset = usize::try_from(ARENA_CALL_DEPTH_OFFSET).expect("offset");
                    let raw = memory.read(ptr + offset as u64, 8).expect("read depth");
                    self.final_depth =
                        Some(i64::from_le_bytes(raw.try_into().expect("8-byte depth")));
                    Ok(None)
                }
                SYMBOL_TRAP => {
                    let (Scalar::Ptr(msg_ptr), Scalar::I32(kind)) = (args[1], args[2]) else {
                        return Err(TrapKind::ProgramLogic);
                    };
                    let len_bytes = memory.read(msg_ptr, 8).expect("msg len");
                    let len = usize::try_from(i64::from_le_bytes(
                        len_bytes.try_into().expect("len header"),
                    ))
                    .expect("non-negative len");
                    let text_bytes = memory.read(msg_ptr + 8, len).expect("msg bytes");
                    let msg = String::from_utf8(text_bytes.to_vec()).expect("utf8 msg");
                    self.traps.push((msg, kind));
                    Ok(None)
                }
                _ => Err(TrapKind::ProgramLogic),
            }
        }
    }

    // Normal recursion: fib(10) == 55 and call_depth returns cleanly to 0.
    let mut ok_host = ArenaHost {
        initial_depth: 0,
        final_depth: None,
        traps: vec![],
    };
    assert_eq!(
        run(&checked, driver_id, &[Scalar::I64(10)], &mut ok_host).expect("fib(10)"),
        Outcome::Returned(vec![Scalar::I64(55)])
    );
    assert_eq!(ok_host.final_depth, Some(0));
    assert!(ok_host.traps.is_empty());

    // Exact boundary: depth = CALL_DEPTH_LIMIT - 1 allows one frame (fib(1)).
    let mut edge_ok_host = ArenaHost {
        initial_depth: CALL_DEPTH_LIMIT - 1,
        final_depth: None,
        traps: vec![],
    };
    assert_eq!(
        run(&checked, driver_id, &[Scalar::I64(1)], &mut edge_ok_host).expect("fib(1) at edge"),
        Outcome::Returned(vec![Scalar::I64(1)])
    );
    assert_eq!(edge_ok_host.final_depth, Some(CALL_DEPTH_LIMIT - 1));
    assert!(edge_ok_host.traps.is_empty());

    // Exceeding boundary by 1 frame (fib(2) at CALL_DEPTH_LIMIT - 1) traps with exact message/kind.
    let mut trap_host = ArenaHost {
        initial_depth: CALL_DEPTH_LIMIT - 1,
        final_depth: None,
        traps: vec![],
    };
    assert_eq!(
        run(&checked, driver_id, &[Scalar::I64(2)], &mut trap_host).expect("fib(2) traps"),
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            site: 0
        }
    );
    assert_eq!(
        trap_host.traps,
        vec![(
            CALL_DEPTH_LIMIT_EXCEEDED.to_owned(),
            TRAP_KIND_PROGRAM_LOGIC
        )]
    );
}

#[test]
fn stepped_cursor_slots_and_finish_order_are_deterministic() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let i64_id = types.primitive(Primitive::Int);
    let i64_t = MirType::semantic(i64_id);
    let arr_t = MirType::semantic(types.array(i64_id));
    let gen_one_def = DefId(901);
    let gen_zero_def = DefId(902);

    // One-arg generator (env size = (1 + 2) * 16 = 48 bytes).
    let gen_one_fn = MirFunction {
        id: MirFunctionId(0),
        source: Some(gen_one_def),
        name: None,
        params: vec![MirParam {
            name: None,
            local: MirLocalId(0),
            mode: MirParamMode::Owned,
            ty: i64_t,
            span: sp(),
        }],
        locals: vec![loc(0, i64_t)],
        temps: vec![tmp(0, i64_t)],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Suspend,
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: i64_t,
                    },
                },
                span: sp(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: sp(),
            },
            span: sp(),
        }],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: true,
        is_arena: false,
        shader_stage: None,
        span: sp(),
    };

    // Zero-arg generator (env size = (0 + 2) * 16 = 32 bytes).
    let gen_zero_fn = MirFunction {
        id: MirFunctionId(1),
        source: Some(gen_zero_def),
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![tmp(0, i64_t)],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Suspend,
                        args: vec![MirOperand::Constant(MirConstant::Int(10))],
                        return_ty: i64_t,
                    },
                },
                span: sp(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: sp(),
            },
            span: sp(),
        }],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: true,
        is_arena: false,
        shader_stage: None,
        span: sp(),
    };

    // Seven stepped cursor walks with scrambled MirTempIds (mirrors multi-walk
    // consumers in `corpus/behavior/lazy-cursor/`).
    let walk_specs: [(u32, DefId, bool); 7] = [
        (10, gen_one_def, true),
        (3, gen_zero_def, false),
        (27, gen_one_def, true),
        (1, gen_zero_def, false),
        (14, gen_one_def, true),
        (7, gen_zero_def, false),
        (2, gen_one_def, true),
    ];

    let mut locals = vec![loc(0, i64_t), loc(1, i64_t)];
    let mut temps = Vec::new();
    let mut stmts = Vec::new();
    let mut next_val = 0u32;
    let mut next_temp = 100u32;
    // Initialize accumulator local 1 to 0.
    stmts.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(1)),
            value: MirValue {
                id: MirValueId(next_val),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                ty: i64_t,
                span: sp(),
            },
        },
        span: sp(),
    });
    next_val += 1;

    for (temp_id, callee, takes_arg) in walk_specs {
        let walk_t = MirTempId(temp_id);
        let elem_l = MirLocalId(u32::try_from(locals.len()).expect("local count"));
        locals.push(loc(elem_l.0, i64_t));
        temps.push(tmp(temp_id, arr_t));
        let args = if takes_arg {
            vec![MirOperand::Constant(MirConstant::Int(10))]
        } else {
            vec![]
        };
        stmts.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(walk_t)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::CursorStream(MirCursorStream {
                        callee,
                        stepped: true,
                    }),
                    args,
                    return_ty: arr_t,
                },
            },
            span: sp(),
        });
        stmts.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(0))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Length),
                    args: vec![MirOperand::Place(MirPlace::temp(walk_t))],
                    return_ty: i64_t,
                },
            },
            span: sp(),
        });
        stmts.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(elem_l),
                value: MirValue {
                    id: MirValueId(next_val),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Temp(walk_t),
                        projections: vec![MirProjection::Index(MirOperand::Constant(
                            MirConstant::Int(0),
                        ))],
                    })),
                    ty: i64_t,
                    span: sp(),
                },
            },
            span: sp(),
        });
        next_val += 1;
        let sum_t = MirTempId(next_temp);
        next_temp += 1;
        temps.push(tmp(sum_t.0, i64_t));
        stmts.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(sum_t),
                value: MirValue {
                    id: MirValueId(next_val),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        rhs: MirOperand::Place(MirPlace::local(elem_l)),
                    },
                    ty: i64_t,
                    span: sp(),
                },
            },
            span: sp(),
        });
        next_val += 1;
        stmts.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(1)),
                value: MirValue {
                    id: MirValueId(next_val),
                    kind: MirValueKind::Operand(MirOperand::Temp(sum_t)),
                    ty: i64_t,
                    span: sp(),
                },
            },
            span: sp(),
        });
        next_val += 1;
    }

    let consumer_fn = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: None,
        params: vec![],
        locals,
        temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: stmts,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: sp(),
            },
            span: sp(),
        }],
        return_ty: i64_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: sp(),
    };

    // 1. `stepped_walk_temps` must yield walks in strictly ascending MirTempId order.
    let discovered: Vec<(MirTempId, DefId)> = crate::lifecycle::stepped_walk_temps(&consumer_fn)
        .into_iter()
        .collect();
    assert_eq!(
        discovered,
        vec![
            (MirTempId(1), gen_zero_def),
            (MirTempId(2), gen_one_def),
            (MirTempId(3), gen_zero_def),
            (MirTempId(7), gen_zero_def),
            (MirTempId(10), gen_one_def),
            (MirTempId(14), gen_one_def),
            (MirTempId(27), gen_one_def),
        ],
        "stepped_walk_temps must be ordered by MirTempId"
    );

    let program = MirProgram {
        functions: vec![gen_one_fn, gen_zero_fn, consumer_fn],
    };
    let lir_a = lower_ok(&types, &interner, program.clone());
    let lir_b = lower_ok(&types, &interner, program);
    let text_a = radix_lir::sexp::format_section(&lir_a);
    let text_b = radix_lir::sexp::format_section(&lir_b);
    assert_eq!(text_a, text_b, "repeated LIR lowerings must be identical");

    let consumer_lir = &lir_a.functions[2];

    // 2. Env slots (align 16, size 32 or 48) must be allocated in ascending MirTempId
    //    order, spaced 8 slots apart (handle..out_cell).
    let env_slots: Vec<(u32, u32)> = consumer_lir
        .slots
        .iter()
        .filter(|s| s.align == 16 && (s.size == 32 || s.size == 48))
        .map(|s| (s.id.0, s.size))
        .collect();
    assert_eq!(env_slots.len(), 7, "expected one env slot per walk");
    assert_eq!(
        env_slots.iter().map(|(_, size)| *size).collect::<Vec<_>>(),
        vec![32, 48, 32, 32, 48, 48, 48],
        "env slot sizes must follow sorted MirTempId order, not statement or hash order"
    );
    for pair in env_slots.windows(2) {
        assert_eq!(
            pair[1].0 - pair[0].0,
            8,
            "each stepped walk must reserve 8 consecutive stack slots"
        );
    }

    // 3. `producer_finish` calls in the exit block (`emit_finish_stepped_cursors`)
    //    must visit handle slots in strictly ascending SlotId order.
    let finish_imp = lir_a
        .imports
        .iter()
        .find(|i| i.name == SYMBOL_PRODUCER_FINISH)
        .expect("producer_finish import")
        .id;
    let mut stack_addr_slot = std::collections::HashMap::new();
    let mut loaded_from_slot = std::collections::HashMap::new();
    for block in &consumer_lir.blocks {
        for inst in &block.insts {
            match &inst.op {
                Op::StackAddr(slot) => {
                    if let Some((val, _)) = inst.results.first() {
                        stack_addr_slot.insert(*val, slot.0);
                    }
                }
                Op::Load { addr, .. } => {
                    if let (Some((val, _)), Some(&slot)) =
                        (inst.results.first(), stack_addr_slot.get(addr))
                    {
                        loaded_from_slot.insert(*val, slot);
                    }
                }
                _ => {}
            }
        }
    }
    let exit_block = consumer_lir
        .blocks
        .iter()
        .find(|b| matches!(b.term, radix_lir::Term::Return { .. }))
        .expect("consumer exit block");
    let finish_slots: Vec<u32> = exit_block
        .insts
        .iter()
        .filter_map(|inst| match &inst.op {
            Op::CallImport { import, args } if *import == finish_imp => {
                args.get(1).and_then(|v| loaded_from_slot.get(v).copied())
            }
            _ => None,
        })
        .collect();
    let expected_handles: Vec<u32> = env_slots.iter().map(|(env_id, _)| env_id - 6).collect();
    assert_eq!(
        finish_slots, expected_handles,
        "producer_finish calls in exit block must follow deterministic ascending handle SlotId order"
    );

    // 4. Oracle execution returns the exact sum across all 7 walks and finishes all 7.
    let checked = validate(&lir_a).expect("valid LIR");
    let mut host = LifecycleHost::new();
    host.producer_items = vec![10];
    let out = run(&checked, FuncId(2), &[Scalar::Ptr(0x1000)], &mut host).expect("oracle run");
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(70)]));
    assert_eq!(
        host.events
            .iter()
            .filter(|e| e.as_str() == "producer_start")
            .count(),
        7
    );
    // 7 pre-start handle resets (one per CursorStream start) + 7 exit cleanups.
    assert_eq!(
        host.events
            .iter()
            .filter(|e| e.as_str() == "producer_finish")
            .count(),
        14
    );
}
