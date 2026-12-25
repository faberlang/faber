//! Regression tests confirming panic, abort, and uncaught-throw blocks terminate
//! directly with `Term::Trap { kind: TrapKind::ProgramLogic, site: 0 }` immediately
//! after calling `__faber_rt_v1_trap`, without a dead `const (i8 +1)` branch or an
//! unreachable fallthrough block (`#2555`).

use crate::*;
use radix_abi::{
    SYMBOL_TEXT_CONCAT, SYMBOL_TEXT_DEBUG, SYMBOL_TRAP, TRAP_KIND_ABORT, TRAP_KIND_PROGRAM_LOGIC,
};
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{Import, ImportId, sexp};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateKind, MirBlock, MirInterner, MirIntrinsic,
    MirLocal, MirNamedOperand, MirParam, MirParamMode, MirPlace, MirProgram, MirRuntimeCall,
    MirStatement, MirTerminator, MirValidationContext,
};

struct PanicCaptureHost {
    events: Vec<(String, i32)>,
}

impl Default for PanicCaptureHost {
    fn default() -> Self {
        Self { events: Vec::new() }
    }
}

impl PanicCaptureHost {
    fn read_text(mem: &OracleMemory, ptr: u64) -> String {
        let len_bytes = mem.read(ptr, 8).expect("read text len");
        let len = i64::from_le_bytes(len_bytes.try_into().expect("8 bytes"));
        let raw = mem
            .read(ptr + 8, usize::try_from(len).expect("non-negative len"))
            .expect("read text payload");
        String::from_utf8(raw.to_vec()).expect("valid utf8 text")
    }

    fn alloc_text(mem: &mut OracleMemory, text: &str) -> u64 {
        let bytes = text.as_bytes();
        let ptr = mem.alloc_bytes(8 + bytes.len(), 8);
        mem.write(ptr, &(bytes.len() as u64).to_le_bytes())
            .expect("write text len");
        mem.write(ptr + 8, bytes).expect("write text payload");
        ptr
    }
}

impl RuntimeHost for PanicCaptureHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        match import.name.as_str() {
            SYMBOL_TEXT_DEBUG => {
                let [Scalar::Ptr(_arena), Scalar::Ptr(msg_ptr)] = args else {
                    panic!("unexpected args for {SYMBOL_TEXT_DEBUG}: {args:?}");
                };
                let out = format!("{:?}", Self::read_text(mem, *msg_ptr));
                Ok(Some(Scalar::Ptr(Self::alloc_text(mem, &out))))
            }
            SYMBOL_TEXT_CONCAT => {
                let [Scalar::Ptr(_arena), Scalar::Ptr(lhs), Scalar::Ptr(rhs)] = args else {
                    panic!("unexpected args for {SYMBOL_TEXT_CONCAT}: {args:?}");
                };
                let mut out = Self::read_text(mem, *lhs);
                out.push_str(&Self::read_text(mem, *rhs));
                Ok(Some(Scalar::Ptr(Self::alloc_text(mem, &out))))
            }
            SYMBOL_TRAP => {
                let [Scalar::Ptr(_arena), Scalar::Ptr(msg_ptr), Scalar::I32(kind)] = args else {
                    panic!("unexpected args for {SYMBOL_TRAP}: {args:?}");
                };
                self.events.push((Self::read_text(mem, *msg_ptr), *kind));
                Ok(None)
            }
            other => panic!("unexpected import {other}"),
        }
    }
}

fn span() -> Span {
    Span::default()
}

fn trap_import_id(program: &Program) -> ImportId {
    let idx = program
        .imports
        .iter()
        .position(|imp| imp.name == SYMBOL_TRAP)
        .expect("program must import SYMBOL_TRAP");
    ImportId(u32::try_from(idx).expect("import id fits in u32"))
}

fn assert_direct_trap_after_rt_call(program: &Program, func: &Function) {
    let trap_id = trap_import_id(program);
    let mut trap_blocks = 0;

    for block in &func.blocks {
        assert!(
            !matches!(block.term, Term::Unreachable),
            "block {:?} must not emit a dead (unreachable) terminator",
            block.id
        );

        let last_is_rt_trap = block.insts.last().is_some_and(
            |inst| matches!(inst.op, Op::CallImport { import, .. } if import == trap_id),
        );
        let any_rt_trap = block
            .insts
            .iter()
            .any(|inst| matches!(inst.op, Op::CallImport { import, .. } if import == trap_id));
        if any_rt_trap {
            trap_blocks += 1;
            assert!(
                last_is_rt_trap,
                "__faber_rt_v1_trap must be the final instruction in block {:?}",
                block.id
            );
            assert_eq!(
                block.term,
                Term::Trap {
                    kind: TrapKind::ProgramLogic,
                    site: 0,
                },
                "block {:?} calling __faber_rt_v1_trap must terminate directly with Term::Trap",
                block.id
            );
        }

        if let Term::Branch { cond, .. } = block.term {
            let is_const_one = block.insts.iter().any(|inst| {
                inst.results.iter().any(|(v, _)| *v == cond)
                    && matches!(inst.op, Op::Const(Constant::I8(1)))
            });
            assert!(
                !is_const_one,
                "block {:?} must not branch on constant (i8 +1)",
                block.id
            );
        }
    }

    assert!(
        trap_blocks > 0,
        "expected at least one __faber_rt_v1_trap block"
    );

    let printed = sexp::to_string_pretty(program);
    assert!(
        !printed.contains("(unreachable)"),
        "unexpected (unreachable) block in LIR:\n{printed}"
    );
}

#[test]
fn panic_and_abort_terminate_directly_with_trap() {
    let types = TypeTable::new();
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let never_ty = MirType::semantic(types.primitive(Primitive::Never));

    for (intrinsic, expected_kind) in [
        (MirIntrinsic::Panic, TRAP_KIND_PROGRAM_LOGIC),
        (MirIntrinsic::Abort, TRAP_KIND_ABORT),
    ] {
        let mut interner = Interner::new();
        let boom = interner.intern("boom");
        let prog = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic,
                                args: vec![MirOperand::Constant(MirConstant::String(boom))],
                                return_ty: never_ty,
                            },
                        },
                        span: span(),
                    }],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Unreachable,
                        span: span(),
                    },
                    span: span(),
                }],
                return_ty: void_ty,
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
        let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
        let lir = lower_program(&validated).expect("lower MIR");
        assert_direct_trap_after_rt_call(&lir, &lir.functions[0]);

        let checked = validate(&lir).expect("valid LIR");
        let mut host = PanicCaptureHost::default();
        assert_eq!(
            run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("run"),
            Outcome::Trapped {
                kind: TrapKind::ProgramLogic,
                site: 0,
            }
        );
        assert_eq!(host.events, vec![("boom".to_owned(), expected_kind)]);
    }
}

#[test]
fn dead_statements_after_panic_are_skipped() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let stop = interner.intern("stop");
    let dead = interner.intern("dead");
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let never_ty = MirType::semantic(types.primitive(Primitive::Never));

    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Panic,
                                args: vec![MirOperand::Constant(MirConstant::String(stop))],
                                return_ty: never_ty,
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Abort,
                                args: vec![MirOperand::Constant(MirConstant::String(dead))],
                                return_ty: never_ty,
                            },
                        },
                        span: span(),
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Unreachable,
                    span: span(),
                },
                span: span(),
            }],
            return_ty: void_ty,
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
    let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("lower MIR");
    let func = &lir.functions[0];
    assert_direct_trap_after_rt_call(&lir, func);

    let trap_id = trap_import_id(&lir);
    let trap_calls = func
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|inst| matches!(inst.op, Op::CallImport { import, .. } if import == trap_id))
        .count();
    assert_eq!(trap_calls, 1, "dead second panic call must not be lowered");

    let checked = validate(&lir).expect("valid LIR");
    let mut host = PanicCaptureHost::default();
    assert_eq!(
        run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("run"),
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            site: 0,
        }
    );
    assert_eq!(
        host.events,
        vec![("stop".to_owned(), TRAP_KIND_PROGRAM_LOGIC)]
    );
}

#[test]
fn uncaught_io_fault_panic_terminates_directly_with_abort_kind() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let path_sym = interner.intern("path");
    let path_val = interner.intern("missing.txt");
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let never_ty = MirType::semantic(types.primitive(Primitive::Never));
    let enum_def = DefId(500);
    let not_found_def = DefId(501);
    let enum_ty = MirType::semantic(types.intern(Type::Enum(enum_def)));

    let mut ctx = MirValidationContext::new(&types);
    ctx.display_names.insert(enum_def, "IoFault".into());
    ctx.variant_parents.insert(not_found_def, enum_def);
    ctx.variant_positions.insert(not_found_def, 0);
    ctx.variant_fields.insert(not_found_def, Default::default());
    ctx.variant_fields
        .get_mut(&not_found_def)
        .expect("variant fields")
        .insert(path_sym, str_ty);
    ctx.variant_field_order
        .insert(not_found_def, vec![path_sym]);
    ctx.display_names
        .insert(not_found_def, "IoFault.NotFound".into());
    ctx.enum_variants.insert(enum_def, vec![not_found_def]);
    ctx.interner = MirInterner::Borrowed(&interner);

    let prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: bool_ty,
                mode: MirParamMode::Owned,
                span: span(),
            }],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: bool_ty,
                    mutable: true,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: enum_ty,
                    mutable: true,
                    span: span(),
                },
            ],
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
                        span: span(),
                    },
                    span: span(),
                },
                MirBlock {
                    id: MirBlockId(1),
                    statements: vec![
                        MirStatement {
                            kind: MirStatementKind::Construct {
                                destination: MirPlace::local(MirLocalId(1)),
                                aggregate: MirAggregate {
                                    kind: MirAggregateKind::EnumVariant(not_found_def),
                                    ty: enum_ty,
                                    fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                        name: path_sym,
                                        value: MirOperand::Constant(MirConstant::String(path_val)),
                                    }]),
                                },
                            },
                            span: span(),
                        },
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: None,
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::Panic,
                                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                                    return_ty: never_ty,
                                },
                            },
                            span: span(),
                        },
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Unreachable,
                        span: span(),
                    },
                    span: span(),
                },
                MirBlock {
                    id: MirBlockId(2),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: span(),
                    },
                    span: span(),
                },
            ],
            return_ty: void_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };

    let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("lower MIR");
    assert_direct_trap_after_rt_call(&lir, &lir.functions[0]);

    let checked = validate(&lir).expect("valid LIR");
    let mut host = PanicCaptureHost::default();
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I8(1)],
            &mut host
        )
        .expect("run trap branch"),
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            site: 0,
        }
    );
    assert_eq!(host.events.len(), 1);
    assert_eq!(host.events[0].1, TRAP_KIND_ABORT);
    assert!(
        host.events[0].0.contains("missing.txt"),
        "expected path in panic message, got {:?}",
        host.events[0].0
    );
}
