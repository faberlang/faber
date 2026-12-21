//! Decoded differential tests for `Program.entries`, read-only static `DataObject`
//! materialization (`String` / `Ascii` / `Bytes`), and neutral `faber-rt-v1`
//! channel / `Panic` / `Abort` lowering.

use crate::parity_tests::clif_jit;
use crate::*;
use radix_abi::{SYMBOL_TRAP, TRAP_KIND_ABORT, TRAP_KIND_PROGRAM_LOGIC};
use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{Entry, EntryKind, Import};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirBlock, MirCallee, MirInterner, MirIntrinsic, MirLocal, MirOptionOp, MirParam, MirParamMode,
    MirPlace, MirProgram, MirRuntimeCall, MirStatement, MirTerminator, MirValidationContext,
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

/// Deterministic test host implementing the neutral `faber-rt-v1` console and trap imports.
#[derive(Default)]
struct ConsoleTrapHost {
    thread_arena: bool,
    opener: Option<(u64, u64)>,
    stdout: Vec<String>,
    stderr: Vec<String>,
    traps: Vec<(String, i32)>,
}

impl ConsoleTrapHost {
    fn read_len_prefixed_utf8(mem: &OracleMemory, ptr: u64) -> String {
        let len_bytes = mem.read(ptr, 8).expect("read text len");
        let len = i64::from_le_bytes(len_bytes.try_into().expect("8 bytes"));
        let raw = mem
            .read(ptr + 8, usize::try_from(len).expect("non-negative len"))
            .expect("read text payload");
        String::from_utf8(raw.to_vec()).expect("valid utf-8")
    }

    fn read_nul_terminated_ascii(mem: &OracleMemory, ptr: u64) -> String {
        let mut bytes = Vec::new();
        let mut off = 0u64;
        loop {
            let b = mem.read(ptr + off, 1).expect("read ascii byte")[0];
            if b == 0 {
                break;
            }
            bytes.push(b);
            off += 1;
        }
        String::from_utf8(bytes).expect("valid ascii")
    }
}

impl RuntimeHost for ConsoleTrapHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        let args = if self.thread_arena { &args[1..] } else { args };
        match import.name.as_str() {
            radix_abi::SYMBOL_SERMO_OPEN => Ok(Some(args[0])),
            radix_abi::SYMBOL_VALOR_TEXT | radix_abi::SYMBOL_VALOR_GET_TEXT_OR => Ok(Some(args[0])),
            radix_abi::SYMBOL_SERMO_SET_OPENER => {
                let [Scalar::Ptr(route), Scalar::Ptr(text)] = args else {
                    panic!()
                };
                assert!(self.opener.replace((*route, *text)).is_none());
                Ok(None)
            }
            radix_abi::SYMBOL_SERMO_MATERIALIZE_VALOR => {
                let (route, text) = self.opener.take().unwrap();
                assert_eq!(Scalar::Ptr(route), args[0]);
                let output = match Self::read_len_prefixed_utf8(mem, route).as_str() {
                    "consolum:dic" => &mut self.stdout,
                    "consolum:mone" => &mut self.stderr,
                    _ => panic!("unexpected route"),
                };
                output.push(Self::read_len_prefixed_utf8(mem, text));
                Ok(Some(Scalar::Ptr(0)))
            }
            radix_abi::SYMBOL_SERMO_FAILED => Ok(Some(Scalar::I8(0))),
            radix_abi::SYMBOL_SERMO_FAULT_MESSAGE => {
                let ptr = mem.alloc_bytes(8, 8);
                mem.write(ptr, &0i64.to_le_bytes()).unwrap();
                Ok(Some(Scalar::Ptr(ptr)))
            }
            radix_abi::SYMBOL_TEXT_I64
            | radix_abi::SYMBOL_TEXT_F64
            | radix_abi::SYMBOL_TEXT_I1
            | radix_abi::SYMBOL_VALOR_ASCII => {
                let text = match args[0] {
                    Scalar::Ptr(p) => Self::read_nul_terminated_ascii(mem, p),
                    Scalar::I64(v) => v.to_string(),
                    Scalar::F64(v) => v.to_string(),
                    Scalar::I8(v) => if v != 0 { "verum" } else { "falsum" }.to_owned(),
                    _ => panic!(),
                };
                let ptr = mem.alloc_bytes(8 + text.len(), 8);
                mem.write(ptr, &(text.len() as i64).to_le_bytes()).unwrap();
                mem.write(ptr + 8, text.as_bytes()).unwrap();
                Ok(Some(Scalar::Ptr(ptr)))
            }
            SYMBOL_TRAP => {
                let (Scalar::Ptr(p), Scalar::I32(kind)) = (args[0], args[1]) else {
                    return Err(TrapKind::ProgramLogic);
                };
                let msg = Self::read_len_prefixed_utf8(mem, p);
                self.traps.push((msg, kind));
                Ok(None)
            }
            other => panic!("unexpected import {other}"),
        }
    }
}

#[test]
fn entries_populate_explicit_main_and_authored_exports() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let helper_sym = interner.intern("helper");
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));

    // fn0: authored helper(x: int) -> int
    // fn1: unreferenced synthetic vacuum entry (Main)
    // fn2: referenced synthetic helper (must NOT be chosen as Main)
    let program = MirProgram {
        functions: vec![
            MirFunction {
                id: MirFunctionId(0),
                source: Some(DefId(7)),
                name: Some(helper_sym),
                params: vec![MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: int_ty,
                    mode: MirParamMode::Owned,
                    span: span(),
                }],
                locals: vec![local(0, int_ty)],
                temps: vec![],
                blocks: vec![block(
                    0,
                    vec![],
                    MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(0)))),
                        span: span(),
                    },
                )],
                return_ty: int_ty,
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
                params: vec![],
                locals: vec![],
                temps: vec![],
                blocks: vec![block(
                    0,
                    vec![MirStatement {
                        kind: MirStatementKind::Call {
                            destination: None,
                            callee: MirCallee::Function(MirFunctionId(2)),
                            args: vec![],
                        },
                        span: span(),
                    }],
                    MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: span(),
                    },
                )],
                return_ty: void_ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            },
            MirFunction {
                id: MirFunctionId(2),
                source: None,
                name: None,
                params: vec![],
                locals: vec![],
                temps: vec![],
                blocks: vec![block(
                    0,
                    vec![],
                    MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: span(),
                    },
                )],
                return_ty: void_ty,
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
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("lower");

    assert_eq!(
        lir.entries,
        vec![
            Entry {
                name: "main".to_owned(),
                func: FuncId(1),
                kind: EntryKind::Main,
            },
            Entry {
                name: "helper".to_owned(),
                func: FuncId(0),
                kind: EntryKind::Export,
            },
        ]
    );

    let encoded1 = sexp::encode(&lir).to_string_pretty();
    let decoded = sexp::decode(&encoded1).expect("decode");
    let encoded2 = sexp::encode(&decoded).to_string_pretty();
    assert_eq!(encoded1, encoded2);
    validate(&decoded).expect("validate");
    assert_eq!(decoded.entries, lir.entries);
}

#[test]
fn static_data_dedup_escapes_and_console_parity() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let hello = interner.intern(r"salve\nmunde");
    let asc = interner.intern("abc");
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let ascii_ty = MirType::semantic(types.primitive(Primitive::Ascii));
    let bytes_ty = MirType::semantic(types.primitive(Primitive::Bytes));
    let i64t =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64)));
    let u64t =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let boolt = MirType::semantic(types.primitive(Primitive::Bool));
    let f64t =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F64)));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                local(0, str_ty),
                local(1, str_ty),
                local(2, ascii_ty),
                local(3, bytes_ty),
                local(4, i64t),
                local(5, u64t),
                local(6, boolt),
                local(7, f64t),
            ],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![
                    // Two identical string literals must deduplicate to one DataObject.
                    assign(
                        place(0),
                        MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::String(
                                hello,
                            ))),
                            ty: str_ty,
                            span: span(),
                        },
                    ),
                    assign(
                        place(1),
                        MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::String(
                                hello,
                            ))),
                            ty: str_ty,
                            span: span(),
                        },
                    ),
                    assign(
                        place(2),
                        MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Ascii(
                                asc,
                            ))),
                            ty: ascii_ty,
                            span: span(),
                        },
                    ),
                    assign(
                        place(3),
                        MirValue {
                            id: MirValueId(3),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Bytes(
                                vec![0xDE, 0xAD, 0xBE, 0xEF],
                            ))),
                            ty: bytes_ty,
                            span: span(),
                        },
                    ),
                    assign(
                        place(4),
                        MirValue {
                            id: MirValueId(4),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(-7))),
                            ty: i64t,
                            span: span(),
                        },
                    ),
                    assign(
                        place(5),
                        MirValue {
                            id: MirValueId(5),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(
                                99,
                            ))),
                            ty: u64t,
                            span: span(),
                        },
                    ),
                    assign(
                        place(6),
                        MirValue {
                            id: MirValueId(6),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Bool(
                                true,
                            ))),
                            ty: boolt,
                            span: span(),
                        },
                    ),
                    assign(
                        place(7),
                        MirValue {
                            id: MirValueId(7),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(
                                3.5,
                            ))),
                            ty: f64t,
                            span: span(),
                        },
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: span(),
                },
            )],
            return_ty: void_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
    };

    let outputs = [
        (0, false),
        (1, false),
        (2, true),
        (4, true),
        (5, false),
        (6, false),
        (7, false),
    ];
    let mut clif_program = program.clone();
    add_console(
        &mut clif_program.functions[0],
        &mut types,
        &mut interner,
        &outputs,
        true,
    );
    let mut program = program;
    add_console(
        &mut program.functions[0],
        &mut types,
        &mut interner,
        &outputs,
        false,
    );
    // CLIF declines unused `MirConstant::Bytes` locals (`clif_byte_buffer_not_yet`);
    // remove the unprinted bytes local only for the CLIF JIT oracle run while LIR lowers
    // and validates all 3 static data objects (text, ascii, bytes).
    clif_program.functions[0]
        .locals
        .retain(|l| l.id != MirLocalId(3));
    clif_program.functions[0].blocks[0].statements.retain(|stmt| {
        !matches!(
            &stmt.kind,
            MirStatementKind::Assign { place, .. } if place.base == MirPlaceBase::Local(MirLocalId(3))
        )
    });
    let mut clif_ctx = MirValidationContext::new(&types);
    clif_ctx.sermo_def = Some(DefId(4300));
    clif_ctx.meus_def = Some(DefId(4301));
    clif_ctx.interner = MirInterner::Borrowed(&interner);
    let latin = clif_ctx
        .display_tokens
        .intern(&radix_runtime_contract::display_tokens::DisplayTokens::latin());
    clif_ctx
        .display_tokens
        .by_function
        .insert(MirFunctionId(0), latin);
    let clif_validated = ValidatedMir::new(clif_program, clif_ctx).expect("valid CLIF MIR");
    let (clif_stdout, clif_stderr) = clif_jit::run_io(&clif_validated, &interner, MirFunctionId(0));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");

    for thread_arena in [false, true] {
        let lir =
            lower_program_with_config(&validated, LowerConfig { thread_arena }).expect("LIR lower");

        // Three distinct original literals, the two shared routes, plus their two
        // route-unavailable trap messages; § has no literal part.
        assert_eq!(lir.data.len(), 3 + 2 + 2);
        assert!(lir.data.iter().all(|d| d.readonly));
        // All imports must be neutral `__faber_rt_v1_*` symbols.
        assert!(
            lir.imports
                .iter()
                .all(|imp| imp.name.starts_with("__faber_rt_v1_"))
        );

        let encoded1 = sexp::encode(&lir).to_string_pretty();
        let decoded = sexp::decode(&encoded1).expect("decode");
        let encoded2 = sexp::encode(&decoded).to_string_pretty();
        assert_eq!(encoded1, encoded2);
        let checked = validate(&decoded).expect("validate");

        let mut host = ConsoleTrapHost {
            thread_arena,
            ..ConsoleTrapHost::default()
        };
        let args = if thread_arena {
            vec![Scalar::Ptr(0)]
        } else {
            vec![]
        };
        assert_eq!(
            run(&checked, FuncId(0), &args, &mut host).expect("oracle run"),
            Outcome::Returned(vec![])
        );
        assert_eq!(host.stdout, clif_stdout);
        assert_eq!(host.stderr, clif_stderr);
    }
}

#[test]
fn panic_and_abort_report_message_and_trap() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let boom = interner.intern("fatal error");
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let never_ty = MirType::semantic(types.primitive(Primitive::Never));

    for intrinsic in [MirIntrinsic::Panic, MirIntrinsic::Abort] {
        let expected_kind = if matches!(intrinsic, MirIntrinsic::Abort) {
            TRAP_KIND_ABORT
        } else {
            TRAP_KIND_PROGRAM_LOGIC
        };
        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![],
                temps: vec![],
                blocks: vec![block(
                    0,
                    vec![MirStatement {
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
                    MirTerminator {
                        kind: MirTerminatorKind::Unreachable,
                        span: span(),
                    },
                )],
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
        let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
        clif_jit::assert_traps(
            &validated,
            &interner,
            MirFunctionId(0),
            false,
            Some("fatal error"),
        );
        if clif_jit::in_trap_child() {
            continue;
        }

        let lir = lower_program(&validated).expect("lower");
        let decoded = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode");
        let checked = validate(&decoded).expect("validate");

        let mut host = ConsoleTrapHost {
            thread_arena: true,
            ..ConsoleTrapHost::default()
        };
        let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("oracle run");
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
        assert_eq!(host.traps, vec![("fatal error".to_owned(), expected_kind)]);
    }
}

#[test]
fn panic_renders_integer_argument() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let never_ty = MirType::semantic(types.primitive(Primitive::Never));
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Panic,
                            args: vec![MirOperand::Constant(MirConstant::Int(42))],
                            return_ty: never_ty,
                        },
                    },
                    span: span(),
                }],
                MirTerminator {
                    kind: MirTerminatorKind::Unreachable,
                    span: span(),
                },
            )],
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
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("lower");
    let checked = validate(&lir).expect("validate");
    let mut host = ConsoleTrapHost {
        thread_arena: true,
        ..ConsoleTrapHost::default()
    };
    let out = run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("oracle run");
    assert!(matches!(
        out,
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            ..
        }
    ));
    assert_eq!(host.traps, vec![("42".to_owned(), TRAP_KIND_PROGRAM_LOGIC)]);
}

#[test]
fn option_string_coalesce_and_print_end_to_end_parity() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let fallback_sym = interner.intern("guest");
    let alice_sym = interner.intern("alice");
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let opt_str_ty = MirType::semantic(types.intern(Type::Option(str_ty.semantic_id())));

    let worker = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: bool_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, bool_ty), local(1, opt_str_ty), local(2, str_ty)],
        temps: vec![],
        blocks: vec![
            block(
                0,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(0)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: span(),
                },
            ),
            block(
                1,
                vec![assign(
                    place(1),
                    MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Option(MirOptionOp::Some(MirOperand::Constant(
                            MirConstant::String(alice_sym),
                        ))),
                        ty: opt_str_ty,
                        span: span(),
                    },
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(3)),
                    span: span(),
                },
            ),
            block(
                2,
                vec![assign(
                    place(1),
                    MirValue {
                        id: MirValueId(1),
                        kind: MirValueKind::Option(MirOptionOp::None),
                        ty: opt_str_ty,
                        span: span(),
                    },
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(3)),
                    span: span(),
                },
            ),
            block(
                3,
                vec![assign(
                    place(2),
                    MirValue {
                        id: MirValueId(2),
                        kind: MirValueKind::Option(MirOptionOp::Coalesce {
                            value: MirOperand::Place(place(1)),
                            fallback: MirOperand::Constant(MirConstant::String(fallback_sym)),
                        }),
                        ty: str_ty,
                        span: span(),
                    },
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: span(),
                },
            ),
        ],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    for present in [true, false] {
        let entry = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![MirStatement {
                    kind: MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![MirOperand::Constant(MirConstant::Bool(present))],
                    },
                    span: span(),
                }],
                MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: span(),
                },
            )],
            return_ty: void_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        };

        let program = MirProgram {
            functions: vec![entry, worker.clone()],
        };
        let mut clif_program = program.clone();
        let mut program = program;
        add_console(
            &mut clif_program.functions[1],
            &mut types,
            &mut interner,
            &[(2, false)],
            true,
        );
        add_console(
            &mut program.functions[1],
            &mut types,
            &mut interner,
            &[(2, false)],
            false,
        );
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx.sermo_def = Some(DefId(4300));
        ctx.meus_def = Some(DefId(4301));
        let clif = ValidatedMir::new(clif_program, ctx).expect("CLIF MIR");
        let (clif_stdout, _) = clif_jit::run_io(&clif, &interner, MirFunctionId(0));
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let validated = ValidatedMir::new(program, ctx).expect("LIR MIR");

        let lir = lower_program(&validated).expect("lower");
        let decoded = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode");
        let checked = validate(&decoded).expect("validate");

        assert_eq!(decoded.entries.len(), 1);
        assert_eq!(decoded.entries[0].kind, EntryKind::Main);

        let mut host = ConsoleTrapHost {
            thread_arena: true,
            ..ConsoleTrapHost::default()
        };
        assert_eq!(
            run(
                &checked,
                decoded.entries[0].func,
                &[Scalar::Ptr(0)],
                &mut host
            )
            .expect("oracle run"),
            Outcome::Returned(vec![])
        );
        assert_eq!(host.stdout, clif_stdout);
        assert_eq!(
            host.stdout,
            vec![if present { "alice" } else { "guest" }.to_owned()]
        );
    }
}

#[test]
fn non_scalar_error_channel_enum_trycall_parity() {
    use radix_mir::{
        MirAggregate, MirAggregateFields, MirAggregateKind, MirNamedOperand, MirProjection,
    };

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));

    let fault_def = DefId(4200);
    let ok_def = DefId(4210);
    let coded_def = DefId(4211);
    let fault_ty = MirType::semantic(types.intern(Type::Enum(fault_def)));
    let f_code = interner.intern("code");

    // fn1(fail: bool) -> i64 ⇥ IoFault (register return + physical error out-param).
    let fallible_enum = MirFunction {
        id: MirFunctionId(1),
        source: Some(DefId(4201)),
        name: Some(interner.intern("fallible_enum")),
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: bool_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, bool_ty), local(1, fault_ty)],
        temps: vec![],
        blocks: vec![
            block(
                0,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(0)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: span(),
                },
            ),
            block(
                1,
                vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: place(1),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::EnumVariant(coded_def),
                            ty: fault_ty,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: f_code,
                                value: MirOperand::Constant(MirConstant::Int(77)),
                            }]),
                        },
                    },
                    span: span(),
                }],
                MirTerminator {
                    kind: MirTerminatorKind::ReturnError(MirOperand::Place(place(1))),
                    span: span(),
                },
            ),
            block(
                2,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        42,
                    )))),
                    span: span(),
                },
            ),
        ],
        return_ty: i64_ty,
        error_ty: Some(fault_ty),
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // fn2(fail: bool) -> void ⇥ string (handle error returned in `(ptr, i8)` registers).
    let err_msg_sym = interner.intern("\"boom\"");
    let fallible_str = MirFunction {
        id: MirFunctionId(2),
        source: Some(DefId(4202)),
        name: Some(interner.intern("fallible_str")),
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: bool_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, bool_ty)],
        temps: vec![],
        blocks: vec![
            block(
                0,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(0)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: span(),
                },
            ),
            block(
                1,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::ReturnError(MirOperand::Constant(
                        MirConstant::String(err_msg_sym),
                    )),
                    span: span(),
                },
            ),
            block(
                2,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: span(),
                },
            ),
        ],
        return_ty: void_ty,
        error_ty: Some(str_ty),
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // fn0(fail: bool) -> i64: invokes fn1 via TryCall, returns ok value or fault.code.
    let caller = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(4200)),
        name: Some(interner.intern("probe")),
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: bool_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![
            local(0, bool_ty),
            local(1, i64_ty),
            local(2, fault_ty),
            local(3, str_ty),
        ],
        temps: vec![],
        blocks: vec![
            block(
                0,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        destination: Some(place(1)),
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![MirOperand::Place(place(0))],
                        ok_block: MirBlockId(1),
                        error_place: place(2),
                        error_block: MirBlockId(2),
                    },
                    span: span(),
                },
            ),
            block(
                1,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        destination: None,
                        callee: MirCallee::Function(MirFunctionId(2)),
                        args: vec![MirOperand::Constant(MirConstant::Bool(false))],
                        ok_block: MirBlockId(3),
                        error_place: place(3),
                        error_block: MirBlockId(4),
                    },
                    span: span(),
                },
            ),
            block(
                2,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(2)),
                        projections: vec![MirProjection::VariantField {
                            variant: coded_def,
                            field: f_code,
                        }],
                    }))),
                    span: span(),
                },
            ),
            block(
                3,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(1)))),
                    span: span(),
                },
            ),
            block(
                4,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        -1,
                    )))),
                    span: span(),
                },
            ),
        ],
        return_ty: i64_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let program = MirProgram {
        functions: vec![caller, fallible_enum, fallible_str],
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.enum_variants.insert(fault_def, vec![ok_def, coded_def]);
    ctx.variant_parents.insert(ok_def, fault_def);
    ctx.variant_parents.insert(coded_def, fault_def);
    ctx.variant_field_order.insert(ok_def, vec![]);
    ctx.variant_field_order.insert(coded_def, vec![f_code]);
    ctx.variant_fields.insert(ok_def, Default::default());
    ctx.variant_fields
        .insert(coded_def, [(f_code, i64_ty)].into_iter().collect());
    let validated = ValidatedMir::new(program, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("lower non-scalar error channels");
    let decoded = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode");
    let checked = validate(&decoded).expect("validate");

    // fn1 has `(params ptr i8 ptr) (rets i64 i8)` (leading arena + err_out for physical error).
    assert_eq!(
        decoded.functions[1].sig.params,
        vec![Ty::Ptr, Ty::I8, Ty::Ptr]
    );
    assert_eq!(decoded.functions[1].sig.rets, vec![Ty::I64, Ty::I8]);
    // fn2 has `(params ptr i8) (rets ptr i8)` (leading arena + handle error in register).
    assert_eq!(decoded.functions[2].sig.params, vec![Ty::Ptr, Ty::I8]);
    assert_eq!(decoded.functions[2].sig.rets, vec![Ty::Ptr, Ty::I8]);

    let mut host = ConsoleTrapHost {
        thread_arena: true,
        ..ConsoleTrapHost::default()
    };
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I8(0)],
            &mut host
        )
        .expect("ok run"),
        Outcome::Returned(vec![Scalar::I64(42)])
    );
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I8(1)],
            &mut host
        )
        .expect("err run"),
        Outcome::Returned(vec![Scalar::I64(77)])
    );
}

#[test]
fn format_string_text_ops_channel_and_wide_int_refusal() {
    use radix_abi::{
        SYMBOL_MAP_GET, SYMBOL_MAP_NEW, SYMBOL_SERMO_MATERIALIZE_VALOR, SYMBOL_SERMO_OPEN,
        SYMBOL_SERMO_SET_OPENER, SYMBOL_TEXT_CONCAT, SYMBOL_TEXT_EQ, SYMBOL_TEXT_I1,
        SYMBOL_TEXT_I64, SYMBOL_VALOR_GET_TEXT_OR, SYMBOL_VALOR_IS, SYMBOL_VALOR_TEXT,
    };
    use radix_mir::{
        MirAggregate, MirAggregateFields, MirAggregateKind, MirCollectionOp, MirConversion,
        MirConversionFlavor,
    };

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let val_ty = MirType::semantic(types.primitive(Primitive::Value));
    let u64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let map_ty =
        MirType::semantic(types.intern(Type::Map(str_ty.semantic_id(), val_ty.semantic_id())));
    let channel_def = DefId(4300);
    let channel_ty = MirType::semantic(types.intern(Type::Struct(channel_def)));

    let tmpl_sym = interner.intern("\"v=§ ok=§\\n\"");
    let route_sym = interner.intern("\"console:out\"");
    let nl_sym = interner.intern("\"\\n\"");
    let key_sym = interner.intern("\"kind\"");
    let empty_sym = interner.intern("\"\"");

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![
            local(0, str_ty),
            local(1, val_ty),
            local(2, bool_ty),
            local(3, channel_ty),
            local(4, map_ty),
            local(5, val_ty),
            local(6, str_ty),
        ],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![
                // FormatString("v=§ ok=§\n", [42, true])
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(place(0)),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::FormatString { template: tmpl_sym },
                            args: vec![
                                MirOperand::Constant(MirConstant::Int(42)),
                                MirOperand::Constant(MirConstant::Bool(true)),
                            ],
                            return_ty: str_ty,
                        },
                    },
                    span: span(),
                },
                // Text + Text into Value destination (as in `norma:console` `print`)
                assign(
                    place(1),
                    MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(place(0)),
                            rhs: MirOperand::Constant(MirConstant::String(nl_sym)),
                        },
                        ty: val_ty,
                        span: span(),
                    },
                ),
                // Text == Text
                assign(
                    place(2),
                    MirValue {
                        id: MirValueId(1),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Eq,
                            lhs: MirOperand::Place(place(0)),
                            rhs: MirOperand::Constant(MirConstant::String(nl_sym)),
                        },
                        ty: bool_ty,
                        span: span(),
                    },
                ),
                // ChannelOpen -> ChannelSetOpener -> Convert(Channel -> Void)
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(place(3)),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::ChannelOpen,
                            args: vec![MirOperand::Constant(MirConstant::String(route_sym))],
                            return_ty: channel_ty,
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::ChannelSetOpener,
                            args: vec![MirOperand::Place(place(3)), MirOperand::Place(place(1))],
                            return_ty: void_ty,
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                source_ty: channel_ty,
                                target_ty: void_ty,
                                flavor: MirConversionFlavor::Runtime,
                                params: vec![],
                                recovery: None,
                                recovery_block: None,
                                struct_defaults: vec![],
                                store: None,
                            }),
                            args: vec![MirOperand::Place(place(3))],
                            return_ty: void_ty,
                        },
                    },
                    span: span(),
                },
                // Empty Map + Index + Value IsNil + Value -> Text recovery
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: place(4),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Map,
                            ty: map_ty,
                            fields: MirAggregateFields::Keyed(vec![]),
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(place(5)),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::Index),
                            args: vec![
                                MirOperand::Place(place(4)),
                                MirOperand::Constant(MirConstant::String(key_sym)),
                            ],
                            return_ty: val_ty,
                        },
                    },
                    span: span(),
                },
                assign(
                    place(2),
                    MirValue {
                        id: MirValueId(2),
                        kind: MirValueKind::Unary {
                            op: MirUnOp::IsNil,
                            operand: MirOperand::Place(place(5)),
                        },
                        ty: bool_ty,
                        span: span(),
                    },
                ),
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(place(6)),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                source_ty: val_ty,
                                target_ty: str_ty,
                                flavor: MirConversionFlavor::Runtime,
                                params: vec![],
                                recovery: Some(MirOperand::Constant(MirConstant::String(
                                    empty_sym,
                                ))),
                                recovery_block: None,
                                struct_defaults: vec![],
                                store: None,
                            }),
                            args: vec![MirOperand::Place(place(5))],
                            return_ty: str_ty,
                        },
                    },
                    span: span(),
                },
            ],
            MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
        )],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![func],
        },
        ctx,
    )
    .expect("valid");
    let lir = lower_program(&validated).expect("lower format + channel + map");
    let decoded = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode");
    validate(&decoded).expect("validate");

    let import_names: Vec<&str> = decoded.imports.iter().map(|i| i.name.as_str()).collect();
    for expected in [
        SYMBOL_TEXT_I64,
        SYMBOL_TEXT_I1,
        SYMBOL_TEXT_CONCAT,
        SYMBOL_VALOR_TEXT,
        SYMBOL_TEXT_EQ,
        SYMBOL_SERMO_OPEN,
        SYMBOL_SERMO_SET_OPENER,
        SYMBOL_SERMO_MATERIALIZE_VALOR,
        SYMBOL_MAP_NEW,
        SYMBOL_MAP_GET,
        SYMBOL_VALOR_IS,
        SYMBOL_VALOR_GET_TEXT_OR,
    ] {
        assert!(
            import_names.contains(&expected),
            "missing expected import `{expected}` in {import_names:?}"
        );
    }

    // Unsigned 64-bit formatting refuses cleanly instead of mislowering to `text_i64`.
    let u64_tmpl = interner.intern("\"§\"");
    let bad_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: u64_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, u64_ty), local(1, str_ty)],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(place(1)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::FormatString { template: u64_tmpl },
                        args: vec![MirOperand::Place(place(0))],
                        return_ty: str_ty,
                    },
                },
                span: span(),
            }],
            MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
        )],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let mut bad_ctx = MirValidationContext::new(&types);
    bad_ctx.interner = MirInterner::Borrowed(&interner);
    let bad_mir = ValidatedMir::new(
        MirProgram {
            functions: vec![bad_fn],
        },
        bad_ctx,
    )
    .expect("valid");
    let lir = lower_program(&bad_mir).expect("u64 format now lowers via text_wide");
    assert!(
        lir.imports
            .iter()
            .any(|imp| imp.name == radix_abi::SYMBOL_TEXT_WIDE),
        "expected __faber_rt_v1_text_wide import"
    );

    // Dynamic `Value` holes must refuse cleanly instead of extracting text-or-empty.
    let val_fmt_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: val_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, val_ty), local(1, str_ty)],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(place(1)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::FormatString { template: u64_tmpl },
                        args: vec![MirOperand::Place(place(0))],
                        return_ty: str_ty,
                    },
                },
                span: span(),
            }],
            MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
        )],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let mut val_ctx = MirValidationContext::new(&types);
    val_ctx.interner = MirInterner::Borrowed(&interner);
    let val_mir = ValidatedMir::new(
        MirProgram {
            functions: vec![val_fmt_fn],
        },
        val_ctx,
    )
    .expect("valid");
    let val_lir = lower_program(&val_mir).expect("dynamic Value format now lowers");
    assert!(
        val_lir
            .imports
            .iter()
            .any(|imp| imp.name == radix_abi::SYMBOL_VALOR_DISPLAY),
        "expected valor_display import, got {:?}",
        val_lir.imports
    );

    // Non-empty `FormatValue` specs must refuse cleanly instead of ignoring the spec.
    let spec_sym = interner.intern(".2f");
    let f64_ty = MirType::semantic(types.primitive(Primitive::Float));
    let spec_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: f64_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, f64_ty), local(1, str_ty)],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(place(1)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::FormatValue { spec: spec_sym },
                        args: vec![MirOperand::Place(place(0))],
                        return_ty: str_ty,
                    },
                },
                span: span(),
            }],
            MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
        )],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let mut spec_ctx = MirValidationContext::new(&types);
    spec_ctx.interner = MirInterner::Borrowed(&interner);
    let spec_mir = ValidatedMir::new(
        MirProgram {
            functions: vec![spec_fn],
        },
        spec_ctx,
    )
    .expect("valid");
    let spec_lir = lower_program(&spec_mir).expect("non-empty FormatValue spec now lowers");
    assert!(
        spec_lir
            .imports
            .iter()
            .any(|imp| imp.name == radix_abi::SYMBOL_FORMAT_FLOAT_SPEC),
        "expected __faber_rt_v1_format_float_spec import"
    );
}

fn add_console(
    f: &mut MirFunction,
    types: &mut TypeTable,
    interner: &mut Interner,
    outputs: &[(u32, bool)],
    clif: bool,
) {
    use radix_mir::{MirConversion, MirConversionFlavor, MirSermoOp};
    let text = MirType::semantic(types.primitive(Primitive::String));
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let channel = MirType::semantic(types.intern(Type::Struct(DefId(4300))));
    let base = types.intern(Type::Struct(DefId(4301)));
    let view = MirType::semantic(types.intern(Type::Applied(
        base,
        vec![radix_types::AppliedArg::Type(text.semantic_id())],
    )));
    let template = interner.intern("§");
    let arg = |i| MirOperand::Place(place(i));
    let convert = |source_ty, target_ty, recovery| {
        MirIntrinsic::Convert(MirConversion {
            source_ty,
            target_ty,
            flavor: MirConversionFlavor::Runtime,
            recovery,
            params: vec![],
            recovery_block: None,
            struct_defaults: vec![],
            store: None,
        })
    };
    let block = f.blocks.last_mut().unwrap();
    let mut call = |intrinsic, args, destination: Option<u32>, return_ty| {
        block.statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: destination.map(place),
                call: MirRuntimeCall {
                    intrinsic,
                    args,
                    return_ty,
                },
            },
            span: span(),
        })
    };
    f.locals.extend([local(8, channel), local(9, text)]);
    if clif {
        f.locals.push(local(10, view));
    }
    for &(id, err) in outputs {
        let route = interner.intern(if err { "consolum:mone" } else { "consolum:dic" });
        call(
            MirIntrinsic::ChannelOpen,
            vec![MirOperand::Constant(MirConstant::String(route))],
            Some(8),
            channel,
        );
        if clif {
            call(
                MirIntrinsic::Channel(MirSermoOp::SendView),
                vec![arg(8)],
                Some(10),
                view,
            );
        }
        // ASCII and unsigned 64-bit holes are not supported by the LIR formatter.
        // Recover ASCII as text via Value and convert the small unsigned sample to i64.
        let ty = f.locals[id as usize].ty;
        let input = if !clif && ty.semantic_id() == types.primitive(Primitive::Ascii) {
            let value = MirType::semantic(types.primitive(Primitive::Value));
            f.locals.push(local(11, value));
            call(convert(ty, value, None), vec![arg(id)], Some(11), value);
            call(
                convert(value, text, Some(arg(0))),
                vec![arg(11)],
                Some(9),
                text,
            );
            arg(9)
        } else if !clif && id == 5 {
            let signed = f.locals[4].ty;
            f.locals.push(local(12, signed));
            call(convert(ty, signed, None), vec![arg(id)], Some(12), signed);
            arg(12)
        } else {
            arg(id)
        };
        call(
            MirIntrinsic::FormatString { template },
            vec![input],
            Some(9),
            text,
        );
        if clif {
            call(
                MirIntrinsic::Channel(MirSermoOp::Send),
                vec![arg(10), arg(9)],
                None,
                void,
            );
        } else {
            call(
                MirIntrinsic::ChannelSetOpener,
                vec![arg(8), arg(9)],
                None,
                void,
            );
            call(convert(channel, void, None), vec![arg(8)], None, void);
        }
    }
}

#[test]
fn disambiguates_duplicate_module_local_names_and_suffix_collisions() {
    use std::collections::HashSet;

    let types = TypeTable::new();
    let mut interner = Interner::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));

    let helper_sym = interner.intern("helper");
    let colliding_sym = interner.intern("helper_f1");
    let main_sym = interner.intern("main");

    let mk_const_fn = |id: u32,
                       source: Option<DefId>,
                       name: Option<radix_lexer::Symbol>,
                       val: i64| MirFunction {
        id: MirFunctionId(id),
        source,
        name,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(val)))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let synthetic_main = MirFunction {
        id: MirFunctionId(5),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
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
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mir = ValidatedMir::new(
        MirProgram {
            functions: vec![
                mk_const_fn(1, Some(DefId(101)), Some(helper_sym), 10),
                mk_const_fn(2, Some(DefId(102)), Some(helper_sym), 20),
                mk_const_fn(3, Some(DefId(103)), Some(colliding_sym), 30),
                mk_const_fn(4, Some(DefId(104)), Some(main_sym), 40),
                synthetic_main,
            ],
        },
        ctx,
    )
    .expect("valid multi-module MIR");

    let program = lower_program(&mir).expect("lower with duplicate module-local names");
    radix_lir::validate(&program).expect("validated LIR");

    let fn_names: Vec<&str> = program.functions.iter().map(|f| f.name.as_str()).collect();
    let unique_fns: HashSet<&str> = fn_names.iter().copied().collect();
    assert_eq!(
        unique_fns.len(),
        fn_names.len(),
        "every lowered LIR function must have a unique name: {fn_names:?}"
    );

    let entry_names: Vec<&str> = program.entries.iter().map(|e| e.name.as_str()).collect();
    let unique_entries: HashSet<&str> = entry_names.iter().copied().collect();
    assert_eq!(
        unique_entries.len(),
        entry_names.len(),
        "every LIR entry must have a unique name: {entry_names:?}"
    );

    assert!(fn_names.contains(&"helper_f1"), "{fn_names:?}");
    assert!(fn_names.contains(&"helper_f1_0"), "{fn_names:?}");
    assert!(fn_names.contains(&"helper_f2"), "{fn_names:?}");
    assert!(fn_names.contains(&"main"), "{fn_names:?}");
    assert!(fn_names.contains(&"main_f4"), "{fn_names:?}");

    let main_entry = program
        .entries
        .iter()
        .find(|e| e.kind == radix_lir::EntryKind::Main)
        .expect("synthetic main entry");
    assert_eq!(main_entry.name, "main");
}

#[test]
fn assert_preserves_custom_message_and_default_text() {
    let types = TypeTable::new();
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let mut interner = Interner::new();
    let custom_msg = interner.intern("custom assert failure");

    let mut mk_assert_fn = |id: u32, args: Vec<MirOperand>| MirFunction {
        id: MirFunctionId(id),
        source: Some(DefId(700 + id)),
        name: Some(interner.intern(&format!("assert_fn_{id}"))),
        params: vec![],
        return_ty: void,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            span: span(),
            statements: vec![MirStatement {
                span: span(),
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Assert,
                        args,
                        return_ty: void,
                    },
                },
            }],
            terminator: MirTerminator {
                span: span(),
                kind: MirTerminatorKind::Return(None),
            },
        }],
    };

    let program = MirProgram {
        functions: vec![
            mk_assert_fn(0, vec![MirOperand::Constant(MirConstant::Bool(false))]),
            mk_assert_fn(
                1,
                vec![
                    MirOperand::Constant(MirConstant::Bool(false)),
                    MirOperand::Constant(MirConstant::String(custom_msg)),
                ],
            ),
        ],
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mir = ValidatedMir::new(program, ctx).expect("valid assert MIR");
    let lir = lower_program_with_config(&mir, LowerConfig::canonical()).expect("lower assert");
    let checked = validate(&lir).expect("validate assert LIR");

    assert!(lir.imports.iter().any(|imp| imp.name == SYMBOL_TRAP));

    for (fn_idx, expected_msg) in [(0u32, "assertion failed"), (1u32, "custom assert failure")] {
        let mut host = ConsoleTrapHost {
            thread_arena: true,
            ..ConsoleTrapHost::default()
        };
        let outcome = run(&checked, FuncId(fn_idx), &[Scalar::Ptr(0)], &mut host).expect("oracle");
        assert!(matches!(outcome, Outcome::Trapped { .. }), "{outcome:?}");
        assert_eq!(host.traps, vec![(expected_msg.to_owned(), TRAP_KIND_ABORT)]);
    }
}

#[test]
fn entry_prologue_emits_display_tokens_and_cli_help() {
    let types = TypeTable::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let interner = Interner::new();
    let main_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        return_ty: int,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            span: span(),
            statements: vec![],
            terminator: MirTerminator {
                span: span(),
                kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(42)))),
            },
        }],
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.display_tokens.assign(
        MirFunctionId(0),
        &radix_runtime_contract::display_tokens::DisplayTokens::latin(),
    );
    let mir = ValidatedMir::new(
        MirProgram {
            functions: vec![main_fn],
        },
        ctx,
    )
    .expect("valid MIR");
    let lir = crate::lower_program_with_options(
        &mir,
        crate::LowerOptions {
            config: LowerConfig::canonical(),
            cli_help: Some("Usage: demo [OPTIONS]"),
            prune_unreachable: true,
        },
    )
    .expect("lower with entry prologue");
    validate(&lir).expect("validated prologue LIR");

    let import_names: Vec<&str> = lir.imports.iter().map(|imp| imp.name.as_str()).collect();
    assert!(
        import_names.contains(&radix_abi::SYMBOL_SET_DISPLAY_TOKENS),
        "{import_names:?}"
    );
    assert!(
        import_names.contains(&radix_abi::SYMBOL_CLI_HELP),
        "{import_names:?}"
    );
    assert!(
        lir.data
            .iter()
            .any(|obj| obj.bytes == b"Usage: demo [OPTIONS]"),
        "expected raw cli_help data object"
    );
    assert!(
        lir.data.iter().any(|obj| obj.bytes == b"verum"),
        "expected Latin true display token data object"
    );
}

#[test]
fn prune_unreachable_drops_dead_helpers_from_main() {
    let types = TypeTable::new();
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let mut interner = Interner::new();
    let dead_sym = interner.intern("dead_kernel");

    let main_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        return_ty: void,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            span: span(),
            statements: vec![],
            terminator: MirTerminator {
                span: span(),
                kind: MirTerminatorKind::Return(None),
            },
        }],
    };
    let dead_shader = MirFunction {
        id: MirFunctionId(1),
        source: Some(DefId(888)),
        name: Some(dead_sym),
        params: vec![],
        return_ty: void,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(radix_mir::MirKernelShaderStage::Compute),
        span: span(),
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            span: span(),
            statements: vec![],
            terminator: MirTerminator {
                span: span(),
                kind: MirTerminatorKind::Return(None),
            },
        }],
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mir = ValidatedMir::new(
        MirProgram {
            functions: vec![main_fn, dead_shader],
        },
        ctx,
    )
    .expect("valid MIR");

    let unpruned = crate::lower_program_with_options(
        &mir,
        crate::LowerOptions {
            config: LowerConfig::canonical(),
            cli_help: None,
            prune_unreachable: false,
        },
    )
    .expect_err("unpruned lowering must still refuse shader-stage-function");
    assert!(
        matches!(
            unpruned,
            crate::LowerError::Unsupported {
                feature: "shader-stage-function",
                ..
            }
        ),
        "{unpruned:?}"
    );

    let pruned = crate::lower_program_with_options(
        &mir,
        crate::LowerOptions {
            config: LowerConfig::canonical(),
            cli_help: None,
            prune_unreachable: true,
        },
    )
    .expect("pruned lowering must drop unreachable dead_kernel");
    validate(&pruned).expect("validated pruned LIR");
    assert_eq!(pruned.functions.len(), 1);
    assert_eq!(pruned.functions[0].name, "main");
}

#[test]
fn display_format_core_lowers_and_validates_all_types() {
    use radix_abi::{
        SYMBOL_CONVERSION_FAULT_TEXT, SYMBOL_FORMAT_DEC_SPEC, SYMBOL_FORMAT_INF_SPEC,
        SYMBOL_SERMO_TEXT, SYMBOL_TEXT_BITS, SYMBOL_TEXT_DEBUG, SYMBOL_TEXT_F32, SYMBOL_TEXT_NONE,
        SYMBOL_TEXT_TUPLE_PREFIX, SYMBOL_VALOR_DISPLAY,
    };
    use radix_mir::{
        MirAggregate, MirAggregateFields, MirAggregateKind, MirConstant, MirNamedOperand,
        MirOperand,
    };
    use radix_types::{BitsWidth, IndexExpr};

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f_a = interner.intern("a");
    let f_b = interner.intern("b");
    let f_from = interner.intern("from");
    let f_to = interner.intern("to");
    let spec_dec = interner.intern(".2");
    let spec_inf = interner.intern("04d");
    let empty_spec = interner.intern("");
    let str_hi = interner.intern("hi");

    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let none_ty = MirType::semantic(types.primitive(Primitive::None));
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let f32_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32)));
    let b8_ty = MirType::semantic(types.intern(Type::Bits(BitsWidth::B8)));
    let val_ty = MirType::semantic(types.primitive(Primitive::Value));
    let dec_ty = MirType::semantic(types.primitive(Primitive::Decimal));
    let inf_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::Inf)));
    let opt_str_ty = MirType::semantic(types.intern(Type::Option(str_ty.semantic_id())));
    let list_str_ty = MirType::semantic(types.intern(Type::Array(str_ty.semantic_id())));
    let cap3 = types.intern_index(IndexExpr::Literal(3));
    let bounded_str_ty = MirType::semantic(types.intern(Type::BoundedArray {
        element: str_ty.semantic_id(),
        capacity: cap3,
    }));
    let tuple_ty = MirType::semantic(types.intern(Type::Tuple(vec![
        i64_ty.semantic_id(),
        str_ty.semantic_id(),
    ])));
    let rec_ty = MirType::semantic(
        types.intern(Type::Record(
            [(f_a, i64_ty.semantic_id()), (f_b, str_ty.semantic_id())]
                .into_iter()
                .collect(),
        )),
    );
    let struct_def = DefId(9100);
    let struct_ty = MirType::semantic(types.intern(Type::Struct(struct_def)));
    let enum_def = DefId(9101);
    let var_empty = DefId(9102);
    let var_conv = DefId(9103);
    let var_arith = DefId(9104);
    let enum_ty = MirType::semantic(types.intern(Type::Enum(enum_def)));
    let union_ty = MirType::semantic(types.intern(Type::Union(vec![
        i64_ty.semantic_id(),
        str_ty.semantic_id(),
    ])));
    let chan_def = DefId(9105);
    let chan_ty = MirType::semantic(types.intern(Type::Struct(chan_def)));
    let map_b8_ty =
        MirType::semantic(types.intern(Type::Map(b8_ty.semantic_id(), f32_ty.semantic_id())));
    let set_b8_ty = MirType::semantic(types.intern(Type::Set(b8_ty.semantic_id())));
    let fn_ty = MirType::semantic(types.intern(Type::Func(radix_types::FuncSig {
        type_params: vec![],
        params: vec![],
        ret: void_ty.semantic_id(),
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    })));

    let fmt_val = |dst: u32, spec: radix_lexer::Symbol, arg: MirOperand| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(place(dst)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::FormatValue { spec },
                args: vec![arg],
                return_ty: str_ty,
            },
        },
        span: span(),
    };

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: b8_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: f32_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: none_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(3),
                name: None,
                ty: opt_str_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(4),
                name: None,
                ty: list_str_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(5),
                name: None,
                ty: bounded_str_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(6),
                name: None,
                ty: tuple_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(7),
                name: None,
                ty: struct_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(8),
                name: None,
                ty: rec_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(9),
                name: None,
                ty: enum_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(10),
                name: None,
                ty: union_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(11),
                name: None,
                ty: val_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(12),
                name: None,
                ty: chan_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(13),
                name: None,
                ty: map_b8_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(14),
                name: None,
                ty: set_b8_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(15),
                name: None,
                ty: dec_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(16),
                name: None,
                ty: inf_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(17),
                name: None,
                ty: fn_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
        ],
        locals: vec![
            local(0, b8_ty),
            local(1, f32_ty),
            local(2, none_ty),
            local(3, opt_str_ty),
            local(4, list_str_ty),
            local(5, bounded_str_ty),
            local(6, tuple_ty),
            local(7, struct_ty),
            local(8, rec_ty),
            local(9, enum_ty),
            local(10, union_ty),
            local(11, val_ty),
            local(12, chan_ty),
            local(13, map_b8_ty),
            local(14, set_b8_ty),
            local(15, dec_ty),
            local(16, inf_ty),
            local(17, fn_ty),
            local(18, str_ty),
            local(19, enum_ty),
        ],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![
                fmt_val(18, empty_spec, MirOperand::Place(place(0))),
                fmt_val(18, empty_spec, MirOperand::Place(place(1))),
                fmt_val(18, empty_spec, MirOperand::Place(place(2))),
                fmt_val(18, empty_spec, MirOperand::Place(place(3))),
                fmt_val(18, empty_spec, MirOperand::Place(place(4))),
                fmt_val(18, empty_spec, MirOperand::Place(place(5))),
                fmt_val(18, empty_spec, MirOperand::Place(place(6))),
                fmt_val(18, empty_spec, MirOperand::Place(place(7))),
                fmt_val(18, empty_spec, MirOperand::Place(place(8))),
                fmt_val(18, empty_spec, MirOperand::Place(place(9))),
                fmt_val(18, empty_spec, MirOperand::Place(place(10))),
                fmt_val(18, empty_spec, MirOperand::Place(place(11))),
                fmt_val(18, empty_spec, MirOperand::Place(place(12))),
                fmt_val(18, empty_spec, MirOperand::Place(place(13))),
                fmt_val(18, empty_spec, MirOperand::Place(place(14))),
                fmt_val(18, spec_dec, MirOperand::Place(place(15))),
                fmt_val(18, spec_inf, MirOperand::Place(place(16))),
                fmt_val(18, empty_spec, MirOperand::Place(place(17))),
                // Construct a built-in ConversioFault.Failed enum variant and format it.
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: place(19),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::EnumVariant(var_conv),
                            ty: enum_ty,
                            fields: MirAggregateFields::Named(vec![
                                MirNamedOperand {
                                    name: f_from,
                                    value: MirOperand::Constant(MirConstant::String(str_hi)),
                                },
                                MirNamedOperand {
                                    name: f_to,
                                    value: MirOperand::Constant(MirConstant::String(str_hi)),
                                },
                            ]),
                        },
                    },
                    span: span(),
                },
                fmt_val(18, empty_spec, MirOperand::Place(place(19))),
            ],
            MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
        )],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.struct_field_order.insert(struct_def, vec![f_a, f_b]);
    ctx.struct_fields.insert(
        struct_def,
        [(f_a, i64_ty), (f_b, str_ty)].into_iter().collect(),
    );
    ctx.display_names.insert(struct_def, "Punctum".to_owned());
    ctx.enum_variants
        .insert(enum_def, vec![var_empty, var_conv, var_arith]);
    ctx.variant_parents.insert(var_empty, enum_def);
    ctx.variant_parents.insert(var_conv, enum_def);
    ctx.variant_parents.insert(var_arith, enum_def);
    ctx.variant_fields.insert(var_empty, Default::default());
    ctx.variant_field_order.insert(var_empty, vec![]);
    ctx.variant_fields.insert(
        var_conv,
        [(f_from, str_ty), (f_to, str_ty)].into_iter().collect(),
    );
    ctx.variant_field_order.insert(var_conv, vec![f_from, f_to]);
    ctx.variant_fields.insert(var_arith, Default::default());
    ctx.variant_field_order.insert(var_arith, vec![]);
    ctx.display_names.insert(enum_def, "Fault".to_owned());
    ctx.display_names
        .insert(var_empty, "Fault.Empty".to_owned());
    ctx.display_names
        .insert(var_conv, "ConversioFault.Failed".to_owned());
    ctx.display_names
        .insert(var_arith, "ArithmeticaFault.DivideByZero".to_owned());
    ctx.opaque_structs.insert(chan_def);

    let mir = ValidatedMir::new(
        MirProgram {
            functions: vec![func],
        },
        ctx,
    )
    .expect("valid MIR");
    let lir = lower_program(&mir).expect("lower all display format types");
    let decoded = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode LIR");
    validate(&decoded).expect("validate LIR");

    let imports: Vec<&str> = decoded.imports.iter().map(|i| i.name.as_str()).collect();
    for expected in [
        SYMBOL_TEXT_BITS,
        SYMBOL_TEXT_F32,
        SYMBOL_TEXT_NONE,
        SYMBOL_TEXT_TUPLE_PREFIX,
        SYMBOL_TEXT_DEBUG,
        SYMBOL_VALOR_DISPLAY,
        SYMBOL_SERMO_TEXT,
        SYMBOL_FORMAT_DEC_SPEC,
        SYMBOL_FORMAT_INF_SPEC,
        SYMBOL_CONVERSION_FAULT_TEXT,
    ] {
        assert!(
            imports.contains(&expected),
            "missing expected import `{expected}` in {imports:?}"
        );
    }
    assert!(
        decoded.data.iter().any(|d| d.bytes.ends_with(b"<closure>")),
        "expected <closure> static text"
    );
    assert!(
        decoded
            .data
            .iter()
            .any(|d| std::str::from_utf8(&d.bytes).is_ok_and(|s| s.contains("[ERR032]"))),
        "expected built-in ArithmeticaFault.DivideByZero coded sentence"
    );
}

#[test]
fn display_format_bits_and_panic_bits_oracle_parity() {
    use radix_abi::{SYMBOL_TEXT_BITS, SYMBOL_TEXT_F32, SYMBOL_TEXT_NONE, SYMBOL_TRAP};
    use radix_types::BitsWidth;

    struct DisplayOracleHost {
        traps: Vec<String>,
    }

    impl RuntimeHost for DisplayOracleHost {
        fn call_import(
            &mut self,
            import: &Import,
            args: &[Scalar],
            mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            let args = &args[1..]; // skip arena
            let text = match import.name.as_str() {
                SYMBOL_TEXT_BITS => {
                    let (Scalar::I64(pat), Scalar::I32(w)) = (args[0], args[1]) else {
                        panic!("bad text_bits args: {args:?}");
                    };
                    let digits = ((w + 3) / 4) as usize;
                    format!("0x{:0digits$x}", u64::from_ne_bytes(pat.to_ne_bytes()))
                }
                SYMBOL_TEXT_F32 => {
                    let Scalar::F32(v) = args[0] else {
                        panic!("bad text_f32 args: {args:?}");
                    };
                    format!("{v}")
                }
                SYMBOL_TEXT_NONE => "none".to_owned(),
                SYMBOL_TRAP => {
                    let Scalar::Ptr(p) = args[0] else {
                        panic!("bad trap args: {args:?}");
                    };
                    self.traps
                        .push(ConsoleTrapHost::read_len_prefixed_utf8(mem, p));
                    return Ok(None);
                }
                other => panic!("unexpected import {other}"),
            };
            let ptr = mem.alloc_bytes(8 + text.len(), 8);
            mem.write(ptr, &(text.len() as i64).to_le_bytes()).unwrap();
            mem.write(ptr + 8, text.as_bytes()).unwrap();
            Ok(Some(Scalar::Ptr(ptr)))
        }
    }

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let empty_spec = interner.intern("");
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let never_ty = MirType::semantic(types.primitive(Primitive::Never));
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let b8_ty = MirType::semantic(types.intern(Type::Bits(BitsWidth::B8)));
    let f32_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32)));
    let none_ty = MirType::semantic(types.primitive(Primitive::None));

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: b8_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: f32_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: none_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
        ],
        locals: vec![
            local(0, b8_ty),
            local(1, f32_ty),
            local(2, none_ty),
            local(3, str_ty),
            local(4, str_ty),
            local(5, str_ty),
        ],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(place(3)),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::FormatValue { spec: empty_spec },
                            args: vec![MirOperand::Place(place(0))],
                            return_ty: str_ty,
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(place(4)),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::FormatValue { spec: empty_spec },
                            args: vec![MirOperand::Place(place(1))],
                            return_ty: str_ty,
                        },
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(place(5)),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::FormatValue { spec: empty_spec },
                            args: vec![MirOperand::Place(place(2))],
                            return_ty: str_ty,
                        },
                    },
                    span: span(),
                },
                // Report formatted bits[8] via Panic(string) so oracle captures exact hex output.
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Panic,
                            args: vec![MirOperand::Place(place(3))],
                            return_ty: never_ty,
                        },
                    },
                    span: span(),
                },
            ],
            MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
        )],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mir = ValidatedMir::new(
        MirProgram {
            functions: vec![func],
        },
        ctx,
    )
    .expect("valid MIR");
    let lir = lower_program(&mir).expect("lower bits/f32/none/panic");
    let checked = validate(&lir).expect("validate LIR");

    let mut host = DisplayOracleHost { traps: vec![] };
    let out = run(
        &checked,
        FuncId(0),
        &[Scalar::Ptr(0), Scalar::I8(0x0f), Scalar::F32(0.1_f32)],
        &mut host,
    )
    .expect("oracle run");
    assert!(matches!(
        out,
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            ..
        }
    ));
    assert_eq!(host.traps, vec!["0x0f".to_owned()]);
}

#[test]
fn dynamic_non_native_map_sorts_keys_while_ledger_preserves_order() {
    use radix_abi::{
        SYMBOL_ARRAY_GET, SYMBOL_ARRAY_LENGTH, SYMBOL_ARRAY_NEW, SYMBOL_ARRAY_PUSH,
        SYMBOL_ARRAY_SORT_BY_KEYS, SYMBOL_MAP_KEYS, SYMBOL_MAP_VALUES, SYMBOL_TEXT_CONCAT,
        SYMBOL_TRAP, SYMBOL_VALOR_DISPLAY,
    };

    struct SortHost {
        arrays: Vec<Vec<u64>>,
        traps: Vec<String>,
    }

    impl SortHost {
        fn read_str(mem: &OracleMemory, ptr: u64) -> String {
            ConsoleTrapHost::read_len_prefixed_utf8(mem, ptr)
        }

        fn alloc_str(mem: &mut OracleMemory, s: &str) -> u64 {
            let ptr = mem.alloc_bytes(8 + s.len(), 8);
            mem.write(ptr, &(s.len() as i64).to_le_bytes()).unwrap();
            mem.write(ptr + 8, s.as_bytes()).unwrap();
            ptr
        }
    }

    impl RuntimeHost for SortHost {
        fn call_import(
            &mut self,
            import: &Import,
            args: &[Scalar],
            mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            let args = &args[1..]; // skip arena
            match import.name.as_str() {
                SYMBOL_MAP_KEYS => {
                    let kz = Self::alloc_str(mem, "z");
                    let ka = Self::alloc_str(mem, "a");
                    let kb = Self::alloc_str(mem, "b");
                    let id = self.arrays.len() as u64 + 1;
                    self.arrays.push(vec![kz, ka, kb]);
                    Ok(Some(Scalar::Ptr(id)))
                }
                SYMBOL_MAP_VALUES => {
                    let vz = Self::alloc_str(mem, "3");
                    let va = Self::alloc_str(mem, "1");
                    let vb = Self::alloc_str(mem, "2");
                    let lz = self.arrays.len() as u64 + 1;
                    self.arrays.push(vec![vz]);
                    let la = self.arrays.len() as u64 + 1;
                    self.arrays.push(vec![va]);
                    let lb = self.arrays.len() as u64 + 1;
                    self.arrays.push(vec![vb]);
                    let id = self.arrays.len() as u64 + 1;
                    self.arrays.push(vec![lz, la, lb]);
                    Ok(Some(Scalar::Ptr(id)))
                }
                SYMBOL_ARRAY_NEW => {
                    let id = self.arrays.len() as u64 + 1;
                    self.arrays.push(Vec::new());
                    Ok(Some(Scalar::Ptr(id)))
                }
                SYMBOL_ARRAY_PUSH => {
                    let (Scalar::Ptr(id), Scalar::I64(val)) = (args[0], args[1]) else {
                        panic!("bad array_push args: {args:?}");
                    };
                    self.arrays[id as usize - 1].push(val.cast_unsigned());
                    Ok(Some(Scalar::Ptr(id)))
                }
                SYMBOL_ARRAY_LENGTH => {
                    let Scalar::Ptr(id) = args[0] else {
                        panic!("bad array_length args: {args:?}");
                    };
                    Ok(Some(Scalar::I64(self.arrays[id as usize - 1].len() as i64)))
                }
                SYMBOL_ARRAY_GET => {
                    let (Scalar::Ptr(id), Scalar::I64(idx)) = (args[0], args[1]) else {
                        panic!("bad array_get args: {args:?}");
                    };
                    let val = self.arrays[id as usize - 1][idx as usize];
                    Ok(Some(Scalar::I64(val.cast_signed())))
                }
                SYMBOL_ARRAY_SORT_BY_KEYS => {
                    let (Scalar::Ptr(items_id), Scalar::Ptr(keys_id)) = (args[0], args[1]) else {
                        panic!("bad array_sort_by_keys args: {args:?}");
                    };
                    let items = self.arrays[items_id as usize - 1].clone();
                    let sort_keys: Vec<String> = self.arrays[keys_id as usize - 1]
                        .iter()
                        .map(|&p| Self::read_str(mem, p))
                        .collect();
                    let mut order: Vec<usize> = (0..items.len()).collect();
                    order.sort_by(|&a, &b| sort_keys[a].as_bytes().cmp(sort_keys[b].as_bytes()));
                    let sorted: Vec<u64> = order.into_iter().map(|i| items[i]).collect();
                    let id = self.arrays.len() as u64 + 1;
                    self.arrays.push(sorted);
                    Ok(Some(Scalar::Ptr(id)))
                }
                SYMBOL_TEXT_CONCAT => {
                    let (Scalar::Ptr(a), Scalar::Ptr(b)) = (args[0], args[1]) else {
                        panic!("bad text_concat args: {args:?}");
                    };
                    let out = format!("{}{}", Self::read_str(mem, a), Self::read_str(mem, b));
                    Ok(Some(Scalar::Ptr(Self::alloc_str(mem, &out))))
                }
                SYMBOL_VALOR_DISPLAY => {
                    let Scalar::Ptr(p) = args[0] else {
                        panic!("bad valor_display args: {args:?}");
                    };
                    Ok(Some(Scalar::Ptr(p)))
                }
                SYMBOL_TRAP => {
                    let Scalar::Ptr(p) = args[0] else {
                        panic!("bad trap args: {args:?}");
                    };
                    self.traps.push(Self::read_str(mem, p));
                    Ok(None)
                }
                other => panic!("unexpected import {other}"),
            }
        }
    }

    let build_and_run = |is_ledger: bool| -> (bool, Vec<String>) {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let empty_spec = interner.intern("");
        let void_ty = MirType::semantic(types.primitive(Primitive::Void));
        let never_ty = MirType::semantic(types.primitive(Primitive::Never));
        let str_ty = MirType::semantic(types.primitive(Primitive::String));
        let val_ty = MirType::semantic(types.primitive(Primitive::Value));
        let list_val_ty = MirType::semantic(types.intern(Type::Array(val_ty.semantic_id())));
        let container_ty = MirType::semantic(types.intern(if is_ledger {
            Type::Ledger(str_ty.semantic_id(), list_val_ty.semantic_id())
        } else {
            Type::Map(str_ty.semantic_id(), list_val_ty.semantic_id())
        }));

        let func = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: container_ty,
                mode: MirParamMode::Owned,
                span: span(),
            }],
            locals: vec![local(0, container_ty), local(1, str_ty)],
            temps: vec![],
            blocks: vec![block(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(place(1)),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::FormatValue { spec: empty_spec },
                                args: vec![MirOperand::Place(place(0))],
                                return_ty: str_ty,
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Panic,
                                args: vec![MirOperand::Place(place(1))],
                                return_ty: never_ty,
                            },
                        },
                        span: span(),
                    },
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: span(),
                },
            )],
            return_ty: void_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        };

        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let mir = ValidatedMir::new(
            MirProgram {
                functions: vec![func],
            },
            ctx,
        )
        .expect("valid MIR");
        let lir = lower_program(&mir).expect("lower dynamic container format");
        let checked = validate(&lir).expect("validate LIR");
        let has_sort = lir
            .imports
            .iter()
            .any(|i| i.name == SYMBOL_ARRAY_SORT_BY_KEYS);

        let mut host = SortHost {
            arrays: vec![],
            traps: vec![],
        };
        let out = run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::Ptr(1)],
            &mut host,
        )
        .expect("oracle run");
        assert!(matches!(
            out,
            Outcome::Trapped {
                kind: TrapKind::ProgramLogic,
                ..
            }
        ));
        (has_sort, host.traps)
    };

    let (map_sorts, map_out) = build_and_run(false);
    let (ledger_sorts, ledger_out) = build_and_run(true);
    assert!(
        map_sorts,
        "dynamic non-native Map must sort entries via array_sort_by_keys"
    );
    assert_eq!(
        map_out,
        vec![r#"{"a": [1], "b": [2], "z": [3]}"#.to_owned()]
    );
    assert!(
        !ledger_sorts,
        "Ledger must preserve insertion order and never call array_sort_by_keys"
    );
    assert_eq!(
        ledger_out,
        vec![r#"{"z": [3], "a": [1], "b": [2]}"#.to_owned()]
    );
}

#[test]
fn local_ad_route_keeps_handler_reachable_and_dispatches_reply_and_error() {
    use radix_abi::{
        SYMBOL_ARRAY_DUPLICATE, SYMBOL_SERMO_FAILED, SYMBOL_SERMO_FAULT_MESSAGE,
        SYMBOL_SERMO_OPEN_HANDLER, SYMBOL_SERMO_SET_HANDLER_ERROR, SYMBOL_SERMO_SET_HANDLER_REPLY,
        SYMBOL_VALOR_I64,
    };

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let channel_ty = MirType::semantic(types.intern(Type::Struct(DefId(910))));
    let list_int_ty = MirType::semantic(types.intern(Type::Array(int_ty.semantic_id())));

    let route_ok = interner.intern("m:echo");
    let route_err = interner.intern("m:fail");
    let route_zero = interner.intern("m:ping");
    let route_list = interner.intern("m:list");
    let main_sym = interner.intern("main");
    let err_msg = interner.intern("bad");

    let mk_conv = |src: MirType, dst: MirType| {
        MirIntrinsic::Convert(radix_mir::MirConversion {
            source_ty: src,
            target_ty: dst,
            flavor: radix_mir::MirConversionFlavor::Runtime,
            recovery: None,
            recovery_block: None,
            params: vec![],
            struct_defaults: vec![],
            store: None,
        })
    };
    let stmt = |kind| MirStatement { kind, span: span() };

    // fn 0: zero-arg handler returning 7
    let h_zero = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(100)),
        name: Some(interner.intern("ping")),
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(7)))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // fn 1: 1-arg handler returning opener
    let h_ok = MirFunction {
        id: MirFunctionId(1),
        source: Some(DefId(101)),
        name: Some(interner.intern("echo")),
        params: vec![radix_mir::MirParam {
            local: MirLocalId(0),
            ty: int_ty,
            mode: MirParamMode::Owned,
            name: None,
            span: span(),
        }],
        locals: vec![local(0, int_ty)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(0)))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // fn 2: failable handler throwing text
    let h_err = MirFunction {
        id: MirFunctionId(2),
        source: Some(DefId(102)),
        name: Some(interner.intern("fail")),
        params: vec![radix_mir::MirParam {
            local: MirLocalId(0),
            ty: int_ty,
            mode: MirParamMode::Owned,
            name: None,
            span: span(),
        }],
        locals: vec![local(0, int_ty)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::String(
                    err_msg,
                ))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int_ty,
        error_ty: Some(text_ty),
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // fn 3: 1-arg list handler (verifies opener deep copy via array_duplicate)
    let h_list = MirFunction {
        id: MirFunctionId(3),
        source: Some(DefId(103)),
        name: Some(interner.intern("list_len")),
        params: vec![radix_mir::MirParam {
            local: MirLocalId(0),
            ty: list_int_ty,
            mode: MirParamMode::Owned,
            name: None,
            span: span(),
        }],
        locals: vec![local(0, list_int_ty)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(1)))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // fn 4: main opening all 4 routes, copying channel handle via Assign before SetOpener,
    // and materializing text.
    let main_fn = MirFunction {
        id: MirFunctionId(4),
        source: None,
        name: Some(main_sym),
        params: vec![],
        locals: vec![
            local(0, channel_ty),
            local(1, channel_ty),
            local(2, channel_ty),
            local(3, channel_ty),
            local(4, list_int_ty),
            local(5, text_ty),
            local(6, channel_ty),
        ],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(place(0)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ChannelOpen,
                        args: vec![MirOperand::Constant(MirConstant::String(route_zero))],
                        return_ty: channel_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(place(1)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ChannelOpen,
                        args: vec![MirOperand::Constant(MirConstant::String(route_ok))],
                        return_ty: channel_ty,
                    },
                }),
                stmt(MirStatementKind::Assign {
                    place: place(6),
                    value: MirValue {
                        id: MirValueId(0),
                        ty: channel_ty,
                        kind: MirValueKind::Operand(MirOperand::Place(place(1))),
                        span: span(),
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ChannelSetOpener,
                        args: vec![
                            MirOperand::Place(place(6)),
                            MirOperand::Constant(MirConstant::Int(42)),
                        ],
                        return_ty: void_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(place(2)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ChannelOpen,
                        args: vec![MirOperand::Constant(MirConstant::String(route_err))],
                        return_ty: channel_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ChannelSetOpener,
                        args: vec![
                            MirOperand::Place(place(2)),
                            MirOperand::Constant(MirConstant::Int(4)),
                        ],
                        return_ty: void_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(place(3)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ChannelOpen,
                        args: vec![MirOperand::Constant(MirConstant::String(route_list))],
                        return_ty: channel_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ChannelSetOpener,
                        args: vec![MirOperand::Place(place(3)), MirOperand::Place(place(4))],
                        return_ty: void_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(place(5)),
                    call: MirRuntimeCall {
                        intrinsic: mk_conv(channel_ty, text_ty),
                        args: vec![MirOperand::Place(place(2))],
                        return_ty: text_ty,
                    },
                }),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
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
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.ad_routes.insert("m:ping".to_owned(), DefId(100));
    ctx.ad_routes.insert("m:echo".to_owned(), DefId(101));
    ctx.ad_routes.insert("m:fail".to_owned(), DefId(102));
    ctx.ad_routes.insert("m:list".to_owned(), DefId(103));
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![h_zero, h_ok, h_err, h_list, main_fn],
        },
        ctx,
    )
    .expect("valid MIR");
    let lir = lower_program_with_options(
        &validated,
        LowerOptions {
            config: LowerConfig { thread_arena: true },
            prune_unreachable: true,
            cli_help: None,
        },
    )
    .expect("lower local @answer routes");
    validate(&lir).expect("valid LIR");

    // All 4 local @answer handlers must survive unreachable pruning.
    assert_eq!(lir.functions.len(), 5);
    let imports: std::collections::HashSet<&str> =
        lir.imports.iter().map(|i| i.name.as_str()).collect();
    for sym in [
        SYMBOL_SERMO_OPEN_HANDLER,
        SYMBOL_SERMO_SET_HANDLER_REPLY,
        SYMBOL_SERMO_SET_HANDLER_ERROR,
        SYMBOL_SERMO_FAILED,
        SYMBOL_SERMO_FAULT_MESSAGE,
        SYMBOL_VALOR_I64,
        SYMBOL_ARRAY_DUPLICATE,
    ] {
        assert!(imports.contains(sym), "missing import {sym}");
    }
    assert!(
        !imports.contains(radix_abi::SYMBOL_SERMO_OPEN),
        "local routes must use sermo_open_handler, not sermo_open"
    );
    assert!(
        !imports.contains(radix_abi::SYMBOL_SERMO_SET_OPENER),
        "local routes must dispatch directly, not via sermo_set_opener"
    );
}

#[test]
fn sermo_fault_crossing_and_checked_integer_materialization() {
    use radix_abi::{
        SYMBOL_SERMO_FAILED, SYMBOL_SERMO_FAULT_MESSAGE, SYMBOL_SERMO_FAULT_RECORD,
        SYMBOL_SERMO_INTEGER_STATUS, SYMBOL_SERMO_MATERIALIZE_INTEGER,
        SYMBOL_TRAP_CONVERSION_STATUS,
    };

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let val_ty = MirType::semantic(types.primitive(Primitive::Value));
    let i8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8)));
    let channel_ty = MirType::semantic(types.intern(Type::Struct(DefId(920))));
    let route_sym = interner.intern("proc:run");
    let run_sym = interner.intern("run");
    let caller_sym = interner.intern("caller");

    let mk_conv = |src: MirType, dst: MirType| {
        MirIntrinsic::Convert(radix_mir::MirConversion {
            source_ty: src,
            target_ty: dst,
            flavor: radix_mir::MirConversionFlavor::Runtime,
            recovery: None,
            recovery_block: None,
            params: vec![],
            struct_defaults: vec![],
            store: None,
        })
    };
    let stmt = |kind| MirStatement { kind, span: span() };

    // Build a function converting channel -> dst_ty with optional error_ty, plus an optional
    // caller using TryCall to catch the fault cleanly on real stack-allocated err_out storage.
    let build_and_lower = |dst_ty: MirType, error_ty: Option<MirType>| {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let func = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: Some(run_sym),
            params: vec![],
            locals: vec![local(0, channel_ty), local(1, dst_ty)],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    stmt(MirStatementKind::RuntimeCall {
                        destination: Some(place(0)),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::ChannelOpen,
                            args: vec![MirOperand::Constant(MirConstant::String(route_sym))],
                            return_ty: channel_ty,
                        },
                    }),
                    stmt(MirStatementKind::RuntimeCall {
                        destination: Some(place(1)),
                        call: MirRuntimeCall {
                            intrinsic: mk_conv(channel_ty, dst_ty),
                            args: vec![MirOperand::Place(place(0))],
                            return_ty: dst_ty,
                        },
                    }),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(1)))),
                    span: span(),
                },
                span: span(),
            }],
            return_ty: dst_ty,
            error_ty,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        };
        let mut functions = vec![func];
        if let Some(err_ty) = error_ty {
            let caller = MirFunction {
                id: MirFunctionId(1),
                source: None,
                name: Some(caller_sym),
                params: vec![],
                locals: vec![local(0, dst_ty), local(1, err_ty)],
                temps: vec![],
                blocks: vec![
                    MirBlock {
                        id: MirBlockId(0),
                        statements: vec![],
                        terminator: MirTerminator {
                            kind: MirTerminatorKind::TryCall {
                                destination: Some(place(0)),
                                callee: MirCallee::Function(MirFunctionId(0)),
                                args: vec![],
                                ok_block: MirBlockId(1),
                                error_place: place(1),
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
                            kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                                MirConstant::Int(0),
                            ))),
                            span: span(),
                        },
                        span: span(),
                    },
                    MirBlock {
                        id: MirBlockId(2),
                        statements: vec![],
                        terminator: MirTerminator {
                            kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                                MirConstant::Int(1),
                            ))),
                            span: span(),
                        },
                        span: span(),
                    },
                ],
                return_ty: MirType::semantic(types.primitive(Primitive::Int)),
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: span(),
            };
            functions.push(caller);
        }
        let validated = ValidatedMir::new(MirProgram { functions }, ctx).expect("valid MIR");
        let lir = lower_program_with_config(&validated, LowerConfig { thread_arena: true })
            .expect("lower sermo");
        validate(&lir).expect("valid LIR");
        lir
    };

    // 1. Text error channel -> sermo_failed + sermo_fault_message + early error return
    let lir_text_err = build_and_lower(text_ty, Some(text_ty));
    let text_imports: std::collections::HashSet<&str> = lir_text_err
        .imports
        .iter()
        .map(|i| i.name.as_str())
        .collect();
    assert!(text_imports.contains(SYMBOL_SERMO_FAILED));
    assert!(text_imports.contains(SYMBOL_SERMO_FAULT_MESSAGE));
    assert!(!text_imports.contains(SYMBOL_SERMO_FAULT_RECORD));

    // 2. Value error channel -> sermo_failed + sermo_fault_record (go-failable-imports / rust-imported-error-first)
    let lir_val_err = build_and_lower(text_ty, Some(val_ty));
    let val_imports: std::collections::HashSet<&str> = lir_val_err
        .imports
        .iter()
        .map(|i| i.name.as_str())
        .collect();
    assert!(val_imports.contains(SYMBOL_SERMO_FAILED));
    assert!(val_imports.contains(SYMBOL_SERMO_FAULT_RECORD));
    assert!(!val_imports.contains(SYMBOL_SERMO_FAULT_MESSAGE));

    // 3. Infallible integer materialization -> sermo_materialize_integer([-128, 127]) + sermo_integer_status + trap_conversion_status
    let lir_i8 = build_and_lower(i8_ty, None);
    let i8_imports: std::collections::HashSet<&str> =
        lir_i8.imports.iter().map(|i| i.name.as_str()).collect();
    for sym in [
        SYMBOL_SERMO_MATERIALIZE_INTEGER,
        SYMBOL_SERMO_FAILED,
        SYMBOL_SERMO_FAULT_MESSAGE,
        SYMBOL_SERMO_INTEGER_STATUS,
        SYMBOL_TRAP_CONVERSION_STATUS,
        SYMBOL_TRAP,
    ] {
        assert!(i8_imports.contains(sym), "missing import {sym}");
    }
    let _ = void_ty;

    // Run oracle for fault crossing with text error channel: verify caller catches error (returns 1).
    struct FaultHost {
        failed: i8,
        msg: &'static str,
        status: i32,
        saw_fault_msg: bool,
        traps: Vec<(String, i32)>,
        status_traps: Vec<i32>,
    }
    impl RuntimeHost for FaultHost {
        fn call_import(
            &mut self,
            import: &Import,
            args: &[Scalar],
            mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            match import.name.as_str() {
                radix_abi::SYMBOL_SERMO_OPEN => Ok(Some(Scalar::Ptr(0x100))),
                radix_abi::SYMBOL_SERMO_MATERIALIZE_TEXT => Ok(Some(Scalar::Ptr(0x200))),
                radix_abi::SYMBOL_SERMO_MATERIALIZE_INTEGER => Ok(Some(Scalar::I64(0))),
                radix_abi::SYMBOL_SERMO_FAILED => Ok(Some(Scalar::I8(self.failed))),
                radix_abi::SYMBOL_SERMO_FAULT_MESSAGE => {
                    self.saw_fault_msg = true;
                    let p = mem.alloc_bytes(8 + self.msg.len(), 8);
                    mem.write(p, &(self.msg.len() as i64).to_le_bytes())
                        .unwrap();
                    mem.write(p + 8, self.msg.as_bytes()).unwrap();
                    Ok(Some(Scalar::Ptr(p)))
                }
                radix_abi::SYMBOL_SERMO_INTEGER_STATUS => Ok(Some(Scalar::I32(self.status))),
                radix_abi::SYMBOL_TRAP_CONVERSION_STATUS => {
                    if let Scalar::I32(s) = args[1] {
                        self.status_traps.push(s);
                    }
                    Ok(None)
                }
                SYMBOL_TRAP => {
                    if let (Scalar::Ptr(p), Scalar::I32(k)) = (args[1], args[2]) {
                        let msg = ConsoleTrapHost::read_len_prefixed_utf8(mem, p);
                        self.traps.push((msg, k));
                    }
                    Ok(None)
                }
                other => panic!("unexpected import {other}"),
            }
        }
    }

    // Verify err_repr = Text routes fault to TryCall error block (caller returns 1).
    let mut mem_host = FaultHost {
        failed: 1,
        msg: "bad 4",
        status: 0,
        saw_fault_msg: false,
        traps: vec![],
        status_traps: vec![],
    };
    let checked_text = validate(&lir_text_err).expect("validate");
    let out = run(&checked_text, FuncId(1), &[Scalar::Ptr(0)], &mut mem_host).expect("oracle run");
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(1)]));
    assert!(mem_host.saw_fault_msg);

    // Verify out-of-range float reply (status = 7) traps via trap_conversion_status.
    let mut status_host = FaultHost {
        failed: 0,
        msg: "",
        status: 7,
        saw_fault_msg: false,
        traps: vec![],
        status_traps: vec![],
    };
    let checked_i8 = validate(&lir_i8).expect("validate");
    let status_out =
        run(&checked_i8, FuncId(0), &[Scalar::Ptr(0)], &mut status_host).expect("oracle run");
    assert!(matches!(status_out, Outcome::Trapped { .. }));
    assert_eq!(status_host.status_traps, vec![7]);
}

#[test]
fn ad_route_dynamic_and_cfg_handler_origin_checks() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let channel_ty = MirType::semantic(types.intern(Type::Struct(DefId(930))));

    let r_a = interner.intern("m:a");
    let r_b = interner.intern("m:b");
    let r_ext = interner.intern("ext:op");
    let main_sym = interner.intern("main");
    let helper_sym = interner.intern("helper");
    let h_a_sym = interner.intern("h_a");
    let h_b_sym = interner.intern("h_b");
    let stmt = |kind| MirStatement { kind, span: span() };

    let mk_handler = |id: u32, def: u32, name: radix_lexer::Symbol| MirFunction {
        id: MirFunctionId(id),
        source: Some(DefId(def)),
        name: Some(name),
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: int_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, int_ty)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(0)))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let lower_with_routes = |mut extra_fns: Vec<MirFunction>| {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx.ad_routes.insert("m:a".to_owned(), DefId(200));
        ctx.ad_routes.insert("m:b".to_owned(), DefId(201));
        let mut functions = vec![mk_handler(0, 200, h_a_sym), mk_handler(1, 201, h_b_sym)];
        functions.append(&mut extra_fns);
        let validated = ValidatedMir::new(MirProgram { functions }, ctx).expect("valid MIR");
        lower_program_with_config(&validated, LowerConfig { thread_arena: true })
    };

    // 1. Dynamic route string fails closed with `ad-route-dynamic`.
    let dyn_main = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: Some(main_sym),
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: text_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, text_ty), local(1, channel_ty)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(1)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::ChannelOpen,
                    args: vec![MirOperand::Place(place(0))],
                    return_ty: channel_ty,
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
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
    };
    let err = lower_with_routes(vec![dyn_main]).expect_err("dynamic route must refuse");
    assert!(
        matches!(
            err,
            LowerError::Unsupported {
                feature: "ad-route-dynamic",
                ..
            }
        ),
        "unexpected error: {err:?}"
    );

    // Helper building a CFG diamond: if cond { ch = open(lhs) } else { ch = open(rhs) }; set_opener(ch, 1).
    let mk_diamond = |lhs: radix_lexer::Symbol, rhs: radix_lexer::Symbol| MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: Some(main_sym),
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: bool_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, bool_ty), local(1, channel_ty)],
        temps: vec![],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(0)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![stmt(MirStatementKind::RuntimeCall {
                    destination: Some(place(1)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ChannelOpen,
                        args: vec![MirOperand::Constant(MirConstant::String(lhs))],
                        return_ty: channel_ty,
                    },
                })],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(3)),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![stmt(MirStatementKind::RuntimeCall {
                    destination: Some(place(1)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ChannelOpen,
                        args: vec![MirOperand::Constant(MirConstant::String(rhs))],
                        return_ty: channel_ty,
                    },
                })],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(3)),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(3),
                statements: vec![stmt(MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ChannelSetOpener,
                        args: vec![
                            MirOperand::Place(place(1)),
                            MirOperand::Constant(MirConstant::Int(1)),
                        ],
                        return_ty: void_ty,
                    },
                })],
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
    };

    // 2a. Conflicting local handlers across diamond -> refuses `ad-handler-ambiguous`.
    let err = lower_with_routes(vec![mk_diamond(r_a, r_b)]).expect_err("conflicting handlers");
    assert!(
        matches!(
            err,
            LowerError::Unsupported {
                feature: "ad-handler-ambiguous",
                ..
            }
        ),
        "unexpected error: {err:?}"
    );

    // 2b. Local handler + external route across diamond -> refuses `ad-handler-ambiguous`.
    let err =
        lower_with_routes(vec![mk_diamond(r_a, r_ext)]).expect_err("local + external conflict");
    assert!(
        matches!(
            err,
            LowerError::Unsupported {
                feature: "ad-handler-ambiguous",
                ..
            }
        ),
        "unexpected error: {err:?}"
    );

    // 3. Same local handler on both diamond arms -> lowers & validates cleanly.
    let lir = lower_with_routes(vec![mk_diamond(r_a, r_a)]).expect("same handler diamond");
    validate(&lir).expect("valid LIR");

    // 4a. Passing a pending local handler channel into a helper -> refuses `ad-handler-ambiguous`.
    let helper_fn = MirFunction {
        id: MirFunctionId(3),
        source: None,
        name: Some(helper_sym),
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: channel_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, channel_ty)],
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
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let pass_pending = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: Some(main_sym),
        params: vec![],
        locals: vec![local(0, channel_ty)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(place(0)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ChannelOpen,
                        args: vec![MirOperand::Constant(MirConstant::String(r_a))],
                        return_ty: channel_ty,
                    },
                }),
                stmt(MirStatementKind::Call {
                    destination: None,
                    callee: MirCallee::Function(MirFunctionId(3)),
                    args: vec![MirOperand::Place(place(0))],
                }),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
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
    };
    let err = lower_with_routes(vec![pass_pending, helper_fn.clone()])
        .expect_err("passing pending channel across call must refuse");
    assert!(
        matches!(
            err,
            LowerError::Unsupported {
                feature: "ad-handler-ambiguous",
                ..
            }
        ),
        "unexpected error: {err:?}"
    );

    // 4b. Passing an already-dispatched channel into a helper (like integral-float-reply-trap) succeeds.
    let pass_dispatched = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: Some(main_sym),
        params: vec![],
        locals: vec![local(0, channel_ty)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(place(0)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ChannelOpen,
                        args: vec![MirOperand::Constant(MirConstant::String(r_a))],
                        return_ty: channel_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ChannelSetOpener,
                        args: vec![
                            MirOperand::Place(place(0)),
                            MirOperand::Constant(MirConstant::Int(1)),
                        ],
                        return_ty: void_ty,
                    },
                }),
                stmt(MirStatementKind::Call {
                    destination: None,
                    callee: MirCallee::Function(MirFunctionId(3)),
                    args: vec![MirOperand::Place(place(0))],
                }),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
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
    };
    let lir = lower_with_routes(vec![pass_dispatched, helper_fn])
        .expect("passing dispatched channel to helper must succeed");
    validate(&lir).expect("valid LIR");
}
