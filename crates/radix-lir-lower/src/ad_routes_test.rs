//! Unit and oracle tests for local `@answer` / `@ad` route dispatch, `sermo` fault crossing,
//! checked integer channel materialization, CFG origin tracking, and alias invalidation.

use crate::*;
use radix_abi::SYMBOL_TRAP;
use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_lir::Import;
use radix_lir::semantics::Scalar;
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirBlock, MirCallee, MirInterner, MirIntrinsic, MirLocal, MirParam, MirParamMode, MirPlace,
    MirProgram, MirRuntimeCall, MirStatement, MirTerminator, MirValidationContext,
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

fn read_len_prefixed_utf8(mem: &OracleMemory, ptr: u64) -> String {
    let len_bytes = mem.read(ptr, 8).expect("read text len");
    let len = i64::from_le_bytes(len_bytes.try_into().expect("8 bytes"));
    let raw = mem
        .read(ptr + 8, usize::try_from(len).expect("non-negative len"))
        .expect("read text payload");
    String::from_utf8(raw.to_vec()).expect("valid utf-8")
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
                        let msg = read_len_prefixed_utf8(mem, p);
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

#[test]
fn ad_route_alias_dispatch_invalidates_pending_copies() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let channel_ty = MirType::semantic(types.intern(Type::Struct(DefId(940))));

    let r_a = interner.intern("m:a");
    let main_sym = interner.intern("main");
    let h_a_sym = interner.intern("h_a");
    let stmt = |kind| MirStatement { kind, span: span() };

    let mk_handler = || MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(300)),
        name: Some(h_a_sym),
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

    let lower = |main_fn: MirFunction| {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx.ad_routes.insert("m:a".to_owned(), DefId(300));
        let validated = ValidatedMir::new(
            MirProgram {
                functions: vec![mk_handler(), main_fn],
            },
            ctx,
        )
        .expect("valid MIR");
        lower_program_with_config(&validated, LowerConfig { thread_arena: true })
    };

    // 1. Copy `b = a`, dispatch via `a`, then dispatch again via `b` -> must refuse `ad-handler-ambiguous`.
    let double_dispatch = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: Some(main_sym),
        params: vec![],
        locals: vec![local(0, channel_ty), local(1, channel_ty)],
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
                stmt(MirStatementKind::Assign {
                    place: place(1),
                    value: MirValue {
                        id: MirValueId(0),
                        ty: channel_ty,
                        kind: MirValueKind::Operand(MirOperand::Place(place(0))),
                        span: span(),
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
                stmt(MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ChannelSetOpener,
                        args: vec![
                            MirOperand::Place(place(1)),
                            MirOperand::Constant(MirConstant::Int(2)),
                        ],
                        return_ty: void_ty,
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
    let err = lower(double_dispatch).expect_err("alias double dispatch must refuse");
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

    // 2. Copy `b = a` and dispatch ONLY via `b` -> must succeed cleanly.
    let single_alias_dispatch = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: Some(main_sym),
        params: vec![],
        locals: vec![local(0, channel_ty), local(1, channel_ty)],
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
                stmt(MirStatementKind::Assign {
                    place: place(1),
                    value: MirValue {
                        id: MirValueId(0),
                        ty: channel_ty,
                        kind: MirValueKind::Operand(MirOperand::Place(place(0))),
                        span: span(),
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ChannelSetOpener,
                        args: vec![
                            MirOperand::Place(place(1)),
                            MirOperand::Constant(MirConstant::Int(1)),
                        ],
                        return_ty: void_ty,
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
    let lir = lower(single_alias_dispatch).expect("single dispatch via alias must succeed");
    validate(&lir).expect("valid LIR");

    // 3. Joined same-handler open (`open_site = None`) copied to `b`: dispatching via `a`
    // invalidates `b`, so a second dispatch via `b` refuses with `ad-handler-ambiguous`.
    let joined_alias_double = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: Some(main_sym),
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: bool_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![
            local(0, bool_ty),
            local(1, channel_ty),
            local(2, channel_ty),
        ],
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
                        args: vec![MirOperand::Constant(MirConstant::String(r_a))],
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
                        args: vec![MirOperand::Constant(MirConstant::String(r_a))],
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
                statements: vec![
                    stmt(MirStatementKind::Assign {
                        place: place(2),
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
                                MirOperand::Place(place(1)),
                                MirOperand::Constant(MirConstant::Int(1)),
                            ],
                            return_ty: void_ty,
                        },
                    }),
                    stmt(MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::ChannelSetOpener,
                            args: vec![
                                MirOperand::Place(place(2)),
                                MirOperand::Constant(MirConstant::Int(2)),
                            ],
                            return_ty: void_ty,
                        },
                    }),
                ],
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
    let err = lower(joined_alias_double).expect_err("joined alias double dispatch must refuse");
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
}

#[test]
fn ad_route_ambiguous_channel_escape_is_refused() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let channel_ty = MirType::semantic(types.intern(Type::Struct(DefId(950))));

    let r_a = interner.intern("m:a");
    let r_ext = interner.intern("ext:op");
    let main_sym = interner.intern("main");
    let helper_sym = interner.intern("helper");
    let h_a_sym = interner.intern("h_a");
    let stmt = |kind| MirStatement { kind, span: span() };

    let handler = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(400)),
        name: Some(h_a_sym),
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

    let helper = MirFunction {
        id: MirFunctionId(2),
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

    // Diamond joining a Pending local @answer channel with an External channel yields Ambiguous;
    // escaping it into `helper(ch)` must refuse with `ad-handler-ambiguous`.
    let main_fn = MirFunction {
        id: MirFunctionId(1),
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
                        args: vec![MirOperand::Constant(MirConstant::String(r_a))],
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
                        args: vec![MirOperand::Constant(MirConstant::String(r_ext))],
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
                statements: vec![stmt(MirStatementKind::Call {
                    destination: None,
                    callee: MirCallee::Function(MirFunctionId(2)),
                    args: vec![MirOperand::Place(place(1))],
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

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.ad_routes.insert("m:a".to_owned(), DefId(400));
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![handler, main_fn, helper],
        },
        ctx,
    )
    .expect("valid MIR");
    let err = lower_program_with_config(&validated, LowerConfig { thread_arena: true })
        .expect_err("ambiguous channel escape must refuse");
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
}

#[test]
fn ad_route_loop_same_open_site_does_not_mark_earlier_copy_dispatched() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let channel_ty = MirType::semantic(types.intern(Type::Struct(DefId(960))));

    let r_a = interner.intern("m:a");
    let main_sym = interner.intern("main");
    let helper_sym = interner.intern("helper");
    let h_a_sym = interner.intern("h_a");
    let stmt = |kind| MirStatement { kind, span: span() };

    let handler = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(500)),
        name: Some(h_a_sym),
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

    let helper = MirFunction {
        id: MirFunctionId(2),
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

    // Loop executes the same ChannelOpen site across iterations:
    // - iteration 1 saves `ch` into `saved` without dispatching (bb1 -> bb2 -> bb1)
    // - iteration 2 opens into `ch` and dispatches `ch` (bb1 -> bb3 -> bb4)
    // - after loop (bb4), `saved` escapes to `helper(saved)` and must refuse `ad-handler-ambiguous`.
    let main_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: Some(main_sym),
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: bool_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: bool_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
        ],
        locals: vec![
            local(0, bool_ty),
            local(1, bool_ty),
            local(2, channel_ty),
            local(3, channel_ty),
        ],
        temps: vec![],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(1)),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![stmt(MirStatementKind::RuntimeCall {
                    destination: Some(place(2)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ChannelOpen,
                        args: vec![MirOperand::Constant(MirConstant::String(r_a))],
                        return_ty: channel_ty,
                    },
                })],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(0)),
                        then_block: MirBlockId(2),
                        else_block: MirBlockId(3),
                    },
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![stmt(MirStatementKind::Assign {
                    place: place(3),
                    value: MirValue {
                        id: MirValueId(0),
                        ty: channel_ty,
                        kind: MirValueKind::Operand(MirOperand::Place(place(2))),
                        span: span(),
                    },
                })],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(1)),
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
                            MirOperand::Place(place(2)),
                            MirOperand::Constant(MirConstant::Int(1)),
                        ],
                        return_ty: void_ty,
                    },
                })],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(1)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(4),
                    },
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(4),
                statements: vec![stmt(MirStatementKind::Call {
                    destination: None,
                    callee: MirCallee::Function(MirFunctionId(2)),
                    args: vec![MirOperand::Place(place(3))],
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

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.ad_routes.insert("m:a".to_owned(), DefId(500));
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![handler, main_fn, helper],
        },
        ctx,
    )
    .expect("valid MIR");
    let err = lower_program_with_config(&validated, LowerConfig { thread_arena: true })
        .expect_err("earlier-iteration pending copy must not escape as dispatched");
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
}

#[test]
fn ad_route_materialize_refuses_pending_and_ambiguous_allows_param() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let channel_ty = MirType::semantic(types.intern(Type::Struct(DefId(970))));

    let r_a = interner.intern("m:a");
    let r_ext = interner.intern("ext:op");
    let main_sym = interner.intern("main");
    let caller_sym = interner.intern("caller");
    let h_a_sym = interner.intern("h_a");
    let stmt = |kind| MirStatement { kind, span: span() };
    let mk_conv = || {
        MirIntrinsic::Convert(radix_mir::MirConversion {
            source_ty: channel_ty,
            target_ty: text_ty,
            flavor: radix_mir::MirConversionFlavor::Runtime,
            recovery: None,
            recovery_block: None,
            params: vec![],
            struct_defaults: vec![],
            store: None,
        })
    };

    let handler = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(600)),
        name: Some(h_a_sym),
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

    let lower = |main_fn: MirFunction| {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx.ad_routes.insert("m:a".to_owned(), DefId(600));
        let validated = ValidatedMir::new(
            MirProgram {
                functions: vec![handler.clone(), main_fn],
            },
            ctx,
        )
        .expect("valid MIR");
        lower_program_with_config(&validated, LowerConfig { thread_arena: true })
    };

    // 1. Materializing a Pending 1-arg @answer channel without ChannelSetOpener must refuse.
    let pending_mat = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: Some(main_sym),
        params: vec![],
        locals: vec![local(0, channel_ty), local(1, text_ty)],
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
                    destination: Some(place(1)),
                    call: MirRuntimeCall {
                        intrinsic: mk_conv(),
                        args: vec![MirOperand::Place(place(0))],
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
    let err = lower(pending_mat).expect_err("materializing pending channel must refuse");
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

    // 2. Materializing a CFG-joined Ambiguous channel (Pending joined with External) must refuse.
    let ambiguous_mat = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: Some(main_sym),
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: bool_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, bool_ty), local(1, channel_ty), local(2, text_ty)],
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
                        args: vec![MirOperand::Constant(MirConstant::String(r_a))],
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
                        args: vec![MirOperand::Constant(MirConstant::String(r_ext))],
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
                    destination: Some(place(2)),
                    call: MirRuntimeCall {
                        intrinsic: mk_conv(),
                        args: vec![MirOperand::Place(place(1))],
                        return_ty: text_ty,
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
    let err = lower(ambiguous_mat).expect_err("materializing ambiguous channel must refuse");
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

    // 3. Materializing a channel parameter (guaranteed non-pending by callers, as in
    // `integral-float-reply-trap/main.fab`) succeeds, while calling ChannelSetOpener on that
    // parameter refuses. Include an opener helper so `channel_ty` is recognized as a channel handle.
    let mk_caller = |ret_ty: MirType| {
        let mut locals = vec![local(0, channel_ty)];
        let destination = if ret_ty == void_ty {
            None
        } else {
            locals.push(local(1, ret_ty));
            Some(place(1))
        };
        MirFunction {
            id: MirFunctionId(2),
            source: None,
            name: Some(caller_sym),
            params: vec![],
            locals,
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
                        destination,
                        callee: MirCallee::Function(MirFunctionId(1)),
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
        }
    };
    let lower_with_caller = |main_fn: MirFunction| {
        let ret_ty = main_fn.return_ty;
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx.ad_routes.insert("m:a".to_owned(), DefId(600));
        let validated = ValidatedMir::new(
            MirProgram {
                functions: vec![handler.clone(), main_fn, mk_caller(ret_ty)],
            },
            ctx,
        )
        .expect("valid MIR");
        lower_program_with_config(&validated, LowerConfig { thread_arena: true })
    };
    let param_mat = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: Some(main_sym),
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: channel_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, channel_ty), local(1, text_ty)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(1)),
                call: MirRuntimeCall {
                    intrinsic: mk_conv(),
                    args: vec![MirOperand::Place(place(0))],
                    return_ty: text_ty,
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(1)))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: text_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let lir = lower_with_caller(param_mat).expect("materializing channel param must succeed");
    validate(&lir).expect("valid LIR");

    let param_set_opener = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: Some(main_sym),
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
            statements: vec![stmt(MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::ChannelSetOpener,
                    args: vec![
                        MirOperand::Place(place(0)),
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
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let err =
        lower_with_caller(param_set_opener).expect_err("set_opener on channel param must refuse");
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
}
