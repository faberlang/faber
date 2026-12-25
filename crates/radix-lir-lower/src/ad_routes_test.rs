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
            config: LowerConfig {
                thread_arena: true,
                ..LowerConfig::default()
            },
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
fn ad_route_handler_opener_payload_repr_is_explicit() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let value_ty = MirType::semantic(types.primitive(Primitive::Value));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let channel_ty = MirType::semantic(types.intern(Type::Struct(DefId(1936))));
    let route = interner.intern("fixture:text-opener");
    let handler_name = interner.intern("text_handler");
    let main_name = interner.intern("main");
    let stmt = |kind| MirStatement { kind, span: span() };

    let handler = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(1936)),
        name: Some(handler_name),
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: text_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(0, text_ty)],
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
        return_ty: text_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    enum Payload {
        Text,
        BoxedText,
        BoxedInt,
        Missing,
    }
    let mut lower_fixture = |payload: Payload| {
        let mut temps = vec![];
        let mut locals = vec![local(0, channel_ty)];
        let mut statements = vec![stmt(MirStatementKind::RuntimeCall {
            destination: Some(place(0)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ChannelOpen,
                args: vec![MirOperand::Constant(MirConstant::String(route))],
                return_ty: channel_ty,
            },
        })];
        let payload_op = match payload {
            Payload::Text => MirOperand::Constant(MirConstant::String(interner.intern("hello"))),
            Payload::BoxedInt | Payload::BoxedText => {
                let (source_ty, literal) = if matches!(payload, Payload::BoxedInt) {
                    (int_ty, MirConstant::Int(42))
                } else {
                    (text_ty, MirConstant::String(interner.intern("hello")))
                };
                let temp = radix_mir::MirTempId(0);
                temps.push(radix_mir::MirTemp {
                    id: temp,
                    ty: value_ty,
                    span: span(),
                });
                statements.push(stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(temp)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(radix_mir::MirConversion {
                            source_ty,
                            target_ty: value_ty,
                            flavor: radix_mir::MirConversionFlavor::Runtime,
                            recovery: None,
                            recovery_block: None,
                            params: vec![],
                            struct_defaults: vec![],
                            store: None,
                        }),
                        args: vec![MirOperand::Constant(literal)],
                        return_ty: value_ty,
                    },
                }));
                MirOperand::Temp(temp)
            }
            Payload::Missing => {
                // The missing-payload case intentionally has no ChannelSetOpener. It reaches
                // materialization while the local route is still pending.
                locals.push(local(1, text_ty));
                statements.push(stmt(MirStatementKind::RuntimeCall {
                    destination: Some(place(1)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(radix_mir::MirConversion {
                            source_ty: channel_ty,
                            target_ty: text_ty,
                            flavor: radix_mir::MirConversionFlavor::Runtime,
                            recovery: None,
                            recovery_block: None,
                            params: vec![],
                            struct_defaults: vec![],
                            store: None,
                        }),
                        args: vec![MirOperand::Place(place(0))],
                        return_ty: text_ty,
                    },
                }));
                assert!(!statements.iter().any(|statement| matches!(
                    &statement.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if matches!(&call.intrinsic, MirIntrinsic::ChannelSetOpener)
                )));
                return build_fixture(
                    &types,
                    &interner,
                    handler.clone(),
                    MirFunction {
                        id: MirFunctionId(1),
                        source: None,
                        name: Some(main_name),
                        params: vec![],
                        locals,
                        temps: vec![],
                        blocks: vec![MirBlock {
                            id: MirBlockId(0),
                            statements,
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
                    },
                );
            }
        };
        statements.push(stmt(MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ChannelSetOpener,
                args: vec![MirOperand::Place(place(0)), payload_op],
                return_ty: void_ty,
            },
        }));
        build_fixture(
            &types,
            &interner,
            handler.clone(),
            MirFunction {
                id: MirFunctionId(1),
                source: None,
                name: Some(main_name),
                params: vec![],
                locals,
                temps,
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements,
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
            },
        )
    };

    fn build_fixture(
        types: &TypeTable,
        interner: &Interner,
        handler: MirFunction,
        main: MirFunction,
    ) -> Result<radix_lir::Program, LowerError> {
        let mut ctx = MirValidationContext::new(types);
        ctx.interner = MirInterner::Borrowed(interner);
        ctx.ad_routes
            .insert("fixture:text-opener".to_owned(), DefId(1936));
        let validated = ValidatedMir::new(
            MirProgram {
                functions: vec![handler, main],
            },
            ctx,
        )
        .expect("valid handler fixture MIR");
        lower_program_with_config(
            &validated,
            LowerConfig {
                thread_arena: true,
                ..LowerConfig::default()
            },
        )
    }

    for payload in [Payload::Text, Payload::BoxedText] {
        let valid = lower_fixture(payload).expect("text opener matches text parameter");
        let checked = validate(&valid).expect("valid text opener LIR");

        struct FixtureHost {
            calls: Vec<String>,
        }
        impl RuntimeHost for FixtureHost {
            fn call_import(
                &mut self,
                import: &Import,
                _args: &[Scalar],
                _mem: &mut OracleMemory,
            ) -> Result<Option<Scalar>, TrapKind> {
                self.calls.push(import.name.clone());
                match import.name.as_str() {
                    radix_abi::SYMBOL_SERMO_OPEN_HANDLER => Ok(Some(Scalar::Ptr(0x100))),
                    radix_abi::SYMBOL_VALOR_TEXT => Ok(Some(Scalar::Ptr(0x200))),
                    radix_abi::SYMBOL_SERMO_SET_HANDLER_REPLY => Ok(None),
                    other => panic!("unexpected fixture import {other}"),
                }
            }
        }
        let mut host = FixtureHost { calls: vec![] };
        let outcome = run(&checked, FuncId(1), &[Scalar::Ptr(0x300)], &mut host)
            .expect("valid opener runtime");
        assert_eq!(outcome, Outcome::Returned(vec![]));
        assert!(
            host.calls
                .iter()
                .any(|name| name == radix_abi::SYMBOL_SERMO_SET_HANDLER_REPLY),
            "valid text payload must reach the handler reply runtime"
        );
    }
    let invalid =
        lower_fixture(Payload::BoxedInt).expect_err("value opener must not be guessed as text");
    assert!(
        matches!(
            invalid,
            LowerError::Unsupported {
                feature: "value-repr-mismatch",
                ..
            }
        ),
        "argument 0 mismatch must remain explicit: {invalid:?}"
    );

    let absent = lower_fixture(Payload::Missing).expect_err("missing opener must remain pending");
    assert!(
        matches!(
            absent,
            LowerError::Unsupported {
                feature: "ad-handler-ambiguous",
                ..
            }
        ),
        "absent payload must refuse pending channel materialization: {absent:?}"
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
        let lir = lower_program_with_config(
            &validated,
            LowerConfig {
                thread_arena: true,
                ..LowerConfig::default()
            },
        )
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
        lower_program_with_config(
            &validated,
            LowerConfig {
                thread_arena: true,
                ..LowerConfig::default()
            },
        )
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
        lower_program_with_config(
            &validated,
            LowerConfig {
                thread_arena: true,
                ..LowerConfig::default()
            },
        )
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
    let err = lower_program_with_config(
        &validated,
        LowerConfig {
            thread_arena: true,
            ..LowerConfig::default()
        },
    )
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
    let err = lower_program_with_config(
        &validated,
        LowerConfig {
            thread_arena: true,
            ..LowerConfig::default()
        },
    )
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
        lower_program_with_config(
            &validated,
            LowerConfig {
                thread_arena: true,
                ..LowerConfig::default()
            },
        )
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
        lower_program_with_config(
            &validated,
            LowerConfig {
                thread_arena: true,
                ..LowerConfig::default()
            },
        )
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

#[test]
fn wave10a_sermo_materialize_channel_ops_receive_option_and_inf_key() {
    use radix_abi::{
        SYMBOL_ARENA_ALLOC, SYMBOL_ARRAY_NEW, SYMBOL_INF_INT, SYMBOL_MAP_NEW, SYMBOL_MAP_PUT,
        SYMBOL_MAP_SET_KEY_DESC, SYMBOL_SERMO_CLOSE, SYMBOL_SERMO_CLOSE_ERROR,
        SYMBOL_SERMO_CLOSE_FAILED, SYMBOL_SERMO_FAILED, SYMBOL_SERMO_FINISH, SYMBOL_SERMO_FLUSH,
        SYMBOL_SERMO_ID, SYMBOL_SERMO_MATERIALIZE_BYTES, SYMBOL_SERMO_MATERIALIZE_STRS,
        SYMBOL_SERMO_OPEN, SYMBOL_SERMO_RECEIVE, SYMBOL_SERMO_RELEASE_STORAGE, SYMBOL_SERMO_ROUTE,
        SYMBOL_SERMO_SEND, SYMBOL_VALOR_GET_ARRAY_OR, SYMBOL_VALOR_GET_I64_OR,
        SYMBOL_VALOR_GET_MAP_OR, SYMBOL_VALOR_I64, SYMBOL_VALOR_IS, VALOR_CLASS_NIHIL,
        VALUE_KIND_TEXT, VALUE_KIND_VALOR,
    };
    use radix_mir::{MirCollectionOp, MirSermoOp};

    struct Wave10aHost {
        calls: Vec<String>,
        map_key: i64,
        receive_is_nil: bool,
        seen_value_is_args: Vec<(Scalar, Scalar)>,
        seen_map_fb: Option<u64>,
        seen_array_fb: Option<u64>,
        seen_recv_view_neg: bool,
        seen_finish_called: bool,
    }

    impl RuntimeHost for Wave10aHost {
        fn call_import(
            &mut self,
            imp: &Import,
            args: &[Scalar],
            mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            self.calls.push(imp.name.clone());
            match imp.name.as_str() {
                SYMBOL_ARENA_ALLOC => {
                    let Scalar::I64(sz) = args[1] else {
                        panic!("arena_alloc size");
                    };
                    let Scalar::I64(al) = args[2] else {
                        panic!("arena_alloc align");
                    };
                    let ptr =
                        mem.alloc_bytes(usize::try_from(sz).unwrap(), usize::try_from(al).unwrap());
                    Ok(Some(Scalar::Ptr(ptr)))
                }
                SYMBOL_SERMO_OPEN => Ok(Some(Scalar::Ptr(0x100))),
                SYMBOL_SERMO_MATERIALIZE_STRS => Ok(Some(Scalar::Ptr(0x200))),
                SYMBOL_SERMO_MATERIALIZE_BYTES => Ok(Some(Scalar::Ptr(0x300))),
                SYMBOL_SERMO_FAILED | SYMBOL_SERMO_CLOSE_FAILED => Ok(Some(Scalar::I8(0))),
                SYMBOL_SERMO_SEND => {
                    if let Scalar::Ptr(p) = args[1]
                        && (p as i64) < 0
                    {
                        self.seen_recv_view_neg = true;
                    }
                    Ok(Some(Scalar::I8(1)))
                }
                SYMBOL_SERMO_FLUSH | SYMBOL_SERMO_CLOSE => Ok(Some(Scalar::I8(1))),
                SYMBOL_SERMO_FINISH => {
                    self.seen_finish_called = true;
                    Ok(Some(Scalar::I32(0)))
                }
                SYMBOL_SERMO_CLOSE_ERROR | SYMBOL_SERMO_ROUTE | SYMBOL_SERMO_ID => {
                    Ok(Some(Scalar::Ptr(0x400)))
                }
                SYMBOL_SERMO_RECEIVE => {
                    if let Scalar::Ptr(p) = args[1]
                        && (p as i64) < 0
                    {
                        self.seen_recv_view_neg = true;
                    }
                    Ok(Some(Scalar::Ptr(0x500)))
                }
                SYMBOL_VALOR_IS => {
                    assert_eq!(args.len(), 4, "value_is expects (arena, ptr, i32, i32)");
                    assert!(matches!(args[2], Scalar::I32(_)), "class must be i32");
                    assert!(matches!(args[3], Scalar::I32(_)), "origin must be i32");
                    self.seen_value_is_args.push((args[2], args[3]));
                    Ok(Some(Scalar::I8(i8::from(self.receive_is_nil))))
                }
                SYMBOL_VALOR_I64 => Ok(Some(Scalar::Ptr(0x600))),
                SYMBOL_VALOR_GET_I64_OR => Ok(Some(Scalar::I64(42))),
                SYMBOL_MAP_NEW => {
                    if args[1] == Scalar::I32(VALUE_KIND_TEXT as i32)
                        && args[2] == Scalar::I32(VALUE_KIND_VALOR as i32)
                    {
                        Ok(Some(Scalar::Ptr(0x701)))
                    } else {
                        Ok(Some(Scalar::Ptr(0x700)))
                    }
                }
                SYMBOL_ARRAY_NEW => Ok(Some(Scalar::Ptr(0x801))),
                SYMBOL_VALOR_GET_MAP_OR => {
                    if let Scalar::Ptr(p) = args[2] {
                        self.seen_map_fb = Some(p);
                    }
                    Ok(Some(args[2]))
                }
                SYMBOL_VALOR_GET_ARRAY_OR => {
                    assert_eq!(
                        args.len(),
                        3,
                        "value_get_array_or expects (arena, ptr, fallback)"
                    );
                    if let Scalar::Ptr(p) = args[2] {
                        self.seen_array_fb = Some(p);
                    }
                    Ok(Some(args[2]))
                }
                SYMBOL_MAP_SET_KEY_DESC => Ok(Some(args[1])),
                SYMBOL_INF_INT => Ok(Some(Scalar::Ptr(0x999))),
                SYMBOL_MAP_PUT => {
                    self.map_key = match args[2] {
                        Scalar::I64(v) => v,
                        Scalar::Ptr(p) => p as i64,
                        _ => 0,
                    };
                    Ok(Some(args[1]))
                }
                SYMBOL_SERMO_RELEASE_STORAGE => Ok(None),
                other => panic!("unexpected import {other}"),
            }
        }
    }

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let inf_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::Inf,
    )));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let bytes_ty = MirType::semantic(types.primitive(Primitive::Bytes));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let opt_int_ty = MirType::semantic(types.intern(Type::Option(int_ty.semantic_id())));
    let list_str_ty = MirType::semantic(types.intern(Type::Array(text_ty.semantic_id())));
    let list_int_ty = MirType::semantic(types.intern(Type::Array(int_ty.semantic_id())));
    let map_str_int_ty =
        MirType::semantic(types.intern(Type::Map(text_ty.semantic_id(), int_ty.semantic_id())));
    let map_inf_int_ty =
        MirType::semantic(types.intern(Type::Map(inf_ty.semantic_id(), int_ty.semantic_id())));
    let ch_def = DefId(910);
    let meus_def = DefId(911);
    let tuus_def = DefId(912);
    let ch_ty = MirType::semantic(types.intern(Type::Struct(ch_def)));
    let meus_base = types.intern(Type::Struct(meus_def));
    let tuus_base = types.intern(Type::Struct(tuus_def));
    let meus_ty = MirType::semantic(types.intern(Type::Applied(
        meus_base,
        vec![radix_types::AppliedArg::Type(int_ty.semantic_id())],
    )));
    let tuus_ty = MirType::semantic(types.intern(Type::Applied(
        tuus_base,
        vec![radix_types::AppliedArg::Type(int_ty.semantic_id())],
    )));

    // Builtin status enum with 7 fieldless variants (4=done, 5=error, 6=cancel; 1=item).
    let status_def = DefId(920);
    let status_ty = MirType::semantic(types.intern(Type::Enum(status_def)));
    let status_vars: Vec<DefId> = (0..7).map(|i| DefId(930 + i)).collect();

    // Frame structs for Option<i64>, Map, and RuntimeArray `data` fields.
    let f_data = interner.intern("data");
    let f_call = interner.intern("call");
    let f_parent = interner.intern("parent_id");
    let f_status = interner.intern("status");

    let frame_opt_def = DefId(940);
    let frame_map_def = DefId(941);
    let frame_arr_def = DefId(942);
    let frame_opt_ty = MirType::semantic(types.intern(Type::Struct(frame_opt_def)));
    let frame_map_ty = MirType::semantic(types.intern(Type::Struct(frame_map_def)));
    let frame_arr_ty = MirType::semantic(types.intern(Type::Struct(frame_arr_def)));
    let opt_frame_opt = MirType::semantic(types.intern(Type::Option(frame_opt_ty.semantic_id())));
    let opt_frame_map = MirType::semantic(types.intern(Type::Option(frame_map_ty.semantic_id())));
    let opt_frame_arr = MirType::semantic(types.intern(Type::Option(frame_arr_ty.semantic_id())));

    let route = interner.intern("runtime:echo");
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
    let rc = |intrinsic, args, return_ty, destination| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty,
            },
        },
        span: span(),
    };

    let main_fn = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(1)),
        name: Some(interner.intern("main")),
        params: vec![],
        locals: vec![
            local(0, ch_ty),
            local(1, list_str_ty),
            local(2, bytes_ty),
            local(3, meus_ty),
            local(12, tuus_ty),
            local(4, status_ty),
            local(5, bool_ty),
            local(6, bool_ty),
            local(7, text_ty),
            local(8, opt_frame_opt),
            local(9, opt_frame_map),
            local(10, opt_frame_arr),
            local(11, map_inf_int_ty),
        ],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                rc(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route))],
                    ch_ty,
                    Some(place(0)),
                ),
                rc(
                    mk_conv(ch_ty, list_str_ty),
                    vec![MirOperand::Place(place(0))],
                    list_str_ty,
                    Some(place(1)),
                ),
                rc(
                    mk_conv(ch_ty, bytes_ty),
                    vec![MirOperand::Place(place(0))],
                    bytes_ty,
                    Some(place(2)),
                ),
                rc(
                    MirIntrinsic::Channel(MirSermoOp::SendView),
                    vec![MirOperand::Place(place(0))],
                    meus_ty,
                    Some(place(3)),
                ),
                rc(
                    MirIntrinsic::Channel(MirSermoOp::ReceiveView),
                    vec![MirOperand::Place(place(0))],
                    tuus_ty,
                    Some(place(12)),
                ),
                rc(
                    MirIntrinsic::Channel(MirSermoOp::Send),
                    vec![
                        MirOperand::Place(place(3)),
                        MirOperand::Constant(MirConstant::Int(1)),
                    ],
                    void_ty,
                    None,
                ),
                rc(
                    MirIntrinsic::Channel(MirSermoOp::Flush),
                    vec![MirOperand::Place(place(3))],
                    void_ty,
                    None,
                ),
                rc(
                    MirIntrinsic::Channel(MirSermoOp::Finish),
                    vec![MirOperand::Place(place(3))],
                    status_ty,
                    Some(place(4)),
                ),
                rc(
                    MirIntrinsic::Channel(MirSermoOp::Close),
                    vec![MirOperand::Place(place(0))],
                    bool_ty,
                    Some(place(5)),
                ),
                rc(
                    MirIntrinsic::Channel(MirSermoOp::CloseFailed),
                    vec![MirOperand::Place(place(0))],
                    bool_ty,
                    Some(place(6)),
                ),
                rc(
                    MirIntrinsic::Channel(MirSermoOp::CloseError),
                    vec![MirOperand::Place(place(0))],
                    text_ty,
                    Some(place(7)),
                ),
                rc(
                    MirIntrinsic::Channel(MirSermoOp::Receive {
                        frame: frame_opt_def,
                    }),
                    vec![MirOperand::Place(place(12))],
                    opt_frame_opt,
                    Some(place(8)),
                ),
                rc(
                    MirIntrinsic::Channel(MirSermoOp::Receive {
                        frame: frame_map_def,
                    }),
                    vec![MirOperand::Place(place(12))],
                    opt_frame_map,
                    Some(place(9)),
                ),
                rc(
                    MirIntrinsic::Channel(MirSermoOp::Receive {
                        frame: frame_arr_def,
                    }),
                    vec![MirOperand::Place(place(12))],
                    opt_frame_arr,
                    Some(place(10)),
                ),
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: place(11),
                        aggregate: radix_mir::MirAggregate {
                            kind: radix_mir::MirAggregateKind::Map,
                            ty: map_inf_int_ty,
                            fields: radix_mir::MirAggregateFields::Keyed(vec![]),
                        },
                    },
                    span: span(),
                },
                rc(
                    MirIntrinsic::Collection(MirCollectionOp::Put),
                    vec![
                        MirOperand::Place(place(11)),
                        MirOperand::Constant(MirConstant::Int(5)),
                        MirOperand::Constant(MirConstant::Int(9)),
                    ],
                    void_ty,
                    None,
                ),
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
    ctx.sermo_def = Some(ch_def);
    ctx.meus_def = Some(meus_def);
    ctx.tuus_def = Some(tuus_def);
    ctx.enum_variants.insert(status_def, status_vars.clone());
    for var in &status_vars {
        ctx.variant_fields.insert(*var, HashMap::default());
        ctx.variant_field_order.insert(*var, vec![]);
    }
    for (def, data_ty) in [
        (frame_opt_def, opt_int_ty),
        (frame_map_def, map_str_int_ty),
        (frame_arr_def, list_int_ty),
    ] {
        let mut fields = HashMap::default();
        fields.insert(f_data, data_ty);
        fields.insert(f_call, text_ty);
        fields.insert(f_parent, text_ty);
        fields.insert(f_status, status_ty);
        ctx.struct_fields.insert(def, fields);
        ctx.struct_field_order
            .insert(def, vec![f_data, f_call, f_parent, f_status]);
    }
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![main_fn],
        },
        ctx,
    )
    .expect("valid MIR");
    let lir = lower_program_with_config(&validated, LowerConfig::canonical()).expect("lower");
    let checked = radix_lir::validate(&lir).expect("validate LIR");

    let mut host = Wave10aHost {
        calls: vec![],
        map_key: 0,
        receive_is_nil: false,
        seen_value_is_args: vec![],
        seen_map_fb: None,
        seen_array_fb: None,
        seen_recv_view_neg: false,
        seen_finish_called: false,
    };
    assert_eq!(
        run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("oracle run"),
        Outcome::Returned(vec![])
    );
    for sym in [
        SYMBOL_SERMO_MATERIALIZE_STRS,
        SYMBOL_SERMO_MATERIALIZE_BYTES,
        SYMBOL_SERMO_SEND,
        SYMBOL_SERMO_FLUSH,
        SYMBOL_SERMO_FINISH,
        SYMBOL_SERMO_CLOSE,
        SYMBOL_SERMO_CLOSE_FAILED,
        SYMBOL_SERMO_CLOSE_ERROR,
        SYMBOL_SERMO_RECEIVE,
        SYMBOL_VALOR_IS,
        SYMBOL_VALOR_GET_I64_OR,
        SYMBOL_VALOR_GET_MAP_OR,
        SYMBOL_VALOR_GET_ARRAY_OR,
        SYMBOL_INF_INT,
        SYMBOL_MAP_PUT,
    ] {
        assert!(
            host.calls.iter().any(|c| c == sym),
            "missing call to {sym}: {:?}",
            host.calls
        );
    }
    assert_eq!(
        host.seen_value_is_args,
        vec![(Scalar::I32(VALOR_CLASS_NIHIL as i32), Scalar::I32(0))]
    );
    assert_eq!(
        host.seen_map_fb,
        Some(0x701),
        "map fallback must be empty map, not null"
    );
    assert_eq!(
        host.seen_array_fb,
        Some(0x801),
        "array fallback must be empty array, not null"
    );
    assert!(host.seen_recv_view_neg, "ReceiveView must negate handle");
    assert!(host.seen_finish_called);
    assert_eq!(
        host.map_key, 0x999,
        "signed key must widen via inf_int before map_put"
    );
}

#[test]
fn wave11c_sermo_def_bare_and_typed_channel_params_close_and_materialize() {
    use radix_abi::{
        SYMBOL_SERMO_CLOSE, SYMBOL_SERMO_FAILED, SYMBOL_SERMO_MATERIALIZE_TEXT,
        SYMBOL_SERMO_OPEN_HANDLER, SYMBOL_SERMO_SET_HANDLER_REPLY, SYMBOL_VALOR_I64,
    };

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sermo_def = DefId(950);
    let sermo_base_id = types.intern(Type::Struct(sermo_def));
    let int_id = types.primitive(Primitive::Int);
    let bool_id = types.primitive(Primitive::Bool);
    let text_id = types.primitive(Primitive::String);
    let typed_sermo_id = types.intern(Type::Applied(
        sermo_base_id,
        vec![
            radix_types::AppliedArg::Type(int_id),
            radix_types::AppliedArg::Type(int_id),
        ],
    ));
    let sermo_ty = MirType::semantic(sermo_base_id);
    let typed_sermo_ty = MirType::semantic(typed_sermo_id);
    let int_ty = MirType::semantic(int_id);
    let bool_ty = MirType::semantic(bool_id);
    let text_ty = MirType::semantic(text_id);
    let route_sym = interner.intern("m:ping");

    let stmt = |kind| MirStatement { kind, span: span() };
    // fn 0: handler returning 1
    let handler_fn = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(951)),
        name: Some(interner.intern("ping")),
        params: vec![],
        locals: vec![],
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
    // fn 1: finis(sermo<int, int> s) -> bool { return s.close() }
    let finis_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: Some(interner.intern("finis")),
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: typed_sermo_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(1, bool_ty)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(1)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Channel(radix_mir::MirSermoOp::Close),
                    args: vec![MirOperand::Place(place(0))],
                    return_ty: bool_ty,
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(1)))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: bool_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    // fn 2: lege(sermo s) -> text { return s ↦ text }
    let lege_fn = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: Some(interner.intern("lege")),
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: sermo_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(1, text_ty)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(1)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(radix_mir::MirConversion {
                        source_ty: sermo_ty,
                        target_ty: text_ty,
                        flavor: radix_mir::MirConversionFlavor::Runtime,
                        recovery: None,
                        recovery_block: None,
                        params: vec![],
                        struct_defaults: vec![],
                        store: None,
                    }),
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
    // fn 3: main() -> bool { s = open 'm:ping'; _ = lege(s); return finis(s) }
    let main_fn = MirFunction {
        id: MirFunctionId(3),
        source: None,
        name: Some(interner.intern("main")),
        params: vec![],
        locals: vec![
            local(0, typed_sermo_ty),
            local(1, text_ty),
            local(2, bool_ty),
        ],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(place(0)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ChannelOpen,
                        args: vec![MirOperand::Constant(MirConstant::String(route_sym))],
                        return_ty: typed_sermo_ty,
                    },
                }),
                stmt(MirStatementKind::Call {
                    destination: Some(place(1)),
                    callee: MirCallee::Function(MirFunctionId(2)),
                    args: vec![MirOperand::Place(place(0))],
                }),
                stmt(MirStatementKind::Call {
                    destination: Some(place(2)),
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: vec![MirOperand::Place(place(0))],
                }),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(2)))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: bool_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.sermo_def = Some(sermo_def);
    ctx.ad_routes.insert("m:ping".to_owned(), DefId(951));
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![handler_fn, finis_fn, lege_fn, main_fn],
        },
        ctx,
    )
    .expect("valid MIR");
    let lir = lower_program_with_config(&validated, LowerConfig::canonical()).expect("lower");
    let encoded = radix_lir::sexp::encode(&lir).to_string_pretty();
    let decoded = radix_lir::sexp::decode(&encoded).expect("decode LIR");
    let checked = radix_lir::validate(&decoded).expect("decoded LIR validates");

    struct SermoDefHost {
        calls: Vec<String>,
    }
    impl RuntimeHost for SermoDefHost {
        fn call_import(
            &mut self,
            import: &Import,
            _args: &[Scalar],
            _mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            self.calls.push(import.name.clone());
            match import.name.as_str() {
                SYMBOL_SERMO_OPEN_HANDLER => Ok(Some(Scalar::Ptr(0x55))),
                SYMBOL_VALOR_I64 => Ok(Some(Scalar::Ptr(0x66))),
                SYMBOL_SERMO_SET_HANDLER_REPLY => Ok(None),
                SYMBOL_SERMO_MATERIALIZE_TEXT => Ok(Some(Scalar::Ptr(0x77))),
                SYMBOL_SERMO_FAILED => Ok(Some(Scalar::I8(0))),
                SYMBOL_SERMO_CLOSE => Ok(Some(Scalar::I8(1))),
                other => panic!("unexpected import {other}"),
            }
        }
    }
    let mut host = SermoDefHost { calls: vec![] };
    assert_eq!(
        run(&checked, FuncId(3), &[Scalar::Ptr(0)], &mut host).expect("oracle run"),
        Outcome::Returned(vec![Scalar::I8(1)])
    );
    for sym in [SYMBOL_SERMO_MATERIALIZE_TEXT, SYMBOL_SERMO_CLOSE] {
        assert!(host.calls.iter().any(|c| c == sym), "missing {sym}");
    }
}

#[test]
fn wave11c_channel_materialize_recovery_b8_array_option_and_physical_handler() {
    use radix_abi::{
        SYMBOL_ARENA_ALLOC, SYMBOL_ARRAY_LENGTH, SYMBOL_ARRAY_NEW, SYMBOL_ARRAY_PUSH,
        SYMBOL_SERMO_FAILED, SYMBOL_SERMO_INTEGER_STATUS, SYMBOL_SERMO_MATERIALIZE_BYTES,
        SYMBOL_SERMO_MATERIALIZE_INTEGER, SYMBOL_SERMO_MATERIALIZE_VALOR,
        SYMBOL_SERMO_OPEN_HANDLER, SYMBOL_SERMO_SET_HANDLER_REPLY, SYMBOL_VALOR_GET_I64_OR,
        SYMBOL_VALOR_IS, SYMBOL_VALOR_NIHIL,
    };

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sermo_def = DefId(960);
    let sermo_ty = MirType::semantic(types.intern(Type::Struct(sermo_def)));
    let int_id = types.primitive(Primitive::Int);
    let b8_id = types.intern(Type::Bits(radix_types::BitsWidth::B8));
    let opt_int_id = types.intern(Type::Option(int_id));
    let list_b8_id = types.intern(Type::Array(b8_id));
    let int_ty = MirType::semantic(int_id);
    let opt_int_ty = MirType::semantic(opt_int_id);
    let list_b8_ty = MirType::semantic(list_b8_id);
    let route_opt = interner.intern("m:opt");

    let mk_conv = |src: MirType, dst: MirType, rec: Option<MirOperand>| {
        MirIntrinsic::Convert(radix_mir::MirConversion {
            source_ty: src,
            target_ty: dst,
            flavor: radix_mir::MirConversionFlavor::Runtime,
            recovery: rec,
            recovery_block: None,
            params: vec![],
            struct_defaults: vec![],
            store: None,
        })
    };
    let stmt = |kind| MirStatement { kind, span: span() };

    // fn 0: recovered int materialize `ch ↦ int ⊥ (-1)`
    let int_rec_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(interner.intern("mat_int_rec")),
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: sermo_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(1, int_ty)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(1)),
                call: MirRuntimeCall {
                    intrinsic: mk_conv(
                        sermo_ty,
                        int_ty,
                        Some(MirOperand::Constant(MirConstant::Int(-1))),
                    ),
                    args: vec![MirOperand::Place(place(0))],
                    return_ty: int_ty,
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(1)))),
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
    // fn 1: `ch ↦ list<b8>` (RuntimeArray(b8) unpacked from sermo_materialize_bytes)
    let b8_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: Some(interner.intern("mat_b8")),
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: sermo_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![local(1, list_b8_ty)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(1)),
                call: MirRuntimeCall {
                    intrinsic: mk_conv(sermo_ty, list_b8_ty, None),
                    args: vec![MirOperand::Place(place(0))],
                    return_ty: list_b8_ty,
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(1)))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: list_b8_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    // fn 2: `ch ↦ Option<int>`
    let opt_fn = MirFunction {
        id: MirFunctionId(2),
        source: Some(DefId(961)),
        name: Some(interner.intern("mat_opt")),
        params: vec![],
        locals: vec![local(0, opt_int_ty)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::Assign {
                place: place(0),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Nil)),
                    ty: opt_int_ty,
                    span: span(),
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(0)))),
                span: span(),
            },
            span: span(),
        }],
        return_ty: opt_int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    // fn 3: caller opening physical-returning handler `m:opt` and materializing Option<int>
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let opt_mat_fn = MirFunction {
        id: MirFunctionId(3),
        source: None,
        name: Some(interner.intern("call_opt")),
        params: vec![],
        locals: vec![local(0, sermo_ty), local(1, opt_int_ty)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(place(0)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ChannelOpen,
                        args: vec![MirOperand::Constant(MirConstant::String(route_opt))],
                        return_ty: sermo_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(place(1)),
                    call: MirRuntimeCall {
                        intrinsic: mk_conv(sermo_ty, opt_int_ty, None),
                        args: vec![MirOperand::Place(place(0))],
                        return_ty: opt_int_ty,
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
    ctx.sermo_def = Some(sermo_def);
    ctx.ad_routes.insert("m:opt".to_owned(), DefId(961));
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![int_rec_fn, b8_fn, opt_fn, opt_mat_fn],
        },
        ctx,
    )
    .expect("valid MIR");
    let lir = lower_program_with_config(&validated, LowerConfig::canonical()).expect("lower");
    let encoded = radix_lir::sexp::encode(&lir).to_string_pretty();
    let decoded = radix_lir::sexp::decode(&encoded).expect("decode LIR");
    let checked = radix_lir::validate(&decoded).expect("decoded LIR validates");

    struct ExtraHost {
        failed: i8,
        int_status: i32,
        int_val: i64,
        bytes_ptr: u64,
        pushed: Vec<u8>,
        val_is_nil: i8,
        saw_set_reply: bool,
        saw_get_i64: bool,
    }
    impl RuntimeHost for ExtraHost {
        fn call_import(
            &mut self,
            import: &Import,
            args: &[Scalar],
            mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            match import.name.as_str() {
                SYMBOL_SERMO_OPEN_HANDLER => Ok(Some(Scalar::Ptr(0x10))),
                SYMBOL_SERMO_MATERIALIZE_INTEGER => Ok(Some(Scalar::I64(self.int_val))),
                SYMBOL_SERMO_FAILED => Ok(Some(Scalar::I8(self.failed))),
                SYMBOL_SERMO_INTEGER_STATUS => Ok(Some(Scalar::I32(self.int_status))),
                SYMBOL_SERMO_MATERIALIZE_BYTES => {
                    if self.bytes_ptr == 0 {
                        let p = mem.alloc_bytes(16, 8);
                        mem.write(p, &3i64.to_le_bytes()).unwrap();
                        mem.write(p + 8, &[0x41, 0x42, 0x43]).unwrap();
                        self.bytes_ptr = p;
                    }
                    Ok(Some(Scalar::Ptr(self.bytes_ptr)))
                }
                SYMBOL_ARRAY_NEW => Ok(Some(Scalar::Ptr(0x200))),
                SYMBOL_ARRAY_LENGTH => Ok(Some(Scalar::I64(self.pushed.len() as i64))),
                SYMBOL_ARRAY_PUSH => {
                    let Scalar::I64(b) = args[2] else {
                        panic!("expected i64 byte");
                    };
                    self.pushed.push(b as u8);
                    Ok(Some(args[1]))
                }
                SYMBOL_ARENA_ALLOC => {
                    let Scalar::I64(sz) = args[1] else {
                        panic!("arena_alloc size");
                    };
                    let Scalar::I64(al) = args[2] else {
                        panic!("arena_alloc align");
                    };
                    let p =
                        mem.alloc_bytes(usize::try_from(sz).unwrap(), usize::try_from(al).unwrap());
                    Ok(Some(Scalar::Ptr(p)))
                }
                SYMBOL_VALOR_NIHIL => Ok(Some(Scalar::Ptr(0x300))),
                SYMBOL_SERMO_SET_HANDLER_REPLY => {
                    self.saw_set_reply = true;
                    Ok(None)
                }
                SYMBOL_SERMO_MATERIALIZE_VALOR => Ok(Some(Scalar::Ptr(0x300))),
                SYMBOL_VALOR_IS => Ok(Some(Scalar::I8(self.val_is_nil))),
                SYMBOL_VALOR_GET_I64_OR => {
                    self.saw_get_i64 = true;
                    Ok(Some(Scalar::I64(7)))
                }
                other => panic!("unexpected import {other}"),
            }
        }
    }

    let mut host = ExtraHost {
        failed: 1,
        int_status: 0,
        int_val: 42,
        bytes_ptr: 0,
        pushed: vec![],
        val_is_nil: 1,
        saw_set_reply: false,
        saw_get_i64: false,
    };
    // 1. Failed handler recovers to -1.
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::Ptr(0x10)],
            &mut host
        )
        .expect("oracle run"),
        Outcome::Returned(vec![Scalar::I64(-1)])
    );
    // 2. Succeeded handler returns 42.
    host.failed = 0;
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::Ptr(0x10)],
            &mut host
        )
        .expect("oracle run"),
        Outcome::Returned(vec![Scalar::I64(42)])
    );
    // 3. Nonzero integer status with `⊥ (-1)` recovers instead of trapping.
    host.int_status = 2;
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::Ptr(0x10)],
            &mut host
        )
        .expect("oracle run"),
        Outcome::Returned(vec![Scalar::I64(-1)])
    );
    // 4. `ch ↦ list<b8>` unpacks `[len: i64, 0x41, 0x42, 0x43]` into runtime array.
    assert_eq!(
        run(
            &checked,
            FuncId(1),
            &[Scalar::Ptr(0), Scalar::Ptr(0x10)],
            &mut host
        )
        .expect("oracle run"),
        Outcome::Returned(vec![Scalar::Ptr(0x200)])
    );
    assert_eq!(host.pushed, vec![0x41, 0x42, 0x43]);
    // 5. Physical-returning `@answer` handler boxes reply and `ch ↦ Option<int>` decodes nil & some.
    assert_eq!(
        run(&checked, FuncId(3), &[Scalar::Ptr(0)], &mut host).expect("oracle run nil"),
        Outcome::Returned(vec![])
    );
    assert!(host.saw_set_reply, "physical handler reply must be stored");
    assert!(!host.saw_get_i64, "nil option must not decode payload");
    host.val_is_nil = 0;
    assert_eq!(
        run(&checked, FuncId(3), &[Scalar::Ptr(0)], &mut host).expect("oracle run some"),
        Outcome::Returned(vec![])
    );
    assert!(host.saw_get_i64, "some option must decode i64 payload");
}
