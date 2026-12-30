//! LIR lowering & validation tests for `MirIntrinsic::Provider`, `CliEntry`, `argv`, and
//! `list<string>` handle-element runtime arrays.

use crate::{LowerError, lower_program};
use radix_abi::{
    SYMBOL_ARGUMENTS, SYMBOL_CLI_DISPATCH, SYMBOL_CLI_ENTRY_RECORD, SYMBOL_CLI_RECORD_FIELD_ARRAY,
    SYMBOL_CLI_RECORD_FIELD_BITS, SYMBOL_CLI_RECORD_FIELD_BYTES, SYMBOL_CLI_RECORD_FIELD_OPT_BITS,
    SYMBOL_CLI_RECORD_FIELD_OPT_TAG, SYMBOL_CLI_SUBCOMMAND_RECORD, SYMBOL_PROVIDER_CALL,
    SYMBOL_PROVIDER_CALL_I1_OR, SYMBOL_PROVIDER_CALL_I64_OR, SYMBOL_PROVIDER_CALL_TEXT_OR,
    SYMBOL_TEXT_CONCAT,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_lir::validate;
use radix_mir::{
    KernelModule, MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock,
    MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirInterner,
    MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirPlace, MirProgram, MirProvider,
    MirProviderKind, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, ValidatedMir,
};
use radix_runtime_contract::clif_cli::{Field, Kind, Source, encode_native_dispatch};
use radix_types::{Primitive, Type, TypeId, TypeTable};

fn span() -> Span {
    Span::new(0, 0)
}

fn empty_ctx<'a>(types: &'a TypeTable, interner: &'a Interner) -> MirValidationContext<'a> {
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(interner);
    ctx
}

fn make_fn(
    name: Option<Symbol>,
    return_ty: TypeId,
    locals: Vec<MirLocal>,
    blocks: Vec<MirBlock>,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name,
        params: vec![],
        return_ty: MirType::semantic(return_ty),
        error_ty: None,
        is_generator: false,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        locals,
        temps: vec![],
        blocks,
        span: span(),
    }
}

fn import_names(program: &radix_lir::Program) -> Vec<&str> {
    program
        .imports
        .iter()
        .map(|imp| imp.name.as_str())
        .collect()
}

fn data_contains_bytes(program: &radix_lir::Program, needle: &[u8]) -> bool {
    program.data.iter().any(|d| {
        d.bytes == needle || (d.align == 8 && d.bytes.len() >= 8 && &d.bytes[8..] == needle)
    })
}

fn lower_checked(mir: &MirProgram, types: &TypeTable, interner: &Interner) -> radix_lir::Program {
    let ctx = empty_ctx(types, interner);
    let validated = ValidatedMir::new(mir.clone(), ctx).expect("MIR should validate");
    let lir = lower_program(&validated).expect("LIR lowering should succeed");
    validate(&lir).expect("LIR should validate");
    lir
}

#[test]
fn norma_console_print_and_write_line_lower_to_consolum_dic_with_newline() {
    let types = TypeTable::new();
    let void_ty = types.primitive(Primitive::Void);
    let mut interner = Interner::new();
    let mod_sym = interner.intern("norma:console");
    let print_sym = interner.intern("print");
    let write_partial_sym = interner.intern("write_partial");
    let warn_line_sym = interner.intern("warn_line");
    let debug_line_sym = interner.intern("debug_line");
    let msg_sym = interner.intern("hello");
    let fn_name = interner.intern("main_console");

    let mir = MirProgram {
        functions: vec![make_fn(
            Some(fn_name),
            void_ty,
            vec![],
            vec![MirBlock {
                id: MirBlockId(0),
                span: span(),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Provider(MirProvider {
                                    kind: MirProviderKind::Package,
                                    module: vec![mod_sym],
                                    name: print_sym,
                                }),
                                args: vec![MirOperand::Constant(MirConstant::String(msg_sym))],
                                return_ty: MirType::semantic(void_ty),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Provider(MirProvider {
                                    kind: MirProviderKind::Package,
                                    module: vec![mod_sym],
                                    name: write_partial_sym,
                                }),
                                args: vec![MirOperand::Constant(MirConstant::String(msg_sym))],
                                return_ty: MirType::semantic(void_ty),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Provider(MirProvider {
                                    kind: MirProviderKind::Package,
                                    module: vec![mod_sym],
                                    name: warn_line_sym,
                                }),
                                args: vec![MirOperand::Constant(MirConstant::String(msg_sym))],
                                return_ty: MirType::semantic(void_ty),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Provider(MirProvider {
                                    kind: MirProviderKind::Package,
                                    module: vec![mod_sym],
                                    name: debug_line_sym,
                                }),
                                args: vec![MirOperand::Constant(MirConstant::String(msg_sym))],
                                return_ty: MirType::semantic(void_ty),
                            },
                        },
                        span: span(),
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: span(),
                },
            }],
        )],
    };

    let lir = lower_checked(&mir, &types, &interner);
    let imports = import_names(&lir);
    assert!(imports.contains(&SYMBOL_PROVIDER_CALL));
    assert!(imports.contains(&SYMBOL_TEXT_CONCAT));
    assert!(data_contains_bytes(&lir, b"consolum:dic"));
    assert!(data_contains_bytes(&lir, b"consolum:mone"));
    assert!(data_contains_bytes(&lir, b"\n"));
    assert!(data_contains_bytes(&lir, b"hello"));

    // Verify executed LIR oracle behavior: newline appended on print/warn_line/debug_line,
    // raw text on write_partial.
    let mut host = ProviderOracleHost::new(vec![]);
    let checked = validate(&lir).expect("LIR validates");
    let out = radix_lir_oracle::run(&checked, radix_lir::FuncId(0), &[Scalar::Ptr(0)], &mut host)
        .expect("console oracle run");
    assert!(matches!(out, radix_lir_oracle::Outcome::Returned(_)));
    assert_eq!(host.stdout, vec!["hello\n", "hello"]);
    assert_eq!(host.stderr, vec!["hello\n", "hello\n"]);

    // Non-existent console op names must refuse explicitly.
    for bogus in ["write", "warn", "error", "debug"] {
        let bogus_sym = interner.intern(bogus);
        let bogus_mir = MirProgram {
            functions: vec![make_fn(
                Some(fn_name),
                void_ty,
                vec![],
                vec![MirBlock {
                    id: MirBlockId(0),
                    span: span(),
                    statements: vec![MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Provider(MirProvider {
                                    kind: MirProviderKind::Package,
                                    module: vec![mod_sym],
                                    name: bogus_sym,
                                }),
                                args: vec![MirOperand::Constant(MirConstant::String(msg_sym))],
                                return_ty: MirType::semantic(void_ty),
                            },
                        },
                        span: span(),
                    }],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: span(),
                    },
                }],
            )],
        };
        let ctx = empty_ctx(&types, &interner);
        let validated = ValidatedMir::new(bogus_mir, ctx).expect("MIR validates");
        let err = lower_program(&validated).expect_err("non-existent console op must refuse");
        assert!(matches!(
            err,
            LowerError::Unsupported {
                feature: "runtime-call-provider",
                ..
            }
        ));
    }
}

#[test]
fn norma_fs_process_time_random_and_db_providers_lower_to_leaf_routes() {
    let types = TypeTable::new();
    let void_ty = types.primitive(Primitive::Void);
    let str_ty = types.primitive(Primitive::String);
    let bool_ty = types.primitive(Primitive::Bool);
    let int_ty = types.primitive(Primitive::Int);
    let mut interner = Interner::new();
    let fs_mod = interner.intern("norma:fs");
    let proc_mod = interner.intern("norma:process");
    let time_mod = interner.intern("norma:time");
    let rand_mod = interner.intern("norma:random");
    let db_mod = interner.intern("norma:db");
    let write_fn = interner.intern("write_file");
    let read_fn = interner.intern("read_file");
    let exists_fn = interner.intern("exists");
    let cwd_fn = interner.intern("cwd");
    let mono_fn = interner.intern("monotonic");
    let uuid_fn = interner.intern("uuid");
    let exec_fn = interner.intern("execute");
    let path_lit = interner.intern("\"/tmp/test.txt\"");
    let data_lit = interner.intern("\"ok\"");
    let sql_lit = interner.intern("\"SELECT 1\"");

    let mir = MirProgram {
        functions: vec![make_fn(
            None,
            int_ty,
            vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: MirType::semantic(str_ty),
                    mutable: true,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: MirType::semantic(bool_ty),
                    mutable: true,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: None,
                    ty: MirType::semantic(int_ty),
                    mutable: true,
                    span: span(),
                },
            ],
            vec![MirBlock {
                id: MirBlockId(0),
                span: span(),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Provider(MirProvider {
                                    kind: MirProviderKind::Package,
                                    module: vec![fs_mod],
                                    name: write_fn,
                                }),
                                args: vec![
                                    MirOperand::Constant(MirConstant::String(path_lit)),
                                    MirOperand::Constant(MirConstant::String(data_lit)),
                                ],
                                return_ty: MirType::semantic(void_ty),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(0))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Provider(MirProvider {
                                    kind: MirProviderKind::Package,
                                    module: vec![fs_mod],
                                    name: read_fn,
                                }),
                                args: vec![MirOperand::Constant(MirConstant::String(path_lit))],
                                return_ty: MirType::semantic(str_ty),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(1))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Provider(MirProvider {
                                    kind: MirProviderKind::Package,
                                    module: vec![fs_mod],
                                    name: exists_fn,
                                }),
                                args: vec![MirOperand::Constant(MirConstant::String(path_lit))],
                                return_ty: MirType::semantic(bool_ty),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(0))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Provider(MirProvider {
                                    kind: MirProviderKind::Package,
                                    module: vec![proc_mod],
                                    name: cwd_fn,
                                }),
                                args: vec![],
                                return_ty: MirType::semantic(str_ty),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(2))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Provider(MirProvider {
                                    kind: MirProviderKind::Package,
                                    module: vec![time_mod],
                                    name: mono_fn,
                                }),
                                args: vec![],
                                return_ty: MirType::semantic(int_ty),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(0))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Provider(MirProvider {
                                    kind: MirProviderKind::Package,
                                    module: vec![rand_mod],
                                    name: uuid_fn,
                                }),
                                args: vec![],
                                return_ty: MirType::semantic(str_ty),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(2))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Provider(MirProvider {
                                    kind: MirProviderKind::Package,
                                    module: vec![db_mod],
                                    name: exec_fn,
                                }),
                                args: vec![MirOperand::Constant(MirConstant::String(sql_lit))],
                                return_ty: MirType::semantic(int_ty),
                            },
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
            }],
        )],
    };

    let lir = lower_checked(&mir, &types, &interner);
    let imports = import_names(&lir);
    assert!(imports.contains(&SYMBOL_PROVIDER_CALL));
    assert!(imports.contains(&SYMBOL_PROVIDER_CALL_TEXT_OR));
    assert!(imports.contains(&SYMBOL_PROVIDER_CALL_I1_OR));
    assert!(imports.contains(&SYMBOL_PROVIDER_CALL_I64_OR));
    for route in [
        b"solum:scribe".as_slice(),
        b"solum:lege",
        b"solum:exstat",
        b"processus:sedes",
        b"tempus:monotonicum",
        b"aleator:uuid",
        b"db:execute",
    ] {
        assert!(
            data_contains_bytes(&lir, route),
            "missing route data {:?}",
            std::str::from_utf8(route)
        );
    }
}

#[test]
fn main_args_and_list_of_strings_lower_to_arguments_import() {
    let mut types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let str_list_ty = types.intern(Type::Array(str_ty));
    let mut interner = Interner::new();
    let proc_mod = interner.intern("processus");
    let argv_sym = interner.intern("argv");
    let lit = interner.intern("fallback");

    let mir = MirProgram {
        functions: vec![make_fn(
            None,
            int_ty,
            vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: MirType::semantic(str_list_ty),
                    mutable: true,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: MirType::semantic(str_list_ty),
                    mutable: true,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: None,
                    ty: MirType::semantic(int_ty),
                    mutable: true,
                    span: span(),
                },
            ],
            vec![MirBlock {
                id: MirBlockId(0),
                span: span(),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(0))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Provider(MirProvider {
                                    kind: MirProviderKind::Kernel(KernelModule::Process),
                                    module: vec![proc_mod],
                                    name: argv_sym,
                                }),
                                args: vec![],
                                return_ty: MirType::semantic(str_list_ty),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(1)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Array,
                                fields: MirAggregateFields::Ordered(vec![
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::String(lit),
                                    )),
                                ]),
                                ty: MirType::semantic(str_list_ty),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(2))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Length),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                return_ty: MirType::semantic(int_ty),
                            },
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
            }],
        )],
    };

    let lir = lower_checked(&mir, &types, &interner);
    let imports = import_names(&lir);
    assert!(imports.contains(&SYMBOL_ARGUMENTS));
    assert!(data_contains_bytes(&lir, b"fallback"));

    // Executed LIR oracle parity: exact argv length returned.
    let mut host = ProviderOracleHost::new(vec!["one".into(), "two".into(), "three".into()]);
    let checked = validate(&lir).expect("LIR validates");
    let out = radix_lir_oracle::run(&checked, radix_lir::FuncId(0), &[Scalar::Ptr(0)], &mut host)
        .expect("argv oracle run");
    assert_eq!(
        out,
        radix_lir_oracle::Outcome::Returned(vec![Scalar::I64(3)])
    );
}

#[test]
fn cli_dispatch_entry_record_and_subcommand_record_lower_cleanly() {
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let float_ty = types.primitive(Primitive::Float);
    let bool_ty = types.primitive(Primitive::Bool);
    let str_ty = types.primitive(Primitive::String);
    let bytes_ty = types.primitive(Primitive::Bytes);
    let opt_int_ty = types.intern(Type::Option(int_ty));
    let str_list_ty = types.intern(Type::Array(str_ty));

    let mut interner = Interner::new();
    let f_count = interner.intern("count");
    let f_name = interner.intern("name");
    let f_ratio = interner.intern("ratio");
    let f_raw = interner.intern("raw");
    let f_rest = interner.intern("rest");
    let f_verbose = interner.intern("verbose");

    let mut fields_map = std::collections::HashMap::default();
    fields_map.insert(f_count, opt_int_ty);
    fields_map.insert(f_name, str_ty);
    fields_map.insert(f_ratio, float_ty);
    fields_map.insert(f_raw, bytes_ty);
    fields_map.insert(f_rest, str_list_ty);
    fields_map.insert(f_verbose, bool_ty);
    let record_ty = types.intern(Type::Record(fields_map));

    let mut rec_desc = String::new();
    for field in [
        Field {
            name: "count",
            kind: Kind::Int,
            source: Source::Option {
                short: "n",
                long: "count",
                flag: false,
            },
            default: None,
        },
        Field {
            name: "name",
            kind: Kind::Text,
            source: Source::Operand { rest: false },
            default: None,
        },
        Field {
            name: "ratio",
            kind: Kind::Float,
            source: Source::Option {
                short: "r",
                long: "ratio",
                flag: false,
            },
            default: Some("1.5"),
        },
        Field {
            name: "raw",
            kind: Kind::Bytes,
            source: Source::Option {
                short: "b",
                long: "raw",
                flag: false,
            },
            default: Some("ok"),
        },
        Field {
            name: "rest",
            kind: Kind::Text,
            source: Source::Operand { rest: true },
            default: None,
        },
        Field {
            name: "verbose",
            kind: Kind::Bool,
            source: Source::Option {
                short: "v",
                long: "verbose",
                flag: true,
            },
            default: Some("false"),
        },
    ] {
        field.encode(&mut rec_desc);
    }
    let mut dispatch_desc = String::new();
    encode_native_dispatch(&mut dispatch_desc, "", [&["run"][..], &["help"][..]]);

    let dispatch_sym = interner.intern(radix_runtime_contract::clif_cli::DISPATCH_PROVIDER);
    let record_sym = interner.intern(radix_runtime_contract::clif_cli::RECORD_PROVIDER);
    let sub_sym = interner.intern(radix_runtime_contract::clif_cli::SUBCOMMAND_RECORD_PROVIDER);
    let rec_desc_sym = interner.intern(&rec_desc);
    let dispatch_desc_sym = interner.intern(&dispatch_desc);

    let mir = MirProgram {
        functions: vec![make_fn(
            None,
            int_ty,
            vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: MirType::semantic(int_ty),
                    mutable: true,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: MirType::semantic(record_ty),
                    mutable: true,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: None,
                    ty: MirType::semantic(record_ty),
                    mutable: true,
                    span: span(),
                },
            ],
            vec![MirBlock {
                id: MirBlockId(0),
                span: span(),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(0))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Provider(MirProvider {
                                    kind: MirProviderKind::Kernel(KernelModule::Process),
                                    module: vec![],
                                    name: dispatch_sym,
                                }),
                                args: vec![MirOperand::Constant(MirConstant::String(
                                    dispatch_desc_sym,
                                ))],
                                return_ty: MirType::semantic(int_ty),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(1))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Provider(MirProvider {
                                    kind: MirProviderKind::Kernel(KernelModule::Process),
                                    module: vec![],
                                    name: record_sym,
                                }),
                                args: vec![MirOperand::Constant(MirConstant::String(rec_desc_sym))],
                                return_ty: MirType::semantic(record_ty),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(2))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Provider(MirProvider {
                                    kind: MirProviderKind::Kernel(KernelModule::Process),
                                    module: vec![],
                                    name: sub_sym,
                                }),
                                args: vec![MirOperand::Constant(MirConstant::String(rec_desc_sym))],
                                return_ty: MirType::semantic(record_ty),
                            },
                        },
                        span: span(),
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    )))),
                    span: span(),
                },
            }],
        )],
    };

    let lir = lower_checked(&mir, &types, &interner);
    let imports = import_names(&lir);
    for sym in [
        SYMBOL_CLI_DISPATCH,
        SYMBOL_CLI_ENTRY_RECORD,
        SYMBOL_CLI_SUBCOMMAND_RECORD,
        SYMBOL_CLI_RECORD_FIELD_BITS,
        SYMBOL_CLI_RECORD_FIELD_OPT_TAG,
        SYMBOL_CLI_RECORD_FIELD_OPT_BITS,
        SYMBOL_CLI_RECORD_FIELD_BYTES,
        SYMBOL_CLI_RECORD_FIELD_ARRAY,
    ] {
        assert!(imports.contains(&sym), "missing import {sym}");
    }
    assert!(data_contains_bytes(&lir, dispatch_desc.as_bytes()));
    assert!(data_contains_bytes(&lir, rec_desc.as_bytes()));

    // Executed LIR oracle parity: cli:dispatch + record unpacking run cleanly.
    let mut host = ProviderOracleHost::new(vec!["run".into(), "--count=7".into(), "hello".into()]);
    let checked = validate(&lir).expect("LIR validates");
    let out = radix_lir_oracle::run(&checked, radix_lir::FuncId(0), &[Scalar::Ptr(0)], &mut host)
        .expect("cli oracle run");
    assert_eq!(
        out,
        radix_lir_oracle::Outcome::Returned(vec![Scalar::I64(0)])
    );
}

#[test]
fn unlinked_pure_faber_provider_refuses_explicitly_with_route_name() {
    let types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let mut interner = Interner::new();
    let json_mod = interner.intern("norma:json");
    let parse_sym = interner.intern("parse");
    let raw = interner.intern("\"{}\"");

    let mir = MirProgram {
        functions: vec![make_fn(
            None,
            str_ty,
            vec![MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: MirType::semantic(str_ty),
                mutable: true,
                span: span(),
            }],
            vec![MirBlock {
                id: MirBlockId(0),
                span: span(),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Provider(MirProvider {
                                kind: MirProviderKind::Package,
                                module: vec![json_mod],
                                name: parse_sym,
                            }),
                            args: vec![MirOperand::Constant(MirConstant::String(raw))],
                            return_ty: MirType::semantic(str_ty),
                        },
                    },
                    span: span(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    )))),
                    span: span(),
                },
            }],
        )],
    };

    let ctx = empty_ctx(&types, &interner);
    let validated = ValidatedMir::new(mir, ctx).expect("MIR validates");
    let err = lower_program(&validated).expect_err("unlinked norma:json must refuse");
    assert!(matches!(
        err,
        LowerError::Unsupported {
            feature: "runtime-call-provider",
            context,
        } if context.contains("norma:json::parse")
    ));
}

#[test]
fn panic_on_union_fault_and_bounded_string_and_channel_scalar_lower_cleanly() {
    let mut types = TypeTable::new();
    let void_ty = types.primitive(Primitive::Void);
    let never_ty = types.primitive(Primitive::Never);
    let bool_ty = types.primitive(Primitive::Bool);
    let str_ty = types.primitive(Primitive::String);
    let cap_id = types.intern_index(radix_types::IndexExpr::Literal(64));
    let bounded_str = types.intern(Type::BoundedString { capacity: cap_id });
    let variant_def = radix_hir::DefId(9001);
    let fault_struct = types.intern(Type::Struct(variant_def));
    let union_ty = types.intern(Type::Union(vec![fault_struct]));

    let mut interner = Interner::new();
    let path_field = interner.intern("path");
    let route = interner.intern("consolum:desinit");

    let mut ctx = empty_ctx(&types, &interner);
    ctx.struct_field_order.insert(variant_def, vec![path_field]);
    let mut sf = std::collections::HashMap::default();
    sf.insert(path_field, MirType::semantic(str_ty));
    ctx.struct_fields.insert(variant_def, sf);
    ctx.display_names.insert(variant_def, "NotFound".to_owned());

    let mir = MirProgram {
        functions: vec![make_fn(
            None,
            void_ty,
            vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: MirType::semantic(union_ty),
                    mutable: true,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: MirType::semantic(bounded_str),
                    mutable: true,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: None,
                    ty: MirType::semantic(str_ty),
                    mutable: true,
                    span: span(),
                },
                MirLocal {
                    id: MirLocalId(3),
                    name: None,
                    ty: MirType::semantic(bool_ty),
                    mutable: true,
                    span: span(),
                },
            ],
            vec![MirBlock {
                id: MirBlockId(0),
                span: span(),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(2))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::ChannelOpen,
                                args: vec![MirOperand::Constant(MirConstant::String(route))],
                                return_ty: MirType::semantic(str_ty),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(3))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Convert(radix_mir::MirConversion {
                                    store: None,
                                    flavor: radix_mir::MirConversionFlavor::Cast,
                                    source_ty: MirType::semantic(str_ty),
                                    target_ty: MirType::semantic(bool_ty),
                                    params: vec![],
                                    recovery: None,
                                    recovery_block: None,
                                    struct_defaults: vec![],
                                }),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                                return_ty: MirType::semantic(bool_ty),
                            },
                        },
                        span: span(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Panic,
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                return_ty: MirType::semantic(never_ty),
                            },
                        },
                        span: span(),
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: span(),
                },
            }],
        )],
    };

    let validated = ValidatedMir::new(mir, ctx).expect("MIR validates");
    let lir = lower_program(&validated).expect("LIR lowering should succeed");
    validate(&lir).expect("LIR validates");
    assert!(data_contains_bytes(&lir, b"NotFound"));
    let imports = import_names(&lir);
    assert!(imports.contains(&radix_abi::SYMBOL_SERMO_MATERIALIZE_VALOR));
    assert!(imports.contains(&radix_abi::SYMBOL_VALOR_GET_I1_OR));
    assert!(imports.contains(&radix_abi::SYMBOL_TRAP));
}

use radix_lir::TrapKind;
use radix_lir::semantics::Scalar;
use radix_lir_oracle::{OracleMemory, RuntimeHost};

struct ProviderOracleHost {
    argv: Vec<String>,
    stdout: Vec<String>,
    stderr: Vec<String>,
    arrays: Vec<Vec<u64>>,
    texts: Vec<String>,
    fail_routes: bool,
}

impl ProviderOracleHost {
    fn new(argv: Vec<String>) -> Self {
        Self {
            argv,
            stdout: vec![],
            stderr: vec![],
            arrays: vec![],
            texts: vec![],
            fail_routes: false,
        }
    }

    fn alloc_text(&mut self, mem: &mut OracleMemory, s: &str) -> u64 {
        let len = i64::try_from(s.len()).unwrap_or(0);
        let mut buf = Vec::with_capacity(8 + s.len());
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
        self.texts.push(s.to_owned());
        let addr = mem.alloc_bytes(buf.len(), 8);
        mem.write(addr, &buf).expect("write text");
        addr
    }

    fn read_text(mem: &OracleMemory, ptr: u64) -> String {
        let lb = mem.read(ptr, 8).expect("read text len");
        let len = i64::from_le_bytes(lb.try_into().expect("8 bytes"));
        if len <= 0 {
            return String::new();
        }
        let raw = mem
            .read(ptr + 8, usize::try_from(len).expect("len"))
            .expect("read text bytes");
        String::from_utf8(raw.to_vec()).expect("utf8")
    }

    fn as_u64(s: Scalar) -> u64 {
        match s {
            Scalar::Ptr(p) => p,
            Scalar::I64(n) => n.cast_unsigned(),
            other => panic!("unexpected scalar {other:?}"),
        }
    }
}

impl RuntimeHost for ProviderOracleHost {
    fn call_import(
        &mut self,
        import: &radix_lir::Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        let args = &args[1..];
        match import.name.as_str() {
            radix_abi::SYMBOL_ARRAY_NEW => {
                let id = self.arrays.len() as u64 + 1;
                self.arrays.push(vec![]);
                Ok(Some(Scalar::Ptr(id)))
            }
            radix_abi::SYMBOL_ARRAY_PUSH => {
                let h = usize::try_from(Self::as_u64(args[0]) - 1).expect("arr id");
                self.arrays[h].push(Self::as_u64(args[1]));
                Ok(Some(args[0]))
            }
            radix_abi::SYMBOL_ARRAY_LENGTH => {
                let h = usize::try_from(Self::as_u64(args[0]) - 1).expect("arr id");
                Ok(Some(Scalar::I64(self.arrays[h].len() as i64)))
            }
            radix_abi::SYMBOL_TEXT_CONCAT => {
                let a = Self::read_text(mem, Self::as_u64(args[0]));
                let b = Self::read_text(mem, Self::as_u64(args[1]));
                let p = self.alloc_text(mem, &format!("{a}{b}"));
                Ok(Some(Scalar::Ptr(p)))
            }
            radix_abi::SYMBOL_VALOR_TEXT => Ok(Some(args[0])),
            radix_abi::SYMBOL_ARGUMENTS => {
                let mut items = vec![];
                for arg in &self.argv.clone() {
                    items.push(self.alloc_text(mem, arg));
                }
                let id = self.arrays.len() as u64 + 1;
                self.arrays.push(items);
                Ok(Some(Scalar::Ptr(id)))
            }
            radix_abi::SYMBOL_CLI_DISPATCH => Ok(Some(Scalar::I64(0))),
            radix_abi::SYMBOL_CLI_ENTRY_RECORD | radix_abi::SYMBOL_CLI_SUBCOMMAND_RECORD => {
                Ok(Some(Scalar::Ptr(0x1000)))
            }
            radix_abi::SYMBOL_CLI_RECORD_FIELD_BITS => Ok(Some(Scalar::I64(0))),
            radix_abi::SYMBOL_CLI_RECORD_FIELD_OPT_TAG => Ok(Some(Scalar::I32(-1))),
            radix_abi::SYMBOL_CLI_RECORD_FIELD_OPT_BITS => Ok(Some(Scalar::I64(0))),
            radix_abi::SYMBOL_CLI_RECORD_FIELD_BYTES => {
                let p = self.alloc_text(mem, "ok");
                Ok(Some(Scalar::Ptr(p)))
            }
            radix_abi::SYMBOL_CLI_RECORD_FIELD_ARRAY => {
                let id = self.arrays.len() as u64 + 1;
                self.arrays.push(vec![]);
                Ok(Some(Scalar::Ptr(id)))
            }
            radix_abi::SYMBOL_PROVIDER_CALL => {
                if self.fail_routes {
                    return Err(TrapKind::ProgramLogic);
                }
                let route = Self::read_text(mem, Self::as_u64(args[0]));
                let h = usize::try_from(Self::as_u64(args[1]) - 1).expect("arr id");
                let msg = self.arrays[h]
                    .first()
                    .map(|p| Self::read_text(mem, *p))
                    .unwrap_or_default();
                match route.as_str() {
                    "consolum:dic" => self.stdout.push(msg),
                    "consolum:mone" => self.stderr.push(msg),
                    _ => {}
                }
                Ok(Some(Scalar::Ptr(0)))
            }
            radix_abi::SYMBOL_PROVIDER_CALL_TEXT_OR => {
                if self.fail_routes {
                    return Err(TrapKind::ProgramLogic);
                }
                let p = self.alloc_text(mem, "ok");
                Ok(Some(Scalar::Ptr(p)))
            }
            radix_abi::SYMBOL_PROVIDER_CALL_I64_OR => {
                if self.fail_routes {
                    return Err(TrapKind::ProgramLogic);
                }
                Ok(Some(Scalar::I64(123)))
            }
            radix_abi::SYMBOL_PROVIDER_CALL_I1_OR => {
                if self.fail_routes {
                    return Err(TrapKind::ProgramLogic);
                }
                Ok(Some(Scalar::I8(1)))
            }
            _ => panic!("unexpected import {}", import.name),
        }
    }
}

#[test]
fn provider_fault_traps_instead_of_returning_fallback() {
    let types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let mut interner = Interner::new();
    let time_mod = interner.intern("norma:time");
    let mono_fn = interner.intern("monotonic");

    let mir = MirProgram {
        functions: vec![make_fn(
            None,
            int_ty,
            vec![MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: MirType::semantic(int_ty),
                mutable: true,
                span: span(),
            }],
            vec![MirBlock {
                id: MirBlockId(0),
                span: span(),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Provider(MirProvider {
                                kind: MirProviderKind::Package,
                                module: vec![time_mod],
                                name: mono_fn,
                            }),
                            args: vec![],
                            return_ty: MirType::semantic(int_ty),
                        },
                    },
                    span: span(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    )))),
                    span: span(),
                },
            }],
        )],
    };

    let lir = lower_checked(&mir, &types, &interner);
    let mut host = ProviderOracleHost::new(vec![]);
    host.fail_routes = true;
    let checked = validate(&lir).expect("LIR validates");
    let out = radix_lir_oracle::run(&checked, radix_lir::FuncId(0), &[Scalar::Ptr(0)], &mut host)
        .expect("oracle run");
    assert!(matches!(
        out,
        radix_lir_oracle::Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            ..
        }
    ));
}

#[test]
fn cli_optional_byte_list_option_and_rest_lower_to_record_field_array() {
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let byte_list_ty = types.octeti_list();
    let opt_byte_list_ty = types.intern(Type::Option(byte_list_ty));
    let nested_byte_list_ty = types.intern(Type::Array(byte_list_ty));

    let mut interner = Interner::new();
    let f_payload = interner.intern("payload");
    let f_data = interner.intern("data");

    let mut fields_map = std::collections::HashMap::default();
    fields_map.insert(f_payload, opt_byte_list_ty);
    fields_map.insert(f_data, nested_byte_list_ty);
    let record_ty = types.intern(Type::Record(fields_map));

    let mut rec_desc = String::new();
    for field in [
        Field {
            name: "payload",
            kind: Kind::Bytes,
            source: Source::Option {
                short: "",
                long: "payload",
                flag: false,
            },
            default: None,
        },
        Field {
            name: "data",
            kind: Kind::Bytes,
            source: Source::Operand { rest: true },
            default: None,
        },
    ] {
        field.encode(&mut rec_desc);
    }

    let record_sym = interner.intern(radix_runtime_contract::clif_cli::RECORD_PROVIDER);
    let rec_desc_sym = interner.intern(&rec_desc);

    let mir = MirProgram {
        functions: vec![make_fn(
            None,
            int_ty,
            vec![MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: MirType::semantic(record_ty),
                mutable: true,
                span: span(),
            }],
            vec![MirBlock {
                id: MirBlockId(0),
                span: span(),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Provider(MirProvider {
                                kind: MirProviderKind::Kernel(KernelModule::Process),
                                module: vec![],
                                name: record_sym,
                            }),
                            args: vec![MirOperand::Constant(MirConstant::String(rec_desc_sym))],
                            return_ty: MirType::semantic(record_ty),
                        },
                    },
                    span: span(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        0,
                    )))),
                    span: span(),
                },
            }],
        )],
    };

    let lir = lower_checked(&mir, &types, &interner);
    let imports = import_names(&lir);
    assert!(
        imports.contains(&SYMBOL_CLI_RECORD_FIELD_OPT_TAG),
        "optional list<b8> must check opt_tag: {imports:?}"
    );
    assert!(
        imports.contains(&SYMBOL_CLI_RECORD_FIELD_ARRAY),
        "optional/nested list<b8> must unpack via cli_record_field_array: {imports:?}"
    );
}

#[test]
fn async_fs_and_extended_norma_provider_routes_match_leaf_registry() {
    let types = TypeTable::new();
    let void_ty = types.primitive(Primitive::Void);
    let str_ty = types.primitive(Primitive::String);
    let bool_ty = types.primitive(Primitive::Bool);
    let int_ty = types.primitive(Primitive::Int);
    let val_ty = types.primitive(Primitive::Value);
    let mut interner = Interner::new();
    let arg_lit = interner.intern("\"/tmp/sample\"");

    let lower_single_call = |module: &str,
                             op: &str,
                             ret_ty: TypeId,
                             with_arg: bool,
                             interner: &mut Interner|
     -> Result<radix_lir::Program, LowerError> {
        let mod_sym = interner.intern(module);
        let op_sym = interner.intern(op);
        let dst = (ret_ty != void_ty).then(|| MirPlace::local(MirLocalId(0)));
        let locals = if dst.is_some() {
            vec![MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: MirType::semantic(ret_ty),
                mutable: true,
                span: span(),
            }]
        } else {
            vec![]
        };
        let args = if with_arg {
            vec![MirOperand::Constant(MirConstant::String(arg_lit))]
        } else {
            vec![]
        };
        let term = if dst.is_some() {
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0)))))
        } else {
            MirTerminatorKind::Return(None)
        };
        let mir = MirProgram {
            functions: vec![make_fn(
                None,
                ret_ty,
                locals,
                vec![MirBlock {
                    id: MirBlockId(0),
                    span: span(),
                    statements: vec![MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: dst,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Provider(MirProvider {
                                    kind: MirProviderKind::Package,
                                    module: vec![mod_sym],
                                    name: op_sym,
                                }),
                                args,
                                return_ty: MirType::semantic(ret_ty),
                            },
                        },
                        span: span(),
                    }],
                    terminator: MirTerminator {
                        kind: term,
                        span: span(),
                    },
                }],
            )],
        };
        let ctx = empty_ctx(&types, interner);
        let validated = ValidatedMir::new(mir, ctx).expect("MIR should validate");
        let lir = lower_program(&validated)?;
        validate(&lir).expect("LIR should validate");
        Ok(lir)
    };

    // Issue #1005: async fs routes match Norma's distinct leaf route identities.
    for (op, expected, unexpected, ret_ty) in [
        (
            "read_bytes_async",
            b"solum:hauriet".as_slice(),
            Some(b"solum:hauri".as_slice()),
            val_ty,
        ),
        (
            "read_lines_async",
            b"solum:carpiet",
            Some(b"solum:carpe"),
            val_ty,
        ),
        (
            "write_file_async",
            b"solum:scribet",
            Some(b"solum:scribe"),
            void_ty,
        ),
        ("read_file_async", b"solum:lege", None, str_ty),
        ("write_bytes_async", b"solum:funde", None, void_ty),
    ] {
        let lir = lower_single_call("norma:fs", op, ret_ty, true, &mut interner)
            .unwrap_or_else(|err| panic!("norma:fs::{op} failed to lower: {err:?}"));
        assert!(
            data_contains_bytes(&lir, expected),
            "norma:fs::{op} missing route {:?}",
            std::str::from_utf8(expected)
        );
        if let Some(bad) = unexpected {
            assert!(
                !data_contains_bytes(&lir, bad),
                "norma:fs::{op} must not lower to sync route {:?}",
                std::str::from_utf8(bad)
            );
        }
    }

    // Issue #1006 §1: 18 Fs rows and 3 Process rows with leaf-level return shapes.
    let expected_imports = [
        (void_ty, SYMBOL_PROVIDER_CALL),
        (val_ty, SYMBOL_PROVIDER_CALL),
        (str_ty, SYMBOL_PROVIDER_CALL_TEXT_OR),
        (bool_ty, SYMBOL_PROVIDER_CALL_I1_OR),
        (int_ty, SYMBOL_PROVIDER_CALL_I64_OR),
    ];
    let cases: &[(&str, &str, &str, TypeId, bool)] = &[
        ("norma:fs", "stat", "solum:status", val_ty, true),
        ("norma:fs", "stat_async", "solum:status_async", val_ty, true),
        ("norma:fs", "is_readable", "solum:legibilene", bool_ty, true),
        ("norma:fs", "is_symlink", "solum:vinculumne", bool_ty, true),
        ("norma:fs", "byte_length", "solum:mensura", int_ty, true),
        ("norma:fs", "mode", "solum:modus", int_ty, true),
        ("norma:fs", "read_link", "solum:sequere", str_ty, true),
        (
            "norma:fs",
            "read_link_async",
            "solum:sequetur",
            str_ty,
            true,
        ),
        ("norma:fs", "create_link", "solum:vincula", void_ty, true),
        ("norma:fs", "delete", "solum:dele", void_ty, true),
        ("norma:fs", "delete_async", "solum:delet", void_ty, true),
        ("norma:fs", "copy", "solum:copy", void_ty, true),
        ("norma:fs", "copy_async", "solum:copy_async", void_ty, true),
        ("norma:fs", "rename", "solum:renomina", void_ty, true),
        (
            "norma:fs",
            "rename_async",
            "solum:renominabit",
            void_ty,
            true,
        ),
        ("norma:fs", "touch", "solum:tange", void_ty, true),
        ("norma:fs", "touch_async", "solum:tanget", void_ty, true),
        ("norma:fs", "set_mode", "solum:modum", void_ty, true),
        ("norma:process", "spawn", "processus:genera", int_ty, false),
        (
            "norma:process",
            "spawn_with",
            "processus:genera",
            int_ty,
            false,
        ),
        (
            "norma:process",
            "capture_with",
            "processus:captura",
            val_ty,
            false,
        ),
        // Issue #1006 §2: all 20 Http identity routes across all 4 admitted module heads.
        ("norma:http", "agent", "http:agent", int_ty, false),
        ("norma:http", "get", "http:get", val_ty, true),
        ("norma:http", "delete", "http:delete", val_ty, true),
        ("norma:http", "post", "http:post", val_ty, true),
        ("norma:http", "put", "http:put", val_ty, true),
        ("norma:http", "patch", "http:patch", val_ty, true),
        ("http", "request", "http:request", val_ty, true),
        (
            "norma:http/client",
            "request_open",
            "http:request_open",
            val_ty,
            true,
        ),
        ("norma:http/client", "read", "http:read", val_ty, false),
        (
            "norma:http/client",
            "request_send",
            "http:request_send",
            int_ty,
            false,
        ),
        (
            "norma:http/client",
            "request_head",
            "http:request_head",
            val_ty,
            false,
        ),
        ("norma:http/server", "listen", "http:listen", int_ty, false),
        (
            "norma:http/server",
            "listen_tls",
            "http:listen_tls",
            int_ty,
            false,
        ),
        ("norma:http/server", "accept", "http:accept", val_ty, false),
        (
            "norma:http/server",
            "respond",
            "http:respond",
            void_ty,
            false,
        ),
        (
            "norma:http/server",
            "respond_open",
            "http:respond_open",
            int_ty,
            false,
        ),
        (
            "norma:http/server",
            "respond_chunk",
            "http:respond_chunk",
            void_ty,
            false,
        ),
        (
            "norma:http/server",
            "respond_finish",
            "http:respond_finish",
            void_ty,
            false,
        ),
        ("norma:http/client", "stop", "http:stop", void_ty, false),
        ("norma:http/server", "port", "http:port", int_ty, false),
    ];
    for &(module, op, route, ret_ty, with_arg) in cases {
        let lir = lower_single_call(module, op, ret_ty, with_arg, &mut interner)
            .unwrap_or_else(|err| panic!("{module}::{op} failed to lower: {err:?}"));
        assert!(
            data_contains_bytes(&lir, route.as_bytes()),
            "{module}::{op} missing route {route}"
        );
        let imports = import_names(&lir);
        let needed_import = expected_imports
            .iter()
            .find(|(ty, _)| *ty == ret_ty)
            .map(|(_, sym)| *sym)
            .expect("mapped import");
        assert!(
            imports.contains(&needed_import),
            "{module}::{op} missing import {needed_import}: {imports:?}"
        );
    }

    // Issue #1006 §3: crypto, toml, and json stay fail-closed with explicit route names.
    for (module, op, expected_route) in [
        ("norma:crypto", "digest", "norma:crypto::digest"),
        ("norma:toml", "parse", "norma:toml::parse"),
        ("norma:json", "parse", "norma:json::parse"),
    ] {
        let err = lower_single_call(module, op, str_ty, true, &mut interner)
            .expect_err(&format!("{expected_route} must refuse"));
        assert!(
            matches!(
                err,
                LowerError::Unsupported {
                    feature: "runtime-call-provider",
                    ref context,
                } if context.contains(expected_route)
            ),
            "unexpected error for {expected_route}: {err:?}"
        );
    }
}

fn lower_provider_call(
    kind: MirProviderKind,
    module: &[&str],
    op: &str,
    ret_ty: TypeId,
    arg_lit: Option<Symbol>,
    types: &TypeTable,
    interner: &mut Interner,
) -> Result<radix_lir::Program, LowerError> {
    let void_ty = types.primitive(Primitive::Void);
    let mod_syms = module.iter().map(|part| interner.intern(part)).collect();
    let op_sym = interner.intern(op);
    let dst = (ret_ty != void_ty).then(|| MirPlace::local(MirLocalId(0)));
    let locals = if dst.is_some() {
        vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: MirType::semantic(ret_ty),
            mutable: true,
            span: span(),
        }]
    } else {
        vec![]
    };
    let args = arg_lit
        .into_iter()
        .map(|sym| MirOperand::Constant(MirConstant::String(sym)))
        .collect();
    let term = if dst.is_some() {
        MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0)))))
    } else {
        MirTerminatorKind::Return(None)
    };
    let mir = MirProgram {
        functions: vec![make_fn(
            None,
            ret_ty,
            locals,
            vec![MirBlock {
                id: MirBlockId(0),
                span: span(),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: dst,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Provider(MirProvider {
                                kind,
                                module: mod_syms,
                                name: op_sym,
                            }),
                            args,
                            return_ty: MirType::semantic(ret_ty),
                        },
                    },
                    span: span(),
                }],
                terminator: MirTerminator {
                    kind: term,
                    span: span(),
                },
            }],
        )],
    };
    let ctx = empty_ctx(types, interner);
    let validated = ValidatedMir::new(mir, ctx).expect("MIR should validate");
    let lir = lower_program(&validated)?;
    validate(&lir).expect("LIR should validate");
    Ok(lir)
}

#[test]
fn stdlib_aliases_resolve_to_same_leaf_routes() {
    let types = TypeTable::new();
    let void_ty = types.primitive(Primitive::Void);
    let str_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let val_ty = types.primitive(Primitive::Value);

    for (module, operation, ret_ty, with_arg, expected_route, expected_newline) in [
        ("console", "print", void_ty, true, "consolum:dic", true),
        ("fs", "read_file", str_ty, true, "solum:lege", false),
        (
            "process",
            "argv",
            val_ty,
            false,
            "processus:argumenta",
            false,
        ),
        (
            "random",
            "random_int",
            int_ty,
            false,
            "aleator:sortire",
            false,
        ),
        ("time", "now", int_ty, false, "tempus:nunc", false),
        ("net", "connect", val_ty, true, "caelum:necte", false),
        ("http", "get", val_ty, true, "http:get", false),
        ("http/client", "read", val_ty, false, "http:read", false),
        ("http/server", "listen", int_ty, false, "http:listen", false),
        ("db", "execute", int_ty, true, "db:execute", false),
    ] {
        let mut interner = Interner::new();
        let name = interner.intern(operation);
        let arg_lit = with_arg.then(|| interner.intern("sample"));
        let norma_mod = format!("norma:{module}");
        let faber_mod = format!("faber:{module}");
        let norma = MirProvider {
            kind: MirProviderKind::Package,
            module: vec![interner.intern(&norma_mod)],
            name,
        };
        let faber = MirProvider {
            kind: MirProviderKind::Package,
            module: vec![interner.intern(&faber_mod)],
            name,
        };
        let a = super::resolve_leaf_route(&norma, &interner).unwrap();
        let b = super::resolve_leaf_route(&faber, &interner).unwrap();
        assert_eq!(
            (a.route.as_str(), a.append_newline),
            (expected_route, expected_newline)
        );
        assert_eq!(
            (b.route.as_str(), b.append_newline),
            (expected_route, expected_newline)
        );

        let norma_lir = lower_provider_call(
            MirProviderKind::Package,
            &[&norma_mod],
            operation,
            ret_ty,
            arg_lit,
            &types,
            &mut interner,
        )
        .unwrap_or_else(|err| panic!("{norma_mod}::{operation} failed to lower: {err:?}"));
        let faber_lir = lower_provider_call(
            MirProviderKind::Package,
            &[&faber_mod],
            operation,
            ret_ty,
            arg_lit,
            &types,
            &mut interner,
        )
        .unwrap_or_else(|err| panic!("{faber_mod}::{operation} failed to lower: {err:?}"));
        assert_eq!(
            norma_lir, faber_lir,
            "{norma_mod}::{operation} and {faber_mod}::{operation} emitted different LIR"
        );
    }
}

#[test]
fn bare_aliases_preserve_existing_routes_without_new_aliases() {
    let types = TypeTable::new();
    let void_ty = types.primitive(Primitive::Void);
    let fs_latin = radix_lexer::KeywordId::Solum.canonical_key();

    for (bare, canonical, op, expected_route) in [
        ("console", "norma:console", "print", "consolum:dic"),
        ("consolum", "norma:console", "print", "consolum:dic"),
        ("fs", "norma:fs", "exists", "solum:exstat"),
        (fs_latin, "norma:fs", "exists", "solum:exstat"),
        ("process", "norma:process", "cwd", "processus:sedes"),
        ("processus", "norma:process", "cwd", "processus:sedes"),
        ("random", "norma:random", "uuid", "aleator:uuid"),
        ("aleator", "norma:random", "uuid", "aleator:uuid"),
        ("time", "norma:time", "now", "tempus:nunc"),
        ("tempus", "norma:time", "now", "tempus:nunc"),
        ("net", "norma:net", "listen", "caelum:ausculta"),
        ("caelum", "norma:net", "listen", "caelum:ausculta"),
        ("http", "norma:http", "get", "http:get"),
        ("db", "norma:db", "execute", "db:execute"),
    ] {
        let mut interner = Interner::new();
        let name = interner.intern(op);
        let bare_provider = MirProvider {
            kind: MirProviderKind::Package,
            module: vec![interner.intern(bare)],
            name,
        };
        let canonical_provider = MirProvider {
            kind: MirProviderKind::Package,
            module: vec![interner.intern(canonical)],
            name,
        };
        let a = super::resolve_leaf_route(&bare_provider, &interner)
            .unwrap_or_else(|| panic!("bare alias {bare}::{op} should resolve"));
        let b = super::resolve_leaf_route(&canonical_provider, &interner)
            .unwrap_or_else(|| panic!("canonical provider {canonical}::{op} should resolve"));
        assert_eq!(a.route, expected_route);
        assert_eq!((a.route, a.append_newline), (b.route, b.append_newline));
    }

    // Bare nested HTTP paths and prefixed Latin names must remain rejected (no new aliases).
    for (module, op) in [
        ("http/client", "read"),
        ("http/server", "listen"),
        ("norma:consolum", "print"),
        ("faber:consolum", "print"),
        (&format!("norma:{fs_latin}"), "exists"),
        (&format!("faber:{fs_latin}"), "exists"),
        ("norma:processus", "cwd"),
        ("faber:processus", "cwd"),
        ("norma:aleator", "uuid"),
        ("faber:aleator", "uuid"),
        ("norma:tempus", "now"),
        ("faber:tempus", "now"),
        ("norma:caelum", "listen"),
        ("faber:caelum", "listen"),
    ] {
        let mut interner = Interner::new();
        let provider = MirProvider {
            kind: MirProviderKind::Package,
            module: vec![interner.intern(module)],
            name: interner.intern(op),
        };
        assert!(
            super::resolve_leaf_route(&provider, &interner).is_none(),
            "{module}::{op} must not become a new alias"
        );
        let expected_route = format!("package:{module}::{op}");
        let err = lower_provider_call(
            MirProviderKind::Package,
            &[module],
            op,
            void_ty,
            None,
            &types,
            &mut interner,
        )
        .expect_err(&format!("{module}::{op} must refuse"));
        assert!(
            matches!(
                err,
                LowerError::Unsupported {
                    feature: "runtime-call-provider",
                    ref context,
                } if context.contains(&expected_route)
            ),
            "unexpected error for {module}::{op}: {err:?}"
        );
    }
}

#[test]
fn provider_rejects_unsupported_submodules_unrelated_packages_and_preserves_kernel_kind() {
    let types = TypeTable::new();
    let void_ty = types.primitive(Primitive::Void);

    for (module, op) in [
        ("norma:http/other", "get"),
        ("faber:http/other", "get"),
        ("norma:http/client/extra", "read"),
        ("faber:http/client/extra", "read"),
        ("norma:fs/sub", "read_file"),
        ("faber:fs/sub", "read_file"),
        ("norma:console/sub", "print"),
        ("faber:console/sub", "print"),
        ("norma:", "print"),
        ("faber:", "print"),
        ("other:console", "print"),
        ("acme:fs", "read_file"),
        ("norma2:process", "cwd"),
        ("faberx:http", "get"),
        ("other:http/client", "read"),
        ("foo:db", "execute"),
        ("norma:norma:console", "print"),
        ("faber:norma:console", "print"),
        ("norma:faber:fs", "read_file"),
        ("", "print"),
    ] {
        let mut interner = Interner::new();
        let provider = MirProvider {
            kind: MirProviderKind::Package,
            module: if module.is_empty() {
                vec![]
            } else {
                vec![interner.intern(module)]
            },
            name: interner.intern(op),
        };
        assert!(
            super::resolve_leaf_route(&provider, &interner).is_none(),
            "{module}::{op} must be rejected"
        );
        let mod_slice: &[&str] = if module.is_empty() { &[] } else { &[module] };
        let expected_route = if module.is_empty() {
            format!("package:{op}")
        } else {
            format!("package:{module}::{op}")
        };
        let err = lower_provider_call(
            MirProviderKind::Package,
            mod_slice,
            op,
            void_ty,
            None,
            &types,
            &mut interner,
        )
        .expect_err(&format!("{expected_route} must refuse"));
        assert!(
            matches!(
                err,
                LowerError::Unsupported {
                    feature: "runtime-call-provider",
                    ref context,
                } if context.contains(&expected_route)
            ),
            "unexpected error for {expected_route}: {err:?}"
        );
    }

    // Kernel provider kinds bypass package module classification.
    for (kernel, op, expected_route) in [
        (KernelModule::Console, "print", "consolum:dic"),
        (KernelModule::Filesystem, "exists", "solum:exstat"),
        (KernelModule::Process, "cwd", "processus:sedes"),
        (KernelModule::Random, "uuid", "aleator:uuid"),
    ] {
        let mut interner = Interner::new();
        let provider = MirProvider {
            kind: MirProviderKind::Kernel(kernel),
            module: vec![interner.intern("unrelated:head")],
            name: interner.intern(op),
        };
        let leaf = super::resolve_leaf_route(&provider, &interner)
            .unwrap_or_else(|| panic!("{kernel:?}::{op} should resolve"));
        assert_eq!(leaf.route, expected_route);
    }

    // Non-leaf kernel kinds must not fall through to package matching.
    for module in ["norma:console", "faber:console", "console"] {
        let mut interner = Interner::new();
        let provider = MirProvider {
            kind: MirProviderKind::Kernel(KernelModule::Json),
            module: vec![interner.intern(module)],
            name: interner.intern("print"),
        };
        assert!(
            super::resolve_leaf_route(&provider, &interner).is_none(),
            "kernel:json with module {module} must be rejected"
        );
    }
}
