//! Unit and oracle-parity tests for compile-time constant string folding in
//! `lower_format_string` and `lower_handle_binary`.

use crate::lower_program;
use radix_abi::{SYMBOL_TEXT_CONCAT, SYMBOL_TRAP, SYMBOL_VALOR_DISPLAY, SYMBOL_VALOR_TEXT};
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{DataId, Function, Import, Op, Program, TrapKind, validate};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirCallee, MirConstant, MirFunction, MirFunctionId,
    MirInterner, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace,
    MirProgram, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind,
    MirType, MirValidationContext, MirValue, MirValueId, MirValueKind, ValidatedMir,
};
use radix_types::{Primitive, TypeTable};

#[derive(Default)]
struct TextHost {
    concat_calls: usize,
    valor_text_calls: usize,
    captured: Vec<String>,
}

impl TextHost {
    fn read_text(mem: &OracleMemory, ptr: u64) -> String {
        let len_bytes = mem.read(ptr, 8).expect("text len");
        let len = usize::try_from(u64::from_le_bytes(len_bytes.try_into().expect("8 bytes")))
            .expect("len");
        let bytes = mem.read(ptr + 8, len).expect("text bytes");
        String::from_utf8(bytes.to_vec()).expect("utf8 text")
    }

    fn alloc_text(mem: &mut OracleMemory, s: &str) -> u64 {
        let bytes = s.as_bytes();
        let ptr = mem.alloc_bytes(8 + bytes.len(), 8);
        mem.write(ptr, &(bytes.len() as u64).to_le_bytes())
            .expect("write len");
        mem.write(ptr + 8, bytes).expect("write bytes");
        ptr
    }
}

impl RuntimeHost for TextHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        match import.name.as_str() {
            SYMBOL_TEXT_CONCAT => {
                self.concat_calls += 1;
                let offset = usize::from(args.len() > 2);
                let (Scalar::Ptr(a), Scalar::Ptr(b)) = (args[offset], args[offset + 1]) else {
                    panic!("expected (Ptr, Ptr) for text_concat, got {args:?}");
                };
                let mut out = Self::read_text(mem, a);
                out.push_str(&Self::read_text(mem, b));
                Ok(Some(Scalar::Ptr(Self::alloc_text(mem, &out))))
            }
            SYMBOL_VALOR_TEXT => {
                self.valor_text_calls += 1;
                let offset = usize::from(args.len() > 1);
                let Scalar::Ptr(p) = args[offset] else {
                    panic!("expected (Ptr) for valor_text, got {args:?}");
                };
                Ok(Some(Scalar::Ptr(p)))
            }
            SYMBOL_VALOR_DISPLAY => {
                let offset = usize::from(args.len() > 1);
                let Scalar::Ptr(p) = args[offset] else {
                    panic!("expected (Ptr) for valor_display, got {args:?}");
                };
                Ok(Some(Scalar::Ptr(p)))
            }
            SYMBOL_TRAP => {
                let offset = usize::from(args.len() > 2);
                let Scalar::Ptr(p) = args[offset] else {
                    panic!("expected Ptr msg for trap, got {args:?}");
                };
                self.captured.push(Self::read_text(mem, p));
                Ok(None)
            }
            other => panic!("unexpected import {other}"),
        }
    }
}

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

fn make_fn(
    id: u32,
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    blocks: Vec<MirBlock>,
    return_ty: MirType,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(id),
        source: None,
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

fn make_param(id: u32, ty: MirType) -> MirParam {
    MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span: span(),
    }
}

fn lower_and_capture(
    types: &mut TypeTable,
    interner: &mut Interner,
    target: MirFunction,
    call_arg: Option<&str>,
) -> (Program, String, TextHost) {
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let never_ty = MirType::semantic(types.primitive(Primitive::Never));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let ret_ty = target.return_ty;
    let call_args = match call_arg {
        Some(s) => vec![MirOperand::Constant(MirConstant::String(
            interner.intern(s),
        ))],
        None => vec![],
    };
    let driver = make_fn(
        1,
        vec![],
        vec![local(0, ret_ty)],
        vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::local(MirLocalId(0))),
                        callee: MirCallee::Function(target.id),
                        args: call_args,
                    },
                    span: span(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Panic,
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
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
        void_ty,
    );
    let _ = str_ty;
    let mir = MirProgram {
        functions: vec![target, driver],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(interner);
    let validated = ValidatedMir::new(mir, ctx).expect("valid MIR");
    let lir = lower_program(&validated).expect("lower should succeed");
    let checked = validate(&lir).expect("lir should validate");

    let mut host = TextHost::default();
    let driver_id = lir.functions[1].id;
    let out = run(&checked, driver_id, &[Scalar::Ptr(0)], &mut host).expect("oracle run");
    assert!(matches!(out, Outcome::Trapped { .. }));
    assert_eq!(host.captured.len(), 1);
    let text = host.captured[0].clone();
    (lir, text, host)
}

fn data_addrs(func: &Function) -> Vec<DataId> {
    let mut ids = Vec::new();
    for block in &func.blocks {
        for inst in &block.insts {
            if let Op::DataAddr(id) = inst.op {
                ids.push(id);
            }
        }
    }
    ids
}

fn decode_data_text(lir: &Program, id: DataId) -> String {
    let obj = lir.data.iter().find(|d| d.id == id).expect("data object");
    let len = usize::try_from(u64::from_le_bytes(
        obj.bytes[..8].try_into().expect("len prefix"),
    ))
    .expect("len");
    String::from_utf8(obj.bytes[8..8 + len].to_vec()).expect("utf8 data")
}

fn import_call_count(lir: &Program, func: &Function, symbol: &str) -> usize {
    let Some(import_idx) = lir.imports.iter().position(|imp| imp.name == symbol) else {
        return 0;
    };
    let import_id = radix_lir::ImportId(u32::try_from(import_idx).expect("import id"));
    func.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|inst| matches!(inst.op, Op::CallImport { import, .. } if import == import_id))
        .count()
}

fn format_fn(
    params: Vec<MirParam>,
    extra_locals: Vec<MirLocal>,
    template: &str,
    args: Vec<MirOperand>,
    interner: &mut Interner,
    types: &mut TypeTable,
) -> MirFunction {
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let tmpl = interner.intern(template);
    let mut locals = vec![local(0, str_ty)];
    locals.extend(extra_locals);
    make_fn(
        0,
        params,
        locals,
        vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::FormatString { template: tmpl },
                        args,
                        return_ty: str_ty,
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
            span: span(),
        }],
        str_ty,
    )
}

fn bin_add_fn(
    params: Vec<MirParam>,
    extra_locals: Vec<MirLocal>,
    lhs: MirOperand,
    rhs: MirOperand,
    dst_ty: MirType,
) -> MirFunction {
    let mut locals = vec![local(0, dst_ty)];
    locals.extend(extra_locals);
    make_fn(
        0,
        params,
        locals,
        vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs,
                            rhs,
                        },
                        ty: dst_ty,
                        span: span(),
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
            span: span(),
        }],
        dst_ty,
    )
}

#[test]
fn string_fold_format_single_constant_arg_emits_one_data_addr() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let arg_sym = interner.intern("arg");
    let func = format_fn(
        vec![],
        vec![],
        "§\\n",
        vec![MirOperand::Constant(MirConstant::String(arg_sym))],
        &mut interner,
        &mut types,
    );
    let (lir, text, host) = lower_and_capture(&mut types, &mut interner, func, None);

    assert_eq!(
        import_call_count(&lir, &lir.functions[0], SYMBOL_TEXT_CONCAT),
        0
    );
    let addrs = data_addrs(&lir.functions[0]);
    assert_eq!(addrs.len(), 1);
    assert_eq!(decode_data_text(&lir, addrs[0]), "arg\n");
    assert_eq!(text, "arg\n");
    assert_eq!(host.concat_calls, 0);
}

#[test]
fn string_fold_format_multiple_constant_args_merge_into_one_literal() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let x_sym = interner.intern("x");
    let y_sym = interner.intern("y");
    let func = format_fn(
        vec![],
        vec![],
        "a§b§c",
        vec![
            MirOperand::Constant(MirConstant::String(x_sym)),
            MirOperand::Constant(MirConstant::String(y_sym)),
        ],
        &mut interner,
        &mut types,
    );
    let (lir, text, host) = lower_and_capture(&mut types, &mut interner, func, None);

    assert_eq!(
        import_call_count(&lir, &lir.functions[0], SYMBOL_TEXT_CONCAT),
        0
    );
    let addrs = data_addrs(&lir.functions[0]);
    assert_eq!(addrs.len(), 1);
    assert_eq!(decode_data_text(&lir, addrs[0]), "axbyc");
    assert_eq!(text, "axbyc");
    assert_eq!(host.concat_calls, 0);
}

#[test]
fn string_fold_format_empty_and_escaped_args_preserve_semantics() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let empty_sym = interner.intern("");
    let func = format_fn(
        vec![],
        vec![],
        "§",
        vec![MirOperand::Constant(MirConstant::String(empty_sym))],
        &mut interner,
        &mut types,
    );
    let (lir, text, host) = lower_and_capture(&mut types, &mut interner, func, None);
    assert_eq!(
        import_call_count(&lir, &lir.functions[0], SYMBOL_TEXT_CONCAT),
        0
    );
    let addrs = data_addrs(&lir.functions[0]);
    assert_eq!(addrs.len(), 1);
    assert_eq!(decode_data_text(&lir, addrs[0]), "");
    assert_eq!(text, "");
    assert_eq!(host.concat_calls, 0);

    // Substituting a literal containing '§' must not re-scan it as a placeholder.
    let sect_sym = interner.intern("§");
    let esc_sym = interner.intern("a\\tb");
    let func = format_fn(
        vec![],
        vec![],
        "§:§\\n",
        vec![
            MirOperand::Constant(MirConstant::String(sect_sym)),
            MirOperand::Constant(MirConstant::String(esc_sym)),
        ],
        &mut interner,
        &mut types,
    );
    let (lir, text, host) = lower_and_capture(&mut types, &mut interner, func, None);
    assert_eq!(
        import_call_count(&lir, &lir.functions[0], SYMBOL_TEXT_CONCAT),
        0
    );
    let addrs = data_addrs(&lir.functions[0]);
    assert_eq!(addrs.len(), 1);
    assert_eq!(decode_data_text(&lir, addrs[0]), "§:a\tb\n");
    assert_eq!(text, "§:a\tb\n");
    assert_eq!(host.concat_calls, 0);
}

#[test]
fn string_fold_format_mixed_static_and_dynamic_merges_adjacent_literals() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let key_sym = interner.intern("key");
    let func = format_fn(
        vec![make_param(1, str_ty)],
        vec![local(1, str_ty)],
        "§: §\\n",
        vec![
            MirOperand::Constant(MirConstant::String(key_sym)),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
        ],
        &mut interner,
        &mut types,
    );
    let (lir, text, host) = lower_and_capture(&mut types, &mut interner, func, Some("val"));

    assert_eq!(
        import_call_count(&lir, &lir.functions[0], SYMBOL_TEXT_CONCAT),
        2
    );
    let texts: Vec<_> = data_addrs(&lir.functions[0])
        .into_iter()
        .map(|id| decode_data_text(&lir, id))
        .collect();
    assert_eq!(texts, vec!["key: ", "\n"]);
    assert_eq!(text, "key: val\n");
    assert_eq!(host.concat_calls, 2);
}

#[test]
fn string_fold_format_indexed_placeholders_and_oob_fold_cleanly() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let a_sym = interner.intern("a");
    let func = format_fn(
        vec![make_param(1, str_ty)],
        vec![local(1, str_ty)],
        "§0-§1-§0",
        vec![
            MirOperand::Constant(MirConstant::String(a_sym)),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
        ],
        &mut interner,
        &mut types,
    );
    let (lir, text, host) = lower_and_capture(&mut types, &mut interner, func, Some("mid"));
    assert_eq!(
        import_call_count(&lir, &lir.functions[0], SYMBOL_TEXT_CONCAT),
        2
    );
    let texts: Vec<_> = data_addrs(&lir.functions[0])
        .into_iter()
        .map(|id| decode_data_text(&lir, id))
        .collect();
    assert_eq!(texts, vec!["a-", "-a"]);
    assert_eq!(text, "a-mid-a");
    assert_eq!(host.concat_calls, 2);

    let func = format_fn(
        vec![],
        vec![],
        "§5",
        vec![MirOperand::Constant(MirConstant::String(a_sym))],
        &mut interner,
        &mut types,
    );
    let (lir, text, host) = lower_and_capture(&mut types, &mut interner, func, None);
    assert_eq!(
        import_call_count(&lir, &lir.functions[0], SYMBOL_TEXT_CONCAT),
        0
    );
    let addrs = data_addrs(&lir.functions[0]);
    assert_eq!(addrs.len(), 1);
    assert_eq!(decode_data_text(&lir, addrs[0]), "§5");
    assert_eq!(text, "§5");
    assert_eq!(host.concat_calls, 0);
}

#[test]
fn string_fold_binary_add_constants_text_and_value() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let val_ty = MirType::semantic(types.primitive(Primitive::Value));
    let foo_sym = interner.intern("foo");
    let bar_sym = interner.intern("bar");

    // Handle(Text) destination
    let func = bin_add_fn(
        vec![],
        vec![],
        MirOperand::Constant(MirConstant::String(foo_sym)),
        MirOperand::Constant(MirConstant::String(bar_sym)),
        str_ty,
    );
    let (lir, text, host) = lower_and_capture(&mut types, &mut interner, func, None);
    assert_eq!(
        import_call_count(&lir, &lir.functions[0], SYMBOL_TEXT_CONCAT),
        0
    );
    let addrs = data_addrs(&lir.functions[0]);
    assert_eq!(addrs.len(), 1);
    assert_eq!(decode_data_text(&lir, addrs[0]), "foobar");
    assert_eq!(text, "foobar");
    assert_eq!(host.concat_calls, 0);
    assert_eq!(host.valor_text_calls, 0);

    // Handle(Value) destination still boxes the folded static data pointer
    let func = bin_add_fn(
        vec![],
        vec![],
        MirOperand::Constant(MirConstant::String(foo_sym)),
        MirOperand::Constant(MirConstant::String(bar_sym)),
        val_ty,
    );
    let (lir, text, host) = lower_and_capture(&mut types, &mut interner, func, None);
    assert_eq!(
        import_call_count(&lir, &lir.functions[0], SYMBOL_TEXT_CONCAT),
        0
    );
    assert_eq!(
        import_call_count(&lir, &lir.functions[0], SYMBOL_VALOR_TEXT),
        1
    );
    let addrs = data_addrs(&lir.functions[0]);
    assert_eq!(addrs.len(), 1);
    assert_eq!(decode_data_text(&lir, addrs[0]), "foobar");
    assert_eq!(text, "foobar");
    assert_eq!(host.concat_calls, 0);
    assert_eq!(host.valor_text_calls, 1);

    // Escaped constant literals decode before concatenating
    let e1 = interner.intern("a\\n");
    let e2 = interner.intern("\\tb");
    let func = bin_add_fn(
        vec![],
        vec![],
        MirOperand::Constant(MirConstant::String(e1)),
        MirOperand::Constant(MirConstant::String(e2)),
        str_ty,
    );
    let (lir, text, host) = lower_and_capture(&mut types, &mut interner, func, None);
    assert_eq!(
        import_call_count(&lir, &lir.functions[0], SYMBOL_TEXT_CONCAT),
        0
    );
    let addrs = data_addrs(&lir.functions[0]);
    assert_eq!(addrs.len(), 1);
    assert_eq!(decode_data_text(&lir, addrs[0]), "a\n\tb");
    assert_eq!(text, "a\n\tb");
    assert_eq!(host.concat_calls, 0);
}

#[test]
fn string_fold_binary_add_dynamic_still_concats() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let foo_sym = interner.intern("foo");
    let func = bin_add_fn(
        vec![make_param(1, str_ty)],
        vec![local(1, str_ty)],
        MirOperand::Constant(MirConstant::String(foo_sym)),
        MirOperand::Place(MirPlace::local(MirLocalId(1))),
        str_ty,
    );
    let (lir, text, host) = lower_and_capture(&mut types, &mut interner, func, Some("bar"));
    assert_eq!(
        import_call_count(&lir, &lir.functions[0], SYMBOL_TEXT_CONCAT),
        1
    );
    assert_eq!(text, "foobar");
    assert_eq!(host.concat_calls, 1);
}
