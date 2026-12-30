//! Emit pins for materializing owned `Vec<u8>` values from immutable
//! byte-slice views (`ref list<b8>` / `ref bytes` and inferred-borrow
//! `list<b8>` parameters, lowered to `&[u8]`).

use crate::module::RustCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirArgMarker, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirFunction,
    HirId, HirItem, HirItemKind, HirLocal, HirLocalSize, HirModule, HirParam, HirParamMode,
    HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::{CallablePosture, DoDiscipline};
use radix_types::{
    BitsWidth, FuncSig, ParamType, Primitive, SemanticMutability, SemanticParamMode, TypeId,
    TypeTable,
};
use std::cell::Cell;

struct Ids {
    next: Cell<u32>,
}

impl Ids {
    fn new() -> Self {
        Self { next: Cell::new(1) }
    }

    fn hir(&self) -> HirId {
        let id = self.next.get();
        self.next.set(id + 1);
        HirId(id)
    }

    fn def(&self) -> DefId {
        let id = self.next.get();
        self.next.set(id + 1);
        DefId(id)
    }
}

fn span() -> Span {
    Span::new(0, 0)
}

fn expr(ids: &Ids, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: ids.hir(),
        kind,
        ty: Some(ty),
        span: span(),
    }
}

fn call_arg(arg_expr: HirExpression) -> HirCallArg {
    HirCallArg {
        name: None,
        expr: arg_expr,
        spread: false,
        marker: None,
        span: span(),
    }
}

fn emit_module(module: &HirModule, types: &TypeTable, interner: &Interner) -> String {
    let codegen = RustCodegen::new_with_types(module, interner, types);
    codegen
        .generate(module, types, interner)
        .expect("emit Rust module")
        .code
}

fn param(def_id: DefId, name: radix_lexer::Symbol, ty: TypeId, mode: HirParamMode) -> HirParam {
    HirParam {
        def_id,
        name,
        ty,
        optional: false,
        sponte: false,
        mode,
        default: None,
        span: span(),
    }
}

fn block(statements: Vec<HirStatement>, tail: Option<HirExpression>) -> HirBlock {
    HirBlock {
        statements,
        expr: tail.map(Box::new),
        span: span(),
        discipline: DoDiscipline::default(),
        breakable: None,
        end: None,
    }
}

fn func_item(
    ids: &Ids,
    def_id: DefId,
    name: radix_lexer::Symbol,
    params: Vec<HirParam>,
    ret_ty: TypeId,
    body: HirBlock,
) -> HirItem {
    HirItem {
        annotations: Vec::new(),
        id: ids.hir(),
        def_id,
        kind: HirItemKind::Function(Box::new(HirFunction {
            name,
            type_params: Vec::new(),
            params,
            cli_args: None,
            ret_ty: Some(ret_ty),
            err_ty: None,
            body: Some(body),
            posture: CallablePosture::default(),
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
        })),
        span: span(),
    }
}

fn func_sig(param_ty: TypeId, mode: SemanticParamMode, ret: TypeId) -> FuncSig {
    FuncSig {
        type_params: Vec::new(),
        params: vec![ParamType {
            ty: param_ty,
            mode,
            optional: false,
            sponte: false,
        }],
        ret,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }
}

fn sink_item(
    ids: &Ids,
    interner: &mut Interner,
    list_b8: TypeId,
    sink_def: DefId,
    sink_name: radix_lexer::Symbol,
) -> HirItem {
    let sink_param_def = ids.def();
    let sink_param_name = interner.intern("data");
    func_item(
        ids,
        sink_def,
        sink_name,
        vec![param(
            sink_param_def,
            sink_param_name,
            list_b8,
            HirParamMode::Owned,
        )],
        list_b8,
        block(
            Vec::new(),
            Some(expr(ids, HirExpressionKind::Path(sink_param_def), list_b8)),
        ),
    )
}

#[test]
fn ref_list_b8_passed_assigned_and_returned_uses_to_vec() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let b8 = types.bits(BitsWidth::B8);
    let list_b8 = types.array(b8);
    let ref_list_b8 = types.reference(SemanticMutability::Immutable, list_b8);
    let void_ty = types.primitive(Primitive::Void);

    let sink_def = ids.def();
    let sink_name = interner.intern("sink");
    let sink_fn_ty = types.function(func_sig(list_b8, SemanticParamMode::Owned, list_b8));

    // fn pass_ref(ref list<b8> view) -> list<b8> { return sink(view) }
    let pass_ref_def = ids.def();
    let pass_ref_name = interner.intern("pass_ref");
    let view_def = ids.def();
    let view_name = interner.intern("view");
    let pass_ref_item = func_item(
        &ids,
        pass_ref_def,
        pass_ref_name,
        vec![param(view_def, view_name, ref_list_b8, HirParamMode::Ref)],
        list_b8,
        block(
            Vec::new(),
            Some(expr(
                &ids,
                HirExpressionKind::Call(
                    Box::new(expr(&ids, HirExpressionKind::Path(sink_def), sink_fn_ty)),
                    Vec::new(),
                    vec![call_arg(expr(
                        &ids,
                        HirExpressionKind::Path(view_def),
                        ref_list_b8,
                    ))],
                    None,
                ),
                list_b8,
            )),
        ),
    );

    // fn assign_ref(ref list<b8> view) -> list<b8> {
    //     let copy list<b8> copied = copy view;
    //     mut list<b8> out = [];
    //     out = view;
    //     return out
    // }
    let assign_ref_def = ids.def();
    let assign_ref_name = interner.intern("assign_ref");
    let assign_view_def = ids.def();
    let assign_view_name = interner.intern("view");
    let copied_def = ids.def();
    let copied_name = interner.intern("copied");
    let out_def = ids.def();
    let out_name = interner.intern("out");
    let assign_ref_item = func_item(
        &ids,
        assign_ref_def,
        assign_ref_name,
        vec![param(
            assign_view_def,
            assign_view_name,
            ref_list_b8,
            HirParamMode::Ref,
        )],
        list_b8,
        block(
            vec![
                HirStatement {
                    id: ids.hir(),
                    kind: HirStatementKind::Local(HirLocal {
                        def_id: copied_def,
                        name: copied_name,
                        ty: Some(list_b8),
                        init: Some(expr(
                            &ids,
                            HirExpressionKind::Marked {
                                marker: HirArgMarker::Copy,
                                expr: Box::new(expr(
                                    &ids,
                                    HirExpressionKind::Path(assign_view_def),
                                    ref_list_b8,
                                )),
                            },
                            list_b8,
                        )),
                        mutable: false,
                        is_await: false,
                        runtime_provided: false,
                        await_store: None,
                        size: HirLocalSize::None,
                    }),
                    span: span(),
                },
                HirStatement {
                    id: ids.hir(),
                    kind: HirStatementKind::Local(HirLocal {
                        def_id: out_def,
                        name: out_name,
                        ty: Some(list_b8),
                        init: Some(expr(&ids, HirExpressionKind::Array(Vec::new()), list_b8)),
                        mutable: true,
                        is_await: false,
                        runtime_provided: false,
                        await_store: None,
                        size: HirLocalSize::None,
                    }),
                    span: span(),
                },
                HirStatement {
                    id: ids.hir(),
                    kind: HirStatementKind::Expr(expr(
                        &ids,
                        HirExpressionKind::Assign(
                            Box::new(expr(&ids, HirExpressionKind::Path(out_def), list_b8)),
                            Box::new(expr(
                                &ids,
                                HirExpressionKind::Path(assign_view_def),
                                ref_list_b8,
                            )),
                        ),
                        void_ty,
                    )),
                    span: span(),
                },
            ],
            Some(expr(&ids, HirExpressionKind::Path(out_def), list_b8)),
        ),
    );

    // fn return_ref(ref list<b8> view) -> list<b8> { return view }
    let return_ref_def = ids.def();
    let return_ref_name = interner.intern("return_ref");
    let return_view_def = ids.def();
    let return_view_name = interner.intern("view");
    let return_ref_item = func_item(
        &ids,
        return_ref_def,
        return_ref_name,
        vec![param(
            return_view_def,
            return_view_name,
            ref_list_b8,
            HirParamMode::Ref,
        )],
        list_b8,
        block(
            vec![HirStatement {
                id: ids.hir(),
                kind: HirStatementKind::Return(Some(expr(
                    &ids,
                    HirExpressionKind::Path(return_view_def),
                    ref_list_b8,
                ))),
                span: span(),
            }],
            None,
        ),
    );

    // fn from_ref_call(ref list<b8> src) -> list<b8> {
    //     let list<b8> owned = get_view(src);
    //     return owned
    // }
    let get_view_def = ids.def();
    let get_view_name = interner.intern("get_view");
    let get_view_fn_ty = types.function(func_sig(ref_list_b8, SemanticParamMode::Ref, ref_list_b8));
    let gv_param_def = ids.def();
    let gv_param_name = interner.intern("src");
    let get_view_item = func_item(
        &ids,
        get_view_def,
        get_view_name,
        vec![param(
            gv_param_def,
            gv_param_name,
            ref_list_b8,
            HirParamMode::Ref,
        )],
        ref_list_b8,
        block(
            vec![HirStatement {
                id: ids.hir(),
                kind: HirStatementKind::Return(Some(expr(
                    &ids,
                    HirExpressionKind::Path(gv_param_def),
                    ref_list_b8,
                ))),
                span: span(),
            }],
            None,
        ),
    );

    let from_call_def = ids.def();
    let from_call_name = interner.intern("from_ref_call");
    let fc_param_def = ids.def();
    let fc_param_name = interner.intern("src");
    let owned_def = ids.def();
    let owned_name = interner.intern("owned");
    let from_call_item = func_item(
        &ids,
        from_call_def,
        from_call_name,
        vec![param(
            fc_param_def,
            fc_param_name,
            ref_list_b8,
            HirParamMode::Ref,
        )],
        list_b8,
        block(
            vec![HirStatement {
                id: ids.hir(),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: owned_def,
                    name: owned_name,
                    ty: Some(list_b8),
                    init: Some(expr(
                        &ids,
                        HirExpressionKind::Call(
                            Box::new(expr(
                                &ids,
                                HirExpressionKind::Path(get_view_def),
                                get_view_fn_ty,
                            )),
                            Vec::new(),
                            vec![call_arg(expr(
                                &ids,
                                HirExpressionKind::Path(fc_param_def),
                                ref_list_b8,
                            ))],
                            None,
                        ),
                        ref_list_b8,
                    )),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: HirLocalSize::None,
                }),
                span: span(),
            }],
            Some(expr(&ids, HirExpressionKind::Path(owned_def), list_b8)),
        ),
    );

    let module = HirModule {
        items: vec![
            sink_item(&ids, &mut interner, list_b8, sink_def, sink_name),
            pass_ref_item,
            assign_ref_item,
            return_ref_item,
            get_view_item,
            from_call_item,
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let rust = emit_module(&module, &types, &interner);

    assert!(
        rust.contains("fn pass_ref(p_view: &[u8]) -> Vec<u8>"),
        "expected &[u8] signature for pass_ref:\n{rust}"
    );
    assert!(
        rust.contains("sink((*p_view).to_vec())"),
        "expected .to_vec() when passing ref list<b8> to owned list<b8>:\n{rust}"
    );
    assert!(
        rust.contains(": Vec<u8> = (*p_view).to_vec();"),
        "expected .to_vec() when copying ref list<b8> into owned list<b8>:\n{rust}"
    );
    assert!(
        rust.contains("l_out = (*p_view).to_vec();"),
        "expected .to_vec() when assigning ref list<b8> to owned list<b8>:\n{rust}"
    );
    assert!(
        rust.contains("fn return_ref(p_view: &[u8]) -> Vec<u8> {\n    (*p_view).to_vec()\n}"),
        "expected .to_vec() when returning ref list<b8> as owned list<b8>:\n{rust}"
    );
    assert!(
        rust.contains("fn get_view(p_src: &[u8]) -> &[u8] {\n    &*p_src\n}"),
        "expected &*p_src when returning ref list<b8> as ref list<b8>:\n{rust}"
    );
    assert!(
        rust.contains("(*(get_view(&(*p_src)))).to_vec()"),
        "expected .to_vec() when initializing owned list<b8> from call returning ref list<b8>:\n{rust}"
    );
    assert!(
        !rust.contains("(*p_view).clone()") && !rust.contains("(*p_src).clone()"),
        "must not emit .clone() on dereferenced &[u8] slice:\n{rust}"
    );
}

#[test]
fn local_byte_window_in_loop_borrows_but_effectful_bound_snapshots() {
    use radix_hir::{HirBinOp, HirLiteral, HirRangeKind, HirRangeStepFact};
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let b8 = types.bits(BitsWidth::B8);
    let bytes = types.array(b8);
    let int = types.primitive(Primitive::Int);
    let void = types.primitive(Primitive::Void);
    let name = interner.intern("probe");
    let def = ids.def();
    let buffer = ids.def();
    let buffer_name = interner.intern("bytes");
    let i = ids.def();
    let i_name = interner.intern("i");
    let literal = |n| expr(&ids, HirExpressionKind::Literal(HirLiteral::Int(n)), int);
    let range = |start: HirExpression, end: HirExpression| HirExpression {
        id: ids.hir(),
        kind: HirExpressionKind::Range {
            start: Box::new(start),
            end: Box::new(end),
            step: None,
            implied_start: false,
            descending: false,
            kind: HirRangeKind::Exclusive,
            step_fact: HirRangeStepFact::Absent,
        },
        ty: None,
        span: span(),
    };
    let window = |end| {
        expr(
            &ids,
            HirExpressionKind::Index(
                Box::new(expr(&ids, HirExpressionKind::Path(buffer), bytes)),
                Box::new(range(expr(&ids, HirExpressionKind::Path(i), int), end)),
            ),
            bytes,
        )
    };
    let end = expr(
        &ids,
        HirExpressionKind::Binary(
            HirBinOp::Add,
            Box::new(expr(&ids, HirExpressionKind::Path(i), int)),
            Box::new(literal(1)),
        ),
        int,
    );
    let bound_def = ids.def();
    let bound_name = interner.intern("bound");
    let bound_ty = types.function(FuncSig {
        params: vec![],
        ..func_sig(int, SemanticParamMode::Owned, int)
    });
    let effectful_end = expr(
        &ids,
        HirExpressionKind::Call(
            Box::new(expr(&ids, HirExpressionKind::Path(bound_def), bound_ty)),
            vec![],
            vec![],
            None,
        ),
        int,
    );
    let loop_expr = expr(
        &ids,
        HirExpressionKind::ForRange {
            ranges: vec![range(literal(0), literal(2))],
            bindings: vec![(i, i_name)],
            body: block(
                vec![
                    HirStatement {
                        id: ids.hir(),
                        kind: HirStatementKind::Expr(window(end)),
                        span: span(),
                    },
                    HirStatement {
                        id: ids.hir(),
                        kind: HirStatementKind::Expr(window(effectful_end)),
                        span: span(),
                    },
                ],
                None,
            ),
            mutable: false,
        },
        void,
    );
    let item = func_item(
        &ids,
        def,
        name,
        vec![],
        bytes,
        block(
            vec![
                HirStatement {
                    id: ids.hir(),
                    kind: HirStatementKind::Local(HirLocal {
                        def_id: buffer,
                        name: buffer_name,
                        ty: Some(bytes),
                        init: Some(expr(&ids, HirExpressionKind::Array(vec![]), bytes)),
                        mutable: false,
                        is_await: false,
                        runtime_provided: false,
                        await_store: None,
                        size: HirLocalSize::None,
                    }),
                    span: span(),
                },
                HirStatement {
                    id: ids.hir(),
                    kind: HirStatementKind::Expr(loop_expr),
                    span: span(),
                },
            ],
            Some(expr(&ids, HirExpressionKind::Path(buffer), bytes)),
        ),
    );
    let module = HirModule {
        items: vec![
            func_item(
                &ids,
                bound_def,
                bound_name,
                vec![],
                int,
                block(vec![], Some(literal(1))),
            ),
            item,
        ],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let rust = emit_module(&module, &types, &interner);
    assert!(rust.contains("= &(l_bytes)"), "{rust}");
    assert_eq!(rust.matches("l_bytes.clone()").count(), 1, "{rust}");
    assert!(rust.contains(".to_vec()"), "{rust}");
}

#[test]
fn mutable_local_byte_window_snapshots_receiver() {
    use radix_hir::{HirLiteral, HirRangeKind, HirRangeStepFact};
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let b8 = types.bits(BitsWidth::B8);
    let bytes = types.array(b8);
    let int = types.primitive(Primitive::Int);
    let void = types.primitive(Primitive::Void);
    let name = interner.intern("mutable_window");
    let def = ids.def();
    let buffer = ids.def();
    let buffer_name = interner.intern("bytes");
    let literal = |n| expr(&ids, HirExpressionKind::Literal(HirLiteral::Int(n)), int);
    let range = expr(
        &ids,
        HirExpressionKind::Range {
            start: Box::new(literal(0)),
            end: Box::new(literal(1)),
            step: None,
            implied_start: false,
            descending: false,
            kind: HirRangeKind::Exclusive,
            step_fact: HirRangeStepFact::Absent,
        },
        int,
    );
    let window = expr(
        &ids,
        HirExpressionKind::Index(
            Box::new(expr(&ids, HirExpressionKind::Path(buffer), bytes)),
            Box::new(range),
        ),
        bytes,
    );
    let item = func_item(
        &ids,
        def,
        name,
        vec![],
        bytes,
        block(
            vec![
                HirStatement {
                    id: ids.hir(),
                    kind: HirStatementKind::Local(HirLocal {
                        def_id: buffer,
                        name: buffer_name,
                        ty: Some(bytes),
                        init: Some(expr(&ids, HirExpressionKind::Array(vec![]), bytes)),
                        mutable: true,
                        is_await: false,
                        runtime_provided: false,
                        await_store: None,
                        size: HirLocalSize::None,
                    }),
                    span: span(),
                },
                HirStatement {
                    id: ids.hir(),
                    kind: HirStatementKind::Expr(expr(
                        &ids,
                        HirExpressionKind::Assign(
                            Box::new(expr(&ids, HirExpressionKind::Path(buffer), bytes)),
                            Box::new(expr(&ids, HirExpressionKind::Array(vec![]), bytes)),
                        ),
                        void,
                    )),
                    span: span(),
                },
            ],
            Some(window),
        ),
    );
    let module = HirModule {
        items: vec![item],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let rust = emit_module(&module, &types, &interner);
    let function = rust
        .split("fn mutable_window(")
        .nth(1)
        .expect("function emitted");
    assert!(function.contains("= l_bytes.clone();"), "{function}");
    assert!(!function.contains("= &("), "{function}");
    assert!(function.contains(".to_vec()"), "{function}");
}

#[test]
fn borrowed_byte_window_with_range_value_collects_owned_result() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let b8 = types.bits(BitsWidth::B8);
    let bytes = types.array(b8);
    let ref_bytes = types.reference(SemanticMutability::Immutable, bytes);
    let int = types.primitive(Primitive::Int);
    let range = types.intervallum(int);
    let name = interner.intern("range_window");
    let def = ids.def();
    let buffer = ids.def();
    let buffer_name = interner.intern("bytes");
    let index = ids.def();
    let index_name = interner.intern("r");
    let window = expr(
        &ids,
        HirExpressionKind::Index(
            Box::new(expr(&ids, HirExpressionKind::Path(buffer), ref_bytes)),
            Box::new(expr(&ids, HirExpressionKind::Path(index), range)),
        ),
        bytes,
    );
    let item = func_item(
        &ids,
        def,
        name,
        vec![
            param(buffer, buffer_name, ref_bytes, HirParamMode::Ref),
            param(index, index_name, range, HirParamMode::Owned),
        ],
        bytes,
        block(vec![], Some(window)),
    );
    let module = HirModule {
        items: vec![item],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let rust = emit_module(&module, &types, &interner);
    let function = rust
        .split("fn range_window(")
        .nth(1)
        .expect("function emitted");
    assert!(function.contains("= &((*p_bytes));"), "{function}");
    assert!(function.contains(".iter().step_by("), "{function}");
    assert!(
        function.contains(").cloned().collect::<Vec<_>>()"),
        "{function}"
    );
}

fn hir_module(items: Vec<HirItem>) -> HirModule {
    HirModule {
        items,
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn text_bytes_view_emits_as_bytes_for_direct_and_narrowed_receivers() {
    use crate::intrinsics::IntrinsicId;
    use radix_types::{IndexExpr, Type};

    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let b8 = types.bits(BitsWidth::B8);
    let list_b8 = types.array(b8);
    let ref_list_b8 = types.reference(SemanticMutability::Immutable, list_b8);
    let string_ty = types.primitive(Primitive::String);
    let ref_string_ty = types.reference(SemanticMutability::Immutable, string_ty);
    let ascii_ty = types.primitive(Primitive::Ascii);
    let ref_ascii_ty = types.reference(SemanticMutability::Immutable, ascii_ty);
    let opt_string_ty = types.option(string_ty);
    let cap = types.intern_index(IndexExpr::Literal(16));
    let bounded_string_ty = types.intern(Type::BoundedString { capacity: cap });
    let ref_bounded_string_ty = types.reference(SemanticMutability::Immutable, bounded_string_ty);
    let bytes_method = interner.intern(IntrinsicId::TextBytes.canonical_key());
    let src_name = interner.intern("src");
    let mut mk_fn = |name, param_ty, mode, recv_ty| {
        let p = ids.def();
        let recv = Box::new(expr(&ids, HirExpressionKind::Path(p), recv_ty));
        let kind = HirExpressionKind::MethodCall(recv, bytes_method, vec![], vec![], None);
        let tail = Some(expr(&ids, kind, ref_list_b8));
        func_item(
            &ids,
            ids.def(),
            interner.intern(name),
            vec![param(p, src_name, param_ty, mode)],
            ref_list_b8,
            block(vec![], tail),
        )
    };
    let module = hir_module(vec![
        mk_fn(
            "direct_text",
            ref_string_ty,
            HirParamMode::Ref,
            ref_string_ty,
        ),
        mk_fn(
            "direct_ascii",
            ref_ascii_ty,
            HirParamMode::Ref,
            ref_ascii_ty,
        ),
        mk_fn(
            "direct_bounded_text",
            ref_bounded_string_ty,
            HirParamMode::Ref,
            ref_bounded_string_ty,
        ),
        mk_fn(
            "narrowed_opt_text",
            opt_string_ty,
            HirParamMode::Owned,
            string_ty,
        ),
    ]);
    let rust = emit_module(&module, &types, &interner);
    assert!(
        rust.contains("fn direct_text(p_src: &String) -> &[u8] {\n    (*p_src).as_bytes()"),
        "{rust}"
    );
    assert!(
        rust.contains("fn direct_ascii(p_src: &faber::Ascii) -> &[u8] {\n    (*p_src).as_bytes()"),
        "{rust}"
    );
    assert!(
        rust.contains(
            "fn direct_bounded_text(p_src: &faber::TextusN<16>) -> &[u8] {\n    (*p_src).as_bytes()"
        ),
        "{rust}"
    );
    assert!(
        rust.contains(
            "fn narrowed_opt_text(p_src: Option<String>) -> &[u8] {\n    p_src.as_ref().unwrap().as_bytes()"
        ),
        "{rust}"
    );
    assert!(!rust.contains(".clone().unwrap().as_bytes()"), "{rust}");
    assert!(!rust.contains(".to_vec()"), "{rust}");

    let direct_fns: String = ["direct_text", "direct_ascii", "direct_bounded_text"]
        .into_iter()
        .map(|name| {
            let start = rust
                .find(&format!("fn {name}("))
                .unwrap_or_else(|| panic!("missing {name}:\n{rust}"));
            let rest = &rust[start..];
            let end = rest
                .find('}')
                .unwrap_or_else(|| panic!("unterminated {name}:\n{rest}"))
                + 1;
            &rest[..end]
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    let probe = format!(
        "{direct_fns}\n\nmod faber {{\n    pub struct Ascii(Vec<u8>);\n    impl Ascii {{\n        pub fn as_bytes(&self) -> &[u8] {{ &self.0 }}\n    }}\n    pub struct TextusN<const N: usize>([u8; N]);\n    impl<const N: usize> TextusN<N> {{\n        pub fn as_bytes(&self) -> &[u8] {{ &self.0 }}\n    }}\n}}\n"
    );
    let dir = std::env::temp_dir().join(format!(
        "faber-direct-text-bytes-view-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("probe.rs");
    std::fs::write(&input, &probe).unwrap();
    let output = std::process::Command::new("rustc")
        .args([
            "--edition",
            "2024",
            "--crate-type",
            "lib",
            "--emit",
            "metadata",
            "-Awarnings",
        ])
        .arg(&input)
        .arg("-o")
        .arg(dir.join("probe.rmeta"))
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        output.status.success(),
        "rustc failed:\n{}\n--- emitted ---\n{direct_fns}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn multi_borrow_byte_view_return_emits_faber_view_lifetime() {
    use radix_types::ReturnedBorrowProvenance;

    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let b8 = types.bits(BitsWidth::B8);
    let list_b8 = types.array(b8);
    let bytes_ty = types.primitive(Primitive::Bytes);
    let ref_list_b8 = types.reference(SemanticMutability::Immutable, list_b8);
    let ref_bytes = types.reference(SemanticMutability::Immutable, bytes_ty);
    let bool_ty = types.primitive(Primitive::Bool);
    let (first_s, second_s, flag_s) = (
        interner.intern("first"),
        interner.intern("second"),
        interner.intern("flag"),
    );
    let (pick_first_def, pf_first, pf_second) = (ids.def(), ids.def(), ids.def());
    let pick_first = func_item(
        &ids,
        pick_first_def,
        interner.intern("pick_first"),
        vec![
            param(pf_first, first_s, ref_list_b8, HirParamMode::Ref),
            param(pf_second, second_s, ref_list_b8, HirParamMode::Ref),
        ],
        ref_list_b8,
        block(
            vec![],
            Some(expr(&ids, HirExpressionKind::Path(pf_first), ref_list_b8)),
        ),
    );
    let (pick_either_def, pe_first, pe_second, pe_flag) =
        (ids.def(), ids.def(), ids.def(), ids.def());
    let branch = HirExpressionKind::If {
        cond: Box::new(expr(&ids, HirExpressionKind::Path(pe_flag), bool_ty)),
        then_block: block(
            vec![],
            Some(expr(&ids, HirExpressionKind::Path(pe_first), ref_list_b8)),
        ),
        then_catch: None,
        else_block: Some(block(
            vec![],
            Some(expr(&ids, HirExpressionKind::Path(pe_second), ref_bytes)),
        )),
    };
    let pick_either = func_item(
        &ids,
        pick_either_def,
        interner.intern("pick_either"),
        vec![
            param(pe_first, first_s, ref_list_b8, HirParamMode::Ref),
            param(pe_second, second_s, ref_bytes, HirParamMode::Ref),
            param(pe_flag, flag_s, bool_ty, HirParamMode::Owned),
        ],
        ref_list_b8,
        block(vec![], Some(expr(&ids, branch, ref_list_b8))),
    );
    let module = hir_module(vec![pick_first, pick_either]);
    let origins = [
        (
            pick_first_def,
            ReturnedBorrowProvenance::Parameter(pf_first),
        ),
        (
            pick_either_def,
            ReturnedBorrowProvenance::Parameters(vec![pe_first, pe_second]),
        ),
    ]
    .into_iter()
    .collect();
    let mut codegen = RustCodegen::new_with_types(&module, &interner, &types);
    codegen.set_returned_borrow_origins(&origins);
    let rust = codegen
        .generate(&module, &types, &interner)
        .expect("emit")
        .code;
    assert!(
        rust.contains("fn pick_first<'__faber_view>(p_first: &'__faber_view [u8], p_second: &[u8]) -> &'__faber_view [u8]"),
        "{rust}"
    );
    assert!(
        rust.contains("fn pick_either<'__faber_view>(p_first: &'__faber_view [u8], p_second: &'__faber_view [u8], p_flag: bool) -> &'__faber_view [u8]"),
        "{rust}"
    );
    let err = RustCodegen::new_with_types(&module, &interner, &types)
        .generate(&module, &types, &interner)
        .expect_err("unplanned multi-borrow byte-view return must fail closed");
    assert!(
        err.args.iter().any(|arg| arg.name == "issue"
            && arg.value == "rust_planned_borrow_boundary_unsupported_not_yet"),
        "{err:?}"
    );
}

#[test]
fn narrowed_option_text_bytes_view_borrows_without_clone_and_compiles() {
    use crate::intrinsics::IntrinsicId;

    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let b8 = types.bits(BitsWidth::B8);
    let list_b8 = types.array(b8);
    let ref_list_b8 = types.reference(SemanticMutability::Immutable, list_b8);
    let int_ty = types.primitive(Primitive::Int);
    let string_ty = types.primitive(Primitive::String);
    let opt_string_ty = types.option(string_ty);
    let ref_opt_string_ty = types.reference(SemanticMutability::Immutable, opt_string_ty);
    let mut_opt_string_ty = types.reference(SemanticMutability::Mutable, opt_string_ty);
    let ref_string_ty = types.reference(SemanticMutability::Immutable, string_ty);
    let mut_string_ty = types.reference(SemanticMutability::Mutable, string_ty);
    let opt_list_b8 = types.option(list_b8);
    let ref_opt_list_b8_ty = types.reference(SemanticMutability::Immutable, opt_list_b8);
    let cap4 = types.intern_index(radix_types::IndexExpr::Literal(4));
    let bounded_b8 = types.intern(radix_types::Type::BoundedBytes { capacity: cap4 });
    let ref_bounded_b8 = types.reference(SemanticMutability::Immutable, bounded_b8);
    let bytes_method = interner.intern(IntrinsicId::TextBytes.canonical_key());
    let view_method = interner.intern("sectio");
    let src_name = interner.intern("src");
    let first_name = interner.intern("first");
    let second_name = interner.intern("second");
    let zero = || {
        expr(
            &ids,
            HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
            int_ty,
        )
    };

    let mut mk_ret_fn = |name, param_ty, optional, mode| {
        let p = ids.def();
        let recv = Box::new(expr(&ids, HirExpressionKind::Path(p), string_ty));
        let kind = HirExpressionKind::MethodCall(recv, bytes_method, vec![], vec![], None);
        let mut p_spec = param(p, src_name, param_ty, mode);
        p_spec.optional = optional;
        func_item(
            &ids,
            ids.def(),
            interner.intern(name),
            vec![p_spec],
            ref_list_b8,
            block(vec![], Some(expr(&ids, kind, ref_list_b8))),
        )
    };

    let ret_fns = vec![
        mk_ret_fn(
            "narrowed_ref_opt_text",
            ref_opt_string_ty,
            false,
            HirParamMode::Ref,
        ),
        mk_ret_fn(
            "narrowed_mut_opt_text",
            mut_opt_string_ty,
            false,
            HirParamMode::Mut,
        ),
        mk_ret_fn(
            "narrowed_opt_ref_text",
            ref_string_ty,
            true,
            HirParamMode::Ref,
        ),
    ];

    let p_mut = ids.def();
    let mut p_mut_spec = param(p_mut, src_name, mut_string_ty, HirParamMode::Mut);
    p_mut_spec.optional = true;
    let mk_view_stmt = |name_sym| {
        let recv = Box::new(expr(&ids, HirExpressionKind::Path(p_mut), string_ty));
        let call = expr(
            &ids,
            HirExpressionKind::MethodCall(recv, bytes_method, vec![], vec![], None),
            ref_list_b8,
        );
        HirStatement {
            id: ids.hir(),
            kind: HirStatementKind::Local(HirLocal {
                def_id: ids.def(),
                name: name_sym,
                ty: Some(ref_list_b8),
                mutable: false,
                init: Some(call),
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: HirLocalSize::None,
            }),
            span: span(),
        }
    };
    let opt_mut_local = func_item(
        &ids,
        ids.def(),
        interner.intern("narrowed_opt_mut_text_local"),
        vec![p_mut_spec],
        int_ty,
        block(
            vec![mk_view_stmt(first_name), mk_view_stmt(second_name)],
            Some(zero()),
        ),
    );

    let p_bytes = ids.def();
    let bytes_recv = Box::new(expr(&ids, HirExpressionKind::Path(p_bytes), list_b8));
    let byte_view_call = expr(
        &ids,
        HirExpressionKind::MethodCall(
            bytes_recv,
            view_method,
            vec![],
            vec![call_arg(zero())],
            None,
        ),
        ref_bounded_b8,
    );
    let byte_view_fn = func_item(
        &ids,
        ids.def(),
        interner.intern("narrowed_ref_opt_byte_slice_view"),
        vec![param(
            p_bytes,
            src_name,
            ref_opt_list_b8_ty,
            HirParamMode::Ref,
        )],
        ref_bounded_b8,
        block(vec![], Some(byte_view_call)),
    );

    let mut items = ret_fns;
    items.push(opt_mut_local);
    items.push(byte_view_fn);
    let module = hir_module(items);
    let rust = emit_module(&module, &types, &interner);
    assert!(
        rust.contains(
            "fn narrowed_ref_opt_text(p_src: &Option<String>) -> &[u8] {\n    p_src.as_ref().unwrap().as_bytes()"
        ),
        "{rust}"
    );
    assert!(
        rust.contains(
            "fn narrowed_mut_opt_text(p_src: &mut Option<String>) -> &[u8] {\n    p_src.as_ref().unwrap().as_bytes()"
        ),
        "{rust}"
    );
    assert!(
        rust.contains(
            "fn narrowed_opt_ref_text(p_src: Option<&String>) -> &[u8] {\n    p_src.unwrap().as_bytes()"
        ),
        "{rust}"
    );
    assert!(
        rust.contains("let l_first: &[u8] = p_src.as_deref().unwrap().as_bytes();"),
        "{rust}"
    );
    assert!(
        rust.contains("let l_second: &[u8] = p_src.as_deref().unwrap().as_bytes();"),
        "{rust}"
    );
    assert!(rust.contains("= p_src.as_ref().unwrap();"), "{rust}");
    assert!(!rust.contains(".clone().unwrap()"), "{rust}");

    let probe = format!(
        "{rust}\nmod faber {{ pub mod trap {{ pub fn fail(_msg: String) -> ! {{ panic!() }} }} }}\n"
    );
    let dir = std::env::temp_dir().join(format!(
        "faber-narrowed-text-bytes-view-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("probe.rs");
    std::fs::write(&input, &probe).unwrap();
    let output = std::process::Command::new("rustc")
        .args([
            "--edition",
            "2024",
            "--crate-type",
            "lib",
            "--emit",
            "metadata",
            "-Awarnings",
        ])
        .arg(&input)
        .arg("-o")
        .arg(dir.join("probe.rmeta"))
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        output.status.success(),
        "rustc failed:\n{}\n--- emitted ---\n{rust}",
        String::from_utf8_lossy(&output.stderr)
    );
}
