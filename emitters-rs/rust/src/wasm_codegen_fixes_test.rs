//! Regression tests for the `faber-emit-rust` codegen fixes unblocking
//! multi-module pure-Faber emitter compilation (`emitters/wasm`).

use crate::import_params::ImportedNamespaceInfo;
use crate::module::RustCodegen;
use crate::package::rewrite_nested_provider_namespaces_for_keys;
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirArgMarker, HirBinOp, HirBlock, HirCallArg, HirConversionTarget, HirExpression,
    HirExpressionKind, HirField, HirForMode, HirFunction, HirId, HirImport, HirImportItem, HirItem,
    HirItemKind, HirLiteral, HirLocal, HirLocalSize, HirMethod, HirModule, HirParam, HirParamMode,
    HirReceiver, HirStatement, HirStatementKind, HirStruct,
};
use radix_lexer::{Interner, Span};
use radix_syntax::{CallablePosture, DoDiscipline, Visibility};
use radix_types::{
    AccessMarker, BitsWidth, FuncSig, NumericWidth, ParamType, Primitive, SemanticParamMode, Type,
    TypeId, TypeTable,
};
use std::cell::Cell;
use std::collections::BTreeSet;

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

fn func(
    name: radix_lexer::Symbol,
    params: Vec<HirParam>,
    ret_ty: TypeId,
    body: HirBlock,
) -> HirFunction {
    HirFunction {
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
        kind: HirItemKind::Function(Box::new(func(name, params, ret_ty, body))),
        span: span(),
    }
}

fn module(items: Vec<HirItem>) -> HirModule {
    HirModule {
        items,
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn emit_module(hir: &HirModule, types: &TypeTable, interner: &Interner) -> String {
    let codegen = RustCodegen::new_with_types(hir, interner, types);
    codegen
        .generate(hir, types, interner)
        .expect("rust codegen should succeed")
        .code
}

#[test]
fn local_nominal_identity_wins_over_imported_name_fallback() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let name = interner.intern("Reader");
    let function_name = interner.intern("Function");
    let local_def = ids.def();
    let imported_def = ids.def();
    let function_def = ids.def();
    let variant_def = ids.def();
    let local = HirItem {
        annotations: Vec::new(),
        id: ids.hir(),
        def_id: local_def,
        kind: HirItemKind::Struct(HirStruct {
            name,
            type_params: Vec::new(),
            fields: Vec::new(),
            methods: Vec::new(),
            implements: Vec::new(),
        }),
        span: span(),
    };
    let local_function = HirItem {
        annotations: Vec::new(),
        id: ids.hir(),
        def_id: function_def,
        kind: HirItemKind::Struct(HirStruct {
            name: function_name,
            type_params: Vec::new(),
            fields: Vec::new(),
            methods: Vec::new(),
            implements: Vec::new(),
        }),
        span: span(),
    };
    let hir = module(vec![local, local_function]);
    let types = TypeTable::new();
    let mut codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let mut info = ImportedNamespaceInfo {
        specialized_nominals: FxHashSet::default(),
        modules: FxHashMap::default(),
        function_params: FxHashMap::default(),
        word_policy_params: FxHashMap::default(),
        function_effects: FxHashMap::default(),
        exports: FxHashMap::default(),
        type_paths: FxHashMap::default(),
        canonical_members: FxHashMap::default(),
        struct_fields: FxHashMap::default(),
        struct_field_defaults: FxHashMap::default(),
        imported_nominals: FxHashMap::default(),
        struct_methods: FxHashMap::default(),
        failable_method_defs: FxHashSet::default(),
        async_method_defs: FxHashSet::default(),
        mut_self_method_defs: FxHashSet::default(),
        method_return_types: FxHashMap::default(),
        method_err_types: FxHashMap::default(),
        method_params: FxHashMap::default(),
        interface_methods: FxHashMap::default(),
        enum_variants: FxHashMap::default(),
    };
    info.type_paths
        .insert(imported_def, "crate::fs::Reader".to_owned());
    info.type_paths.insert(
        variant_def,
        "crate::hir::types::TypeNode::Function".to_owned(),
    );
    codegen.set_imported_namespace_info(info);
    assert_eq!(codegen.rust_type_path_for_def(local_def), "Reader");
    assert_eq!(
        codegen.rust_type_path_for_def(imported_def),
        "crate::fs::Reader"
    );
    assert_eq!(codegen.rust_type_path_for_def(function_def), "Function");
    assert_eq!(
        codegen.rust_type_path_for_def(variant_def),
        "crate::hir::types::TypeNode::Function"
    );
}

#[test]
fn method_passing_mut_self_field_infers_mut_self_and_hoists_nested_call() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Signed);
    let void_ty = types.primitive(Primitive::None);
    let list_i64_ty = types.array(i64_ty);
    let mut_list_ty = types.access_marker(AccessMarker::Mut, list_i64_ty);

    let helper_def = ids.def();
    let helper_param_def = ids.def();
    let struct_def = ids.def();
    let field_cache = interner.intern("cache");
    let helper_name = interner.intern("bump_cache");
    let m_touch = interner.intern("touch");
    let m_read = interner.intern("read_val");
    let m_use_val = interner.intern("use_val");
    let m_outer = interner.intern("outer");
    let p_arg = interner.intern("x");
    let p_buf = interner.intern("buf");

    let struct_ty = types.intern(Type::Struct(struct_def));
    let helper_sig_ty = types.function(FuncSig {
        type_params: Vec::new(),
        params: vec![ParamType {
            ty: mut_list_ty,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: void_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });

    let helper_fn = func_item(
        &ids,
        helper_def,
        helper_name,
        vec![param(
            helper_param_def,
            p_buf,
            mut_list_ty,
            HirParamMode::Owned,
        )],
        void_ty,
        block(Vec::new(), None),
    );

    // fn touch() { bump_cache(mut self.cache) }
    let touch_call = expr(
        &ids,
        HirExpressionKind::Call(
            Box::new(expr(
                &ids,
                HirExpressionKind::Path(helper_def),
                helper_sig_ty,
            )),
            Vec::new(),
            vec![HirCallArg {
                name: None,
                expr: expr(
                    &ids,
                    HirExpressionKind::Field(
                        Box::new(expr(&ids, HirExpressionKind::Path(struct_def), struct_ty)),
                        field_cache,
                    ),
                    list_i64_ty,
                ),
                spread: false,
                marker: Some(HirArgMarker::Mut),
                span: span(),
            }],
            None,
        ),
        void_ty,
    );
    let touch_method = HirMethod {
        def_id: ids.def(),
        func: func(
            m_touch,
            Vec::new(),
            void_ty,
            block(Vec::new(), Some(touch_call)),
        ),
        annotations: Vec::new(),
        receiver: HirReceiver::None,
        span: span(),
    };

    // fn read_val() -> signed { self.touch(); 1 }
    let read_body = block(
        vec![HirStatement {
            id: ids.hir(),
            kind: HirStatementKind::Expr(expr(
                &ids,
                HirExpressionKind::MethodCall(
                    Box::new(expr(&ids, HirExpressionKind::Path(struct_def), struct_ty)),
                    m_touch,
                    Vec::new(),
                    Vec::new(),
                    None,
                ),
                void_ty,
            )),
            span: span(),
        }],
        Some(expr(
            &ids,
            HirExpressionKind::Literal(HirLiteral::Int(1)),
            i64_ty,
        )),
    );
    let read_method = HirMethod {
        def_id: ids.def(),
        func: func(m_read, Vec::new(), i64_ty, read_body),
        annotations: Vec::new(),
        receiver: HirReceiver::None,
        span: span(),
    };

    // fn use_val(signed x) { }
    let use_val_method = HirMethod {
        def_id: ids.def(),
        func: func(
            m_use_val,
            vec![param(ids.def(), p_arg, i64_ty, HirParamMode::Owned)],
            void_ty,
            block(Vec::new(), None),
        ),
        annotations: Vec::new(),
        receiver: HirReceiver::None,
        span: span(),
    };

    // fn outer() { self.use_val(self.read_val()) }
    let outer_call = expr(
        &ids,
        HirExpressionKind::MethodCall(
            Box::new(expr(&ids, HirExpressionKind::Path(struct_def), struct_ty)),
            m_use_val,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                expr: expr(
                    &ids,
                    HirExpressionKind::MethodCall(
                        Box::new(expr(&ids, HirExpressionKind::Path(struct_def), struct_ty)),
                        m_read,
                        Vec::new(),
                        Vec::new(),
                        None,
                    ),
                    i64_ty,
                ),
                spread: false,
                marker: None,
                span: span(),
            }],
            None,
        ),
        void_ty,
    );
    let outer_method = HirMethod {
        def_id: ids.def(),
        func: func(
            m_outer,
            Vec::new(),
            void_ty,
            block(Vec::new(), Some(outer_call)),
        ),
        annotations: Vec::new(),
        receiver: HirReceiver::None,
        span: span(),
    };

    let struct_item = HirItem {
        annotations: Vec::new(),
        id: ids.hir(),
        def_id: struct_def,
        kind: HirItemKind::Struct(HirStruct {
            name: interner.intern("Ctx"),
            type_params: Vec::new(),
            fields: vec![HirField {
                def_id: ids.def(),
                name: field_cache,
                ty: list_i64_ty,
                modifier: None,
                sponte: false,
                annotations: Vec::new(),
                init: None,
                span: span(),
            }],
            methods: vec![touch_method, read_method, use_val_method, outer_method],
            implements: Vec::new(),
        }),
        span: span(),
    };

    let hir = module(vec![helper_fn, struct_item]);
    let code = emit_module(&hir, &types, &interner);
    assert!(
        code.contains("pub fn touch(&mut self)"),
        "expected touch to infer &mut self:\n{code}"
    );
    assert!(
        code.contains("pub fn read_val(&mut self)"),
        "expected read_val to infer &mut self via sibling touch:\n{code}"
    );
    assert!(
        code.contains("hoisted_recv_0 = self.read_val()"),
        "expected nested mutating self call argument to be hoisted:\n{code}"
    );
}

#[test]
fn rewrite_nested_provider_namespaces_rewrites_modules_and_type_paths() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let import_path = interner.intern("norma:json/solve");
    let alias_sym = interner.intern("parser");
    let ns_def = ids.def();
    let ty_def = ids.def();

    let hir = module(vec![HirItem {
        annotations: Vec::new(),
        id: ids.hir(),
        def_id: ids.def(),
        kind: HirItemKind::Import(HirImport {
            path: import_path,
            visibility: Visibility::Private,
            items: vec![HirImportItem {
                def_id: ns_def,
                name: alias_sym,
                alias: None,
            }],
            selective: false,
            target: None,
        }),
        span: span(),
    }]);

    let present: BTreeSet<String> = ["norma:json/solve".to_owned()].into_iter().collect();
    let mut modules = FxHashMap::default();
    modules.insert(ns_def, vec!["parser".to_owned()]);
    let mut type_paths = FxHashMap::default();
    type_paths.insert(ty_def, "crate::parser::ScanResult".to_owned());
    let mut info = ImportedNamespaceInfo {
        specialized_nominals: Default::default(),
        modules,
        function_params: FxHashMap::default(),
        word_policy_params: FxHashMap::default(),
        function_effects: FxHashMap::default(),
        exports: FxHashMap::default(),
        type_paths,
        canonical_members: FxHashMap::default(),
        struct_fields: FxHashMap::default(),
        struct_field_defaults: FxHashMap::default(),
        imported_nominals: FxHashMap::default(),
        struct_methods: FxHashMap::default(),
        failable_method_defs: FxHashSet::default(),
        async_method_defs: FxHashSet::default(),
        mut_self_method_defs: FxHashSet::default(),
        method_return_types: FxHashMap::default(),
        method_err_types: FxHashMap::default(),
        method_params: FxHashMap::default(),
        interface_methods: FxHashMap::default(),
        enum_variants: FxHashMap::default(),
    };
    rewrite_nested_provider_namespaces_for_keys(
        &hir,
        &interner,
        &present,
        &Default::default(),
        &mut info,
    );
    assert_eq!(
        info.modules.get(&ns_def),
        Some(&vec!["json".to_owned(), "solve".to_owned()])
    );
    assert_eq!(
        info.type_paths.get(&ty_def).map(String::as_str),
        Some("crate::json::solve::ScanResult")
    );
}

#[test]
fn signed_exact_equality_and_inf_conversions_emit_valid_rust() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let signed_ty = types.primitive(Primitive::Signed);
    let bool_ty = types.primitive(Primitive::Bool);
    let inf_ty = types.sized_numeric(Primitive::Int, NumericWidth::Inf);

    let p_a = ids.def();
    let p_b = ids.def();
    let p_c = ids.def();
    let p_big = ids.def();

    // (a - b) != c  with all `signed`
    let eq_expr = expr(
        &ids,
        HirExpressionKind::Binary(
            HirBinOp::NotEq,
            Box::new(expr(
                &ids,
                HirExpressionKind::Binary(
                    HirBinOp::Sub,
                    Box::new(expr(&ids, HirExpressionKind::Path(p_a), signed_ty)),
                    Box::new(expr(&ids, HirExpressionKind::Path(p_b), signed_ty)),
                ),
                signed_ty,
            )),
            Box::new(expr(&ids, HirExpressionKind::Path(p_c), signed_ty)),
        ),
        bool_ty,
    );
    let eq_fn = func_item(
        &ids,
        ids.def(),
        interner.intern("cmp_signed"),
        vec![
            param(p_a, interner.intern("a"), signed_ty, HirParamMode::Owned),
            param(p_b, interner.intern("b"), signed_ty, HirParamMode::Owned),
            param(p_c, interner.intern("c"), signed_ty, HirParamMode::Owned),
        ],
        bool_ty,
        block(Vec::new(), Some(eq_expr)),
    );

    // big ↦ signed
    let conv_expr = expr(
        &ids,
        HirExpressionKind::Conversion {
            source: Box::new(expr(&ids, HirExpressionKind::Path(p_big), inf_ty)),
            target: HirConversionTarget::Type(signed_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        signed_ty,
    );
    let conv_fn = func_item(
        &ids,
        ids.def(),
        interner.intern("narrow_inf"),
        vec![param(
            p_big,
            interner.intern("big"),
            inf_ty,
            HirParamMode::Owned,
        )],
        signed_ty,
        block(Vec::new(), Some(conv_expr)),
    );

    let hir = module(vec![eq_fn, conv_fn]);
    let code = emit_module(&hir, &types, &interner);
    assert!(
        !code.contains("fit::<i128>"),
        "signed exact comparison must compare exact i128 values, not fit::<i128> vs i64:\n{code}"
    );
    assert!(
        code.contains("faber::inf::narrow::<i64>(&"),
        "inf -> signed must use faber::inf::narrow::<i64>, not `as i64`:\n{code}"
    );
    assert!(
        !code.contains("as i64"),
        "inf -> signed must not emit primitive `as i64`:\n{code}"
    );
}

#[test]
fn mut_byte_list_to_string_and_ref_byte_slice_for_loop() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let b8_ty = types.bits(BitsWidth::B8);
    let bytes_ty = types.array(b8_ty);
    let mut_bytes_ty = types.access_marker(AccessMarker::Mut, bytes_ty);
    let ref_bytes_ty = types.access_marker(AccessMarker::Ref, bytes_ty);
    let str_ty = types.primitive(Primitive::String);
    let void_ty = types.primitive(Primitive::None);

    let p_buf = ids.def();
    let conv = expr(
        &ids,
        HirExpressionKind::Conversion {
            source: Box::new(expr(&ids, HirExpressionKind::Path(p_buf), mut_bytes_ty)),
            target: HirConversionTarget::Type(str_ty),
            params: Vec::new(),
            recovery: Some(Box::new(expr(
                &ids,
                HirExpressionKind::Literal(HirLiteral::String(interner.intern(""))),
                str_ty,
            ))),
            route: None,
            implicit: None,
        },
        str_ty,
    );
    let f_decode = func_item(
        &ids,
        ids.def(),
        interner.intern("decode_buf"),
        vec![param(
            p_buf,
            interner.intern("buf"),
            mut_bytes_ty,
            HirParamMode::Owned,
        )],
        str_ty,
        block(Vec::new(), Some(conv)),
    );

    let p_bs = ids.def();
    let loop_var = ids.def();
    let for_expr = expr(
        &ids,
        HirExpressionKind::For {
            mode: HirForMode::From,
            coordinates: Vec::new(),
            filum: None,
            binding: loop_var,
            binding_name: interner.intern("b"),
            binding_ty: Some(b8_ty),
            iter: Box::new(expr(&ids, HirExpressionKind::Path(p_bs), ref_bytes_ty)),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: block(Vec::new(), None),
            mutable: false,
        },
        void_ty,
    );
    let f_loop = func_item(
        &ids,
        ids.def(),
        interner.intern("scan_bytes"),
        vec![param(
            p_bs,
            interner.intern("bs"),
            ref_bytes_ty,
            HirParamMode::Owned,
        )],
        void_ty,
        block(Vec::new(), Some(for_expr)),
    );

    let hir = module(vec![f_decode, f_loop]);
    let code = emit_module(&hir, &types, &interner);
    assert!(
        code.contains("from_utf8"),
        "mut list<b8> -> string must UTF-8 decode:\n{code}"
    );
    assert!(
        !code.contains("format!(\"{}\""),
        "mut list<b8> -> string must not emit Display format!:\n{code}"
    );
    assert!(
        !code.contains("in &(p_bs)"),
        "ref list<b8> loop must not double-borrow:\n{code}"
    );
}

#[test]
fn if_branch_tail_clones_non_copy_local() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let bool_ty = types.primitive(Primitive::Bool);

    let p_flag = ids.def();
    let p_fname = ids.def();
    let out_def = ids.def();
    let fallback_lit = interner.intern("other");

    let if_expr = expr(
        &ids,
        HirExpressionKind::If {
            cond: Box::new(expr(&ids, HirExpressionKind::Path(p_flag), bool_ty)),
            then_block: block(
                Vec::new(),
                Some(expr(
                    &ids,
                    HirExpressionKind::Literal(HirLiteral::String(fallback_lit)),
                    str_ty,
                )),
            ),
            then_catch: None,
            else_block: Some(block(
                Vec::new(),
                Some(expr(&ids, HirExpressionKind::Path(p_fname), str_ty)),
            )),
        },
        str_ty,
    );
    let body = block(
        vec![HirStatement {
            id: ids.hir(),
            kind: HirStatementKind::Local(HirLocal {
                def_id: out_def,
                name: interner.intern("out"),
                ty: Some(str_ty),
                init: Some(if_expr),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: HirLocalSize::None,
            }),
            span: span(),
        }],
        Some(expr(&ids, HirExpressionKind::Path(out_def), str_ty)),
    );
    let func_def = func_item(
        &ids,
        ids.def(),
        interner.intern("pick_name"),
        vec![
            param(
                p_flag,
                interner.intern("flag"),
                bool_ty,
                HirParamMode::Owned,
            ),
            param(
                p_fname,
                interner.intern("fname"),
                str_ty,
                HirParamMode::Owned,
            ),
        ],
        str_ty,
        body,
    );

    let hir = module(vec![func_def]);
    let code = emit_module(&hir, &types, &interner);
    assert!(
        code.contains("p_fname.clone()"),
        "non-Copy local returned from else branch must clone:\n{code}"
    );
}
