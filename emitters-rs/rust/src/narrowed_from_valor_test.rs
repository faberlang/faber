//! Narrowed `Option<Valor>` locals and params in `FromValor` / `Valor` extraction.
//!
//! Covers the Stage-2 `faber-gen-norma` shapes (`map_str`, `map_int`, `map_bool`,
//! `map_bytes` after `if raw ⊨ none then return`), plain `value` control,
//! non-shadowed narrowed storage (`Option<Valor>`, `&Option<Valor>`,
//! `Option<&Valor>`, `Option<&mut Valor>`), and the remaining `&Valor`
//! extraction routes (`instans`, sized int, `inf`, genus, `list<Genus>`).

use crate::module::RustCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirConversionTarget, HirExpression, HirExpressionKind, HirField, HirFunction,
    HirId, HirItem, HirItemKind, HirLiteral, HirLocal, HirLocalSize, HirModule, HirParam,
    HirParamMode, HirStatement, HirStatementKind, HirStruct,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::{CallablePosture, DoDiscipline, FieldModifier};
use radix_types::{AccessMarker, BitsWidth, NumericWidth, Primitive, Type, TypeId, TypeTable};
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

fn expr(ids: &Ids, ty: TypeId, kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: ids.hir(),
        kind,
        ty: Some(ty),
        span: span(),
    }
}

fn path_expr(ids: &Ids, def: DefId, ty: TypeId) -> HirExpression {
    expr(ids, ty, HirExpressionKind::Path(def))
}

fn conversion_expr(
    ids: &Ids,
    source: HirExpression,
    target: TypeId,
    recovery: Option<HirExpression>,
) -> HirExpression {
    expr(
        ids,
        target,
        HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(target),
            params: Vec::new(),
            recovery: recovery.map(Box::new),
            route: None,
            implicit: None,
        },
    )
}

fn local_stmt(
    ids: &Ids,
    def: DefId,
    name: Symbol,
    ty: TypeId,
    init: HirExpression,
) -> HirStatement {
    HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Local(HirLocal {
            def_id: def,
            name,
            ty: Some(ty),
            init: Some(init),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: span(),
    }
}

fn nil_guard_return(
    ids: &Ids,
    void_ty: TypeId,
    bool_ty: TypeId,
    none_ty: TypeId,
    opt_val_ty: TypeId,
    raw_def: DefId,
    ret_expr: HirExpression,
) -> HirStatement {
    let check = expr(
        ids,
        bool_ty,
        HirExpressionKind::TypeCheck {
            positive: true,
            expr: Box::new(path_expr(ids, raw_def, opt_val_ty)),
            ty: none_ty,
        },
    );
    let guard = expr(
        ids,
        void_ty,
        HirExpressionKind::If {
            cond: Box::new(check),
            then_block: HirBlock::simple(
                vec![HirStatement {
                    id: ids.hir(),
                    kind: HirStatementKind::Return(Some(ret_expr)),
                    span: span(),
                }],
                None,
                span(),
            ),
            then_catch: None,
            else_block: None,
        },
    );
    HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Expr(guard),
        span: span(),
    }
}

fn simple_func(
    name: Symbol,
    params: Vec<HirParam>,
    ret_ty: TypeId,
    statements: Vec<HirStatement>,
) -> HirFunction {
    HirFunction {
        name,
        type_params: Vec::new(),
        params,
        cli_args: None,
        ret_ty: Some(ret_ty),
        err_ty: None,
        body: Some(HirBlock {
            statements,
            expr: None,
            span: span(),
            discipline: DoDiscipline::default(),
            breakable: None,
            end: None,
        }),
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

fn fn_item(ids: &Ids, func: HirFunction) -> HirItem {
    HirItem {
        id: ids.hir(),
        def_id: ids.def(),
        annotations: Vec::new(),
        kind: HirItemKind::Function(Box::new(func)),
        span: span(),
    }
}

fn param(def: DefId, name: Symbol, ty: TypeId, mode: HirParamMode, optional: bool) -> HirParam {
    HirParam {
        def_id: def,
        name,
        ty,
        mode,
        optional,
        sponte: optional,
        default: None,
        span: span(),
    }
}

fn emit_module(module: &HirModule, interner: &Interner, types: &TypeTable) -> String {
    let mut codegen = RustCodegen::new_with_types(module, interner, types);
    let mut tokens = codegen.display_tokens().clone();
    tokens.true_ = "true".into();
    tokens.false_ = "false".into();
    codegen.set_display_tokens(tokens);
    codegen.generate(module, types, interner).unwrap().code
}

fn compile_check_with_stub(label: &str, snippet: &str) {
    let source = format!(
        r#"{snippet}
mod faber {{
    use std::collections::HashMap;
    #[derive(Clone, Debug)]
    pub enum Valor {{
        Nihil,
        Textus(String),
        Numerus(i64),
        Fractus(f64),
        Verum(bool),
        Octeti(Vec<u8>),
        Tabula(HashMap<String, Valor>),
        Lista(Vec<Valor>),
        Tensor(Vec<Valor>),
    }}
    impl Valor {{
        pub fn is_nihil(&self) -> bool {{ matches!(self, Self::Nihil) }}
    }}
    impl From<String> for Valor {{
        fn from(value: String) -> Self {{ Self::Textus(value) }}
    }}
    impl From<HashMap<String, Valor>> for Valor {{
        fn from(value: HashMap<String, Valor>) -> Self {{ Self::Tabula(value) }}
    }}
    #[derive(Clone, Debug)]
    pub struct Magnus(pub i64);
    impl Magnus {{
        pub fn clone(v: &Self) -> Self {{ Self(v.0) }}
        pub fn from_u64(v: u64) -> Self {{ Self(v as i64) }}
    }}
    #[derive(Clone, Debug)]
    pub struct Instans(pub i64);
    impl Instans {{
        pub fn try_from_valor(_v: &Valor, _p: InstansPraecisio) -> Option<Self> {{ None }}
    }}
    #[derive(Clone, Copy, Debug)]
    pub enum InstansPraecisio {{ Secunda }}
    pub trait FaberZero {{
        fn faber_zero() -> Self;
    }}
    impl FaberZero for String {{
        fn faber_zero() -> Self {{ String::new() }}
    }}
    pub trait FromValor: Sized {{
        fn from_valor(v: &Valor) -> Option<Self>;
    }}
    impl FromValor for String {{
        fn from_valor(v: &Valor) -> Option<Self> {{
            match v {{ Valor::Textus(s) => Some(s.clone()), _ => None }}
        }}
    }}
    impl FromValor for i64 {{
        fn from_valor(v: &Valor) -> Option<Self> {{
            match v {{ Valor::Numerus(n) => Some(*n), _ => None }}
        }}
    }}
    impl FromValor for bool {{
        fn from_valor(v: &Valor) -> Option<Self> {{
            match v {{ Valor::Verum(b) => Some(*b), _ => None }}
        }}
    }}
    impl FromValor for Vec<u8> {{
        fn from_valor(_v: &Valor) -> Option<Self> {{ None }}
    }}
    impl FromValor for Magnus {{
        fn from_valor(_v: &Valor) -> Option<Self> {{ None }}
    }}
    impl<T: FromValor> FromValor for HashMap<String, T> {{
        fn from_valor(_v: &Valor) -> Option<Self> {{ None }}
    }}
    impl FromValor for Valor {{
        fn from_valor(v: &Valor) -> Option<Self> {{ Some(v.clone()) }}
    }}
}}
"#
    );
    let dir = std::env::temp_dir().join(format!(
        "faber-narrowed-from-valor-{label}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("probe.rs");
    std::fs::write(&input, source).unwrap();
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
        "rustc failed:\n{}\n--- emitted ---\n{snippet}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn narrowed_option_valor_locals_and_plain_control_compile() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();

    let void_ty = types.primitive(Primitive::Void);
    let none_ty = types.primitive(Primitive::None);
    let bool_ty = types.primitive(Primitive::Bool);
    let int_ty = types.primitive(Primitive::Int);
    let str_ty = types.primitive(Primitive::String);
    let val_ty = types.primitive(Primitive::Value);
    let b8_ty = types.intern(Type::Bits(BitsWidth::B8));
    let bytes_ty = types.intern(Type::Array(b8_ty));
    let opt_val_ty = types.intern(Type::Option(val_ty));
    let map_ty = types.intern(Type::Map(str_ty, val_ty));

    let raw_sym = interner.intern("raw");
    let out_sym = interner.intern("out");
    let fallback_sym = interner.intern("fallback");
    let empty_sym = interner.intern("");

    let make_guard_fn = |name: &str,
                         target_ty: TypeId,
                         fallback: HirExpression,
                         fallback_param: Option<HirParam>,
                         interner: &mut Interner| {
        let raw_def = ids.def();
        let out_def = ids.def();
        let init_def = ids.def();
        let mut params = vec![param(
            init_def,
            raw_sym,
            opt_val_ty,
            HirParamMode::Owned,
            false,
        )];
        if let Some(p) = fallback_param {
            params.push(p);
        }
        let guard = nil_guard_return(
            &ids,
            void_ty,
            bool_ty,
            none_ty,
            opt_val_ty,
            raw_def,
            fallback.clone(),
        );
        let conv = conversion_expr(
            &ids,
            path_expr(&ids, raw_def, val_ty),
            target_ty,
            Some(fallback),
        );
        let out_local = local_stmt(&ids, out_def, out_sym, target_ty, conv);
        let ret = HirStatement {
            id: ids.hir(),
            kind: HirStatementKind::Return(Some(path_expr(&ids, out_def, target_ty))),
            span: span(),
        };
        fn_item(
            &ids,
            simple_func(
                interner.intern(name),
                params,
                target_ty,
                vec![
                    local_stmt(
                        &ids,
                        raw_def,
                        raw_sym,
                        opt_val_ty,
                        path_expr(&ids, init_def, opt_val_ty),
                    ),
                    guard,
                    out_local,
                    ret,
                ],
            ),
        )
    };

    let int_fb_def = ids.def();
    let bool_fb_def = ids.def();
    let plain_def = ids.def();
    let plain_out_def = ids.def();
    let items = vec![
        make_guard_fn(
            "map_str",
            str_ty,
            expr(
                &ids,
                str_ty,
                HirExpressionKind::Literal(HirLiteral::String(empty_sym)),
            ),
            None,
            &mut interner,
        ),
        make_guard_fn(
            "map_int",
            int_ty,
            path_expr(&ids, int_fb_def, int_ty),
            Some(param(
                int_fb_def,
                fallback_sym,
                int_ty,
                HirParamMode::Owned,
                false,
            )),
            &mut interner,
        ),
        make_guard_fn(
            "map_bool",
            bool_ty,
            path_expr(&ids, bool_fb_def, bool_ty),
            Some(param(
                bool_fb_def,
                fallback_sym,
                bool_ty,
                HirParamMode::Owned,
                false,
            )),
            &mut interner,
        ),
        make_guard_fn(
            "map_bytes",
            bytes_ty,
            expr(&ids, bytes_ty, HirExpressionKind::Array(Vec::new())),
            None,
            &mut interner,
        ),
        fn_item(
            &ids,
            simple_func(
                interner.intern("plain_map"),
                vec![param(
                    plain_def,
                    raw_sym,
                    val_ty,
                    HirParamMode::Owned,
                    false,
                )],
                map_ty,
                vec![
                    local_stmt(
                        &ids,
                        plain_out_def,
                        out_sym,
                        map_ty,
                        conversion_expr(
                            &ids,
                            path_expr(&ids, plain_def, val_ty),
                            map_ty,
                            Some(expr(&ids, map_ty, HirExpressionKind::Empty)),
                        ),
                    ),
                    HirStatement {
                        id: ids.hir(),
                        kind: HirStatementKind::Return(Some(path_expr(
                            &ids,
                            plain_out_def,
                            map_ty,
                        ))),
                        span: span(),
                    },
                ],
            ),
        ),
    ];

    let module = HirModule {
        items,
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let emitted = emit_module(&module, &interner, &types);

    // Guard-shadowed narrowed locals borrow `&Valor` directly with no extra `&` or `.clone()`.
    assert!(
        emitted.contains("<String as faber::FromValor>::from_valor(l_raw)"),
        "{emitted}"
    );
    assert!(
        emitted.contains("<i64 as faber::FromValor>::from_valor(l_raw)"),
        "{emitted}"
    );
    assert!(
        emitted.contains("<bool as faber::FromValor>::from_valor(l_raw)"),
        "{emitted}"
    );
    assert!(emitted.contains("(match l_raw {"), "{emitted}");
    // Plain non-narrowed `value` control still passes `&p_raw` directly.
    assert!(
        emitted.contains("HashMap<String, faber::Valor> as faber::FromValor>::from_valor(&p_raw)"),
        "{emitted}"
    );

    compile_check_with_stub("shadowed", &emitted);
}

#[test]
fn non_shadowed_narrowed_valor_storage_shapes_borrow_payload() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();

    let void_ty = types.primitive(Primitive::Void);
    let none_ty = types.primitive(Primitive::None);
    let bool_ty = types.primitive(Primitive::Bool);
    let str_ty = types.primitive(Primitive::String);
    let i32_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));
    let inf_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::Inf));
    let inst_ty = types.primitive(Primitive::Instant);
    let val_ty = types.primitive(Primitive::Value);
    let b8_ty = types.intern(Type::Bits(BitsWidth::B8));
    let bytes_ty = types.intern(Type::Array(b8_ty));
    let opt_val_ty = types.intern(Type::Option(val_ty));
    let ref_opt_val_ty = types.access_marker(AccessMarker::Ref, opt_val_ty);
    let ref_val_ty = types.access_marker(AccessMarker::Ref, val_ty);
    let mut_val_ty = types.access_marker(AccessMarker::Mut, val_ty);
    let struct_def = ids.def();
    let struct_ty = types.intern(Type::Struct(struct_def));
    let struct_list_ty = types.intern(Type::Array(struct_ty));
    let struct_sym = interner.intern("Item");
    let field_sym = interner.intern("name");
    let raw_sym = interner.intern("raw");
    let copy_sym = interner.intern("copy");
    let out_sym = interner.intern("out");
    let empty_sym = interner.intern("");

    let make_non_shadowed_fn = |name: &str,
                                raw_ty: TypeId,
                                param_mode: HirParamMode,
                                optional: bool,
                                target_ty: TypeId,
                                fallback: HirExpression,
                                interner: &mut Interner| {
        let raw_def = ids.def();
        let copy_def = ids.def();
        let out_def = ids.def();
        let guard = nil_guard_return(
            &ids,
            void_ty,
            bool_ty,
            none_ty,
            opt_val_ty,
            raw_def,
            fallback.clone(),
        );
        let conv = conversion_expr(
            &ids,
            path_expr(&ids, raw_def, val_ty),
            target_ty,
            Some(fallback),
        );
        let mut stmts = vec![guard, local_stmt(&ids, out_def, out_sym, target_ty, conv)];
        if !optional {
            // Force a non-narrowed Option<Valor> read so guard rebinding rewinds.
            stmts.push(local_stmt(
                &ids,
                copy_def,
                copy_sym,
                opt_val_ty,
                path_expr(&ids, raw_def, opt_val_ty),
            ));
        }
        stmts.push(HirStatement {
            id: ids.hir(),
            kind: HirStatementKind::Return(Some(path_expr(&ids, out_def, target_ty))),
            span: span(),
        });
        fn_item(
            &ids,
            simple_func(
                interner.intern(name),
                vec![param(raw_def, raw_sym, raw_ty, param_mode, optional)],
                target_ty,
                stmts,
            ),
        )
    };

    let empty_str = expr(
        &ids,
        str_ty,
        HirExpressionKind::Literal(HirLiteral::String(empty_sym)),
    );
    let zero_i32 = expr(&ids, i32_ty, HirExpressionKind::Literal(HirLiteral::Int(0)));
    let zero_inf = expr(&ids, inf_ty, HirExpressionKind::Literal(HirLiteral::Int(0)));
    let empty_bytes = expr(&ids, bytes_ty, HirExpressionKind::Empty);
    let empty_list = expr(&ids, struct_list_ty, HirExpressionKind::Empty);
    let inst_fb = ids.def();
    let item_fb = ids.def();
    let make_owned_non_shadowed_with_fb =
        |name: &str, target_ty: TypeId, fb_ty: TypeId, fb_def: DefId, interner: &mut Interner| {
            let init_def = ids.def();
            let raw_def = ids.def();
            let copy_def = ids.def();
            let out_def = ids.def();
            let fallback = path_expr(&ids, fb_def, fb_ty);
            let guard = nil_guard_return(
                &ids,
                void_ty,
                bool_ty,
                none_ty,
                opt_val_ty,
                raw_def,
                fallback.clone(),
            );
            let conv = conversion_expr(
                &ids,
                path_expr(&ids, raw_def, val_ty),
                target_ty,
                Some(fallback),
            );
            fn_item(
                &ids,
                simple_func(
                    interner.intern(name),
                    vec![
                        param(init_def, raw_sym, opt_val_ty, HirParamMode::Owned, false),
                        param(
                            fb_def,
                            interner.intern("fb"),
                            fb_ty,
                            HirParamMode::Owned,
                            false,
                        ),
                    ],
                    target_ty,
                    vec![
                        local_stmt(
                            &ids,
                            raw_def,
                            raw_sym,
                            opt_val_ty,
                            path_expr(&ids, init_def, opt_val_ty),
                        ),
                        guard,
                        local_stmt(&ids, out_def, out_sym, target_ty, conv),
                        local_stmt(
                            &ids,
                            copy_def,
                            copy_sym,
                            opt_val_ty,
                            path_expr(&ids, raw_def, opt_val_ty),
                        ),
                        HirStatement {
                            id: ids.hir(),
                            kind: HirStatementKind::Return(Some(path_expr(
                                &ids, out_def, target_ty,
                            ))),
                            span: span(),
                        },
                    ],
                ),
            )
        };

    let module = HirModule {
        items: vec![
            HirItem {
                id: ids.hir(),
                def_id: struct_def,
                annotations: Vec::new(),
                kind: HirItemKind::Struct(HirStruct {
                    name: struct_sym,
                    type_params: Vec::new(),
                    fields: vec![HirField {
                        def_id: ids.def(),
                        name: field_sym,
                        ty: str_ty,
                        modifier: Some(FieldModifier::Let),
                        sponte: false,
                        annotations: Vec::new(),
                        init: None,
                        span: span(),
                    }],
                    methods: Vec::new(),
                    implements: Vec::new(),
                }),
                span: span(),
            },
            make_non_shadowed_fn(
                "owned_str",
                opt_val_ty,
                HirParamMode::Owned,
                false,
                str_ty,
                empty_str.clone(),
                &mut interner,
            ),
            make_non_shadowed_fn(
                "owned_bytes",
                opt_val_ty,
                HirParamMode::Owned,
                false,
                bytes_ty,
                empty_bytes,
                &mut interner,
            ),
            make_non_shadowed_fn(
                "owned_i32",
                opt_val_ty,
                HirParamMode::Owned,
                false,
                i32_ty,
                zero_i32,
                &mut interner,
            ),
            make_non_shadowed_fn(
                "owned_inf",
                opt_val_ty,
                HirParamMode::Owned,
                false,
                inf_ty,
                zero_inf,
                &mut interner,
            ),
            make_owned_non_shadowed_with_fb("owned_inst", inst_ty, inst_ty, inst_fb, &mut interner),
            make_owned_non_shadowed_with_fb(
                "owned_struct",
                struct_ty,
                struct_ty,
                item_fb,
                &mut interner,
            ),
            make_non_shadowed_fn(
                "owned_struct_list",
                opt_val_ty,
                HirParamMode::Owned,
                false,
                struct_list_ty,
                empty_list,
                &mut interner,
            ),
            make_non_shadowed_fn(
                "ref_nullable_str",
                ref_opt_val_ty,
                HirParamMode::Ref,
                false,
                str_ty,
                empty_str.clone(),
                &mut interner,
            ),
            make_non_shadowed_fn(
                "sponte_ref_str",
                ref_val_ty,
                HirParamMode::Ref,
                true,
                str_ty,
                empty_str.clone(),
                &mut interner,
            ),
            make_non_shadowed_fn(
                "sponte_mut_str",
                mut_val_ty,
                HirParamMode::Mut,
                true,
                str_ty,
                empty_str,
                &mut interner,
            ),
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let emitted = emit_module(&module, &interner, &types);
    assert!(
        emitted.contains("from_valor(p_raw.as_ref().unwrap())"),
        "{emitted}"
    );
    assert!(
        emitted.contains("(match p_raw.as_ref().unwrap() {"),
        "{emitted}"
    );
    assert!(
        emitted.contains("<i64 as faber::FromValor>::from_valor(p_raw.as_ref().unwrap())"),
        "{emitted}"
    );
    assert!(
        emitted
            .contains("<faber::Magnus as faber::FromValor>::from_valor(p_raw.as_ref().unwrap())"),
        "{emitted}"
    );
    assert!(
        emitted.contains("faber::Instans::try_from_valor(l_raw.as_ref().unwrap(),"),
        "{emitted}"
    );
    assert!(
        emitted.contains("match l_raw.as_ref().unwrap() { faber::Valor::Tabula"),
        "{emitted}"
    );
    assert!(emitted.contains("})(p_raw.as_ref().unwrap())"), "{emitted}");
    assert!(
        emitted.contains("fn ref_nullable_str(p_raw: &Option<faber::Valor>)"),
        "{emitted}"
    );
    assert!(
        emitted.contains("fn sponte_ref_str(p_raw: Option<&faber::Valor>)"),
        "{emitted}"
    );
    assert!(
        emitted.contains("fn sponte_mut_str(mut p_raw: Option<&mut faber::Valor>)"),
        "{emitted}"
    );
    assert!(
        emitted.contains("from_valor(p_raw.as_deref().unwrap())"),
        "{emitted}"
    );

    compile_check_with_stub("non_shadowed", &emitted);
}

#[test]
fn narrowed_option_string_boxes_into_valor() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();

    let void_ty = types.primitive(Primitive::Void);
    let none_ty = types.primitive(Primitive::None);
    let bool_ty = types.primitive(Primitive::Bool);
    let str_ty = types.primitive(Primitive::String);
    let val_ty = types.primitive(Primitive::Value);
    let opt_str_ty = types.intern(Type::Option(str_ty));
    let raw_sym = interner.intern("raw");
    let boxed_sym = interner.intern("boxed");
    let copy_sym = interner.intern("copy");

    let make_box_fn = |name: &str, force_unshadowed: bool, interner: &mut Interner| {
        let init_def = ids.def();
        let raw_def = ids.def();
        let boxed_def = ids.def();
        let copy_def = ids.def();
        let check = expr(
            &ids,
            bool_ty,
            HirExpressionKind::TypeCheck {
                positive: false,
                expr: Box::new(path_expr(&ids, raw_def, opt_str_ty)),
                ty: none_ty,
            },
        );
        let mut then_stmts = vec![local_stmt(
            &ids,
            boxed_def,
            boxed_sym,
            val_ty,
            conversion_expr(&ids, path_expr(&ids, raw_def, str_ty), val_ty, None),
        )];
        if force_unshadowed {
            // Force a non-narrowed Option<String> read so guard rebinding rewinds.
            then_stmts.push(local_stmt(
                &ids,
                copy_def,
                copy_sym,
                opt_str_ty,
                path_expr(&ids, raw_def, opt_str_ty),
            ));
        }
        let guard = HirStatement {
            id: ids.hir(),
            kind: HirStatementKind::Expr(expr(
                &ids,
                void_ty,
                HirExpressionKind::If {
                    cond: Box::new(check),
                    then_block: HirBlock::simple(then_stmts, None, span()),
                    then_catch: None,
                    else_block: None,
                },
            )),
            span: span(),
        };
        fn_item(
            &ids,
            simple_func(
                interner.intern(name),
                vec![param(
                    init_def,
                    raw_sym,
                    opt_str_ty,
                    HirParamMode::Owned,
                    false,
                )],
                void_ty,
                vec![
                    local_stmt(
                        &ids,
                        raw_def,
                        raw_sym,
                        opt_str_ty,
                        path_expr(&ids, init_def, opt_str_ty),
                    ),
                    guard,
                ],
            ),
        )
    };

    let module = HirModule {
        items: vec![
            make_box_fn("box_shadowed", false, &mut interner),
            make_box_fn("box_unshadowed", true, &mut interner),
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let emitted = emit_module(&module, &interner, &types);

    assert!(emitted.contains("if let Some(l_raw) = &l_raw"), "{emitted}");
    assert!(
        emitted.contains("faber::Valor::from(l_raw.clone())"),
        "{emitted}"
    );
    assert!(
        emitted.contains("faber::Valor::from(l_raw.clone().unwrap())"),
        "{emitted}"
    );
    compile_check_with_stub("box_string", &emitted);
}
