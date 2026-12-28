//! Regression tests for the 4 Rust emitter codegen bugs encountered when
//! compiling Stage-2 `faber-gen-pascal` (`emitters/pascal`):
//!
//! 1. Returning `self` by value from `&self` / `&mut self` methods emitted
//!    `return self;` instead of `return self.clone();` (E0308).
//! 2. An `if`/`when` expression returning `Option<Struct>` whose else branch
//!    was a struct `Ascribe` painted as `Option<Struct>` emitted `Some(())`
//!    instead of `Some(Struct { ... })` (E0308).
//! 3. A cross-module call with `inferred_borrow: Some(true)` under shared
//!    collection handles passed `&(*p_em.used_helpers.borrow())` instead of
//!    `&p_em.used_helpers` (E0308).
//! 4. An owned parameter calling an imported `&mut self` struct method lacked
//!    the `mut` binding modifier (E0596).

use crate::import_params::ImportedNamespaceInfo;
use crate::module::{CallableGenerics, FunctionParamInfo, RustCodegen};
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirField, HirFunction,
    HirId, HirItem, HirItemKind, HirLiteral, HirLocal, HirLocalSize, HirMethod, HirModule,
    HirObjectField, HirObjectKey, HirParam, HirParamMode, HirReceiver, HirStatement,
    HirStatementKind, HirStruct,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::{CallablePosture, DoDiscipline, FieldModifier};
use radix_types::{Primitive, SemanticMutability, Type, TypeId, TypeTable};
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
        body: Some(block(statements, None)),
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

fn make_param(def_id: DefId, name: Symbol, ty: TypeId) -> HirParam {
    HirParam {
        def_id,
        name,
        ty,
        mode: HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    }
}

fn make_field(
    def_id: DefId,
    name: Symbol,
    ty: TypeId,
    modifier: Option<FieldModifier>,
) -> HirField {
    HirField {
        def_id,
        name,
        ty,
        modifier,
        sponte: false,
        annotations: Vec::new(),
        init: None,
        span: span(),
    }
}

fn make_call_arg(value: HirExpression) -> HirCallArg {
    HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: value,
        span: span(),
    }
}

fn empty_module(interner: &mut Interner, items: Vec<HirItem>) -> HirModule {
    HirModule {
        items,
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: Some(interner.intern("args")),
        entry_is_async: false,
    }
}

fn empty_imported_info<'a>() -> ImportedNamespaceInfo<'a> {
    ImportedNamespaceInfo {
        specialized_nominals: Default::default(),
        modules: Default::default(),
        function_params: Default::default(),
        word_policy_params: Default::default(),
        function_effects: Default::default(),
        exports: Default::default(),
        type_paths: Default::default(),
        canonical_members: Default::default(),
        struct_fields: Default::default(),
        struct_field_defaults: Default::default(),
        imported_nominals: Default::default(),
        struct_methods: Default::default(),
        failable_method_defs: Default::default(),
        async_method_defs: Default::default(),
        mut_self_method_defs: Default::default(),
        method_return_types: Default::default(),
        method_err_types: Default::default(),
        method_params: Default::default(),
        interface_methods: Default::default(),
        enum_variants: Default::default(),
    }
}

fn compile_check(label: &str, source: &str) {
    let full = format!(
        r#"{source}
mod faber {{
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;
    pub trait FaberZero {{
        fn faber_zero() -> Self;
    }}
    impl FaberZero for bool {{
        fn faber_zero() -> Self {{ false }}
    }}
    impl FaberZero for i64 {{
        fn faber_zero() -> Self {{ 0 }}
    }}
    impl<K, V> FaberZero for Rc<RefCell<HashMap<K, V>>> {{
        fn faber_zero() -> Self {{ Rc::new(RefCell::new(HashMap::new())) }}
    }}
    pub mod display {{
        pub fn bivalens(v: bool) -> &'static str {{
            if v {{ "true" }} else {{ "false" }}
        }}
    }}
}}"#
    );
    let dir = std::env::temp_dir().join(format!(
        "faber_pascal_stage2_{}_{}_{}",
        label,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("probe.rs");
    std::fs::write(&input, &full).unwrap();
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
        "rustc rejected {label}:\n--- stderr ---\n{}\n--- source ---\n{full}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn pascal_stage2_self_return_clones_in_shared_and_mut_methods() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();

    let ty_def = DefId(1);
    let ty_name = interner.intern("Ty");
    let kind_name = interner.intern("kind");
    let kind_def = DefId(2);
    let value_ty_def = DefId(3);
    let value_ty_name = interner.intern("value_ty");
    let touch_def = DefId(4);
    let touch_name = interner.intern("touch_and_self");
    let fluent_def = DefId(5);
    let fluent_name = interner.intern("fluent_self");
    let borrow_self_def = DefId(6);
    let borrow_self_name = interner.intern("as_ref_ty");
    let self_def = ty_def;

    let int_ty = types.primitive(Primitive::Int);
    let void_ty = types.primitive(Primitive::Void);
    let bool_ty = types.primitive(Primitive::Bool);
    let ty_type = types.intern(Type::Struct(ty_def));
    let ref_ty_type = types.intern(Type::Ref(SemanticMutability::Immutable, ty_type));

    let mixed_guard = |ids: &Ids| HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Expr(expr(
            ids,
            void_ty,
            HirExpressionKind::If {
                cond: Box::new(expr(
                    ids,
                    bool_ty,
                    HirExpressionKind::Binary(
                        HirBinOp::Eq,
                        Box::new(expr(
                            ids,
                            int_ty,
                            HirExpressionKind::Field(
                                Box::new(path_expr(ids, self_def, ty_type)),
                                kind_name,
                            ),
                        )),
                        Box::new(expr(
                            ids,
                            int_ty,
                            HirExpressionKind::Literal(HirLiteral::Int(1)),
                        )),
                    ),
                )),
                then_block: block(
                    vec![HirStatement {
                        id: ids.hir(),
                        kind: HirStatementKind::Return(Some(expr(
                            ids,
                            ty_type,
                            HirExpressionKind::Ascribe {
                                source: Box::new(expr(ids, void_ty, HirExpressionKind::Empty)),
                                target: ty_type,
                                entries: Some(vec![HirObjectField {
                                    key: HirObjectKey::Ident(kind_name),
                                    value: Some(expr(
                                        ids,
                                        int_ty,
                                        HirExpressionKind::Literal(HirLiteral::Int(0)),
                                    )),
                                }]),
                            },
                        ))),
                        span: span(),
                    }],
                    None,
                ),
                then_catch: None,
                else_block: None,
            },
        )),
        span: span(),
    };

    let value_ty_method = HirMethod {
        def_id: value_ty_def,
        func: simple_func(
            value_ty_name,
            Vec::new(),
            ty_type,
            vec![
                mixed_guard(&ids),
                HirStatement {
                    id: ids.hir(),
                    kind: HirStatementKind::Return(Some(path_expr(&ids, self_def, ty_type))),
                    span: span(),
                },
            ],
        ),
        annotations: Vec::new(),
        receiver: HirReceiver::Ref,
        span: span(),
    };

    let touch_method = HirMethod {
        def_id: touch_def,
        func: simple_func(
            touch_name,
            Vec::new(),
            ty_type,
            vec![
                HirStatement {
                    id: ids.hir(),
                    kind: HirStatementKind::Expr(expr(
                        &ids,
                        int_ty,
                        HirExpressionKind::Assign(
                            Box::new(expr(
                                &ids,
                                int_ty,
                                HirExpressionKind::Field(
                                    Box::new(path_expr(&ids, self_def, ty_type)),
                                    kind_name,
                                ),
                            )),
                            Box::new(expr(
                                &ids,
                                int_ty,
                                HirExpressionKind::Literal(HirLiteral::Int(2)),
                            )),
                        ),
                    )),
                    span: span(),
                },
                mixed_guard(&ids),
                HirStatement {
                    id: ids.hir(),
                    kind: HirStatementKind::Return(Some(path_expr(&ids, self_def, ty_type))),
                    span: span(),
                },
            ],
        ),
        annotations: Vec::new(),
        receiver: HirReceiver::MutRef,
        span: span(),
    };

    let fluent_method = HirMethod {
        def_id: fluent_def,
        func: simple_func(
            fluent_name,
            Vec::new(),
            ty_type,
            vec![
                HirStatement {
                    id: ids.hir(),
                    kind: HirStatementKind::Expr(expr(
                        &ids,
                        int_ty,
                        HirExpressionKind::Assign(
                            Box::new(expr(
                                &ids,
                                int_ty,
                                HirExpressionKind::Field(
                                    Box::new(path_expr(&ids, self_def, ty_type)),
                                    kind_name,
                                ),
                            )),
                            Box::new(expr(
                                &ids,
                                int_ty,
                                HirExpressionKind::Literal(HirLiteral::Int(3)),
                            )),
                        ),
                    )),
                    span: span(),
                },
                HirStatement {
                    id: ids.hir(),
                    kind: HirStatementKind::Return(Some(path_expr(&ids, self_def, ty_type))),
                    span: span(),
                },
            ],
        ),
        annotations: Vec::new(),
        receiver: HirReceiver::MutRef,
        span: span(),
    };

    let borrow_method = HirMethod {
        def_id: borrow_self_def,
        func: simple_func(
            borrow_self_name,
            Vec::new(),
            ref_ty_type,
            vec![HirStatement {
                id: ids.hir(),
                kind: HirStatementKind::Return(Some(path_expr(&ids, self_def, ty_type))),
                span: span(),
            }],
        ),
        annotations: Vec::new(),
        receiver: HirReceiver::Ref,
        span: span(),
    };

    let hir = empty_module(
        &mut interner,
        vec![HirItem {
            id: ids.hir(),
            def_id: ty_def,
            annotations: Vec::new(),
            kind: HirItemKind::Struct(HirStruct {
                name: ty_name,
                type_params: Vec::new(),
                fields: vec![make_field(
                    kind_def,
                    kind_name,
                    int_ty,
                    Some(FieldModifier::Mut),
                )],
                methods: vec![value_ty_method, touch_method, fluent_method, borrow_method],
                implements: Vec::new(),
            }),
            span: span(),
        }],
    );

    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("emit")
        .code;
    assert_eq!(
        output.matches("self.clone()").count(),
        2,
        "expected both owned-return methods to clone self:\n{output}"
    );
    assert!(
        output.contains("pub fn fluent_self(&mut self) -> &mut Ty {"),
        "expected fluent builder signature to stay `&mut Ty`:\n{output}"
    );
    assert!(
        output.contains("pub fn as_ref_ty(&self) -> &Ty {\n        &*self\n    }"),
        "expected borrowed-return method to keep `&*self`:\n{output}"
    );
    compile_check("self_return_clone", &output);
}

#[test]
fn pascal_stage2_option_if_else_ascribe_struct_preserves_target() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();

    let info_def = DefId(1);
    let info_name = interner.intern("ParamInfo");
    let flag_def = DefId(2);
    let flag_name = interner.intern("by_ref");
    let fn_def = DefId(10);
    let fn_name = interner.intern("collect_one_param");
    let err_def = DefId(11);
    let err_name = interner.intern("err");

    let bool_ty = types.primitive(Primitive::Bool);
    let void_ty = types.primitive(Primitive::Void);
    let info_ty = types.intern(Type::Struct(info_def));
    let opt_info_ty = types.intern(Type::Option(info_ty));

    let ascribe = expr(
        &ids,
        opt_info_ty,
        HirExpressionKind::Ascribe {
            source: Box::new(expr(&ids, void_ty, HirExpressionKind::Empty)),
            target: info_ty,
            entries: Some(vec![HirObjectField {
                key: HirObjectKey::Ident(flag_name),
                value: Some(expr(
                    &ids,
                    bool_ty,
                    HirExpressionKind::Literal(HirLiteral::Bool(true)),
                )),
            }]),
        },
    );

    let if_expr = expr(
        &ids,
        opt_info_ty,
        HirExpressionKind::If {
            cond: Box::new(path_expr(&ids, err_def, bool_ty)),
            then_block: block(
                Vec::new(),
                Some(expr(
                    &ids,
                    opt_info_ty,
                    HirExpressionKind::Literal(HirLiteral::Nil),
                )),
            ),
            then_catch: None,
            else_block: Some(block(Vec::new(), Some(ascribe))),
        },
    );

    let hir = empty_module(
        &mut interner,
        vec![
            HirItem {
                id: ids.hir(),
                def_id: info_def,
                annotations: Vec::new(),
                kind: HirItemKind::Struct(HirStruct {
                    name: info_name,
                    type_params: Vec::new(),
                    fields: vec![make_field(flag_def, flag_name, bool_ty, None)],
                    methods: Vec::new(),
                    implements: Vec::new(),
                }),
                span: span(),
            },
            HirItem {
                id: ids.hir(),
                def_id: fn_def,
                annotations: Vec::new(),
                kind: HirItemKind::Function(Box::new(simple_func(
                    fn_name,
                    vec![make_param(err_def, err_name, bool_ty)],
                    opt_info_ty,
                    vec![HirStatement {
                        id: ids.hir(),
                        kind: HirStatementKind::Return(Some(if_expr)),
                        span: span(),
                    }],
                ))),
                span: span(),
            },
        ],
    );

    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("emit")
        .code;
    assert!(
        output.contains("Some(ParamInfo {"),
        "expected Some(ParamInfo {{ ... }}):\n{output}"
    );
    assert!(
        !output.contains("Some(())"),
        "unexpected Some(()):\n{output}"
    );
    compile_check("option_if_else_ascribe", &output);
}

#[test]
fn pascal_stage2_cross_module_inferred_borrow_shared_map_field_lends_rc() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();

    let emitter_def = DefId(1);
    let emitter_name = interner.intern("Emitter");
    let used_def = DefId(2);
    let used_name = interner.intern("used_helpers");
    let helpers_def = DefId(20);
    let helper_text_sym = interner.intern("helper_text");
    let param_used_def = DefId(21);
    let fn_def = DefId(10);
    let fn_name = interner.intern("render");
    let em_def = DefId(11);
    let em_name = interner.intern("em");
    let alias_def = DefId(12);
    let alias_name = interner.intern("alias_used");

    let str_ty = types.primitive(Primitive::String);
    let bool_ty = types.primitive(Primitive::Bool);
    let map_ty = types.intern(Type::Map(str_ty, bool_ty));
    let emitter_ty = types.intern(Type::Struct(emitter_def));

    let call_expr = expr(
        &ids,
        str_ty,
        HirExpressionKind::MethodCall(
            Box::new(path_expr(&ids, helpers_def, emitter_ty)),
            helper_text_sym,
            Vec::new(),
            vec![make_call_arg(expr(
                &ids,
                map_ty,
                HirExpressionKind::Field(Box::new(path_expr(&ids, em_def, emitter_ty)), used_name),
            ))],
            None,
        ),
    );

    // An unmarked local alias of the map field enables shared Rc<RefCell<...>>
    // collection handles for this module.
    let alias_stmt = HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Local(HirLocal {
            def_id: alias_def,
            name: alias_name,
            ty: Some(map_ty),
            init: Some(expr(
                &ids,
                map_ty,
                HirExpressionKind::Field(Box::new(path_expr(&ids, em_def, emitter_ty)), used_name),
            )),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: span(),
    };

    let hir = empty_module(
        &mut interner,
        vec![
            HirItem {
                id: ids.hir(),
                def_id: emitter_def,
                annotations: Vec::new(),
                kind: HirItemKind::Struct(HirStruct {
                    name: emitter_name,
                    type_params: Vec::new(),
                    fields: vec![make_field(
                        used_def,
                        used_name,
                        map_ty,
                        Some(FieldModifier::Mut),
                    )],
                    methods: Vec::new(),
                    implements: Vec::new(),
                }),
                span: span(),
            },
            HirItem {
                id: ids.hir(),
                def_id: fn_def,
                annotations: Vec::new(),
                kind: HirItemKind::Function(Box::new(simple_func(
                    fn_name,
                    vec![make_param(em_def, em_name, emitter_ty)],
                    str_ty,
                    vec![
                        alias_stmt,
                        HirStatement {
                            id: ids.hir(),
                            kind: HirStatementKind::Return(Some(call_expr)),
                            span: span(),
                        },
                    ],
                ))),
                span: span(),
            },
        ],
    );

    let mut info = empty_imported_info();
    info.modules.insert(helpers_def, vec!["helpers".to_owned()]);
    info.function_params.insert(
        (helpers_def, "helper_text".to_owned()),
        vec![FunctionParamInfo {
            def_id: param_used_def,
            ty: map_ty,
            mode: HirParamMode::Owned,
            inferred_borrow: Some(true),
            optional: false,
            default: None,
            default_literal: None,
            default_uncarried: false,
            generics: CallableGenerics::default(),
        }],
    );

    let mut codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    codegen.set_imported_namespace_info(info);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("emit")
        .code;
    assert!(
        output.contains("crate::helpers::helper_text(&(*p_em).used_helpers)"),
        "expected Rc handle borrow for cross-module inferred_borrow param:\n{output}"
    );
    assert!(
        !output.contains(".borrow())"),
        "unexpected temporary RefCell borrow passed to Rc parameter:\n{output}"
    );

    let full = format!(
        r#"{output}
mod helpers {{
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;
    pub fn helper_text(p_used: &Rc<RefCell<HashMap<String, bool>>>) -> String {{
        format!("{{}}", p_used.borrow().len())
    }}
}}"#
    );
    compile_check("cross_module_shared_map_borrow", &full);
}

#[test]
fn pascal_stage2_owned_param_calling_imported_mut_self_method_is_mut() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();

    let state_def = DefId(1);
    let emitter_def = DefId(2);
    let class_of_sym = interner.intern("class_of");
    let fn_def = DefId(10);
    let fn_name = interner.intern("classify_param_ty");
    let em_def = DefId(11);
    let em_name = interner.intern("em");
    let ty_id_def = DefId(12);
    let ty_id_name = interner.intern("ty_id");

    let int_ty = types.primitive(Primitive::Int);
    let emitter_ty = types.intern(Type::Struct(emitter_def));

    let call_expr = expr(
        &ids,
        int_ty,
        HirExpressionKind::MethodCall(
            Box::new(path_expr(&ids, em_def, emitter_ty)),
            class_of_sym,
            Vec::new(),
            vec![make_call_arg(path_expr(&ids, ty_id_def, int_ty))],
            None,
        ),
    );

    let cond = expr(
        &ids,
        types.primitive(Primitive::Bool),
        HirExpressionKind::Binary(
            HirBinOp::Gt,
            Box::new(path_expr(&ids, ty_id_def, int_ty)),
            Box::new(expr(
                &ids,
                int_ty,
                HirExpressionKind::Literal(HirLiteral::Int(0)),
            )),
        ),
    );
    let ret_expr = expr(
        &ids,
        int_ty,
        HirExpressionKind::If {
            cond: Box::new(cond),
            then_block: block(Vec::new(), Some(call_expr)),
            then_catch: None,
            else_block: Some(block(
                Vec::new(),
                Some(expr(
                    &ids,
                    int_ty,
                    HirExpressionKind::Literal(HirLiteral::Int(0)),
                )),
            )),
        },
    );

    let hir = empty_module(
        &mut interner,
        vec![HirItem {
            id: ids.hir(),
            def_id: fn_def,
            annotations: Vec::new(),
            kind: HirItemKind::Function(Box::new(simple_func(
                fn_name,
                vec![
                    make_param(em_def, em_name, emitter_ty),
                    make_param(ty_id_def, ty_id_name, int_ty),
                ],
                int_ty,
                vec![HirStatement {
                    id: ids.hir(),
                    kind: HirStatementKind::Return(Some(ret_expr)),
                    span: span(),
                }],
            ))),
            span: span(),
        }],
    );

    let mut info = empty_imported_info();
    info.modules.insert(state_def, vec!["state".to_owned()]);
    info.type_paths
        .insert(emitter_def, "state::Emitter".to_owned());
    info.mut_self_method_defs
        .insert((emitter_def, "class_of".to_owned()));
    info.method_return_types
        .insert((emitter_def, "class_of".to_owned()), int_ty);
    info.method_params.insert(
        (emitter_def, "class_of".to_owned()),
        vec![FunctionParamInfo {
            def_id: DefId(99),
            ty: int_ty,
            mode: HirParamMode::Owned,
            inferred_borrow: Some(false),
            optional: false,
            default: None,
            default_literal: None,
            default_uncarried: false,
            generics: CallableGenerics::default(),
        }],
    );

    let mut codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    codegen.set_imported_namespace_info(info);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("emit")
        .code;
    assert!(
        output.contains("mut p_em: state::Emitter"),
        "expected `mut` on owned param calling imported &mut self method:\n{output}"
    );

    let full = format!(
        r#"{output}
mod state {{
    #[derive(Clone)]
    pub struct Emitter {{
        pub err: i64,
    }}
    impl Emitter {{
        pub fn class_of(&mut self, ty_id: i64) -> i64 {{
            self.err = ty_id;
            ty_id
        }}
    }}
}}"#
    );
    compile_check("imported_mut_self_param", &full);
}
