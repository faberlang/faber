//! Unit tests for identity-aware `[[library_members]]` projection in [`FaberCodegen`].

use crate::surface::{InterfaceLibraryIdentity, InterfaceMemberKind, KeywordSurface};
use crate::{FaberCodegen, TypeBindingKind, empty_presentation};
use handroll::FxHashMap;
use radix_hir::{
    DefId, HirAuthoredTypeUse, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirFunction,
    HirId, HirImport, HirImportItem, HirItem, HirItemKind, HirLocal, HirLocalSize, HirModule,
    HirOwnerRef, HirParam, HirParamMode, HirStatement, HirStatementKind, HirTypeForm,
    HirTypeFormHead, HirTypeSite, HirTypeSlot,
};
use radix_lexer::{Interner, Span, Symbol, TokenKind};
use radix_semantic::scope::{ImportedLibraryMemberRef, ImportedLibraryMembers};
use radix_syntax::{CallablePosture, DoDiscipline, Visibility};
use radix_types::{Primitive, Type, TypeId, TypeTable, USER_DEF_ID_BASE};

const fn udef(n: u32) -> DefId {
    DefId(USER_DEF_ID_BASE + n)
}

struct DeLikeSurface;

impl KeywordSurface for DeLikeSurface {
    fn keyword(&self, kind: TokenKind) -> &str {
        match kind {
            TokenKind::Importa => "importiere",
            TokenKind::Ex => "aus",
            TokenKind::Sit => "sei",
            TokenKind::Ut => "als",
            TokenKind::Functio => "funktion",
            TokenKind::Redde => "zurück",
            TokenKind::Incipit => "start",
            _ => "kw",
        }
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        match kind {
            TypeBindingKind::Primitive(Primitive::String) => "text",
            TypeBindingKind::ParamSigned => "vorzeichenbehaftet",
            TypeBindingKind::Primitive(Primitive::Int) => "ganzzahl",
            TypeBindingKind::Primitive(Primitive::Void) => "leer",
            _ => "typ",
        }
    }

    fn library_member_surface(
        &self,
        identity: &InterfaceLibraryIdentity,
        owner: Option<&str>,
        kind: InterfaceMemberKind,
        canonical: &str,
    ) -> Option<String> {
        match (
            identity.provider.as_str(),
            identity.module_path.as_slice(),
            owner,
            kind,
            canonical,
        ) {
            ("norma", [m], None, InterfaceMemberKind::Function, "digest_file") if m == "fs" => {
                Some("dateiprüfsumme".to_owned())
            }
            ("norma", [m], None, InterfaceMemberKind::Const, "out") if m == "console" => {
                Some("ausgabe".to_owned())
            }
            ("norma", [m], Some("Collector"), InterfaceMemberKind::Method, "sink")
                if m == "sink" =>
            {
                Some("einspeisen".to_owned())
            }
            ("norma", [m], Some("Sink"), InterfaceMemberKind::Method, "flush") if m == "sink" => {
                Some("spülen".to_owned())
            }
            ("norma", [m], None, InterfaceMemberKind::Type, "Socket") if m == "websocket" => {
                Some("Nexus".to_owned())
            }
            _ => None,
        }
    }
}

fn norma_identity(module: &str) -> InterfaceLibraryIdentity {
    InterfaceLibraryIdentity {
        provider: "norma".to_owned(),
        package: None,
        module_path: vec![module.to_owned()],
    }
}

fn expr(id: u32, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: Span::default(),
    }
}

fn pos_arg(arg: HirExpression) -> HirCallArg {
    HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: arg,
        span: Span::default(),
    }
}

fn param(def_id: DefId, name: Symbol, ty: TypeId) -> HirParam {
    HirParam {
        def_id,
        name,
        ty,
        mode: HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: Span::default(),
    }
}

fn block(statements: Vec<HirStatement>) -> HirBlock {
    HirBlock {
        statements,
        expr: None,
        span: Span::default(),
        discipline: DoDiscipline::default(),
        breakable: None,
        end: None,
    }
}

fn func(
    name: Symbol,
    params: Vec<HirParam>,
    ret_ty: TypeId,
    statements: Vec<HirStatement>,
) -> Box<HirFunction> {
    Box::new(HirFunction {
        name,
        type_params: Vec::new(),
        params,
        cli_args: None,
        ret_ty: Some(ret_ty),
        err_ty: None,
        body: Some(block(statements)),
        posture: CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
        is_kernel: false,
        field_walk_instance: false,
        field_walk_template: false,
        test: None,
    })
}

#[test]
fn module_qualified_call_and_const_project_while_local_receiver_does_not() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);

    let fs_sym = interner.intern("fs");
    let digest_sym = interner.intern("digest_file");
    let console_sym = interner.intern("console");
    let out_sym = interner.intern("out");
    let p_sym = interner.intern("p");
    let probe_sym = interner.intern("probe");

    let fs_def = udef(10);
    let console_def = udef(11);
    let local_fs_def = udef(12);
    let p_def = udef(13);
    let probe_def = udef(14);
    let local_struct_def = udef(15);
    let local_struct_ty = types.intern(Type::Struct(local_struct_def));

    let mut imported_library = ImportedLibraryMembers::default();
    imported_library.module_bindings.insert(fs_def, fs_sym);
    imported_library
        .module_bindings
        .insert(console_def, console_sym);
    imported_library.namespace_members.insert(
        (fs_sym, digest_sym),
        ImportedLibraryMemberRef {
            identity: norma_identity("fs"),
            kind: InterfaceMemberKind::Function,
            canonical: "digest_file".to_owned(),
        },
    );
    imported_library.namespace_members.insert(
        (console_sym, out_sym),
        ImportedLibraryMemberRef {
            identity: norma_identity("console"),
            kind: InterfaceMemberKind::Const,
            canonical: "out".to_owned(),
        },
    );

    let ns_call = expr(
        1,
        HirExpressionKind::MethodCall(
            Box::new(expr(2, HirExpressionKind::Path(fs_def), None)),
            digest_sym,
            Vec::new(),
            vec![pos_arg(expr(
                3,
                HirExpressionKind::Path(p_def),
                Some(str_ty),
            ))],
            None,
        ),
        Some(str_ty),
    );
    let local_call = expr(
        4,
        HirExpressionKind::MethodCall(
            Box::new(expr(
                5,
                HirExpressionKind::Path(local_fs_def),
                Some(local_struct_ty),
            )),
            digest_sym,
            Vec::new(),
            vec![pos_arg(expr(
                6,
                HirExpressionKind::Path(p_def),
                Some(str_ty),
            ))],
            None,
        ),
        Some(str_ty),
    );
    let const_read = expr(
        7,
        HirExpressionKind::Field(
            Box::new(expr(8, HirExpressionKind::Path(console_def), None)),
            out_sym,
        ),
        Some(str_ty),
    );

    let hir = HirModule {
        items: vec![
            HirItem {
                id: HirId(100),
                def_id: udef(100),
                kind: HirItemKind::Import(HirImport {
                    path: interner.intern("norma:fs"),
                    visibility: Visibility::Private,
                    items: vec![HirImportItem {
                        def_id: fs_def,
                        name: fs_sym,
                        alias: None,
                    }],
                    selective: false,
                    target: None,
                }),
                annotations: Vec::new(),
                span: Span::default(),
            },
            HirItem {
                id: HirId(101),
                def_id: udef(101),
                kind: HirItemKind::Import(HirImport {
                    path: interner.intern("norma:console"),
                    visibility: Visibility::Private,
                    items: vec![HirImportItem {
                        def_id: console_def,
                        name: console_sym,
                        alias: None,
                    }],
                    selective: false,
                    target: None,
                }),
                annotations: Vec::new(),
                span: Span::default(),
            },
            HirItem {
                id: HirId(102),
                def_id: probe_def,
                kind: HirItemKind::Function(func(
                    probe_sym,
                    vec![
                        param(p_def, p_sym, str_ty),
                        param(local_fs_def, fs_sym, local_struct_ty),
                    ],
                    str_ty,
                    vec![
                        HirStatement {
                            id: HirId(200),
                            kind: HirStatementKind::Expr(ns_call),
                            span: Span::default(),
                        },
                        HirStatement {
                            id: HirId(201),
                            kind: HirStatementKind::Expr(local_call),
                            span: Span::default(),
                        },
                        HirStatement {
                            id: HirId(202),
                            kind: HirStatementKind::Expr(const_read),
                            span: Span::default(),
                        },
                    ],
                )),
                annotations: Vec::new(),
                span: Span::default(),
            },
        ],
        entry: None,
        entry_args_name: None,
        entry_is_async: false,
        entry_annotations: Vec::new(),
    };

    let output = FaberCodegen::new(&types, &interner)
        .with_imported_library_members(&imported_library)
        .generate(&hir, &empty_presentation(), &DeLikeSurface)
        .expect("emit succeeds");
    assert!(
        output.code.contains("fs.dateiprüfsumme(p)"),
        "namespace call must project:\n{}",
        output.code
    );
    assert!(
        output.code.contains("fs.digest_file(p)"),
        "same-named local struct receiver must NOT project:\n{}",
        output.code
    );
    assert!(
        output.code.contains("console.ausgabe"),
        "namespace const read must project:\n{}",
        output.code
    );
}

#[test]
fn imported_nominal_methods_and_types_project_through_surface() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let void_ty = types.primitive(Primitive::Void);

    let collector_def = udef(50);
    let collector_ty = types.intern(Type::Struct(collector_def));
    let sink_def = udef(51);
    let sink_base_ty = types.intern(Type::Interface(sink_def));
    let sink_str_ty = types.intern(Type::Applied(
        sink_base_ty,
        vec![radix_types::AppliedArg::Type(str_ty)],
    ));
    let socket_def = udef(52);
    let socket_ty = types.intern(Type::Struct(socket_def));

    let c_def = udef(60);
    let s_def = udef(61);
    let sock_def = udef(62);
    let probe_def = udef(63);

    let sink_sym = interner.intern("sink");
    let flush_sym = interner.intern("flush");
    let ws_sym = interner.intern("websocket");
    let socket_sym = interner.intern("Socket");

    let mut imported_library = ImportedLibraryMembers::default();
    imported_library.nominal_owners.insert(
        collector_def,
        (norma_identity("sink"), "Collector".to_owned()),
    );
    imported_library
        .nominal_owners
        .insert(sink_def, (norma_identity("sink"), "Sink".to_owned()));
    imported_library.nominal_owners.insert(
        socket_def,
        (norma_identity("websocket"), "Socket".to_owned()),
    );

    let mut imported_types = FxHashMap::default();
    imported_types.insert(collector_ty, "sink.Collector".to_owned());
    imported_types.insert(sink_base_ty, "sink.Sink".to_owned());
    imported_types.insert(socket_ty, "websocket.Nexus".to_owned());

    let mut presentation = empty_presentation();
    presentation.authored_types.push(HirAuthoredTypeUse {
        site: HirTypeSite {
            owner: HirOwnerRef::Def(probe_def),
            slot: HirTypeSlot::Parameter(2),
        },
        form: HirTypeForm {
            ty: socket_ty,
            head: HirTypeFormHead::Named {
                def_id: socket_def,
                path: vec![ws_sym, socket_sym],
            },
            args: Vec::new(),
            label: None,
        },
    });

    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(10),
            def_id: probe_def,
            kind: HirItemKind::Function(func(
                interner.intern("probe"),
                vec![
                    param(c_def, interner.intern("c"), collector_ty),
                    param(s_def, interner.intern("s"), sink_str_ty),
                    param(sock_def, interner.intern("sock"), socket_ty),
                ],
                void_ty,
                vec![
                    HirStatement {
                        id: HirId(20),
                        kind: HirStatementKind::Expr(expr(
                            21,
                            HirExpressionKind::MethodCall(
                                Box::new(expr(
                                    22,
                                    HirExpressionKind::Path(c_def),
                                    Some(collector_ty),
                                )),
                                sink_sym,
                                Vec::new(),
                                Vec::new(),
                                None,
                            ),
                            Some(void_ty),
                        )),
                        span: Span::default(),
                    },
                    HirStatement {
                        id: HirId(23),
                        kind: HirStatementKind::Expr(expr(
                            24,
                            HirExpressionKind::MethodCall(
                                Box::new(expr(
                                    25,
                                    HirExpressionKind::Path(s_def),
                                    Some(sink_str_ty),
                                )),
                                flush_sym,
                                Vec::new(),
                                Vec::new(),
                                None,
                            ),
                            Some(void_ty),
                        )),
                        span: Span::default(),
                    },
                ],
            )),
            annotations: Vec::new(),
            span: Span::default(),
        }],
        entry: None,
        entry_args_name: None,
        entry_is_async: false,
        entry_annotations: Vec::new(),
    };

    let output = FaberCodegen::new(&types, &interner)
        .with_imported_spellings(
            &imported_types,
            &FxHashMap::default(),
            &FxHashMap::default(),
        )
        .with_imported_library_members(&imported_library)
        .generate(&hir, &presentation, &DeLikeSurface)
        .expect("emit succeeds");
    assert!(output.code.contains("c.einspeisen()"), "{}", output.code);
    assert!(output.code.contains("s.spülen()"), "{}", output.code);
    assert!(
        output.code.contains("websocket.Nexus sock"),
        "{}",
        output.code
    );
    assert!(!output.code.contains("websocket.Socket"), "{}", output.code);
}

#[test]
fn selective_import_renames_unaliased_and_preserves_collision_with_alias() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);

    let path_sym = interner.intern("norma:fs");
    let digest_sym = interner.intern("digest_file");
    let collision_sym = interner.intern("dateiprüfsumme");
    let custom_alias_sym = interner.intern("my_hash");

    let mut imported_library = ImportedLibraryMembers::default();
    imported_library.namespace_members.insert(
        (path_sym, digest_sym),
        ImportedLibraryMemberRef {
            identity: norma_identity("fs"),
            kind: InterfaceMemberKind::Function,
            canonical: "digest_file".to_owned(),
        },
    );

    let build_module = |alias: Option<Symbol>, with_collision: bool| {
        let import_def = udef(10);
        let mut stmts = Vec::new();
        if with_collision {
            stmts.push(HirStatement {
                id: HirId(30),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: udef(30),
                    name: collision_sym,
                    ty: Some(int_ty),
                    init: Some(expr(
                        31,
                        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(1)),
                        Some(int_ty),
                    )),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: HirLocalSize::None,
                }),
                span: Span::default(),
            });
        }
        stmts.push(HirStatement {
            id: HirId(32),
            kind: HirStatementKind::Expr(expr(
                33,
                HirExpressionKind::Call(
                    Box::new(expr(34, HirExpressionKind::Path(import_def), None)),
                    Vec::new(),
                    Vec::new(),
                    None,
                ),
                Some(str_ty),
            )),
            span: Span::default(),
        });

        HirModule {
            items: vec![HirItem {
                id: HirId(1),
                def_id: udef(1),
                kind: HirItemKind::Import(HirImport {
                    path: path_sym,
                    visibility: Visibility::Private,
                    items: vec![HirImportItem {
                        def_id: import_def,
                        name: digest_sym,
                        alias,
                    }],
                    selective: true,
                    target: None,
                }),
                annotations: Vec::new(),
                span: Span::default(),
            }],
            entry: Some(block(stmts)),
            entry_args_name: None,
            entry_is_async: false,
            entry_annotations: Vec::new(),
        }
    };

    // Unaliased without collision -> renames both import item and call site.
    let clean = FaberCodegen::new(&types, &interner)
        .with_imported_library_members(&imported_library)
        .generate(
            &build_module(None, false),
            &empty_presentation(),
            &DeLikeSurface,
        )
        .expect("emit clean");
    assert!(
        clean.code.contains("sei { dateiprüfsumme }"),
        "{}",
        clean.code
    );
    assert!(clean.code.contains("dateiprüfsumme()"), "{}", clean.code);
    assert!(!clean.code.contains("digest_file"), "{}", clean.code);

    // Unaliased WITH local collision -> keeps local name via `als digest_file`.
    let collided = FaberCodegen::new(&types, &interner)
        .with_imported_library_members(&imported_library)
        .generate(
            &build_module(None, true),
            &empty_presentation(),
            &DeLikeSurface,
        )
        .expect("emit collided");
    assert!(
        collided
            .code
            .contains("sei { dateiprüfsumme als digest_file }"),
        "{}",
        collided.code
    );
    assert!(collided.code.contains("digest_file()"), "{}", collided.code);

    // Explicitly aliased -> projects export and retains user alias.
    let aliased = FaberCodegen::new(&types, &interner)
        .with_imported_library_members(&imported_library)
        .generate(
            &build_module(Some(custom_alias_sym), false),
            &empty_presentation(),
            &DeLikeSurface,
        )
        .expect("emit aliased");
    assert!(
        aliased.code.contains("sei { dateiprüfsumme als my_hash }"),
        "{}",
        aliased.code
    );
    assert!(aliased.code.contains("my_hash()"), "{}", aliased.code);
}
