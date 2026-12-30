use std::process::Command;

use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirConst, HirExpression, HirExpressionKind, HirId, HirItem, HirItemKind, HirLiteral,
    HirModule, HirPattern, HirStruct,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, Type, TypeTable};

use crate::error_delivery::{ErrorDelivery, error_delivery};
use crate::expr::generate_expr;
use crate::expr::generate_type_test_pattern;
use crate::heritage::{
    generate_heritage_items, union_member_variant_name, union_member_variant_names,
};
use crate::module::{ImportedNamespaceInfo, RustCodegen};

fn empty_imported_namespace_info<'a>() -> ImportedNamespaceInfo<'a> {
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

#[test]
fn disambiguates_same_named_nominal_union_members_and_round_trips() {
    let mut types = TypeTable::new();
    let bool_ty = types.primitive(Primitive::Bool);
    let mut interner = Interner::new();
    let span = Span::new(0, 0);

    let local_socket_def = DefId(10);
    let local_sock_binding_def = DefId(11);
    let conn_socket_def = DefId(20);
    let unix_socket_def = DefId(21);
    let listener_def = DefId(22);
    let foo_bar_item_def = DefId(30);
    let foo_underscore_bar_item_def = DefId(31);
    let raw_dup_a = DefId(40);
    let raw_dup_b = DefId(41);

    let local_socket_ty = types.intern(Type::Struct(local_socket_def));
    let conn_socket_ty = types.intern(Type::Struct(conn_socket_def));
    let unix_socket_ty = types.intern(Type::Struct(unix_socket_def));
    let listener_ty = types.intern(Type::Struct(listener_def));
    let foo_bar_item_ty = types.intern(Type::Struct(foo_bar_item_def));
    let foo_underscore_bar_item_ty = types.intern(Type::Struct(foo_underscore_bar_item_def));
    let raw_dup_a_ty = types.intern(Type::Struct(raw_dup_a));
    let raw_dup_b_ty = types.intern(Type::Struct(raw_dup_b));

    let socket_union_members = vec![conn_socket_ty, unix_socket_ty];
    let socket_union_ty = types.intern(Type::Union(socket_union_members.clone()));
    let unaffected_members = vec![conn_socket_ty, listener_ty];
    let local_vs_unix_members = vec![local_socket_ty, unix_socket_ty];
    let expanded_members = vec![conn_socket_ty, unix_socket_ty, listener_ty];
    let expanded_ty = types.intern(Type::Union(expanded_members.clone()));
    let unaffected_ty = types.intern(Type::Union(unaffected_members.clone()));
    let sep_members = vec![foo_bar_item_ty, foo_underscore_bar_item_ty];
    let raw_dup_members = vec![raw_dup_a_ty, raw_dup_b_ty];

    let local_socket_item = HirItem {
        id: HirId(local_socket_def.0),
        def_id: local_socket_def,
        annotations: vec![],
        kind: HirItemKind::Struct(HirStruct {
            name: interner.intern("Socket"),
            type_params: vec![],
            implements: vec![],
            fields: vec![],
            methods: vec![],
        }),
        span,
    };
    let sock_binding_item = HirItem {
        id: HirId(local_sock_binding_def.0),
        def_id: local_sock_binding_def,
        annotations: vec![],
        kind: HirItemKind::Constant(HirConst {
            name: interner.intern("socket"),
            ty: Some(socket_union_ty),
            value: HirExpression {
                id: HirId(12),
                kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
                ty: None,
                span,
            },
            mutable: false,
            is_await: false,
            statica: None,
        }),
        span,
    };
    let raw_a_item = HirItem {
        id: HirId(raw_dup_a.0),
        def_id: raw_dup_a,
        annotations: vec![],
        kind: HirItemKind::Struct(HirStruct {
            name: interner.intern("Dup"),
            type_params: vec![],
            implements: vec![],
            fields: vec![],
            methods: vec![],
        }),
        span,
    };
    let raw_b_item = HirItem {
        id: HirId(raw_dup_b.0),
        def_id: raw_dup_b,
        annotations: vec![],
        kind: HirItemKind::Struct(HirStruct {
            name: interner.intern("Dup"),
            type_params: vec![],
            implements: vec![],
            fields: vec![],
            methods: vec![],
        }),
        span,
    };

    let module = HirModule {
        items: vec![local_socket_item, sock_binding_item, raw_a_item, raw_b_item],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let mut info = empty_imported_namespace_info();
    info.type_paths
        .insert(conn_socket_def, "crate::net::connection::Socket".into());
    info.type_paths
        .insert(unix_socket_def, "crate::net::unix::Socket".into());
    info.type_paths
        .insert(listener_def, "crate::net::listener::Listener".into());
    info.type_paths
        .insert(foo_bar_item_def, "crate::foo::bar::Item".into());
    info.type_paths
        .insert(foo_underscore_bar_item_def, "crate::foo_bar::Item".into());

    let mut codegen = RustCodegen::new_with_types(&module, &interner, &types);
    codegen.set_imported_namespace_info(info);

    // Unaffected unions preserve their exact leaf variant and wrapper names.
    let unaffected_wrapper = codegen.union_wrapper_name_for(&unaffected_members, &types);
    assert_eq!(unaffected_wrapper, "__U_Socket_Listener");
    assert_eq!(
        union_member_variant_names(&codegen, &unaffected_members, &types),
        vec!["Socket", "Listener"]
    );

    // Same-named nominal members across modules get distinct path-qualified names.
    let socket_wrapper = codegen.union_wrapper_name_for(&socket_union_members, &types);
    assert_eq!(
        socket_wrapper,
        "__U_net__connection__Socket_net__unix__Socket"
    );
    assert_eq!(
        union_member_variant_names(&codegen, &socket_union_members, &types),
        vec!["net__connection__Socket", "net__unix__Socket"]
    );

    // Local vs imported collision also produces a distinct wrapper and variants.
    let local_vs_unix_wrapper = codegen.union_wrapper_name_for(&local_vs_unix_members, &types);
    assert_ne!(local_vs_unix_wrapper, socket_wrapper);
    assert_eq!(
        union_member_variant_names(&codegen, &local_vs_unix_members, &types),
        vec!["Socket", "net__unix__Socket"]
    );

    // Path separator `__` keeps `foo::bar::Item` and `foo_bar::Item` distinct.
    assert_eq!(
        union_member_variant_names(&codegen, &sep_members, &types),
        vec!["foo__bar__Item", "foo_bar__Item"]
    );

    // Unqualified duplicate local DefIds still disambiguate deterministically.
    assert_eq!(
        union_member_variant_names(&codegen, &raw_dup_members, &types),
        vec!["Dup_d40", "Dup_d41"]
    );

    // Error delivery uses each union's own variant table (preserving unaffected
    // source names and targeting disambiguated destination names).
    assert_eq!(
        error_delivery(
            &codegen,
            Some(conn_socket_ty),
            Some(socket_union_ty),
            &types
        )
        .expect("member delivery"),
        ErrorDelivery::Member {
            wrapper: socket_wrapper.clone(),
            variant: "net__connection__Socket".into(),
        }
    );
    assert_eq!(
        error_delivery(&codegen, Some(unaffected_ty), Some(expanded_ty), &types)
            .expect("sub-union delivery"),
        ErrorDelivery::SubUnion {
            source: "__U_Socket_Listener".into(),
            arms: vec![
                (
                    "Socket".into(),
                    "__U_net__connection__Socket_net__unix__Socket_Listener::net__connection__Socket".into(),
                ),
                (
                    "Listener".into(),
                    "__U_net__connection__Socket_net__unix__Socket_Listener::Listener".into(),
                ),
            ],
        }
    );

    // Pattern emission selects each distinct variant.
    let mut pat_conn = CodeWriter::new();
    generate_type_test_pattern(
        &codegen,
        &HirPattern::TypeTest {
            ty: conn_socket_ty,
            binding: None,
            candidate: None,
        },
        Some(socket_union_ty),
        &types,
        &mut pat_conn,
    )
    .expect("conn pattern emits");
    let pat_conn = pat_conn.finish();
    assert_eq!(
        pat_conn,
        "__U_net__connection__Socket_net__unix__Socket::net__connection__Socket(_)"
    );

    let mut pat_unix = CodeWriter::new();
    generate_type_test_pattern(
        &codegen,
        &HirPattern::TypeTest {
            ty: unix_socket_ty,
            binding: None,
            candidate: None,
        },
        Some(socket_union_ty),
        &types,
        &mut pat_unix,
    )
    .expect("unix pattern emits");
    let pat_unix = pat_unix.finish();
    assert_eq!(
        pat_unix,
        "__U_net__connection__Socket_net__unix__Socket::net__unix__Socket(_)"
    );

    // Type-test (`est`) expressions select the matching disambiguated variant.
    let emit_type_check = |target_ty| {
        let expr = HirExpression {
            id: HirId(200),
            kind: HirExpressionKind::TypeCheck {
                positive: true,
                expr: Box::new(HirExpression {
                    id: HirId(201),
                    kind: HirExpressionKind::Path(local_sock_binding_def),
                    ty: Some(socket_union_ty),
                    span,
                }),
                ty: target_ty,
            },
            ty: Some(bool_ty),
            span,
        };
        let mut w = CodeWriter::new();
        generate_expr(&codegen, &expr, &types, &mut w, false, false, false)
            .expect("type check emits");
        w.finish()
    };
    let is_conn = emit_type_check(conn_socket_ty);
    let is_unix = emit_type_check(unix_socket_ty);
    assert_eq!(
        is_conn,
        "matches!(socket, __U_net__connection__Socket_net__unix__Socket::net__connection__Socket(_))"
    );
    assert_eq!(
        is_unix,
        "matches!(socket, __U_net__connection__Socket_net__unix__Socket::net__unix__Socket(_))"
    );

    // Direct helper matches the emitted variant name.
    assert_eq!(
        union_member_variant_name(&codegen, &socket_union_members, conn_socket_ty, &types),
        "net__connection__Socket"
    );
    assert_eq!(
        union_member_variant_name(&codegen, &socket_union_members, unix_socket_ty, &types),
        "net__unix__Socket"
    );

    // Emit the union wrapper items and compile + execute them with distinct
    // two-module payloads using rustc --edition 2024.
    let mut emitted_writer = CodeWriter::new();
    generate_heritage_items(&codegen, &module, &types, &mut emitted_writer)
        .expect("union wrappers emit");
    let emitted = emitted_writer.finish();
    assert!(emitted.contains("net__connection__Socket(crate::net::connection::Socket)"));
    assert!(emitted.contains("net__unix__Socket(crate::net::unix::Socket)"));

    let probe = format!(
        r#"
#![allow(non_camel_case_types, non_snake_case, dead_code)]
mod faber {{
    pub trait FaberZero {{ fn faber_zero() -> Self; }}
}}
pub mod net {{
    pub mod connection {{
        #[derive(Clone, Debug, PartialEq)]
        pub struct Socket {{ pub id: i64 }}
        impl crate::faber::FaberZero for Socket {{
            fn faber_zero() -> Self {{ Self {{ id: 0 }} }}
        }}
    }}
    pub mod unix {{
        #[derive(Clone, Debug, PartialEq)]
        pub struct Socket {{ pub id: i64, pub path: String }}
        impl crate::faber::FaberZero for Socket {{
            fn faber_zero() -> Self {{ Self {{ id: 0, path: String::new() }} }}
        }}
    }}
    pub mod listener {{
        #[derive(Clone, Debug, PartialEq)]
        pub struct Listener {{ pub port: i64 }}
        impl crate::faber::FaberZero for Listener {{
            fn faber_zero() -> Self {{ Self {{ port: 0 }} }}
        }}
    }}
}}
#[derive(Clone, Debug, PartialEq)]
pub struct Socket {{ pub tag: u8 }}
impl crate::faber::FaberZero for Socket {{
    fn faber_zero() -> Self {{ Self {{ tag: 0 }} }}
}}
{emitted}
fn socket_id(socket: {socket_wrapper}) -> i64 {{
    match socket {{
        {socket_wrapper}::net__connection__Socket(sock) => sock.id,
        {socket_wrapper}::net__unix__Socket(sock) => sock.id,
    }}
}}
fn round_trip_desc(socket: {socket_wrapper}) -> String {{
    match socket {{
        {socket_wrapper}::net__connection__Socket(sock) => format!("tcp:{{}}", sock.id),
        {socket_wrapper}::net__unix__Socket(sock) => format!("unix:{{}}:{{}}", sock.id, sock.path),
    }}
}}
fn main() {{
    let tcp = {socket_wrapper}::from(crate::net::connection::Socket {{ id: 42 }});
    let unix = {socket_wrapper}::from(crate::net::unix::Socket {{ id: 7, path: "/tmp/s.sock".into() }});

    let socket = tcp.clone();
    assert!({is_conn});
    assert!(!{is_unix});
    assert!(matches!(&socket, {pat_conn}));
    assert!(!matches!(&socket, {pat_unix}));
    assert_eq!(socket_id(tcp.clone()), 42);
    assert_eq!(round_trip_desc(tcp), "tcp:42");

    let socket = unix.clone();
    assert!(!{is_conn});
    assert!({is_unix});
    assert!(!matches!(&socket, {pat_conn}));
    assert!(matches!(&socket, {pat_unix}));
    assert_eq!(socket_id(unix.clone()), 7);
    assert_eq!(round_trip_desc(unix), "unix:7:/tmp/s.sock");
}}
"#
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("probe.rs");
    let bin = dir.path().join("probe");
    std::fs::write(&src, &probe).expect("write probe");
    let compile = Command::new("rustc")
        .args(["--edition", "2024", &src.to_string_lossy(), "-o"])
        .arg(&bin)
        .output()
        .expect("run rustc");
    assert!(
        compile.status.success(),
        "rustc failed:\n{}\n--- source ---\n{probe}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = Command::new(&bin).output().expect("run probe");
    assert!(
        run.status.success(),
        "probe failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
}
