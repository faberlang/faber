//! Regression tests for dotted-receiver call lowering (`console.out.sink(...)` vs.
//! multi-segment namespace calls like `faber.json.stringify(...)`).

use std::collections::BTreeMap;

use crate::PassConfig;
use crate::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceMethodExport,
    InterfaceNominalKind, InterfaceNominalType, InterfaceParam, InterfaceStructExport,
    InterfaceTypeSnapshot,
};
use crate::locale::LocalePack;
use crate::passes::visibility_annotation::VisibilityTier;
use crate::test_support::analyze_source_with_config;
use radix_hir::{HirExpressionKind, HirStatementKind};
use radix_syntax::MemberVisibility;
use radix_types::{Primitive, SemanticParamMode};

fn console_interface() -> FileInterface {
    let sink_method = InterfaceMethodExport {
        name: "sink".to_owned(),
        callable: InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            params: vec![InterfaceParam {
                ty: InterfaceTypeSnapshot::Primitive(Primitive::String),
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
                axis: false,
                has_default: false,
            }],
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
            err: None,
            is_async: false,
            is_generator: false,
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        },
        visibility: MemberVisibility::Public,
        unavailable: Vec::new(),
    };

    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "ConsoleOut".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            name: "ConsoleOut".to_owned(),
            params: Vec::new(),
            fields: Vec::new(),
            methods: vec![sink_method],
            annotation_contract: None,
        }),
    });
    interface.insert(FileExport {
        name: "out".to_owned(),
        kind: FileExportKind::Const(
            InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
                kind: InterfaceNominalKind::Struct,
                name: "ConsoleOut".to_owned(),
                identity: None,
                kind_guessed: false,
            }),
            None,
        ),
    });
    interface
}

#[test]
fn module_constant_dotted_receiver_lowers_as_member_method_call() {
    let mut config = PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    config.namespace_exports = BTreeMap::from([(
        "console".to_owned(),
        BTreeMap::from([
            ("ConsoleOut".to_owned(), VisibilityTier::Public),
            ("out".to_owned(), VisibilityTier::Public),
        ]),
    )]);
    config.file_interfaces = BTreeMap::from([("console".to_owned(), console_interface())]);

    let source = r#"import from "./console" console

main {
    console.out.sink("hi")
}
"#;
    let fixture = analyze_source_with_config(source, config);
    assert!(
        fixture.result.success(),
        "console.out.sink should typecheck without flattening to out.sink: {:?}",
        fixture.result.diagnostics
    );

    let hir = fixture.result.hir.as_ref().expect("analyzed HIR");
    let body = hir.entry.as_ref().expect("entry body");
    let HirStatementKind::Expr(expr) = &body.statements[0].kind else {
        panic!("expected expression statement");
    };
    let HirExpressionKind::MethodCall(receiver, method, _, _, _) = &expr.kind else {
        panic!("expected MethodCall, got {:?}", expr.kind);
    };
    assert_eq!(fixture.interner.resolve(*method), "sink");
    assert!(
        matches!(receiver.kind, HirExpressionKind::Field(_, _)),
        "receiver should be Field(console, out), got {:?}",
        receiver.kind
    );
}

#[test]
fn multi_segment_namespace_reexport_call_still_resolves() {
    let mut config = PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let mut pkg_interface = FileInterface::new();
    pkg_interface.insert(FileExport {
        name: "sub.ping".to_owned(),
        kind: FileExportKind::Function(InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            params: Vec::new(),
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
            err: None,
            is_async: false,
            is_generator: false,
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        }),
    });
    config.namespace_exports = BTreeMap::from([(
        "pkg".to_owned(),
        BTreeMap::from([("sub.ping".to_owned(), VisibilityTier::Public)]),
    )]);
    config.file_interfaces = BTreeMap::from([("pkg".to_owned(), pkg_interface)]);

    let source = r#"import from "./pkg" pkg

main {
    pkg.sub.ping()
}
"#;
    let fixture = analyze_source_with_config(source, config);
    assert!(
        fixture.result.success(),
        "pkg.sub.ping() should resolve as a multi-segment namespace call: {:?}",
        fixture.result.diagnostics
    );

    let hir = fixture.result.hir.as_ref().expect("analyzed HIR");
    let body = hir.entry.as_ref().expect("entry body");
    let HirStatementKind::Expr(expr) = &body.statements[0].kind else {
        panic!("expected expression statement");
    };
    let HirExpressionKind::MethodCall(receiver, method, _, _, _) = &expr.kind else {
        panic!("expected MethodCall, got {:?}", expr.kind);
    };
    assert_eq!(fixture.interner.resolve(*method), "sub.ping");
    assert!(
        matches!(receiver.kind, HirExpressionKind::Path(_)),
        "receiver should be Path(pkg), got {:?}",
        receiver.kind
    );
}

#[test]
fn direct_and_nested_namespace_calls_keep_distinct_identity() {
    let mut config = PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let mut pkg_interface = FileInterface::new();
    pkg_interface.insert(FileExport {
        name: "sub.ping".to_owned(),
        kind: FileExportKind::Function(InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            params: vec![InterfaceParam {
                ty: InterfaceTypeSnapshot::Primitive(Primitive::String),
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
                axis: false,
                has_default: false,
            }],
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
            err: None,
            is_async: false,
            is_generator: false,
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        }),
    });
    let mut direct = pkg_interface.exports.get("sub.ping").unwrap().clone();
    direct.name = "ping".to_owned();
    let FileExportKind::Function(ref mut callable) = direct.kind else {
        unreachable!()
    };
    callable.params.clear();
    pkg_interface.insert(direct);
    config.namespace_exports = BTreeMap::from([(
        "pkg".to_owned(),
        BTreeMap::from([
            ("ping".to_owned(), VisibilityTier::Public),
            ("sub.ping".to_owned(), VisibilityTier::Public),
        ]),
    )]);
    config.file_interfaces = BTreeMap::from([("pkg".to_owned(), pkg_interface)]);

    let source = r#"import from "./pkg" pkg

main {
    pkg.ping()
    pkg.sub.ping("nested")
}
"#;
    let fixture = analyze_source_with_config(source, config);
    assert!(fixture.result.success(), "{:?}", fixture.result.diagnostics);
    let hir = fixture.result.hir.as_ref().expect("analyzed HIR");
    let body = hir.entry.as_ref().expect("entry body");
    for (statement, expected) in body.statements.iter().zip(["ping", "sub.ping"]) {
        let HirStatementKind::Expr(expr) = &statement.kind else {
            panic!("expected expression")
        };
        let HirExpressionKind::MethodCall(_, method, _, _, _) = &expr.kind else {
            panic!("expected method call")
        };
        assert_eq!(fixture.interner.resolve(*method), expected);
    }
    assert_eq!(body.statements.len(), 2);
}
