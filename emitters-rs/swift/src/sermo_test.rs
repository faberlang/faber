//! End-to-end Swift `sermo` / `call` / `answer` / `FaberHost` emission and execution tests.

use crate::sermo::route_to_swift_method_name;
use crate::{OutputMode, SwiftCodegen};
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirAnnotation, HirAnnotationField, HirAnnotationValue, HirBinOp, HirBlock,
    HirConversionTarget, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem,
    HirItemKind, HirLiteral, HirLocal, HirModule, HirParam, HirParamMode, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::CallablePosture;
use radix_types::{Primitive, Type, TypeId, TypeTable};
use std::process::Command;

fn route_annotation(interner: &mut Interner, route: &str, external: bool) -> HirAnnotation {
    let family = interner.intern("ad");
    let route_key = interner.intern("route");
    let route_val = interner.intern(route);
    let mut fields = vec![HirAnnotationField {
        name: route_key,
        value: HirAnnotationValue::String(route_val),
        span: Span::default(),
    }];
    if external {
        fields.push(HirAnnotationField {
            name: interner.intern("external"),
            value: HirAnnotationValue::Bool(true),
            span: Span::default(),
        });
    }
    HirAnnotation::with_fields(family, fields, Span::default())
}

fn make_func(
    name: Symbol,
    params: Vec<HirParam>,
    ret_ty: Option<TypeId>,
    body: Option<HirBlock>,
) -> Box<HirFunction> {
    Box::new(HirFunction {
        name,
        type_params: Vec::new(),
        params,
        cli_args: None,
        ret_ty,
        err_ty: None,
        body,
        is_generator: false,
        is_kernel: false,
        posture: CallablePosture::SyncFinite,
        is_async: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    })
}

fn compile_and_run_swift(files: &[(&str, &str)]) -> std::process::Output {
    compile_and_run_swift_version(files, None)
}

fn compile_and_run_swift_version(
    files: &[(&str, &str)],
    swift_version: Option<&str>,
) -> std::process::Output {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();

    let runtime_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("runtime/Sources/FaberRuntime");
    let mut rt_files = Vec::new();
    for entry in std::fs::read_dir(&runtime_dir).expect("read FaberRuntime sources") {
        let path = entry.expect("dir entry").path();
        if path.extension().is_some_and(|e| e == "swift") {
            rt_files.push(path);
        }
    }
    let mut rt_cmd = Command::new("swiftc");
    if let Some(version) = swift_version {
        rt_cmd.args(["-swift-version", version]);
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    rt_cmd.args(["-target", "arm64-apple-macos15.0"]);
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    rt_cmd.args(["-target", "x86_64-apple-macos15.0"]);
    let rt_out = rt_cmd
        .args([
            "-parse-as-library",
            "-module-name",
            "FaberRuntime",
            "-emit-module",
            "-emit-module-path",
        ])
        .arg(root.join("FaberRuntime.swiftmodule"))
        .args(["-static", "-emit-library", "-o"])
        .arg(root.join("libFaberRuntime.a"))
        .args(&rt_files)
        .output()
        .expect("compile FaberRuntime");
    assert!(
        rt_out.status.success(),
        "FaberRuntime failed to compile:\n{}",
        String::from_utf8_lossy(&rt_out.stderr)
    );

    let mut swift_paths = Vec::new();
    for (name, contents) in files {
        let path = root.join(name);
        std::fs::write(&path, contents).expect("write swift file");
        swift_paths.push(path);
    }

    let binary = root.join("program");
    let mut cmd = Command::new("swiftc");
    if let Some(version) = swift_version {
        cmd.args(["-swift-version", version]);
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    cmd.args(["-target", "arm64-apple-macos15.0"]);
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    cmd.args(["-target", "x86_64-apple-macos15.0"]);
    let build = cmd
        .args(&swift_paths)
        .arg("-o")
        .arg(&binary)
        .arg("-I")
        .arg(root)
        .arg("-L")
        .arg(root)
        .arg("-lFaberRuntime")
        .output()
        .expect("compile swift test program");
    assert!(
        build.status.success(),
        "Swift compilation failed:\n{}\n\nSources:\n{}",
        String::from_utf8_lossy(&build.stderr),
        files
            .iter()
            .map(|(n, c)| format!("=== {n} ===\n{c}"))
            .collect::<Vec<_>>()
            .join("\n")
    );

    Command::new(&binary).output().expect("run swift binary")
}

#[test]
fn route_method_name_strips_owner_and_sanitizes() {
    assert_eq!(
        route_to_swift_method_name("@faberlang/apple:macos/ax/set_frame"),
        "apple_macos_ax_set_frame"
    );
    assert_eq!(route_to_swift_method_name("host:time"), "host_time");
    assert_eq!(
        route_to_swift_method_name("@demo/app:menubar/set-title"),
        "app_menubar_set_title"
    );
}

#[test]
fn faber_answer_call_echo_and_fallback_compile_and_run() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let string_ty = types.intern(Type::Primitive(Primitive::String));
    let bool_ty = types.intern(Type::Primitive(Primitive::Bool));
    let void_ty = types.intern(Type::Primitive(Primitive::Void));
    let sermo_def = DefId(50);
    let sermo_ty = types.intern(Type::Struct(sermo_def));

    let fn_name = interner.intern("__answer_0");
    let param_name = interner.intern("name");
    let greeting_lit = interner.intern("salve, ");
    let munde_lit = interner.intern("munde");
    let expected_saluta = interner.intern("salve, munde");
    let ping_lit = interner.intern("ping");
    let fallback_lit = interner.intern("fallback");
    let saluta_route = interner.intern("@demo/salutatio:saluta");
    let echo_route = interner.intern("faber:echo");
    let missing_route = interner.intern("@demo/host:time");

    let param_def = DefId(2);
    let handler_def = DefId(1);
    let ext_def = DefId(3);

    // answer '@demo/salutatio:saluta' (string name) -> string { return "salve, " + name }
    let handler_body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(10),
            kind: HirStatementKind::Return(Some(HirExpression {
                id: HirId(11),
                kind: HirExpressionKind::Binary(
                    HirBinOp::Add,
                    Box::new(HirExpression {
                        id: HirId(12),
                        kind: HirExpressionKind::Literal(HirLiteral::String(greeting_lit)),
                        ty: Some(string_ty),
                        span: Span::default(),
                    }),
                    Box::new(HirExpression {
                        id: HirId(13),
                        kind: HirExpressionKind::Path(param_def),
                        ty: Some(string_ty),
                        span: Span::default(),
                    }),
                ),
                ty: Some(string_ty),
                span: Span::default(),
            })),
            span: Span::default(),
        }],
        None,
        Span::default(),
    );

    let assert_route_eq = |id: u32,
                           route: Symbol,
                           arg: Option<Symbol>,
                           fallback: Option<Symbol>,
                           expected: Symbol| {
        let call_expr = HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Conversion {
                source: Box::new(HirExpression {
                    id: HirId(id + 1),
                    kind: HirExpressionKind::Route {
                        route,
                        opener: arg.map(|sym| {
                            Box::new(HirExpression {
                                id: HirId(id + 2),
                                kind: HirExpressionKind::Literal(HirLiteral::String(sym)),
                                ty: Some(string_ty),
                                span: Span::default(),
                            })
                        }),
                    },
                    ty: Some(sermo_ty),
                    span: Span::default(),
                }),
                target: HirConversionTarget::Type(string_ty),
                params: Vec::new(),
                recovery: fallback.map(|sym| {
                    Box::new(HirExpression {
                        id: HirId(id + 3),
                        kind: HirExpressionKind::Literal(HirLiteral::String(sym)),
                        ty: Some(string_ty),
                        span: Span::default(),
                    })
                }),
                route: None,
                implicit: None,
            },
            ty: Some(string_ty),
            span: Span::default(),
        };
        HirStatement {
            id: HirId(id + 4),
            kind: HirStatementKind::Expr(HirExpression {
                id: HirId(id + 5),
                kind: HirExpressionKind::Assert(
                    Box::new(HirExpression {
                        id: HirId(id + 6),
                        kind: HirExpressionKind::Binary(
                            HirBinOp::Eq,
                            Box::new(call_expr),
                            Box::new(HirExpression {
                                id: HirId(id + 7),
                                kind: HirExpressionKind::Literal(HirLiteral::String(expected)),
                                ty: Some(string_ty),
                                span: Span::default(),
                            }),
                        ),
                        ty: Some(bool_ty),
                        span: Span::default(),
                    }),
                    None,
                ),
                ty: Some(void_ty),
                span: Span::default(),
            }),
            span: Span::default(),
        }
    };

    let entry = HirBlock::simple(
        vec![
            assert_route_eq(20, saluta_route, Some(munde_lit), None, expected_saluta),
            assert_route_eq(30, echo_route, Some(ping_lit), None, ping_lit),
            assert_route_eq(40, missing_route, None, Some(fallback_lit), fallback_lit),
        ],
        None,
        Span::default(),
    );

    let hir = HirModule {
        items: vec![
            HirItem {
                id: HirId(1),
                def_id: handler_def,
                kind: HirItemKind::Function(make_func(
                    fn_name,
                    vec![HirParam {
                        def_id: param_def,
                        name: param_name,
                        ty: string_ty,
                        mode: HirParamMode::Owned,
                        optional: false,
                        sponte: false,
                        default: None,
                        span: Span::default(),
                    }],
                    Some(string_ty),
                    Some(handler_body),
                )),
                annotations: vec![route_annotation(
                    &mut interner,
                    "@demo/salutatio:saluta",
                    false,
                )],
                span: Span::default(),
            },
            HirItem {
                id: HirId(2),
                def_id: ext_def,
                kind: HirItemKind::Function(make_func(
                    interner.intern("__answer_1"),
                    Vec::new(),
                    Some(string_ty),
                    None,
                )),
                annotations: vec![route_annotation(&mut interner, "@demo/host:time", true)],
                span: Span::default(),
            },
        ],
        entry: Some(entry),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("Swift route program emits");
    assert!(
        output.code.contains("import FaberRuntime"),
        "{}",
        output.code
    );
    assert!(
        output.code.contains("func faberInstallRoutes()"),
        "{}",
        output.code
    );
    assert!(
        output.code.contains("protocol FaberHost"),
        "{}",
        output.code
    );
    assert!(
        output.code.contains("func host_time() throws -> String"),
        "{}",
        output.code
    );

    let run = compile_and_run_swift(&[("main.swift", &output.code)]);
    assert!(
        run.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn bidirectional_swift_host_and_faber_library_compile_and_run() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let string_ty: TypeId = types.intern(Type::Primitive(Primitive::String));
    let int_ty: TypeId = types.intern(Type::Primitive(Primitive::Int));
    let void_ty: TypeId = types.intern(Type::Primitive(Primitive::Void));
    let sermo_def = DefId(50);
    let sermo_ty = types.intern(Type::Struct(sermo_def));

    let used_route = interner.intern("@faberlang/apple:disk/used_percent");
    let set_title_route = interner.intern("@faberlang/apple:menubar/set_title");
    let prefix_lit = interner.intern("disk: ");
    let pct_local_def = DefId(10);
    let title_local_def = DefId(11);
    let pct_name = interner.intern("pct");
    let title_name = interner.intern("title");

    // answer '@demo/diskwatch:tick' () -> string {
    //     let int pct <- call '@faberlang/apple:disk/used_percent' () -> int
    //     let string title <- "disk: " + (pct -> string)
    //     call '@faberlang/apple:menubar/set_title' (title) -> void
    //     return title
    // }
    let tick_body = HirBlock::simple(
        vec![
            HirStatement {
                id: HirId(100),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: pct_local_def,
                    name: pct_name,
                    ty: Some(int_ty),
                    init: Some(HirExpression {
                        id: HirId(101),
                        kind: HirExpressionKind::Conversion {
                            source: Box::new(HirExpression {
                                id: HirId(102),
                                kind: HirExpressionKind::Route {
                                    route: used_route,
                                    opener: None,
                                },
                                ty: Some(sermo_ty),
                                span: Span::default(),
                            }),
                            target: HirConversionTarget::Type(int_ty),
                            params: Vec::new(),
                            recovery: None,
                            route: None,
                            implicit: None,
                        },
                        ty: Some(int_ty),
                        span: Span::default(),
                    }),
                    mutable: false,
                    is_await: false,
                    await_store: None,
                    runtime_provided: false,
                    size: Default::default(),
                }),
                span: Span::default(),
            },
            HirStatement {
                id: HirId(110),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: title_local_def,
                    name: title_name,
                    ty: Some(string_ty),
                    init: Some(HirExpression {
                        id: HirId(111),
                        kind: HirExpressionKind::Binary(
                            HirBinOp::Add,
                            Box::new(HirExpression {
                                id: HirId(112),
                                kind: HirExpressionKind::Literal(HirLiteral::String(prefix_lit)),
                                ty: Some(string_ty),
                                span: Span::default(),
                            }),
                            Box::new(HirExpression {
                                id: HirId(113),
                                kind: HirExpressionKind::Conversion {
                                    source: Box::new(HirExpression {
                                        id: HirId(114),
                                        kind: HirExpressionKind::Path(pct_local_def),
                                        ty: Some(int_ty),
                                        span: Span::default(),
                                    }),
                                    target: HirConversionTarget::Type(string_ty),
                                    params: Vec::new(),
                                    recovery: None,
                                    route: None,
                                    implicit: None,
                                },
                                ty: Some(string_ty),
                                span: Span::default(),
                            }),
                        ),
                        ty: Some(string_ty),
                        span: Span::default(),
                    }),
                    mutable: false,
                    is_await: false,
                    await_store: None,
                    runtime_provided: false,
                    size: Default::default(),
                }),
                span: Span::default(),
            },
            HirStatement {
                id: HirId(120),
                kind: HirStatementKind::Expr(HirExpression {
                    id: HirId(121),
                    kind: HirExpressionKind::Conversion {
                        source: Box::new(HirExpression {
                            id: HirId(122),
                            kind: HirExpressionKind::Route {
                                route: set_title_route,
                                opener: Some(Box::new(HirExpression {
                                    id: HirId(123),
                                    kind: HirExpressionKind::Path(title_local_def),
                                    ty: Some(string_ty),
                                    span: Span::default(),
                                })),
                            },
                            ty: Some(sermo_ty),
                            span: Span::default(),
                        }),
                        target: HirConversionTarget::Type(void_ty),
                        params: Vec::new(),
                        recovery: None,
                        route: None,
                        implicit: None,
                    },
                    ty: Some(void_ty),
                    span: Span::default(),
                }),
                span: Span::default(),
            },
            HirStatement {
                id: HirId(130),
                kind: HirStatementKind::Return(Some(HirExpression {
                    id: HirId(131),
                    kind: HirExpressionKind::Path(title_local_def),
                    ty: Some(string_ty),
                    span: Span::default(),
                })),
                span: Span::default(),
            },
        ],
        None,
        Span::default(),
    );

    let hir = HirModule {
        items: vec![
            HirItem {
                id: HirId(1),
                def_id: DefId(1),
                kind: HirItemKind::Function(make_func(
                    interner.intern("__answer_0"),
                    Vec::new(),
                    Some(int_ty),
                    None,
                )),
                annotations: vec![route_annotation(
                    &mut interner,
                    "@faberlang/apple:disk/used_percent",
                    true,
                )],
                span: Span::default(),
            },
            HirItem {
                id: HirId(2),
                def_id: DefId(2),
                kind: HirItemKind::Function(make_func(
                    interner.intern("__answer_1"),
                    vec![HirParam {
                        def_id: DefId(3),
                        name: title_name,
                        ty: string_ty,
                        mode: HirParamMode::Owned,
                        optional: false,
                        sponte: false,
                        default: None,
                        span: Span::default(),
                    }],
                    Some(void_ty),
                    None,
                )),
                annotations: vec![route_annotation(
                    &mut interner,
                    "@faberlang/apple:menubar/set_title",
                    true,
                )],
                span: Span::default(),
            },
            HirItem {
                id: HirId(3),
                def_id: DefId(4),
                kind: HirItemKind::Function(make_func(
                    interner.intern("__answer_2"),
                    Vec::new(),
                    Some(string_ty),
                    Some(tick_body),
                )),
                annotations: vec![route_annotation(
                    &mut interner,
                    "@demo/diskwatch:tick",
                    false,
                )],
                span: Span::default(),
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let mut codegen = SwiftCodegen::new(&hir, &types, &interner);
    codegen.set_output_mode(OutputMode::Library, Some("DiskwatchFaber"));
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("Swift library route module emits");

    assert!(
        output.code.contains("public protocol FaberHost"),
        "{}",
        output.code
    );
    assert!(
        output
            .code
            .contains("func apple_disk_used_percent() throws -> Int"),
        "{}",
        output.code
    );
    assert!(
        output
            .code
            .contains("func apple_menubar_set_title(_ title: String) throws"),
        "{}",
        output.code
    );
    assert!(
        output.code.contains("public func faberInstallRoutes()"),
        "{}",
        output.code
    );
    assert!(
        output
            .code
            .contains("public func installFaberHost(_ host: any FaberHost)"),
        "{}",
        output.code
    );

    let swift_host = r#"
import FaberRuntime

final class MockAppleHost: FaberHost {
    var lastTitle: String = ""

    func apple_disk_used_percent() throws -> Int {
        return 84
    }

    func apple_menubar_set_title(_ title: String) throws {
        lastTitle = title
    }
}

let host = MockAppleHost()
faberInstallRoutes()
installFaberHost(host)
let reply = try! FaberSermo.answer("@demo/diskwatch:tick") as! String
print("reply=\(reply)")
print("menubar=\(host.lastTitle)")
"#;

    let run = compile_and_run_swift_version(
        &[("FaberApp.swift", &output.code), ("main.swift", swift_host)],
        Some("6"),
    );
    assert!(
        run.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(
        output.code.contains("FaberSermo.installHost {"),
        "installFaberHost must use concurrency-safe FaberSermo.installHost:\n{}",
        output.code
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "reply=disk: 84\nmenubar=disk: 84\n"
    );

    // When Xcode's iOS Simulator SDK is available (macOS dev/CI), also verify
    // FaberRuntime + emitted library + FaberHost compile cleanly for iOS 18
    // under Swift 6 strict concurrency.
    #[cfg(target_os = "macos")]
    if let Ok(sdk_out) = Command::new("xcrun")
        .args(["--sdk", "iphonesimulator", "--show-sdk-path"])
        .output()
        && sdk_out.status.success()
    {
        let sdk_path = String::from_utf8_lossy(&sdk_out.stdout).trim().to_owned();
        if !sdk_path.is_empty() {
            let ios_dir = tempfile::tempdir().expect("ios tempdir");
            let ios_root = ios_dir.path();
            let runtime_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("runtime/Sources/FaberRuntime");
            let rt_files: Vec<_> = std::fs::read_dir(&runtime_dir)
                .expect("read FaberRuntime")
                .map(|e| e.expect("dir entry").path())
                .filter(|p| p.extension().is_some_and(|e| e == "swift"))
                .collect();
            let triple = if cfg!(target_arch = "aarch64") {
                "arm64-apple-ios18.0-simulator"
            } else {
                "x86_64-apple-ios18.0-simulator"
            };
            let rt_out = Command::new("xcrun")
                .args([
                    "--sdk",
                    "iphonesimulator",
                    "swiftc",
                    "-swift-version",
                    "6",
                    "-sdk",
                    &sdk_path,
                    "-target",
                    triple,
                    "-parse-as-library",
                    "-module-name",
                    "FaberRuntime",
                    "-emit-module",
                    "-emit-module-path",
                ])
                .arg(ios_root.join("FaberRuntime.swiftmodule"))
                .args(["-static", "-emit-library", "-o"])
                .arg(ios_root.join("libFaberRuntime.a"))
                .args(&rt_files)
                .output()
                .expect("compile FaberRuntime for iphonesimulator");
            assert!(
                rt_out.status.success(),
                "FaberRuntime failed to compile for {triple}:\n{}",
                String::from_utf8_lossy(&rt_out.stderr)
            );
            let lib_path = ios_root.join("FaberApp.swift");
            std::fs::write(&lib_path, &output.code).expect("write FaberApp.swift");
            let app_out = Command::new("xcrun")
                .args([
                    "--sdk",
                    "iphonesimulator",
                    "swiftc",
                    "-swift-version",
                    "6",
                    "-sdk",
                    &sdk_path,
                    "-target",
                    triple,
                    "-parse-as-library",
                    "-typecheck",
                    "-I",
                ])
                .arg(ios_root)
                .arg(&lib_path)
                .output()
                .expect("typecheck FaberApp for iphonesimulator");
            assert!(
                app_out.status.success(),
                "FaberApp failed to typecheck for {triple}:\n{}",
                String::from_utf8_lossy(&app_out.stderr)
            );
        }
    }
}

#[test]
fn sized_numeric_maps_128_bit_integers_and_nested_sermo_member_types_qualify() {
    use radix_types::NumericWidth;

    assert_eq!(
        crate::types::sized_numeric_to_swift(Primitive::Int, NumericWidth::SignedBits(128))
            .expect("SignedBits(128) lowers to Int128"),
        "Int128"
    );
    assert_eq!(
        crate::types::sized_numeric_to_swift(Primitive::Int, NumericWidth::UnsignedBits(128))
            .expect("UnsignedBits(128) lowers to UInt128"),
        "UInt128"
    );

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let string_ty = types.primitive(Primitive::String);
    let void_ty = types.primitive(Primitive::Void);
    let menu_item_def = DefId(10);
    let menu_item_ty = types.intern(Type::Struct(menu_item_def));
    let menu_list_ty = types.intern(Type::Array(menu_item_ty));
    let sermo_def = DefId(11);
    let sermo_ty = types.intern(Type::Struct(sermo_def));

    let items_param = HirParam {
        def_id: DefId(20),
        name: interner.intern("items"),
        ty: menu_list_ty,
        mode: HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: Span::default(),
    };

    // Recovered route wrapper `call 'apple:os/home_dir' ↦ string ⊥ ""` must not emit `throws`.
    let recovered_call = HirExpression {
        id: HirId(30),
        kind: HirExpressionKind::Conversion {
            source: Box::new(HirExpression {
                id: HirId(31),
                kind: HirExpressionKind::Route {
                    route: interner.intern("@faberlang/apple:os/home_dir"),
                    opener: None,
                },
                ty: Some(sermo_ty),
                span: Span::default(),
            }),
            target: HirConversionTarget::Type(string_ty),
            params: Vec::new(),
            recovery: Some(Box::new(HirExpression {
                id: HirId(32),
                kind: HirExpressionKind::Literal(HirLiteral::String(interner.intern(""))),
                ty: Some(string_ty),
                span: Span::default(),
            })),
            route: None,
            implicit: None,
        },
        ty: Some(string_ty),
        span: Span::default(),
    };
    let home_dir_body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(33),
            kind: HirStatementKind::Return(Some(recovered_call)),
            span: Span::default(),
        }],
        None,
        Span::default(),
    );

    // Mut opener `answer '@demo/app:update' (mut MenuItem item) → void` must bind `var _arg` and pass `&_arg`.
    let mut_param = HirParam {
        def_id: DefId(21),
        name: interner.intern("item"),
        ty: menu_item_ty,
        mode: radix_hir::HirParamMode::Mut,
        optional: false,
        sponte: false,
        default: None,
        span: Span::default(),
    };

    let hir = HirModule {
        items: vec![
            HirItem {
                id: HirId(1),
                def_id: sermo_def,
                kind: HirItemKind::Struct(radix_hir::HirStruct {
                    name: interner.intern("sermo"),
                    type_params: Vec::new(),
                    fields: Vec::new(),
                    methods: Vec::new(),
                    implements: Vec::new(),
                }),
                annotations: Vec::new(),
                span: Span::default(),
            },
            HirItem {
                id: HirId(2),
                def_id: menu_item_def,
                kind: HirItemKind::Struct(radix_hir::HirStruct {
                    name: interner.intern("MenuItem"),
                    type_params: Vec::new(),
                    fields: Vec::new(),
                    methods: Vec::new(),
                    implements: Vec::new(),
                }),
                annotations: Vec::new(),
                span: Span::default(),
            },
            HirItem {
                id: HirId(3),
                def_id: DefId(3),
                kind: HirItemKind::Function(make_func(
                    interner.intern("__answer_ext_0"),
                    vec![items_param],
                    Some(void_ty),
                    None,
                )),
                annotations: vec![route_annotation(
                    &mut interner,
                    "@faberlang/apple:macos/menubar/set_menu",
                    true,
                )],
                span: Span::default(),
            },
            HirItem {
                id: HirId(4),
                def_id: DefId(4),
                kind: HirItemKind::Function(make_func(
                    interner.intern("home_dir"),
                    Vec::new(),
                    Some(string_ty),
                    Some(home_dir_body),
                )),
                annotations: Vec::new(),
                span: Span::default(),
            },
            HirItem {
                id: HirId(5),
                def_id: DefId(5),
                kind: HirItemKind::Function(make_func(
                    interner.intern("__answer_0"),
                    vec![mut_param],
                    Some(void_ty),
                    Some(HirBlock::simple(Vec::new(), None, Span::default())),
                )),
                annotations: vec![route_annotation(&mut interner, "@demo/app:update", false)],
                span: Span::default(),
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let mut codegen = SwiftCodegen::new(&hir, &types, &interner);
    codegen.set_output_mode(OutputMode::PackageMember, Some("Apple"));
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("package member route module emits");

    assert!(
        !output.code.contains("static func home_dir() throws"),
        "recovered route wrapper must not emit throws:\n{}",
        output.code
    );
    assert_eq!(output.external_routes.len(), 1);
    assert_eq!(
        output.external_routes[0].param_swift_ty.as_deref(),
        Some("[Apple.MenuItem]")
    );
    assert_eq!(output.served_routes.len(), 1);
    assert!(output.served_routes[0].param_is_inout);

    // Library package mode must expose package-member namespaces and types publicly
    // so `public protocol FaberHost` and entry public types can reference them.
    let mut lib_codegen = SwiftCodegen::new(&hir, &types, &interner);
    lib_codegen.set_output_mode(OutputMode::PackageMember, Some("Apple"));
    lib_codegen.set_library_exports(true);
    let lib_output = lib_codegen
        .generate(&hir, &types, &interner)
        .expect("library package member emits");
    assert!(
        lib_output.code.contains("public enum Apple {"),
        "{}",
        lib_output.code
    );
    assert!(
        lib_output.code.contains("public class MenuItem"),
        "{}",
        lib_output.code
    );
    assert!(
        lib_output.code.contains("public static func home_dir()"),
        "{}",
        lib_output.code
    );
}

#[test]
fn recovered_void_route_with_unit_pass_literal_emits_clean_unit_tuple_without_throws() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let void_ty = types.primitive(Primitive::Void);
    let string_ty = types.primitive(Primitive::String);
    let sermo_ty = types.intern(Type::Struct(DefId(2)));

    let unit_pass_expr = HirExpression {
        id: HirId(42),
        kind: HirExpressionKind::Block(HirBlock::simple(
            vec![HirStatement {
                id: HirId(43),
                kind: HirStatementKind::Pass,
                span: Span::default(),
            }],
            None,
            Span::default(),
        )),
        ty: Some(void_ty),
        span: Span::default(),
    };

    let recovered_void_call = HirExpression {
        id: HirId(40),
        kind: HirExpressionKind::Conversion {
            source: Box::new(HirExpression {
                id: HirId(41),
                kind: HirExpressionKind::Route {
                    route: interner.intern("@faberlang/apple:hud/show"),
                    opener: Some(Box::new(HirExpression {
                        id: HirId(44),
                        kind: HirExpressionKind::Literal(HirLiteral::String(interner.intern("ok"))),
                        ty: Some(string_ty),
                        span: Span::default(),
                    })),
                },
                ty: Some(sermo_ty),
                span: Span::default(),
            }),
            target: HirConversionTarget::Type(void_ty),
            params: Vec::new(),
            recovery: Some(Box::new(unit_pass_expr)),
            route: None,
            implicit: None,
        },
        ty: Some(void_ty),
        span: Span::default(),
    };

    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(45),
            kind: HirStatementKind::Expr(recovered_void_call),
            span: Span::default(),
        }],
        None,
        Span::default(),
    );

    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Function(make_func(
                interner.intern("safe_hud"),
                Vec::new(),
                Some(void_ty),
                Some(body),
            )),
            annotations: Vec::new(),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("safe_hud emits");

    assert!(
        !output.code.contains("func safe_hud() throws"),
        "recovered void route must not emit throws:\n{}",
        output.code
    );
    assert!(
        output.code.contains("({ do { try (")
            && output.code.contains(".readVoid() } catch { _ = () } }())"),
        "unit pass recovery must emit `()`:\n{}",
        output.code
    );
}

#[test]
fn sermo_directional_real_pipeline() {
    let source = r#"
incipit {
    sit sermo s ← aperi 'runtime:echo' ("salve")
    sit meus<textus> m ← s.meus<textus>()
    m.sink("ping")
    m.fini()
    sit tuus<textus> t ← s.tuus<textus>()
    itera ex t.cursor() sit frame { sit textus value ← frame.data }
    sit scrinium<textus> ∪ nihil got ← t.accipe()
    sit sermo second ← aperi 'runtime:echo' ("vale")
    sit scrinium<textus> ∪ nihil first ← second.tuus<textus>().accipe()
    sit sermo failed ← aperi 'runtime:missing'
    fac { sit bivalens closed ← s.close() } cape err { }
    fac { sit bivalens closed ← failed.close() } cape err { }
}
"#;
    let fixture = radix_semantic::test_support::analyze_source_for_target_la(
        source,
        radix_target::Target::HirSwift,
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().unwrap();
    let code = SwiftCodegen::new(hir, &fixture.types, &fixture.interner)
        .generate(hir, &fixture.types, &fixture.interner)
        .unwrap()
        .code;
    assert!(code.contains(".meus(String.self)"), "{code}");
    assert!(code.contains(".tuus(String.self)"), "{code}");
    assert!(code.contains(".cursor()"), "{code}");
    assert!(code.contains(".accipe()"), "{code}");
    assert!(code.contains("try l_s.close()"), "{code}");
    assert!(code.contains("try l_failed.close()"), "{code}");
    assert!(code.contains("FaberSermoMeus<String>"), "{code}");
    assert!(code.contains("FaberSermoTuus<String>"), "{code}");
}
