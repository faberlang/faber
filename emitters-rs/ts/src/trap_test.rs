//! The generated TypeScript trap helpers against the shared contract:
//! the raise shape, the fault-code class table, the whitespace set and the
//! abort-class selector (`crates/radix-runtime-contract/src/trap.rs`), plus
//! the source scan that keeps every Faber-raised throw on `__faberRaise`.

use super::trap_helpers;
use radix_runtime_contract::fault_codes::FAULT_CODES;
use radix_runtime_contract::trap::{self, TrapKind};
use std::collections::{HashMap, HashSet};

#[test]
fn generated_ts_trap_helpers_match_the_shared_trap_contract() {
    let generated = trap_helpers();
    assert!(
        generated
            .contains("function __faberRaise(text: string, cls: number, abort: boolean): Error {"),
        "generated TypeScript must spell the three-argument raise"
    );
    assert!(
        generated.contains(
            "globalThis.Object.assign(new globalThis.Error(text), { __faberTrap: true, __faberClass: cls, __faberAbortLine: abort })"
        ),
        "the raise must carry the shared tagged-Error shape the runtime package's `raise` produces"
    );
    assert!(
        generated
            .contains("const __faberAbortClassTable: Map<string, number> = new globalThis.Map([\n"),
        "generated TypeScript must use a prototype-free string-to-number abort class table"
    );
    assert!(generated.contains("for (const ch of text) {"));
    assert!(generated.contains("return __faberAbortClassTable.get(code) ??"));
    let fallback = trap::exit_class(TrapKind::ProgramLogic);
    assert!(
        generated.contains(&format!("__faberAbortClassTable.get(code) ?? {fallback}")),
        "a lone code must fall back to the ProgramLogic class {fallback}"
    );
    assert!(generated.contains(&format!("  return {fallback};\n}}")));

    let table_text = generated
        .split_once("const __faberAbortClassTable: Map<string, number> = new globalThis.Map([\n")
        .expect("generated abort class table")
        .1
        .split_once("]);\nconst __faberWhitespace")
        .expect("end of generated abort class table")
        .0;
    let table: HashMap<String, u8> = table_text
        .lines()
        .map(|line| {
            let (code, class) = line
                .trim()
                .trim_end_matches(',')
                .trim_start_matches('[')
                .trim_end_matches(']')
                .split_once(", ")
                .expect("table row key and class");
            (
                code.trim_matches('"').to_owned(),
                class.parse().expect("number class literal"),
            )
        })
        .collect();

    let whitespace_text = generated
        .split_once("const __faberWhitespace: Set<number> = new globalThis.Set([")
        .expect("generated whitespace set")
        .1
        .split_once("]);\nfunction __faberAbortClass")
        .expect("end of generated whitespace set")
        .0;
    let whitespace: HashSet<u32> = whitespace_text
        .split(", ")
        .map(|scalar| scalar.parse().expect("decimal code-point literal"))
        .collect();
    let expected_whitespace: HashSet<u32> = (0..=char::MAX as u32)
        .filter(|value| char::from_u32(*value).is_some_and(char::is_whitespace))
        .collect();
    assert_eq!(whitespace, expected_whitespace);

    let expected_table: HashMap<String, u8> = FAULT_CODES
        .iter()
        .filter_map(|fault| {
            trap::fault_code_kind(fault.code)
                .map(|kind| (fault.code.to_owned(), trap::exit_class(kind)))
        })
        .collect();
    assert_eq!(table, expected_table);

    for fault in FAULT_CODES {
        for reason in [
            fault.code.to_owned(),
            format!("{} x", fault.code),
            format!("{}\u{1c}x", fault.code),
            format!("{}\u{85}x", fault.code),
            format!("{}\u{feff}x", fault.code),
        ] {
            let generated_class = generated_abort_class(&reason, &table, &whitespace);
            assert_eq!(
                generated_class,
                trap::abort_exit_class(&reason),
                "generated TypeScript selector disagrees for {reason:?}"
            );
        }
    }

    // An object literal would inherit `Object.prototype`, so a reason whose
    // first word spells a prototype member would select a function and break
    // the exit-status assignment; the table must be prototype-free.
    assert!(
        !generated.contains("Record<string, number> = {"),
        "the abort class table must not be an object literal:\n{generated}"
    );
    for reason in [
        "constructor failed",
        "toString failed",
        "hasOwnProperty failed",
        "__proto__ failed",
        "valueOf failed",
    ] {
        assert_eq!(
            trap::abort_exit_class(reason),
            trap::exit_class(TrapKind::ProgramLogic),
            "{reason:?} is not a registered fault code"
        );
        assert_eq!(
            generated_abort_class(reason, &table, &whitespace),
            trap::exit_class(TrapKind::ProgramLogic),
            "prototype member {reason:?} must fall back to the ProgramLogic class"
        );
    }
}

/// `trap::abort_exit_class` computed the way the generated
/// `__faberAbortClass` computes it: the first whitespace ends the code word,
/// a lone code (and any other reason) is the ProgramLogic class.
fn generated_abort_class(
    reason: &str,
    table: &HashMap<String, u8>,
    whitespace: &HashSet<u32>,
) -> u8 {
    let mut code = String::new();
    for ch in reason.chars() {
        if whitespace.contains(&(ch as u32)) {
            return table
                .get(&code)
                .copied()
                .unwrap_or_else(|| trap::exit_class(TrapKind::ProgramLogic));
        }
        code.push(ch);
    }
    trap::exit_class(TrapKind::ProgramLogic)
}

/// Every Faber-raised throw spells `__faberRaise`, never a bare `new Error`:
/// the source scan holds the raise contract over the backend's own sources
/// (tests excluded). The allowlist names the sites that may still spell the
/// native form; it is empty while none do.
#[test]
fn every_faber_raised_throw_spells_the_raise_helper() {
    const ALLOWLIST: &[(&str, &str)] = &[];
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut offenders: Vec<String> = Vec::new();
    for path in walk(&src) {
        let rel = path
            .strip_prefix(&src)
            .expect("path under src")
            .to_string_lossy()
            .to_owned();
        if path.file_name().is_some_and(|name| {
            let name = name.to_string_lossy();
            name.ends_with("_test.rs")
        }) {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("read source");
        for (line_no, line) in text.lines().enumerate() {
            if is_unapproved_native_throw(&rel, line, ALLOWLIST) {
                offenders.push(format!("{}:{}: {rel}", path.display(), line_no + 1));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "emitters must raise through `__faberRaise`, not `new Error`: {:?}",
        offenders
    );
}

fn is_unapproved_native_throw(path: &str, line: &str, allowlist: &[(&str, &str)]) -> bool {
    line.contains("throw new Error(")
        && !allowlist
            .iter()
            .any(|(file, site)| *file == path && line.contains(site))
}

#[test]
fn native_throw_scan_checks_helper_file_and_specific_allowlisted_sites() {
    let allowed = &[("trap.rs", "internal invariant")];
    assert!(is_unapproved_native_throw(
        "trap.rs",
        "throw new Error(\"unclassified\")",
        allowed
    ));
    assert!(!is_unapproved_native_throw(
        "trap.rs",
        "throw new Error(\"internal invariant\")",
        allowed
    ));
    assert!(is_unapproved_native_throw(
        "other.rs",
        "throw new Error(\"internal invariant\")",
        allowed
    ));
}

/// Runtime traps must use the tagged runtime raise shape as well: the entry
/// catch deliberately rethrows untagged native exceptions.
#[test]
fn runtime_native_throws_are_limited_to_known_sites() {
    const ALLOWLIST: &[(&str, &str)] = &[
        ("console.ts", "console write made no progress"),
        ("sermo.ts", "unsupported TypeScript channel route:"),
        (
            "sermo.ts",
            "TypeScript cannot synchronously read async handler route",
        ),
        (
            "lane_launch.ts",
            "lane publish references a buffer outside the launch roots",
        ),
        (
            "lane_launch.ts",
            "cannot determine module URL for worker_threads",
        ),
        ("lane_launch.ts", "unregistered node kernel:"),
        (
            "lane_launch.ts",
            "lane worker exited or failed unexpectedly",
        ),
        (
            "tensor.ts",
            "tensor flatten cannot escape unresolved shifted edges",
        ),
        ("tensor.ts", "tensor shift requires an unresolved edge view"),
        (
            "tensor.ts",
            "tensor shift offset rank differs from receiver rank",
        ),
        (
            "tensor.ts",
            "tensor edge resolution requires an unresolved edge descriptor",
        ),
        (
            "tensor.ts",
            "tensor materialize cannot escape unresolved shifted edges",
        ),
        ("tensor.ts", "tensor relu element type mismatch"),
    ];
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("runtime");
    let mut offenders = Vec::new();
    for entry in std::fs::read_dir(runtime).expect("runtime directory") {
        let path = entry.expect("runtime entry").path();
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if !name.ends_with(".ts") || name.ends_with(".test.ts") {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("read runtime source");
        for (line_no, line) in text.lines().enumerate() {
            if is_unapproved_native_throw(name, line, ALLOWLIST) {
                offenders.push(format!("{name}:{}", line_no + 1));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "untagged runtime throws: {offenders:?}"
    );
}

fn walk(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    let mut entries = std::fs::read_dir(dir)
        .expect("src directory")
        .flatten()
        .map(|entry| entry.path())
        .collect::<Vec<_>>();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            out.extend(walk(&path));
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
    out
}

/// A native `TypeError` reaching the entry catch is rethrown untouched, and
/// the browser catch returns the trap class without touching `process`.
#[test]
#[ignore = "toolchain test: spawns node; run with scripta/toolchain-tests"]
fn node_rethrows_a_native_error_and_the_browser_catch_returns_its_class() {
    let Some(major) = node_major() else {
        eprintln!("skipped: no node on PATH");
        return;
    };
    if major < 24 {
        eprintln!("skipped: node {major} cannot strip types");
        return;
    }
    let node_report = crate::module::entry_fault_report(false, true);
    let browser_report = crate::module::entry_fault_report(true, true);
    let script = format!(
        "{}\nlet rethrown = \"\";\nfunction nodeCatch(): number {{\n  try {{ throw new TypeError(\"native boom\"); }} catch (__e: any) {{ {} }}\n}}\ntry {{ nodeCatch(); }} catch (err: any) {{\n  rethrown = err.constructor.name + \" tagged=\" + ((\"__faberTrap\" in err) || (\"__faberAbortLine\" in err));\n}}\nconsole.log(rethrown);\nfunction browserCatch(): number {{\n  try {{ throw __faberRaise(\"plain boom\", 70, false); }} catch (__e: any) {{ {} }}\n}}\nconsole.log(\"browser \" + browserCatch());\nfunction browserAbort(): number {{\n  try {{ throw __faberRaise(\"explicit boom\", 70, true); }} catch (__e: any) {{ {} }}\n}}\nconsole.log(\"browser-abort \" + browserAbort());\n",
        trap_helpers(),
        node_report,
        browser_report,
        browser_report,
    );
    let file = std::env::temp_dir().join(format!("faber-ts-trap-{}.ts", std::process::id()));
    std::fs::write(&file, &script).expect("write trap toolchain script");
    let output = std::process::Command::new("node")
        .arg(&file)
        .output()
        .expect("run node");
    let _ = std::fs::remove_file(&file);
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    assert!(output.status.success(), "node failed: {stderr}\n{script}");
    assert!(
        stdout.contains("TypeError tagged=false"),
        "a native TypeError must be rethrown, not rewritten:\n{stdout}"
    );
    assert!(
        stdout.contains("browser 70"),
        "the browser catch must return the trap class:\n{stdout}"
    );
    assert!(
        stdout.contains("browser-abort 70"),
        "the browser catch must return an abort's class too:\n{stdout}"
    );
    assert!(
        stderr.contains("error: plain boom") && stderr.contains("abort: explicit boom"),
        "the catch must word the raise by its abort flag:\n{stderr}"
    );
    assert!(
        !stderr.contains("native boom"),
        "the rethrown TypeError must keep Node's own reporting out of the generated report:\n{stderr}"
    );

    // A reason whose first word spells an `Object.prototype` member is no
    // fault code: an object-literal table would hand back a function, and
    // assigning that to Node's exit status throws a native TypeError instead
    // of taking the ProgramLogic class.
    let proto_script = format!(
        "{}\nfunction failableCatch(): number {{\n  try {{ throw {{ __faberFail: true, error: \"constructor failed\" }}; }} catch (__e: any) {{ {} }}\n}}\nconst __protoClass = failableCatch();\nconsole.log(\"failable \" + __protoClass + \" exitCode \" + (globalThis as any).process.exitCode);\n",
        trap_helpers(),
        node_report,
    );
    let proto_file =
        std::env::temp_dir().join(format!("faber-ts-trap-prototype-{}.ts", std::process::id()));
    std::fs::write(&proto_file, &proto_script).expect("write prototype-key script");
    let proto_output = std::process::Command::new("node")
        .arg(&proto_file)
        .output()
        .expect("run node");
    let _ = std::fs::remove_file(&proto_file);
    let proto_stdout = String::from_utf8_lossy(&proto_output.stdout).to_string();
    let proto_stderr = String::from_utf8_lossy(&proto_output.stderr).to_string();
    assert_eq!(
        proto_output.status.code(),
        Some(70),
        "a prototype-member reason must exit ProgramLogic, not throw:\n{proto_stderr}"
    );
    assert!(
        proto_stdout.contains("failable 70 exitCode 70"),
        "the fail arm must take the fallback class:\n{proto_stdout}"
    );
    assert!(
        proto_stderr.contains("error: constructor failed") && !proto_stderr.contains("TypeError"),
        "the fail arm must report the reason without a native TypeError:\n{proto_stderr}"
    );
}

fn node_major() -> Option<u32> {
    let output = std::process::Command::new("node")
        .arg("--version")
        .output()
        .ok()?;
    String::from_utf8(output.stdout)
        .ok()?
        .trim()
        .trim_start_matches('v')
        .split('.')
        .next()?
        .parse()
        .ok()
}

#[test]
fn entry_fault_report_guards_global_process() {
    let node_report = crate::module::entry_fault_report(false, true);
    assert!(
        node_report.contains("const __faberProcess = (globalThis as any).process;"),
        "node entry report must capture globalThis.process: {node_report}"
    );
    assert!(
        node_report.contains("if (__faberProcess) { __faberProcess.exitCode = __c; }"),
        "node entry report must guard process.exitCode: {node_report}"
    );
    assert!(
        !node_report.contains("(globalThis as any).process.exitCode"),
        "node entry report must not write unguarded globalThis.process.exitCode: {node_report}"
    );
    assert!(
        node_report.contains("globalThis.String("),
        "failable arm must qualify String via globalThis: {node_report}"
    );

    let browser_report = crate::module::entry_fault_report(true, true);
    assert!(
        !browser_report.contains("process"),
        "browser entry report must not touch process: {browser_report}"
    );
}

fn run_tsc_strict_check(files: &[(&str, &str)]) {
    let dir = tempfile::tempdir().expect("create tsc tempdir");
    let runtime_index = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("runtime/index.ts")
        .to_string_lossy()
        .into_owned();
    let tsconfig = serde_json::json!({
        "compilerOptions": {
            "target": "ES2020",
            "module": "ESNext",
            "moduleResolution": "Bundler",
            "strict": true,
            "noEmit": true,
            "allowImportingTsExtensions": true,
            "paths": {
                "@faber/runtime": [runtime_index]
            }
        },
        "include": files.iter().map(|(name, _)| *name).collect::<Vec<_>>()
    });
    std::fs::write(
        dir.path().join("tsconfig.json"),
        serde_json::to_string_pretty(&tsconfig).expect("serialize tsconfig"),
    )
    .expect("write tsconfig.json");
    for (name, content) in files {
        std::fs::write(dir.path().join(name), content).expect("write ts file");
    }
    let output = std::process::Command::new("tsc")
        .current_dir(dir.path())
        .arg("-p")
        .arg("tsconfig.json")
        .output()
        .expect("run tsc");
    assert!(
        output.status.success(),
        "tsc --strict failed:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn enum_variants_named_set_and_map_load_and_trap_cleanly_under_node() {
    use crate::module::TsCodegen;
    use radix_codegen_shared::Codegen;
    use radix_hir::{
        DefId, HirBlock, HirEnum, HirExpression, HirExpressionKind, HirId, HirItem, HirItemKind,
        HirLiteral, HirLocal, HirModule, HirStatement, HirStatementKind, HirVariant,
    };
    use radix_lexer::{Interner, Span};
    use radix_types::{Primitive, Type, TypeTable};

    let span = Span::new(0, 1);
    let make_enum_module = |should_trap: bool| {
        let mut interner = Interner::new();
        let mut types = TypeTable::new();
        let string_ty = types.primitive(Primitive::String);
        let bool_ty = types.primitive(Primitive::Bool);
        let enum_def = DefId(1);
        let set_def = DefId(2);
        let map_def = DefId(3);
        let error_def = DefId(4);
        let object_def = DefId(5);
        let string_variant_def = DefId(6);
        let enum_ty = types.intern(Type::Enum(enum_def));

        let enum_item = HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: enum_def,
            kind: HirItemKind::Enum(HirEnum {
                name: interner.intern("Action"),
                type_params: Vec::new(),
                commune_fields: Vec::new(),
                variants: vec![
                    HirVariant {
                        def_id: set_def,
                        name: interner.intern("Set"),
                        fields: Vec::new(),
                        span,
                    },
                    HirVariant {
                        def_id: map_def,
                        name: interner.intern("Map"),
                        fields: Vec::new(),
                        span,
                    },
                    HirVariant {
                        def_id: error_def,
                        name: interner.intern("Error"),
                        fields: Vec::new(),
                        span,
                    },
                    HirVariant {
                        def_id: object_def,
                        name: interner.intern("Object"),
                        fields: Vec::new(),
                        span,
                    },
                    HirVariant {
                        def_id: string_variant_def,
                        name: interner.intern("String"),
                        fields: Vec::new(),
                        span,
                    },
                ],
            }),
            span,
        };

        let panic_expr = HirExpression {
            id: HirId(10),
            kind: HirExpressionKind::Panic(Box::new(HirExpression {
                id: HirId(11),
                kind: HirExpressionKind::Literal(HirLiteral::String(
                    interner.intern("ERR001 variant trap"),
                )),
                ty: Some(string_ty),
                span,
            })),
            ty: Some(types.primitive(Primitive::Void)),
            span,
        };
        let guarded_panic = HirStatement {
            id: HirId(12),
            kind: HirStatementKind::Expr(HirExpression {
                id: HirId(13),
                kind: HirExpressionKind::If {
                    cond: Box::new(HirExpression {
                        id: HirId(14),
                        kind: HirExpressionKind::Literal(HirLiteral::Bool(should_trap)),
                        ty: Some(bool_ty),
                        span,
                    }),
                    then_block: HirBlock::simple(
                        vec![HirStatement {
                            id: HirId(15),
                            kind: HirStatementKind::Expr(panic_expr),
                            span,
                        }],
                        None,
                        span,
                    ),
                    then_catch: None,
                    else_block: None,
                },
                ty: Some(types.primitive(Primitive::Void)),
                span,
            }),
            span,
        };
        let bind_set = HirStatement {
            id: HirId(16),
            kind: HirStatementKind::Local(HirLocal {
                def_id: DefId(20),
                name: interner.intern("s"),
                ty: Some(enum_ty),
                init: Some(HirExpression {
                    id: HirId(17),
                    kind: HirExpressionKind::Path(set_def),
                    ty: Some(enum_ty),
                    span,
                }),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span,
        };
        let bind_map = HirStatement {
            id: HirId(18),
            kind: HirStatementKind::Local(HirLocal {
                def_id: DefId(21),
                name: interner.intern("m"),
                ty: Some(enum_ty),
                init: Some(HirExpression {
                    id: HirId(19),
                    kind: HirExpressionKind::Path(map_def),
                    ty: Some(enum_ty),
                    span,
                }),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span,
        };

        let hir = HirModule {
            items: vec![enum_item],
            entry: Some(HirBlock::simple(
                vec![bind_set, bind_map, guarded_panic],
                None,
                span,
            )),
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };
        TsCodegen::new(&hir, &types, &interner)
            .generate(&hir, &types, &interner)
            .expect("enum Set/Map module emits")
            .code
    };

    let ok_ts = make_enum_module(false);
    let trap_ts = make_enum_module(true);
    assert!(ok_ts.contains("new globalThis.Map("), "{ok_ts}");
    assert!(ok_ts.contains("new globalThis.Set("), "{ok_ts}");
    assert!(ok_ts.contains("const Set: Action ="), "{ok_ts}");
    assert!(ok_ts.contains("const Map: Action ="), "{ok_ts}");

    run_tsc_strict_check(&[("ok.ts", &ok_ts), ("trap.ts", &trap_ts)]);

    let dir = tempfile::tempdir().expect("create node tempdir");
    let ok_mjs = crate::node_artifact::build(&ok_ts).expect("build ok artifact");
    let ok_path = dir.path().join("ok.mjs");
    std::fs::write(&ok_path, ok_mjs).expect("write ok.mjs");
    let ok_out = std::process::Command::new("node")
        .arg(&ok_path)
        .output()
        .expect("run ok.mjs");
    assert!(
        ok_out.status.success(),
        "module with Set/Map enum variants must load without TDZ ReferenceError: {}",
        String::from_utf8_lossy(&ok_out.stderr)
    );

    let trap_mjs = crate::node_artifact::build(&trap_ts).expect("build trap artifact");
    let trap_path = dir.path().join("trap.mjs");
    std::fs::write(&trap_path, trap_mjs).expect("write trap.mjs");
    let trap_out = std::process::Command::new("node")
        .arg(&trap_path)
        .output()
        .expect("run trap.mjs");
    assert_eq!(
        trap_out.status.code(),
        Some(66),
        "ERR001 trap must preserve exit class 66: {}",
        String::from_utf8_lossy(&trap_out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&trap_out.stderr),
        "abort: ERR001 variant trap\n"
    );
}

#[test]
fn browser_vm_without_process_does_not_throw_type_error_on_trap_exit_or_cli() {
    use crate::module::TsCodegen;
    use radix_codegen_shared::Codegen;
    use radix_codegen_shared::cli_ir::{CliExit, CliMode, CliOption, CliProgram, CliType};
    use radix_hir::{
        DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule,
        HirStatement, HirStatementKind,
    };
    use radix_lexer::{Interner, Span};
    use radix_types::{Primitive, TypeTable};

    let span = Span::new(0, 1);

    // 1. Trapping script (HostEnvironment::Process).
    let trap_ts = {
        let mut interner = Interner::new();
        let types = TypeTable::new();
        let str_ty = types.primitive(Primitive::String);
        let void_ty = types.primitive(Primitive::Void);
        let hir = HirModule {
            items: Vec::new(),
            entry: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(1),
                    kind: HirStatementKind::Expr(HirExpression {
                        id: HirId(2),
                        kind: HirExpressionKind::Panic(Box::new(HirExpression {
                            id: HirId(3),
                            kind: HirExpressionKind::Literal(HirLiteral::String(
                                interner.intern("ERR001 browser trap"),
                            )),
                            ty: Some(str_ty),
                            span,
                        })),
                        ty: Some(void_ty),
                        span,
                    }),
                    span,
                }],
                None,
                span,
            )),
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };
        TsCodegen::new(&hir, &types, &interner)
            .generate(&hir, &types, &interner)
            .expect("trap script emits")
            .code
    };

    // 2. Sync `main exit` scripts (42 and out-of-range 300).
    let make_exit_script = |code_val: u64, is_async: bool| {
        let interner = Interner::new();
        let types = TypeTable::new();
        let int_ty = types.primitive(Primitive::Int);
        let lit = HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Literal(HirLiteral::Int(code_val)),
            ty: Some(int_ty),
            span,
        };
        let ret_expr = if is_async {
            HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Await(Box::new(lit)),
                ty: Some(int_ty),
                span,
            }
        } else {
            lit
        };
        let hir = HirModule {
            items: Vec::new(),
            entry: Some(HirBlock::simple(Vec::new(), Some(Box::new(ret_expr)), span)),
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: is_async,
        };
        TsCodegen::new(&hir, &types, &interner)
            .generate(&hir, &types, &interner)
            .expect("exit script emits")
            .code
    };
    let sync_exit_42_ts = make_exit_script(42, false);
    let sync_exit_300_ts = make_exit_script(300, false);
    let async_exit_300_ts = make_exit_script(300, true);

    // 3. Entry-less script.
    let no_entry_ts = {
        let interner = Interner::new();
        let types = TypeTable::new();
        let hir = HirModule {
            items: Vec::new(),
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };
        TsCodegen::new(&hir, &types, &interner)
            .generate(&hir, &types, &interner)
            .expect("no-entry script emits")
            .code
    };

    // 4. CLI script with CliExit::Fixed(300).
    let cli_ts = {
        let mut interner = Interner::new();
        let types = TypeTable::new();
        let args_sym = interner.intern("args");
        let flag_sym = interner.intern("flag");
        let hir = HirModule {
            items: Vec::new(),
            entry: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(1),
                    kind: HirStatementKind::Local(radix_hir::HirLocal {
                        def_id: DefId(10),
                        name: args_sym,
                        ty: None,
                        init: None,
                        mutable: false,
                        is_await: false,
                        runtime_provided: true,
                        await_store: None,
                        size: radix_hir::HirLocalSize::None,
                    }),
                    span,
                }],
                None,
                span,
            )),
            entry_annotations: Vec::new(),
            entry_args_name: Some(args_sym),
            entry_is_async: false,
        };
        let cli_program = CliProgram {
            name: "demo".to_owned(),
            version: Some("1.0.0".to_owned()),
            description: None,
            mode: CliMode::SingleCommand,
            entry_args: "args".to_owned(),
            options: vec![CliOption {
                binding: "flag".to_owned(),
                binding_symbol: flag_sym,
                short: Some("f".to_owned()),
                long: Some("flag".to_owned()),
                description: None,
                ty: CliType::Bool,
                flag: true,
                global: false,
                default: None,
                span,
            }],
            operands: Vec::new(),
            global_options: Vec::new(),
            global_operands: Vec::new(),
            commands: Vec::new(),
            exit: Some(CliExit::Fixed(300)),
        };
        TsCodegen::new(&hir, &types, &interner)
            .generate_cli(&hir, &types, &interner, &cli_program)
            .expect("cli script emits")
            .code
    };

    run_tsc_strict_check(&[
        ("trap.ts", &trap_ts),
        ("exit42.ts", &sync_exit_42_ts),
        ("exit300.ts", &sync_exit_300_ts),
        ("async_exit300.ts", &async_exit_300_ts),
        ("no_entry.ts", &no_entry_ts),
        ("cli.ts", &cli_ts),
    ]);

    // Browser-like VM simulation (globalThis.process === undefined).
    let runner = r#"
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { stripTypeScriptTypes } from 'node:module';
import vm from 'node:vm';

const scripts = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));

async function evalBrowser(tsCode) {
  const js = stripTypeScriptTypes(tsCode, { mode: 'transform' });
  const errors = [];
  const logs = [];
  const sandbox = {
    Map,
    Set,
    Error,
    Object,
    String,
    Number,
    console: {
      error: (...args) => errors.push(args.join(' ')),
      log: (...args) => logs.push(args.join(' ')),
    },
    process: undefined,
  };
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  const result = vm.runInContext(js, sandbox);
  // Drain microtasks in case the entry uses Promise.then(...)
  await new Promise((r) => setImmediate(r));
  return { result, errors, logs };
}

const trapRes = await evalBrowser(scripts.trap);
assert.deepEqual(trapRes.errors, ['abort: ERR001 browser trap']);

const exit42Res = await evalBrowser(scripts.exit42);
assert.deepEqual(exit42Res.errors, []);

const exit300Res = await evalBrowser(scripts.exit300);
assert.deepEqual(exit300Res.errors, ['error: main exit code outside 0..255']);

const asyncExit300Res = await evalBrowser(scripts.asyncExit300);
assert.deepEqual(asyncExit300Res.errors, ['error: main exit code outside 0..255']);

const noEntryRes = await evalBrowser(scripts.noEntry);
assert.deepEqual(noEntryRes.errors, ['error: no entry function in MIR program']);

const cliRes = await evalBrowser(scripts.cli);
assert.deepEqual(cliRes.errors, ['error: main exit code outside 0..255']);
"#;

    let dir = tempfile::tempdir().expect("create vm tempdir");
    let payload_path = dir.path().join("scripts.json");
    let runner_path = dir.path().join("runner.mjs");
    let payload = serde_json::json!({
        "trap": trap_ts,
        "exit42": sync_exit_42_ts,
        "exit300": sync_exit_300_ts,
        "asyncExit300": async_exit_300_ts,
        "noEntry": no_entry_ts,
        "cli": cli_ts,
    });
    std::fs::write(&payload_path, payload.to_string()).expect("write payload");
    std::fs::write(&runner_path, runner).expect("write runner");

    let vm_out = std::process::Command::new("node")
        .arg(&runner_path)
        .arg(&payload_path)
        .output()
        .expect("run browser vm harness");
    assert!(
        vm_out.status.success(),
        "browser VM harness failed:\n{}\n{}",
        String::from_utf8_lossy(&vm_out.stdout),
        String::from_utf8_lossy(&vm_out.stderr)
    );

    // Verify identical Node exit-code semantics when process IS present.
    let run_node_ts = |name: &str, ts: &str| {
        let p = dir.path().join(name);
        std::fs::write(&p, ts).expect("write node ts");
        std::process::Command::new("node")
            .arg(&p)
            .output()
            .expect("run node ts")
    };

    let node_trap = run_node_ts("node_trap.ts", &trap_ts);
    assert_eq!(node_trap.status.code(), Some(66));
    assert_eq!(
        String::from_utf8_lossy(&node_trap.stderr),
        "abort: ERR001 browser trap\n"
    );

    let node_exit42 = run_node_ts("node_exit42.ts", &sync_exit_42_ts);
    assert_eq!(node_exit42.status.code(), Some(42));

    let node_exit300 = run_node_ts("node_exit300.ts", &sync_exit_300_ts);
    assert_eq!(node_exit300.status.code(), Some(70));
    assert_eq!(
        String::from_utf8_lossy(&node_exit300.stderr),
        "error: main exit code outside 0..255\n"
    );

    let node_async_exit300 = run_node_ts("node_async_exit300.ts", &async_exit_300_ts);
    assert_eq!(node_async_exit300.status.code(), Some(70));
    assert_eq!(
        String::from_utf8_lossy(&node_async_exit300.stderr),
        "error: main exit code outside 0..255\n"
    );

    let node_no_entry = run_node_ts("node_no_entry.ts", &no_entry_ts);
    assert_eq!(node_no_entry.status.code(), Some(70));
    assert_eq!(
        String::from_utf8_lossy(&node_no_entry.stderr),
        "error: no entry function in MIR program\n"
    );

    let node_cli_help = std::process::Command::new("node")
        .arg({
            let p = dir.path().join("node_cli.ts");
            std::fs::write(&p, &cli_ts).expect("write node cli");
            p
        })
        .arg("--help")
        .output()
        .expect("run node cli --help");
    assert_eq!(node_cli_help.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&node_cli_help.stdout).contains("Usage: demo"));

    let node_cli_bad = std::process::Command::new("node")
        .arg(dir.path().join("node_cli.ts"))
        .arg("--bogus")
        .output()
        .expect("run node cli --bogus");
    assert_eq!(node_cli_bad.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&node_cli_bad.stderr).contains("error: unknown option '--bogus'")
    );
}
