//! A TypeScript script with no entry refuses at startup, matching the runner.

use crate::module::TsCodegen;
use radix_codegen_shared::{Codegen, HostEnvironment};
use radix_hir::{HirBlock, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::TypeTable;

fn hir(entry: Option<HirBlock>) -> HirModule {
    HirModule {
        items: Vec::new(),
        entry,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn emit_script(entry: Option<HirBlock>, host: HostEnvironment) -> String {
    let hir = hir(entry);
    let types = TypeTable::new();
    let interner = Interner::new();
    let mut codegen = TsCodegen::new(&hir, &types, &interner);
    codegen.set_host_environment(host);
    codegen
        .generate(&hir, &types, &interner)
        .expect("entry-less script emits")
        .code
}

#[test]
fn entry_less_script_reports_the_runner_text_and_exits_70_on_a_process_host() {
    let code = emit_script(None, HostEnvironment::Process);
    assert!(
        code.contains("console.error(\"error: no entry function in MIR program\")"),
        "{code}"
    );
    assert!(code.contains("process.exitCode = 70"), "{code}");
}

#[test]
fn entry_less_script_on_a_browser_host_reports_without_a_process_status() {
    let code = emit_script(None, HostEnvironment::Browser);
    assert!(
        code.contains("console.error(\"error: no entry function in MIR program\")"),
        "{code}"
    );
    assert!(!code.contains("process.exitCode"), "{code}");
}

#[test]
fn an_entry_keeps_the_script_free_of_the_no_entry_guard() {
    let entry = HirBlock::simple(vec![], None, Span::default());
    let code = emit_script(Some(entry), HostEnvironment::Process);
    assert!(!code.contains("no entry function in MIR program"), "{code}");
}

fn emit_module() -> String {
    let hir = hir(None);
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let namespace = interner.intern("Lib");
    TsCodegen::new_module(&hir, &types, &interner, namespace)
        .generate(&hir, &types, &interner)
        .expect("entry-less module emits")
        .code
}

#[test]
fn module_output_carries_no_no_entry_guard() {
    let code = emit_module();
    assert!(!code.contains("no entry function in MIR program"), "{code}");
}

#[test]
fn no_entry_script_and_module_execution_contract() {
    use std::{fs, process::Command};

    let dir = std::env::temp_dir().join(format!("radix-ts-no-entry-{}", std::process::id()));
    fs::create_dir_all(&dir).expect("create TypeScript test directory");
    fs::write(
        dir.join("script.ts"),
        emit_script(None, HostEnvironment::Process),
    )
    .expect("write script");
    let entry = HirBlock::simple(vec![], None, Span::default());
    fs::write(
        dir.join("entry.ts"),
        emit_script(Some(entry), HostEnvironment::Process),
    )
    .expect("write script with empty entry");
    fs::write(dir.join("library.ts"), emit_module()).expect("write module");
    fs::write(
        dir.join("consumer.ts"),
        "import { Lib } from './library';\nconsole.log('import-ok', Object.keys(Lib).length);\n",
    )
    .expect("write module consumer");
    let build = Command::new("tsc")
        .current_dir(&dir)
        .args([
            "--strict",
            "--target",
            "ES2020",
            "--module",
            "commonjs",
            "script.ts",
            "entry.ts",
            "library.ts",
            "consumer.ts",
        ])
        .output()
        .expect("run TypeScript compiler");
    assert!(
        build.status.success(),
        "tsc failed: {}{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    let run = |file: &str| {
        Command::new("node")
            .current_dir(&dir)
            .arg(file)
            .output()
            .expect("run compiled JavaScript")
    };
    let script = run("script.js");
    assert_eq!(script.status.code(), Some(70));
    assert_eq!(script.stderr, b"error: no entry function in MIR program\n");
    assert!(script.stdout.is_empty());

    let entry = run("entry.js");
    assert!(entry.status.success(), "{entry:?}");
    assert!(entry.stdout.is_empty());
    assert!(entry.stderr.is_empty());

    let consumer = run("consumer.js");
    assert!(consumer.status.success(), "{consumer:?}");
    assert_eq!(consumer.stdout, b"import-ok 0\n");
    assert!(consumer.stderr.is_empty());
    fs::remove_dir_all(dir).expect("remove TypeScript test directory");
}
