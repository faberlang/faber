//! A runnable Swift unit with no entry refuses at startup, matching the runner.

use crate::{OutputMode, SwiftCodegen};
use radix_codegen_shared::Codegen;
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

fn emit(entry: Option<HirBlock>, mode: OutputMode, module: Option<&str>) -> String {
    let hir = hir(entry);
    let types = TypeTable::new();
    let interner = Interner::new();
    let mut codegen = SwiftCodegen::new(&hir, &types, &interner);
    codegen.set_output_mode(mode, module);
    codegen
        .generate(&hir, &types, &interner)
        .expect("entry-less module emits")
        .code
}

#[test]
fn application_output_without_an_entry_traps_with_the_runner_text() {
    let code = emit(None, OutputMode::Application, None);
    let trap = format!(
        "faberFail(\"{}\", 70)",
        radix_codegen_shared::entry_exit::NO_ENTRY_FUNCTION
    );
    assert!(code.contains(&trap), "{code}");
    // `faberFail` is the shared trap helper: it prints `error: <text>`.
    assert!(code.contains("func faberFail("), "{code}");
}

#[test]
fn an_entry_keeps_application_output_free_of_the_no_entry_trap() {
    let entry = HirBlock::simple(vec![], None, Span::default());
    let code = emit(Some(entry), OutputMode::Application, None);
    assert!(!code.contains("no entry function in MIR program"), "{code}");
}

#[test]
fn library_and_package_member_output_carry_no_no_entry_trap() {
    for (mode, module) in [
        (OutputMode::Library, Some("FaberModule")),
        (OutputMode::PackageMember, Some("Rooms")),
    ] {
        let code = emit(None, mode, module);
        assert!(!code.contains("no entry function in MIR program"), "{code}");
    }
}

#[test]
fn no_entry_execution_and_library_contract() {
    use std::{fs, process::Command};
    let dir = std::env::temp_dir().join(format!("radix-swift-no-entry-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let source = dir.join("main.swift");
    let binary = dir.join("program");
    let run = |code: &str| {
        fs::write(&source, code).unwrap();
        let build = Command::new("swiftc")
            .arg(&source)
            .arg("-o")
            .arg(&binary)
            .output()
            .unwrap();
        assert!(
            build.status.success(),
            "{}",
            String::from_utf8_lossy(&build.stderr)
        );
        Command::new(&binary).output().unwrap()
    };
    let output = run(&emit(None, OutputMode::Application, None));
    assert_eq!(output.status.code(), Some(70));
    assert_eq!(output.stderr, b"error: no entry function in MIR program\n");
    assert!(output.stdout.is_empty());
    let entry = HirBlock::simple(vec![], None, Span::default());
    let output = run(&emit(Some(entry), OutputMode::Application, None));
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty());
    for (mode, module) in [
        (OutputMode::Library, Some("FaberModule")),
        (OutputMode::PackageMember, Some("Rooms")),
    ] {
        let output = run(&emit(None, mode, module));
        assert!(output.status.success(), "{output:?}");
        assert!(output.stderr.is_empty());
    }
    fs::remove_dir_all(dir).unwrap();
}
