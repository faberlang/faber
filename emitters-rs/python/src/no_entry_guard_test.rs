//! A Python unit with no entry refuses at startup, matching the runner.

use crate::PythonCodegen;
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

fn emit(hir: &HirModule) -> String {
    let types = TypeTable::new();
    let interner = Interner::new();
    PythonCodegen::new(hir, &types, &interner)
        .generate(hir, &types, &interner)
        .expect("entry-less module emits")
        .code
}

#[test]
fn entry_less_module_refuses_at_startup_with_the_runner_text() {
    let code = emit(&hir(None));
    assert!(code.contains("if __name__ == \"__main__\":"), "{code}");
    assert!(
        code.contains("error: no entry function in MIR program"),
        "{code}"
    );
    assert!(code.contains("__import__(\"sys\").exit(70)"), "{code}");
}

#[test]
fn an_entry_keeps_the_module_free_of_the_no_entry_guard() {
    // An empty `incipit` still runs and exits 0: the guard keys on the entry's
    // presence, not on whether its body emits statements.
    let code = emit(&hir(Some(HirBlock::simple(vec![], None, Span::default()))));
    assert!(!code.contains("no entry function in MIR program"), "{code}");
}

#[test]
fn no_entry_execution_and_import_contract() {
    use std::process::Command;

    let code = emit(&hir(None));
    let direct = Command::new("python3")
        .args(["-c", &code])
        .output()
        .unwrap();
    assert_eq!(direct.status.code(), Some(70));
    assert_eq!(direct.stderr, b"error: no entry function in MIR program\n");
    assert!(direct.stdout.is_empty());

    // Import the generated file through the normal module machinery.
    let import = Command::new("python3")
        .args(["-c", "import pathlib, sys, tempfile\nwith tempfile.TemporaryDirectory() as d:\n pathlib.Path(d, 'generated.py').write_text(sys.argv[1])\n sys.path.insert(0, d)\n import generated\n", &code])
        .output().unwrap();
    assert!(import.status.success(), "{import:?}");
    assert!(import.stderr.is_empty());

    let entry = emit(&hir(Some(HirBlock::simple(vec![], None, Span::default()))));
    let output = Command::new("python3")
        .args(["-c", &entry])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty());
}
