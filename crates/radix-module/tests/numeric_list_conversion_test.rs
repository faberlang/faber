//! Driver-integrated TypeScript numeric list conversion tests.

use std::process::Command;

fn node_major() -> Option<u32> {
    let output = Command::new("node").arg("--version").output().ok()?;
    let text = String::from_utf8(output.stdout).ok()?;
    text.trim()
        .trim_start_matches('v')
        .split('.')
        .next()?
        .parse()
        .ok()
}

/// The production pipeline emits the checked element store for the corpus
/// case, so its pinned `⊥` row cannot stay a silent `Number(...)` narrowing.
#[test]
fn corpus_numeric_list_case_emits_checked_narrowing() {
    let source = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../corpus/reference/operator-group/conversion/conversio-lista-numeric.fab"
    ));
    let compiled = radix_module::program::compile_cli_source(
        "conversio-lista-numeric.fab",
        source,
        radix_module::codegen::Target::HirTypeScript,
    );
    assert!(
        compiled.success(),
        "{:?}",
        compiled
            .diagnostics
            .iter()
            .map(|diagnostic| (diagnostic.code, diagnostic.issue()))
            .collect::<Vec<_>>()
    );
    let Some(radix_module::Output::TypeScript(output)) = compiled.output else {
        panic!("expected TypeScript output");
    };
    assert!(output.code.contains("exact.store("), "{}", output.code);
    assert!(output.code.contains("value to list conversion failed"), "{}", output.code);
    assert!(output.code.contains("\"i8\""), "{}", output.code);
}

/// The production TypeScript output for the corpus case, run against the
/// in-tree TypeScript runtime, prints the pinned values.
#[allow(clippy::format_push_string)]
#[test]
#[ignore = "toolchain test: spawns node; run with scripta/toolchain-tests"]
fn corpus_numeric_list_case_runs_under_node() {
    let Some(major) = node_major() else {
        eprintln!("skipped: no node on PATH");
        return;
    };
    if major < 24 {
        eprintln!("skipped: node {major} cannot strip types");
        return;
    }
    let source = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../corpus/reference/operator-group/conversion/conversio-lista-numeric.fab"
    ));
    let compiled = radix_module::program::compile_cli_source(
        "conversio-lista-numeric.fab",
        source,
        radix_module::codegen::Target::HirTypeScript,
    );
    assert!(compiled.success(), "{:?}", compiled.diagnostics);
    let Some(radix_module::Output::TypeScript(output)) = compiled.output else {
        panic!("expected TypeScript output");
    };
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../runtime/typescript/index.ts")
        .canonicalize()
        .expect("the in-tree TypeScript runtime is present");
    let import = format!("\"file://{}\"", runtime.display());
    let code = output.code.replace("\"@faber/runtime\"", &import);
    let dir = std::env::temp_dir().join(format!("faber-ts-numeric-case-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let file = dir.join("case.ts");
    std::fs::write(&file, code).expect("write case");
    let output = Command::new("node").arg(&file).output().expect("run node");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        output.status.success(),
        "node failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("utf8");
    assert_eq!(
        stdout,
        "[0]\n[0, 0]\n[1, 2]\n[1.0, 2.0]\n[1.0, 2.0]\n[1, 2]\n[13, 17, 11, 12, 16, 14, 10, 15]\n[1, -2, 127]\n[1, -2, 127]\n[9]\n[9007199254740992]\n[9007199254740992]\n[7]\n[8]\n"
    );
}
