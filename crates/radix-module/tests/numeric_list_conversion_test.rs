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
            .map(|diagnostic| diagnostic.diagnostic_id)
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
    let section = source
        .split_once("+++ text stdout\n")
        .expect("corpus case has a stdout section")
        .1;
    let expected = match section.find("\n+++ ") {
        Some(end) => &section[..=end],
        None => section,
    };
    assert_eq!(stdout, expected);
}

fn compile_inf_case() -> String {
    let source = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../corpus/reference/operator-group/conversion/conversio-lista-inf.fab"
    ));
    let compiled = radix_module::program::compile_cli_source(
        "conversio-lista-inf.fab",
        source,
        radix_module::codegen::Target::HirTypeScript,
    );
    assert!(
        compiled.success(),
        "{:?}",
        compiled
            .diagnostics
            .iter()
            .map(|diagnostic| diagnostic.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(radix_module::Output::TypeScript(output)) = compiled.output else {
        panic!("expected TypeScript output");
    };
    output.code
}

/// The production pipeline stores `inf` list elements as the exact `bigint`
/// carrier: an integer source widens with `BigInt(..)` and a float source
/// truncates toward zero behind a finiteness check, never `Number(..)`.
#[test]
fn corpus_inf_list_case_emits_bigint_elements() {
    let code = compile_inf_case();
    for line in code.lines().filter(|line| line.contains("Array<bigint>")) {
        assert!(
            !line.contains("=> Number("),
            "an inf list element was narrowed to number: {line}"
        );
    }
    // `[1, -7] ↦ list<inf>`: the integer carrier widens.
    assert!(code.contains("Array.from(l_small, (value) => BigInt(value))"), "{code}");
    // `list<f64>`/`list<f32>` rows truncate toward zero before the bigint.
    assert!(code.contains("Number.isFinite(__v) ? BigInt(Math.trunc(__v))"), "{code}");
    // The bounded `⊥` rows keep the bigint zero literal.
    assert!(code.contains("[0n]"), "{code}");
}

/// The emitted corpus case type-checks under `tsc` with the in-tree runtime
/// (the regression was a number/bigint type error, not a runtime value).
#[allow(clippy::format_push_string)]
#[test]
#[ignore = "toolchain test: spawns tsc; run with scripta/toolchain-tests"]
fn corpus_inf_list_case_typechecks_under_tsc() {
    if Command::new("tsc").arg("--version").output().is_err() {
        eprintln!("skipped: no tsc on PATH");
        return;
    }
    let code = compile_inf_case();
    let root = std::env::temp_dir().join(format!("faber-ts-inf-case-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("create case directory");
    std::fs::write(root.join("main.ts"), &code).expect("write emitted TypeScript");
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../runtime/typescript")
        .canonicalize()
        .expect("resolve the in-tree TypeScript runtime");
    let tsconfig = format!(
        "{{\"compilerOptions\":{{\"strict\":true,\"noEmit\":true,\"target\":\"ES2022\",\"module\":\"ESNext\",\"moduleResolution\":\"Bundler\",\"allowImportingTsExtensions\":true,\"baseUrl\":\".\",\"paths\":{{\"@faber/runtime\":[{:?}],\"@faber/runtime/*\":[{:?}]}}}},\"files\":[\"main.ts\"]}}",
        runtime.join("index.ts").to_string_lossy(),
        runtime.join("*").to_string_lossy()
    );
    std::fs::write(root.join("tsconfig.json"), tsconfig).expect("write TypeScript config");
    let result = Command::new("tsc")
        .args(["-p", "tsconfig.json"])
        .current_dir(&root)
        .output()
        .expect("run tsc on the emitted case");
    let _ = std::fs::remove_dir_all(&root);
    assert!(
        result.status.success(),
        "emitted inf case failed tsc:\n{}\n{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
}
