//! Driver-integrated TypeScript raw-bits list conversion tests.
//!
//! `list<bN>` elements are carried as `number` (b8/b16/b32) or `bigint` (b64),
//! so a same-width `list<bN> ↔ list<iN | uN | float>` conversion must read the
//! pattern as the target type through the scalar bits conversion; a bare `as`
//! assertion is both wrong and (for `number ↦ bigint`) refused by `tsc`.

use std::process::Command;

const BITS_SIGNED_CASE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../corpus/reference/operator-group/conversion/conversio-lista-bits-signed.fab"
));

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

fn pinned_stdout() -> &'static str {
    BITS_SIGNED_CASE
        .split("+++ text stdout\n")
        .nth(1)
        .expect("bits↔signed case pins its stdout")
}

fn compile_case() -> String {
    let compiled = radix_module::program::compile_cli_source(
        "conversio-lista-bits-signed.fab",
        BITS_SIGNED_CASE,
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
    output.code
}

/// Every same-width raw-bits list row emits the scalar reinterpretation for
/// each element, never the `as bigint` assertion `tsc` refuses.
#[test]
fn corpus_bits_signed_list_case_reinterprets_each_element() {
    let code = compile_case();
    assert!(
        !code.contains("value as bigint"),
        "a number element must not be asserted as bigint: {code}"
    );
    // `list<b8> ↦ list<i8>`: sign-extend the byte pattern.
    assert!(
        code.contains("v >= 128 ? v - 256 : v"),
        "b8 → i8 must sign-extend each element: {code}"
    );
    // `list<b32> ↦ list<f32>`: read the IEEE pattern through a DataView.
    assert!(
        code.contains("new DataView(new ArrayBuffer(4))"),
        "b32 → f32 must reinterpret the IEEE pattern: {code}"
    );
    // `list<f64> ↦ list<b64>`: write the IEEE pattern into the bigint carrier.
    assert!(
        code.contains("new DataView(new ArrayBuffer(8))") && code.contains("getBigUint64(0)"),
        "f64 → b64 must move the IEEE pattern into the bits carrier: {code}"
    );
}

/// The production TypeScript output for the corpus case, run against the
/// in-tree TypeScript runtime, prints the pinned values.
#[test]
#[ignore = "toolchain test: spawns node; run with scripta/toolchain-tests"]
fn corpus_bits_signed_list_case_runs_under_node() {
    let Some(major) = node_major() else {
        eprintln!("skipped: no node on PATH");
        return;
    };
    if major < 24 {
        eprintln!("skipped: node {major} cannot strip types");
        return;
    }
    let mut code = compile_case();
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../runtime/typescript/index.ts")
        .canonicalize()
        .expect("the in-tree TypeScript runtime is present");
    let import = format!("\"file://{}\"", runtime.display());
    code = code.replace("\"@faber/runtime\"", &import);
    let dir = std::env::temp_dir().join(format!("faber-ts-bits-case-{}", std::process::id()));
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
    assert_eq!(stdout, pinned_stdout());
}
