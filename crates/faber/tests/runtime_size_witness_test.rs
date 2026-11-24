//! Runtime size witnesses execute through the reference runner.

use std::fs;
use std::process::Command;

#[cfg(feature = "interpreter")]
fn run_size_spelling(
    dir: &std::path::Path,
    file: &str,
    declaration: &str,
) -> (String, String, bool) {
    let path = dir.join(file);
    let source = format!(
        "+++\nlocale = \"en\"\n+++\nfn build(int rows) → void {{\n    {declaration}\n    let tensor<f32, [R]> values ← tf32[R] {{}}\n    print values\n}}\n\nmain {{\n    build(2)\n}}\n"
    );
    fs::write(&path, source).expect("write size witness source");
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--device", "interpreter"])
        .arg(&path)
        .output()
        .expect("run source on the reference runner");
    (
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
        output.status.success(),
    )
}

#[cfg(feature = "interpreter")]
#[test]
fn let_size_witness_builds_and_prints_on_the_reference_runner() {
    let dir = tempfile::tempdir().expect("scratch directory");
    let (stdout, stderr, ok) = run_size_spelling(dir.path(), "let-size.fab", "let size R ← rows");
    assert!(ok, "let size runner failed:\n{stderr}");
    assert_eq!(stdout, "[0.0, 0.0]\n");
}

/// Run one source on the default Cranelift JIT runner.
fn run_on_clif(dir: &std::path::Path, file: &str, source: &str) -> (String, String, i32) {
    let path = dir.join(file);
    fs::write(&path, source).expect("write clif size witness source");
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .arg("run")
        .arg(&path)
        .output()
        .expect("run source on the Cranelift JIT");
    (
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
        output.status.code().unwrap_or(-1),
    )
}

const SIBLING_WITNESS_SOURCE: &str = r#"+++
locale = "en"
+++
fn fetch<size A>(trapping<i32, 0 ‥ A> row, tensor<f32, [A, 16]> table) → f32 {
    return table[[row, 1]]
}

main {
    let tensor<f32, [4, 16]> table ← empty
    print fetch(1, table)
}
"#;

#[test]
fn a_sibling_witnessed_argument_store_accepts_and_traps_on_clif() {
    let dir = tempfile::tempdir().expect("scratch directory");
    let (stdout, stderr, code) = run_on_clif(dir.path(), "accept.fab", SIBLING_WITNESS_SOURCE);
    assert_eq!(code, 0, "the accepted call must run:\n{stderr}");
    assert!(
        stderr.contains("engine: clif-jit"),
        "the run must use the Cranelift JIT:\n{stderr}"
    );
    assert_eq!(stdout, "0.0\n");

    let trap_source = SIBLING_WITNESS_SOURCE.replace("fetch(1, table)", "fetch(4, table)");
    let (stdout, stderr, code) = run_on_clif(dir.path(), "trap.fab", &trap_source);
    assert_eq!(
        code, 70,
        "an out-of-range argument store must trap:\n{stderr}"
    );
    assert!(
        stdout.is_empty(),
        "the trapping run prints nothing before the store:\n{stdout}"
    );
    assert!(
        stderr.contains("(argument `row`)"),
        "the trap names the callee parameter, got:\n{stderr}"
    );
}

const EXPLICIT_SIZE_SOURCE: &str = r#"+++
locale = "en"
+++
fn fetch<size A>(trapping<i32, 0 ‥ A> row, tensor<f32, [A, 16]> table) → f32 {
    return table[[row, 1]]
}

main {
    let tensor<f32, [4, 16]> table ← empty
    print fetch<size 4>(1, table)
}
"#;

#[test]
fn an_explicit_size_argument_store_accepts_and_traps_on_clif() {
    let dir = tempfile::tempdir().expect("scratch directory");
    let (stdout, stderr, code) =
        run_on_clif(dir.path(), "explicit-accept.fab", EXPLICIT_SIZE_SOURCE);
    assert_eq!(
        code, 0,
        "the accepted explicit-size call must run:\n{stderr}"
    );
    assert!(
        stderr.contains("engine: clif-jit"),
        "the run must use the Cranelift JIT:\n{stderr}"
    );
    assert_eq!(stdout, "0.0\n");

    let trap_source =
        EXPLICIT_SIZE_SOURCE.replace("fetch<size 4>(1, table)", "fetch<size 4>(4, table)");
    let (stdout, stderr, code) = run_on_clif(dir.path(), "explicit-trap.fab", &trap_source);
    assert_eq!(
        code, 70,
        "an out-of-range explicit-size argument store must trap:\n{stderr}"
    );
    assert!(
        stdout.is_empty(),
        "the trapping run prints nothing before the store:\n{stdout}"
    );
    assert!(
        stderr.contains("(argument `row`)"),
        "the trap names the callee parameter, got:\n{stderr}"
    );
}
