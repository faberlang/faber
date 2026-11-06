//! Runtime size witnesses execute through the reference runner just like the legacy spelling.

use std::fs;
use std::process::Command;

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
        .args(["run", "--device", "reference"])
        .arg(&path)
        .output()
        .expect("run source on the reference runner");
    (
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
        output.status.success(),
    )
}

#[test]
fn let_size_witness_builds_and_prints_on_the_reference_runner() {
    let dir = tempfile::tempdir().expect("scratch directory");
    let (let_stdout, let_stderr, let_ok) =
        run_size_spelling(dir.path(), "let-size.fab", "let size R ← rows");
    assert!(let_ok, "let size runner failed:\n{let_stderr}");

    let (const_stdout, const_stderr, const_ok) =
        run_size_spelling(dir.path(), "const-size.fab", "const size R ← rows");
    assert!(const_ok, "legacy const size runner failed:\n{const_stderr}");
    assert_eq!(let_stdout, const_stdout);
    assert!(
        !let_stdout.trim().is_empty(),
        "tensor output must be printed"
    );
}
