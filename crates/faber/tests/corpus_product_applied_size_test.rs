use std::path::Path;
use std::process::{Command, Stdio};

fn faber() -> Command {
    Command::new(env!("CARGO_BIN_EXE_faber-bare"))
}

fn repo_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
}

#[test]
fn corpus_product_applied_size_direct_test_passes() {
    let output = faber()
        .args([
            "test",
            "corpus/product/cross-module-applied-size-field-projection",
        ])
        .current_dir(repo_root())
        .stdin(Stdio::null())
        .output()
        .expect("run fixture tests");
    assert!(
        output.status.success(),
        "fixture tests failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("1 passed; 0 failed; 0 blocked"), "{stdout}");
}

#[test]
fn corpus_product_applied_size_loader_runs_test_section() {
    let output = faber()
        .args([
            "corpus",
            "corpus/product",
            "--target",
            "clif-jit",
            "--filter",
            "cross-module-applied-size-field-projection",
        ])
        .current_dir(repo_root())
        .stdin(Stdio::null())
        .output()
        .expect("run corpus fixture");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "corpus failed:\nstdout:\n{stdout}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let rows: Vec<serde_json::Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).expect("corpus JSON row"))
        .collect();
    let case = rows
        .iter()
        .find(|row| {
            row["type"] == "case" && row["case"] == "cross-module-applied-size-field-projection"
        })
        .expect("fixture case row");
    assert_eq!(case["status"], "pass", "{case}");
    assert_eq!(case["tests"]["passed"], 1, "{case}");
    assert_eq!(case["tests"]["failed"], 0, "{case}");
    assert_eq!(case["tests"]["blocked"], 0, "{case}");
    let summary = rows
        .iter()
        .find(|row| row["type"] == "summary")
        .expect("corpus summary");
    assert_eq!(summary["cases"], 1, "{summary}");
    assert_eq!(summary["failed"], 0, "{summary}");
}
