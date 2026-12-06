//! Behavior corpus stream oracles on the Cranelift JIT CPU route.

#![cfg(feature = "mir-clif")]

use std::path::PathBuf;
use std::process::Command;

#[test]
fn behavior_read_line_passes_on_clif_jit_cpu() {
    let case = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/deprecated-io/read-line/main.fab");
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "clif-jit", "--device", "cpu"])
        .arg(case)
        .output()
        .expect("run read-line corpus case");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stdout}\n{stderr}");
    let record = stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .find(|record| record["type"] == "case")
        .unwrap_or_else(|| panic!("no case record\nstdout:\n{stdout}\nstderr:\n{stderr}"));
    assert_eq!(record["status"], "pass", "{record}\nstderr:\n{stderr}");
}

#[test]
fn clif_jit_cpu_corpus_separates_legacy_print_advisories_from_runtime_stderr() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior");
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "clif-jit", "--device", "cpu"])
        .arg(root)
        .args([
            "--case",
            concat!(
                "register-lane/runner-divides-register-pairs-and-takes-their-extrema-lane-by-lane/main.fab,",
                "deprecated-io/console-out-discarded/main.fab,",
                "textus/runner-runs-mone-to-stderr-buffer/main.fab",
            ),
        ])
        .output()
        .expect("run corpus cases");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stdout}\n{stderr}");
    let rows: Vec<serde_json::Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).expect("corpus JSON row"))
        .filter(|row: &serde_json::Value| row["type"] == "case")
        .collect();
    assert_eq!(rows.len(), 3, "{stdout}");
    for row in rows {
        // A blank golden, a pinned compile warning, and a nonempty runtime golden all pass.
        assert_eq!(row["status"], "pass", "{row}\n{stderr}");
    }
}
