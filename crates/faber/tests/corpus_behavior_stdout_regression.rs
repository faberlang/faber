//! The legacy line-read corpus oracle on the Cranelift JIT CPU route.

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
