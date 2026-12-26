//! Pin the complex casts-and-endian-io case against its corpus oracle.
#![cfg(all(feature = "run", feature = "mir-clif"))]

use std::path::Path;
use std::process::{Command, Stdio};

#[test]
fn complex_casts_and_endian_io_matches_its_corpus_oracle() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let case = root.join("corpus/behavior/complex/casts-and-endian-io/main.fab");
    let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(["corpus"])
        .arg(case)
        .args(["--target", "clif-jit"])
        .stdin(Stdio::null())
        .output()
        .expect("run complex corpus case");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    // `faber corpus` returns zero regardless of case verdicts, so the printed
    // case row carries the oracle verdict; no row means nothing was exercised.
    let row = stdout
        .lines()
        .find(|line| line.contains("\"type\":\"case\""))
        .unwrap_or_else(|| panic!("no case row was printed\n{stdout}\n{stderr}"));
    let row: serde_json::Value = serde_json::from_str(row).expect("case row is JSON");
    assert_eq!(
        row["status"].as_str(),
        Some("pass"),
        "case verdict\n{stdout}\n{stderr}"
    );
    assert!(output.status.success(), "{stdout}\n{stderr}");
}
