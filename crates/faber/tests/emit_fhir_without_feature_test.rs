#![cfg(not(feature = "hir-fhir"))]

use std::fs;
use std::process::Command;

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

#[test]
fn emit_fhir_without_feature_refuses_by_identity() {
    let dir = TempDir::new("faber-emit-fhir", "feature-off");
    let source = dir.join("tiny.fab");
    let output_path = dir.join("tiny.fhir");
    fs::write(&source, "main { print 1 }\n").expect("write valid source");

    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["emit", "-t", "fhir"])
        .arg(&source)
        .args(["-o"])
        .arg(&output_path)
        .output()
        .expect("run faber emit -t fhir");

    assert_eq!(
        output.status.code(),
        Some(69),
        "expected unavailable exit status"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        first_error_identity(&stderr),
        Some("PKG001:target_not_in_this_build"),
        "refusal must preserve its structured identity, got:\n{stderr}"
    );
    assert!(
        !output_path.exists(),
        "unavailable target refusal must not create an output artifact"
    );
}

/// The `CODE:issue` identity of the first rendered error header, or `None`
/// when there is no coded error. Comparing the identity, not searching the
/// rendered text, keeps this test off the diagnostic wording.
fn first_error_identity(stderr: &str) -> Option<&str> {
    stderr.lines().find_map(|line| {
        let rest = line.strip_prefix("error[")?;
        rest.split_once(']').map(|(identity, _)| identity)
    })
}
