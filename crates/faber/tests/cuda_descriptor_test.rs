//! Process-level refusal coverage for the NVVM descriptor option on `faber emit`.

#[cfg(feature = "mir-llvm")]
use std::process::Command;

#[cfg(feature = "mir-llvm")]
fn faber() -> String {
    std::env::var("CARGO_BIN_EXE_faber").expect("cargo supplies the faber test binary path")
}

#[test]
#[cfg(feature = "mir-llvm")]
fn cuda_descriptor_refuses_non_llvm_targets() {
    let directory = tempfile::tempdir().expect("temporary descriptor directory");
    let descriptor = directory.path().join("kernel.json");
    let output = Command::new(faber())
        .args(["emit", "-t", "rust", "--cuda-descriptor"])
        .arg(&descriptor)
        .arg("source.fab")
        .output()
        .expect("run faber emit with the wrong descriptor target");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--cuda-descriptor requires --target llvm-text"),
        "unexpected refusal: {stderr}"
    );
}

#[test]
#[cfg(feature = "mir-llvm")]
fn cuda_descriptor_refuses_stdin_inputs() {
    let directory = tempfile::tempdir().expect("temporary descriptor directory");
    let descriptor = directory.path().join("kernel.json");
    let output = Command::new(faber())
        .args(["emit", "-t", "llvm-text", "--cuda-descriptor"])
        .arg(&descriptor)
        .arg("-")
        .output()
        .expect("run faber emit with stdin descriptor input");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--cuda-descriptor requires a file input (stdin cannot be re-read)"),
        "unexpected refusal: {stderr}"
    );
}
