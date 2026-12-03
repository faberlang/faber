//! End-to-end record-gradient corpus regressions.

#![cfg(all(feature = "run", feature = "mir-clif"))]

use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

fn case(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/ad-record-gradient")
        .join(name)
        .join("main.fab")
}

fn run_case(name: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--target", "clif-jit", "--device", "cpu"])
        .arg(case(name))
        .stdin(Stdio::null())
        .output()
        .expect("run record-gradient case")
}

#[test]
fn record_gradient_matches_corpus_stdout() {
    let name = "record-backward-forwards-non-tensor-fields";
    let source = std::fs::read_to_string(case(name)).expect("read corpus case");
    let expected = radix::module::driver::stream_section_text(
        &source,
        radix::module::driver::SectionStream::Stdout,
    )
    .expect("stdout golden");
    let output = run_case(name);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout, expected.as_bytes());
}

#[test]
fn sparse_record_gradient_refuses_with_package_envelope() {
    let output = run_case("sparse-record-gradient-rejects");
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.lines().any(|line| line.starts_with("error[E0470]")),
        "{stderr}"
    );
}
