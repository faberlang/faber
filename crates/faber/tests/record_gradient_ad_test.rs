//! End-to-end record-gradient corpus regressions.
//! These exercise CPU device execution and the device-gated AIR backward pass.

#![cfg(all(feature = "run", feature = "mir-clif", feature = "device-runtime"))]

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

    // The CLI renders the package envelope, not its structured arguments.
    // Inspect the same fixture at the production AIR preparation boundary.
    let source = std::fs::read_to_string(case("sparse-record-gradient-rejects"))
        .expect("read sparse corpus case");
    let session = radix::module::driver::Session::new(
        radix::module::driver::Config::default()
            .with_target(radix::module::codegen::Target::MirClif),
    );
    let mut analysis = radix::module::driver::analyze_source(
        &session,
        "main.fab",
        &source,
        radix::module::driver::AnalyzeRequest::default(),
    )
    .expect("sparse fixture must reach backward preparation");
    let error = match radix::module::driver::prepare_air_backward_bundle(&mut analysis) {
        Err(error) => error,
        Ok(_) => panic!("sparse record gradient must be refused"),
    };
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "record_gradient_sparse_unsettled"),
        "unexpected structured arguments: {:?}",
        error.args
    );
}
