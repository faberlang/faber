//! A kernel whose scalar parameter follows its `mut` output launches on the CPU device.
//!
//! The row-norm corpus case declares its row and lane kernels with the scalar both before and
//! after the output, and each call checks its result against an f64 reference. Running the case
//! through the CPU device's clif-jit route proves both orders launch and compute the same result.

#![cfg(all(feature = "device-runtime", feature = "run", feature = "mir-clif"))]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn case() -> PathBuf {
    root()
        .join("corpus/behavior/row-norm-literal-shape/rms-layer-softmax-at-literal-shapes/main.fab")
}

fn has_diagnostic_identity(stderr: &str, identity: &str) -> bool {
    stderr.lines().any(|line| line.starts_with(identity))
}

/// The case's row kernels (`rms_scalar_eps_after`, `rms_norm_rows`,
/// `layer_scalar_eps_after`) and lane kernels (`lane_scalar_after`) put the
/// scalar after the `mut` output; their before-output siblings do not. Every
/// call prints its mismatch count, and the stdout golden is all zeros.
#[test]
fn scalar_after_output_runs_on_the_cpu_device() {
    let source = fs::read_to_string(case()).expect("read the corpus case");
    let expected = radix::module::driver::stream_section_text(
        &source,
        radix::module::driver::SectionStream::Stdout,
    )
    .expect("the case carries a stdout golden");
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--target", "clif-jit", "--device", "cpu"])
        .arg(case())
        .stdin(Stdio::null())
        .output()
        .expect("run faber");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !has_diagnostic_identity(&stderr, "error[PKG001:E_DEVICE_UNSUPPORTED]"),
        "the CPU device admitted the kernel: stderr={stderr:?}"
    );
    assert!(
        output.status.success(),
        "the case runs on the CPU device: stderr={stderr:?}"
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        expected,
        "every form matches its reference: stderr={stderr:?}"
    );
}
