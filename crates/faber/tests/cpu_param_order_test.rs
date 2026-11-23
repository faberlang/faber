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

/// The CPU run below derives its expectation from the same case, so keep the
/// declarations and calls it proves in place: dropping an after-output form
/// must fail here rather than leave a shorter, still-zero golden.
#[test]
fn the_case_keeps_both_parameter_orders_for_row_and_lane_kernels() {
    let source = fs::read_to_string(case()).expect("read the corpus case");
    for declaration in [
        "fn rms_scalar_eps<size R, size C>(tensor<f32, [R, C]> x, tensor<f32, [C]> g, f32 eps, mut tensor<f32, [R, C]> o)",
        "fn rms_scalar_eps_after<size R, size C>(tensor<f32, [R, C]> x, tensor<f32, [C]> g, mut tensor<f32, [R, C]> o, f32 eps)",
        "fn rms_norm_rows<size T, size D>(tensor<f32, [T, D]> rrx, tensor<f32, [D]> rrw, mut tensor<f32, [T, D]> rro, f32 rreps)",
        "fn layer_scalar_eps<size R, size C>(tensor<f32, [R, C]> x, tensor<f32, [C]> g, f32 eps, mut tensor<f32, [R, C]> o)",
        "fn layer_scalar_eps_after<size R, size C>(tensor<f32, [R, C]> x, tensor<f32, [C]> g, mut tensor<f32, [R, C]> o, f32 eps)",
        "fn lane_scalar_before<size N>(tensor<f32, [N]> a, f32 s, mut tensor<f32, [N]> o)",
        "fn lane_scalar_after<size N>(tensor<f32, [N]> a, mut tensor<f32, [N]> o, f32 s)",
    ] {
        assert!(
            source.contains(declaration),
            "the case declares {declaration}"
        );
    }
    for call in [
        "rms_scalar_eps(x, g, 0.00001, mut o2)",
        "rms_scalar_eps_after(x, g, mut o8, 0.00001)",
        "rms_norm_rows(x, g, mut o9, 0.00001)",
        "layer_scalar_eps(x, g, 0.00001, mut o4)",
        "layer_scalar_eps_after(x, g, mut o10, 0.00001)",
        "lane_scalar_before(lane_in, 0.5, mut lane_before)",
        "lane_scalar_after(lane_in, mut lane_after, 0.5)",
    ] {
        assert!(source.contains(call), "the case calls {call}");
    }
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
    // Every form prints its mismatch count against the f64 reference, so an
    // empty or shorter golden would let the comparison below pass while
    // proving nothing.
    let golden: Vec<&str> = expected.lines().collect();
    assert_eq!(
        golden.len(),
        35,
        "the case prints one reference line per form and shape: {expected:?}"
    );
    assert!(
        golden.iter().all(|line| *line == "0"),
        "every form matches its reference: {expected:?}"
    );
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
