//! Products and row operations that sat inside larger kernel bodies run on the device once the
//! program splits them from the computation around them: the printed output of each case equals
//! its expected text within the kernel tolerance, on Metal. Skips without a Metal device.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use std::path::{Path, PathBuf};

fn corpus(case: &str) -> PathBuf {
    if case.starts_with("tests/fixtures/") {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/faber")
            .join(case)
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus")
            .join(case)
    }
}

fn metal_present() -> bool {
    faber_device_runtime::radix_device_metal::system_devices()
        .into_iter()
        .next()
        .is_some_and(|info| {
            faber_device_runtime::radix_device_metal::SystemMetalDriver::open(info.registry_id)
                .is_ok()
        })
}

/// Whether `got` is `want` within the kernel tolerance: the same words, each number equal to
/// within an absolute 1e-6 plus a relative 1e-4 (the corpus headers' device tolerance).
fn close(got: &[String], want: &[String]) -> bool {
    got.len() == want.len()
        && got.iter().zip(want).all(|(got, want)| {
            let (got, want): (Vec<_>, Vec<_>) = (
                got.split_whitespace().collect(),
                want.split_whitespace().collect(),
            );
            got.len() == want.len()
                && got
                    .iter()
                    .zip(&want)
                    .all(|(g, w)| match (g.parse::<f64>(), w.parse::<f64>()) {
                        (Ok(g), Ok(w)) => (g - w).abs() <= 1e-6 + 1e-4 * w.abs(),
                        _ => g == w,
                    })
        })
}

/// The case's printed output on the named device, or the failure text.
fn run(case: &str, device: &str, args: &[&str]) -> Result<Vec<String>, String> {
    let mut path = corpus(case);
    if !path.join("faber.toml").is_file() {
        path = path.join("main.fab");
    }
    let target = match device {
        "metal" => ClifTestTarget::Metal,
        "cpu" => ClifTestTarget::Cpu,
        other => panic!("unexpected device spelling {other}"),
    };
    run_package(request(&path, target, args)).into_stdout_or_err()
}

fn expected(case: &str) -> Vec<String> {
    let path = corpus(case);
    let source = ["src/main.fab", "main.fab"]
        .iter()
        .map(|name| path.join(name))
        .find(|candidate| candidate.is_file())
        .expect("the case has a main.fab");
    crate::package::test_support::stdout_section_lines(&source)
}

const CASES: &[(&str, &[&str])] = &[
    ("product/kernel-fused-mean-extents", &[]),
    ("product/kernel-mixed-output-backward", &[]),
    ("product/tensor-fragment/tiny-linear-device", &[]),
    ("product/tensor-fragment/tiny-linear-device-relu", &[]),
    ("product/tensor-fragment/tiny-linear-device-two-matmul", &[]),
    ("device/gt13-adjoint-numeric", &[]),
    ("device/device-function-range", &[]),
    ("device/air-lane-vjp", &[]),
    ("tests/fixtures/kir-split/rope-backward-ad", &["1"]),
    ("tests/fixtures/kir-split/embedding-backward-ad", &["1"]),
    ("tests/fixtures/kir-split/prefill-layer", &["1", "64", "0"]),
    ("tests/fixtures/kir-split/prefill-layer", &["1", "64", "1"]),
];

#[test]
fn split_cases_print_their_expected_text_on_metal() {
    if !metal_present() {
        eprintln!("no Metal device: skipped");
        return;
    }
    let mut failures = Vec::new();
    for (case, args) in CASES {
        match run(case, "metal", args) {
            Ok(got) if close(&got, &expected(case)) => eprintln!("OK {case}"),
            Ok(got) => failures.push(format!("{case}: printed {got:?}")),
            Err(error) => failures.push(format!("{case}: {}", &error[..error.len().min(600)])),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
