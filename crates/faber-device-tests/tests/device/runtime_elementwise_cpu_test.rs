//! The whole-tensor elementwise kernel over a run-time extent on the CPU
//! device session: `corpus/device/a1-copy-into-runtime` reads the size in
//! `main` and calls `o ⇇ a + b` at that size. The KIR tensor lane declares one
//! extent parameter per axis and launches over the result's extents; the
//! printed output must match the acceptance oracle.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use std::path::{Path, PathBuf};

fn package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/a1-copy-into-runtime")
}

#[test]
fn a_runtime_extent_elementwise_kernel_runs_on_the_cpu_device() {
    let run = run_package(request(&package(), ClifTestTarget::Cpu, &["6"]));
    assert!(
        run.receipt
            .as_deref()
            .is_some_and(|r| r.starts_with("device: selected backend `cpu`")),
        "the run carries its device receipt: {:?}",
        run.receipt
    );
    let stdout = run
        .into_stdout_or_err()
        .unwrap_or_else(|err| panic!("the cpu device session must not fail: {err}"));
    assert_eq!(
        stdout,
        ["0.1875", "0.5625", "0.9375", "1.3125", "1.6875", "2.0625"]
    );
}

#[test]
fn a_runtime_trailing_suffix_bias_matches_an_oracle_at_sizes_read_in_main() {
    for (b, d) in [(2_usize, 3_usize), (3, 5)] {
        let b_str = b.to_string();
        let d_str = d.to_string();
        let run = run_package(request(
            &bias_package(),
            ClifTestTarget::Cpu,
            &[&b_str, &d_str],
        ));
        assert!(
            run.receipt
                .as_deref()
                .is_some_and(|r| r.starts_with("device: selected backend `cpu`")),
            "the run carries its device receipt: {:?}",
            run.receipt
        );
        let stdout = run
            .into_stdout_or_err()
            .unwrap_or_else(|err| panic!("the cpu device session must not fail: {err}"));

        let expected: Vec<f64> = (0..b)
            .flat_map(|i| {
                (0..d).map(move |j| {
                    (((i * 7 + j * 3) % 11) as f64) * 0.25 - 0.125
                        + (((j * 5 + 1) % 7) as f64) * 0.125
                        + 0.0625
                })
            })
            .collect();
        let actual: Vec<f64> = stdout
            .iter()
            .map(|line| line.parse().expect("numeric output"))
            .collect();
        assert_eq!(actual, expected, "run-time shape [{b}, {d}]");
    }
}

fn bias_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/a1-bias-runtime")
}
