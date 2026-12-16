//! Full-buffer Metal partition-sharing acceptance probes.

use crate::package::clif_device::test_support::{
    ClifRuntimeReceipt, ClifTestTarget, request, run_cpu_oracle, run_package,
};
use crate::package::device::route_agreement_test::{assert_identity_opt_in, assert_route};
use crate::package::mir::MetalSpan;
use std::path::{Path, PathBuf};

const PARTITION_COUNTS: [u32; 5] = [1, 2, 3, 8, 128];

fn acceptance_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-partition-shared-probes")
}

fn run_reference() -> Vec<String> {
    run_cpu_oracle(&acceptance_package(), &[])
}

fn run_metal(span: MetalSpan, partitions: u32) -> (Vec<String>, ClifRuntimeReceipt) {
    let target = match span {
        MetalSpan::Unspanned => ClifTestTarget::Metal,
        MetalSpan::Shared => ClifTestTarget::MetalSpan,
        MetalSpan::PrivateCopies => ClifTestTarget::MetalPrivateCopies,
    };
    let mut req = request(&acceptance_package(), target, &[]);
    req.partitions = Some(partitions);
    let run = run_package(req);
    assert_eq!(
        run.exit_status, 0,
        "Metal/{span:?}/{partitions} partition-sharing probes failed: {}",
        run.stderr
    );
    let receipt = run
        .runtime_receipt
        .clone()
        .expect("Metal run emitted runtime receipt");
    (run.stdout_lines, receipt)
}

fn assert_probe_values(output: &[String]) {
    let expected = [
        "0", "6135.0", "0", "32896.0", "32896.0", "7.0", "35.0", "25.0", "30.0", "25.0", "35.0",
        "35.0", "25.0", "85.0", "75.0", "80.0", "75.0", "85.0", "85.0", "75.0", "135.0", "125.0",
        "130.0", "125.0", "135.0", "135.0", "125.0",
    ];
    assert_eq!(output, expected, "nontrivial full-buffer probe oracle");
}

fn assert_matmul_uses_first_path(receipt: &ClifRuntimeReceipt, span: MetalSpan, partitions: u32) {
    if partitions == 1 {
        return;
    }
    let stats = receipt
        .span
        .as_ref()
        .unwrap_or_else(|| panic!("Metal/{span:?}/{partitions} omitted partition stats"));
    assert!(
        stats.first_launches > 0,
        "Metal/{span:?}/{partitions} matmul recipe did not use the First span: {stats:?}"
    );
    assert!(
        stats.split_launches >= 3,
        "Metal/{span:?}/{partitions} did not split the stencil, copy, and reduction stages: {stats:?}"
    );
    assert!(
        stats.replicated_launches > 0,
        "Metal/{span:?}/{partitions} did not exercise the single-lane/reduction Replicate path: {stats:?}"
    );
}

#[test]
fn full_buffer_probes_match_reference_plain_shared_and_private_metal() {
    let reference = run_reference();
    assert_probe_values(&reference);

    // An unspanned Metal runtime is only admitted at P=1. Shared and private
    // modes are compared at every requested partition count below.
    let (plain, _) = run_metal(MetalSpan::Unspanned, 1);
    let mut floats = vec![(3, vec![32896.0])];
    // Every matmul term is nonnegative, so the exact result is sum|x|.
    floats.extend((6..reference.len()).map(|line| (line, vec![reference[line].parse().unwrap()])));
    assert_route(&plain, &reference, &floats, "plain Metal/1");

    for partitions in PARTITION_COUNTS {
        for span in [MetalSpan::Shared, MetalSpan::PrivateCopies] {
            let (actual, receipt) = run_metal(span, partitions);
            let label = format!("Metal/{span:?}/{partitions}");
            assert_route(&actual, &reference, &floats, &label);
            assert_identity_opt_in(&actual, &plain, &label);
            assert_matmul_uses_first_path(&receipt, span, partitions);
        }
    }
}
