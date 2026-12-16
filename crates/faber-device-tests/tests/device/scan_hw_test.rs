//! Real scan execution on the CPU engine and on Metal with one and three
//! virtual partitions. The fixture includes every settled scan operator and a
//! sparse 521-element sum whose selected outputs cross two chunk boundaries.
//! Two regression fixtures follow: reverse scans whose chunks are split over
//! partitions, and grouped stages whose first launch would need 2^32 lanes.

use crate::package::clif_device::test_support::{
    ClifRuntimeReceipt, ClifTestTarget, request, run_cpu_oracle, run_package,
};
use crate::package::device::route_agreement_test::{assert_identity_opt_in, assert_route};
use crate::package::mir::MetalSpan;
use std::path::{Path, PathBuf};

const NONEMPTY_SCAN_CALLS: u64 = 13;

fn acceptance_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-scan-device")
}

fn empty_acceptance_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-scan-empty")
}

fn reverse_span_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-scan-reverse-span")
}

fn many_buckets_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-grouped-many-buckets")
}

fn run_reference_at(package: &Path) -> Vec<String> {
    run_cpu_oracle(package, &[])
}

fn run_metal_at(package: &Path, partitions: u32) -> (Vec<String>, ClifRuntimeReceipt) {
    run_metal_at_with_span(package, partitions, MetalSpan::Shared)
}

fn run_metal_at_with_span(
    package: &Path,
    partitions: u32,
    metal_span: MetalSpan,
) -> (Vec<String>, ClifRuntimeReceipt) {
    let target = if partitions == 1 {
        ClifTestTarget::Metal
    } else {
        match metal_span {
            MetalSpan::Unspanned => ClifTestTarget::Metal,
            MetalSpan::Shared => ClifTestTarget::MetalSpan,
            MetalSpan::PrivateCopies => ClifTestTarget::MetalPrivateCopies,
        }
    };
    let mut req = request(package, target, &[]);
    req.partitions = Some(partitions);
    let run = run_package(req);
    assert_eq!(
        run.exit_status, 0,
        "Metal/{partitions} scan failed: {}",
        run.stderr
    );
    let receipt = run
        .runtime_receipt
        .clone()
        .expect("Metal scan emitted runtime receipt");
    (run.stdout_lines, receipt)
}

/// Operators without a native blocked scan still refuse by name before anything runs.
fn assert_cpu_scan_refused(package: &Path, kernel: &str) {
    let mut req = request(package, ClifTestTarget::Cpu, &[]);
    req.cpu_workers = Some(9);
    let run = run_package(req);
    assert_ne!(
        run.exit_status, 0,
        "the CPU device refuses a scan kernel without a native executor"
    );
    assert!(
        run.stdout_lines.is_empty(),
        "nothing ran before the refusal"
    );
    let diagnostics = &run.pre_exec_diagnostics;
    assert_eq!(
        diagnostics.first().and_then(|d| d.diagnostic_id),
        Some(radix::module::diagnostics::DiagnosticId::EngineRefused002),
        "{diagnostics:?}"
    );
    assert!(
        diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id
                == Some(radix::module::diagnostics::DiagnosticId::EngineRefused002)
                && diagnostic
                    .args
                    .iter()
                    .any(|(name, value)| name == "kernel" && value == kernel)
        }),
        "{diagnostics:?}"
    );
}

fn assert_cpu_sum_scan_matches(package: &Path, expected: &[String], empty: bool) {
    let mut req = request(package, ClifTestTarget::Cpu, &[]);
    req.cpu_workers = Some(9);
    let run = run_package(req);
    assert_eq!(run.exit_status, 0, "native sum scan failed: {}", run.stderr);
    assert_eq!(run.stdout_lines, expected);
    let receipt = run
        .runtime_receipt
        .as_ref()
        .expect("CPU scan emitted runtime receipt");
    if empty {
        assert_eq!(
            receipt.gpu_launch_count, 0,
            "empty CPU scans launch no stages"
        );
    } else {
        assert!(receipt.cpu_native_evaluations > 0);
        assert_eq!(
            receipt.cpu_native_evaluations,
            receipt.cpu_evaluator_invocations
        );
    }
}

fn run_metal(partitions: u32) -> (Vec<String>, ClifRuntimeReceipt) {
    run_metal_at(&acceptance_package(), partitions)
}

fn assert_three_stage_launches(receipt: &ClifRuntimeReceipt, route: &str) {
    assert!(
        receipt.gpu_launch_count == NONEMPTY_SCAN_CALLS * 3,
        "{route}: each nonempty scan must use three launches and the empty scan none; observed {}",
        receipt.gpu_launch_count
    );
}

#[test]
fn scan_fixture_matches_reference_cpu_and_real_metal_spans() {
    let expected: Vec<String> = [
        "[1.0, 3.0, 6.0, 10.0, 11.0, 13.0, 16.0, 20.0]",
        "[1.0, 2.0, 6.0, 24.0, 24.0, 48.0, 144.0, 576.0]",
        "[-2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -3.0]",
        "[-2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0]",
        "[5, -4, -4, -4, -4, -8, -8, -8]",
        "[5, 5, 7, 7, 7, 7, 7, 7]",
        "[0, 0, 1, 1, 2, 2, 2, 3]",
        "[true, true, false, false, false, false, false, false]",
        "[false, false, true, true, true, true, true, true]",
        "[0.0, 1.0, 3.0, 6.0, 10.0, 11.0, 13.0, 16.0]",
        "[20.0, 19.0, 17.0, 14.0, 10.0, 9.0, 7.0, 4.0]",
        "[1.0, 2.0, 4.0, 6.0, 5.0, 8.0, 8.0, 12.0]",
        "3.0",
        "6.0",
        "10.0",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    assert_cpu_scan_refused(&acceptance_package(), "scan_product");

    let (metal_one, metal_one_receipt) = run_metal(1);
    assert_eq!(metal_one, expected, "one-partition Metal scan route");
    assert_three_stage_launches(&metal_one_receipt, "Metal/1");

    let (metal_three, metal_three_receipt) = run_metal(3);
    // Scans carry explicit asc/desc order: these are exact, not unordered reductions.
    assert_route(
        &metal_three,
        &expected,
        &vec![],
        "three-partition Metal ordered scans",
    );
    assert_identity_opt_in(&metal_three, &metal_one, "Metal/3 ordered scans");
    assert!(
        metal_three_receipt.gpu_launch_count > 0,
        "Metal/3 must submit physical work for nonempty scans"
    );
    let span = metal_three_receipt
        .span
        .as_ref()
        .expect("three-partition Metal must report span execution");
    assert_eq!(span.partitions, 3);
    assert_eq!(
        span.split_launches, NONEMPTY_SCAN_CALLS,
        "each nonempty scan must execute one logical split stage: {span:?}"
    );
    assert!(
        span.replicated_launches == NONEMPTY_SCAN_CALLS * 2,
        "each nonempty scan must execute two logical replicated stages: {span:?}"
    );
    assert_eq!(
        span.first_launches, 0,
        "scan stages must not fall back to first-partition-only execution: {span:?}"
    );
    assert_eq!(
        span.transfers, 0,
        "shared Metal scan has no transfers: {span:?}"
    );
    assert_eq!(
        span.moved_bytes, 0,
        "shared Metal scan moves no bytes: {span:?}"
    );

    let (private, private_receipt) =
        run_metal_at_with_span(&acceptance_package(), 3, MetalSpan::PrivateCopies);
    assert_route(
        &private,
        &expected,
        &vec![],
        "private-copy Metal ordered scans",
    );
    assert_identity_opt_in(&private, &metal_one, "private-copy Metal/3 ordered scans");
    let private_span = private_receipt
        .span
        .as_ref()
        .expect("private-copy Metal/3 must report span execution");
    assert_eq!(private_span.partitions, 3);
    assert_eq!(private_span.split_launches, span.split_launches);
    assert_eq!(private_span.replicated_launches, span.replicated_launches);
    assert_eq!(private_span.first_launches, span.first_launches);
    assert!(
        private_span.transfers > 0,
        "private-copy scan summaries must move between partitions: {private_span:?}"
    );
}

#[test]
fn empty_scan_returns_empty_tensor_without_device_launches() {
    let package = empty_acceptance_package();
    let reference = run_reference_at(&package);
    assert_eq!(reference, ["[]"], "empty scan reference result");

    assert_cpu_sum_scan_matches(&package, &reference, true);

    let (metal_one, metal_one_receipt) = run_metal_at(&package, 1);
    assert_eq!(metal_one, reference, "empty one-partition Metal scan route");
    assert_eq!(
        metal_one_receipt.gpu_launch_count, 0,
        "empty Metal/1 scan launches no stages"
    );

    let (metal_three, metal_three_receipt) = run_metal_at(&package, 3);
    assert_eq!(
        metal_three, reference,
        "empty three-partition Metal scan route"
    );
    assert_eq!(
        metal_three_receipt.gpu_launch_count, 0,
        "empty Metal/3 scan launches no stages"
    );
}

#[test]
fn reverse_scans_match_reference_at_every_metal_partition_count() {
    let package = reverse_span_package();
    let reference = run_reference_at(&package);
    // Per scan: total, [0], [499], [999]. A descending prefix starts with the
    // whole sum (999.0) and ends with the last element (0.0).
    assert_eq!(
        reference,
        [
            "499833.0", "0.0", "499.0", "999.0", "500166.0", "999.0", "501.0", "0.0", "499167.0",
            "999.0", "500.0", "0.0", "71881.0", "142.0", "72.0", "0.0",
        ],
        "reverse scan reference oracle"
    );
    assert_cpu_sum_scan_matches(&package, &reference, false);
    let mut one = Vec::new();
    for partitions in [1, 2, 3, 8] {
        let (metal, receipt) = run_metal_at(&package, partitions);
        assert_route(
            &metal,
            &reference,
            &vec![],
            &format!("Metal/{partitions} ordered reverse scans"),
        );
        if partitions == 1 {
            one.clone_from(&metal);
        }
        assert_identity_opt_in(&metal, &one, "ordered reverse scans N=1 identity");
        if partitions > 1 {
            let span = receipt.span.as_ref().expect("spanned run reports its span");
            assert_eq!(
                span.split_launches, 4,
                "Metal/{partitions}: every scan splits stage one"
            );
            assert_eq!(
                span.first_launches, 0,
                "Metal/{partitions}: no first-partition fallback"
            );

            let (private, private_receipt) =
                run_metal_at_with_span(&package, partitions, MetalSpan::PrivateCopies);
            assert_route(
                &private,
                &reference,
                &vec![],
                &format!("private-copy Metal/{partitions} ordered reverse scans"),
            );
            assert_identity_opt_in(&private, &one, "private ordered reverse scans N=1 identity");
            let private_span = private_receipt
                .span
                .as_ref()
                .expect("private-copy spanned run reports its span");
            assert_eq!(private_span.split_launches, span.split_launches);
            assert_eq!(private_span.replicated_launches, span.replicated_launches);
            assert_eq!(private_span.first_launches, span.first_launches);
            assert!(
                private_span.transfers > 0,
                "private-copy Metal/{partitions} reverse scans move summaries: {private_span:?}"
            );
        }
    }
}

#[test]
fn grouped_stages_past_two_to_the_thirty_two_lanes_keep_every_bucket() {
    // The 262144-element CPU grouped fold is slow, so use the hand-computed
    // values as the oracle and keep this regression focused on real Metal
    // executions. The extent still reduces 1024 candidate rows to 1023 rows
    // to stay below 2^32 lanes. Bucket b holds i % 5 for i = b + 16384 k,
    // k < 16.
    let expected = ["30.0", "33.0", "0.0", "4.0", "33.0"];
    let package = many_buckets_package();
    let expected_lines: Vec<String> = expected.iter().map(ToString::to_string).collect();
    let floats = vec![(0, vec![30.0]), (1, vec![33.0])];
    let mut one = Vec::new();
    for partitions in [1, 4] {
        let (metal, _) = run_metal_at(&package, partitions);
        assert_route(
            &metal,
            &expected_lines,
            &floats,
            &format!("Metal/{partitions} grouped stages past 2^32 lanes"),
        );
        if partitions == 1 {
            one.clone_from(&metal);
        }
        assert_identity_opt_in(&metal, &one, "grouped stages N=1 identity");

        if partitions > 1 {
            let (private, private_receipt) =
                run_metal_at_with_span(&package, partitions, MetalSpan::PrivateCopies);
            assert_route(
                &private,
                &expected_lines,
                &floats,
                &format!("private-copy Metal/{partitions} grouped stages past 2^32 lanes"),
            );
            assert_identity_opt_in(&private, &one, "private grouped stages N=1 identity");
            let span = private_receipt
                .span
                .as_ref()
                .expect("private-copy grouped run reports its span");
            assert!(
                span.transfers > 0,
                "private-copy grouped buckets move summaries: {span:?}"
            );
        }
    }
}

// Exercise reverse scans repeatedly alongside another real Metal workload. A
// wrong device result is always a test failure; repetition is only useful if
// every observation remains checked.
#[test]
#[ignore = "hardware stress; exercised in the dedicated Metal lane"]
fn reverse_span_scans_remain_correct_during_shared_gpu_contention() {
    const ITERATIONS: usize = 400;
    let reverse_package = reverse_span_package();
    let reverse_reference = run_reference_at(&reverse_package);
    let tuple_package = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device/c4-tuple-return");
    let tuple_expected = [
        "0.0", "3.0", "0.0", "3.0", "2.0", "2.0", "2.0", "4.0", "0.0", "4.0", "5.0",
    ];

    for iteration in 0..ITERATIONS {
        let (metal, receipt) = run_metal_at(&reverse_package, 8);
        assert_eq!(
            metal, reverse_reference,
            "Metal/8 reverse scans at stress iteration {iteration}; receipt: {receipt:?}"
        );

        if let Some((tuple_metal, tuple_stats)) =
            super::lane_copy_hw_test::run_on_metal(&tuple_package, &[])
        {
            assert_eq!(
                tuple_metal, tuple_expected,
                "tuple-return workload at stress iteration {iteration}; runtime: {tuple_stats:?}"
            );
        }
    }
}
