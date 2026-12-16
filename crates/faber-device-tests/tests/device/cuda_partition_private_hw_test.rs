//! CUDA spanning: every `cluster-measure` case through
//! the spanned image on private copies of the one lowest-ordinal GPU, against
//! the one-partition run and the reference runner by route agreement.
//! Byte identity is a separate opt-in (FABER_SPAN_BYTE_IDENTITY).
//!
//! The one-device private-copies runtime is Rust API only
//! (`faber_device_runtime::radix_device_cuda::system_private_copies_runtime`): it is a test topology
//! with no CLI spelling (decision 7). Skips without a CUDA device;
//! `FABER_REQUIRE_CUDA` turns the skip into a failure, so a missing device
//! cannot pass for a run.
//!
//! U5 (peer transport): the one-device topology moves bytes by same-device
//! copies ordered by events (the peer-access case is the same context here,
//! so the cross-device `cuMemcpyPeerAsync` path is not reachable on one GPU).
//! The same cases also run with every pair forced host-staged, the fallback
//! transport, and both audits name the class per pair.

use crate::package::clif_device::test_support::{
    ClifRuntimeReceipt, ClifTestTarget, request, run_cpu_oracle, run_package,
};
use crate::package::device::route_agreement_test::{
    assert_identity_opt_in, assert_route, case_float_lines,
};
use std::path::{Path, PathBuf};

/// The seven multi-partition CUDA spanning verification cases.
const CASES: [(&str, &str, &[&str]); 7] = [
    ("a2-stencil", "a2-flood-stencil", &[]),
    ("a2-stencil-loop", "a2-flood-stencil", &["loop"]),
    ("rank1-copy-262144", "c4-rank1-lane", &["262144"]),
    ("grid-reduce-600x500", "c4-grid-reduce", &["600", "500"]),
    ("grouped-reduce", "c4-grouped-reduce", &[]),
    ("scan-device", "c4-scan-device", &[]),
    ("scan-reverse-span", "c4-scan-reverse-span", &[]),
];

fn acceptance_package(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join(name)
}

fn cuda_private_copies_available(host_staged: bool) -> bool {
    if !faber_device_runtime::radix_device_cuda::driver_library_present() {
        assert!(
            std::env::var_os("FABER_REQUIRE_CUDA").is_none(),
            "FABER_REQUIRE_CUDA is set but no CUDA driver library is present"
        );
        eprintln!("no CUDA driver: skipped");
        return false;
    }
    let opened = if host_staged {
        faber_device_runtime::radix_device_cuda::system_private_copies_host_staged_runtime()
    } else {
        faber_device_runtime::radix_device_cuda::system_private_copies_runtime()
    };
    match opened {
        Ok(_) => true,
        Err(error) => {
            assert!(
                std::env::var_os("FABER_REQUIRE_CUDA").is_none(),
                "FABER_REQUIRE_CUDA is set but the private-copies runtime did not open: {error:?}"
            );
            eprintln!("no CUDA device: skipped");
            false
        }
    }
}

fn run_reference(package: &str, args: &[&str]) -> Vec<String> {
    if package == "c4-scan-device" {
        return [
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
    }
    run_cpu_oracle(&acceptance_package(package), args)
}

fn run_cuda(
    target: ClifTestTarget,
    partitions: u32,
    package: &str,
    args: &[&str],
) -> (Vec<String>, String, ClifRuntimeReceipt) {
    let mut req = request(&acceptance_package(package), target, args);
    req.partitions = Some(partitions);
    let run = run_package(req);
    assert_eq!(
        run.exit_status, 0,
        "{package} {args:?} on {partitions} partition(s): {}",
        run.stderr
    );
    let receipt_line = run.receipt.unwrap_or_default();
    let runtime_receipt = run
        .runtime_receipt
        .expect("CUDA run emitted runtime receipt");
    (run.stdout_lines, receipt_line, runtime_receipt)
}

fn digest(lines: &[String]) -> String {
    handroll::sha256_hex(lines.join("\n"))
}

/// A one-partition run takes the plain image and an N=2 run on private copies
/// takes the spanned image; the two agree by route, and the N=2 run
/// really splits launches across the two partitions. The transport is the
/// same-device peer path: every pair is named `same-device`, the bytes the
/// gathers move are peer bytes, and the runtime inserts no host wait.
#[test]
fn cluster_measure_cases_match_across_one_and_two_private_partitions() {
    cluster_measure_cases(false);
}

/// The same cases with every pair forced host-staged (the fallback for GPUs
/// with no peer link): route agreement, every pair named `host-staged`, no
/// peer byte, and the host waits on the children before it reads.
#[test]
fn cluster_measure_cases_match_when_every_pair_is_host_staged() {
    cluster_measure_cases(true);
}

fn cluster_measure_cases(host_staged: bool) {
    if !cuda_private_copies_available(host_staged) {
        return;
    }
    let mut report = Vec::new();
    for (id, package, args) in CASES {
        let reference = run_reference(package, args);
        assert!(!reference.is_empty(), "{id}: the reference printed nothing");
        let (one, one_receipt, _) = run_cuda(ClifTestTarget::Cuda, 1, package, args);
        assert!(
            !one_receipt.contains("partitions"),
            "{id}: N=1 is the plain device: {one_receipt}"
        );
        let (two, two_receipt, two_stats) = run_cuda(
            ClifTestTarget::CudaPrivateCopies { host_staged },
            2,
            package,
            args,
        );
        assert!(
            two_receipt.contains("2 partitions"),
            "{id}: N=2 admits two partitions: {two_receipt}"
        );
        let floats = case_float_lines(package);
        assert_route(&one, &reference, &floats, &format!("{id}/N=1 reference"));
        assert_route(&two, &reference, &floats, &format!("{id}/N=2 reference"));
        assert_route(&two, &one, &floats, &format!("{id}/N=2 vs N=1"));
        assert_identity_opt_in(&two, &one, id);
        let stats = two_stats
            .span
            .as_ref()
            .unwrap_or_else(|| panic!("{id}: N=2 reported no span stats"));
        assert!(
            stats.split_launches > 0,
            "{id}: no launch split across the partitions: {stats:?}"
        );
        assert_eq!(
            stats.peer_bytes + stats.host_staged_bytes,
            stats.moved_bytes,
            "{id}: every moved byte is peer or host-staged: {stats:?}"
        );
        let expected_class = if host_staged {
            "host-staged"
        } else {
            "same-device"
        };
        assert_eq!(stats.link_count, 2, "{id}: both directed pairs: {stats:?}");
        assert!(
            stats
                .link_classes
                .iter()
                .all(|class| class.as_str() == expected_class),
            "{id}: every pair is {expected_class}: {stats:?}"
        );
        let host_waits = stats.host_wait_all_count;
        if host_staged {
            assert_eq!(stats.peer_bytes, 0, "{id}: {stats:?}");
            assert!(
                host_waits > 0,
                "{id}: host-staged waits on the host: {stats:?}"
            );
        } else {
            assert_eq!(host_waits, 0, "{id}: no host wait inserted: {stats:?}");
            assert!(
                stats.peer_copies > 0,
                "{id}: the gathers were peer copies: {stats:?}"
            );
        }
        report.push(format!(
            "{id} n1={} n2={} reference={} n2_equals_n1={} n1_equals_reference={} \
             split_launches={} peer_bytes={} host_staged_bytes={} host_waits={host_waits}",
            digest(&one),
            digest(&two),
            digest(&reference),
            two == one,
            one == reference,
            stats.split_launches,
            stats.peer_bytes,
            stats.host_staged_bytes,
        ));
    }
    for line in report {
        eprintln!("span-u5 host_staged={host_staged}: {line}");
    }
}
