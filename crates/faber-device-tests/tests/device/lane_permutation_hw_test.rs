//! Permuted lane stores retain correct values when partitioning cannot use a contiguous slice.

use crate::package::clif_device::test_support::{
    ClifRuntimeReceipt, ClifTestTarget, request, run_cpu_oracle, run_package,
};
use std::path::{Path, PathBuf};

fn package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/lane-permutation-store")
}

fn run_reference() -> Vec<String> {
    run_cpu_oracle(&package(), &[])
}

fn assert_permuted_store_fallback(receipt: &ClifRuntimeReceipt) {
    let span = receipt
        .span
        .as_ref()
        .expect("spanned run reports span counters");
    assert_eq!(
        span.entries.len(),
        4,
        "the corpus invokes four permuted-store kernels: {span:?}"
    );
    assert!(
        span.entries.iter().all(|(first_launches, fallback)| {
            *first_launches > 0 && fallback.as_deref() == Some("WritesNotLaneLocal")
        }),
        "every permuted store must take the WritesNotLaneLocal first-partition fallback: {span:?}"
    );
    assert_eq!(
        receipt.span_avoidable.len(),
        4,
        "receipt must include all four permuted-store fallbacks: {:?}",
        receipt.span_avoidable
    );
    assert!(
        receipt
            .span_avoidable
            .iter()
            .all(|(kind, avoidable, detail)| {
                kind == "first-broadcast"
                    && avoidable == "first-fallback"
                    && detail.as_deref() == Some("writes-not-lane-local")
            }),
        "receipt must name the WritesNotLaneLocal fallback: {:?}",
        receipt.span_avoidable
    );
}

fn run_cpu(partitions: u32) -> Vec<String> {
    let mut req = request(&package(), ClifTestTarget::Cpu, &[]);
    req.cpu_workers = Some(8);
    req.partitions = Some(partitions);
    let run = run_package(req);
    assert!(
        run.receipt
            .as_deref()
            .is_some_and(|r| r.starts_with("device: selected backend `cpu`")),
        "{:?}",
        run.receipt
    );
    run.into_stdout_or_err()
        .unwrap_or_else(|err| panic!("CPU/{partitions} session failed: {err}"))
}

fn run_metal(partitions: u32) -> Option<(Vec<String>, ClifRuntimeReceipt)> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = partitions;
        return None;
    }
    #[cfg(target_os = "macos")]
    {
        let Some(info) = faber_device_runtime::radix_device_metal::system_devices()
            .into_iter()
            .next()
        else {
            return None;
        };
        faber_device_runtime::radix_device_metal::SystemMetalDriver::open(info.registry_id).ok()?;
        let mut req = request(&package(), ClifTestTarget::MetalSpan, &[]);
        req.partitions = Some(partitions);
        let run = run_package(req);
        assert!(
            run.receipt
                .as_deref()
                .is_some_and(|r| r.starts_with("device: selected backend `metal`")),
            "{:?}",
            run.receipt
        );
        let receipt = run
            .runtime_receipt
            .clone()
            .expect("Metal run emitted runtime receipt");
        let stdout = run
            .into_stdout_or_err()
            .unwrap_or_else(|err| panic!("Metal/{partitions} session failed: {err}"));
        Some((stdout, receipt))
    }
}

#[test]
fn square_and_rectangular_permutations_match_reference_on_cpu_partitions() {
    let expected = run_reference();
    assert_eq!(expected.len(), 4);
    let two_partitions = run_cpu(2);
    assert_eq!(
        two_partitions, expected,
        "two partitions include the one-size-name square case"
    );
    let four_partitions = run_cpu(4);
    assert_eq!(
        four_partitions, expected,
        "four uneven partitions include the 3×5 tail case"
    );
}

#[test]
fn square_permutation_matches_reference_on_two_spanned_metal_partitions() {
    let Some((actual, receipt)) = run_metal(2) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_permuted_store_fallback(&receipt);
    assert_eq!(actual, run_reference());
}
