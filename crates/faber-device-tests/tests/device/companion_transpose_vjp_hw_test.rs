//! Metal execution of the non-square companion VJP oracle.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use faber_device_runtime::radix_device_metal::SystemMetalDriver;
use std::path::Path;

fn stage_count(launch_entries: &[String], entry: &str) -> usize {
    let prefix = format!("{entry}__");
    launch_entries
        .iter()
        .filter(|name| name.as_str() == entry || name.starts_with(&prefix))
        .count()
}

#[test]
fn companion_transpose_vjp_oracle_on_metal() {
    let present = faber_device_runtime::radix_device_metal::system_devices()
        .into_iter()
        .next()
        .is_some_and(|info| SystemMetalDriver::open(info.registry_id).is_ok());
    if !present {
        eprintln!("no Metal device: skipped");
        return;
    }

    let package =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/companion-transpose-vjp");
    for no_fuse in [false, true] {
        let mut req = request(&package, ClifTestTarget::Metal, &[]);
        req.no_fuse = no_fuse;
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
            .unwrap_or_else(|err| panic!("Metal must execute the companion VJP oracle: {err}"));
        let entries = &receipt.launch_log_entries;
        assert_eq!(
            stage_count(entries, "transpose_product"),
            1,
            "transpose-product should use one physical stage: {entries:?}"
        );
        for (entry, expected_stages) in [
            ("returned_transpose_product", 2),
            ("shared_transpose_product", 3),
        ] {
            assert_eq!(
                stage_count(entries, entry),
                expected_stages,
                "{entry} must materialize its transpose in {expected_stages} physical stages: {entries:?}"
            );
        }
        assert_eq!(
            stdout,
            [
                "PASS: non-square matmul VJP",
                "PASS: computed-source matmul VJP",
                "PASS: shared transpose VJP"
            ]
        );
    }
}

#[test]
fn companion_transpose_stage_counts_on_metal() {
    let present = faber_device_runtime::radix_device_metal::system_devices()
        .into_iter()
        .next()
        .is_some_and(|info| SystemMetalDriver::open(info.registry_id).is_ok());
    if !present {
        eprintln!("no Metal device: skipped");
        return;
    }

    let package = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device/companion-transpose-stages");
    for no_fuse in [false, true] {
        let mut req = request(&package, ClifTestTarget::Metal, &[]);
        req.no_fuse = no_fuse;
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
            .unwrap_or_else(|err| panic!("Metal must execute the transpose stage oracle: {err}"));
        let entries = &receipt.launch_log_entries;
        assert_eq!(
            stage_count(entries, "transpose_product"),
            1,
            "a folded transpose stays in one physical stage: {entries:?}"
        );
        let folded = stage_count(entries, "folded_transpose_consumer");
        assert_eq!(
            folded, 2,
            "a folded transpose and its elementwise consumer use two physical stages: {entries:?}"
        );
        let shared = stage_count(entries, "shared_transpose_pair");
        assert_eq!(
            shared, 3,
            "a materialized transpose adds a third physical stage: {entries:?}"
        );
        assert!(
            shared > folded,
            "the shared stage count must exceed the folded counterexample: {entries:?}"
        );
        assert_eq!(stdout, ["PASS: transpose stage evidence"]);
    }
}
