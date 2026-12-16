//! Metal execution of the composed and looped backward corpus cases: every
//! printed gradient of each in-source oracle must match on the device.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use faber_device_runtime::radix_device_metal::SystemMetalDriver;
use std::path::{Path, PathBuf};

/// Each corpus case and the exact stdout its oracle prints.
fn cases() -> Vec<(&'static str, &'static [&'static str])> {
    vec![
        (
            "companion-scalar-mean-vjp",
            &["PASS: literal-scaled scalar-mean VJP"],
        ),
        (
            "companion-repeated-reduction-vjp",
            &[
                "PASS: repeated unequal-extent reduction VJP",
                "PASS: shared-input repeated reduction VJP",
            ],
        ),
        (
            "companion-rms-mlp-vjp",
            &["PASS: RMS-norm plus projection VJP"],
        ),
        (
            "training-looped-shared-weight",
            &[
                "2.75",
                "21.375",
                "3.25",
                "-23.375",
                "PASS: looped shared-weight unequal-shape gradients",
            ],
        ),
    ]
}

#[test]
fn composed_backward_oracles_on_metal() {
    let present = faber_device_runtime::radix_device_metal::system_devices()
        .into_iter()
        .next()
        .is_some_and(|info| SystemMetalDriver::open(info.registry_id).is_ok());
    if !present {
        eprintln!("no Metal device: skipped");
        return;
    }

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device");
    for no_fuse in [false, true] {
        for (case, expected) in cases() {
            let package: PathBuf = root.join(case);
            let mut req = request(&package, ClifTestTarget::Metal, &[]);
            req.no_fuse = no_fuse;
            let run = run_package(req);
            assert!(
                run.receipt
                    .as_deref()
                    .is_some_and(|r| r.starts_with("device: selected backend `metal`")),
                "{case}: {:?}",
                run.receipt
            );
            let receipt = run
                .runtime_receipt
                .clone()
                .expect("Metal run emitted runtime receipt");
            let stdout = run
                .into_stdout_or_err()
                .unwrap_or_else(|err| panic!("{case} must execute on Metal: {err}"));
            assert!(
                receipt
                    .launch_log_entries
                    .iter()
                    .any(|entry| entry.contains("_backward")),
                "{case} must launch its generated companion: {:?}",
                receipt.launch_log_entries
            );
            assert_eq!(stdout, *expected, "{case} oracle on Metal");
        }
    }
}
