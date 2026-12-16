//! A host copy-into between device regions must reach resident storage before the next kernel.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use std::fs;
use std::path::Path;

const SOURCE: &str = include_str!("host_copy_into_device_residency.fab");
const EXPECTED: [&str; 4] = ["10.0", "20.0", "30.0", "40.0"];

fn package() -> tempfile::TempDir {
    let directory = tempfile::tempdir().expect("create repro package");
    let source = directory.path().join("src");
    fs::create_dir_all(&source).expect("create package source directory");
    fs::write(source.join("main.fab"), SOURCE).expect("write repro source");
    fs::write(
        directory.path().join("faber.toml"),
        r#"[package]
name = "host-copy-into-device-residency"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[locale]
locale = "en"
"#,
    )
    .expect("write package manifest");
    directory
}

fn run_cpu_device(input: &Path) -> (Vec<String>, u64, u64) {
    let run = run_package(request(input, ClifTestTarget::Cpu, &[]));
    assert!(
        run.receipt
            .as_deref()
            .is_some_and(|r| r.starts_with("device: selected backend `cpu`")),
        "{:?}",
        run.receipt
    );
    let receipt = run
        .runtime_receipt
        .clone()
        .expect("CPU device run emitted runtime receipt");
    let stdout = run
        .into_stdout_or_err()
        .unwrap_or_else(|error| panic!("CPU device run failed: {error}"));
    (stdout, receipt.uploads, receipt.downloads)
}

#[cfg(target_os = "macos")]
fn metal_device_present() -> bool {
    faber_device_runtime::radix_device_metal::system_devices()
        .into_iter()
        .next()
        .is_some_and(|info| {
            faber_device_runtime::radix_device_metal::SystemMetalDriver::open(info.registry_id)
                .is_ok()
        })
}

#[cfg(not(target_os = "macos"))]
fn metal_device_present() -> bool {
    false
}

fn run_metal_device(input: &Path) -> Option<Vec<String>> {
    if !metal_device_present() {
        return None;
    }
    let run = run_package(request(input, ClifTestTarget::Metal, &[]));
    assert!(
        run.receipt
            .as_deref()
            .is_some_and(|r| r.starts_with("device: selected backend `metal`")),
        "{:?}",
        run.receipt
    );
    let stdout = run
        .into_stdout_or_err()
        .unwrap_or_else(|error| panic!("Metal device run failed: {error}"));
    Some(stdout)
}

#[test]
fn host_copy_into_reaches_device_before_the_next_region() {
    let input = package();
    let (cpu, uploads, downloads) = run_cpu_device(input.path());
    assert_eq!(cpu, EXPECTED);
    assert!(
        uploads >= 3,
        "the host write must be uploaded before the second kernel: {uploads}"
    );
    assert!(
        downloads >= 2,
        "the first device write must be made host-current before copy-into: {downloads}"
    );
    if let Some(metal) = run_metal_device(input.path()) {
        assert_eq!(metal, EXPECTED);
    } else {
        eprintln!("no Metal device: skipped");
    }
}
