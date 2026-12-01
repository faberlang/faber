//! The product JIT/device route must preserve host copy-into before a later device launch.

#![cfg(all(feature = "device-runtime", feature = "run", feature = "mir-clif"))]

use std::fs;
use std::path::Path;
use std::process::{Command, Output, Stdio};

const SOURCE: &str = include_str!("../src/package/device/host_copy_into_device_residency.fab");
const EXPECTED: &str = "10.0\n20.0\n30.0\n40.0\n";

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

fn run(device: &str, package: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--device", device])
        .arg(package)
        .stdin(Stdio::null())
        .output()
        .expect("run faber")
}

fn assert_route_matches(device: &str, package: &Path, expected: &str) {
    let result = run(device, package);
    let stdout = String::from_utf8_lossy(&result.stdout);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        result.status.success(),
        "{device} route failed: stdout={stdout:?}, stderr={stderr:?}"
    );
    assert_eq!(
        stdout, expected,
        "{device} differs from --device interpreter"
    );
}

#[cfg(target_os = "macos")]
fn metal_device_present() -> bool {
    radix_device_metal::system_devices()
        .into_iter()
        .next()
        .is_some_and(|info| radix_device_metal::SystemMetalDriver::open(info.registry_id).is_ok())
}

#[cfg(not(target_os = "macos"))]
fn metal_device_present() -> bool {
    false
}

#[cfg(feature = "interpreter")]
#[test]
fn host_copy_into_matches_reference_on_product_device_routes() {
    let package = package();
    let reference = run("interpreter", package.path());
    let reference_stdout = String::from_utf8_lossy(&reference.stdout);
    let reference_stderr = String::from_utf8_lossy(&reference.stderr);
    assert!(
        reference.status.success(),
        "reference route failed: stdout={reference_stdout:?}, stderr={reference_stderr:?}"
    );
    assert_eq!(reference_stdout, EXPECTED);

    assert_route_matches("cpu", package.path(), &reference_stdout);
    if metal_device_present() {
        assert_route_matches("metal", package.path(), &reference_stdout);
    } else {
        eprintln!("no Metal device: skipped");
    }
}
