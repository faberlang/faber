//! What the CPU device does with a kernel it cannot launch, and with a library that has no kernel
//! to launch.
//!
//! An entry-less package is a library: a private kernel in it is no launch root, so the device has
//! nothing to admit. A public kernel the device program constructor cannot take is refused as
//! `E_DEVICE_UNSUPPORTED` with the constructor's reason, never as `E_DEVICE_NONE_ADMITTED`, which
//! is not a named refusal.

#![cfg(all(feature = "device-runtime", feature = "run", feature = "mir-clif"))]

use std::fs;
use std::process::{Command, Output, Stdio};

fn run_on_cpu(name: &str, source: &str) -> Output {
    let directory = tempfile::tempdir().expect("create directory");
    let path = directory.path().join(name);
    fs::write(
        &path,
        format!("+++ toml\nlocale = \"en\"\n\n+++ faber\n{source}"),
    )
    .expect("write");
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--target", "clif-jit", "--device", "cpu"])
        .arg(&path)
        .stdin(Stdio::null())
        .output()
        .expect("run faber")
}

fn has_diagnostic_identity(stderr: &str, identity: &str) -> bool {
    stderr.lines().any(|line| line.starts_with(identity))
}

#[test]
fn a_public_kernel_with_no_device_abi_is_an_unsupported_refusal() {
    let output = run_on_cpu(
        "scalar_kernel.fab",
        "@ kernel\n@ public\nfn narrowed(i32 n) → i16 {\n    return n ↦ i16 ⊥ 0\n}\n",
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "stderr={stderr:?}");
    assert!(
        has_diagnostic_identity(&stderr, "error[PKG001:E_DEVICE_UNSUPPORTED]"),
        "an unsupported-kernel refusal: stderr={stderr:?}"
    );
    assert!(
        !has_diagnostic_identity(&stderr, "error[PKG001:E_DEVICE_NONE_ADMITTED]"),
        "never no-kernel-admitted: stderr={stderr:?}"
    );
}

#[test]
fn a_library_of_private_kernels_has_no_kernel_for_the_device_to_admit() {
    let output = run_on_cpu(
        "private_kernels.fab",
        "@ kernel\nfn helper(tensor<f32, [4]> xs) → f32 {\n    return reduce via sum from xs at [i] thread f let s {\n        return s\n    }\n}\n",
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "a private kernel is no launch root: stderr={stderr:?}"
    );
    assert!(!stderr.contains("E_DEVICE"), "stderr={stderr:?}");
}
