//! What the CPU device does with a kernel it cannot launch, and with a library that has no kernel
//! to launch; and what Metal's requirement rows do to a kernel they refuse at admission.
//!
//! An entry-less package is a library: a private kernel in it is no launch root, so the device has
//! nothing to admit. A public kernel the device program constructor cannot take is refused as
//! `E_DEVICE_UNSUPPORTED` with the constructor's reason, never as `E_DEVICE_NONE_ADMITTED`, which
//! is not a named refusal. A kernel a device's declared capability refuses — Metal has no native
//! `f64` lane, the CPU device has no `i16` lane kernel — exits with the unavailable status
//! whichever stage refuses it, admission or KIR launch, so a harness counts both as refusals.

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

/// `FABER_REQUIRE_METAL` makes a missing Metal device a failure instead of a
/// skip, as the Metal hardware tests do.
#[cfg(target_os = "macos")]
fn metal_required() -> bool {
    std::env::var_os("FABER_REQUIRE_METAL").is_some()
}

/// Metal's per-target requirement row refuses an `f64` kernel before anything
/// launches, so the device image is empty: the admission refusal carries the
/// same `E_DEVICE_UNSUPPORTED` identity and the same unavailable exit status
/// (69) as the KIR launch refusal of the same declared capability, and names
/// the refused width. Skips without a Metal device; fails when
/// `FABER_REQUIRE_METAL` is set.
#[cfg(target_os = "macos")]
#[test]
fn a_kernel_metal_refuses_at_admission_exits_unavailable() {
    let output = run_on_metal(
        "f64_kernel.fab",
        "@ kernel\n@ public { }\nfn precision(tensor<f64, [2]> x) → tensor<f64, [2]> {\n    return x ⊙ x\n}\n\nmain {\n    let list<f64> data ← [1.0, 2.0]\n    let tensor<f64, [2]> t ← data ↦ tensor<f64, [2]>\n    print precision(t)\n}\n",
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    if has_diagnostic_identity(&stderr, "error[PKG001:E_DEVICE_UNAVAILABLE]") {
        assert!(
            !metal_required(),
            "FABER_REQUIRE_METAL is set but no Metal device admitted the run:\n{stderr}"
        );
        eprintln!("no Metal device: skipped");
        return;
    }
    assert!(
        has_diagnostic_identity(&stderr, "error[PKG001:E_DEVICE_UNSUPPORTED]"),
        "the admission refusal keeps the unsupported-kernel identity: stderr={stderr:?}"
    );
    assert!(
        !has_diagnostic_identity(&stderr, "error[PKG001:E_DEVICE_NONE_ADMITTED]"),
        "never no-kernel-admitted for a named width refusal: stderr={stderr:?}"
    );
    assert!(
        stderr.contains("kernel_target_requirements_not_met") && stderr.contains("f64"),
        "names the requirement refusal and the width: stderr={stderr:?}"
    );
    assert!(
        output.status.code() == Some(69),
        "the unavailable status, like the KIR refusal: got {:?} stderr={stderr:?}",
        output.status.code()
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.is_empty(), "nothing ran: stdout={stdout:?}");
}

/// Metal runs through the default engine (the corpus `--device metal` route):
/// the explicit `--target clif-jit` route does not admit a GPU device yet.
#[cfg(target_os = "macos")]
fn run_on_metal(name: &str, source: &str) -> Output {
    let directory = tempfile::tempdir().expect("create directory");
    let path = directory.path().join(name);
    fs::write(
        &path,
        format!("+++ toml\nlocale = \"en\"\n\n+++ faber\n{source}"),
    )
    .expect("write");
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--device", "metal"])
        .arg(&path)
        .stdin(Stdio::null())
        .output()
        .expect("run faber")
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
    assert_eq!(
        output.status.code(),
        Some(69),
        "the same unavailable status the Metal and KIR refusals exit with: stderr={stderr:?}"
    );
}

#[test]
fn a_library_of_private_kernels_has_no_kernel_for_the_device_to_admit() {
    let output = run_on_cpu(
        "private_kernels.fab",
        "@ kernel\nfn helper(tensor<f32, [4]> xs) → f32 {\n    return reduce via sum from xs at [i] thread lane let s {\n        return s\n    }\n}\n",
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "a private kernel is no launch root: stderr={stderr:?}"
    );
    assert!(!stderr.contains("E_DEVICE"), "stderr={stderr:?}");
}
