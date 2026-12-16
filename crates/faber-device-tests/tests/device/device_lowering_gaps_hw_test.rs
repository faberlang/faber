//! Device lowering gaps found by the gradus Metal training bench (need
//! a467d2c9). Each product package runs on the CPU oracle and on Metal and
//! prints the same lines (floats within the kernel tolerance, the policy for float
//! kernel results):
//!
//! - `kernel-copy-into-elementwise`: `out ⇇ a ⊙ b`, `out ⇇ w - g * lr` (a
//!   scalar parameter), `out ⇇ a` and a `size`-generic form;
//! - `kernel-generic-backward`: a size-generic `@ kernel` with `@ radix
//!   backward`, called with its companion from a concrete caller;
//! - `kernel-mixed-output-backward`: a backward companion whose gradients have
//!   two extents (1024 and 256 elements).
//!
//! The oracle run is not skipped: its lines must equal the pinned
//! stdout section of the package entry on every machine. The Metal run skips without a device.

use super::lane_copy_hw_test::run_on_metal as run_metal_session;
use radix::module::codegen::Target;
use radix::module::driver::Config;
use radix_mir_values::BufferHost;
use std::path::{Path, PathBuf};

fn package(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/product")
        .join(name)
}

fn run_on_cpu(input: &Path) -> Vec<String> {
    crate::package::clif_device::test_support::run_cpu_oracle(input, &[])
}

fn golden(package: &Path) -> Vec<String> {
    crate::package::test_support::stdout_section_lines(&package.join("src/main.fab"))
}

/// `|got - want| <= radix_kir::KERNEL_ATOL + radix_kir::KERNEL_RTOL |want|` for every printed number.
fn assert_within_kernel_tolerance(got: &[String], want: &[String], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: line count");
    for (index, (got, want)) in got.iter().zip(want).enumerate() {
        let got: f64 = got
            .parse()
            .unwrap_or_else(|_| panic!("{what}: line {index} {got}"));
        let want: f64 = want
            .parse()
            .unwrap_or_else(|_| panic!("{what}: line {index} {want}"));
        assert!(
            (got - want).abs() <= radix_kir::KERNEL_ATOL + radix_kir::KERNEL_RTOL * want.abs(),
            "{what}: line {index}: Metal {got} against oracle {want}"
        );
    }
}

fn check(name: &str, exact: bool) {
    let package = package(name);
    let golden = golden(&package);
    let cpu = run_on_cpu(&package);
    assert_eq!(cpu, golden, "{name}: oracle output");
    let Some((metal, _)) = run_metal_session(&package, &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    if exact {
        assert_eq!(metal, cpu, "{name}: Metal output");
    } else {
        assert_within_kernel_tolerance(&metal, &cpu, name);
    }
}

/// Hadamard, tensor-by-scalar and plain copy into a `mut` parameter.
#[test]
fn elementwise_copy_into_matches_the_oracle_on_metal() {
    check("kernel-copy-into-elementwise", true);
}

/// A generic kernel with a backward companion, instantiated by its caller.
#[test]
fn generic_kernel_with_backward_companion_matches_the_oracle_on_metal() {
    check("kernel-generic-backward", true);
}

/// A backward companion whose gradients have two extents.
#[test]
fn mixed_extent_backward_matches_the_oracle_on_metal() {
    check("kernel-mixed-output-backward", false);
}

/// Every kernel of the three packages lowers to a device image with nothing
/// omitted: the construction is where an under-filled output or an
/// unsupported statement fails, before any launch.
#[test]
fn every_kernel_of_the_packages_lowers_to_a_device_image() {
    use crate::package::device::{DeviceImageBackend, device_image_for_lowered};
    use crate::package::mir::faber_mir_seams;

    for name in [
        "kernel-copy-into-elementwise",
        "kernel-generic-backward",
        "kernel-mixed-output-backward",
    ] {
        let config = Config::default().with_target(Target::MirClif);
        let mut host = BufferHost::with_argumenta(Vec::new());
        radix::program::mir::with_interpreted_bound_package_mir(
            &config,
            &package(name),
            &mut host,
            &faber_mir_seams(),
            |lowered, _validated, _exit_code, _host| {
                let (image, omitted, _timing) =
                    device_image_for_lowered(lowered, DeviceImageBackend::Metal, None)?;
                assert!(omitted.is_empty(), "{name}: omitted kernels {omitted:?}");
                assert!(!image.kernels.is_empty(), "{name}: no device kernels");
                Ok(())
            },
        )
        .unwrap_or_else(|d| panic!("{name}: lowering failed: {d:?}"));
    }
}
