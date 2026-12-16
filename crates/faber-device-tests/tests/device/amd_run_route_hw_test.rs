//! The production `faber run --device amd` route against the reference runner, on an AMD GPU.
//!
//! These tests need a machine with ROCm and a gfx942 (MI300-class) device, so they are
//! `#[ignore]`d: they fail, never skip, when no device opens. Run them on a Linux ROCm box:
//!
//! ```text
//! export PATH=/opt/rocm/llvm/bin:$PATH      # clang with the AMDGPU target, and ld.lld
//! export ROCM_PATH=/opt/rocm                # device libraries: $ROCM_PATH/amdgcn/bitcode
//! cargo test -p faber --lib amd_run_route_hw_test -- --ignored --test-threads=1
//! ```
//!
//! Exact kernels (copies, integer reductions, a scalar-parameter kernel) must print what the
//! reference prints. The flood stencil calls `sin` and `cos`, which print from the
//! `radix-kir-math` expansions (no ROCm device library) and are compared within the kernel-math
//! tolerance of the CUDA proof: transcendentals need not reproduce the reference's bits.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use crate::package::mir::system_device_registry;
use faber_device_runtime::radix_device_core::partition::MemoryBudget;
use faber_device_runtime::radix_device_core::registry::DeviceSelection;
use faber_device_runtime::radix_device_core::session::DeviceSession;
use std::path::{Path, PathBuf};

fn acceptance_package(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join(name)
}

/// Assert that an AMD device opens through the production registry.
fn require_amd() {
    let mut registry = system_device_registry();
    DeviceSession::open(
        &mut registry,
        DeviceSelection::from_spelling("amd").expect("amd selection"),
        MemoryBudget::new(1 << 30),
    )
    .unwrap_or_else(|error| {
        panic!("this test needs an AMD GPU with ROCm; no AMD device opened: {error}")
    });
}

/// `Ok(stdout)` or the rendered diagnostics of a failed run.
fn run_on(device: &str, package: &str, args: &[&str]) -> Result<Vec<String>, String> {
    let target = match device {
        "amd" => ClifTestTarget::Amd,
        "cpu" => ClifTestTarget::Cpu,
        other => panic!("unexpected device spelling {other}"),
    };
    run_package(request(&acceptance_package(package), target, args)).into_stdout_or_err()
}

fn assert_matches_reference(package: &str, args: &[&str]) {
    let amd =
        run_on("amd", package, args).unwrap_or_else(|e| panic!("{package} {args:?} on amd: {e}"));
    let reference = run_on("cpu", package, args)
        .unwrap_or_else(|e| panic!("{package} {args:?} on cpu reference: {e}"));
    assert_eq!(amd, reference, "{package} {args:?}");
}

#[test]
#[ignore = "needs ROCm and a gfx942 AMD GPU"]
fn amd_exact_kernels_match_the_reference() {
    require_amd();
    // A scalar parameter beside a mutated tensor; a lane copy with extent scalars; whole-grid
    // integer reductions, from one partial to many.
    for (package, args) in [
        ("c4-single-lane", &[][..]),
        ("c4-lane-copy", &["4", "6"][..]),
        ("c4-lane-copy", &["37", "53"][..]),
        ("c4-reduce-int", &["1000"][..]),
        ("c4-reduce-int", &["3"][..]),
        ("c4-grid-reduce", &["600", "500"][..]),
        ("c4-grid-reduce", &["3", "5"][..]),
        ("c4-grid-reduce", &["1", "1"][..]),
    ] {
        assert_matches_reference(package, args);
    }
    let amd = run_on("amd", "c4-single-lane", &[]).expect("c4-single-lane on amd");
    assert_eq!(
        amd,
        ["14.5", "18.0", "21.5", "4.0", "7.5", "9.5", "17.5", "28.0"]
    );
}

#[test]
#[ignore = "needs ROCm and a gfx942 AMD GPU"]
fn amd_unproven_index_driven_by_a_scalar_parameter_faults() {
    require_amd();
    // A read one column past the row, and a negative column, fault at the lowest lane.
    for (shift, lane) in [("1", "(lane 4)"), ("-1", "(lane 0)")] {
        let args = ["7", "5", shift, "0"];
        let text = run_on("amd", "c4-index-fault", &args).expect_err("the device checks the index");
        assert!(text.contains("E_DEVICE_KERNEL_FAULT"), "{text}");
        assert!(
            text.contains(lane),
            "shift {shift} faults at {lane}: {text}"
        );
    }
}

/// The A2 stencil judges its own values against an independent binary64
/// reference within a derived error budget, and prints how many are outside it
/// (`corpus/device/a2-flood-stencil/src/main.fab`): the same two lines on
/// every device, in both modes.
#[test]
#[ignore = "needs ROCm and a gfx942 AMD GPU"]
fn amd_a2_flood_stencil_meets_its_error_budget() {
    require_amd();
    for args in [&[][..], &["loop"][..]] {
        let amd = run_on("amd", "a2-flood-stencil", args)
            .unwrap_or_else(|e| panic!("a2-flood-stencil {args:?} on amd: {e}"));
        assert_eq!(
            amd,
            [
                "a2-flood-stencil depth_outside_budget 0",
                "a2-flood-stencil clock_outside_budget 0",
            ],
            "a2-flood-stencil {args:?} on amd"
        );
    }
}

/// The lane-math package (`exp`, `sin`, `cos`) against the reference: the kernels print from the
/// `radix-kir-math` expansions and link no ROCm device library, and the default numeric tier holds
/// to the `radix-kir` kernel tolerance.
#[test]
#[ignore = "needs ROCm and a gfx942 AMD GPU"]
fn amd_lane_math_prints_from_the_expansions_and_matches_the_reference_within_the_default_tier() {
    require_amd();
    let amd = run_on("amd", "a1-rungs", &[]).expect("a1-rungs on amd");
    let reference = run_on("cpu", "a1-rungs", &[]).expect("a1-rungs on cpu reference");
    assert_eq!(amd.len(), reference.len(), "output shape");
    for (index, (got, want)) in amd.iter().zip(&reference).enumerate() {
        match (got.parse::<f64>(), want.parse::<f64>()) {
            (Ok(got), Ok(want)) => assert!(
                (got - want).abs() <= radix_kir::KERNEL_ATOL + radix_kir::KERNEL_RTOL * want.abs(),
                "a1-rungs line {index}: AMD {got}, reference {want}"
            ),
            _ => assert_eq!(got, want, "a1-rungs line {index}"),
        }
    }
}
