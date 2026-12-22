//! The production `faber run --device cuda` route against the reference
//! runner, on kernels that take scalar parameters and carry a fault record.
//!
//! A CUDA scalar parameter is a count-one device pointer; the lane body reads
//! the parameter from its local slot. When the entry did not copy the pointer's
//! value into that slot, LLVM folded the uninitialized read to `undef`:
//! `c4-single-lane` printed NaN, and `c4-index-fault` read `other` at an
//! arbitrary column and never faulted. The fault holder of the record's
//! compare-exchange started uninitialized the same way. The unit tests of the
//! emitter and the transport did not see it, because neither runs the emitted
//! module with a scalar argument on a device.
//!
//! The device-corpus acceptance packages run here too: `a1-rungs`' verdict
//! lines, `c4-naming`, `c4-vector-gather-fault` (in range and faulting at the
//! lowest lane), `a2-flood-rungs`, the `a1-matmul-runtime-return` and
//! `a1-matmul-runtime-gemv-return` shapes, `k-for-range` and `c4-rank1-lane`,
//! each on CUDA against the reference runner, and so do the `thread lane`
//! rows `c4-lane-copy` and `c4-lane-inner-loop` (each also against its case's
//! `+++ text stdout`) and `c4-lane-extrema`, and the `thread group` row
//! `c4-group-softmax`. Verdict, integer and fault cases
//! compare exactly; float outputs compare line by line within the `radix-kir`
//! kernel tolerance. The reduced-grid a2-flood oracle (`oracle.sh 8 20 1.5 0.5
//! --device cuda`) runs the real package on synthetic 8 x 8 inputs and judges
//! the depth field against the independent f64 port within the pre-registered
//! 0.01 m bound; the legacy reference runner is not a route for that package.
//! The size-generic backward-companion product case
//! (`corpus/product/kernel-generic-backward`) also runs here on CUDA against
//! the case's pinned stdout
//! (`generic_backward_companion_matches_the_case_golden_on_cuda`), wired as a
//! required-CUDA step in `verify:cuda`.
//!
//! Skips without a CUDA device; `FABER_REQUIRE_CUDA` turns the skip into a
//! failure, so a missing device cannot pass for a run.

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

/// Whether a CUDA device opens; with `FABER_REQUIRE_CUDA` set, a missing
/// device is a failure instead of a skip.
fn have_cuda() -> bool {
    let mut registry = system_device_registry();
    let open = DeviceSession::open(
        &mut registry,
        DeviceSelection::from_spelling("cuda").expect("cuda selection"),
        MemoryBudget::new(1 << 30),
    )
    .is_ok();
    assert!(
        open || std::env::var_os("FABER_REQUIRE_CUDA").is_none(),
        "FABER_REQUIRE_CUDA is set but no CUDA device was enumerated"
    );
    open
}

/// `Ok(stdout)` or the rendered diagnostics of a failed run.
fn run_on(device: &str, package: &str, args: &[&str]) -> Result<Vec<String>, String> {
    let input = acceptance_package(package);
    run_file_on(device, &input, args)
}

/// [`run_on`] for a package path given outright (a corpus reference case, say).
fn run_file_on(device: &str, input: &Path, args: &[&str]) -> Result<Vec<String>, String> {
    let target = match device {
        "cpu" => ClifTestTarget::Cpu,
        "cuda" => ClifTestTarget::Cuda,
        other => panic!("unexpected device spelling: {other}"),
    };
    run_package(request(input, target, args)).into_stdout_or_err()
}

#[test]
fn cuda_scalar_parameter_kernels_match_the_reference() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    // A single-lane kernel with an f32 scalar first; a lane kernel with an i32
    // scalar after three tensors; the single-lane fault package's in-range run.
    for (package, args) in [
        ("c4-single-lane", &[][..]),
        ("c4-index-fault", &["7", "5", "0", "0"][..]),
        ("c4-single-lane-index-fault", &["0", "4", "0"][..]),
    ] {
        let cuda = run_on("cuda", package, args)
            .unwrap_or_else(|e| panic!("{package} {args:?} on cuda: {e}"));
        let reference = run_on("cpu", package, args)
            .unwrap_or_else(|e| panic!("{package} {args:?} on reference: {e}"));
        assert_eq!(cuda, reference, "{package} {args:?}");
    }
    let cuda = run_on("cuda", "c4-single-lane", &[]).expect("c4-single-lane on cuda");
    assert_eq!(
        cuda,
        ["14.5", "18.0", "21.5", "4.0", "7.5", "9.5", "17.5", "28.0"]
    );
}

/// The lane-local-tensor reference case on the production CUDA route: a lane
/// kernel with a per-lane `mut tensor<f32, [M]>` accumulator (KIR
/// `PrivateArray` in `.local` space) prints the case's pinned stdout.
/// Runs on a CUDA host; skips without a CUDA device.
#[test]
fn lane_local_tensor_kernel_runs_on_cuda() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let case = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/kernel/lane-local-tensor/lane-local-tensor.fab");
    let stdout = run_file_on("cuda", &case, &[]).expect("lane-local-tensor on cuda");
    assert_eq!(stdout, ["9.0", "7.0", "5.0", "8.0", "6.0", "2.5"]);
}

/// The size-generic `@ kernel` with `@ radix backward` on the production CUDA
/// route: `corpus/product/kernel-generic-backward` instantiates `loss<size M,
/// size K, size N>` and its companion at 4x4 and 2x8·8x4 and prints the case's
/// pinned eight-line stdout. The data are small integers and dyadic quotients,
/// so the values are exact (the Metal proof compares them exactly too).
/// `verify:cuda` requires a CUDA device for this test.
#[test]
fn generic_backward_companion_matches_the_case_golden_on_cuda() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let package =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product/kernel-generic-backward");
    let stdout = run_file_on("cuda", &package, &[]).expect("kernel-generic-backward on cuda");
    assert_eq!(
        stdout,
        crate::package::test_support::stdout_section_lines(&package.join("src/main.fab")),
        "kernel-generic-backward on cuda"
    );
}

/// The strict-prefix `thread group` row softmax on the production CUDA route:
/// `corpus/device/c4-group-softmax`, one workgroup per row with workgroup-scope
/// folds and a strided normalized pass, prints the CPU oracle, the behavior
/// case's `+++ text stdout`. The data are small whole numbers and dyadic
/// quotients, so the values compare exactly.
#[test]
fn group_softmax_package_matches_the_reference_on_cuda() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let cuda = run_on("cuda", "c4-group-softmax", &[]).expect("c4-group-softmax on cuda");
    let reference = run_on("cpu", "c4-group-softmax", &[]).expect("c4-group-softmax on reference");
    assert_eq!(cuda, reference);
    assert_eq!(
        cuda,
        [
            "4.0", "7.0", "10.0", "16.0", "0.1", "0.2", "0.3", "0.4", "0.0625", "0.1875", "0.3125",
            "0.4375"
        ]
    );
}

/// The `thread lane` copy row on the production CUDA route:
/// `corpus/device/c4-lane-copy`, a size-generic lane kernel storing each source
/// cell at its own coordinate, prints the sequential oracle at the case's
/// `4 x 6` shape, the case's `+++ text stdout`, and matches the reference
/// runner at that shape, at `7 x 5` and at `3 x 130` (390 lanes). A copy
/// rounds nothing and every printed value is a whole number below `2^24`, so
/// each compares exactly; the Metal test's `130 x 3` shape is left out because
/// its host-side sum passes `2^24` and rounds as it accumulates.
#[test]
fn lane_copy_package_matches_the_reference_on_cuda() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let package = acceptance_package("c4-lane-copy");
    let oracle = crate::package::test_support::stdout_section_lines(&package.join("src/main.fab"));
    for args in [["4", "6"], ["7", "5"], ["3", "130"]] {
        let cuda = run_on("cuda", "c4-lane-copy", &args)
            .unwrap_or_else(|e| panic!("c4-lane-copy {args:?} on cuda: {e}"));
        let reference = run_on("cpu", "c4-lane-copy", &args)
            .unwrap_or_else(|e| panic!("c4-lane-copy {args:?} on reference: {e}"));
        assert_eq!(cuda, reference, "c4-lane-copy {args:?}");
        if args == ["4", "6"] {
            assert_eq!(
                cuda, oracle,
                "c4-lane-copy 4 x 6 on cuda against the case's stdout"
            );
        }
    }
}

/// The `thread lane` inner-loop row on the production CUDA route:
/// `corpus/device/c4-lane-inner-loop`, five lane kernels whose ordinary loops
/// inside the lane body must stay loops (never a second lane region), prints
/// the sequential oracle, the case's `+++ text stdout`. Every value is a
/// small whole number, so the five lines compare exactly.
#[test]
fn lane_inner_loop_package_matches_the_reference_on_cuda() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let package = acceptance_package("c4-lane-inner-loop");
    let cuda = run_on("cuda", "c4-lane-inner-loop", &[]).expect("c4-lane-inner-loop on cuda");
    let reference =
        run_on("cpu", "c4-lane-inner-loop", &[]).expect("c4-lane-inner-loop on reference");
    assert_eq!(cuda, reference);
    assert_eq!(
        cuda,
        crate::package::test_support::stdout_section_lines(&package.join("src/main.fab")),
        "c4-lane-inner-loop on cuda"
    );
}

/// The `thread lane` extrema row on the production CUDA route:
/// `corpus/device/c4-lane-extrema`, a lane loop storing the IEEE-754 minimum
/// and maximum of the lane's own two cells, prints the sequential oracle,
/// the case's `+++ text stdout` (NaN from either operand, `-0.0` below `0.0`).
#[test]
fn lane_extrema_package_matches_the_reference_on_cuda() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let cuda = run_on("cuda", "c4-lane-extrema", &[]).expect("c4-lane-extrema on cuda");
    let reference = run_on("cpu", "c4-lane-extrema", &[]).expect("c4-lane-extrema on reference");
    assert_eq!(cuda, reference);
    assert_eq!(
        cuda,
        [
            "NaN", "NaN", "NaN", "NaN", "NaN", "NaN", "-0.0", "0.0", "-0.0", "0.0", "-3.0", "2.0"
        ]
    );
}

#[test]
fn cuda_unproven_index_driven_by_a_scalar_parameter_faults() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    // `shift` reaches the index only through the scalar parameter: a read one
    // column past the row, and a negative column, fault at the lowest lane.
    for (shift, lane) in [("1", "(lane 4)"), ("-1", "(lane 0)")] {
        let args = ["7", "5", shift, "0"];
        let text =
            run_on("cuda", "c4-index-fault", &args).expect_err("the device checks the index");
        assert!(text.contains("E_DEVICE_KERNEL_FAULT"), "{text}");
        assert!(
            text.contains(lane),
            "shift {shift} faults at {lane}: {text}"
        );
        run_on("cpu", "c4-index-fault", &args).expect_err("the reference stops on the index");
    }
}

/// A by-value genus parameter binds as a device pointer like a scalar does
/// (it was bound as inline bytes, which the launch refused), and a kernel's
/// constant throw both compiles (its fault label used to open with the MIR
/// block still unterminated, which Clang rejected) and reaches the host as
/// the recoverable text, not as a fatal index fault.
#[test]
fn cuda_struct_parameters_and_kernel_throws_match_the_reference() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    for (package, args) in [
        ("c4-genus-probe", &[][..]),
        ("c4-kernel-throw", &["3", "5", "0"][..]),
        ("c4-kernel-throw", &["3", "5", "1"][..]),
        ("c4-kernel-get-set", &["3", "4", "1"][..]),
        ("c4-kernel-get-set", &["3", "4", "4"][..]),
    ] {
        let cuda = run_on("cuda", package, args)
            .unwrap_or_else(|e| panic!("{package} {args:?} on cuda: {e}"));
        let reference = run_on("cpu", package, args)
            .unwrap_or_else(|e| panic!("{package} {args:?} on reference: {e}"));
        assert_eq!(cuda, reference, "{package} {args:?}");
    }
    // Uncaught, the throw aborts the run with its own text on both routes.
    for device in ["cuda", "cpu"] {
        let error = run_on(device, "c4-kernel-throw", &["3", "5", "3"])
            .expect_err("an uncaught throw aborts the run");
        assert!(
            error.contains("negative lane"),
            "{device}: expected uncaught throw text, got: {error}"
        );
    }
}

/// Whole-grid reductions (C4-8) on CUDA: the first stage folds grid-stride runs into
/// per-workgroup partials, and the second stage combines them in one workgroup. The data
/// are whole numbers (and NaN), so every operator's result is exact and must
/// equal the reference: max with a coalesce identity over NaN, sum, a
/// branching term, and argmax / argmin with the coordinate tie-break. The
/// sizes cover one partial (1 x 1, 3 x 5) and many (600 x 500 is 1172).
#[test]
fn cuda_grid_reductions_match_the_reference() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    for (package, args) in [
        ("c4-grid-reduce", &["1024", "1025"][..]),
        ("c4-grid-reduce", &["600", "500"][..]),
        ("c4-grid-reduce", &["3", "5"][..]),
        ("c4-grid-reduce", &["1", "1"][..]),
        ("c4-reduce-int", &["1000"][..]),
        ("c4-reduce-int", &["3"][..]),
    ] {
        let cuda = run_on("cuda", package, args)
            .unwrap_or_else(|e| panic!("{package} {args:?} on cuda: {e}"));
        let reference = run_on("cpu", package, args)
            .unwrap_or_else(|e| panic!("{package} {args:?} on reference: {e}"));
        assert_eq!(cuda, reference, "{package} {args:?}");
    }
}

#[derive(Debug, PartialEq, Eq)]
struct NestedOutcome {
    stdout: Vec<String>,
    exit_status: i32,
    fault: Option<String>,
}

/// Capture the subprocess run's status and fault line, retaining stdout
/// written before a fault.
fn nested_outcome(device: &str, package: &str, args: &[&str]) -> NestedOutcome {
    let input = acceptance_package(package);
    let target = match device {
        "cpu" => ClifTestTarget::Cpu,
        "cuda" => ClifTestTarget::Cuda,
        other => panic!("unexpected device spelling: {other}"),
    };
    let run = run_package(request(&input, target, args));
    let fault = (run.exit_status != 0).then(|| {
        run.stderr
            .lines()
            .rev()
            .find(|line| !line.is_empty() && !line.starts_with("device: selected backend "))
            .unwrap_or("")
            .to_owned()
    });
    NestedOutcome {
        stdout: run.stdout_lines,
        exit_status: run.exit_status,
        fault,
    }
}

/// Cooperative reductions, including a recoverable pre-fold throw and a
/// fractional sum checked against the P1 binary64 error bound.
#[test]
fn cuda_nested_reductions_match_the_reference() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    for args in [
        &["1", "1"][..],
        &["3", "5"][..],
        &["7", "1001"][..],
        &["4", "1048583"][..],
    ] {
        let cuda = nested_outcome("cuda", "c4-nested-reduce", args);
        let reference = nested_outcome("cpu", "c4-nested-reduce", args);
        assert_eq!(cuda, reference, "nested reduction {args:?}");
        assert_eq!(cuda.exit_status, 0);
        assert_eq!(cuda.fault, None);
    }
    let package = "c4-nested-reduce-fault";
    for bad in ["0", "1"] {
        let cuda = nested_outcome("cuda", package, &[bad]);
        let reference = nested_outcome("cpu", package, &[bad]);
        assert_eq!(cuda, reference, "nested throw {bad}");
        if bad == "0" {
            assert_eq!(cuda.exit_status, 0);
            assert_eq!(cuda.fault, None);
        } else {
            assert_ne!(cuda.exit_status, 0);
            assert!(
                cuda.fault
                    .as_deref()
                    .is_some_and(|text| text.contains("negative lane")),
                "nested throw {bad}: {:?}",
                cuda.fault
            );
        }
    }

    // A fatal index fault exposes the recorded source lane in the device
    // diagnostic, unlike the recoverable throw's text-only host abort.
    let package = "c4-nested-reduce-index-fault";
    let cuda = run_on("cuda", package, &["0"]).expect("in-range CUDA index");
    let reference = run_on("cpu", package, &["0"]).expect("in-range reference index");
    assert_eq!(cuda, reference);
    let fault = run_on("cuda", package, &["1"]).expect_err("CUDA index must fault");
    assert!(fault.contains("E_DEVICE_KERNEL_FAULT"), "{fault}");
    assert!(fault.contains("(lane 1)"), "{fault}");
    run_on("cpu", package, &["1"]).expect_err("reference index must fault");

    let n = 1001usize;
    let values: Vec<f32> = (0..n).map(|k| (k % 13) as f32 / 10.0).collect();
    let exact: f64 = values.iter().map(|&x| f64::from(x)).sum();
    let sum_abs: f64 = values.iter().map(|&x| f64::from(x).abs()).sum();
    // The nested lowering uses 256 partials, each folding at most ceil(n/256)
    // elements; P1 bounds the partial and tree additions.
    let bound = ((n.div_ceil(256) - 1 + 255) as f64) * f64::from(f32::EPSILON / 2.0) * sum_abs;
    for device in ["cuda", "cpu"] {
        let lines = run_on(device, "c4-nested-reduce-fraction", &["3", "1001"])
            .expect("fractional nested sum");
        assert_eq!(lines.len(), 1);
        let sum: f64 = lines[0].parse().expect("numeric sum");
        assert!(
            (sum - exact).abs() <= bound,
            "{device}: {sum} vs {exact}, bound {bound}"
        );
    }
}

/// The A2 stencil (gpu-reset acceptance A2) on CUDA: the depth plane after 20
/// fixed-clock steps, the clock after `advance`, and with `loop` the 12-step
/// launch graph whose timestep the device chooses (`wave_speed`, a whole-grid
/// `reduce via max`, feeding `advance`). Native f32 library transcendentals
/// need not reproduce any other device's bits (operator ruling 2026-10-23), so
/// the case judges its own values against an independent binary64 reference
/// within an error budget derived from the f32 unit roundoff
/// (`corpus/device/a2-flood-stencil/src/main.fab`) and prints how many are
/// outside it: the same two lines on every device, in both modes. Integer/exact
/// reduction cases above stay exact.
#[test]
fn cuda_a2_flood_stencil_meets_its_error_budget() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    for args in [&[][..], &["loop"][..]] {
        let cuda = run_on("cuda", "a2-flood-stencil", args)
            .unwrap_or_else(|e| panic!("a2-flood-stencil {args:?} on cuda: {e}"));
        assert_eq!(
            cuda,
            [
                "a2-flood-stencil depth_outside_budget 0",
                "a2-flood-stencil clock_outside_budget 0",
            ],
            "a2-flood-stencil {args:?} on cuda"
        );
    }
}

// CUDA spanning U2: the cluster-measure cases at N=1 and N=2 on private
// copies of one device (same gates, same skip rule).
#[path = "cuda_partition_private_hw_test.rs"]
mod cuda_partition_private_hw_test;

// The same kernels on the physical CUDA device against the CPU device session
// reference, and the PTX the image compiles (a missing device fails,
// never skips).
#[cfg(target_os = "linux")]
#[path = "cuda_record_field_hw_test.rs"]
mod cuda_record_field_hw_test;

#[test]
fn cuda_grid_reduce_helper_reads_match_reference_and_fault_at_the_lowest_element() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let package = "c4-grid-reduce-fault";
    let reference = run_on("cpu", package, &["0"]).expect("in-range reference");
    assert_eq!(reference, ["30.0"]);
    assert_eq!(
        run_on("cuda", package, &["0"]).expect("in-range CUDA"),
        reference
    );
    for (shift, lane) in [("2", 2), ("-1", 0)] {
        let text = run_on("cuda", package, &[shift]).expect_err("the term read must fault");
        assert!(text.contains("E_DEVICE_KERNEL_FAULT"), "{text}");
        assert!(text.contains("kernel `k"), "{text}");
        assert!(text.contains(&format!("(lane {lane})")), "{text}");
    }
}

/// Line-by-line comparison within the default-tier kernel tolerance
/// (`radix-kir`'s charter, "The default tier"): when both lines parse as f64
/// they may differ by `KERNEL_ATOL` + `KERNEL_RTOL` (native f32
/// transcendentals and reassociated sums need not reproduce the reference
/// runner's bits), otherwise the lines are text and must be equal.
fn assert_within_kernel_tolerance(label: &str, cuda: &[String], reference: &[String]) {
    assert_eq!(cuda.len(), reference.len(), "{label}: line count");
    for (index, (got, want)) in cuda.iter().zip(reference).enumerate() {
        match (got.parse::<f64>(), want.parse::<f64>()) {
            (Ok(got), Ok(want)) => assert!(
                radix_kir::KERNEL_TOLERANCE.within(got, want),
                "{label} line {index}: cuda {got}, reference {want}"
            ),
            _ => assert_eq!(got, want, "{label} line {index}"),
        }
    }
}

/// The A1 rung package prints `*_outside_tolerance` verdict lines (integers
/// rendered as text): both routes must print exactly the same lines.
#[test]
fn cuda_a1_rungs_prints_the_reference_verdict_lines() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let cuda = run_on("cuda", "a1-rungs", &[]).expect("a1-rungs on cuda");
    let reference = run_on("cpu", "a1-rungs", &[]).expect("a1-rungs on reference");
    assert_eq!(cuda, reference, "a1-rungs verdict lines");
}

/// The device-naming package (`c4-naming`) takes no arguments and prints
/// selected output elements: the routes must agree exactly.
#[test]
fn cuda_device_naming_matches_the_reference_exactly() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let cuda = run_on("cuda", "c4-naming", &[]).expect("c4-naming on cuda");
    let reference = run_on("cpu", "c4-naming", &[]).expect("c4-naming on reference");
    assert_eq!(cuda, reference, "c4-naming");
}

/// The vector-gather package's in-range run (`shift` 0) reads every gathered
/// row cleanly and prints exact values; the routes must agree exactly.
#[test]
fn cuda_vector_gather_in_range_matches_the_reference_exactly() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let cuda = run_on("cuda", "c4-vector-gather-fault", &["0"]).expect("in-range gather on cuda");
    let reference =
        run_on("cpu", "c4-vector-gather-fault", &["0"]).expect("in-range gather on reference");
    assert_eq!(cuda, reference, "c4-vector-gather-fault shift 0");
}

/// The vector-gather package's out-of-range runs fault on the device at the
/// lowest failing lane (shift 3 at lane 2, shift -1 at lane 0), and the
/// reference runner stops on the same index too.
#[test]
fn cuda_vector_gather_faults_at_the_lowest_failing_lane_and_the_reference_stops() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    for (shift, lane) in [("3", "(lane 2)"), ("-1", "(lane 0)")] {
        let text = run_on("cuda", "c4-vector-gather-fault", &[shift])
            .expect_err("the device checks the gathered index");
        assert!(text.contains("E_DEVICE_KERNEL_FAULT"), "{text}");
        assert!(
            text.contains(lane),
            "shift {shift} faults at {lane}: {text}"
        );
        run_on("cpu", "c4-vector-gather-fault", &[shift])
            .expect_err("the reference stops on the gathered index");
    }
}

/// The A2 flood rungs print one line per result; native f32 `sqrt` and `/` may
/// sit an ulp from the reference runner's bits, so the comparison is within
/// the kernel tolerance.
#[test]
fn cuda_a2_flood_rungs_match_the_reference_within_the_kernel_tolerance() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let cuda = run_on("cuda", "a2-flood-rungs", &[]).expect("a2-flood-rungs on cuda");
    let reference = run_on("cpu", "a2-flood-rungs", &[]).expect("a2-flood-rungs on reference");
    assert_within_kernel_tolerance("a2-flood-rungs", &cuda, &reference);
}

/// The return form with run-time extents, one shape per class (`OneRow`,
/// `Gemv`, `Simdgroup`, `Tiled`): the device's reassociated sums need not
/// reproduce the reference runner's bits, so the comparison is within the
/// kernel tolerance.
#[test]
fn cuda_matmul_runtime_return_matches_the_reference_within_the_kernel_tolerance() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let package = "a1-matmul-runtime-return";
    let shapes: [(&str, [usize; 3]); 4] = [
        ("OneRow", [1, 65, 33]),
        ("Gemv", [16, 8, 1]),
        ("Simdgroup", [36, 64, 52]),
        ("Tiled", [37, 65, 31]),
    ];
    for (class, [m, k, n]) in shapes {
        let (ms, ks, ns) = (m.to_string(), k.to_string(), n.to_string());
        let args = [ms.as_str(), ks.as_str(), ns.as_str()];
        let cuda = run_on("cuda", package, &args)
            .unwrap_or_else(|e| panic!("{class} {m}x{k}x{n} on cuda: {e}"));
        let reference = run_on("cpu", package, &args)
            .unwrap_or_else(|e| panic!("{class} {m}x{k}x{n} on reference: {e}"));
        assert_within_kernel_tolerance(&format!("{class} {m}x{k}x{n}"), &cuda, &reference);
    }
}

/// The rank-1 return form with run-time extents, one shape per class: within
/// the kernel tolerance, as the rank-2 return form above.
#[test]
fn cuda_matmul_runtime_gemv_return_matches_the_reference_within_the_kernel_tolerance() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let package = "a1-matmul-runtime-gemv-return";
    let shapes: [(&str, [usize; 2]); 4] = [
        ("OneRow", [1, 65]),
        ("Gemv", [16, 8]),
        ("Simdgroup", [36, 64]),
        ("Tiled", [37, 65]),
    ];
    for (class, [m, k]) in shapes {
        let (ms, ks) = (m.to_string(), k.to_string());
        let args = [ms.as_str(), ks.as_str()];
        let cuda = run_on("cuda", package, &args)
            .unwrap_or_else(|e| panic!("{class} {m}x{k} on cuda: {e}"));
        let reference = run_on("cpu", package, &args)
            .unwrap_or_else(|e| panic!("{class} {m}x{k} on reference: {e}"));
        assert_within_kernel_tolerance(&format!("{class} {m}x{k}"), &cuda, &reference);
    }
}

/// The counted `for range` loop inside a lane body (modes 0 and 1: the GEMV
/// row dot and its blocked form) and the lane-owned scratch rows (modes 2 and
/// 3), at the small and the real shape: within the kernel tolerance.
#[test]
fn cuda_k_for_range_matches_the_reference_within_the_kernel_tolerance() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    for mode in ["0", "1", "2", "3"] {
        let cuda = run_on("cuda", "k-for-range", &[mode])
            .unwrap_or_else(|e| panic!("k-for-range mode {mode} on cuda: {e}"));
        let reference = run_on("cpu", "k-for-range", &[mode])
            .unwrap_or_else(|e| panic!("k-for-range mode {mode} on reference: {e}"));
        assert_within_kernel_tolerance(&format!("k-for-range mode {mode}"), &cuda, &reference);
    }
}

/// The rank-1 lane loop (`dst[[i]] <- v`, `dst[[i]]` reads) at the oracle
/// shapes of the Metal test; the printed sums are exact, so a deviation beyond
/// the kernel tolerance cannot hide behind the bound.
#[test]
fn cuda_rank1_lane_matches_the_reference_within_the_kernel_tolerance() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    for n in ["10", "1", "1000"] {
        let cuda = run_on("cuda", "c4-rank1-lane", &[n])
            .unwrap_or_else(|e| panic!("c4-rank1-lane {n} on cuda: {e}"));
        let reference = run_on("cpu", "c4-rank1-lane", &[n])
            .unwrap_or_else(|e| panic!("c4-rank1-lane {n} on reference: {e}"));
        assert_within_kernel_tolerance(&format!("c4-rank1-lane {n}"), &cuda, &reference);
    }
}

/// The depth plane of the reduced-grid A2 oracle, from the independent f64
/// JavaScript port (`corpus/acceptance/a2-flood/crosscheck/ref.js`) run on the
/// synthetic 8 x 8 inputs below for 20 steps with a 1.5 h flip and 0.5 h core:
/// `node ref.js <dir> 20 1.5 0.5 ref.f32`, captured 2026-10-08.
const REDUCED_GRID_REFERENCE: [f32; 64] = [
    202.846_9, 52.189_175, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 203.193_54, 52.381_992, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 203.401, 51.074_924, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 204.615_98, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 204.665_65, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 204.497_74, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 203.556_73, 54.432_713, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 202.608_49,
    52.343_388, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

/// The 2 x 2 geo lattice (lat, lon, gamma, unused per node) of the synthetic
/// inputs: the first nodes of the real `geo.f32`, as `mkgrid.py` copies them.
const REDUCED_GRID_GEO: [f32; 16] = [
    0.659_688_8,
    -1.750_741_5,
    0.115_205_28,
    0.0,
    0.660_252_33,
    -1.744_501_5,
    0.112_245_69,
    0.0,
    0.654_640_26,
    -1.750_038_5,
    0.114_652_35,
    0.0,
    0.655_201_6,
    -1.743_816_4,
    0.111_705_78,
    0.0,
];

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The synthetic grid of `mkgrid.py` for `n` = 8: ocean in the west sloping
/// to -200 m, land rising in the east, a small island.
fn reduced_grid_inputs(dir: &Path, n: usize) {
    let mut elev = Vec::new();
    let mut kinds = Vec::new();
    for y in 0..n {
        for x in 0..n {
            let (xf, yf, nf) = (x as f64, y as f64, n as f64);
            let mut z = if xf < nf * 0.6 {
                -200.0 + 6.0 * xf * (200.0 / nf)
            } else {
                5.0 + 40.0 * (xf - nf * 0.6)
            };
            if (xf - nf * 0.3).powi(2) + (yf - nf * 0.5).powi(2) < 4.0 {
                z = 8.0;
            }
            elev.push(z as f32);
            kinds.push(u8::from(z < 0.0));
        }
    }
    std::fs::write(dir.join("elev.f32"), f32_bytes(&elev)).expect("elev");
    std::fs::write(dir.join("ocean.u8"), &kinds).expect("ocean");
    std::fs::write(dir.join("geo.f32"), f32_bytes(&REDUCED_GRID_GEO)).expect("geo");
    std::fs::write(
        dir.join("terrain.json"),
        format!(
            "{{\"width\":{n},\"height\":{n},\"cell\":2000,\"geo\":{{\"step\":16,\"width\":2,\"height\":2}}}}"
        ),
    )
    .expect("terrain");
}

/// The A2 flood package copied with exactly the three tiny-run constants of
/// `params.fab` rewritten (what `oracle.sh` does): 20 steps, 1.5 h flip,
/// 0.5 h core. `kernels`, `main` and `load` run unmodified.
fn reduced_grid_package(dir: &Path) -> PathBuf {
    let from = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/faber/tests/fixtures/a2-flood-reduced");
    let pkg = dir.join("pkg");
    std::fs::create_dir_all(pkg.join("src")).expect("pkg dir");
    std::fs::copy(from.join("faber.toml"), pkg.join("faber.toml")).expect("manifest");
    for entry in std::fs::read_dir(from.join("src")).expect("src") {
        let path = entry.expect("entry").path();
        let mut text = std::fs::read_to_string(&path).expect("source");
        if path.file_name().is_some_and(|name| name == "params.fab") {
            for (old, new) in [
                ("const signed STEPS = 109185", "const signed STEPS = 20"),
                (
                    "const float FLIP_DURATION_HOURS = 36.0",
                    "const float FLIP_DURATION_HOURS = 1.5",
                ),
                (
                    "const float FLIP_CORE_HOURS = 6.0",
                    "const float FLIP_CORE_HOURS = 0.5",
                ),
            ] {
                assert!(text.contains(old), "pinned constant moved: {old}");
                text = text.replace(old, new);
            }
        }
        std::fs::write(pkg.join("src").join(path.file_name().expect("name")), text)
            .expect("copy source");
    }
    pkg
}

/// The reduced-grid A2 flood oracle on CUDA (`oracle.sh 8 20 1.5 0.5` with
/// `--device cuda`): the real `corpus/acceptance/a2-flood` package, the real
/// 109,185-step constants replaced by 20 steps, synthetic 8 x 8 inputs. The
/// legacy reference runner is not a route for this package (operator ruling
/// 2026-11-12): every depth cell must be finite and within the pre-registered
/// 0.01 m bound of the independent f64 port's field, and the run's stdout (the
/// solve_ns line included) is not compared.
#[test]
fn cuda_a2_reduced_grid_oracle_is_within_the_acceptance_bound() {
    if !have_cuda() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let scratch = tempfile::tempdir().expect("scratch dir");
    let inputs = scratch.path().join("inputs");
    std::fs::create_dir_all(&inputs).expect("inputs dir");
    reduced_grid_inputs(&inputs, 8);
    let pkg = reduced_grid_package(scratch.path());
    let out = scratch.path().join("depth.f32");
    let args = [
        inputs.to_str().expect("utf8 path"),
        out.to_str().expect("utf8 path"),
    ];
    run_file_on("cuda", &pkg, &args)
        .unwrap_or_else(|diagnostics| panic!("reduced-grid a2-flood on cuda: {diagnostics}"));
    let bytes = std::fs::read(&out).expect("the program writes the depth field");
    assert_eq!(bytes.len(), 4 * REDUCED_GRID_REFERENCE.len());
    let cells: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("four bytes")))
        .collect();
    let mut worst = 0.0_f64;
    for (index, (got, want)) in cells.iter().zip(REDUCED_GRID_REFERENCE).enumerate() {
        assert!(got.is_finite(), "cell {index} is not finite: {got}");
        worst = worst.max(f64::from((got - want).abs()));
    }
    assert!(
        worst <= 0.01,
        "max abs depth error {worst} m exceeds the pre-registered 0.01 m bound"
    );
}
