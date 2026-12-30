//! Kernel constructs the Cranelift lane lowering must admit, each proved
//! against the reference runner and against the engine split.
//!
//! A construct the lowering declines keeps its kernel on the interpreted lane
//! engine, which still prints the right bytes, so output equality alone cannot
//! show admission. Every case therefore also reads the CPU partition counters:
//! `native_evaluations` equal to `evaluator_invocations`, and nonzero, means
//! every lane of every launch ran through a compiled chunk. The reference
//! runner is the oracle for the bytes: the compiled body must match it bit for
//! bit, signed zeros included, except where a kernel rounds at its declared
//! width (operator ruling 2026-11-21), which the math-function case checks
//! within the kernel tolerance instead.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use std::path::{Path, PathBuf};

const WRAPPING_U32_LANE_HASH: &str =
    include_str!("../../../../corpus/reference/kernel/wrapping-u32-lane-hash.fab");

#[test]
fn wrapping_u32_lane_hash_matches_reference_on_compiled_cpu_lanes() {
    let entry = entry_for("wrapping-u32-lane-hash", WRAPPING_U32_LANE_HASH);
    let expected = [
        "3235911000.0",
        "984285300.0",
        "2514390500.0",
        "2499183900.0",
    ];
    for workers in [1u32, 3] {
        let mut req = request(&entry, ClifTestTarget::Cpu, &[]);
        req.cpu_workers = Some(workers);
        let run = run_package(req);
        assert_eq!(
            run.exit_status, 0,
            "wrapping hash/{workers}: device run failed: {}",
            run.stderr
        );
        assert_eq!(run.stdout_lines, expected, "{workers} CPU workers");
        let receipt = run
            .runtime_receipt
            .as_ref()
            .expect("CPU execution records partition coverage");
        assert_eq!(
            receipt.cpu_native_evaluations, receipt.cpu_evaluator_invocations,
            "every hash lane must execute in its compiled CPU chunk"
        );
        assert!(
            receipt.cpu_native_evaluations > 0,
            "the hash lanes ran natively"
        );
    }
}

/// Eager boolean algebra (`and`/`or`/`not`) and floored float remainder, in one
/// lane body over 37 lanes. The values are chosen so both signs of dividend and
/// divisor occur, and a remainder of zero from a negative dividend (the `-0.0`
/// corner). Every printed value is exact, so the case is checked bit for bit
/// against the reference.
const ALGEBRA: &str = r#"
@ kernel
@ public
fn algebra(
    tensor<f32, [37]> a,
    tensor<f32, [37]> b,
    mut tensor<i32, [37]> flags,
    mut tensor<f32, [37]> mixed
) → void {
    for from a at [i] thread lane let x {
        let f32 y ← b[[i]]
        let bool both ← x ≻ 0.0 and y ≻ 0.0
        let bool either ← x ≺ -1.0 or y ≺ -1.0
        let bool neither ← ¬ (both or either)
        let bool tie ← both and x ≼ y or neither
        flags[[i]] ← both ✓ 1 ∷ i32 ✗ 0 ∷ i32
        mixed[[i]] ← tie ✓ x % 1.5 ✗ y % -0.75
    }
}

main {
    mut tensor<f32, [37]> a ← tf32[37] {}
    mut tensor<f32, [37]> b ← tf32[37] {}
    mut tensor<i32, [37]> flags ← ti32[37] {}
    mut tensor<f32, [37]> mixed ← tf32[37] {}
    for range 0 ‥ 37 let i {
        a[[i]] ← ((i * 7) % 13 - 6) ↦ f32
        b[[i]] ← ((i * 5) % 11 - 5) ↦ f32
    }
    algebra(a, b, mut flags, mut mixed)
    for range 0 ‥ 37 let i {
        print flags[[i]]
        print mixed[[i]]
    }
}
"#;

/// The `f32` math functions over 37 lanes of one body: `sqrt`, `exp`, `ln`,
/// `power`, `sin` and `cos`. A kernel rounds at its declared width on every
/// device (operator ruling 2026-11-21), so a compiled `f32` transcendental is
/// the target's own `f32` form within its documented bound and need not
/// reproduce the reference's binary64-then-round bits: this case checks that
/// every lane ran natively and that each printed value is within the kernel
/// tolerance of the reference, not that the bytes match.
const TRANSCENDENTALS: &str = r#"
@ kernel
@ public
fn transcendental(
    tensor<f32, [37]> a,
    tensor<f32, [37]> b,
    mut tensor<f32, [37]> out
) → void {
    for from a at [i] thread lane let x {
        let f32 y ← b[[i]]
        let f32 root ← (x * x + y * y).sqrt()
        let f32 grown ← (x * 0.25).exp()
        let f32 logged ← (root + 1.0).ln()
        let f32 raised ← (root + 0.5).power(y * 0.5) ⊥ 0.0
        out[[i]] ← root + grown + logged + raised + x.sin() + y.cos()
    }
}

main {
    mut tensor<f32, [37]> a ← tf32[37] {}
    mut tensor<f32, [37]> b ← tf32[37] {}
    mut tensor<f32, [37]> out ← tf32[37] {}
    for range 0 ‥ 37 let i {
        a[[i]] ← ((i * 7) % 13 - 6) ↦ f32
        b[[i]] ← ((i * 5) % 11 - 5) ↦ f32
    }
    transcendental(a, b, mut out)
    for range 0 ‥ 37 let i {
        print out[[i]]
    }
}
"#;

/// Whole-grid reductions: a float sum through a term function, a maximum with
/// an identity, rank-2 float and integer folds (the coordinate walk), and a
/// body that leaves a dead shift-offset aggregate behind in device form.
const REDUCTIONS: &str = r#"
@ kernel
fn inside(f32 v, f32 lo, f32 hi) → f32 {
    if v ≽ lo and v ≺ hi then return 1.0
    return 0.0
}

@ public
kernel census<size N>(tensor<f32, [N]> values, f32 lo, f32 hi, mut tensor<f32, [1]> total) → void {
    total[0] ← reduce via sum from values at [i] thread lane let m {
        return inside(m, lo, hi)
    }
}

@ public
kernel peak<size N>(tensor<f32, [N]> values, mut tensor<f32, [1]> top) → void {
    top[0] ← reduce via max from values at [i] thread lane let e {
        return e
    } coalesce 0.0
}

@ public
kernel weighted<size R, size C>(tensor<f32, [R, C]> grid, mut tensor<f32, [1]> total) → void {
    total[0] ← reduce via sum from grid at [r, c] thread lane let g {
        return g * 1.5 - 0.25
    }
}

@ public
kernel counted<size R, size C>(tensor<i32, [R, C]> grid, mut tensor<i32, [1]> total) → void {
    total[0] ← reduce via sum from grid at [r, c] thread lane let g {
        return g * (r + 1) + c
    }
}

@ public
kernel smooth<size N>(tensor<f32, [N]> density, tensor<f32, [N]> centre, mut tensor<f32, [N]> out) → void {
    let tensor<f32, [N]> west ← density.shift([-1]).edge<via clamp>()
    let tensor<f32, [N]> east ← density.shift([1]).edge<via clamp>()
    for from density at [i] thread lane let rho {
        out[[i]] ← 0.25 * west[[i]] + 0.5 * rho + 0.25 * east[[i]] + centre[[i]]
    }
}

main {
    let size N ← 41
    mut tensor<f32, [size N]> values ← tf32[size N] {}
    mut tensor<f32, [size N]> centre ← tf32[size N] {}
    mut tensor<f32, [size N]> smoothed ← tf32[size N] {}
    mut tensor<f32, [5, 7]> grid ← tf32[5, 7] {}
    mut tensor<i32, [5, 7]> cells ← ti32[5, 7] {}
    mut tensor<f32, [1]> total ← tf32[1] {}
    mut tensor<f32, [1]> top ← tf32[1] {}
    mut tensor<i32, [1]> count ← ti32[1] {}
    for range 0 ‥ 41 let i {
        values[[i]] ← ((i * 7) % 13 - 6) ↦ f32
        centre[[i]] ← (i % 3) ↦ f32
    }
    for range 0 ‥ 5 let r {
        for range 0 ‥ 7 let c {
            grid[[r, c]] ← (r * 7 + c) ↦ f32
            cells[[r, c]] ← r * 7 + c
        }
    }
    census(values, -2.0, 3.5, mut total)
    print total[0]
    peak(values, mut top)
    print top[0]
    weighted(grid, mut total)
    print total[0]
    counted(cells, mut count)
    print count[0]
    smooth(values, centre, mut smoothed)
    for range 0 ‥ 41 let i {
        print smoothed[[i]]
    }
}
"#;

/// Float grid sums use the interpreter's fixed 1,024-element partials, then fold
/// those partials left to right. This cancellation distinguishes that order from
/// a single sequential native accumulator.
const BLOCKED_REDUCTION: &str = r#"
@ public
kernel sum<size N>(tensor<f64, [N]> values, mut tensor<f64, [1]> total) → void {
    total[0] ← reduce via sum from values at [i] thread lane let value {
        return value
    }
}

main {
    let size N ← 2048
    mut tensor<f64, [size N]> values ← tf64[size N] {}
    mut tensor<f64, [1]> total ← tf64[1] {}
    for range 0 ‥ 2048 let i {
        values[[i]] ← 1.0
    }
    values[[0]] ← 10000000000000000.0
    values[[2047]] ← -10000000000000000.0
    sum(values, mut total)
    print total[0]
}
"#;

/// A whole-grid reduction over 16,384 `f32` cells, so the stage-1 slots span
/// many 256-lane workgroups and many 1,024-cell float-sum blocks. The NaN
/// terms, the extremum tie and the arg-extremum tie sit in different slots, so
/// a one-worker fold crosses a chunk boundary and a three-worker fold crosses
/// more than one. A second pass fills every cell with NaN to pin the all-NaN
/// argmax at index zero, and a third fills every cell with `-0.0`. The fourth
/// and fifth passes make `+0.0` and `-0.0` the competing extrema of one grid
/// each, `+0.0` owning slot 19 while `-0.0` owns slot 0 (and the reverse), so
/// an extremum that resolved a signed-zero tie by canonicalisation or by the
/// later slot would drift from the reference's first-element law.
const SLOT_REDUCTIONS: &str = r#"
@ public
kernel peak_at<size N>(tensor<f32, [N]> values, mut tensor<i32, [1]> at) → void {
    at[0] ← reduce via argmax from values at [i] thread lane let e {
        return e
    } coalesce 0
}

@ public
kernel low_at<size N>(tensor<f32, [N]> values, mut tensor<i32, [1]> at) → void {
    at[0] ← reduce via argmin from values at [i] thread lane let e {
        return e
    } coalesce 0
}

@ public
kernel peak<size N>(tensor<f32, [N]> values, mut tensor<f32, [1]> top) → void {
    top[0] ← reduce via max from values at [i] thread lane let e {
        return e
    } coalesce 0.0
}

@ public
kernel valley<size N>(tensor<f32, [N]> values, mut tensor<f32, [1]> low) → void {
    low[0] ← reduce via min from values at [i] thread lane let e {
        return e
    } coalesce 0.0
}

@ public
kernel total<size N>(tensor<f32, [N]> values, mut tensor<f32, [1]> sum) → void {
    sum[0] ← reduce via sum from values at [i] thread lane let e {
        return e
    }
}

main {
    let size N ← 16384
    mut tensor<f32, [size N]> values ← tf32[size N] {}
    mut tensor<f32, [1]> top ← tf32[1] {}
    mut tensor<f32, [1]> low ← tf32[1] {}
    mut tensor<i32, [1]> at ← ti32[1] {}
    let u32 nan_bits ← 2143289344 ↦ u32
    let b32 nan_pattern ← nan_bits ↦ b32
    let f32 nan ← nan_pattern ↦ f32
    for range 0 ‥ 16384 let i {
        values[[i]] ← 0.0
    }
    values[[10]] ← 3.0
    values[[300]] ← nan
    values[[700]] ← -7.0
    values[[2048]] ← -0.0
    values[[5000]] ← 9.5
    values[[8000]] ← nan
    values[[9000]] ← 9.5
    values[[12000]] ← -7.0
    values[[15000]] ← nan
    peak_at(values, mut at)
    print at[0]
    peak(values, mut top)
    print top[0]
    low_at(values, mut at)
    print at[0]
    valley(values, mut low)
    print low[0]
    total(values, mut top)
    print top[0]
    for range 0 ‥ 16384 let i {
        values[[i]] ← nan
    }
    peak_at(values, mut at)
    print at[0]
    for range 0 ‥ 16384 let i {
        values[[i]] ← -0.0
    }
    peak(values, mut top)
    print top[0]
    valley(values, mut low)
    print low[0]
    for range 0 ‥ 16384 let i {
        values[[i]] ← -0.0
    }
    for range 4864 ‥ 5120 let i {
        values[[i]] ← 0.0
    }
    peak(values, mut top)
    print top[0]
    for range 0 ‥ 16384 let i {
        values[[i]] ← 0.0
    }
    for range 4864 ‥ 5120 let i {
        values[[i]] ← -0.0
    }
    valley(values, mut low)
    print low[0]
}
"#;

/// Binary32 against binary64 in one body: narrow arithmetic on inexact
/// literals, wide arithmetic on widened operands, comparisons against an
/// inexact literal (compared in binary64, never narrowed), integer to binary32
/// conversions past 2^53 (two roundings, not one), `maximum`/`minimum` with
/// literals, `abs`, negation and `sqrt` into binary32.
const NARROW_FLOAT: &str = r#"
@ kernel
@ public
fn narrow(
    tensor<f32, [41]> a,
    tensor<f64, [41]> w,
    tensor<i64, [41]> big,
    mut tensor<f32, [41]> o32,
    mut tensor<f64, [41]> o64,
    mut tensor<i32, [41]> flags,
    mut tensor<f32, [41]> picks
) → void {
    for from a at [i] thread lane let x {
        let f64 y ← w[[i]]
        let f32 scaled ← x * 0.1
        let f64 widened ← (x ↦ f64) * 0.1 + y
        let f32 mixed ← scaled + 0.3 - x / 3.0
        let f32 converted ← big[[i]] ↦ f32
        let bool above ← x ≻ 0.1
        let bool below ← widened ≺ y
        let bool exact ← x ≽ 0.5 and x ≼ 8.0
        mut i32 code ← 0
        if above {
            code ← 1
        }
        if below {
            code ← code + 2
        }
        if exact {
            code ← code + 4
        }
        flags[[i]] ← code
        o32[[i]] ← mixed + converted * 0.0000001
        o64[[i]] ← widened - (scaled ↦ f64)
        let f32 hi ← x.maximum(0.1)
        let f32 lo ← x.minimum(-0.1)
        picks[[i]] ← hi + lo + (-x).abs() + (x * x + 1.0).sqrt()
    }
}

main {
    mut tensor<f32, [41]> a ← tf32[41] {}
    mut tensor<f64, [41]> w ← tf64[41] {}
    mut tensor<i64, [41]> big ← ti64[41] {}
    mut tensor<f32, [41]> o32 ← tf32[41] {}
    mut tensor<f64, [41]> o64 ← tf64[41] {}
    mut tensor<i32, [41]> flags ← ti32[41] {}
    mut tensor<f32, [41]> picks ← tf32[41] {}
    for range 0 ‥ 41 let i {
        a[[i]] ← (((i * 7) % 13 - 6) ↦ f32) / 4.0
        w[[i]] ← (((i * 5) % 11 - 5) ↦ f64) / 3.0
        big[[i]] ← (i ↦ i64) * 9007199254740993 + 16777217
    }
    narrow(a, w, big, mut o32, mut o64, mut flags, mut picks)
    for range 0 ‥ 41 let i {
        print o32[[i]]
        print o64[[i]]
        print flags[[i]]
        print picks[[i]]
    }
}
"#;

/// `reduce via argmax|argmin`: the index of the extremum, the first on a tie, a number over NaN
/// (and index 0 when every term is NaN), for binary32 and integer terms, with the term's own
/// transform applied before the comparison.
const ARG_REDUCTIONS: &str = r#"
@ public
kernel peak_at<size N>(tensor<f32, [N]> values, mut tensor<i32, [1]> at) → void {
    at[0] ← reduce via argmax from values at [i] thread lane let e {
        return e
    } coalesce 0
}

@ public
kernel low_at<size N>(tensor<f32, [N]> values, mut tensor<i32, [1]> at) → void {
    at[0] ← reduce via argmin from values at [i] thread lane let e {
        return e
    } coalesce 0
}

@ public
kernel big_at<size N>(tensor<i32, [N]> values, mut tensor<i32, [1]> at) → void {
    at[0] ← reduce via argmax from values at [i] thread lane let e {
        return e * 2
    } coalesce 0
}

@ public
kernel small_at<size N>(tensor<i32, [N]> values, mut tensor<i32, [1]> at) → void {
    at[0] ← reduce via argmin from values at [i] thread lane let e {
        return e
    } coalesce 0
}

main {
    mut tensor<f32, [6]> values ← tf32[6] {}
    mut tensor<i32, [6]> ints ← ti32[6] {}
    mut tensor<i32, [1]> at ← ti32[1] {}
    let u32 nan_bits ← 2143289344 ↦ u32
    let b32 nan_pattern ← nan_bits ↦ b32
    let f32 nan ← nan_pattern ↦ f32
    values[[0]] ← 1.0
    values[[1]] ← 5.0
    values[[2]] ← 5.0
    values[[3]] ← -2.0
    values[[4]] ← -2.0
    values[[5]] ← 3.0
    peak_at(values, mut at)
    print at[0]
    low_at(values, mut at)
    print at[0]
    values[[0]] ← nan
    values[[2]] ← nan
    peak_at(values, mut at)
    print at[0]
    low_at(values, mut at)
    print at[0]
    for range 0 ‥ 6 let i {
        values[[i]] ← nan
    }
    peak_at(values, mut at)
    print at[0]
    for range 0 ‥ 6 let i {
        ints[[i]] ← (i * 7) % 5
    }
    big_at(ints, mut at)
    print at[0]
    small_at(ints, mut at)
    print at[0]
}
"#;

/// A whole-tensor copy into a `mut` parameter (`out ⇇ a`) lowers to the assignment `out = a`.
/// The parameter is a launch binding the host reads back, so the copy moves data: it is not an
/// alias, and a compiled body that treated it as one would leave the output untouched.
const COPY_INTO_PARAMETER: &str = r#"
@ kernel
@ public
fn copy_into(tf32[4] a, mut tf32[4] out) → void {
    out ⇇ a
}

main {
    mut tf32[4] a ← tf32[4] {}
    mut tf32[4] out ← tf32[4] {}
    for range 0 ‥ 4 let i {
        a[[i]] ← (i * 3 + 1) ↦ f32
    }
    copy_into(a, mut out)
    for range 0 ‥ 4 let i {
        print out[[i]]
    }
}
"#;

/// A rank-1 lane kernel over a literal `[4]` extent reading
/// `src.shift([-1]).edge<via clamp|wrap>()` at the lane's own coordinate.
/// The literal extent presents the coordinate as a ranged view, which the
/// device shape fold once minted extent/clamp arithmetic at verbatim,
/// failing revalidation (`tensor extent result is not numerus` / numeric
/// clamp receiver) and leaving the kernel unplaced on the device.
const RANK1_LITERAL_LANE_SHIFT: &str = r#"
@ public
kernel stencil_clamp(tensor<f32, [4]> src, mut tensor<f32, [4]> dst) → void {
    let tensor<f32, [4]> left ← src.shift([-1]).edge<via clamp>()
    for from src at [i] thread lane let center {
        dst[[i]] ← left[[i]] + center
    }
}

@ public
kernel stencil_wrap(tensor<f32, [4]> src, mut tensor<f32, [4]> dst) → void {
    let tensor<f32, [4]> left ← src.shift([-1]).edge<via wrap>()
    for from src at [i] thread lane let center {
        dst[[i]] ← left[[i]] + center
    }
}

main {
    mut tensor<f32, [4]> a ← tf32[4] {}
    mut tensor<f32, [4]> clamped ← tf32[4] {}
    mut tensor<f32, [4]> wrapped ← tf32[4] {}
    for range 0 ‥ 4 let i {
        a[[i]] ← ((i + 1) * 10) ↦ f32
    }
    stencil_clamp(a, mut clamped)
    stencil_wrap(a, mut wrapped)
    for range 0 ‥ 4 let i {
        print clamped[[i]]
    }
    for range 0 ‥ 4 let i {
        print wrapped[[i]]
    }
}
"#;

fn entry_for(name: &str, source: &str) -> PathBuf {
    let root =
        std::env::temp_dir().join(format!("faber-native-lanes-{name}-{}", std::process::id()));
    std::fs::create_dir_all(root.join("src")).expect("temp dir");
    let entry = root.join("src").join("main.fab");
    std::fs::write(&entry, source).expect("write source");
    entry
}

fn reference_output(entry: &Path) -> Vec<String> {
    let mut req = request(entry, ClifTestTarget::Cpu, &[]);
    req.cpu_workers = Some(1);
    run_package(req)
        .into_stdout_or_err()
        .unwrap_or_else(|err| panic!("single-worker CPU reference failed: {err}"))
}

/// Run `source` on the CPU device at 1 and 3 workers: identical bytes, and
/// every lane on a compiled chunk.
fn assert_all_lanes_native(name: &str, source: &str) {
    let entry = entry_for(name, source);
    let mut baseline: Option<Vec<String>> = None;
    for workers in [1u32, 3] {
        let mut req = request(&entry, ClifTestTarget::Cpu, &[]);
        req.cpu_workers = Some(workers);
        let run = run_package(req);
        assert_eq!(
            run.exit_status, 0,
            "{name}/{workers}: device run failed: {}",
            run.stderr
        );
        assert!(
            !run.stdout_lines.is_empty(),
            "{name}/{workers}: printed nothing"
        );
        if let Some(ref reference) = baseline {
            assert_eq!(
                &run.stdout_lines, reference,
                "{name}/{workers}: multi-worker output must match single-worker baseline"
            );
        } else {
            baseline = Some(run.stdout_lines.clone());
        }
        let receipt = run
            .runtime_receipt
            .as_ref()
            .expect("CPU execution records partition coverage");
        assert!(
            receipt.cpu_native_evaluations > 0,
            "{name}/{workers}: no lane ran natively"
        );
        assert_eq!(
            receipt.cpu_native_evaluations, receipt.cpu_evaluator_invocations,
            "{name}/{workers}: some lanes ran on the interpreted lane engine"
        );
    }
}

/// Run `source` on the CPU device at 1 and 3 workers: every lane on a compiled
/// chunk, and each printed float within `1e-5 + 1e-4 * |want|` of the baseline.
fn assert_lanes_native_within_tolerance(name: &str, source: &str) {
    let entry = entry_for(name, source);
    let mut baseline: Option<Vec<String>> = None;
    for workers in [1u32, 3] {
        let mut req = request(&entry, ClifTestTarget::Cpu, &[]);
        req.cpu_workers = Some(workers);
        let run = run_package(req);
        assert_eq!(
            run.exit_status, 0,
            "{name}/{workers}: device run failed: {}",
            run.stderr
        );
        assert!(
            !run.stdout_lines.is_empty(),
            "{name}/{workers}: printed nothing"
        );
        if let Some(ref reference) = baseline {
            assert_eq!(
                run.stdout_lines.len(),
                reference.len(),
                "{name}/{workers}: printed line count"
            );
            for (index, (got, want)) in run.stdout_lines.iter().zip(reference).enumerate() {
                let got: f64 = got.trim().parse().unwrap_or_else(|error| {
                    panic!("{name}/{workers}: line {index} {got:?}: {error}")
                });
                let want: f64 = want.trim().parse().unwrap_or_else(|error| {
                    panic!("{name}/{workers}: line {index} {want:?}: {error}")
                });
                assert!(
                    (got - want).abs() <= 1.0e-5 + 1.0e-4 * want.abs(),
                    "{name}/{workers}: line {index}: {got} vs {want}"
                );
            }
        } else {
            baseline = Some(run.stdout_lines.clone());
        }
        let receipt = run
            .runtime_receipt
            .as_ref()
            .expect("CPU execution records partition coverage");
        assert!(
            receipt.cpu_native_evaluations > 0,
            "{name}/{workers}: no lane ran natively"
        );
        assert_eq!(
            receipt.cpu_native_evaluations, receipt.cpu_evaluator_invocations,
            "{name}/{workers}: some lanes ran on the interpreted lane engine"
        );
    }
}

#[test]
fn boolean_algebra_and_float_remainder_compile_natively() {
    assert_all_lanes_native("algebra", ALGEBRA);
}

#[test]
fn float_transcendentals_run_natively_within_the_kernel_tolerance() {
    assert_lanes_native_within_tolerance("transcendental", TRANSCENDENTALS);
}

#[test]
fn grid_reductions_and_dead_aggregate_locals_compile_natively() {
    assert_all_lanes_native("reductions", REDUCTIONS);
}

#[test]
fn rank1_literal_lane_shift_clamp_and_wrap_compile_natively_on_cpu() {
    let entry = entry_for("rank1-literal-lane-shift", RANK1_LITERAL_LANE_SHIFT);
    let expected = [
        "20.0", "30.0", "50.0", "70.0", "50.0", "30.0", "50.0", "70.0",
    ];
    for workers in [1u32, 3] {
        let mut req = request(&entry, ClifTestTarget::Cpu, &[]);
        req.cpu_workers = Some(workers);
        let run = run_package(req);
        assert_eq!(
            run.exit_status, 0,
            "literal lane shift/{workers}: device run failed: {}",
            run.stderr
        );
        assert_eq!(run.stdout_lines, expected, "{workers} CPU workers");
        let receipt = run
            .runtime_receipt
            .as_ref()
            .expect("CPU execution records partition coverage");
        assert_eq!(
            receipt.cpu_native_evaluations, receipt.cpu_evaluator_invocations,
            "every literal lane-shift lane must execute in its compiled CPU chunk"
        );
        assert!(
            receipt.cpu_native_evaluations > 0,
            "the literal lane-shift lanes ran natively"
        );
    }
}

#[test]
fn native_float_grid_sum_keeps_the_canonical_block_order() {
    let entry = entry_for("blocked-reduction", BLOCKED_REDUCTION);
    for workers in [1u32, 3] {
        let mut req = request(&entry, ClifTestTarget::Cpu, &[]);
        req.cpu_workers = Some(workers);
        let run = run_package(req);
        assert_eq!(
            run.exit_status, 0,
            "blocked reduction/{workers}: device run failed: {}",
            run.stderr
        );
        assert_eq!(run.stdout_lines, ["1024.0"]);
        let receipt = run
            .runtime_receipt
            .as_ref()
            .expect("CPU execution records partition coverage");
        assert_eq!(
            receipt.cpu_native_evaluations,
            receipt.cpu_evaluator_invocations
        );
        assert!(receipt.cpu_native_evaluations > 0);
    }
}

#[test]
fn multi_slot_reductions_keep_the_nan_and_tie_laws_across_cpu_chunks() {
    let entry = entry_for("slot-reductions", SLOT_REDUCTIONS);
    let reference = [
        "5000", "9.5", "700", "-7.0", "NaN", "0", "-0.0", "-0.0", "-0.0", "0.0",
    ];
    let mut started = Vec::new();
    for workers in [1u32, 3] {
        let mut req = request(&entry, ClifTestTarget::Cpu, &[]);
        req.cpu_workers = Some(workers);
        let run = run_package(req);
        assert_eq!(
            run.exit_status, 0,
            "slot reductions/{workers}: device run failed: {}",
            run.stderr
        );
        assert_eq!(
            run.stdout_lines, reference,
            "slot reductions/{workers}: NaN and tie results must match expected"
        );
        let receipt = run
            .runtime_receipt
            .as_ref()
            .expect("CPU execution records partition coverage");
        assert_eq!(
            receipt.cpu_native_evaluations,
            receipt.cpu_evaluator_invocations
        );
        assert!(
            receipt.cpu_native_evaluations > 0,
            "the reduction lanes ran natively"
        );
        let slots = receipt
            .cpu_launches
            .iter()
            .filter(|(entry, _, _)| entry.ends_with("_partials"))
            .map(|(_, workgroups, _)| *workgroups)
            .max()
            .unwrap_or(0);
        assert!(
            slots >= 4,
            "{workers} CPU workers: the partials stage launched {slots} slots, not a multi-slot grid"
        );
        assert!(
            receipt
                .cpu_launches
                .iter()
                .any(|(entry, _, complete)| entry.ends_with("_combine") && *complete),
            "{workers} CPU workers: no combine launch folded the partials"
        );
        assert!(
            receipt.cpu_started_chunks > receipt.cpu_stage_launches,
            "{workers} CPU workers: {} chunks over {} stage launches, so no launch crossed a chunk boundary",
            receipt.cpu_started_chunks,
            receipt.cpu_stage_launches
        );
        started.push(receipt.cpu_started_chunks);
    }
    assert!(
        started[1] > started[0],
        "three CPU workers started {} chunks, one worker {}",
        started[1],
        started[0]
    );
}

#[test]
fn binary32_values_keep_the_interpreters_rounding_when_native() {
    assert_all_lanes_native("narrow", NARROW_FLOAT);
}

#[test]
fn argmax_and_argmin_reductions_compile_natively_with_the_first_index_tie_law() {
    assert_all_lanes_native("arg_reductions", ARG_REDUCTIONS);
}

/// A copy into a launch parameter must publish the native scratch buffer, not merely
/// rebind the MIR local or leave the reference interpreter as a fallback.
#[test]
fn a_copy_into_a_parameter_runs_on_compiled_cpu_chunks() {
    let entry = entry_for("copy_into_parameter", COPY_INTO_PARAMETER);
    assert_eq!(reference_output(&entry), ["1.0", "4.0", "7.0", "10.0"]);
    assert_all_lanes_native("copy_into_parameter_native", COPY_INTO_PARAMETER);
}

/// These unchanged corpus programs execute real launches, including grouped and reverse
/// prefixes. Output equivalence alone would not detect an interpreter fallback.
#[test]
fn exact_sum_scan_corpus_runs_only_compiled_chunks() {
    for (name, source) in [
        (
            "scan-prefixes",
            include_str!("../../../../corpus/reference/keyword/scan/scan.fab"),
        ),
        (
            "scan-groups",
            include_str!("../../../../corpus/reference/keyword/scan/grouped-and-descending.fab"),
        ),
    ] {
        assert_all_lanes_native(name, source);
    }
}

/// Exact integer-valued float prefixes expose missing carries without rounding noise.
#[test]
fn native_float_scan_carries_across_blocks_and_groups() {
    for (name, size, indices, expected) in [
        (
            "scan-block-carry",
            130,
            [63, 64, 129],
            ["64.0", "65.0", "130.0"],
        ),
        (
            "scan-group-carry",
            16386,
            [16383, 16384, 16385],
            ["16384.0", "16385.0", "16386.0"],
        ),
    ] {
        let source = format!(
            r#"
@ public
kernel prefix(tensor<f32, [{size}]> values) → tensor<f32, [{size}]> {{
    return scan via sum from values at [i] order asc thread lane let value {{
        return value
    }}
}}

main {{
    mut tensor<f32, [{size}]> values ← tf32[{size}] {{}}
    for range 0 ‥ {size} let i {{
        values[[i]] ← 1.0
    }}
    let tensor<f32, [{size}]> result ← prefix(values)
    print result[[{a}]]
    print result[[{b}]]
    print result[[{c}]]
}}
"#,
            a = indices[0],
            b = indices[1],
            c = indices[2],
        );
        assert_eq!(reference_output(&entry_for(name, &source)), expected);
        assert_all_lanes_native(name, &source);
    }
}

#[test]
fn local_vector_construction_and_expanded_operations_run_natively() {
    for (name, source, entry) in [
        (
            "cross",
            include_str!("../../../../corpus/reference/kernel/vector/cross.fab"),
            "transversum",
        ),
        (
            "dot",
            include_str!("../../../../corpus/reference/kernel/vector/dot.fab"),
            "productum",
        ),
        (
            "elementwise",
            include_str!("../../../../corpus/reference/kernel/vector/elementwise.fab"),
            "addita",
        ),
        (
            "swizzle",
            include_str!("../../../../corpus/reference/kernel/vector/swizzle.fab"),
            "vector_swizzle",
        ),
    ] {
        let body = source
            .split("+++ faber")
            .nth(1)
            .expect("Faber section")
            .split("+++ text stdout")
            .next()
            .expect("source body");
        let program = format!("{body}\nmain {{ print {entry}(1.0) }}\n");
        assert_all_lanes_native(name, &program);
    }
}

#[test]
fn bf16_products_run_natively_and_match_the_reference() {
    for (name, source) in [
        (
            "bf16-gemv",
            include_str!(
                "../../../../corpus/reference/kernel/middle-dot/glyph-gemv-bf16-proof.fab"
            ),
        ),
        (
            "bf16-gemm",
            include_str!(
                "../../../../corpus/reference/kernel/middle-dot/glyph-matmul-bf16-proof.fab"
            ),
        ),
    ] {
        assert_all_lanes_native(name, source);
    }
}

#[test]
fn dense_tensor_expressions_sum_and_transpose_run_natively() {
    for (name, source, main) in [
        (
            "hadamard",
            include_str!(
                "../../../../corpus/reference/kernel/circled-dot/glyph-elementwise-proof.fab"
            ),
            r#"
main {
    mut tf32[256] a ← tensor<f32, [256]> {}
    a.fill(2.0)
    mut tf32[256] b ← tensor<f32, [256]> {}
    b.fill(3.0)
    let tf32[256] c ← hadamard(a, b)
    print c.sum()
    mut tf32[8, 2560] x ← tensor<f32, [8, 2560]> {}
    x.fill(2.0)
    mut tf32[8, 2560] y ← tensor<f32, [8, 2560]> {}
    y.fill(3.0)
    print hadamard_rank2(x, y).sum()
}
"#,
        ),
        (
            "tensor-add",
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nkernel addita(tf32[256] a, tf32[256] b) → tf32[256] {\n    return a + b\n}\n",
            r#"
main {
    mut tf32[256] a ← tensor<f32, [256]> {}
    a.fill(2.0)
    mut tf32[256] b ← tensor<f32, [256]> {}
    b.fill(3.0)
    print addita(a, b).sum()
}
"#,
        ),
        (
            "tensor-sum",
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nkernel summa(tf32[256] a) → f32 {\n    return a.sum()\n}\n",
            r#"
main {
    mut tf32[256] a ← tensor<f32, [256]> {}
    a.fill(2.0)
    print summa(a)
}
"#,
        ),
        (
            "silu",
            include_str!("../../../../corpus/reference/kernel/silu/silu-proof.fab"),
            r#"
main {
    mut tf32[256] a ← tensor<f32, [256]> {}
    a.fill(2.0)
    print silu(a).flatten()
    a[[0]] ← -4.44
    a[[1]] ← -88.0
    a[[2]] ← 88.0
    a[[3]] ← -0.0
    a[[4]] ← -709.78265
    print silu(a).flatten()
}
"#,
        ),
        (
            "transpose",
            include_str!("../../../../corpus/reference/kernel/transpose/glyph-transpose-proof.fab"),
            r#"
main {
    mut tf32[16, 8] a ← tensor<f32, [16, 8]> {}
    for range 0 ‥ 16 let row {
        for range 0 ‥ 8 let col {
            a[[row, col]] ← (row * 8 + col) ↦ f32
        }
    }
    mut tf32[8, 16] out ← tensor<f32, [8, 16]> {}
    out.fill(-99.0)
    transpose(a, mut out)
    print out.flatten()
}
"#,
        ),
    ] {
        let body = source
            .split("+++ faber")
            .nth(1)
            .expect("Faber section")
            .split("+++ text stdout")
            .next()
            .expect("source body");
        assert_all_lanes_native(name, &format!("{body}\n{main}"));
    }
}
