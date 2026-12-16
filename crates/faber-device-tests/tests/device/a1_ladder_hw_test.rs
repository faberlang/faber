//! The A1 ladder on a physical Metal device (gpu-reset acceptance A1).
//!
//! `corpus/device/a1-rungs` runs the dense building blocks that already admit on
//! Metal today (residual add, f32 GEMV with `[N, K]` weights, row softmax, plus lane-form
//! `SwiGLU` gate, embedding gather and rotary pairs).
//! The output must equal what the sequential oracle (`faber run --device cpu`)
//! prints, within the L7 float tolerance. Skips without a Metal device.

use super::lane_copy_hw_test::run_on_metal;
use std::path::{Path, PathBuf};

fn acceptance_package(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join(name)
}

/// `faber run --device cpu corpus/device/a1-rungs`, captured 2026-10-08: row 1 of
/// the residual add (8), the GEMV (16), row 1 of the row softmax (8), row 1 of
/// the `SwiGLU` lane (8), column 3 of the 4 gathered rows (4), row 1 of the
/// rotary lane (8).
const RUNGS_ORACLE: [f64; 52] = [
    1.75,
    0.5,
    -0.75,
    0.75,
    2.25,
    -1.75,
    -0.25,
    1.25,
    2.625,
    -2.0625,
    2.1875,
    0.25,
    -1.6875,
    1.875,
    -1.4375,
    -2.0,
    5.6875,
    -1.75,
    -0.25,
    2.625,
    -2.0625,
    2.1875,
    0.25,
    -1.6875,
    0.151_182_67,
    0.320_053_7,
    0.043_314_558,
    0.091_696_92,
    0.194_122_39,
    0.026_271_608,
    0.055_616_993,
    0.117_741_175,
    0.509_384_04,
    -1.226_361_6,
    0.047_192_585,
    0.070_272_066,
    0.913_823_25,
    0.201_706_08,
    -0.0,
    0.233_422_25,
    6.5,
    1.5,
    26.5,
    21.5,
    -0.060_951_41,
    1.675_943,
    -0.546_307_2,
    0.118_526_12,
    1.152_039_4,
    -0.820_247_1,
    -0.310_386_78,
    0.464_930_18,
];

#[test]
fn a1_rungs_add_gemv_softmax_match_the_sequential_oracle() {
    let Some((stdout, _)) = run_on_metal(&acceptance_package("a1-rungs"), &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(stdout.len(), RUNGS_ORACLE.len());
    for (index, (line, want)) in stdout.iter().zip(RUNGS_ORACLE).enumerate() {
        let got: f64 = line
            .parse()
            .unwrap_or_else(|_| panic!("line {index}: {line:?} is not a number"));
        assert!(
            (got - want).abs() <= 1e-5 + 1e-4 * want.abs(),
            "line {index}: metal {got} vs oracle {want}"
        );
    }
}

/// CPU device oracle.
fn run_on_cpu(input: &Path, args: &[&str]) -> Vec<String> {
    crate::package::clif_device::test_support::run_cpu_oracle(input, args)
}

/// Metal against the in-process sequential oracle for one matmul package:
/// every printed element within the L7 tolerance.
fn assert_matmul_package_matches_oracle(
    package: &Path,
    args: &[&str],
    result_lens: &[usize],
) -> bool {
    let cpu = run_on_cpu(package, args);
    let Some((metal, _)) = run_on_metal(package, args) else {
        eprintln!("no Metal device: skipped");
        return false;
    };
    let expected: usize = result_lens.iter().sum();
    assert_eq!(cpu.len(), expected, "oracle line count");
    assert_eq!(metal.len(), cpu.len(), "metal line count");
    for (index, (got_line, want_line)) in metal.iter().zip(&cpu).enumerate() {
        let got: f64 = got_line
            .parse()
            .unwrap_or_else(|_| panic!("line {index}: {got_line:?} is not a number"));
        let want: f64 = want_line
            .parse()
            .unwrap_or_else(|_| panic!("line {index}: {want_line:?} is not a number"));
        assert!(
            (got - want).abs() <= 1e-5 + 1e-4 * want.abs(),
            "line {index}: metal {got} vs cpu oracle {want}"
        );
    }
    true
}

/// The matmul row of the ladder, assign form: `o ⇇ a ⋅ b` with a declared
/// row-major right operand (N > 1) at four shapes (2x8x4 and 16x16x16 take
/// the simdgroup fast path — 16x16x16 the tile-multiple square full-band
/// class — 3x5x7 the scalar tiled body, 1x960x960 the one-row body). Before
/// the layout fix Metal returned `a ⋅ bᵀ` here.
#[test]
fn a1_matmul_assign_form_matches_the_sequential_oracle_at_four_shapes() {
    assert_matmul_package_matches_oracle(
        &acceptance_package("a1-matmul"),
        &[],
        &[2 * 4, 16 * 16, 3 * 7, 960],
    );
}

/// The same four shapes in the `return a ⋅ b` form, plus `return w ⋅ x`
/// (GEMV, rank-1 right operand) at 16x8 and 5x7. A fresh kernel output takes
/// the kernel's declared result shape (`kernel_result_shape`, carried on the
/// resource's `version.shape`), not the first input's, so `[M, N]` differs
/// from `a`'s `[M, K]` correctly.
///
/// The simdgroup fast path now owns the tile-multiple square and tall
/// full-band classes too (16x16x16 here; 64x64x64 square, 512x64x8 tall and
/// the 37x64x76 M/N-tail band are proved on the run-time row below).
#[test]
fn a1_matmul_return_form_matches_the_sequential_oracle_at_four_shapes() {
    assert_matmul_package_matches_oracle(
        &acceptance_package("a1-matmul-return"),
        &[],
        &[2 * 4, 16 * 16, 3 * 7, 960, 16, 5],
    );
}

/// The assign form with run-time extents: `corpus/device/a1-matmul-runtime` takes
/// M, K and N as program arguments, so no dimension is known at compile time.
/// One or more shapes per class (`OneRow`, `Gemv`, `Simdgroup`, `Tiled`), each
/// against the cpu oracle within the L7 envelope — the `Simdgroup` rows cover
/// the square (16x16x16, 64x64x64), tall (512x64x8) and non-tile-multiple
/// (2x8x4, 36x64x52, 37x64x76 M/N tails) shapes of the simdgroup body. The
/// output is supplied (assign form). The device image emits one entry per
/// class and the dispatcher launches the one the call-site shapes select, so
/// this proves the per-class bodies, extents dispatch and the rule 11 check.
#[test]
fn a1_matmul_runtime_extents_match_the_sequential_oracle_per_class() {
    let shapes: [(&str, [usize; 3]); 12] = [
        ("OneRow", [1, 960, 960]),
        ("OneRow", [1, 65, 33]),
        ("Gemv", [16, 8, 1]),
        ("Gemv", [5, 7, 1]),
        ("Simdgroup", [2, 8, 4]),
        ("Simdgroup", [36, 64, 52]),
        ("Simdgroup", [16, 16, 16]),
        ("Simdgroup", [64, 64, 64]),
        ("Simdgroup", [512, 64, 8]),
        ("Simdgroup", [37, 64, 76]),
        ("Tiled", [3, 5, 7]),
        ("Tiled", [37, 65, 31]),
    ];
    let package = acceptance_package("a1-matmul-runtime");
    for (class, [m, k, n]) in shapes {
        let (ms, ks, ns) = (m.to_string(), k.to_string(), n.to_string());
        let started = std::time::Instant::now();
        let ran = assert_matmul_package_matches_oracle(
            &package,
            &[ms.as_str(), ks.as_str(), ns.as_str()],
            &[m * n],
        );
        assert!(
            ran,
            "{class} {m}x{k}x{n}: no Metal device, the test did not run"
        );
        eprintln!("{class} {m}x{k}x{n}: ok ({:?})", started.elapsed());
    }
}

/// The batched assign form with run-time extents:
/// `corpus/device/a1-matmul-runtime-batched` takes bt, m, k and n as program
/// arguments and computes `o ⇇ a ⋅ b` over a leading batch axis. The sequential
/// oracle is the no-batch-aliasing reference: both batch sizes print the full
/// element count, and the first batch's block differs from the second's, so a
/// dropped batch base would show up as repeated numbers. The M=1 rows exercise
/// the one-row body with the batch as its outer grid axis.
#[test]
fn a1_matmul_runtime_batched_oracle_outputs_every_batch() {
    let package = acceptance_package("a1-matmul-runtime-batched");
    let cases: [(&[&str], usize, usize); 3] = [
        (&["2", "5", "3", "7"], 2 * 5 * 7, 5 * 7),
        (&["3", "5", "3", "7"], 3 * 5 * 7, 5 * 7),
        (&["2", "1", "3", "7"], 2 * 1 * 7, 1 * 7),
    ];
    for (args, expected, block) in cases {
        let lines = run_on_cpu(&package, args);
        assert_eq!(lines.len(), expected, "{args:?}: printed line count");
        for batch in 1..(expected / block) {
            assert_ne!(
                lines[0..block],
                lines[batch * block..(batch + 1) * block],
                "{args:?}: batch {batch} repeats batch 0"
            );
        }
    }
}

/// The batched run-time assign form on Metal: batch sizes two and three against
/// the cpu oracle, with M=5, K=3, N=7 not tile multiples so every M/N/K tail is
/// exercised, and the M=1 shape selecting the one-row body. A device skip fails
/// the test, as on the neighbouring runtime rows.
#[test]
fn a1_matmul_runtime_batched_matches_the_sequential_oracle() {
    let package = acceptance_package("a1-matmul-runtime-batched");
    let cases: [(&[&str], usize); 3] = [
        (&["2", "5", "3", "7"], 2 * 5 * 7),
        (&["3", "5", "3", "7"], 3 * 5 * 7),
        (&["2", "1", "3", "7"], 2 * 1 * 7),
    ];
    for (args, expected) in cases {
        let ran = assert_matmul_package_matches_oracle(&package, args, &[expected]);
        assert!(ran, "{args:?}: no Metal device, the test did not run");
    }
}

/// The return form with run-time extents: `corpus/device/a1-matmul-runtime-return`
/// returns the fresh `[M, N]` output of `a ⋅ b` from a generic-size kernel. One
/// shape per class (`OneRow`, `Gemv`, `Simdgroup`, `Tiled`) against the cpu oracle.
#[test]
fn a1_matmul_runtime_return_form_matches_the_sequential_oracle_per_class() {
    let shapes: [(&str, [usize; 3]); 4] = [
        ("OneRow", [1, 65, 33]),
        ("Gemv", [16, 8, 1]),
        ("Simdgroup", [36, 64, 52]),
        ("Tiled", [37, 65, 31]),
    ];
    let package = acceptance_package("a1-matmul-runtime-return");
    for (class, [m, k, n]) in shapes {
        let (ms, ks, ns) = (m.to_string(), k.to_string(), n.to_string());
        let ran = assert_matmul_package_matches_oracle(
            &package,
            &[ms.as_str(), ks.as_str(), ns.as_str()],
            &[m * n],
        );
        assert!(
            ran,
            "{class} {m}x{k}x{n}: no Metal device, the test did not run"
        );
    }
}

/// The matrix-times-vector form with run-time extents:
/// `corpus/device/a1-matmul-runtime-gemv-return` returns the fresh rank-1 `[M]`
/// output of `w ⋅ x` (rank-1 right operand `[K]`) from a generic-size kernel.
/// One shape per class (`OneRow`, `Gemv`, `Simdgroup`, `Tiled`) against the cpu
/// oracle; the program takes `m` and `k` only.
#[test]
fn a1_matmul_runtime_gemv_return_matches_the_sequential_oracle_per_class() {
    let shapes: [(&str, [usize; 2]); 4] = [
        ("OneRow", [1, 65]),
        ("Gemv", [16, 8]),
        ("Simdgroup", [36, 64]),
        ("Tiled", [37, 65]),
    ];
    let package = acceptance_package("a1-matmul-runtime-gemv-return");
    for (class, [m, k]) in shapes {
        let (ms, ks) = (m.to_string(), k.to_string());
        let ran = assert_matmul_package_matches_oracle(&package, &[ms.as_str(), ks.as_str()], &[m]);
        assert!(
            ran,
            "{class} {m}x{k}: no Metal device, the test did not run"
        );
    }
}
