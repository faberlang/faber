//! The A1 row-op rungs on a physical Metal device (gpu-reset acceptance A1).
//!
//! `corpus/device/a1-rowops` runs rmsnorm, softmax, the KV-row write, rotate-half
//! `RoPE`, decode GQA attention over a KV cache and the `lm_head` GEMV as lane-form
//! kernels (row statistics and dots use nested lane reductions; attention
//! context retains its prefix loop). The program takes one
//! operand: `0` is a small shape, `1` the SmolLM2-360M decode shape. Metal must
//! equal the sequential oracle (`faber run --device cpu`) within the L7 float
//! tolerance on both. Skips without a Metal device.

use super::lane_copy_hw_test::run_on_metal;
use std::path::{Path, PathBuf};

fn rowops_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join("a1-rowops")
}

/// `faber run --device cpu <input> -- <args>`: the CPU device oracle.
fn run_on_cpu(input: &Path, args: &[&str]) -> Vec<String> {
    crate::package::clif_device::test_support::run_cpu_oracle(input, args)
}

/// Metal output for `metal_mode` against the in-process oracle for
/// `oracle_mode`: same line count, every printed value within the L7 tolerance.
fn assert_rowops_match_oracle(metal_mode: &str, oracle_mode: &str, expected_lines: usize) {
    let package = rowops_package();
    let cpu = run_on_cpu(&package, &[oracle_mode]);
    let Some((metal, _)) = run_on_metal(&package, &[metal_mode]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(cpu.len(), expected_lines, "oracle line count");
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
}

/// Mode 0: every block at a small shape, including the lane-form `lm_head`.
#[test]
fn a1_rowops_small_shapes_match_the_sequential_oracle() {
    assert_rowops_match_oracle("0", "0", 69);
}

/// Mode 1: the SmolLM2-360M decode shapes of the row ops: rmsnorm [1, 960],
/// softmax [15, 128], KV write [16, 320], `RoPE` [15, 64], GQA attention (15
/// heads, 5 KV heads, `head_dim` 64, 128 positions, pos 76).
#[test]
fn a1_rowops_smollm2_row_ops_match_the_sequential_oracle() {
    assert_rowops_match_oracle("1", "1", 97);
}

/// Mode 2: the `lm_head` GEMV at [49152, 960] as the `⇇` recipe.
#[test]
fn a1_rowops_lm_head_recipe_matches_the_sequential_oracle() {
    assert_rowops_match_oracle("2", "2", 24);
}

/// Mode 3: the same `lm_head` in lane form. Its own sequential oracle does not
/// finish in 150 s (47M interpreted multiply-adds), so the lane form on Metal is
/// pinned against the recipe oracle of mode 2: same data, same sampled rows.
#[test]
fn a1_rowops_lm_head_lane_form_matches_the_recipe_oracle() {
    assert_rowops_match_oracle("3", "2", 24);
}

/// Modes 4 and 5: the softmax built from ONE loop kernel with two `mut`
/// outputs (`softmax_stats`: the row max and the sum of exp, each written at
/// the lane's own coordinate) plus the existing apply, at the small shape and
/// the `SmolLM2` decode shape [15, 128].
#[test]
fn softmax_two_output_stats_kernel_matches_the_sequential_oracle() {
    assert_rowops_match_oracle("4", "4", 10);
    assert_rowops_match_oracle("5", "5", 10);
}

/// Modes 7 and 8 check both fused statistics against independent host calculations.
#[test]
fn fused_softmax_statistics_match_the_host_oracle() {
    for mode in ["7", "8"] {
        assert_eq!(
            run_on_cpu(&rowops_package(), &[mode]),
            [
                "softmax_max_outside_tolerance 0",
                "softmax_sum_outside_tolerance 0",
                "softmax_apply_outside_tolerance 0",
            ],
            "mode {mode}"
        );
    }
}
