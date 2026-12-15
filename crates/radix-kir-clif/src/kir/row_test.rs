//! The CPU class of the row-statistics programs, JIT-compiled through the
//! Cranelift printer: bit-identical to the oracle, to the GPU classes' defined
//! order, and the same however the rows are windowed or chunked.

#![allow(
    clippy::cast_precision_loss,
    reason = "test data over small, known element counts"
)]

use super::lane_tests::{assert_matches_oracle, native, oracle};
use radix_kir::{Determinism, KernelTier, Program, ScalarType, Size, Target, TargetKind, validate};
use radix_kir_lower::row_stats::{
    Epsilon, RowClass, RowKind, RowParam, RowStatSpec, build, build_classes,
};
use radix_kir_oracle::{Buffer, Memory, Value};

struct Case {
    spec: RowStatSpec,
    memory: Memory,
    rows: u64,
}

/// Deterministic values in `[-scale, scale]`.
fn data(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

fn case(kind: &str, rows: u64, width: u64, runtime: bool) -> Case {
    let dim = |value: u64, axis: u8| {
        if runtime {
            Size::extent("x", axis)
        } else {
            Size::lit(value)
        }
    };
    let n = usize::try_from(rows * width).unwrap();
    let w = usize::try_from(width).unwrap();
    let mut params = vec![RowParam::Input("x".into(), ScalarType::F32)];
    let mut memory = Memory::new()
        .with_buffer("x", Buffer::from_f32(&data(1, n, 4.0)))
        .with_buffer("y", Buffer::zeroed(ScalarType::F32, n));
    let mut epsilon = None;
    let mut scale = None;
    let matrix_rows = rows.clamp(1, 7);
    let kind = match kind {
        "softmax" => RowKind::Softmax { mask: None },
        "masked" | "masked-scaled" => {
            let count = width * 2;
            let mask: Vec<f32> = data(2, usize::try_from(count).unwrap(), 1.0)
                .into_iter()
                .map(|v| if v < -0.5 { f32::NEG_INFINITY } else { v })
                .collect();
            memory = memory.with_buffer("mask", Buffer::from_f32(&mask));
            params.push(RowParam::Mask("mask".into(), ScalarType::F32));
            if kind == "masked-scaled" {
                scale = Some(0.125);
            }
            RowKind::Softmax { mask: Some(count) }
        }
        "causal" => RowKind::CausalSoftmax {
            matrix_rows: dim(matrix_rows, 2),
        },
        "rms" => {
            memory = memory.with_buffer("gamma", Buffer::from_f32(&data(3, w, 2.0)));
            params.push(RowParam::Gamma("gamma".into(), ScalarType::F32));
            epsilon = Some(Epsilon::Literal(1e-5));
            RowKind::RmsNorm
        }
        "rms-dynamic" => {
            memory = memory
                .with_buffer("gamma", Buffer::from_f32(&data(3, w, 2.0)))
                .with_scalar("eps", Value::F32(1e-5));
            params.push(RowParam::Epsilon("eps".into(), ScalarType::F32));
            params.push(RowParam::Gamma("gamma".into(), ScalarType::F32));
            epsilon = Some(Epsilon::Dynamic);
            RowKind::RmsNorm
        }
        "layer" => {
            memory = memory
                .with_buffer("gamma", Buffer::from_f32(&data(3, w, 2.0)))
                .with_buffer("beta", Buffer::from_f32(&data(4, w, 1.0)));
            params.push(RowParam::Gamma("gamma".into(), ScalarType::F32));
            params.push(RowParam::Beta("beta".into(), ScalarType::F32));
            epsilon = Some(Epsilon::Literal(1e-5));
            RowKind::LayerNorm {
                gamma: true,
                beta: true,
            }
        }
        "layer-gamma-dynamic" => {
            memory = memory
                .with_buffer("gamma", Buffer::from_f32(&data(3, w, 2.0)))
                .with_scalar("eps", Value::F32(1e-5));
            params.push(RowParam::Epsilon("eps".into(), ScalarType::F32));
            params.push(RowParam::Gamma("gamma".into(), ScalarType::F32));
            epsilon = Some(Epsilon::Dynamic);
            RowKind::LayerNorm {
                gamma: true,
                beta: false,
            }
        }
        "layer-plain" => {
            epsilon = Some(Epsilon::Literal(1e-5));
            RowKind::LayerNorm {
                gamma: false,
                beta: false,
            }
        }
        other => panic!("unknown kind {other}"),
    };
    params.push(RowParam::Output("y".into(), ScalarType::F32));
    if runtime {
        let axes = if matches!(kind, RowKind::CausalSoftmax { .. }) {
            3
        } else {
            2
        };
        for axis in 0..axes {
            params.push(RowParam::Extent {
                buffer: "x".into(),
                axis,
            });
        }
        memory = memory
            .with_extent("x", 0, rows)
            .with_extent("x", 1, width)
            .with_extent("x", 2, matrix_rows);
    }
    Case {
        spec: RowStatSpec {
            name: "row".into(),
            kind,
            params,
            rows: dim(rows, 0),
            width: dim(width, 1),
            epsilon,
            scale,
            determinism: Determinism::Bounded,
        },
        memory,
        rows,
    }
}

fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    for runtime in [false, true] {
        for kind in [
            "softmax",
            "masked-scaled",
            "causal",
            "rms",
            "rms-dynamic",
            "layer",
            "layer-gamma-dynamic",
            "layer-plain",
        ] {
            for (rows, width) in [(3, 520), (4, 64), (2, 130), (3, 1)] {
                out.push(case(kind, rows, width, runtime));
            }
        }
    }
    out.push(case("masked", 4, 256, false));
    out.push(case("masked", 3, 96, true));
    out
}

fn cpu_program(case: &Case, tier: KernelTier) -> Program {
    let target = Target::cranelift();
    let classes = build_classes(&case.spec, &target, tier).expect("builds");
    assert_eq!(classes.len(), 1, "the CPU target has one class");
    let program = classes.into_iter().next().unwrap();
    validate(&program, &target).unwrap_or_else(|e| panic!("{:?}: {e:?}", case.spec.kind));
    program
}

#[test]
fn the_cranelift_target_has_one_cpu_class_that_the_printer_runs_like_the_oracle() {
    for case in cases() {
        let relaxed = cpu_program(&case, KernelTier::Relaxed);
        assert_eq!(relaxed.stages.len(), 1);
        let rows = u32::try_from(case.rows).unwrap();
        assert_matches_oracle(&relaxed, &case.memory, &[(0, rows)]);
        // One lane per row, so the lane interval splits anywhere.
        assert_matches_oracle(&relaxed, &case.memory, &[(0, 1), (1, rows)]);

        let default = cpu_program(&case, KernelTier::Default);
        let whole = native(&default, &case.memory, &[(0, rows)]);
        let split = native(&default, &case.memory, &[(0, 1), (1, rows)]);
        assert_eq!(whole.buffers["y"], split.buffers["y"]);
    }
}

/// The corpus `kernel-fused-softmax` shape: the row kernel loads
/// `scores * 0.125 + mask` and writes the softmax in one launch, so the CPU
/// class must compute that closed form rather than reading an unscaled buffer.
#[test]
fn a_fused_literal_scale_feeds_the_masked_row_softmax_on_the_cpu_class() {
    let case = case("masked-scaled", 4, 256, false);
    let program = cpu_program(&case, KernelTier::Relaxed);
    assert_eq!(program.stages.len(), 1, "the fused row is one launch");
    let got = native(&program, &case.memory, &[(0, case.rows as u32)]);
    let x = case.memory.buffer("x").unwrap().f32s();
    let mask = case.memory.buffer("mask").unwrap().f32s();
    let rows = usize::try_from(case.rows).unwrap();
    let width = x.len() / rows;
    let mut want = vec![0.0f64; x.len()];
    for row in 0..rows {
        let at = |j: usize| {
            let k = row * width + j;
            f64::from(x[k]) * 0.125 + f64::from(mask[k % mask.len()])
        };
        let m = (0..width).map(at).fold(f64::NEG_INFINITY, f64::max);
        let s: f64 = (0..width).map(|j| (at(j) - m).exp()).sum();
        for j in 0..width {
            want[row * width + j] = (at(j) - m).exp() / s;
        }
    }
    let bytes = &got.buffers["y"];
    let values: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect();
    for (k, (&g, &w)) in values.iter().zip(&want).enumerate() {
        assert!(
            (f64::from(g) - w).abs() <= 1e-5,
            "y[{k}] = {g}, closed form {w}"
        );
    }
}

#[test]
fn a_cpu_row_has_the_bits_of_the_gpu_classes_defined_order() {
    for case in cases() {
        let cpu = cpu_program(&case, KernelTier::Relaxed);
        let rows = u32::try_from(case.rows).unwrap();
        let got = native(&cpu, &case.memory, &[(0, rows)]);
        for class in [RowClass::Narrow, RowClass::Standard] {
            let gpu =
                build(&case.spec, &Target::metal(), KernelTier::Relaxed, class).expect("builds");
            let (expected, execution) = oracle(&gpu, &case.memory);
            assert_eq!(execution.fault, None);
            assert_eq!(
                got.buffers["y"],
                expected.buffer("y").unwrap().bytes(),
                "{:?} {}: the CPU class differs from the {} class",
                case.spec.kind,
                case.rows,
                class.name()
            );
        }
    }
}

#[test]
fn a_rows_window_runs_only_its_rows() {
    for case in cases() {
        if case.rows < 3 {
            continue;
        }
        let program = cpu_program(&case, KernelTier::Relaxed);
        let rows = u32::try_from(case.rows).unwrap();
        let windowed = Case {
            memory: case.memory.clone().with_range("rows", 1, 3),
            ..case
        };
        assert_matches_oracle(&program, &windowed.memory, &[(0, rows)]);
        let got = native(&program, &windowed.memory, &[(0, rows)]);
        let width = got.buffers["y"].len() / usize::try_from(windowed.rows).unwrap();
        let untouched = |row: usize| {
            got.buffers["y"][row * width..(row + 1) * width]
                .iter()
                .all(|byte| *byte == 0)
        };
        assert!(untouched(0), "row 0 is outside the window");
        for row in 3..usize::try_from(windowed.rows).unwrap() {
            assert!(untouched(row), "row {row} is outside the window");
        }
    }
}

#[test]
fn the_other_targets_keep_their_classes() {
    let case = case("softmax", 2, 64, false);
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let names: Vec<_> = build_classes(&case.spec, &target, KernelTier::Default)
            .unwrap()
            .iter()
            .map(|program| program.name.clone())
            .collect();
        assert_eq!(
            names,
            ["row.narrow", "row.wide", "row.standard"],
            "{}",
            target.id
        );
        assert_ne!(target.kind, TargetKind::Cranelift);
    }
}
