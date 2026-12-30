//! Row plans over shapes with literal and run-time axes lower through KIR, and run in the oracle
//! to the closed form; an epsilon is the plan's, at the program's precision.
#![allow(
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    reason = "test arithmetic over small shapes; formula notation"
)]

use radix_kir::{Determinism, KernelTier, Param, Program, ScalarType, Target, validate};
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::LowerError;
use radix_kir_lower::kernel_plan::{
    CausalMaskedSoftmaxPlan, ComputePrecision, LayerNormalizationPlan, PlanDim, PlanEpsilon,
    RmsNormalizationPlan, RowOpClass, RowOpDims, RowShape, RowSoftmaxPlan,
};
use radix_kir_lower::recipes::{RowEpsilon, RowOperands, lower_row_kernel, row_spec};
use radix_kir_lower::row_stats::Epsilon;
use radix_kir_oracle::{Buffer, Memory, run};
use std::collections::BTreeMap;

const LIT: fn(u64) -> PlanDim = PlanDim::Literal;

fn shape(axes: &[PlanDim]) -> RowOpDims {
    RowOpDims::runtime(RowOpClass::Generic1D, RowShape::new(axes).unwrap())
}

fn elems(scalar: ScalarType) -> BTreeMap<u32, ScalarType> {
    (0..6).map(|binding| (binding, scalar)).collect()
}

fn operands() -> RowOperands {
    RowOperands {
        input: 0,
        output: 1,
        residual_rhs: None,
        residual_output: None,
        gamma: None,
        beta: None,
        mask: None,
        epsilon: None,
    }
}

/// Every class program of a plan, validated on the target.
fn classes(
    plan: &CollectionKernelPlan,
    operands: &RowOperands,
    scalar: ScalarType,
    target: &Target,
) -> Vec<Program> {
    let programs = lower_row_kernel(
        "k",
        plan,
        operands,
        &elems(scalar),
        target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("a partly literal row plan lowers");
    for program in &programs {
        validate(program, target).unwrap_or_else(|e| panic!("{e:?}"));
    }
    programs
}

/// The `(buffer, axis)` extents a program binds from the call.
fn extents(program: &Program) -> Vec<(String, u8)> {
    program.stages[0]
        .params()
        .iter()
        .filter_map(|param| match param {
            Param::Extent { buffer, axis } => Some((buffer.clone(), *axis)),
            _ => None,
        })
        .collect()
}

fn data(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * 3.0
        })
        .collect()
}

/// Run `program` over `x` (`dims` as the input's shape) with the extents it binds.
fn run_rows(program: &Program, x: &[f32], dims: &[u64], extra: Memory) -> Vec<f32> {
    let mut memory = extra
        .with_buffer("b0", Buffer::from_f32(x))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, x.len()));
    for (buffer, axis) in extents(program) {
        memory = memory.with_extent(&buffer, axis, dims[usize::from(axis)]);
    }
    let execution = run(program, &mut memory).expect("the program runs");
    assert_eq!(execution.fault, None);
    memory.buffer("b1").unwrap().f32s()
}

/// Causal softmax of `x` over `dims`: the last axis is the row, the second to last the query.
fn causal_reference(x: &[f32], dims: &[u64]) -> Vec<f64> {
    let width = usize::try_from(dims[dims.len() - 1]).unwrap();
    let queries = usize::try_from(dims[dims.len() - 2]).unwrap();
    let mut out = vec![0.0; x.len()];
    for (row, values) in x.chunks(width).enumerate() {
        let visible = (row % queries + 1).min(width);
        let top = values[..visible]
            .iter()
            .map(|v| f64::from(*v))
            .fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = values[..visible]
            .iter()
            .map(|v| (f64::from(*v) - top).exp())
            .sum();
        for column in 0..visible {
            out[row * width + column] = (f64::from(values[column]) - top).exp() / total;
        }
    }
    out
}

fn close(got: &[f32], want: &[f64], context: &str) {
    assert_eq!(got.len(), want.len(), "{context}");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (f64::from(*g) - w).abs() <= 1e-5 + 1e-4 * w.abs(),
            "{context} element {k}: got {g}, want {w}"
        );
    }
}

/// A causal softmax over `[4, T, 16]`: the plan states rank three with axis 1 launch-bound, so the
/// program reads one extent (the query axis) and the literal axes are literals.
#[test]
fn causal_softmax_over_a_partly_literal_shape_lowers_and_runs() {
    for (axes, dims_of) in [
        // [4, T, 16]
        (
            vec![LIT(4), PlanDim::Runtime, LIT(16)],
            Box::new(|t: u64| vec![4, t, 16]) as Box<dyn Fn(u64) -> Vec<u64>>,
        ),
        // [T, 16]
        (
            vec![PlanDim::Runtime, LIT(16)],
            Box::new(|t: u64| vec![t, 16]),
        ),
        // [4, T, T]
        (
            vec![LIT(4), PlanDim::Runtime, PlanDim::Runtime],
            Box::new(|t: u64| vec![4, t, t]),
        ),
        // [T, 4, T]
        (
            vec![PlanDim::Runtime, LIT(4), PlanDim::Runtime],
            Box::new(|t: u64| vec![t, 4, t]),
        ),
    ] {
        let plan = CollectionKernelPlan::CausalMaskedSoftmax(CausalMaskedSoftmaxPlan {
            dims: shape(&axes),
            rows: 0,
            cols: 0,
        });
        let runtime_axes: Vec<u8> = axes
            .iter()
            .enumerate()
            .filter(|(_, dim)| dim.is_runtime())
            .map(|(axis, _)| u8::try_from(axis).unwrap())
            .collect();
        for target in [Target::metal(), Target::cranelift()] {
            let programs = classes(&plan, &operands(), ScalarType::F32, &target);
            for program in &programs {
                assert_eq!(
                    extents(program)
                        .iter()
                        .map(|(buffer, axis)| (buffer.as_str(), *axis))
                        .collect::<Vec<_>>(),
                    runtime_axes
                        .iter()
                        .map(|axis| ("b0", *axis))
                        .collect::<Vec<_>>(),
                    "the program binds exactly the plan's run-time axes ({axes:?})"
                );
                // T below and above the literal 16 columns.
                for t in [3_u64, 20] {
                    let dims = dims_of(t);
                    let count = usize::try_from(dims.iter().product::<u64>()).unwrap();
                    let x = data(7 + t, count);
                    let got = run_rows(program, &x, &dims, Memory::new());
                    close(
                        &got,
                        &causal_reference(&x, &dims),
                        &format!("{axes:?} at {dims:?} on {}", target.id),
                    );
                }
            }
        }
    }
}

/// A run-time plan with no axes, or whose causal matrix has one axis, is refused by name.
#[test]
fn a_causal_plan_needs_two_axes() {
    let plan = CollectionKernelPlan::CausalMaskedSoftmax(CausalMaskedSoftmaxPlan {
        dims: shape(&[PlanDim::Runtime]),
        rows: 0,
        cols: 0,
    });
    assert!(matches!(
        row_spec(
            "k",
            &plan,
            &operands(),
            &elems(ScalarType::F32),
            Determinism::Bounded
        ),
        Err(LowerError::Shape { .. })
    ));
}

fn rows_reference(
    x: &[f32],
    gamma: &[f32],
    width: usize,
    epsilon: f64,
    mean_subtracted: bool,
) -> Vec<f64> {
    let mut out = Vec::new();
    for row in x.chunks(width) {
        let mean = if mean_subtracted {
            row.iter().map(|v| f64::from(*v)).sum::<f64>() / width as f64
        } else {
            0.0
        };
        let variance = row
            .iter()
            .map(|v| (f64::from(*v) - mean).powi(2))
            .sum::<f64>()
            / width as f64;
        let scale = 1.0 / (variance + epsilon).sqrt();
        for (column, v) in row.iter().enumerate() {
            out.push((f64::from(*v) - mean) * scale * f64::from(gamma[column]));
        }
    }
    out
}

/// RMS and layer normalization over `[R, 64]`: the width is the literal 64 and the rows launch-bound.
#[test]
fn norms_over_a_run_time_row_count_and_a_literal_width_lower_and_run() {
    let epsilon = PlanEpsilon::F32(1e-5_f32.to_bits());
    let rms = CollectionKernelPlan::RmsNormalization(RmsNormalizationPlan {
        dims: shape(&[PlanDim::Runtime, LIT(64)]),
        axis: 1,
        epsilon,
        width: 64,
    });
    let layer = CollectionKernelPlan::LayerNormalization(LayerNormalizationPlan {
        dims: shape(&[PlanDim::Runtime, LIT(64)]),
        axis: 1,
        epsilon,
    });
    let ops = RowOperands {
        gamma: Some(2),
        epsilon: Some(RowEpsilon::Literal(1e-5)),
        ..operands()
    };
    let gamma = data(11, 64);
    for (plan, mean_subtracted) in [(&rms, false), (&layer, true)] {
        for target in [Target::metal(), Target::cranelift()] {
            for program in &classes(plan, &ops, ScalarType::F32, &target) {
                // Only the row count is launch-bound.
                assert_eq!(extents(program), vec![("b0".to_owned(), 0)]);
                for rows in [1_u64, 5] {
                    let x = data(rows, usize::try_from(rows).unwrap() * 64);
                    let got = run_rows(
                        program,
                        &x,
                        &[rows, 64],
                        Memory::new().with_buffer("b2", Buffer::from_f32(&gamma)),
                    );
                    close(
                        &got,
                        &rows_reference(&x, &gamma, 64, f64::from(1e-5_f32), mean_subtracted),
                        &format!("{} at {rows} rows", target.id),
                    );
                }
            }
        }
    }
}

/// A softmax over `[R, 64]` binds the row count only.
#[test]
fn a_softmax_over_a_literal_width_binds_only_the_run_time_axes() {
    let plan = CollectionKernelPlan::RowSoftmax(RowSoftmaxPlan {
        dims: shape(&[LIT(4), PlanDim::Runtime, LIT(64)]),
        axis: 2,
        batched: None,
    });
    let programs = classes(&plan, &operands(), ScalarType::F32, &Target::metal());
    for program in &programs {
        assert_eq!(extents(program), vec![("b0".to_owned(), 1)]);
    }
    let spec = row_spec(
        "k",
        &plan,
        &operands(),
        &elems(ScalarType::F32),
        Determinism::Bounded,
    )
    .unwrap();
    assert_eq!(spec.width, radix_kir::Size::lit(64));
    assert_eq!(
        spec.rows,
        radix_kir::Size::Mul(
            Box::new(radix_kir::Size::lit(4)),
            Box::new(radix_kir::Size::extent("b0", 1))
        )
    );
}

// ---------------------------------------------------------------------------
// The epsilon
// ---------------------------------------------------------------------------

fn layer(epsilon: PlanEpsilon) -> CollectionKernelPlan {
    CollectionKernelPlan::LayerNormalization(LayerNormalizationPlan {
        dims: shape(&[PlanDim::Runtime, PlanDim::Runtime]),
        axis: 1,
        epsilon,
    })
}

fn literal(value: f64) -> RowOperands {
    RowOperands {
        epsilon: Some(RowEpsilon::Literal(value)),
        ..operands()
    }
}

/// The program computes with the plan's epsilon: an `f64` program keeps the call's value, an `f32`
/// program holds it rounded once to `f32`.
#[test]
fn the_epsilon_is_the_plans_at_the_programs_precision() {
    let exact = 1e-12_f64;
    let spec = |plan, ops: &RowOperands, scalar| {
        row_spec("k", &plan, ops, &elems(scalar), Determinism::Bounded).map(|spec| spec.epsilon)
    };
    assert_eq!(
        spec(
            layer(PlanEpsilon::literal(exact, ComputePrecision::F64)),
            &literal(exact),
            ScalarType::F64
        ),
        Ok(Some(Epsilon::Literal(exact)))
    );
    // An f32 program holds the epsilon rounded once; the spec's value is that rounding.
    let rounded = f64::from(exact as f32);
    assert_ne!(rounded, exact);
    assert_eq!(
        spec(
            layer(PlanEpsilon::literal(exact, ComputePrecision::F32)),
            &literal(exact),
            ScalarType::F32
        ),
        Ok(Some(Epsilon::Literal(rounded)))
    );
    // A literal zero is a literal.
    assert_eq!(
        spec(
            layer(PlanEpsilon::literal(0.0, ComputePrecision::F32)),
            &literal(0.0),
            ScalarType::F32
        ),
        Ok(Some(Epsilon::Literal(0.0)))
    );
    // The plan's precision is the program's.
    for (plan, scalar) in [
        (
            layer(PlanEpsilon::literal(exact, ComputePrecision::F32)),
            ScalarType::F64,
        ),
        (
            layer(PlanEpsilon::literal(exact, ComputePrecision::F64)),
            ScalarType::F32,
        ),
        (
            layer(PlanEpsilon::literal(exact, ComputePrecision::F64)),
            ScalarType::Bf16,
        ),
    ] {
        assert!(matches!(
            spec(plan, &literal(exact), scalar),
            Err(LowerError::Shape { .. })
        ));
    }
    // The call states the plan's value, rounded the same way; another value, a dynamic operand
    // against a literal plan, and a literal against a dynamic plan all disagree.
    for (plan, ops) in [
        (
            layer(PlanEpsilon::literal(exact, ComputePrecision::F64)),
            literal(2.0 * exact),
        ),
        (
            layer(PlanEpsilon::literal(exact, ComputePrecision::F64)),
            RowOperands {
                epsilon: Some(RowEpsilon::Binding(3)),
                ..operands()
            },
        ),
        (layer(PlanEpsilon::Dynamic), literal(exact)),
        (layer(PlanEpsilon::Dynamic), operands()),
    ] {
        assert!(matches!(
            spec(plan, &ops, ScalarType::F64),
            Err(LowerError::Shape { .. })
        ));
    }
    assert_eq!(
        spec(
            layer(PlanEpsilon::Dynamic),
            &RowOperands {
                epsilon: Some(RowEpsilon::Binding(3)),
                ..operands()
            },
            ScalarType::F32
        ),
        Ok(Some(Epsilon::Dynamic))
    );
}

/// The oracle runs an `f64` program with the plan's `f64` epsilon: inputs whose variance is the size
/// of the epsilon make the `f32` rounding of the epsilon visible in the output.
#[test]
fn an_f64_program_computes_with_the_plans_f64_epsilon() {
    let exact = 1e-12_f64;
    let width = 4_usize;
    let x: Vec<f64> = vec![1.0e-6, 2.0e-6, 3.0e-6, 4.0e-6];
    let reference = |epsilon: f64| {
        let mean = x.iter().sum::<f64>() / width as f64;
        let variance = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / width as f64;
        x.iter()
            .map(|v| (v - mean) / (variance + epsilon).sqrt())
            .collect::<Vec<_>>()
    };
    let plan = layer(PlanEpsilon::literal(exact, ComputePrecision::F64));
    let programs = classes(
        &plan,
        &literal(exact),
        ScalarType::F64,
        &Target::cranelift(),
    );
    for program in &programs {
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_bytes(ScalarType::F64, bytes))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F64, width))
            .with_extent("b0", 0, 1)
            .with_extent("b0", 1, 4);
        run(program, &mut memory).expect("the program runs");
        let got: Vec<f64> = memory
            .buffer("b1")
            .unwrap()
            .bytes()
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let want = reference(exact);
        let from_f32 = reference(f64::from(exact as f32));
        for k in 0..width {
            assert!(
                (got[k] - want[k]).abs() < 1e-12 * want[k].abs(),
                "element {k}: got {}, want {}",
                got[k],
                want[k]
            );
        }
        // The epsilon an f32 round of the literal would give is a different result.
        assert!((want[3] - from_f32[3]).abs() > 1e-12 * want[3].abs());
    }
}
