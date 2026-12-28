use radix_kir::{Determinism, KernelTier, ScalarType, Target, validate};
use radix_kir_lower::crux_rows::{self, CruxRowsSpec};
use radix_kir_lower::kernel_plan::{ComputePrecision, PlanEpsilon};
use radix_kir_oracle::{Buffer, Memory, run};

/// The spec the tests share: the default bindings, a literal `1e-7`
/// epsilon in f32, bounded determinism, the default tier.
fn spec() -> CruxRowsSpec {
    CruxRowsSpec {
        name: "crux_rows".into(),
        logits: "logits".into(),
        targets: "targets".into(),
        scratch: "partials".into(),
        output: "output".into(),
        epsilon: PlanEpsilon::literal(1e-7, ComputePrecision::F32),
        determinism: Determinism::Bounded,
        tier: KernelTier::Default,
    }
}

/// The independent log-softmax reference in f64: per row a stable,
/// max-subtracted log-softmax loss, then the mean over the rows.
fn reference(logits: &[f32], targets: &[f32], rows: u32, width: u32) -> f64 {
    let width = width as usize;
    let mut total = 0.0;
    for row in 0..rows as usize {
        let x = &logits[row * width..(row + 1) * width];
        let t = &targets[row * width..(row + 1) * width];
        let max = x
            .iter()
            .copied()
            .map(f64::from)
            .fold(f64::NEG_INFINITY, f64::max);
        let exp: Vec<f64> = x.iter().map(|v| (f64::from(*v) - max).exp()).collect();
        let sum: f64 = exp.iter().sum();
        total += x
            .iter()
            .zip(t)
            .map(|(value, t)| -f64::from(*t) * ((f64::from(*value) - max) - sum.ln()))
            .sum::<f64>();
    }
    total / f64::from(rows)
}

fn memory<'a>(logits: &[f32], targets: &[f32]) -> Memory {
    Memory::new()
        .with_buffer("logits", Buffer::from_f32(logits))
        .with_buffer("targets", Buffer::from_f32(targets))
        .with_buffer("output", Buffer::zeroed(ScalarType::F32, 1))
}

#[test]
fn crux_rows_mean_matches_the_log_softmax_reference() {
    struct Case {
        name: &'static str,
        rows: u32,
        width: u32,
        logits: Vec<f32>,
        targets: Vec<f32>,
        tolerance: f64,
    }
    let cases = [
        // Rank-1: a single row.
        Case {
            name: "rank-1",
            rows: 1,
            width: 4,
            logits: vec![1.0, -2.0, 3.0, 0.5],
            targets: vec![0.25, 0.25, 0.25, 0.25],
            tolerance: 1e-5,
        },
        // Multi-row.
        Case {
            name: "multi-row",
            rows: 3,
            width: 5,
            logits: vec![
                0.1, -1.2, 2.3, -0.4, 1.5, 2.0, 1.0, 0.0, -1.0, 0.5, -3.0, 4.0, -2.0, 3.5, -0.25,
            ],
            targets: vec![
                0.2, 0.2, 0.2, 0.2, 0.2, 0.5, 0.5, 0.0, 0.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.0,
            ],
            tolerance: 1e-5,
        },
        // Extreme logits: the max subtraction must keep the exponentials finite.
        Case {
            name: "extreme-logit",
            rows: 2,
            width: 3,
            logits: vec![1000.0, 999.0, -1000.0, -1000.0, 1000.0, 999.0],
            targets: vec![0.25, 0.25, 0.5, 0.7, 0.2, 0.1],
            tolerance: 2e-4,
        },
        // Masked classes have zero target, even when their probability underflows.
        Case {
            name: "masked-extreme",
            rows: 1,
            width: 3,
            logits: vec![1000.0, -1000.0, -1000.0],
            targets: vec![1.0, 0.0, 0.0],
            tolerance: 1e-6,
        },
        // Finite f32 logits can still overflow their max-subtracted difference.
        Case {
            name: "masked-f32-limit",
            rows: 1,
            width: 3,
            logits: vec![f32::MAX, -f32::MAX, f32::MAX],
            targets: vec![1.0, 0.0, 0.0],
            tolerance: 1e-6,
        },
        // A nonzero fractional target on that overflowing difference: the
        // scaled product is representable, so the loss must stay finite.
        Case {
            name: "fractional-f32-limit",
            rows: 1,
            width: 3,
            logits: vec![f32::MAX, -f32::MAX, f32::MAX],
            targets: vec![0.5, 0.5, 0.0],
            // A relative bound: the f32 loss sits at f32::MAX, one ulp of
            // which is ~2e31, while the defect under test is infinity.
            tolerance: f64::from(f32::MAX) * 1e-6,
        },
        // A target distribution that is not one-hot.
        Case {
            name: "non-one-hot",
            rows: 2,
            width: 4,
            logits: vec![0.5, 1.5, -0.5, 2.0, -1.0, 0.0, 0.25, 1.0],
            targets: vec![0.1, 0.0, 0.65, 0.25, 0.3, 0.3, 0.05, 0.35],
            tolerance: 1e-5,
        },
        // A single-element row.
        Case {
            name: "single-element",
            rows: 1,
            width: 1,
            logits: vec![2.5],
            targets: vec![1.0],
            tolerance: 1e-5,
        },
        // A wider-than-workgroup row.
        Case {
            name: "wide-row",
            rows: 2,
            width: 257,
            logits: (0..514).map(|i| (i % 11) as f32 - 5.0).collect(),
            targets: (0..514)
                .map(|i| if i % 3 == 0 { 0.25 } else { 0.0 })
                .collect(),
            tolerance: 2e-4,
        },
    ];
    for target in [Target::cranelift(), Target::metal()] {
        for case in &cases {
            let program = crux_rows::build(&spec(), case.rows, case.width, &target).unwrap();
            validate(&program, &target).unwrap();
            let mut mem = memory(&case.logits, &case.targets);
            run(&program, &mut mem).unwrap();
            let actual = f64::from(mem.buffer("output").unwrap().f32s()[0]);
            let expected = reference(&case.logits, &case.targets, case.rows, case.width);
            assert!(
                (actual - expected).abs() < case.tolerance,
                "{} on {target:?}: {actual} vs {expected}",
                case.name,
            );
        }
    }
}

#[test]
fn crux_rows_carries_the_parameterized_bindings_tier_and_determinism() {
    let spec = CruxRowsSpec {
        name: "crux_check".into(),
        logits: "scores".into(),
        targets: "labels".into(),
        scratch: "losses".into(),
        output: "total".into(),
        // An f64 plan epsilon is rounded once to the program's f32.
        epsilon: PlanEpsilon::literal(1e-7, ComputePrecision::F64),
        determinism: Determinism::Deterministic,
        tier: KernelTier::Relaxed,
    };
    let target = Target::cranelift();
    let program = crux_rows::build(&spec, 2, 3, &target).unwrap();
    assert_eq!(program.name, "crux_check");
    assert_eq!(program.tier, KernelTier::Relaxed);
    assert_eq!(program.determinism, Determinism::Deterministic);
    assert_eq!(program.scratch.len(), 2);
    assert_eq!(program.scratch[0].name, "losses");
    assert_eq!(program.scratch[0].len, radix_kir::Size::Literal(2));
    assert_eq!(program.stages.len(), 2);
    validate(&program, &target).unwrap();
    let logits = [1.0_f32, 2.0, 3.0, -1.0, 0.5, 2.5];
    let targets = [0.2_f32, 0.3, 0.5, 0.6, 0.4, 0.0];
    let mut mem = Memory::new()
        .with_buffer("scores", Buffer::from_f32(&logits))
        .with_buffer("labels", Buffer::from_f32(&targets))
        .with_buffer("total", Buffer::zeroed(ScalarType::F32, 1));
    run(&program, &mut mem).unwrap();
    let actual = f64::from(mem.buffer("total").unwrap().f32s()[0]);
    let expected = reference(&logits, &targets, 2, 3);
    assert!((actual - expected).abs() < 1e-5, "{actual} vs {expected}");
}

#[test]
fn crux_rows_batch_mean_avoids_overflow() {
    let logits = [f32::MAX, -f32::MAX, f32::MAX, f32::MAX, -f32::MAX, f32::MAX];
    for target in [Target::cranelift(), Target::metal()] {
        let program = crux_rows::build(&spec(), 2, 3, &target).unwrap();
        validate(&program, &target).unwrap();
        for targets in [
            [0.5, 0.5, 0.0, 0.5, 0.5, 0.0],
            [0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        ] {
            let mut mem = memory(&logits, &targets);
            run(&program, &mut mem).unwrap();
            assert_eq!(mem.buffer("output").unwrap().f32s()[0], f32::MAX);
        }
    }
}

#[test]
fn crux_rows_preserve_a_confident_row_tail() {
    // A confident row's whole loss is `ln(1 + tail)`, which the plain
    // logarithm rounds away (`1 + tail` is `1` in f32); only a relative
    // bound can see the tail, so the absolute tolerances above cannot.
    let cases = [
        ([0.0_f32, -40.0], [1.0_f32, 0.0], (-40.0_f64).exp().ln_1p()),
        ([0.0_f32, -20.0], [1.0_f32, 0.0], (-20.0_f64).exp().ln_1p()),
        // Tied maxima: exactly one of them leaves the exponential sum.
        ([0.0_f32, 0.0], [1.0_f32, 0.0], 2.0_f64.ln()),
    ];
    for target in [Target::cranelift(), Target::metal()] {
        for (logits, targets, expected) in cases {
            let program = crux_rows::build(&spec(), 1, 2, &target).unwrap();
            validate(&program, &target).unwrap();
            let mut mem = memory(&logits, &targets);
            run(&program, &mut mem).unwrap();
            let actual = f64::from(mem.buffer("output").unwrap().f32s()[0]);
            assert!(
                (actual - expected).abs() / expected < 1e-6,
                "{target:?}: {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn crux_rows_log1p_preserves_subnormal_and_near_threshold_tails() {
    for target in [Target::cranelift(), Target::metal()] {
        let program = crux_rows::build(&spec(), 1, 2, &target).unwrap();
        for logit in [-103.0_f32, -1.4] {
            let mut mem = memory(&[0.0, logit], &[1.0, 0.0]);
            run(&program, &mut mem).unwrap();
            let actual = mem.buffer("output").unwrap().f32s()[0];
            let expected = f64::from(logit).exp().ln_1p() as f32;
            if logit == -103.0 {
                assert_eq!(actual, expected, "{target:?}: subnormal tail lost");
            } else {
                assert!(
                    actual.to_bits().abs_diff(expected.to_bits()) <= 1,
                    "{target:?}, {logit}: {actual:e} vs {expected:e}"
                );
            }
        }
    }
}

#[test]
fn crux_rows_refuse_an_epsilon_that_is_not_a_finite_positive_literal() {
    let target = Target::cranelift();
    for epsilon in [
        PlanEpsilon::Dynamic,
        PlanEpsilon::F32(0.0_f32.to_bits()),
        PlanEpsilon::F32((-1e-7_f32).to_bits()),
        PlanEpsilon::F32(f32::NAN.to_bits()),
        PlanEpsilon::F32(f32::INFINITY.to_bits()),
        PlanEpsilon::F64(0.0_f64.to_bits()),
        PlanEpsilon::F64((-1e-7_f64).to_bits()),
        PlanEpsilon::F64(f64::INFINITY.to_bits()),
    ] {
        let spec = CruxRowsSpec { epsilon, ..spec() };
        assert!(
            crux_rows::build(&spec, 1, 1, &target).is_err(),
            "{epsilon:?}"
        );
    }
}

#[test]
fn crux_rows_refuse_empty_dimensions() {
    for (rows, width) in [(0, 1), (1, 0), (u32::MAX, u32::MAX)] {
        assert!(crux_rows::build(&spec(), rows, width, &Target::cranelift()).is_err());
    }
}

#[test]
fn crux_rows_respect_target_grid_limit() {
    let target = Target::nvptx_sm80();
    let limit = u32::try_from(target.max_grid[0]).unwrap();
    let program = crux_rows::build(&spec(), limit, 1, &target).unwrap();
    validate(&program, &target).unwrap();
    assert!(matches!(
        crux_rows::build(&spec(), limit + 1, 1, &target),
        Err(radix_kir_lower::LowerError::Shape {
            reason: "cross-entropy row count exceeds the target grid limit",
            ..
        })
    ));

    let mut target = Target::cranelift();
    target.max_grid[0] = 1;
    validate(&crux_rows::build(&spec(), 1, 1, &target).unwrap(), &target).unwrap();
    assert!(crux_rows::build(&spec(), 2, 1, &target).is_err());
}

#[test]
fn crux_rows_gpu_validation_and_wgsl_refusal() {
    for target in [Target::nvptx_sm80(), Target::amdgcn_gfx942()] {
        let program = crux_rows::build(&spec(), 2, 257, &target).unwrap();
        validate(&program, &target).unwrap();
    }
    assert!(crux_rows::build(&spec(), 1, 1, &Target::wgsl()).is_err());
}

#[test]
fn crux_rows_plan_only_lowering_requires_emission_bindings() {
    use radix_kir::KernelTier;
    use radix_kir_lower::kernel_plan::{
        CollectionKernelPlan, ComputePrecision, CruxEntropiaPlan, PlanEpsilon, RowOpDims,
    };
    let plan = CollectionKernelPlan::CruxEntropia(CruxEntropiaPlan {
        dims: RowOpDims::Literal { rows: 2, width: 3 },
        epsilon: PlanEpsilon::literal(1e-7, ComputePrecision::F32),
    });
    let error =
        radix_kir_lower::recipes::lower_plan(&plan, &Target::cranelift(), KernelTier::Default)
            .unwrap_err();
    assert!(matches!(
        error,
        radix_kir_lower::LowerError::NotYet {
            recipe: "crux entropia"
        }
    ));
}

#[test]
fn crux_rows_batch_mean_preserves_subnormal_contributions() {
    let rows = 256;
    let logits = [100.0_f32, 0.0].repeat(rows);
    let targets = [1.0_f32, f32::from_bits(1)].repeat(rows);
    // The confident-class log-softmax tail also contributes exp(-100).
    let expected = ((-100.0_f64).exp().ln_1p() + 100.0 * f64::from(f32::from_bits(1))) as f32;
    for target in [Target::cranelift(), Target::metal()] {
        let program = crux_rows::build(&spec(), rows as u32, 2, &target).unwrap();
        validate(&program, &target).unwrap();
        let mut mem = memory(&logits, &targets);
        run(&program, &mut mem).unwrap();
        assert_eq!(
            mem.buffer("output").unwrap().f32s()[0].to_bits(),
            expected.to_bits(),
            "{target:?}"
        );
    }
}

#[test]
fn crux_rows_metal_handles_large_and_mixed_tail_cases() {
    let target = Target::metal();
    // Matches `large_loss` in `corpus/behavior/cross-entropy-batch-precision/main.fab`.
    let program = crux_rows::build(&spec(), 2, 2, &target).unwrap();
    validate(&program, &target).unwrap();
    let mut mem = memory(&[3.0e38, 0.0, 3.0e38, 0.0], &[0.0, 1.0, 0.0, 1.0]);
    run(&program, &mut mem).unwrap();
    assert_eq!(mem.buffer("output").unwrap().f32s()[0], 3.0e38);

    // Mixed normal/subnormal exponentials around the -80 cutoff.
    let program = crux_rows::build(&spec(), 1, 3, &target).unwrap();
    validate(&program, &target).unwrap();
    let mut mem = memory(&[0.0, -80.0, -90.0], &[1.0, 0.0, 0.0]);
    run(&program, &mut mem).unwrap();
    let actual = f64::from(mem.buffer("output").unwrap().f32s()[0]);
    let expected = ((-80.0_f64).exp() + (-90.0_f64).exp()).ln_1p();
    assert!(
        (actual - expected).abs() / expected < 1e-6,
        "{actual:e} vs {expected:e}"
    );

    // Normal target * normal log_sum whose product is a representable subnormal:
    // 1e-10 * exp(-80) ~= 1.80e-45 -> rounds to f32::from_bits(1).
    let program = crux_rows::build(&spec(), 1, 2, &target).unwrap();
    validate(&program, &target).unwrap();
    let mut mem = memory(&[0.0, -80.0], &[1e-10, 0.0]);
    run(&program, &mut mem).unwrap();
    assert_eq!(
        mem.buffer("output").unwrap().f32s()[0].to_bits(),
        f32::from_bits(1).to_bits(),
        "subnormal product from normal operands must stay nonzero on Metal"
    );

    // Finite loss with tiny target and extreme negative logit must not overflow.
    for (logits, expected) in [
        ([0.0_f32, -3.4e38], (5.4e-20_f64 * 3.4e38_f64) as f32),
        ([3.4e38_f32, -3.4e38], (5.4e-20_f64 * 6.8e38_f64) as f32),
    ] {
        let mut mem = memory(&logits, &[0.0, 5.4e-20]);
        run(&program, &mut mem).unwrap();
        let actual = mem.buffer("output").unwrap().f32s()[0];
        assert!(actual.is_finite(), "{logits:?}: got {actual}");
        assert!(
            ((f64::from(actual) - f64::from(expected)).abs() / f64::from(expected)) < 1e-5,
            "{logits:?}: {actual:e} vs {expected:e}"
        );
    }
}

#[test]
fn crux_rows_batch_mean_clif_execution() {
    use radix_kir::printer::BindingSource;
    use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};
    let target = Target::cranelift();
    for (rows, logits, targets, expected) in [
        (
            256,
            [100.0_f32, 0.0].repeat(256),
            [1.0_f32, f32::from_bits(1)].repeat(256),
            ((-100.0_f64).exp().ln_1p() + 100.0 * f64::from(f32::from_bits(1))) as f32,
        ),
        (
            256,
            [100.0_f32, 0.0].repeat(256),
            [0.0_f32, f32::from_bits(1)].repeat(256),
            f32::from_bits(100),
        ),
        (
            2,
            [f32::MAX, -f32::MAX, f32::MAX].repeat(2),
            [0.5_f32, 0.5, 0.0].repeat(2),
            f32::MAX,
        ),
    ] {
        let program =
            crux_rows::build(&spec(), rows, (logits.len() as u32) / rows, &target).unwrap();
        let mut buffers = std::collections::BTreeMap::from([
            ("logits".to_owned(), logits),
            ("targets".to_owned(), targets),
            ("partials".to_owned(), vec![0.0; rows as usize]),
            ("partials.tiny".to_owned(), vec![0.0; rows as usize]),
            ("output".to_owned(), vec![0.0]),
        ]);
        for stage in 0..2 {
            let compiled = compile_lane_stage(&program, &target, stage).unwrap();
            let args: Vec<_> = compiled
                .stage
                .bindings
                .iter()
                .map(|binding| {
                    let name = match &binding.source {
                        BindingSource::Param(param) => param.name(),
                        BindingSource::Scratch(name) => name,
                        other => panic!("unexpected binding: {other:?}"),
                    };
                    let buf = buffers.get_mut(name).unwrap();
                    PackedArgRepr {
                        read: buf.as_ptr().cast(),
                        scratch: buf.as_mut_ptr().cast(),
                        len: buf.len() * 4,
                        element: 4,
                    }
                })
                .collect();
            let mut status = [0; 4];
            unsafe {
                (compiled.entry())(
                    0,
                    if stage == 0 { u64::from(rows) } else { 1 },
                    args.as_ptr(),
                    args.len(),
                    status.as_mut_ptr(),
                );
            }
            assert_eq!(status[0], 0, "{status:?}");
        }
        assert_eq!(buffers["output"][0], expected);
    }
}
