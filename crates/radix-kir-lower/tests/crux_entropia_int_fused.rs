use radix_kir::{ScalarType, Target, validate};
use radix_kir_lower::crux_entropia_int::{build, build_vjp};
use radix_kir_oracle::{Buffer, Memory, run};

fn execute(
    logits: &[f32],
    ids: &[i32],
    weights: &[f32],
    vjp: bool,
    upstream: f32,
) -> (Vec<f32>, Option<radix_kir_oracle::FaultReport>) {
    let target = Target::cranelift();
    let rows = ids.len() as u32;
    let width = if rows == 0 {
        2
    } else {
        logits.len() as u32 / rows
    };
    let program = if vjp {
        build_vjp(rows, width, ScalarType::I32, true, &target)
    } else {
        build(rows, width, ScalarType::I32, true, &target)
    }
    .unwrap();
    validate(&program, &target).unwrap();
    let mut memory = Memory::new()
        .with_buffer("logits", Buffer::from_f32(logits))
        .with_buffer("ids", Buffer::from_i32(ids))
        .with_buffer("weights", Buffer::from_f32(weights))
        .with_buffer(
            "output",
            Buffer::from_f32(&vec![123.; if vjp { logits.len() } else { 1 }]),
        );
    if vjp {
        memory = memory.with_buffer("upstream", Buffer::from_f32(&[upstream]));
    }
    let execution = run(&program, &mut memory).unwrap();
    (memory.buffer("output").unwrap().f32s(), execution.fault)
}

#[test]
fn integer_cross_entropy_fused_masked_and_finite_difference() {
    let logits = [
        1000.,
        999.,
        998.,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -1000.,
        -1002.,
        -1001.,
    ];
    let ids = [0, -1, 2];
    let weights = [1., 0., 3.];
    let (loss, fault) = execute(&logits, &ids, &weights, false, 1.);
    assert!(fault.is_none());
    let expected = ((1. + (-1_f32).exp() + (-2_f32).exp()).ln()
        + 3. * (1. + (1. + (-1_f32).exp() + (-2_f32).exp()).ln()))
        / 4.;
    assert!((loss[0] - expected).abs() < 1e-6, "{loss:?} {expected}");
    let (gradient, fault) = execute(&logits, &ids, &weights, true, 2.5);
    assert!(fault.is_none());
    assert_eq!(&gradient[3..6], &[0., 0., 0.]);
    let denom = 1. + (-1_f32).exp() + (-2_f32).exp();
    let expected_grad = [
        2.5 * (1. / denom - 1.) / 4.,
        2.5 * (-1_f32).exp() / denom / 4.,
        2.5 * (-2_f32).exp() / denom / 4.,
        2.5 * 3. / denom / 4.,
        2.5 * 3. * (-2_f32).exp() / denom / 4.,
        2.5 * 3. * ((-1_f32).exp() / denom - 1.) / 4.,
    ];
    for (i, expected) in [0, 1, 2, 6, 7, 8].into_iter().zip(expected_grad) {
        assert!(
            (gradient[i] - expected).abs() < 1e-6,
            "{i}: {} {expected}",
            gradient[i]
        );
    }
    for i in [0, 1, 2, 6, 7, 8] {
        let mut plus = logits;
        let mut minus = logits;
        plus[i] += 0.01;
        minus[i] -= 0.01;
        let p = execute(&plus, &ids, &weights, false, 1.).0[0];
        let m = execute(&minus, &ids, &weights, false, 1.).0[0];
        let finite = (p - m) / (plus[i] - minus[i]) * 2.5;
        assert!(
            (gradient[i] - finite).abs() < 0.002,
            "{i}: {} {finite}",
            gradient[i]
        );
    }
}

#[test]
fn integer_cross_entropy_fused_faults() {
    for vjp in [false, true] {
        for (logits, ids, weights, code) in [
            (
                vec![f32::NAN, f32::INFINITY],
                vec![-1],
                vec![0.],
                radix_kir::FAULT_FATAL_CROSS_ENTROPY_ZERO_WEIGHT,
            ),
            (
                vec![1., 2.],
                vec![-1],
                vec![1.],
                radix_kir::FAULT_FATAL_BOUNDS,
            ),
            (
                vec![1., 2.],
                vec![0],
                vec![-1.],
                radix_kir::FAULT_FATAL_ARITHMETIC,
            ),
            (
                vec![1., 2.],
                vec![0],
                vec![f32::INFINITY],
                radix_kir::FAULT_FATAL_ARITHMETIC,
            ),
            (
                vec![1., 2., 1., 2.],
                vec![0, 0],
                vec![f32::MAX, f32::MAX],
                radix_kir::FAULT_FATAL_ARITHMETIC,
            ),
            (
                vec![],
                vec![],
                vec![],
                radix_kir::FAULT_FATAL_CROSS_ENTROPY_ZERO_WEIGHT,
            ),
        ] {
            let (_, fault) = execute(&logits, &ids, &weights, vjp, 1.);
            assert!(
                matches!(fault.unwrap().kind, radix_kir_oracle::FaultKind::Explicit { code: actual, .. } if actual == code)
            );
        }
    }
}

/// A nonempty batch with zero classes is well shaped and reaches the kernel's
/// faults: with no class in range, an active row's ID is out of range, while
/// all-zero weights report a zero total before any ID is consulted.
#[test]
fn integer_cross_entropy_fused_zero_classes_faults() {
    for vjp in [false, true] {
        let (_, fault) = execute(&[], &[0, 1], &[1., 1.], vjp, 1.);
        assert!(matches!(
            fault.unwrap().kind,
            radix_kir_oracle::FaultKind::Explicit { code: actual, .. }
                if actual == radix_kir::FAULT_FATAL_BOUNDS
        ));
        let (_, fault) = execute(&[], &[-1, 7], &[0., 0.], vjp, 1.);
        assert!(matches!(
            fault.unwrap().kind,
            radix_kir_oracle::FaultKind::Explicit { code: actual, .. }
                if actual == radix_kir::FAULT_FATAL_CROSS_ENTROPY_ZERO_WEIGHT
        ));
    }
}

#[test]
fn integer_cross_entropy_fused_unweighted_and_device_targets() {
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        for ty in [ScalarType::I32, ScalarType::U32] {
            for weighted in [false, true] {
                for vjp in [false, true] {
                    let p = if vjp {
                        build_vjp(2, 2, ty, weighted, &target)
                    } else {
                        build(2, 2, ty, weighted, &target)
                    }
                    .unwrap();
                    validate(&p, &target).unwrap();
                }
            }
        }
    }
    let target = Target::cranelift();
    for vjp in [false, true] {
        let p = if vjp {
            build_vjp(1, 2, ScalarType::U32, false, &target)
        } else {
            build(1, 2, ScalarType::U32, false, &target)
        }
        .unwrap();
        validate(&p, &target).unwrap();
        let mut m = Memory::new()
            .with_buffer("logits", Buffer::from_f32(&[1000., -1000.]))
            .with_buffer("ids", Buffer::from_u32(&[1]))
            .with_buffer(
                "output",
                Buffer::zeroed(ScalarType::F32, if vjp { 2 } else { 1 }),
            );
        if vjp {
            m = m.with_buffer("upstream", Buffer::from_f32(&[3.]));
        }
        assert!(run(&p, &mut m).unwrap().fault.is_none());
        assert_eq!(
            m.buffer("output").unwrap().f32s(),
            if vjp { vec![3., -3.] } else { vec![2000.] }
        );
    }
}

#[test]
fn integer_cross_entropy_fused_clif_execution() {
    use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};
    let target = Target::cranelift();
    let logits = [1_f32, 0., f32::NAN, f32::INFINITY];
    let ids = [0_i32, -1];
    let weights = [2_f32, 0.];
    let upstream = [2_f32];
    for vjp in [false, true] {
        let p = if vjp {
            build_vjp(2, 2, ScalarType::I32, true, &target)
        } else {
            build(2, 2, ScalarType::I32, true, &target)
        }
        .unwrap();
        let compiled = compile_lane_stage(&p, &target, 0).unwrap();
        let mut output = vec![99_f32; if vjp { 4 } else { 1 }];
        let read = |ptr: *const u8, len: usize| PackedArgRepr {
            read: ptr,
            scratch: std::ptr::null_mut(),
            len,
            element: 0,
        };
        let mut args = vec![
            read(logits.as_ptr().cast(), std::mem::size_of_val(&logits)),
            read(ids.as_ptr().cast(), std::mem::size_of_val(&ids)),
            read(weights.as_ptr().cast(), std::mem::size_of_val(&weights)),
        ];
        if vjp {
            args.push(read(
                upstream.as_ptr().cast(),
                std::mem::size_of_val(&upstream),
            ));
        }
        args.push(PackedArgRepr {
            read: output.as_ptr().cast(),
            scratch: output.as_mut_ptr().cast(),
            len: output.len() * 4,
            element: 4,
        });
        let mut status = [0; 4];
        unsafe {
            (compiled.entry())(0, 1, args.as_ptr(), args.len(), status.as_mut_ptr());
        }
        assert_eq!(status[0], 0, "{status:?}");
        if vjp {
            let expected = 2. / (1. + 1_f32.exp());
            assert!((output[0] + expected).abs() < 1e-6);
            assert!((output[1] - expected).abs() < 1e-6);
            assert_eq!(&output[2..], &[0., 0.]);
        } else {
            assert!((output[0] - (1. + (-1_f32).exp()).ln()).abs() < 1e-6);
        }
    }
}

#[test]
fn integer_cross_entropy_fused_extreme_weight_loss() {
    for (logits, weights, expected) in [
        ([1e30, 0., 0., -100.], [1e-30, 1e30], 1e-30_f32),
        ([1e30, 0., 0., -100.], [1e30, 1e30], 5e29_f32),
        ([1e30, 0., 0., -100.], [1e-30, 1e-30], 5e29_f32),
    ] {
        let (loss, fault) = execute(&logits, &[1, 0], &weights, false, 1.);
        assert!(fault.is_none());
        assert!(
            loss[0].is_finite() && (loss[0] / expected - 1.).abs() < 1e-6,
            "{loss:?} expected {expected}"
        );
    }
}

/// Independent higher-precision reference for the fused VJP.
fn vjp_oracle(logits: &[f32], ids: &[i32], weights: &[f32], upstream: f64) -> Vec<f64> {
    let width = logits.len() / ids.len();
    let total: f64 = weights.iter().map(|w| f64::from(*w)).sum();
    let mut out = vec![0.0; logits.len()];
    for (row, id) in ids.iter().enumerate() {
        let weight = f64::from(weights[row]);
        if weight == 0.0 {
            continue;
        }
        let base = row * width;
        let shift = logits[base..base + width]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, |a, b| a.max(f64::from(b)));
        let sum: f64 = logits[base..base + width]
            .iter()
            .map(|x| (f64::from(*x) - shift).exp())
            .sum();
        for col in 0..width {
            let exponential = (f64::from(logits[base + col]) - shift).exp();
            // Form the target derivative from the other classes, avoiding
            // cancellation even when the true derivative is below f64 epsilon.
            let derivative = if col as i32 == *id {
                -logits[base..base + width]
                    .iter()
                    .enumerate()
                    .filter(|(other, _)| *other != col)
                    .map(|(_, x)| (f64::from(*x) - shift).exp())
                    .sum::<f64>()
                    / sum
            } else {
                exponential / sum
            };
            out[base + col] = derivative * weight / total * upstream;
        }
    }
    out
}

#[test]
fn integer_cross_entropy_fused_extreme_weight_vjp() {
    for (logits, ids, weights, upstream) in [
        // Reported case: 1e-30 / 1e30 underflows in f32 before the upstream
        // gradient is applied, though the final row gradient is representable.
        ([0_f32, 0., 0., 0.], [0_i32, 0], [1e-30_f32, 1e30], 1e30_f32),
        // Neighbor: applying upstream before the total would overflow.
        ([0., 0., 0., 0.], [0, 0], [1e30, 1e30], 1e30),
        // Neighbor: total below one, where dividing first stays safe.
        ([0., 0., 0., 0.], [0, 0], [1e-30, 1e-30], 1e30),
        // Neighbor: upstream near the f32 ceiling on both weight scales.
        ([0., 0., 0., 0.], [0, 0], [1e-30, 1e30], f32::MAX),
        // Subnormal row weight: scaling the softmax term by the weight (or
        // the pre-divided ratio) before the upstream gradient rounds the row
        // gradient to zero, though the complete gradient is representable.
        ([0., 0., 0., 0.], [0, 0], [f32::from_bits(1), 1.0], f32::MAX),
        // Fallback neighbor: a total at the f32 ceiling makes the ratio
        // subnormal, and value * scale would round to zero before upstream.
        ([0., 50., 0., 50.], [1, 0], [2., f32::MAX], f32::MAX),
        // Masked row writes exact zeros, the extreme row keeps its gradient.
        ([0., 0., 0., 0.], [-1, 0], [0., 1e30], 1e30),
    ] {
        let expected = vjp_oracle(&logits, &ids, &weights, f64::from(upstream));
        let (gradient, fault) = execute(&logits, &ids, &weights, true, upstream);
        assert!(fault.is_none());
        for (i, expected) in expected.iter().enumerate() {
            let actual = gradient[i];
            assert!(actual.is_finite(), "{i}: {actual}");
            if *expected == 0.0 {
                assert_eq!(actual, 0., "{i}");
            } else {
                assert!(
                    (f64::from(actual) / expected - 1.).abs() < 1e-5,
                    "{i}: {actual} expected {expected} ({weights:?} {upstream})"
                );
            }
        }
    }
}

#[test]
fn integer_cross_entropy_fused_extreme_weight_vjp_clif() {
    use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};
    let target = Target::cranelift();
    let p = build_vjp(2, 2, ScalarType::I32, true, &target).unwrap();
    validate(&p, &target).unwrap();
    let compiled = compile_lane_stage(&p, &target, 0).unwrap();
    for (logits, ids, weights, upstream) in [
        ([0_f32, 0., 0., 0.], [0_i32, 0], [1e-30_f32, 1e30], 1e30_f32),
        // Subnormal row weight under the f32 ceiling upstream.
        (
            [0_f32, 0., 0., 0.],
            [0_i32, 0],
            [f32::from_bits(1), 1.0],
            f32::MAX,
        ),
    ] {
        let mut output = vec![99_f32; logits.len()];
        let read = |ptr: *const u8, len: usize| PackedArgRepr {
            read: ptr,
            scratch: std::ptr::null_mut(),
            len,
            element: 0,
        };
        let args = vec![
            read(logits.as_ptr().cast(), std::mem::size_of_val(&logits)),
            read(ids.as_ptr().cast(), std::mem::size_of_val(&ids)),
            read(weights.as_ptr().cast(), std::mem::size_of_val(&weights)),
            read(
                std::slice::from_ref(&upstream).as_ptr().cast(),
                std::mem::size_of_val(&upstream),
            ),
            PackedArgRepr {
                read: output.as_ptr().cast(),
                scratch: output.as_mut_ptr().cast(),
                len: output.len() * 4,
                element: 4,
            },
        ];
        let mut status = [0; 4];
        unsafe {
            (compiled.entry())(0, 1, args.as_ptr(), args.len(), status.as_mut_ptr());
        }
        assert_eq!(status[0], 0, "{status:?}");
        let expected = vjp_oracle(&logits, &ids, &weights, f64::from(upstream));
        for (i, expected) in expected.iter().enumerate() {
            assert!(
                (f64::from(output[i]) / expected - 1.).abs() < 1e-5,
                "{i}: {} expected {expected}",
                output[i]
            );
        }
    }
}

#[test]
fn integer_cross_entropy_fused_vjp_preserves_tiny_weight_with_large_upstream() {
    use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};

    let target = Target::cranelift();
    let program = build_vjp(2, 2, ScalarType::I32, true, &target).unwrap();
    validate(&program, &target).unwrap();
    let compiled = compile_lane_stage(&program, &target, 0).unwrap();
    let logits = [0_f32; 4];
    let ids = [0_i32, 1];
    for (weights, upstream, expected) in [
        (
            [1e-30_f32, 1e30],
            1e30_f32,
            [-5e-31_f32, 5e-31, 5e29, -5e29],
        ),
        (
            [1e-30_f32, 1e30],
            -1e30_f32,
            [5e-31_f32, -5e-31, -5e29, 5e29],
        ),
        (
            [1e30_f32, 1e30],
            1e30_f32,
            [-2.5e29_f32, 2.5e29, 2.5e29, -2.5e29],
        ),
        (
            [1e-30_f32, 1e-30],
            1e30_f32,
            [-2.5e29_f32, 2.5e29, 2.5e29, -2.5e29],
        ),
        ([0.25_f32, 0.75], 4_f32, [-0.5_f32, 0.5, 1.5, -1.5]),
        ([1e-30_f32, 3e-30], 4_f32, [-0.5_f32, 0.5, 1.5, -1.5]),
    ] {
        let (oracle, fault) = execute(&logits, &ids, &weights, true, upstream);
        assert!(fault.is_none());
        let mut native = [123_f32; 4];
        let read = |ptr: *const u8, len: usize| PackedArgRepr {
            read: ptr,
            scratch: std::ptr::null_mut(),
            len,
            element: 0,
        };
        let args = [
            read(logits.as_ptr().cast(), std::mem::size_of_val(&logits)),
            read(ids.as_ptr().cast(), std::mem::size_of_val(&ids)),
            read(weights.as_ptr().cast(), std::mem::size_of_val(&weights)),
            read(
                (&upstream as *const f32).cast(),
                std::mem::size_of_val(&upstream),
            ),
            PackedArgRepr {
                read: native.as_ptr().cast(),
                scratch: native.as_mut_ptr().cast(),
                len: std::mem::size_of_val(&native),
                element: 4,
            },
        ];
        let mut status = [0; 4];
        unsafe {
            (compiled.entry())(0, 1, args.as_ptr(), args.len(), status.as_mut_ptr());
        }
        assert_eq!(status[0], 0, "{status:?}");
        for (index, expected) in expected.into_iter().enumerate() {
            for actual in [oracle[index], native[index]] {
                assert!(
                    actual.is_finite() && (actual / expected - 1.).abs() < 1e-6,
                    "index {index}: {actual} expected {expected}"
                );
            }
        }
    }
}

#[test]
fn integer_cross_entropy_fused_small_loss_and_target_gradient() {
    use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};

    // Include both sides of the small-residual cutoff as well as a case
    // where 1 + exp(-20) rounds to 1 in f32.
    let target = Target::cranelift();
    for (logits, id) in [
        ([20_f32, 0.], 0_i32),
        ([0., 20.], 1),
        ([20., 0.], 1),
        ([0., -9.], 0),
        ([0., -4.61], 0),
        ([0., -4.6], 0),
    ] {
        let gap = (f64::from(logits[0]) - f64::from(logits[1])).abs();
        let x = (-gap).exp();
        let loss_expected = if logits[id as usize] < logits[1 - id as usize] {
            gap + x.ln_1p()
        } else {
            x.ln_1p()
        };
        let small = x / (1. + x);
        let expected = if id == 0 {
            [-small, small]
        } else if logits[1] == 20. {
            [small, -small]
        } else {
            [1. - small, -(1. - small)]
        };
        for vjp in [false, true] {
            let program = if vjp {
                build_vjp(1, 2, ScalarType::I32, true, &target)
            } else {
                build(1, 2, ScalarType::I32, true, &target)
            }
            .unwrap();
            validate(&program, &target).unwrap();
            let ids = [id];
            let weights = [1_f32];
            let upstream = [1_f32];
            let mut output = [123_f32; 2];
            let read = |ptr: *const u8, len: usize| PackedArgRepr {
                read: ptr,
                scratch: std::ptr::null_mut(),
                len,
                element: 0,
            };
            let mut args = vec![
                read(logits.as_ptr().cast(), std::mem::size_of_val(&logits)),
                read(ids.as_ptr().cast(), std::mem::size_of_val(&ids)),
                read(weights.as_ptr().cast(), std::mem::size_of_val(&weights)),
            ];
            if vjp {
                args.push(read(
                    upstream.as_ptr().cast(),
                    std::mem::size_of_val(&upstream),
                ));
            }
            args.push(PackedArgRepr {
                read: output.as_ptr().cast(),
                scratch: output.as_mut_ptr().cast(),
                len: if vjp { 8 } else { 4 },
                element: 4,
            });
            let compiled = compile_lane_stage(&program, &target, 0).unwrap();
            let mut status = [0; 4];
            unsafe {
                (compiled.entry())(0, 1, args.as_ptr(), args.len(), status.as_mut_ptr());
            }
            assert_eq!(status[0], 0, "{status:?}");
            let (oracle, fault) = execute(&logits, &ids, &weights, vjp, 1.);
            assert!(fault.is_none());
            let reference: &[f64] = if vjp {
                &expected
            } else {
                std::slice::from_ref(&loss_expected)
            };
            for (i, expected) in reference.iter().enumerate() {
                for actual in [output[i], oracle[i]] {
                    assert!(
                        actual.is_finite() && (f64::from(actual) / expected - 1.).abs() < 1e-5,
                        "{logits:?} {id} {i}: {actual} expected {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn integer_cross_entropy_fused_small_terms_survive_online_rescaling() {
    // Moving the maximum during the online pass must rescale the separately
    // accumulated non-target terms. No rounded (1 - probability) oracle.
    for (logits, id) in [
        ([-2_f32, 20., 0.], 1_i32),
        ([20., -2., 0.], 0),
        ([0., -2., 20.], 2),
    ] {
        let residual = (-20_f64).exp() + (-22_f64).exp();
        let expected_loss = residual.ln_1p();
        let expected_grad = -residual / (1. + residual);
        let (loss, fault) = execute(&logits, &[id], &[1.], false, 1.);
        assert!(fault.is_none());
        assert!(
            loss[0].is_finite() && (f64::from(loss[0]) / expected_loss - 1.).abs() < 1e-5,
            "{logits:?}: {} expected {expected_loss}",
            loss[0]
        );
        let (gradient, fault) = execute(&logits, &[id], &[1.], true, 1.);
        assert!(fault.is_none());
        let actual = gradient[id as usize];
        assert!(
            actual.is_finite() && (f64::from(actual) / expected_grad - 1.).abs() < 1e-5,
            "{logits:?}: {actual} expected {expected_grad}"
        );
    }
}

#[test]
fn integer_cross_entropy_fused_vjp_scales_before_softmax_underflow() {
    use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};

    // A very small but representable exponential divided by a large softmax
    // sum loses most of its bits. The upstream cotangent restores its scale.
    let target = Target::cranelift();
    let mut logits = [0_f32; 128];
    logits[127] = -98.;
    let ids = [0_i32];
    let weights = [1_f32];
    let upstream = [f32::MAX];
    let expected = (-98_f64).exp() / (127. + (-98_f64).exp()) * f64::from(upstream[0]);
    let (oracle, fault) = execute(&logits, &ids, &weights, true, upstream[0]);
    assert!(fault.is_none());
    let program = build_vjp(1, 128, ScalarType::I32, true, &target).unwrap();
    validate(&program, &target).unwrap();
    let compiled = compile_lane_stage(&program, &target, 0).unwrap();
    let mut output = [123_f32; 128];
    let read = |ptr: *const u8, len: usize| PackedArgRepr {
        read: ptr,
        scratch: std::ptr::null_mut(),
        len,
        element: 0,
    };
    let args = [
        read(logits.as_ptr().cast(), std::mem::size_of_val(&logits)),
        read(ids.as_ptr().cast(), std::mem::size_of_val(&ids)),
        read(weights.as_ptr().cast(), std::mem::size_of_val(&weights)),
        read(upstream.as_ptr().cast(), std::mem::size_of_val(&upstream)),
        PackedArgRepr {
            read: output.as_ptr().cast(),
            scratch: output.as_mut_ptr().cast(),
            len: std::mem::size_of_val(&output),
            element: 4,
        },
    ];
    let mut status = [0; 4];
    unsafe {
        (compiled.entry())(0, 1, args.as_ptr(), args.len(), status.as_mut_ptr());
    }
    assert_eq!(status[0], 0, "{status:?}");
    for actual in [oracle[127], output[127]] {
        assert!(
            actual.is_finite() && (f64::from(actual) / expected - 1.).abs() < 0.01,
            "{actual} expected {expected}"
        );
    }
    // A target numerator greater than one takes the overflow-safe branch.
    let target_expected = -(126. + (-98_f64).exp()) / 127. * f64::from(upstream[0]);
    for actual in [oracle[0], output[0]] {
        assert!(
            actual.is_finite() && (f64::from(actual) / target_expected - 1.).abs() < 1e-6,
            "{actual} expected {target_expected}"
        );
    }
}
