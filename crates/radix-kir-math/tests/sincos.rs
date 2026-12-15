//! Shared-reduction sine/cosine programs agree bitwise with each single result.

mod common;

use radix_kir_math::{circular, eval::Evaluator, f32, ir::Op};

#[test]
fn sincos_matches_single_outputs_and_shares_reduction() {
    let mut eval = Evaluator::new();
    for (pair, sin, cos) in [
        (f32::sincos(), f32::sin(), f32::cos()),
        (circular::sincos(), circular::sin(), circular::cos()),
    ] {
        assert_eq!(pair.outputs.len(), 2);
        assert_eq!(
            pair.ops
                .iter()
                .filter(|op| matches!(op, Op::Guard(..)))
                .count(),
            1
        );
        assert!(pair.ops.len() < sin.ops.len() + cos.ops.len());
        let inputs: Vec<u64> = if pair.inputs[0] == radix_kir_math::Ty::F32 {
            [
                0.0f32,
                -0.0,
                1.0,
                -1.0,
                std::f32::consts::FRAC_PI_2,
                1e30,
                f32::MAX,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
            ]
            .into_iter()
            .map(|x| u64::from(x.to_bits()))
            .collect()
        } else {
            [
                0.0f64,
                -0.0,
                1.0,
                -1.0,
                std::f64::consts::FRAC_PI_2,
                1e300,
                f64::MAX,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
            ]
            .into_iter()
            .map(f64::to_bits)
            .collect()
        };
        for x in inputs {
            let got = eval.run(&pair, &[x]);
            assert_eq!(got[0], eval.run(&sin, &[x])[0]);
            assert_eq!(got[1], eval.run(&cos, &[x])[0]);
        }
    }
}

#[test]
fn sincos_f32_only_matches_reference() {
    let prog = f32::sincos_f32_only();
    assert!(!prog.tys.contains(&radix_kir_math::Ty::F64));
    let mut eval = Evaluator::new();
    let mut seed = 1u32;
    for _ in 0..500_000 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let x = f32::from_bits(seed);
        if !x.is_finite() {
            continue;
        }
        let got = eval.run(&prog, &[u64::from(seed)]);
        for (actual, expected) in got
            .into_iter()
            .map(|v| f32::from_bits(v as u32))
            .zip([f64::from(x).sin(), f64::from(x).cos()])
        {
            let error = common::error_ulps(actual, expected);
            assert!(
                error <= 2.0,
                "x={x:e} actual={actual:e} expected={expected:e} error={error} ulps"
            );
        }
    }
}

#[test]
fn sincos_f32_only_special_and_boundaries() {
    let prog = f32::sincos_f32_only();
    let mut eval = Evaluator::new();
    for x in [0.0f32, -0.0] {
        let pair = eval.run(&prog, &[u64::from(x.to_bits())]);
        assert_eq!(pair[0], u64::from(x.to_bits()));
        assert_eq!(pair[1], u64::from(1.0f32.to_bits()));
    }
    for x in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let pair = eval.run(&prog, &[u64::from(x.to_bits())]);
        assert!(
            pair.into_iter()
                .all(|word| f32::from_bits(word as u32).is_nan())
        );
    }
    for x in [
        std::f32::consts::FRAC_PI_2,
        std::f32::consts::PI,
        131_072.0,
        f32::MAX,
    ] {
        for bits in [x.to_bits() - 1, x.to_bits(), x.to_bits() + 1] {
            let x = f32::from_bits(bits);
            if !x.is_finite() {
                continue;
            }
            let pair = eval.run(&prog, &[u64::from(bits)]);
            for (actual, want) in pair
                .into_iter()
                .map(|v| f32::from_bits(v as u32))
                .zip([f64::from(x).sin(), f64::from(x).cos()])
            {
                let error = common::error_ulps(actual, want);
                assert!(error <= 2.0, "x={x} error={error} ulps");
            }
        }
    }
}
