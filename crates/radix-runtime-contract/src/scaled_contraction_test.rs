use super::{
    ERR_SCALED_CONTRACTION_BOUNDS, ERR_SCALED_CONTRACTION_GROUPS, ERR_SCALED_CONTRACTION_SHAPE,
    QUOTIENT_GROUP_WIDTH, ScaledContractionPlan, ScaledFloatPrecision, ScaledOrientationCode,
    execute_scaled_contraction_into,
};

/// Independent dequantize-then-contract reference oracle used only by tests to
/// verify the fused accumulation loop produces exact reference values.
fn reference_contract(
    orientation: ScaledOrientationCode,
    n_dim: usize,
    k_dim: usize,
    g_dim: usize,
    weights: &[f64],
    scales: &[f64],
    biases: Option<&[f64]>,
    peer_shape: &[usize],
    peer: &[f64],
    precision: ScaledFloatPrecision,
) -> Vec<f64> {
    let gw = k_dim / g_dim;
    let dequant = |n: usize, k: usize| {
        let g = k / gw;
        let base = precision.convert_weight(weights[n * k_dim + k]) * scales[n * g_dim + g];
        match biases {
            Some(b) => base + b[n * g_dim + g],
            None => base,
        }
    };
    match (orientation, peer_shape) {
        (ScaledOrientationCode::Left, &[_]) => (0..n_dim)
            .map(|n| (0..k_dim).map(|k| dequant(n, k) * peer[k]).sum())
            .collect(),
        (ScaledOrientationCode::Left, &[_, p_dim]) => {
            let mut out = vec![0.0; n_dim * p_dim];
            for n in 0..n_dim {
                for p in 0..p_dim {
                    let mut acc = 0.0;
                    for k in 0..k_dim {
                        acc += dequant(n, k) * peer[k * p_dim + p];
                    }
                    out[n * p_dim + p] = acc;
                }
            }
            out
        }
        (ScaledOrientationCode::TransposedLeft, &[_]) => (0..k_dim)
            .map(|k| (0..n_dim).map(|n| dequant(n, k) * peer[n]).sum())
            .collect(),
        (ScaledOrientationCode::TransposedLeft, &[_, p_dim]) => {
            let mut out = vec![0.0; k_dim * p_dim];
            for k in 0..k_dim {
                for p in 0..p_dim {
                    let mut acc = 0.0;
                    for n in 0..n_dim {
                        acc += dequant(n, k) * peer[n * p_dim + p];
                    }
                    out[k * p_dim + p] = acc;
                }
            }
            out
        }
        (ScaledOrientationCode::TransposedRight, &[_]) => (0..n_dim)
            .map(|n| (0..k_dim).map(|k| peer[k] * dequant(n, k)).sum())
            .collect(),
        (ScaledOrientationCode::TransposedRight, &[m_dim, _]) => {
            let mut out = vec![0.0; m_dim * n_dim];
            for m in 0..m_dim {
                for n in 0..n_dim {
                    let mut acc = 0.0;
                    for k in 0..k_dim {
                        acc += peer[m * k_dim + k] * dequant(n, k);
                    }
                    out[m * n_dim + n] = acc;
                }
            }
            out
        }
        (ScaledOrientationCode::UntransposedRight, &[_]) => (0..k_dim)
            .map(|k| (0..n_dim).map(|n| peer[n] * dequant(n, k)).sum())
            .collect(),
        (ScaledOrientationCode::UntransposedRight, &[m_dim, _]) => {
            let mut out = vec![0.0; m_dim * k_dim];
            for m in 0..m_dim {
                for k in 0..k_dim {
                    let mut acc = 0.0;
                    for n in 0..n_dim {
                        acc += peer[m * n_dim + n] * dequant(n, k);
                    }
                    out[m * k_dim + k] = acc;
                }
            }
            out
        }
        _ => unreachable!("test peer shape must be rank 1 or rank 2"),
    }
}

#[test]
fn scaled_contraction_matches_literal_groups_execute_fixture() {
    // Matches `corpus/behavior/scaled-contraction/literal-groups-execute/main.fab`.
    let weights: [i8; 8] = [1, 2, 3, 4, -1, 2, -3, 4];
    let scales: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
    let biases: [f32; 4] = [1.0, -1.0, 2.0, -2.0];
    let peer: [f32; 4] = [1.0, 2.0, 3.0, 4.0];

    let plan_plain = ScaledContractionPlan::validate(
        ScaledOrientationCode::Left,
        &[2, 4],
        &[2, 2],
        None,
        &[4],
        2,
        2,
    )
    .expect("valid plain plan");
    assert_eq!(plan_plain.output_shape(), vec![2]);
    let mut out_plain = vec![0.0; plan_plain.out_len];
    execute_scaled_contraction_into(
        &plan_plain,
        ScaledFloatPrecision::F32,
        &mut out_plain,
        |n, k| Some(f64::from(weights[n * 4 + k])),
        |n, g| Some(f64::from(scales[n * 2 + g])),
        Option::<fn(usize, usize) -> Option<f64>>::None,
        |k, _| Some(f64::from(peer[k])),
    )
    .expect("plain execution");
    assert_eq!(out_plain, vec![55.0, 37.0]);

    let plan_biased = ScaledContractionPlan::validate(
        ScaledOrientationCode::Left,
        &[2, 4],
        &[2, 2],
        Some(&[2, 2]),
        &[4],
        2,
        2,
    )
    .expect("valid biased plan");
    let mut out_biased = vec![0.0; plan_biased.out_len];
    execute_scaled_contraction_into(
        &plan_biased,
        ScaledFloatPrecision::F32,
        &mut out_biased,
        |n, k| Some(f64::from(weights[n * 4 + k])),
        |n, g| Some(f64::from(scales[n * 2 + g])),
        Some(|n, g| Some(f64::from(biases[n * 2 + g]))),
        |k, _| Some(f64::from(peer[k])),
    )
    .expect("biased execution");
    assert_eq!(out_biased, vec![51.0, 29.0]);
}

#[test]
fn scaled_contraction_all_four_orientations_non_square_gemv_and_gemm() {
    // All extents distinct: N = 2, K = 6, G = 3 (group_width = 2), P = 3, M = 5.
    let n_dim = 2;
    let k_dim = 6;
    let g_dim = 3;
    let weights_i8: [i8; 12] = [-7, 2, -5, 4, 3, -1, 6, -3, 1, -8, 5, 2];
    let weights_f64: Vec<f64> = weights_i8.iter().map(|&w| f64::from(w)).collect();
    let scales: [f64; 6] = [0.5, -1.25, 2.0, -0.75, 1.5, 0.25];
    let biases: [f64; 6] = [0.25, -0.5, 1.0, -1.5, 0.75, -0.25];

    let orientations = [
        ScaledOrientationCode::Left,
        ScaledOrientationCode::TransposedLeft,
        ScaledOrientationCode::TransposedRight,
        ScaledOrientationCode::UntransposedRight,
    ];
    for orientation in orientations {
        let peer_cases: Vec<(Vec<usize>, Vec<i64>, Vec<i64>)> = match orientation {
            ScaledOrientationCode::Left => vec![
                (vec![k_dim], vec![6], vec![2]),
                (vec![k_dim, 3], vec![6, 3], vec![2, 3]),
            ],
            ScaledOrientationCode::TransposedLeft => vec![
                (vec![n_dim], vec![2], vec![6]),
                (vec![n_dim, 3], vec![2, 3], vec![6, 3]),
            ],
            ScaledOrientationCode::TransposedRight => vec![
                (vec![k_dim], vec![6], vec![2]),
                (vec![5, k_dim], vec![5, 6], vec![5, 2]),
            ],
            ScaledOrientationCode::UntransposedRight => vec![
                (vec![n_dim], vec![2], vec![6]),
                (vec![5, n_dim], vec![5, 2], vec![5, 6]),
            ],
        };
        for (peer_usize, peer_i64, expected_shape) in peer_cases {
            let peer_len: usize = peer_usize.iter().product();
            let peer: Vec<f64> = (0..peer_len)
                .map(|idx| (idx as f64 - 4.0) * 0.5 + 1.25)
                .collect();
            let peer_cols = if peer_usize.len() == 2 {
                peer_usize[1]
            } else {
                1
            };
            for with_bias in [false, true] {
                for expected_gw in [2, QUOTIENT_GROUP_WIDTH] {
                    let plan = ScaledContractionPlan::validate(
                        orientation,
                        &[2, 6],
                        &[2, 3],
                        with_bias.then_some(&[2, 3][..]),
                        &peer_i64,
                        3,
                        expected_gw,
                    )
                    .expect("valid plan");
                    assert_eq!(plan.output_shape(), expected_shape);
                    let mut actual = vec![0.0; plan.out_len];
                    let bias_reader = with_bias.then_some(|n: usize, g: usize| {
                        scales.get(n * g_dim + g).map(|_| biases[n * g_dim + g])
                    });
                    execute_scaled_contraction_into(
                        &plan,
                        ScaledFloatPrecision::F64,
                        &mut actual,
                        |n, k| Some(f64::from(weights_i8[n * k_dim + k])),
                        |n, g| Some(scales[n * g_dim + g]),
                        bias_reader,
                        |r, c| {
                            let idx = if peer_usize.len() == 1 {
                                r
                            } else {
                                r * peer_cols + c
                            };
                            peer.get(idx).copied()
                        },
                    )
                    .expect("fused execution");
                    let expected = reference_contract(
                        orientation,
                        n_dim,
                        k_dim,
                        g_dim,
                        &weights_f64,
                        &scales,
                        with_bias.then_some(&biases[..]),
                        &peer_usize,
                        &peer,
                        ScaledFloatPrecision::F64,
                    );
                    assert_eq!(
                        actual, expected,
                        "mismatch for {orientation:?} peer={peer_usize:?} bias={with_bias} gw={expected_gw}"
                    );
                }
            }
        }
    }
}

#[test]
fn scaled_contraction_respects_f32_weight_conversion_and_zero_extents() {
    // 16_777_217 is not exactly representable in f32 (rounds to 16_777_216.0).
    let raw_i32: i32 = 16_777_217;
    let plan = ScaledContractionPlan::validate(
        ScaledOrientationCode::Left,
        &[1, 1],
        &[1, 1],
        None,
        &[1],
        1,
        1,
    )
    .expect("valid 1x1 plan");
    let mut out_f32 = vec![0.0];
    execute_scaled_contraction_into(
        &plan,
        ScaledFloatPrecision::F32,
        &mut out_f32,
        |_, _| Some(f64::from(raw_i32)),
        |_, _| Some(1.0),
        Option::<fn(usize, usize) -> Option<f64>>::None,
        |_, _| Some(1.0),
    )
    .expect("f32 conversion");
    assert_eq!(out_f32[0], 16_777_216.0);

    let mut out_f64 = vec![0.0];
    execute_scaled_contraction_into(
        &plan,
        ScaledFloatPrecision::F64,
        &mut out_f64,
        |_, _| Some(f64::from(raw_i32)),
        |_, _| Some(1.0),
        Option::<fn(usize, usize) -> Option<f64>>::None,
        |_, _| Some(1.0),
    )
    .expect("f64 conversion");
    assert_eq!(out_f64[0], 16_777_217.0);

    // K = 0 with G = 2 is divisible (group_width = 0) and yields zeros without dividing by zero.
    let zero_k = ScaledContractionPlan::validate(
        ScaledOrientationCode::Left,
        &[2, 0],
        &[2, 2],
        None,
        &[0],
        2,
        0,
    )
    .expect("valid zero-K plan");
    let mut out_zero = vec![99.0; 2];
    execute_scaled_contraction_into(
        &zero_k,
        ScaledFloatPrecision::F32,
        &mut out_zero,
        |_, _| None,
        |_, _| None,
        Option::<fn(usize, usize) -> Option<f64>>::None,
        |_, _| None,
    )
    .expect("zero-K fills zeros");
    assert_eq!(out_zero, vec![0.0, 0.0]);
}

#[test]
fn scaled_contraction_rejects_invalid_shapes_groups_and_bounds() {
    assert_eq!(ScaledOrientationCode::from_i64(-1), None);
    assert_eq!(ScaledOrientationCode::from_i64(4), None);

    // Non-divisible K % G != 0.
    assert_eq!(
        ScaledContractionPlan::validate(
            ScaledOrientationCode::Left,
            &[2, 5],
            &[2, 2],
            None,
            &[5],
            2,
            QUOTIENT_GROUP_WIDTH,
        ),
        Err(ERR_SCALED_CONTRACTION_GROUPS)
    );
    // Zero groups.
    assert_eq!(
        ScaledContractionPlan::validate(
            ScaledOrientationCode::Left,
            &[2, 4],
            &[2, 0],
            None,
            &[4],
            0,
            QUOTIENT_GROUP_WIDTH,
        ),
        Err(ERR_SCALED_CONTRACTION_GROUPS)
    );
    // Expected literal group width mismatch.
    assert_eq!(
        ScaledContractionPlan::validate(
            ScaledOrientationCode::Left,
            &[2, 4],
            &[2, 2],
            None,
            &[4],
            2,
            4,
        ),
        Err(ERR_SCALED_CONTRACTION_GROUPS)
    );
    // Scale rows mismatch.
    assert_eq!(
        ScaledContractionPlan::validate(
            ScaledOrientationCode::Left,
            &[2, 4],
            &[3, 2],
            None,
            &[4],
            2,
            2,
        ),
        Err(ERR_SCALED_CONTRACTION_SHAPE)
    );
    // Bias shape mismatch.
    assert_eq!(
        ScaledContractionPlan::validate(
            ScaledOrientationCode::Left,
            &[2, 4],
            &[2, 2],
            Some(&[2, 4]),
            &[4],
            2,
            2,
        ),
        Err(ERR_SCALED_CONTRACTION_SHAPE)
    );
    // Peer contracting extent mismatch.
    assert_eq!(
        ScaledContractionPlan::validate(
            ScaledOrientationCode::TransposedLeft,
            &[2, 4],
            &[2, 2],
            None,
            &[4],
            2,
            2,
        ),
        Err(ERR_SCALED_CONTRACTION_SHAPE)
    );
    // Peer rank 3 refused.
    assert_eq!(
        ScaledContractionPlan::validate(
            ScaledOrientationCode::Left,
            &[2, 4],
            &[2, 2],
            None,
            &[1, 4, 2],
            2,
            2,
        ),
        Err(ERR_SCALED_CONTRACTION_SHAPE)
    );
    // Output slice length mismatch and out-of-bounds operand reader.
    let plan = ScaledContractionPlan::validate(
        ScaledOrientationCode::Left,
        &[2, 4],
        &[2, 2],
        None,
        &[4],
        2,
        2,
    )
    .expect("valid plan");
    let mut short_out = vec![0.0; 1];
    assert_eq!(
        execute_scaled_contraction_into(
            &plan,
            ScaledFloatPrecision::F32,
            &mut short_out,
            |_, _| Some(1.0),
            |_, _| Some(1.0),
            Option::<fn(usize, usize) -> Option<f64>>::None,
            |_, _| Some(1.0),
        ),
        Err(ERR_SCALED_CONTRACTION_BOUNDS)
    );
    let mut good_out = vec![0.0; 2];
    assert_eq!(
        execute_scaled_contraction_into(
            &plan,
            ScaledFloatPrecision::F32,
            &mut good_out,
            |n, k| (n == 0 && k < 2).then_some(1.0),
            |_, _| Some(1.0),
            Option::<fn(usize, usize) -> Option<f64>>::None,
            |_, _| Some(1.0),
        ),
        Err(ERR_SCALED_CONTRACTION_BOUNDS)
    );
}
