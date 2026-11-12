use super::*;

fn fold_f64(op: i32, buckets: i64, terms: &[(i64, f64)]) -> Vec<Option<f64>> {
    let state = faber_grouped_new(op, 1, buckets);
    assert!(!state.is_null());
    for (bucket, value) in terms {
        // SAFETY: `state` is live until the free below.
        assert_eq!(unsafe { faber_grouped_add_f64(state, *bucket, *value) }, OK);
    }
    let results = (0..buckets)
        .map(|bucket| {
            let mut out = 0.0;
            // SAFETY: `state` is live and `out` is a local.
            match unsafe { faber_grouped_result_f64(state, bucket, &raw mut out) } {
                OK => Some(out),
                FAILED => None,
                other => panic!("invalid read: {other}"),
            }
        })
        .collect();
    // SAFETY: freed once.
    unsafe { faber_grouped_free(state) };
    results
}

#[test]
fn a_float_sum_bucket_is_the_exact_sum_rounded_once() {
    // 1e16 + 1 - 1e16 is 0 in left-to-right binary64 but exactly 1.
    let sums = fold_f64(OP_SUM, 3, &[(0, 1.0e16), (0, 1.0), (0, -1.0e16), (2, 0.5)]);
    assert_eq!(sums, [Some(1.0), Some(0.0), Some(0.5)]);
}

#[test]
fn an_extremum_bucket_seeds_with_its_first_term_and_a_number_beats_nan() {
    let max = fold_f64(
        OP_MAX,
        3,
        &[(0, f64::NAN), (0, -2.0), (1, 3.0), (1, f64::NAN), (1, 5.0)],
    );
    assert_eq!(max[0], Some(-2.0));
    assert_eq!(max[1], Some(5.0));
    assert_eq!(max[2], None, "an untouched bucket takes the identity");
    let min = fold_f64(OP_MIN, 1, &[(0, 4.0), (0, -1.5), (0, 2.0)]);
    assert_eq!(min, [Some(-1.5)]);
}

#[test]
fn integer_sums_check_overflow_and_counts_add_one_per_true_term() {
    let state = faber_grouped_new(OP_SUM, 0, 1);
    // SAFETY: `state` is live until the free below.
    unsafe {
        assert_eq!(faber_grouped_add_i64(state, 0, i64::MAX), OK);
        assert_eq!(faber_grouped_add_i64(state, 0, 1), FAILED);
        faber_grouped_free(state);
    }
    let state = faber_grouped_new(OP_COUNT, 0, 2);
    // SAFETY: `state` is live until the free below.
    unsafe {
        for value in [1, 0, 1, 1] {
            assert_eq!(faber_grouped_add_i64(state, 1, value), OK);
        }
        let mut out = 0;
        assert_eq!(faber_grouped_result_i64(state, 1, &raw mut out), OK);
        assert_eq!(out, 3);
        assert_eq!(faber_grouped_result_i64(state, 0, &raw mut out), OK);
        assert_eq!(out, 0);
        assert_eq!(
            faber_grouped_add_i64(state, 2, 1),
            INVALID,
            "a bucket past the end"
        );
        faber_grouped_free(state);
    }
}

#[test]
fn scan_buckets_allocate_only_observed_keys_even_for_a_large_domain() {
    let state = faber_grouped_new(OP_SCAN_SUM, 1, i64::MAX);
    assert!(!state.is_null());
    // SAFETY: the state is live throughout the block; the scalar output is writable.
    unsafe {
        let mut out = -1.0;
        assert_eq!(faber_grouped_result_f64(state, 42, &raw mut out), OK);
        assert_eq!(out, 0.0, "an exclusive prefix starts at zero");
        for value in [1.0e20, 1.0, -1.0e20] {
            assert_eq!(faber_grouped_add_f64(state, 42, value), OK);
        }
        assert_eq!(faber_grouped_result_f64(state, 42, &raw mut out), OK);
        assert_eq!(out, 1.0);
        assert_eq!(faber_grouped_result_f64(state, 43, &raw mut out), OK);
        assert_eq!(out, 0.0, "keys never share an accumulator");
        assert_eq!(faber_grouped_add_f64(state, i64::MAX, 1.0), INVALID);
        assert_eq!(faber_grouped_add_f64(state, -1, 1.0), INVALID);
        let GroupedState::SparseFloatSum { sums, .. } = &*state else {
            panic!("scan uses sparse state");
        };
        assert_eq!(sums.len(), 1);
        faber_grouped_free(state);
    }
}
