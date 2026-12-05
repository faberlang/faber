use super::literal_range_length_wide;

#[test]
fn lockstep_reduction_literal_range_lengths() {
    for (start, end, step, inclusive, ascending, expected) in [
        (0, -3, 1, false, true, Some(0)),
        (0, -3, 1, true, true, Some(0)),
        (0, -3, 2, false, true, Some(0)),
        (0, -3, 2, true, true, Some(0)),
        (0, 0, 2, true, true, Some(1)),
        (0, 4, 2, false, true, Some(2)),
        (0, 4, 2, true, true, Some(3)),
        (0, 0, 1, false, true, Some(0)),
        (0, 0, 1, true, true, Some(1)),
        (0, 5, 2, false, true, Some(3)),
        (0, 5, 2, true, true, Some(3)),
        (10, 0, 5, true, false, Some(3)),
        (0, -3, 1, false, false, Some(3)),
        (0, 0, 0, false, true, None),
        (0, -1, -2, false, true, None),
        (i128::MIN, i128::MAX, 1, false, false, None),
        (i128::MIN, i128::MAX, i128::MAX, false, false, Some(3)),
        (i128::MAX, i128::MIN, i128::MAX, true, false, Some(3)),
        (i128::MAX, i128::MIN, i128::MAX, true, true, Some(0)),
        (i128::MIN, i128::MAX, i128::MAX, true, true, Some(3)),
        (0, i128::MAX, i128::MAX - 1, false, false, Some(2)),
        (i128::MAX, 0, i128::MAX - 1, false, false, Some(2)),
        (0, i128::from(u64::MAX), 1, true, true, None),
    ] {
        assert_eq!(
            literal_range_length_wide(start, end, step, inclusive, ascending)
                .and_then(|length| u64::try_from(length).ok()),
            expected
        );
    }
}
