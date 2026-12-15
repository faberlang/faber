use super::{TopkKey, TopkLayoutError, compute_topk_layout, key_beats, select_topk_indices};

/// Independent baseline reference implementing repeated per-slice extremum selection
/// with explicit boolean exclusion (no sentinel values).
fn reference_repeated_select(
    shape: &[i64],
    k: usize,
    axis: usize,
    descending: bool,
    keys: &[TopkKey],
) -> Vec<(usize, u32)> {
    let layout = compute_topk_layout(shape, k as i64, axis as i64).expect("valid layout");
    if layout.k == 0 || layout.output_len == 0 {
        return Vec::new();
    }
    let mut out = vec![(0usize, 0u32); layout.output_len];
    for outer_idx in 0..layout.outer {
        for inner_idx in 0..layout.inner {
            let mut excluded = vec![false; layout.axis_len];
            for step in 0..layout.k {
                let mut best: Option<(TopkKey, u32, usize)> = None;
                for j in 0..layout.axis_len {
                    if excluded[j] {
                        continue;
                    }
                    let src_offset = (outer_idx * layout.axis_len + j) * layout.inner + inner_idx;
                    let key = keys[src_offset];
                    let idx_u32 = u32::try_from(j).expect("u32 index");
                    let replace = match best {
                        None => true,
                        Some((best_key, best_idx, _)) => {
                            key_beats(key, idx_u32, best_key, best_idx, descending)
                        }
                    };
                    if replace {
                        best = Some((key, idx_u32, src_offset));
                    }
                }
                let (_, win_idx, win_off) = best.expect("winner exists");
                excluded[win_idx as usize] = true;
                let dst_offset = (outer_idx * layout.k + step) * layout.inner + inner_idx;
                out[dst_offset] = (win_off, win_idx);
            }
        }
    }
    out
}

#[test]
fn tensor_topk_signed_zeros_infinities_and_nans_match_reference() {
    let nan_a = f32::from_bits(0x7fc0_0001);
    let nan_b = f32::from_bits(0x7fc0_0002);
    let data = [
        nan_a,
        -0.0_f32,
        f32::NEG_INFINITY,
        0.0_f32,
        f32::INFINITY,
        nan_b,
        -0.0_f32,
        5.0_f32,
        5.0_f32,
    ];
    let keys: Vec<TopkKey> = data.iter().copied().map(TopkKey::F32).collect();
    let shape = [data.len() as i64];

    for descending in [true, false] {
        for k in 0..=data.len() {
            let layout = compute_topk_layout(&shape, k as i64, 0).expect("layout");
            let actual = select_topk_indices(&layout, descending, |off| keys[off]);
            let expected = reference_repeated_select(&shape, k, 0, descending, &keys);
            assert_eq!(actual, expected, "descending={descending} k={k}");
        }
    }

    // Check exact full order descending:
    // +inf (4), 5.0 (7), 5.0 (8), -0.0 (1), +0.0 (3), -0.0 (6), -inf (2), nan_a (0), nan_b (5)
    let layout_desc = compute_topk_layout(&shape, data.len() as i64, 0).expect("layout");
    let full_desc = select_topk_indices(&layout_desc, true, |off| keys[off]);
    let idx_desc: Vec<u32> = full_desc.iter().map(|&(_, idx)| idx).collect();
    assert_eq!(idx_desc, vec![4, 7, 8, 1, 3, 6, 2, 0, 5]);
    // Verify exact bit preservation for signed zeros and NaN payloads via source offsets:
    assert_eq!(data[full_desc[3].0].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(data[full_desc[4].0].to_bits(), (0.0_f32).to_bits());
    assert_eq!(data[full_desc[7].0].to_bits(), nan_a.to_bits());
    assert_eq!(data[full_desc[8].0].to_bits(), nan_b.to_bits());

    // Check exact full order ascending (NaNs STILL last, ties STILL lower index first!):
    // -inf (2), -0.0 (1), +0.0 (3), -0.0 (6), 5.0 (7), 5.0 (8), +inf (4), nan_a (0), nan_b (5)
    let full_asc = select_topk_indices(&layout_desc, false, |off| keys[off]);
    let idx_asc: Vec<u32> = full_asc.iter().map(|&(_, idx)| idx).collect();
    assert_eq!(idx_asc, vec![2, 1, 3, 6, 7, 8, 4, 0, 5]);
}

#[test]
fn tensor_topk_all_nan_slice_orders_by_source_index_in_both_directions() {
    let data = [
        f64::from_bits(0x7ff8_0000_0000_0001),
        f64::from_bits(0x7ff8_0000_0000_0002),
        f64::from_bits(0x7ff8_0000_0000_0003),
    ];
    let keys: Vec<TopkKey> = data.iter().copied().map(TopkKey::F64).collect();
    let layout = compute_topk_layout(&[3], 3, 0).expect("layout");
    for descending in [true, false] {
        let got = select_topk_indices(&layout, descending, |off| keys[off]);
        assert_eq!(got, vec![(0, 0), (1, 1), (2, 2)]);
    }
}

#[test]
fn tensor_topk_non_innermost_axes_and_distinct_positions() {
    // Shape [2, 4, 3]: test axes 0, 1, 2
    let data: Vec<f32> = vec![
        // outer 0: [4, 3]
        1.0, 9.0, 3.0, // row 0
        7.0, 2.0, 3.0, // row 1
        7.0, 9.0, -1.0, // row 2
        0.0, 5.0, 3.0, // row 3
        // outer 1: [4, 3]
        4.0, -2.0, 8.0, // row 0
        4.0, -2.0, 1.0, // row 1
        2.0, 6.0, 8.0, // row 2
        9.0, 6.0, 0.0, // row 3
    ];
    let keys: Vec<TopkKey> = data.iter().copied().map(TopkKey::F32).collect();
    let shape = [2, 4, 3];
    for axis in 0..3 {
        let axis_len = shape[axis] as usize;
        for k in 0..=axis_len {
            for descending in [true, false] {
                let layout = compute_topk_layout(&shape, k as i64, axis as i64).expect("layout");
                let actual = select_topk_indices(&layout, descending, |off| keys[off]);
                let expected = reference_repeated_select(&shape, k, axis, descending, &keys);
                assert_eq!(actual, expected, "axis={axis} k={k} desc={descending}");
            }
        }
    }
}

#[test]
fn tensor_topk_preserves_exact_i64_and_u64_beyond_f64_mantissa() {
    let base: i64 = 1_i64 << 54;
    let i64_vals = [base, base + 1, base + 2, i64::MIN, i64::MAX];
    let keys: Vec<TopkKey> = i64_vals.iter().copied().map(TopkKey::I64).collect();
    let layout = compute_topk_layout(&[5], 5, 0).expect("layout");
    let desc = select_topk_indices(&layout, true, |off| keys[off]);
    let idx: Vec<u32> = desc.iter().map(|&(_, i)| i).collect();
    assert_eq!(idx, vec![4, 2, 1, 0, 3]);

    let ubase: u64 = 1_u64 << 55;
    let u64_vals = [ubase, ubase + 1, u64::MAX, 0, ubase + 2];
    let ukeys: Vec<TopkKey> = u64_vals.iter().copied().map(TopkKey::U64).collect();
    let udesc = select_topk_indices(&layout, true, |off| ukeys[off]);
    let uidx: Vec<u32> = udesc.iter().map(|&(_, i)| i).collect();
    assert_eq!(uidx, vec![2, 4, 1, 0, 3]);
}

#[test]
fn tensor_topk_zero_k_and_zero_unselected_extent_never_read_elements() {
    let layout_k0 = compute_topk_layout(&[2, 5, 3], 0, 1).expect("k=0 layout");
    assert_eq!(layout_k0.output_shape, vec![2, 0, 3]);
    assert_eq!(layout_k0.output_len, 0);
    let out = select_topk_indices(&layout_k0, true, |_| panic!("must not read for k=0"));
    assert!(out.is_empty());

    let layout_empty_outer = compute_topk_layout(&[0, 5], 2, 1).expect("empty outer layout");
    assert_eq!(layout_empty_outer.output_shape, vec![0, 2]);
    assert_eq!(layout_empty_outer.output_len, 0);
    let out2 = select_topk_indices(&layout_empty_outer, true, |_| {
        panic!("must not read for zero unselected extent")
    });
    assert!(out2.is_empty());
}

#[test]
fn tensor_topk_layout_rejects_invalid_bounds() {
    assert_eq!(
        compute_topk_layout(&[0, 5], 6, 1),
        Err(TopkLayoutError::KOutOfRange)
    );
    assert_eq!(
        compute_topk_layout(&[0], 1, 0),
        Err(TopkLayoutError::KOutOfRange)
    );
    assert_eq!(
        compute_topk_layout(&[5], -1, 0),
        Err(TopkLayoutError::KOutOfRange)
    );
    assert_eq!(
        compute_topk_layout(&[5], 1, 1),
        Err(TopkLayoutError::AxisOutOfRange)
    );
    assert_eq!(
        compute_topk_layout(&[5], 1, -1),
        Err(TopkLayoutError::AxisOutOfRange)
    );
    // 2^32 has largest coordinate u32::MAX -> valid; 2^32 + 1 overflows u32 index range
    let max_valid_extent = i64::from(u32::MAX) + 1;
    assert_eq!(
        compute_topk_layout(&[max_valid_extent], 1, 0).map(|l| l.output_shape),
        Ok(vec![1])
    );
    assert_eq!(
        compute_topk_layout(&[max_valid_extent + 1], 1, 0),
        Err(TopkLayoutError::IndexOverflow)
    );
    // For K = 0, even an extent larger than 2^32 does not index elements -> allowed
    assert_eq!(
        compute_topk_layout(&[max_valid_extent + 1], 0, 0).map(|l| l.output_shape),
        Ok(vec![0])
    );
}

#[test]
fn tensor_argsort_runtime_layout_and_order() {
    use super::{TopkSelection, compute_ordering_layout, ordering_selection_from_abi};
    assert_eq!(ordering_selection_from_abi(-1), TopkSelection::FullAxis);
    assert_eq!(ordering_selection_from_abi(0), TopkSelection::Fixed(0));
    let shape = [2, 3, 2];
    let layout = compute_ordering_layout(&shape, TopkSelection::FullAxis, 1).unwrap();
    assert_eq!(layout.output_shape, shape);
    let keys = [
        3.,
        f32::NAN,
        1.,
        0.,
        1.,
        -0.,
        2.,
        f32::NAN,
        2.,
        f32::NAN,
        1.,
        f32::NAN,
    ]
    .map(TopkKey::F32);
    for desc in [false, true] {
        assert_eq!(
            select_topk_indices(&layout, desc, |i| keys[i]),
            reference_repeated_select(&shape, 3, 1, desc, &keys)
        );
    }
    assert_eq!(
        compute_ordering_layout(&[0], TopkSelection::FullAxis, 0)
            .unwrap()
            .output_len,
        0
    );
    assert_eq!(
        compute_ordering_layout(&[0, 3], TopkSelection::FullAxis, 1)
            .unwrap()
            .output_len,
        0
    );
    assert_eq!(
        compute_ordering_layout(&[4_294_967_297], TopkSelection::FullAxis, 0),
        Err(TopkLayoutError::IndexOverflow)
    );
    assert_eq!(
        compute_ordering_layout(&[3], TopkSelection::Fixed(0), 0)
            .unwrap()
            .output_len,
        0
    );
}
