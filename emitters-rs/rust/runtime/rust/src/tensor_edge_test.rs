use super::{
    BuiltinEdgePolicy, CustomEdgePolicyError, CustomEdgeValueError, TensorEdgeDescriptor,
    TensorEdgeResolution, map_axis, map_axis_small, resolve_builtin, resolve_custom_value,
    resolve_optional, small_extent, small_shift,
};

#[test]
fn unresolved_shift_returns_none_on_both_sides() {
    assert_eq!(resolve_optional(&[0], &[-1], &[3]), None);
    assert_eq!(resolve_optional(&[2], &[1], &[3]), None);
    assert_eq!(resolve_optional(&[1], &[1], &[3]), Some(vec![2]));
}

#[test]
fn limes_keeps_the_shifted_descriptor_and_resolves_it_once() {
    let shifted = TensorEdgeDescriptor::<u32>::shifted(vec![1, -2]);
    let resolved = shifted
        .limes(TensorEdgeResolution::Builtin(BuiltinEdgePolicy::Reflect))
        .expect("an optional edge view resolves once");
    assert_eq!(resolved.shift, vec![1, -2]);
    assert_eq!(
        resolved.resolution,
        TensorEdgeResolution::Builtin(BuiltinEdgePolicy::Reflect)
    );
    assert!(
        resolved
            .limes(TensorEdgeResolution::Builtin(BuiltinEdgePolicy::Wrap))
            .is_none()
    );
}

#[test]
fn builtins_map_negative_and_positive_edges() {
    let coordinate = [-1_i128];
    let shift = [0_i128];
    let extents = [4];
    assert_eq!(
        resolve_builtin(BuiltinEdgePolicy::Clamp, &coordinate, &shift, &extents),
        Some(vec![0])
    );
    assert_eq!(
        resolve_builtin(BuiltinEdgePolicy::Reflect, &coordinate, &shift, &extents),
        Some(vec![1])
    );
    assert_eq!(
        resolve_builtin(BuiltinEdgePolicy::Wrap, &coordinate, &shift, &extents),
        Some(vec![3])
    );
    let coordinate = [4_i128];
    assert_eq!(
        resolve_builtin(BuiltinEdgePolicy::Reflect, &coordinate, &shift, &extents),
        Some(vec![2])
    );
    assert_eq!(
        resolve_builtin(BuiltinEdgePolicy::Wrap, &coordinate, &shift, &extents),
        Some(vec![0])
    );
}

#[test]
fn singleton_and_zero_axes_are_defined() {
    for policy in [
        BuiltinEdgePolicy::Clamp,
        BuiltinEdgePolicy::Reflect,
        BuiltinEdgePolicy::Wrap,
    ] {
        assert_eq!(resolve_builtin(policy, &[-19], &[2], &[1]), Some(vec![0]));
        assert_eq!(resolve_builtin(policy, &[-19], &[2], &[0]), None);
    }
}

#[test]
fn every_axis_participates_in_shift_resolution() {
    assert_eq!(resolve_optional(&[0, 0], &[1, -1], &[2, 3]), None);
    assert_eq!(
        resolve_builtin(BuiltinEdgePolicy::Wrap, &[0, 0], &[1, -1], &[2, 3]),
        Some(vec![1, 2])
    );
    assert_eq!(
        resolve_builtin(BuiltinEdgePolicy::Reflect, &[-1, 4], &[0, 0], &[1, 0]),
        None
    );
}

#[test]
fn custom_edge_remap_and_value_transform_apply_only_at_boundary() {
    let values = [10_i128, 20, 30, 40];
    let resolved = resolve_custom_value(
        &[0],
        &[-1],
        &[values.len()],
        |coordinate| vec![-coordinate[0]],
        |index| {
            values
                .get(index[0])
                .copied()
                .ok_or("invalid backing offset")
        },
        |coordinate, value| if coordinate[0] < 0 { -value } else { value },
    );
    assert_eq!(resolved, Ok(-20_i128));
    let interior = resolve_custom_value(
        &[0],
        &[0],
        &[values.len()],
        |_| panic!("in-range coordinates bypass the edge remapper"),
        |index| {
            values
                .get(index[0])
                .copied()
                .ok_or("invalid backing offset")
        },
        |_, _| panic!("in-range values bypass the edge transform"),
    );
    assert_eq!(interior, Ok(10_i128));
    assert_eq!(
        resolve_custom_value(
            &[4],
            &[0],
            &[values.len()],
            |_| vec![9],
            |index| values
                .get(index[0])
                .copied()
                .ok_or("invalid backing offset"),
            |_, _| panic!("an invalid custom coordinate cannot reach value mapping"),
        ),
        Err(CustomEdgeValueError::Policy(
            CustomEdgePolicyError::MappedCoordinateOutOfBounds
        ))
    );
    assert_eq!(
        resolve_custom_value(
            &[4],
            &[0],
            &[values.len()],
            |_| vec![0, 1],
            |index| {
                values
                    .get(index[0])
                    .copied()
                    .ok_or("invalid backing offset")
            },
            |_, _| panic!("an invalid custom rank cannot reach value mapping"),
        ),
        Err(CustomEdgeValueError::Policy(
            CustomEdgePolicyError::MappedCoordinateRankMismatch
        ))
    );
    assert_eq!(
        resolve_custom_value(
            &[i128::from(i64::MAX)],
            &[1],
            &[4],
            |_| panic!("a coordinate outside i64 cannot reach Policy"),
            |_| Err("read failure"),
            |_, value: i128| value,
        ),
        Err(CustomEdgeValueError::Policy(
            CustomEdgePolicyError::CoordinateOutsidePolicyRange
        ))
    );
    assert_eq!(
        resolve_custom_value(
            &[1],
            &[0],
            &[values.len()],
            |_| panic!("in-range coordinate bypasses remap"),
            |_| Err("read failure"),
            |_: &[i64], value: i128| value,
        ),
        Err(CustomEdgeValueError::Read("read failure"))
    );
}

#[test]
fn widened_shift_and_euclidean_mapping_handle_i64_edges() {
    assert_eq!(
        resolve_builtin(
            BuiltinEdgePolicy::Wrap,
            &[i128::from(i64::MIN)],
            &[-1],
            &[7]
        ),
        Some(vec![5])
    );
    assert_eq!(
        resolve_builtin(
            BuiltinEdgePolicy::Reflect,
            &[i128::from(i64::MAX)],
            &[i128::from(i64::MAX)],
            &[4]
        ),
        Some(vec![2])
    );
}

#[test]
fn coordinate_rank_mismatch_fails_closed() {
    assert_eq!(resolve_optional(&[0, 0], &[1], &[2, 2]), None);
    assert_eq!(
        resolve_builtin(BuiltinEdgePolicy::Wrap, &[0, 0], &[0, 0], &[2]),
        None
    );
}

#[test]
fn small_axis_mapping_matches_the_exact_mapping() {
    for policy in [
        BuiltinEdgePolicy::Clamp,
        BuiltinEdgePolicy::Reflect,
        BuiltinEdgePolicy::Wrap,
    ] {
        for extent in 0_usize..=9 {
            let small = small_extent(extent).expect("small extent");
            for coordinate in -40_i64..=40 {
                assert_eq!(
                    map_axis_small(policy, coordinate, small),
                    map_axis(policy, i128::from(coordinate), extent)
                        .map(|mapped| { i64::try_from(mapped).expect("mapped coordinate fits") }),
                    "{policy:?} extent {extent} coordinate {coordinate}"
                );
            }
        }
    }
}

#[test]
fn small_mapping_declines_magnitudes_it_cannot_hold() {
    assert_eq!(small_shift(0), Some(0));
    assert_eq!(small_shift(-(1_i128 << 61)), Some(-(1_i64 << 61)));
    assert_eq!(small_shift(1_i128 << 61), None);
    assert_eq!(small_shift(i128::from(i64::MAX)), None);
    assert_eq!(small_extent(3), Some(3));
    assert_eq!(small_extent(1_usize << 61), None);
}
