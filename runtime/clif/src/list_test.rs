use super::*;

#[test]
fn arg_extremum_handles_signed_unsigned_floats_nans_and_ties() {
    let arena = crate::test_arena_ptr();
    let empty = list_new_from(arena, &[]);
    assert!(unsafe { __faber_clif_v1_list_arg_extremum(arena, empty, 1) }.is_null());

    // Ties keep the first index
    let ints = list_new_from(
        arena,
        &[(TAG_INT, 5), (TAG_INT, 9), (TAG_INT, 9), (TAG_INT, -3)],
    );
    let max = unsafe { __faber_clif_v1_list_arg_extremum(arena, ints, 1).as_ref() }.unwrap();
    let min = unsafe { __faber_clif_v1_list_arg_extremum(arena, ints, 0).as_ref() }.unwrap();
    assert_eq!((max.tag, max.bits), (TAG_INT, 1));
    assert_eq!((min.tag, min.bits), (TAG_INT, 3));

    // Unsigned values compare beyond i64::MAX
    let unsigned = list_new_from(arena, &[(TAG_U64, 1), (TAG_U64, -1), (TAG_U64, 0)]);
    let umax = unsafe { __faber_clif_v1_list_arg_extremum(arena, unsigned, 1).as_ref() }.unwrap();
    let umin = unsafe { __faber_clif_v1_list_arg_extremum(arena, unsigned, 0).as_ref() }.unwrap();
    assert_eq!(umax.bits, 1);
    assert_eq!(umin.bits, 2);

    // Leading NaN is replaced by the first finite number; trailing NaN never replaces it
    let floats = list_new_from(
        arena,
        &[
            (TAG_FLOAT, f64::NAN.to_bits().cast_signed()),
            (TAG_FLOAT, 2.5_f64.to_bits().cast_signed()),
            (TAG_FLOAT, f64::NAN.to_bits().cast_signed()),
            (TAG_FLOAT, 1.5_f64.to_bits().cast_signed()),
        ],
    );
    let fmax = unsafe { __faber_clif_v1_list_arg_extremum(arena, floats, 1).as_ref() }.unwrap();
    let fmin = unsafe { __faber_clif_v1_list_arg_extremum(arena, floats, 0).as_ref() }.unwrap();
    assert_eq!(fmax.bits, 1);
    assert_eq!(fmin.bits, 3);
}
