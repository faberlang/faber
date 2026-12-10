use super::*;

#[test]
fn f16_and_bf16_scalar_byte_codecs_round_trip_all_65536_patterns_in_both_orders() {
    let arena = crate::test_arena_ptr();
    for bits in 0_u16..=u16::MAX {
        for (bf16, flag) in [(false, 4), (true, 4 | 8)] {
            let le_expect = bits.to_le_bytes();
            let be_expect = bits.to_be_bytes();

            let le_in = list_new_from(
                arena,
                &[
                    (TAG_BITS, i64::from(le_expect[0])),
                    (TAG_BITS, i64::from(le_expect[1])),
                ],
            );
            let be_in = list_new_from(
                arena,
                &[
                    (TAG_BITS, i64::from(be_expect[0])),
                    (TAG_BITS, i64::from(be_expect[1])),
                ],
            );

            let le_carrier = unsafe { __faber_clif_v1_list_read_scalar(arena, le_in, 2, flag) };
            let be_carrier = unsafe { __faber_clif_v1_list_read_scalar(arena, be_in, 2, flag | 1) };
            assert_eq!(
                le_carrier, be_carrier,
                "bf16={bf16} pattern={bits:#06x} carrier differs between le and be"
            );

            let le_out = __faber_clif_v1_scalar_bytes(arena, le_carrier, 2, flag);
            let be_out = __faber_clif_v1_scalar_bytes(arena, be_carrier, 2, flag | 1);
            assert_eq!(
                unsafe { list_ref(le_out) }.items.as_slice(),
                &[
                    (TAG_BITS, i64::from(le_expect[0])),
                    (TAG_BITS, i64::from(le_expect[1])),
                ],
                "bf16={bf16} pattern={bits:#06x} le bytes mismatch"
            );
            assert_eq!(
                unsafe { list_ref(be_out) }.items.as_slice(),
                &[
                    (TAG_BITS, i64::from(be_expect[0])),
                    (TAG_BITS, i64::from(be_expect[1])),
                ],
                "bf16={bf16} pattern={bits:#06x} be bytes mismatch"
            );
        }
    }
}

#[test]
fn vector_half_byte_codecs_preserve_lane_order_and_nan_payloads() {
    let arena = crate::test_arena_ptr();
    // +0.0, -0.0, +inf, -inf, sNaN(0x7c01), qNaN(0x7e01), -sNaN(0xfc02), -qNaN(0xfe02)
    let f16_lanes: [u16; 8] = [
        0x0000, 0x8000, 0x7c00, 0xfc00, 0x7c01, 0x7e01, 0xfc02, 0xfe02,
    ];
    // +0.0, -0.0, +inf, -inf, sNaN(0x7f81), qNaN(0x7fc1), -sNaN(0xff82), -qNaN(0xffc2)
    let bf16_lanes: [u16; 8] = [
        0x0000, 0x8000, 0x7f80, 0xff80, 0x7f81, 0x7fc1, 0xff82, 0xffc2,
    ];

    for (lanes, bf16_flag) in [(f16_lanes, 0), (bf16_lanes, 8)] {
        for big in [0_i32, 1_i32] {
            let mut raw_bytes = Vec::new();
            for lane in lanes {
                let bytes = if big != 0 {
                    lane.to_be_bytes()
                } else {
                    lane.to_le_bytes()
                };
                raw_bytes.push((TAG_BITS, i64::from(bytes[0])));
                raw_bytes.push((TAG_BITS, i64::from(bytes[1])));
            }
            let in_list = list_new_from(arena, &raw_bytes);
            let decoded = unsafe {
                __faber_clif_v1_list_rewidth(arena, in_list, 8, 16, big | (3 << 1) | bf16_flag)
            };
            assert!(!decoded.is_null());
            assert_eq!(unsafe { list_ref(decoded) }.items.len(), lanes.len());

            let encoded = unsafe {
                __faber_clif_v1_list_encode_bytes(arena, decoded, 2, big | 4 | bf16_flag)
            };
            assert_eq!(
                unsafe { list_ref(encoded) }.items.as_slice(),
                raw_bytes.as_slice(),
                "bf16_flag={bf16_flag} big={big} round-trip byte mismatch"
            );
        }
    }
}

#[test]
fn tensor_half_byte_codecs_preserve_shape_lane_order_and_nan_payloads() {
    let arena = crate::test_arena_ptr();
    let f16_cells: [u16; 4] = [0x8000, 0x7c00, 0x7c01, 0xfe02];
    let bf16_cells: [u16; 4] = [0x8000, 0xff80, 0x7f81, 0xffc2];
    let shape = list_new_from(arena, &[(TAG_INT, 2), (TAG_INT, 2)]);

    for (cells, kind_code, bf16_flag) in [(f16_cells, 15_i64, 0_i32), (bf16_cells, 8_i64, 8_i32)] {
        for big in [0_i32, 1_i32] {
            let mut raw_bytes = Vec::new();
            for cell in cells {
                let bytes = if big != 0 {
                    cell.to_be_bytes()
                } else {
                    cell.to_le_bytes()
                };
                raw_bytes.push((TAG_BITS, i64::from(bytes[0])));
                raw_bytes.push((TAG_BITS, i64::from(bytes[1])));
            }
            let in_list = list_new_from(arena, &raw_bytes);
            let tensor = unsafe {
                crate::tensor::__faber_clif_v1_byte_list_tensor(
                    arena,
                    0,
                    in_list.cast(),
                    shape,
                    kind_code,
                    big,
                )
            };
            assert_ne!(tensor, 0, "tensor decode failed");
            let flat =
                unsafe { crate::tensor::__faber_clif_v1_tensor_flatten(arena, tensor, TAG_FLOAT) };
            let encoded =
                unsafe { __faber_clif_v1_list_encode_bytes(arena, flat, 2, big | 4 | bf16_flag) };
            assert_eq!(
                unsafe { list_ref(encoded) }.items.as_slice(),
                raw_bytes.as_slice(),
                "kind={kind_code} big={big} tensor round-trip byte mismatch"
            );
        }
    }
}
