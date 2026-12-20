use super::*;

const WIDTHS: [u16; 8] = [1, 63, 64, 65, 96, 127, 128, 129];

fn assert_slot(slot: &[u64], bits: u16, signed: bool, is_bits: bool, expected: &[u64]) {
    let (header, limbs) = unsafe { header_and_limbs(slot.as_ptr().cast()) };
    assert_eq!(header.bits, bits);
    assert_eq!(header.signed != 0, signed);
    assert_eq!(header.is_bits != 0, is_bits);
    assert_eq!(limbs, expected);
}

#[test]
fn wide_conversion_scalar_boundaries() {
    for bits in WIDTHS {
        for value in [i64::MIN, -123, -1, 0, 1, i64::MAX] {
            for is_bits in [false, true] {
                let mut slot = [0_u64; 5];
                unsafe {
                    __faber_clif_v1_wide_limbs_from_i64(
                        std::ptr::null(),
                        slot.as_mut_ptr().cast(),
                        value,
                        i32::from(bits),
                        1,
                        i32::from(is_bits),
                    );
                }
                let expected = if is_bits {
                    core_limbs::limbs_from_u64_buf(value.cast_unsigned(), bits)
                } else {
                    core_limbs::limbs_from_i128_buf(i128::from(value), bits)
                };
                assert_slot(&slot, bits, true, is_bits, &expected);
                unsafe {
                    __faber_clif_v1_wide_limbs_from_u64(
                        std::ptr::null(),
                        slot.as_mut_ptr().cast(),
                        value,
                        i32::from(bits),
                        0,
                        i32::from(is_bits),
                    );
                }
                let expected = core_limbs::limbs_from_u64_buf(value.cast_unsigned(), bits);
                assert_slot(&slot, bits, false, is_bits, &expected);
            }
        }
        for value in [
            i128::MIN,
            i128::MIN + 1,
            -(1_i128 << 95),
            -1,
            0,
            1,
            1_i128 << 95,
            i128::MAX,
        ] {
            let mut slot = [0_u64; 5];
            let raw = value.cast_unsigned();
            unsafe {
                __faber_clif_v1_wide_limbs_from_i128(
                    std::ptr::null(),
                    slot.as_mut_ptr().cast(),
                    raw as i64,
                    (raw >> 64) as i64,
                    i32::from(bits),
                    1,
                    0,
                );
            }
            let expected = core_limbs::limbs_from_i128_buf(value, bits);
            assert_slot(&slot, bits, true, false, &expected);
        }
    }
}

#[test]
fn wide_conversion_overlapping_copy() {
    for bits in WIDTHS {
        for dst_bits in WIDTHS {
            for (src_index, dst_index) in [(1, 0), (0, 1), (0, 0)] {
                let mut storage = [0_u64; 8];
                let base = storage.as_mut_ptr();
                unsafe {
                    __faber_clif_v1_wide_limbs_from_i128(
                        std::ptr::null(),
                        base.add(src_index).cast(),
                        -3,
                        -1,
                        i32::from(bits),
                        1,
                        0,
                    );
                }
                let before = core_limbs::limbs_from_i128_buf(-3, bits.min(dst_bits));
                unsafe {
                    __faber_clif_v1_wide_limbs_copy(
                        std::ptr::null(),
                        base.add(dst_index).cast(),
                        base.add(src_index).cast(),
                        i32::from(dst_bits),
                    );
                }
                let expected_bits = if src_index == dst_index {
                    bits
                } else {
                    bits.min(dst_bits)
                };
                let expected = if src_index == dst_index {
                    core_limbs::limbs_from_i128_buf(-3, bits)
                } else {
                    before
                };
                let result = unsafe {
                    std::slice::from_raw_parts(
                        base.add(dst_index),
                        1 + core_limbs::limb_count(expected_bits),
                    )
                };
                assert_slot(result, expected_bits, true, false, &expected);
            }
        }
    }
}

#[test]
fn wide_conversion_store_policies() {
    for src_bits in WIDTHS {
        for dst_bits in WIDTHS {
            for (src_signed, signed, is_bits) in [
                (false, false, false),
                (false, true, false),
                (true, false, false),
                (true, true, false),
                (true, true, true),
            ] {
                for value in [i128::MIN, -123, -1, 0, 1, i128::MAX] {
                    let source = core_limbs::limbs_from_i128_buf(value, src_bits);
                    let mut src = [0_u64; 5];
                    unsafe {
                        write_wide_slot(
                            src.as_mut_ptr().cast(),
                            src_bits,
                            src_signed,
                            is_bits,
                            &source,
                        );
                    }
                    let effective_signed = src_signed && !is_bits;
                    for policy in [0, 1, 2] {
                        let expected = match policy {
                            1 => Some(core_limbs::store_wrapping(
                                &source,
                                src_bits,
                                effective_signed,
                                dst_bits,
                            )),
                            2 => Some(core_limbs::store_saturating(
                                &source,
                                src_bits,
                                effective_signed,
                                dst_bits,
                                signed,
                            )),
                            _ => core_limbs::store_trapping(
                                &source,
                                src_bits,
                                effective_signed,
                                dst_bits,
                                signed,
                            ),
                        };
                        let mut dst = [0_u64; 5];
                        unsafe {
                            __faber_clif_v1_wide_limbs_store(
                                std::ptr::null(),
                                dst.as_mut_ptr().cast(),
                                src.as_ptr().cast(),
                                i32::from(dst_bits),
                                i32::from(signed),
                                policy,
                                std::ptr::null(),
                                0,
                            );
                        }
                        match expected {
                            Some(expected) => assert_slot(&dst, dst_bits, signed, false, &expected),
                            None => assert_slot(
                                &dst,
                                dst_bits,
                                signed,
                                false,
                                &vec![0; core_limbs::limb_count(dst_bits)],
                            ),
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn wide_conversion_overlapping_store() {
    for (src_index, dst_index) in [(0, 0), (0, 1), (1, 0)] {
        for policy in [0, 1, 2] {
            let mut storage = [0_u64; 8];
            let base = storage.as_mut_ptr();
            unsafe {
                __faber_clif_v1_wide_limbs_from_i128(
                    std::ptr::null(),
                    base.add(src_index).cast(),
                    -7,
                    -1,
                    128,
                    1,
                    0,
                );
            }
            let source = core_limbs::limbs_from_i128_buf(-7, 128);
            let expected = match policy {
                1 => core_limbs::store_wrapping(&source, 128, true, 96),
                2 => core_limbs::store_saturating(&source, 128, true, 96, true),
                _ => match core_limbs::store_trapping(&source, 128, true, 96, true) {
                    Some(value) => value,
                    None => return,
                },
            };
            unsafe {
                __faber_clif_v1_wide_limbs_store(
                    std::ptr::null(),
                    base.add(dst_index).cast(),
                    base.add(src_index).cast(),
                    96,
                    1,
                    policy,
                    std::ptr::null(),
                    0,
                );
            }
            let result = unsafe { std::slice::from_raw_parts(base.add(dst_index), 3) };
            assert_slot(result, 96, true, false, &expected);
        }
    }
}

#[test]
fn wide_conversion_from_i128_widening_extension() {
    for bits in [129_u16, 192, 193, 256] {
        let count = core_limbs::limb_count(bits);
        for value in [
            i128::MIN,
            i128::MIN + 1,
            -(1_i128 << 95),
            -1,
            0,
            1_i128 << 95,
            i128::MAX,
        ] {
            let raw = value.cast_unsigned();
            for (signed, is_bits) in [(true, false), (false, false), (false, true), (true, true)] {
                let mut slot = [0xAAAA_AAAA_AAAA_AAAA_u64; 5];
                unsafe {
                    __faber_clif_v1_wide_limbs_from_i128(
                        std::ptr::null(),
                        slot.as_mut_ptr().cast(),
                        raw as i64,
                        (raw >> 64) as i64,
                        i32::from(bits),
                        i32::from(signed),
                        i32::from(is_bits),
                    );
                }
                let expected = if !is_bits && signed {
                    core_limbs::limbs_from_i128_buf(value, bits).to_vec()
                } else {
                    let mut limbs = vec![0_u64; count];
                    limbs[0] = raw as u64;
                    limbs[1] = (raw >> 64) as u64;
                    limbs
                };
                assert_slot(&slot, bits, signed, is_bits, &expected);
            }
        }
    }
}
