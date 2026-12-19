use super::*;

// Exercise the host ABI and compare with the arbitrary-width limb implementation.
fn compare(
    lhs: &[u64],
    l_bits: u16,
    l_signed: bool,
    rhs: &[u64],
    r_bits: u16,
    r_signed: bool,
    dst_bits: u16,
    dst_signed: bool,
    op: i32,
) {
    let mut l = vec![0_u64; wide_slot_words(l_bits)];
    let mut r = vec![0_u64; wide_slot_words(r_bits)];
    let mut actual = vec![0_u64; wide_slot_words(dst_bits)];
    let mut expected = vec![0_u64; wide_slot_words(dst_bits)];
    unsafe {
        write_wide_slot(l.as_mut_ptr().cast(), l_bits, l_signed, false, lhs);
        write_wide_slot(r.as_mut_ptr().cast(), r_bits, r_signed, false, rhs);
        let (_, ll) = header_and_limbs(l.as_ptr().cast());
        let (_, rl) = header_and_limbs(r.as_ptr().cast());
        let expected_limbs = match op {
            0 => core_limbs::limbs_add(ll, l_bits, l_signed, rl, r_bits, r_signed, dst_bits),
            1 => core_limbs::limbs_sub(ll, l_bits, l_signed, rl, r_bits, r_signed, dst_bits),
            2 => core_limbs::limbs_mul(ll, l_bits, l_signed, rl, r_bits, r_signed, dst_bits),
            3 => core_limbs::limbs_div_floor(ll, l_bits, l_signed, rl, r_bits, r_signed, dst_bits)
                .unwrap(),
            4 => core_limbs::limbs_rem_floor(ll, l_bits, l_signed, rl, r_bits, r_signed, dst_bits)
                .unwrap(),
            5 => core_limbs::limbs_int_bitwise(
                BitwiseOp::And,
                ll,
                l_bits,
                l_signed,
                rl,
                r_bits,
                r_signed,
                dst_bits,
            ),
            6 => core_limbs::limbs_int_bitwise(
                BitwiseOp::Or,
                ll,
                l_bits,
                l_signed,
                rl,
                r_bits,
                r_signed,
                dst_bits,
            ),
            7 => core_limbs::limbs_int_bitwise(
                BitwiseOp::Xor,
                ll,
                l_bits,
                l_signed,
                rl,
                r_bits,
                r_signed,
                dst_bits,
            ),
            _ => panic!("unsupported test operation"),
        };
        write_wide_slot(
            expected.as_mut_ptr().cast(),
            dst_bits,
            dst_signed,
            false,
            &expected_limbs,
        );
        __faber_clif_v1_wide_limbs_binop(
            std::ptr::null(),
            actual.as_mut_ptr().cast(),
            op,
            l.as_ptr().cast(),
            r.as_ptr().cast(),
            i32::from(dst_bits),
            i32::from(dst_signed),
        );
    }
    assert_eq!(
        actual, expected,
        "op={op}, widths={l_bits}/{r_bits}/{dst_bits}, signed={l_signed}/{r_signed}/{dst_signed}"
    );
}

#[test]
fn wide_binop_matches_limbs_at_boundaries() {
    let signed = [
        [0, 0],
        [1, 0],
        [7, 0],
        [u64::MAX, u64::MAX],
        [u64::MAX - 6, u64::MAX],
        [0, 1 << 63],
        [u64::MAX, (1 << 63) - 1],
    ];
    for lhs in &signed {
        for rhs in &signed {
            for op in 0..=7 {
                if (op == 3 || op == 4) && *rhs == [0, 0] {
                    continue;
                }
                compare(lhs, 128, true, rhs, 128, true, 128, true, op);
            }
        }
    }
    let unsigned = [[0, 0], [1, 0], [u64::MAX, 0], [0, 1], [u64::MAX, u64::MAX]];
    for lhs in &unsigned {
        for rhs in &unsigned {
            for op in 0..=7 {
                if (op == 3 || op == 4) && *rhs == [0, 0] {
                    continue;
                }
                compare(lhs, 128, false, rhs, 128, false, 128, false, op);
            }
        }
    }
}

#[test]
fn wide_binop_matches_limbs_for_mixed_widths_and_signs() {
    for op in 0..=7 {
        compare(
            &[u64::MAX, u64::MAX],
            97,
            true,
            &[3],
            65,
            false,
            128,
            true,
            op,
        );
        compare(
            &[13],
            65,
            false,
            &[u64::MAX - 2, u64::MAX],
            97,
            true,
            128,
            true,
            op,
        );
        // The 129-bit operand is outside the native representation.
        compare(&[1, 0, 1], 129, false, &[3], 65, false, 128, false, op);
        compare(
            &[u64::MAX, u64::MAX, 1],
            129,
            true,
            &[2],
            65,
            false,
            256,
            true,
            op,
        );
    }
}

#[test]
fn wide_add_sub_mul_scratch_classes_match_limbs() {
    for bits in [129, 192, 255, 256, 257, 511, 512, 513, u16::MAX] {
        for op in 0..=2 {
            // Narrow signed and unsigned inputs exercise extension into every class.
            compare(&[u64::MAX - 6], 64, true, &[3], 2, false, bits, true, op);
            compare(&[u64::MAX], 64, false, &[1], 1, false, bits, false, op);
        }
    }
}

#[test]
fn wide_binop_division_by_zero_traps() {
    if let Ok(op) = std::env::var("WIDE_BINOP_ZERO_CASE") {
        let op: i32 = op.parse().unwrap();
        let mut lhs = [0_u64; 5];
        let mut rhs = [0_u64; 5];
        let mut out = [0_u64; 5];
        unsafe {
            write_wide_slot(lhs.as_mut_ptr().cast(), 256, true, false, &[1, 0]);
            write_wide_slot(rhs.as_mut_ptr().cast(), 256, true, false, &[0, 0]);
            __faber_clif_v1_wide_limbs_binop(
                std::ptr::null(),
                out.as_mut_ptr().cast(),
                op,
                lhs.as_ptr().cast(),
                rhs.as_ptr().cast(),
                256,
                1,
            );
        }
        panic!("division by zero did not trap");
    }
    for op in ["3", "4"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["wide_binop_division_by_zero_traps", "--nocapture"])
            .env("WIDE_BINOP_ZERO_CASE", op)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(trap_text::NUMERUS_DIVISION_FAILED)
        );
    }
}

#[test]
fn wide_division_extends_and_truncates_only_the_result() {
    for bits in [129, 256, 513, u16::MAX] {
        for op in [3, 4] {
            compare(&[u64::MAX - 6], 64, true, &[3], 64, false, bits, true, op);
            compare(&[7], 64, false, &[u64::MAX - 2], 64, true, bits, true, op);
        }
    }
    // The high operand words remain relevant even when the destination is narrow.
    for op in [3, 4] {
        compare(
            &[7, 0, 0, 0, 1],
            257,
            false,
            &[3, 1],
            128,
            false,
            65,
            false,
            op,
        );
    }
}
