use super::*;

fn binop(base: &[u64], exponent: u64, signed: bool, op: i32) -> [u64; 3] {
    let mut lhs = [0_u64; 3];
    let mut rhs = [0_u64; 3];
    let mut out = [0_u64; 3];
    // Slots have a header and two limbs and stay live through the runtime call.
    unsafe {
        write_wide_slot(lhs.as_mut_ptr().cast(), 128, signed, false, base);
        write_wide_slot(rhs.as_mut_ptr().cast(), 128, false, false, &[exponent, 0]);
        __faber_clif_v1_wide_limbs_binop(
            std::ptr::null(),
            out.as_mut_ptr().cast(),
            op,
            lhs.as_ptr().cast(),
            rhs.as_ptr().cast(),
            128,
            i32::from(signed),
        );
    }
    out
}

#[test]
fn wide_pow_runtime_checked_and_mul_wraps() {
    assert_eq!(&binop(&[10, 0], 3, false, 10)[1..], &[1000, 0]);
    assert_eq!(
        &binop(&[u64::MAX, u64::MAX], 2, false, 2)[1..],
        &[u64::MAX - 1, u64::MAX]
    );
    assert_eq!(
        &binop(&[u64::MAX - 1, u64::MAX], 127, true, 10)[1..],
        &[0, 1 << 63]
    );
}

#[test]
fn wide_pow_runtime_overflow_traps() {
    if let Ok(case) = std::env::var("WIDE_POW_OVERFLOW_CASE") {
        match case.as_str() {
            "two" => {
                binop(&[2, 0], 128, false, 10);
            }
            "ten" => {
                binop(&[10, 0], 40, false, 10);
            }
            "signed" => {
                binop(&[2, 0], 127, true, 10);
            }
            _ => unreachable!(),
        }
        panic!("overflow did not trap");
    }
    for case in ["two", "ten", "signed"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["wide_pow_runtime_overflow_traps", "--nocapture"])
            .env("WIDE_POW_OVERFLOW_CASE", case)
            .output()
            .unwrap();
        assert!(!output.status.success(), "{case}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(trap_text::NUMERUS_OVERFLOW),
            "{case}: {:?}",
            output
        );
    }
}

#[test]
fn wide_shift_runtime_preserves_sign_and_high_bits() {
    assert_eq!(&binop(&[1, 0], 127, false, 8)[1..], &[0, 1 << 63]);
    assert_eq!(
        &binop(&[u64::MAX, u64::MAX], 127, true, 8)[1..],
        &[0, 1 << 63]
    );
    assert_eq!(&binop(&[0, 0], 200, true, 8)[1..], &[0, 0]);
}

#[test]
fn wide_shift_runtime_lost_bits_trap() {
    if let Ok(case) = std::env::var("WIDE_SHIFT_OVERFLOW_CASE") {
        match case.as_str() {
            "unsigned" => {
                binop(&[3, 0], 127, false, 8);
            }
            "positive_signed" => {
                binop(&[1, 0], 127, true, 8);
            }
            "negative_signed" => {
                binop(&[u64::MAX - 1, u64::MAX], 127, true, 8);
            }
            _ => unreachable!(),
        }
        panic!("overflow did not trap");
    }
    for case in ["unsigned", "positive_signed", "negative_signed"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["wide_shift_runtime_lost_bits_trap", "--nocapture"])
            .env("WIDE_SHIFT_OVERFLOW_CASE", case)
            .output()
            .unwrap();
        assert!(!output.status.success(), "{case}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(trap_text::NUMERUS_OVERFLOW),
            "{case}: {output:?}"
        );
    }
}

#[test]
fn wide_shift_runtime_negative_count_traps_for_zero() {
    if std::env::var_os("WIDE_SHIFT_NEGATIVE_CASE").is_some() {
        let mut lhs = [0_u64; 3];
        let mut rhs = [0_u64; 3];
        let mut out = [0_u64; 3];
        // The slots remain live for the call and carry a signed -1 count.
        unsafe {
            write_wide_slot(lhs.as_mut_ptr().cast(), 128, true, false, &[0, 0]);
            write_wide_slot(
                rhs.as_mut_ptr().cast(),
                128,
                true,
                false,
                &[u64::MAX, u64::MAX],
            );
            __faber_clif_v1_wide_limbs_binop(
                std::ptr::null(),
                out.as_mut_ptr().cast(),
                8,
                lhs.as_ptr().cast(),
                rhs.as_ptr().cast(),
                128,
                1,
            );
        }
        panic!("negative count did not trap");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "wide_shift_runtime_negative_count_traps_for_zero",
            "--nocapture",
        ])
        .env("WIDE_SHIFT_NEGATIVE_CASE", "1")
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains(trap_text::NEGATIVE_SHIFT_COUNT));
}
