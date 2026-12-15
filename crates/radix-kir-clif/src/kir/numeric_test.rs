//! Exact 64-bit arithmetic, shifts, conversions, loops and constants at the
//! edges of the 64-bit carrier, JIT-compiled through the Cranelift printer and
//! compared with the oracle where it runs the operation, and with the stated
//! value where it does not.

use super::lane_tests::{assert_matches_oracle, grid, native, one_stage};
use radix_kir::build::KernelBuilder;
use radix_kir::build::expr::{
    self, convert, convert_with, lit_f64, lit_int, lit_u32, lit_u64, shl, shr, sub,
};
use radix_kir::ir::{ArithOp, Expr, Rounding, StorePolicy};
use radix_kir::param::Access;
use radix_kir::{Program, ScalarType, Size};
use radix_kir_oracle::{Buffer, Memory};

const TWO_63: u64 = 1 << 63;

/// `out[0] = value`, in a buffer of `ty`, over one lane.
fn one_cell(ty: ScalarType, value: Expr) -> (Program, Memory) {
    let mut k = KernelBuilder::new("cell");
    let out = k.buffer("out", ty, Access::Write);
    k.store(out.at(lit_u32(0)), value);
    let program = one_stage(k.finish(), grid(1));
    let memory = Memory::new().with_buffer("out", Buffer::zeroed(ty, 1));
    (program, memory)
}

/// The cell as a little-endian word, after the oracle and the native run agree.
fn agreed(ty: ScalarType, value: Expr) -> u64 {
    let (program, memory) = one_cell(ty, value);
    assert_matches_oracle(&program, &memory, &[(0, 1)]);
    word(&native(&program, &memory, &[(0, 1)]).buffers["out"])
}

fn word(bytes: &[u8]) -> u64 {
    let mut word = [0u8; 8];
    word[..bytes.len().min(8)].copy_from_slice(&bytes[..bytes.len().min(8)]);
    u64::from_le_bytes(word)
}

#[test]
fn mul_hi_reads_its_operands_as_unsigned_or_signed_by_type() {
    let cell = |ty, value| {
        let (program, memory) = one_cell(ty, value);
        let got = native(&program, &memory, &[(0, 1)]);
        assert_eq!(got.status[0], 0, "{:?}", got.status);
        word(&got.buffers["out"])
    };
    // (2^64 - 1) * 3 = 2 * 2^64 + (2^64 - 3).
    assert_eq!(
        cell(ScalarType::U64, expr::mul_hi(lit_u64(u64::MAX), lit_u64(3))),
        2
    );
    assert_eq!(
        cell(ScalarType::U64, expr::mul_hi(lit_u64(TWO_63), lit_u64(2))),
        1
    );
    // -2^63 * 2 = -2^64: the high word is -1.
    assert_eq!(
        cell(
            ScalarType::I64,
            expr::mul_hi(
                lit_int(ScalarType::I64, i128::from(i64::MIN)),
                lit_int(ScalarType::I64, 2)
            )
        ),
        u64::MAX
    );
}

#[test]
fn a_u64_shift_count_is_unsigned_in_a_wrapping_and_a_raw_bits_shift() {
    let wrap = |x, count: u64| {
        Expr::arith(
            ArithOp::WrapShl,
            lit_int(ScalarType::I64, x),
            lit_u64(count),
        )
    };
    assert_eq!(agreed(ScalarType::I64, wrap(1, TWO_63)), 0);
    assert_eq!(agreed(ScalarType::I64, wrap(1, u64::MAX)), 0);
    assert_eq!(agreed(ScalarType::I64, wrap(1, 3)), 8);
    let bits = |x: i128| lit_int(ScalarType::B64, x);
    assert_eq!(agreed(ScalarType::B64, shl(bits(1), lit_u64(TWO_63))), 0);
    assert_eq!(agreed(ScalarType::B64, shr(bits(1), lit_u64(TWO_63))), 0);
    assert_eq!(agreed(ScalarType::B64, shl(bits(1), lit_u64(4))), 16);
}

#[test]
fn an_exact_left_shift_of_zero_is_zero_by_any_count() {
    let signed = |count: i128| shl(lit_int(ScalarType::I64, 0), lit_int(ScalarType::I64, count));
    assert_eq!(agreed(ScalarType::I64, signed(64)), 0);
    assert_eq!(agreed(ScalarType::I64, signed(100)), 0);
    let unsigned = |count: u64| shl(lit_u64(0), lit_u64(count));
    assert_eq!(agreed(ScalarType::U64, unsigned(64)), 0);
    assert_eq!(agreed(ScalarType::U64, unsigned(70)), 0);
}

#[test]
fn a_wrapping_conversion_of_a_float_past_2_to_the_63_reduces_modulo_2_to_the_64() {
    let wrapping = |value: f64, to| {
        convert_with(
            lit_f64(value),
            to,
            StorePolicy::Wrapping,
            Rounding::NearestEven,
        )
    };
    // 1.5e19 is below 2^64 = 1.8446744073709552e19 and above 2^63.
    assert_eq!(
        agreed(ScalarType::U64, wrapping(1.5e19, ScalarType::U64)),
        15_000_000_000_000_000_000
    );
    assert_eq!(
        agreed(ScalarType::I64, wrapping(1.5e19, ScalarType::I64)) as i64,
        15_000_000_000_000_000_000u64.cast_signed()
    );
    // A float below zero still wraps into the unsigned word.
    assert_eq!(
        agreed(ScalarType::U64, wrapping(-1.0, ScalarType::U64)),
        u64::MAX
    );
}

#[test]
fn a_counted_loop_over_u64_bounds_compares_them_unsigned() {
    let first = TWO_63 - 2;
    let mut k = KernelBuilder::new("loop");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    k.for_range(lit_u64(first), lit_u64(TWO_63 + 1), Size::lit(1), |k, i| {
        let at = convert(sub(i, lit_u64(first)), ScalarType::U32);
        k.store(out.at(at), lit_u32(1));
    });
    let program = one_stage(k.finish(), grid(1));
    let memory = Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::U32, 3));
    assert_matches_oracle(&program, &memory, &[(0, 1)]);
    let got = native(&program, &memory, &[(0, 1)]);
    assert_eq!(
        got.buffers["out"],
        [1u32, 1, 1]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<u8>>()
    );
}

#[test]
fn a_raw_64_bit_constant_may_set_the_top_bit() {
    let value = 0x8000_0000_0000_0001u64;
    assert_eq!(
        agreed(ScalarType::B64, lit_int(ScalarType::B64, i128::from(value))),
        value
    );
}

#[test]
fn every_libm_function_a_kernel_can_call_is_in_the_symbol_table() {
    let names: Vec<&str> = super::math::libm_symbols()
        .iter()
        .map(|(name, _)| *name)
        .collect();
    for needed in [
        "exp", "exp2", "log", "log2", "sin", "cos", "tanh", "pow", "fmod", "atan2", "expf",
        "exp2f", "logf", "log2f", "sinf", "cosf", "tanhf", "powf", "fmodf", "atan2f",
    ] {
        assert!(names.contains(&needed), "{needed}");
    }
}

#[test]
fn ranged_store_policy_clamps_wraps_and_traps_across_i64_and_u64() {
    use radix_kir::ir::RangeStorePolicy;

    let ranged = |policy, lo, hi, val, to| {
        convert_with(
            val,
            to,
            StorePolicy::Ranged { policy, lo, hi },
            Rounding::NearestEven,
        )
    };
    // Saturating on i64 and u64 respects [lo, hi].
    assert_eq!(
        agreed(
            ScalarType::I64,
            ranged(
                RangeStorePolicy::Saturating,
                2,
                7,
                lit_int(ScalarType::I64, 15),
                ScalarType::I64
            )
        ),
        7
    );
    assert_eq!(
        agreed(
            ScalarType::U64,
            ranged(
                RangeStorePolicy::Saturating,
                2,
                7,
                lit_int(ScalarType::I64, -3),
                ScalarType::U64
            )
        ),
        2
    );
    assert_eq!(
        agreed(
            ScalarType::U64,
            ranged(
                RangeStorePolicy::Saturating,
                2,
                7,
                lit_u64(99),
                ScalarType::U64
            )
        ),
        7
    );
    // Wrapping on i64 and u64 reduces into [lo, hi].
    assert_eq!(
        agreed(
            ScalarType::I64,
            ranged(
                RangeStorePolicy::Wrapping,
                2,
                7,
                lit_int(ScalarType::I64, 9),
                ScalarType::I64
            )
        ),
        3
    );
    assert_eq!(
        agreed(
            ScalarType::U64,
            ranged(
                RangeStorePolicy::Wrapping,
                2,
                7,
                lit_u64(1),
                ScalarType::U64
            )
        ),
        7
    );
    // Trapping on i64 and u64 faults when outside [lo, hi], and succeeds inside [lo, hi].
    assert_eq!(
        agreed(
            ScalarType::I64,
            ranged(
                RangeStorePolicy::Trapping,
                2,
                7,
                lit_int(ScalarType::I64, 5),
                ScalarType::I64
            )
        ),
        5
    );
    assert_eq!(
        agreed(
            ScalarType::U64,
            ranged(
                RangeStorePolicy::Trapping,
                2,
                7,
                lit_u64(5),
                ScalarType::U64
            )
        ),
        5
    );
    for (to, val) in [
        (ScalarType::I64, lit_int(ScalarType::I64, 8)),
        (ScalarType::U64, lit_u64(1)),
        (ScalarType::U64, lit_u64(8)),
    ] {
        let (program, memory) = one_cell(to, ranged(RangeStorePolicy::Trapping, 2, 7, val, to));
        let report = radix_kir_oracle::run(&program, &mut memory.clone())
            .expect("oracle should report lane fault, not run error");
        assert!(
            matches!(
                report.fault,
                Some(radix_kir_oracle::FaultReport {
                    lane: 0,
                    kind: radix_kir_oracle::FaultKind::Trap(
                        radix_kir::semantics::NumericError::OutOfRange { .. }
                    ),
                })
            ),
            "expected oracle lane Fault(Trap(OutOfRange)) for {to:?}, got {:?}",
            report.fault
        );
        let got = native(&program, &memory, &[(0, 1)]);
        assert_ne!(got.status[0], 0, "expected trap for out-of-range {to:?}");
    }
}

#[test]
fn wrap_ranged_unsigned_uses_euclidean_lo_mod_for_negative_low() {
    use radix_kir::ir::RangeStorePolicy;

    let wrap = |lo, hi, val| {
        convert_with(
            val,
            ScalarType::I64,
            StorePolicy::Ranged {
                policy: RangeStorePolicy::Wrapping,
                lo,
                hi,
            },
            Rounding::NearestEven,
        )
    };
    // low=-5, high=5, span=11 → rem_euclid(low)=6; unsigned x=0 wraps to 0, not -5.
    assert_eq!(agreed(ScalarType::I64, wrap(-5, 5, lit_u64(0))), 0);
    assert_eq!(
        agreed(ScalarType::I64, wrap(-5, 5, lit_u64(6))),
        (-5i64) as u64
    );
}
