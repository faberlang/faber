//! Exact decimal list reductions and their separate scale-8 store boundary.

use super::*;

fn sum(values: &[(i128, u32)]) -> *const u8 {
    let arena = crate::test_arena_ptr();
    let items: Vec<_> = values
        .iter()
        .map(|&(carrier, scale)| (crate::TAG_DEC, make(arena, carrier, scale) as i64))
        .collect();
    let list = crate::list_new_from(arena, &items);
    // SAFETY: every list payload above is a live decimal from this arena.
    unsafe { __faber_clif_v1_list_sum_dec(arena, list) }
}

#[test]
fn decimal_sum_is_exact_and_empty_sum_is_decimal_zero() {
    for (values, expected) in [
        (vec![], "0"),
        (
            vec![(10_000_000, 8), (20_000_000, 8), (30_000_000, 8)],
            "0.6",
        ),
        (vec![(5, 9), (5, 9)], "0.00000001"),
        (
            vec![
                (i128::from(i64::MAX), 8),
                (i128::from(i64::MAX), 8),
                (-i128::from(i64::MAX), 8),
            ],
            "92233720368.54775807",
        ),
    ] {
        assert_eq!(unsafe { text(sum(&values)) }, expected);
    }
}

#[test]
fn decimal_sum_rounds_half_even_only_when_stored() {
    let arena = crate::test_arena_ptr();
    for (values, exact, stored) in [
        ([(5, 9), (0, 8)], "0.000000005", "0"),
        ([(5, 9), (10, 9)], "0.000000015", "0.00000002"),
        ([(15, 9), (10, 9)], "0.000000025", "0.00000002"),
        ([(-15, 9), (-10, 9)], "-0.000000025", "-0.00000002"),
    ] {
        let result = sum(&values);
        assert_eq!(unsafe { text(result) }, exact);
        let result = unsafe { __faber_clif_v1_dec_store(arena, result) };
        assert!(!result.is_null());
        assert_eq!(unsafe { text(result) }, stored);
    }
}

#[test]
fn decimal_sum_keeps_out_of_slot_totals_until_a_store() {
    let arena = crate::test_arena_ptr();
    let result = sum(&[(i128::from(i64::MAX), 8), (1, 8)]);
    assert_eq!(unsafe { text(result) }, "92233720368.54775808");
    assert!(unsafe { __faber_clif_v1_dec_store(arena, result) }.is_null());
}
