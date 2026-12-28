use super::*;
use crate::list::{__faber_clif_v1_list_get, __faber_clif_v1_list_new, __faber_clif_v1_list_push};
use std::sync::{Arc, Barrier};

#[test]
fn concurrent_wide_index_conversion_and_list_access() {
    let barrier = Arc::new(Barrier::new(4));
    std::thread::scope(|scope| {
        for (text, signed, expected) in [
            ("0", 1, Some(0)),
            ("1", 0, Some(1)),
            ("18446744073709551616", 0, None),
            ("-9223372036854775809", 1, None),
        ] {
            let barrier = barrier.clone();
            scope.spawn(move || {
                let arena = Arena::new();
                let arena = &raw const arena;
                let mut wide = [0_u64; 3];
                unsafe {
                    __faber_clif_v1_wide_limbs_from_dec(
                        arena,
                        wide.as_mut_ptr().cast(),
                        text.as_ptr(),
                        text.len() as i64,
                        128,
                        signed,
                        0,
                    );
                    let list = __faber_clif_v1_list_new(arena);
                    __faber_clif_v1_list_push(arena, list, crate::values::TAG_INT, 41);
                    __faber_clif_v1_list_push(arena, list, crate::values::TAG_INT, 42);
                    let mut failures = 0;
                    for _ in 0..10000 {
                        barrier.wait();
                        let mut index = -999;
                        let status = __faber_clif_v1_wide_limbs_index(
                            arena,
                            wide.as_ptr().cast(),
                            &mut index,
                        );
                        barrier.wait();
                        match expected {
                            Some(value) if status == 0 && index == value => {
                                if __faber_clif_v1_list_get(arena, list, index) != 41 + value {
                                    failures += 1;
                                }
                            }
                            None if status == 1 && index == -999 => {}
                            _ => failures += 1,
                        }
                    }
                    assert_eq!(failures, 0, "incorrect conversion for {text}");
                }
            });
        }
    });
}

#[test]
fn wide_index_conversion_i64_boundaries() {
    for (text, signed, expected) in [
        ("9223372036854775807", 1, Some(i64::MAX)),
        ("-9223372036854775808", 1, Some(i64::MIN)),
        ("9223372036854775808", 0, None),
    ] {
        let mut wide = [0_u64; 3];
        let mut result = 17;
        unsafe {
            __faber_clif_v1_wide_limbs_from_dec(
                std::ptr::null(),
                wide.as_mut_ptr().cast(),
                text.as_ptr(),
                text.len() as i64,
                128,
                signed,
                0,
            );
            let status = __faber_clif_v1_wide_limbs_index(
                std::ptr::null(),
                wide.as_ptr().cast(),
                &mut result,
            );
            assert_eq!(status, i32::from(expected.is_none()));
            assert_eq!(result, expected.unwrap_or(17));
        }
    }
}

#[test]
fn wide_index_symbol_resolves_to_production_conversion() {
    let (_, address) = crate::runtime_symbols()
        .into_iter()
        .find(|(name, _)| *name == "__faber_clif_v1_wide_limbs_index")
        .expect("wide index JIT symbol");
    assert_eq!(address, __faber_clif_v1_wide_limbs_index as *const u8);
}

#[test]
fn wide_integer_extent_preserves_naturals_and_rejects_invalid_values() {
    for (text, signed, bits_value, expected) in [
        ("0", 0, 0, Ok(0)),
        ("4", 0, 0, Ok(4)),
        ("18446744073709551615", 0, 0, Ok(u64::MAX)),
        ("18446744073709551616", 0, 0, Err(WideExtentError::Overflow)),
        ("-1", 1, 0, Err(WideExtentError::Negative)),
        ("4", 0, 1, Err(WideExtentError::NotInteger)),
    ] {
        let mut wide = [0_u64; 3];
        // SAFETY: `wide` is a correctly sized 128-bit slot and `text` is live.
        unsafe {
            __faber_clif_v1_wide_limbs_from_dec(
                std::ptr::null(),
                wide.as_mut_ptr().cast(),
                text.as_ptr(),
                text.len() as i64,
                128,
                signed,
                bits_value,
            );
            assert_eq!(
                wide_integer_extent(wide.as_ptr().cast()),
                expected,
                "{text}"
            );
        }
    }
}
