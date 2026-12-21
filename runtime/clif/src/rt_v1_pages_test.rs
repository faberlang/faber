use crate::arena::{Arena, ArenaPointer};
use crate::numeric::__faber_clif_v1_parse_status;
use crate::rt_v1::{__faber_rt_v1_valor_get_i64_or, __faber_rt_v1_valor_is, VALOR_CLASS_NUMERUS};
use crate::rt_v1_instans::{__faber_rt_v1_valor_get_u64_or, __faber_rt_v1_valor_u64};
use crate::rt_v1_pages::*;
use crate::text::{text_bytes, text_new, text_str};
use crate::values::{Present, TAG_INF, TAG_INT, TAG_TEXT, TAG_U64};
use crate::wide_limbs::read_wide_bits_limbs;
use crate::with_run_arena;

fn make_bytes_handle(arena: *const Arena, raw: &[u8]) -> *const u8 {
    let total = size_of::<i64>() + raw.len();
    let ptr = unsafe { &*arena }.alloc_raw(total, align_of::<i64>());
    unsafe {
        std::ptr::write_unaligned(ptr.cast::<i64>(), raw.len() as i64);
        if !raw.is_empty() {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), ptr.add(size_of::<i64>()), raw.len());
        }
    }
    ptr.cast_const()
}

fn read_bytes_handle(handle: *const u8) -> Vec<u8> {
    unsafe {
        let len = std::ptr::read_unaligned(handle.cast::<i64>()) as usize;
        std::slice::from_raw_parts(handle.add(size_of::<i64>()), len).to_vec()
    }
}

#[test]
fn pages_lifecycle_bitop_get_lists_bytes_and_format() {
    unsafe {
        with_run_arena(Vec::new(), |raw| {
            let arena = raw.cast::<Arena>();
            let zero = __faber_rt_v1_pages_zero(arena, 1);
            assert!(!zero.is_null());
            let cloned = __faber_rt_v1_pages_clone(arena, zero);
            assert!(!cloned.is_null());
            assert_eq!(__faber_rt_v1_pages_eq(arena, zero, cloned), 1);
            assert_eq!(
                __faber_rt_v1_pages_eq(arena, std::ptr::null(), std::ptr::null()),
                1
            );
            assert_eq!(__faber_rt_v1_pages_eq(arena, zero, std::ptr::null()), 0);
            assert!(__faber_rt_v1_pages_clone(arena, std::ptr::null()).is_null());

            // Bitwise NOT produces all-ones words; XOR with zero stays all-ones; AND with zero is zero.
            let ones = __faber_rt_v1_pages_bitop(arena, 3, zero, zero);
            assert_eq!(__faber_rt_v1_pages_eq(arena, zero, ones), 0);
            let xor_back = __faber_rt_v1_pages_bitop(arena, 2, ones, ones);
            assert_eq!(__faber_rt_v1_pages_eq(arena, zero, xor_back), 1);
            let or_ones = __faber_rt_v1_pages_bitop(arena, 1, zero, ones);
            assert_eq!(__faber_rt_v1_pages_eq(arena, ones, or_ones), 1);
            let and_zero = __faber_rt_v1_pages_bitop(arena, 0, zero, ones);
            assert_eq!(__faber_rt_v1_pages_eq(arena, zero, and_zero), 1);

            // pages_get returns a self-describing 1024-bit wide-bits handle (16 limbs).
            let blk = __faber_rt_v1_pages_get(arena, ones, 0);
            let (bits, limbs) = read_wide_bits_limbs(blk);
            assert_eq!(bits, 1024);
            assert_eq!(limbs.len(), 16);
            assert!(limbs.iter().all(|&l| l == u64::MAX));

            // w32 list round-trip and mismatch status.
            let w32_arr = __faber_rt_v1_pages_to_w32_list(arena, ones);
            assert_eq!((*(*w32_arr).list).items.len(), 32);
            let from_w32 = __faber_rt_v1_pages_from_w32_list(arena, w32_arr, 1);
            assert!(!from_w32.is_null());
            assert_eq!(__faber_clif_v1_parse_status(arena), 0);
            assert_eq!(__faber_rt_v1_pages_eq(arena, ones, from_w32), 1);
            let bad_w32 = __faber_rt_v1_pages_from_w32_list(arena, w32_arr, 2);
            assert!(bad_w32.is_null());
            assert_eq!(__faber_clif_v1_parse_status(arena), 1);

            // b32 list round-trip and mismatch status.
            let b32_arr = __faber_rt_v1_pages_to_b32_list(arena, ones);
            assert_eq!((*(*b32_arr).list).items.len(), 1024);
            let from_b32 = __faber_rt_v1_pages_from_b32_list(arena, b32_arr, 1);
            assert!(!from_b32.is_null());
            assert_eq!(__faber_clif_v1_parse_status(arena), 0);
            assert_eq!(__faber_rt_v1_pages_eq(arena, ones, from_b32), 1);
            assert!(__faber_rt_v1_pages_from_b32_list(arena, std::ptr::null(), 1).is_null());
            assert_eq!(__faber_clif_v1_parse_status(arena), 1);

            // b8 list round-trip with distinct byte pattern in LE vs BE word order.
            let mut pattern = vec![0u8; 4096];
            pattern[0] = 0x11;
            pattern[1] = 0x22;
            pattern[2] = 0x33;
            pattern[3] = 0x44;
            let pat_handle = make_bytes_handle(arena, &pattern);
            let pages_le = __faber_rt_v1_pages_from_bytes(arena, pat_handle, 1, 0);
            assert!(!pages_le.is_null());
            assert_eq!(__faber_clif_v1_parse_status(arena), 0);

            let bytes_le = __faber_rt_v1_pages_to_bytes(arena, pages_le, 0);
            assert_eq!(read_bytes_handle(bytes_le), pattern);
            let bytes_be = __faber_rt_v1_pages_to_bytes(arena, pages_le, 1);
            assert_eq!(&read_bytes_handle(bytes_be)[..4], &[0x44, 0x33, 0x22, 0x11]);

            let b8_arr = __faber_rt_v1_pages_to_b8_list(arena, pages_le, 0);
            assert_eq!((*(*b8_arr).list).items.len(), 4096);
            let from_b8 = __faber_rt_v1_pages_from_b8_list(arena, b8_arr, 1, 0);
            assert!(!from_b8.is_null());
            assert_eq!(__faber_clif_v1_parse_status(arena), 0);
            assert_eq!(__faber_rt_v1_pages_eq(arena, pages_le, from_b8), 1);

            // Short bytes buffer fails with status 1 and returns null.
            let short = make_bytes_handle(arena, &[1, 2, 3]);
            assert!(__faber_rt_v1_pages_from_bytes(arena, short, 1, 0).is_null());
            assert_eq!(__faber_clif_v1_parse_status(arena), 1);
            assert_eq!(
                read_bytes_handle(__faber_rt_v1_pages_to_bytes(arena, std::ptr::null(), 0)),
                Vec::<u8>::new()
            );

            // Format matches values.rs TAG_PAGES display path (and empty on null).
            let fmt = __faber_rt_v1_pages_format(arena, zero);
            assert_eq!(text_str(text_bytes(fmt)), (zero as i64).to_string());
            assert_eq!(
                text_str(text_bytes(__faber_rt_v1_pages_format(
                    arena,
                    std::ptr::null()
                ))),
                ""
            );
        });
    }
}

#[test]
fn matrix_new_get_set_eq_compare_format_and_duplicate() {
    unsafe {
        with_run_arena(Vec::new(), |raw| {
            let arena = raw.cast::<Arena>();
            let m = __faber_rt_v1_matrix_new(arena, 2, 2, TAG_INT);
            assert!(!m.is_null());
            for (idx, val) in [1_i64, 2, 3, 4].into_iter().enumerate() {
                __faber_rt_v1_matrix_set(arena, m, idx as i64, val);
            }
            for (idx, expected) in [1_i64, 2, 3, 4].into_iter().enumerate() {
                assert_eq!(__faber_rt_v1_matrix_get(arena, m, idx as i64), expected);
            }

            let fmt = __faber_rt_v1_matrix_format(arena, m);
            assert_eq!(text_str(text_bytes(fmt)), "[1, 2, 3, 4]");
            assert_eq!(
                text_str(text_bytes(__faber_rt_v1_matrix_format(
                    arena,
                    std::ptr::null()
                ))),
                "[]"
            );

            let dup = __faber_rt_v1_matrix_duplicate(arena, m);
            assert!(!dup.is_null());
            assert_ne!(dup, m);
            assert_eq!(__faber_rt_v1_matrix_eq(arena, m, dup), 1);
            assert_eq!(__faber_rt_v1_matrix_compare(arena, m, dup), 0);
            assert!(__faber_rt_v1_matrix_duplicate(arena, std::ptr::null()).is_null());

            __faber_rt_v1_matrix_set(arena, dup, 3, 99);
            assert_eq!(__faber_rt_v1_matrix_get(arena, m, 3), 4);
            assert_eq!(__faber_rt_v1_matrix_get(arena, dup, 3), 99);
            assert_eq!(__faber_rt_v1_matrix_eq(arena, m, dup), 0);
            assert_eq!(__faber_rt_v1_matrix_compare(arena, m, dup), -1);
            assert_eq!(__faber_rt_v1_matrix_compare(arena, dup, m), 1);

            assert_eq!(
                __faber_rt_v1_matrix_eq(arena, std::ptr::null(), std::ptr::null()),
                1
            );
            assert_eq!(__faber_rt_v1_matrix_eq(arena, m, std::ptr::null()), 0);
            assert_eq!(
                __faber_rt_v1_matrix_compare(arena, std::ptr::null(), std::ptr::null()),
                0
            );
            assert_eq!(__faber_rt_v1_matrix_compare(arena, std::ptr::null(), m), -1);
            assert_eq!(__faber_rt_v1_matrix_compare(arena, m, std::ptr::null()), 1);
        });
    }
}

#[test]
fn valor_u64_boxing_and_extraction_round_trips() {
    unsafe {
        with_run_arena(Vec::new(), |raw| {
            let arena = raw.cast::<Arena>();
            let mut ok: i8 = -1;

            // Values <= i64::MAX box as TAG_INT matching CLIF dynamic.rs.
            let zero = __faber_rt_v1_valor_u64(arena, 0);
            assert_eq!((*zero).tag, TAG_INT);
            assert_eq!(
                __faber_rt_v1_valor_is(arena, zero, VALOR_CLASS_NUMERUS, 0),
                1
            );
            assert_eq!(__faber_rt_v1_valor_get_u64_or(arena, zero, 77, &mut ok), 0);
            assert_eq!(ok, 1);

            let imax = __faber_rt_v1_valor_u64(arena, i64::MAX as u64);
            assert_eq!((*imax).tag, TAG_INT);
            assert_eq!(
                __faber_rt_v1_valor_get_u64_or(arena, imax, 77, &mut ok),
                i64::MAX as u64
            );
            assert_eq!(ok, 1);
            assert_eq!(__faber_rt_v1_valor_get_i64_or(arena, imax, -1), i64::MAX);

            // Values > i64::MAX box as TAG_U64 and round-trip without truncation.
            let above_imax = (i64::MAX as u64) + 1;
            let boxed_hi = __faber_rt_v1_valor_u64(arena, above_imax);
            assert_eq!((*boxed_hi).tag, TAG_U64);
            assert_eq!(
                __faber_rt_v1_valor_is(arena, boxed_hi, VALOR_CLASS_NUMERUS, 0),
                1
            );
            assert_eq!(
                __faber_rt_v1_valor_get_u64_or(arena, boxed_hi, 77, &mut ok),
                above_imax
            );
            assert_eq!(ok, 1);

            let umax = __faber_rt_v1_valor_u64(arena, u64::MAX);
            assert_eq!((*umax).tag, TAG_U64);
            assert_eq!(
                __faber_rt_v1_valor_get_u64_or(arena, umax, 77, &mut ok),
                u64::MAX
            );
            assert_eq!(ok, 1);
            assert_eq!(__faber_rt_v1_valor_get_i64_or(arena, umax, -99), -99);

            // Negative TAG_INT is rejected with ok = 0 and fallback returned.
            let neg = arena.put(Present {
                tag: TAG_INT,
                bits: -1,
            });
            assert_eq!(__faber_rt_v1_valor_get_u64_or(arena, neg, 42, &mut ok), 42);
            assert_eq!(ok, 0);

            // Null and non-numeric tags are rejected.
            assert_eq!(
                __faber_rt_v1_valor_get_u64_or(arena, std::ptr::null(), 55, &mut ok),
                55
            );
            assert_eq!(ok, 0);
            let txt = arena.put(Present {
                tag: TAG_TEXT,
                bits: text_new(arena, b"123") as i64,
            });
            assert_eq!(__faber_rt_v1_valor_get_u64_or(arena, txt, 66, &mut ok), 66);
            assert_eq!(ok, 0);

            // In-range TAG_INF succeeds; out-of-range and negative TAG_INF fail.
            let inf_umax = crate::inf::make(arena, crate::magnus::Magnus::from_u64(u64::MAX));
            let inf_ok = arena.put(Present {
                tag: TAG_INF,
                bits: inf_umax as i64,
            });
            assert_eq!(
                __faber_rt_v1_valor_get_u64_or(arena, inf_ok, 11, &mut ok),
                u64::MAX
            );
            assert_eq!(ok, 1);

            let inf_too_big = crate::inf::make(
                arena,
                crate::magnus::Magnus::from_u64(u64::MAX) + crate::magnus::Magnus::from_u64(1),
            );
            let inf_hi = arena.put(Present {
                tag: TAG_INF,
                bits: inf_too_big as i64,
            });
            assert_eq!(
                __faber_rt_v1_valor_get_u64_or(arena, inf_hi, 22, &mut ok),
                22
            );
            assert_eq!(ok, 0);

            let inf_neg = crate::inf::make(arena, crate::magnus::Magnus::from_i64(-5));
            let inf_n = arena.put(Present {
                tag: TAG_INF,
                bits: inf_neg as i64,
            });
            assert_eq!(
                __faber_rt_v1_valor_get_u64_or(arena, inf_n, 33, &mut ok),
                33
            );
            assert_eq!(ok, 0);

            // Null ok_out is tolerated.
            assert_eq!(
                __faber_rt_v1_valor_get_u64_or(arena, umax, 0, std::ptr::null_mut()),
                u64::MAX
            );
        });
    }
}
