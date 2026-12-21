use crate::arena::Arena;
use crate::rt_v1::{
    __faber_rt_v1_array_get, __faber_rt_v1_array_length, __faber_rt_v1_array_new,
    __faber_rt_v1_array_push, __faber_rt_v1_map_get, __faber_rt_v1_map_new, __faber_rt_v1_map_put,
    value_kind_to_tag,
};
use crate::rt_v1_collections::*;
use crate::text::{text_bytes, text_new, text_str};
use crate::values::TAG_INT;
use crate::with_run_arena;

fn mk_text(arena: *const Arena, s: &str) -> *const u8 {
    text_new(arena, s.as_bytes())
}

fn read_text(handle: *const u8) -> String {
    text_str(unsafe { text_bytes(handle) }).into_owned()
}

#[test]
fn value_kind_ptr_maps_explicitly_to_tag_int() {
    assert_eq!(value_kind_to_tag(7), TAG_INT);
}

#[test]
fn array_ops_cover_append_imm_slice_reverse_sort_opt_and_sum() {
    unsafe {
        with_run_arena(Vec::new(), |arena| {
            let arena = arena.cast::<Arena>();
            let arr = __faber_rt_v1_array_new(arena, 4); // VALUE_KIND_I64
            assert_eq!(__faber_rt_v1_array_is_empty(arena, arr), 1);
            __faber_rt_v1_array_push(arena, arr, 30);
            __faber_rt_v1_array_push(arena, arr, 10);
            __faber_rt_v1_array_push(arena, arr, 20);
            assert_eq!(__faber_rt_v1_array_is_empty(arena, arr), 0);
            assert_eq!(__faber_rt_v1_array_contains(arena, arr, 10), 1);
            assert_eq!(__faber_rt_v1_array_contains(arena, arr, 99), 0);
            assert_eq!(__faber_rt_v1_array_sum(arena, arr), 60);

            let extended = __faber_rt_v1_array_append_imm(arena, arr, 40);
            assert_eq!(__faber_rt_v1_array_length(arena, arr), 3);
            assert_eq!(__faber_rt_v1_array_length(arena, extended), 4);

            let sorted = __faber_rt_v1_array_sort(arena, arr);
            assert_eq!(__faber_rt_v1_array_get(arena, sorted, 0), 10);
            assert_eq!(__faber_rt_v1_array_get(arena, sorted, 1), 20);
            assert_eq!(__faber_rt_v1_array_get(arena, sorted, 2), 30);

            let rev = __faber_rt_v1_array_reverse(arena, sorted);
            assert_eq!(__faber_rt_v1_array_get(arena, rev, 0), 30);

            let sliced = __faber_rt_v1_array_range(arena, sorted, 1, 1, 3);
            assert_eq!(__faber_rt_v1_array_length(arena, sliced), 2);
            assert_eq!(__faber_rt_v1_array_get(arena, sliced, 0), 20);

            let mut out = 0_i64;
            assert_eq!(
                __faber_rt_v1_array_opt_out(arena, sorted, 2, 0, &mut out),
                1
            );
            assert_eq!(out, 10);
            assert_eq!(
                __faber_rt_v1_array_opt_out(arena, sorted, 3, 0, &mut out),
                1
            );
            assert_eq!(out, 30);
            assert_eq!(
                __faber_rt_v1_array_opt_out(arena, sorted, 1, 9, &mut out),
                0
            );

            let mut popped = 0_i64;
            assert_eq!(
                __faber_rt_v1_array_opt_out(arena, extended, 5, 0, &mut popped),
                1
            );
            assert_eq!(popped, 40);
            assert_eq!(__faber_rt_v1_array_length(arena, extended), 3);

            let cloned = __faber_rt_v1_array_clone(arena, arr);
            assert_eq!(__faber_rt_v1_array_eq(arena, arr, cloned), 1);
            __faber_rt_v1_array_reverse_in_place(arena, cloned);
            assert_eq!(__faber_rt_v1_array_get(arena, cloned, 0), 20);
            assert_eq!(__faber_rt_v1_array_get(arena, arr, 0), 30);
        });
    }
}

#[test]
fn map_ops_cover_contains_delete_keys_values_and_opt_out() {
    unsafe {
        with_run_arena(Vec::new(), |arena| {
            let arena = arena.cast::<Arena>();
            let map = __faber_rt_v1_map_new(arena, 14, 4); // text -> i64
            assert_eq!(__faber_rt_v1_map_is_empty(arena, map), 1);
            let k1 = mk_text(arena, "alpha");
            let k2 = mk_text(arena, "beta");
            __faber_rt_v1_map_put(arena, map, k1 as i64, 1);
            __faber_rt_v1_map_put(arena, map, k2 as i64, 2);
            assert_eq!(__faber_rt_v1_map_length(arena, map), 2);
            assert_eq!(__faber_rt_v1_map_contains(arena, map, k1 as i64), 1);
            assert_eq!(__faber_rt_v1_map_get(arena, map, k2 as i64), 2);

            let mut out = 0_i64;
            assert_eq!(
                __faber_rt_v1_map_get_opt_out(arena, map, k1 as i64, &mut out),
                1
            );
            assert_eq!(out, 1);
            let missing = mk_text(arena, "gamma");
            assert_eq!(
                __faber_rt_v1_map_get_opt_out(arena, map, missing as i64, &mut out),
                0
            );

            let keys = __faber_rt_v1_map_keys(arena, map);
            let vals = __faber_rt_v1_map_values(arena, map);
            assert_eq!(__faber_rt_v1_array_length(arena, keys), 2);
            assert_eq!(__faber_rt_v1_array_sum(arena, vals), 3);

            assert_eq!(__faber_rt_v1_map_delete(arena, map, k1 as i64), 1);
            assert_eq!(__faber_rt_v1_map_delete(arena, map, k1 as i64), 0);
            assert_eq!(__faber_rt_v1_map_length(arena, map), 1);
        });
    }
}

#[test]
fn text_split_join_slice_replace_format_spec_and_char_class() {
    unsafe {
        with_run_arena(Vec::new(), |arena| {
            let arena = arena.cast::<Arena>();
            let s = mk_text(arena, "  hello,world  ");
            let trimmed = __faber_rt_v1_text_trim(arena, s);
            assert_eq!(read_text(trimmed), "hello,world");
            assert_eq!(
                __faber_rt_v1_text_starts_with(arena, trimmed, mk_text(arena, "hel")),
                1
            );
            assert_eq!(
                __faber_rt_v1_text_ends_with(arena, trimmed, mk_text(arena, "rld")),
                1
            );
            assert_eq!(
                __faber_rt_v1_text_contains(arena, trimmed, mk_text(arena, ",wo")),
                1
            );
            assert_eq!(
                read_text(__faber_rt_v1_text_uppercase(arena, trimmed)),
                "HELLO,WORLD"
            );
            assert_eq!(
                read_text(__faber_rt_v1_text_replace(
                    arena,
                    trimmed,
                    mk_text(arena, ","),
                    mk_text(arena, " ")
                )),
                "hello world"
            );
            let parts = __faber_rt_v1_text_split(arena, trimmed, mk_text(arena, ","));
            assert_eq!(__faber_rt_v1_array_length(arena, parts), 2);
            let joined = __faber_rt_v1_text_join_list(arena, parts, mk_text(arena, "-"));
            assert_eq!(read_text(joined), "hello-world");

            let spec = mk_text(arena, "05");
            let formatted = __faber_rt_v1_format_int_spec(arena, 42, 0, 0, spec);
            assert_eq!(read_text(formatted), "00042");

            let fspec = mk_text(arena, ".2");
            let ffmt = __faber_rt_v1_format_float_spec(arena, 3.14159, 0, fspec);
            assert_eq!(read_text(ffmt), "3.14");

            assert_eq!(
                read_text(__faber_rt_v1_text_wide(arena, -1, 0, 1)),
                u64::MAX.to_string()
            );

            assert_eq!(__faber_rt_v1_char_class(arena, mk_text(arena, "7"), 0), 1);
            assert_eq!(__faber_rt_v1_char_class(arena, mk_text(arena, "A"), 1), 1);
            assert_eq!(__faber_rt_v1_char_class(arena, mk_text(arena, " "), 2), 1);
            assert_eq!(__faber_rt_v1_char_class(arena, mk_text(arena, "A"), 3), 1);
            assert_eq!(__faber_rt_v1_char_class(arena, mk_text(arena, "a"), 4), 1);

            let mut pi = 0_i64;
            assert_eq!(
                __faber_rt_v1_text_parse_i64_status(arena, mk_text(arena, "-42"), 10, &mut pi),
                1
            );
            assert_eq!(pi, -42);
            assert_eq!(
                __faber_rt_v1_text_parse_i64_status(arena, mk_text(arena, "nope"), 10, &mut pi),
                0
            );

            assert!((__faber_rt_v1_pow_f64(arena, 2.0, 10.0) - 1024.0).abs() < 1e-12);
        });
    }
}

#[test]
fn array_window_sum_u64_and_text_range_cover_intervals_and_null_guards() {
    use crate::rt_v1_numerics::{__faber_rt_v1_interval_new, __faber_rt_v1_interval_new_stepped};

    unsafe {
        with_run_arena(Vec::new(), |arena| {
            let arena = arena.cast::<Arena>();

            // Checked u64 array sum handles values above i64::MAX without trapping.
            let uarr = __faber_rt_v1_array_new(arena, 12); // VALUE_KIND_U64
            let big = (i64::MAX as u64) + 1;
            __faber_rt_v1_array_push(arena, uarr, big.cast_signed());
            __faber_rt_v1_array_push(arena, uarr, 5);
            let u_sum = __faber_rt_v1_array_sum_u64(arena, uarr).cast_unsigned();
            assert_eq!(u_sum, big + 5);

            // Array window: half-open, inclusive, stepped, and null guards.
            let arr = __faber_rt_v1_array_new(arena, 4); // VALUE_KIND_I64
            for v in [10, 20, 30, 40, 50] {
                __faber_rt_v1_array_push(arena, arr, v);
            }
            assert!(
                __faber_rt_v1_array_window(arena, std::ptr::null(), std::ptr::null()).is_null()
            );
            assert!(__faber_rt_v1_array_window(arena, arr, std::ptr::null()).is_null());

            let iv_half = __faber_rt_v1_interval_new(arena, 1, 4, 0);
            let w_half = __faber_rt_v1_array_window(arena, arr, iv_half);
            assert_eq!(__faber_rt_v1_array_length(arena, w_half), 3);
            assert_eq!(__faber_rt_v1_array_get(arena, w_half, 0), 20);
            assert_eq!(__faber_rt_v1_array_get(arena, w_half, 2), 40);

            let iv_step = __faber_rt_v1_interval_new_stepped(arena, 0, 4, 1, 2);
            let w_step = __faber_rt_v1_array_window(arena, arr, iv_step);
            assert_eq!(__faber_rt_v1_array_length(arena, w_step), 3);
            assert_eq!(__faber_rt_v1_array_get(arena, w_step, 0), 10);
            assert_eq!(__faber_rt_v1_array_get(arena, w_step, 1), 30);
            assert_eq!(__faber_rt_v1_array_get(arena, w_step, 2), 50);

            // Text range: ASCII, UTF-8, inclusive, stepped, and null guards.
            assert!(__faber_rt_v1_text_range(arena, std::ptr::null(), iv_half).is_null());
            let ascii = mk_text(arena, "abcdef");
            assert!(__faber_rt_v1_text_range(arena, ascii, std::ptr::null()).is_null());
            assert_eq!(
                read_text(__faber_rt_v1_text_range(arena, ascii, iv_half)),
                "bcd"
            );
            assert_eq!(
                read_text(__faber_rt_v1_text_range(arena, ascii, iv_step)),
                "ace"
            );

            let utf8 = mk_text(arena, "αβγδε");
            let iv_utf8 = __faber_rt_v1_interval_new(arena, 1, 3, 1);
            assert_eq!(
                read_text(__faber_rt_v1_text_range(arena, utf8, iv_utf8)),
                "βγδ"
            );
            let iv_utf8_step = __faber_rt_v1_interval_new_stepped(arena, 0, 4, 1, 2);
            assert_eq!(
                read_text(__faber_rt_v1_text_range(arena, utf8, iv_utf8_step)),
                "αγε"
            );
        });
    }
}
