use std::ffi::CStr;

use crate::arena::{Arena, ArenaPointer};
use crate::list::{list_new_from, list_ref};
use crate::packed_byte_list::packed_new_from;
use crate::rt_v1::{
    __faber_rt_v1_array_length, __faber_rt_v1_array_new, __faber_rt_v1_valor_octeti, RtArray,
    length_prefixed_bytes,
};
use crate::rt_v1_instans::*;
use crate::rt_v1_lifecycle::{
    __faber_rt_v1_arena_detach, __faber_rt_v1_arena_enter, __faber_rt_v1_arena_promote,
    __faber_rt_v1_arena_release, PROMOTE_KIND_INSTANS,
};
use crate::text::{text_bytes, text_new, text_str};
use crate::values::{
    Present, TAG_BITS, TAG_INS, TAG_INT, TAG_LIST, TAG_OPT, TAG_PACKED_BYTES, TAG_TEXT,
};
use crate::with_run_arena;

const PRECISION_SECONDS: i32 = 0;
const PRECISION_MILLIS: i32 = 1;
const PRECISION_MICROS: i32 = 2;
const PRECISION_NANOS: i32 = 3;

#[test]
fn instans_parse_retag_epoch_compare_display_and_box() {
    unsafe {
        with_run_arena(Vec::new(), |raw| {
            let arena = raw.cast::<Arena>();
            let rfc = text_new(arena, b"2025-03-14T15:09:26.123456789Z");
            let bad = text_new(arena, b"not-a-timestamp");

            // Invalid/null inputs return null or fallback without trapping.
            assert!(__faber_rt_v1_instans_from_text(arena, bad, PRECISION_SECONDS).is_null());
            assert!(
                __faber_rt_v1_instans_from_text(arena, std::ptr::null(), PRECISION_SECONDS)
                    .is_null()
            );

            let fb = __faber_rt_v1_instans_from_epoch(arena, 0, PRECISION_SECONDS);
            assert_eq!(
                __faber_rt_v1_instans_from_text_or(arena, bad, PRECISION_SECONDS, fb),
                fb
            );
            assert_eq!(
                __faber_rt_v1_instans_from_text_or(arena, std::ptr::null(), PRECISION_MILLIS, fb),
                fb
            );

            // Parse, text, display, epoch, and retag.
            let ns = __faber_rt_v1_instans_from_text(arena, rfc, PRECISION_NANOS);
            assert!(!ns.is_null());
            assert_eq!(
                __faber_rt_v1_instans_from_text_or(arena, rfc, PRECISION_NANOS, fb).is_null(),
                false
            );
            let ns_text = __faber_rt_v1_instans_get_text(arena, ns);
            let ns_disp = __faber_rt_v1_instans_display(arena, ns);
            assert_eq!(
                text_str(text_bytes(ns_text)),
                "2025-03-14T15:09:26.123456789Z"
            );
            assert_eq!(
                text_str(text_bytes(ns_disp)),
                "2025-03-14T15:09:26.123456789Z"
            );
            assert_eq!(
                text_str(text_bytes(__faber_rt_v1_instans_get_text(
                    arena,
                    std::ptr::null()
                ))),
                ""
            );

            let secs = __faber_rt_v1_instans_retag(arena, ns, PRECISION_SECONDS);
            let ms = __faber_rt_v1_instans_retag(arena, ns, PRECISION_MILLIS);
            let us = __faber_rt_v1_instans_retag(arena, ns, PRECISION_MICROS);
            assert!(
                __faber_rt_v1_instans_retag(arena, std::ptr::null(), PRECISION_MILLIS).is_null()
            );
            assert_eq!(
                text_str(text_bytes(__faber_rt_v1_instans_get_text(arena, secs))),
                "2025-03-14T15:09:26Z"
            );
            assert_eq!(
                text_str(text_bytes(__faber_rt_v1_instans_get_text(arena, ms))),
                "2025-03-14T15:09:26.123Z"
            );
            assert_eq!(
                text_str(text_bytes(__faber_rt_v1_instans_get_text(arena, us))),
                "2025-03-14T15:09:26.123456Z"
            );

            // Epoch round-trip.
            let epoch_s = __faber_rt_v1_instans_epoch(arena, secs);
            let from_epoch_s = __faber_rt_v1_instans_from_epoch(arena, epoch_s, PRECISION_SECONDS);
            assert_eq!(__faber_rt_v1_instans_epoch(arena, from_epoch_s), epoch_s);
            assert_eq!(__faber_rt_v1_instans_epoch(arena, std::ptr::null()), 0);
            assert_eq!(__faber_rt_v1_instans_compare(arena, secs, from_epoch_s), 0);
            // Comparison uses coarser precision (seconds == nanos sharing the same second).
            assert_eq!(__faber_rt_v1_instans_compare(arena, secs, ns), 0);
            assert_eq!(__faber_rt_v1_instans_compare(arena, fb, secs), -1);
            assert_eq!(__faber_rt_v1_instans_compare(arena, secs, fb), 1);
            assert_eq!(
                __faber_rt_v1_instans_compare(arena, std::ptr::null(), std::ptr::null()),
                0
            );
            assert_eq!(
                __faber_rt_v1_instans_compare(arena, std::ptr::null(), secs),
                -1
            );
            assert_eq!(
                __faber_rt_v1_instans_compare(arena, secs, std::ptr::null()),
                1
            );

            // Boxing and unboxing from instant, text, epoch int, invalid, and null.
            assert!(__faber_rt_v1_instans_box(arena, std::ptr::null()).is_null());
            let boxed_ns = __faber_rt_v1_instans_box(arena, ns);
            assert!(!boxed_ns.is_null());
            assert_eq!((*boxed_ns).tag, TAG_INS);

            let unboxed = __faber_rt_v1_instans_from_valor(arena, boxed_ns, PRECISION_MILLIS);
            assert!(!unboxed.is_null());
            assert_eq!(__faber_rt_v1_instans_compare(arena, unboxed, ms), 0);

            let boxed_text = arena.put(Present {
                tag: TAG_TEXT,
                bits: rfc.addr() as i64,
            });
            let from_text_val =
                __faber_rt_v1_instans_from_valor(arena, boxed_text, PRECISION_SECONDS);
            assert_eq!(__faber_rt_v1_instans_epoch(arena, from_text_val), epoch_s);

            let boxed_epoch = arena.put(Present {
                tag: TAG_INT,
                bits: epoch_s,
            });
            let from_epoch_val =
                __faber_rt_v1_instans_from_valor(arena, boxed_epoch, PRECISION_SECONDS);
            assert_eq!(__faber_rt_v1_instans_epoch(arena, from_epoch_val), epoch_s);

            let boxed_bad = arena.put(Present {
                tag: TAG_TEXT,
                bits: bad.addr() as i64,
            });
            assert!(
                __faber_rt_v1_instans_from_valor(arena, boxed_bad, PRECISION_SECONDS).is_null()
            );
            assert_eq!(
                __faber_rt_v1_instans_from_valor_or(arena, boxed_bad, PRECISION_SECONDS, fb),
                fb
            );
            assert_eq!(
                __faber_rt_v1_instans_from_valor_or(arena, std::ptr::null(), PRECISION_SECONDS, fb),
                fb
            );
        });
    }
}

#[test]
fn child_arena_promotes_instans_via_promote_kind_instans() {
    unsafe {
        with_run_arena(Vec::new(), |raw| {
            let root = raw.cast::<Arena>();
            let prev = __faber_rt_v1_arena_enter(root);
            let src = text_new(root, b"2026-06-01T12:34:56.789Z");
            let child_ins = __faber_rt_v1_instans_from_text(root, src, PRECISION_MILLIS);
            assert!(!child_ins.is_null());

            let child = __faber_rt_v1_arena_detach(root, prev);
            let promoted = __faber_rt_v1_arena_promote(
                root,
                child,
                PROMOTE_KIND_INSTANS,
                child_ins.addr() as i64,
            ) as *const u8;
            __faber_rt_v1_arena_release(root, child);

            assert!(!promoted.is_null());
            assert_eq!(
                text_str(text_bytes(__faber_rt_v1_instans_get_text(root, promoted))),
                "2026-06-01T12:34:56.789Z"
            );
        });
    }
}

#[test]
fn valor_get_ascii_or_validates_ascii_and_rejects_nul_or_utf8() {
    unsafe {
        with_run_arena(Vec::new(), |raw| {
            let arena = raw.cast::<Arena>();
            let fb = c"fallback".as_ptr().cast::<u8>();

            let ok_text = text_new(arena, b"hello");
            let utf8_text = text_new(arena, "café".as_bytes());
            let nul_text = text_new(arena, b"a\0b");

            let ok_val = arena.put(Present {
                tag: TAG_TEXT,
                bits: ok_text.addr() as i64,
            });
            let utf8_val = arena.put(Present {
                tag: TAG_TEXT,
                bits: utf8_text.addr() as i64,
            });
            let nul_val = arena.put(Present {
                tag: TAG_TEXT,
                bits: nul_text.addr() as i64,
            });
            let int_val = arena.put(Present {
                tag: TAG_INT,
                bits: 7,
            });

            let extracted = __faber_rt_v1_valor_get_ascii_or(arena, ok_val, fb);
            assert_eq!(CStr::from_ptr(extracted.cast()).to_bytes(), b"hello");
            assert_eq!(__faber_rt_v1_valor_get_ascii_or(arena, utf8_val, fb), fb);
            assert_eq!(__faber_rt_v1_valor_get_ascii_or(arena, nul_val, fb), fb);
            assert_eq!(__faber_rt_v1_valor_get_ascii_or(arena, int_val, fb), fb);
            assert_eq!(
                __faber_rt_v1_valor_get_ascii_or(arena, std::ptr::null(), fb),
                fb
            );
        });
    }
}

#[test]
fn valor_get_octeti_or_handles_byte_list_packed_bytes_and_fallbacks() {
    unsafe {
        with_run_arena(Vec::new(), |raw| {
            let arena = raw.cast::<Arena>();
            let fb_buf: [u8; 10] = [2, 0, 0, 0, 0, 0, 0, 0, 0xaa, 0xbb];
            let fb = fb_buf.as_ptr();

            // Round-trip through `__faber_rt_v1_valor_octeti` (`TAG_LIST` of `TAG_BITS`).
            let src_buf: [u8; 11] = [3, 0, 0, 0, 0, 0, 0, 0, 1, 2, 255];
            let boxed_oct = __faber_rt_v1_valor_octeti(arena, src_buf.as_ptr());
            let got = __faber_rt_v1_valor_get_octeti_or(arena, boxed_oct, fb);
            assert_eq!(length_prefixed_bytes(got), &[1, 2, 255]);

            // Empty `TAG_LIST` yields empty bytes handle.
            let empty_list = list_new_from(arena, &[]);
            let boxed_empty = arena.put(Present {
                tag: TAG_LIST,
                bits: empty_list.addr() as i64,
            });
            let got_empty = __faber_rt_v1_valor_get_octeti_or(arena, boxed_empty, fb);
            assert_eq!(length_prefixed_bytes(got_empty), &[] as &[u8]);

            // `TAG_PACKED_BYTES` extracts directly.
            let packed = packed_new_from(arena, &[9, 8, 7]);
            let boxed_packed = arena.put(Present {
                tag: TAG_PACKED_BYTES,
                bits: packed.addr() as i64,
            });
            let got_packed = __faber_rt_v1_valor_get_octeti_or(arena, boxed_packed, fb);
            assert_eq!(length_prefixed_bytes(got_packed), &[9, 8, 7]);

            // Rejects non-byte elements, out-of-range bits, wrong tag, and null.
            let int_list = list_new_from(arena, &[(TAG_INT, 1)]);
            let boxed_int_list = arena.put(Present {
                tag: TAG_LIST,
                bits: int_list.addr() as i64,
            });
            assert_eq!(
                __faber_rt_v1_valor_get_octeti_or(arena, boxed_int_list, fb),
                fb
            );

            let wide_byte_list = list_new_from(arena, &[(TAG_BITS, 256)]);
            let boxed_wide = arena.put(Present {
                tag: TAG_LIST,
                bits: wide_byte_list.addr() as i64,
            });
            assert_eq!(__faber_rt_v1_valor_get_octeti_or(arena, boxed_wide, fb), fb);

            let text_val = arena.put(Present {
                tag: TAG_TEXT,
                bits: text_new(arena, b"hi").addr() as i64,
            });
            assert_eq!(__faber_rt_v1_valor_get_octeti_or(arena, text_val, fb), fb);
            assert_eq!(
                __faber_rt_v1_valor_get_octeti_or(arena, std::ptr::null(), fb),
                fb
            );
        });
    }
}

#[test]
fn valor_get_array_or_preserves_typed_and_normalizes_value_elements() {
    unsafe {
        with_run_arena(Vec::new(), |raw| {
            let arena = raw.cast::<Arena>();
            let fb_i64 = __faber_rt_v1_array_new(arena, 4 /* VALUE_KIND_I64 */);
            let fb_val = __faber_rt_v1_array_new(arena, 15 /* VALUE_KIND_VALOR */);

            // Null / non-list returns fallback.
            assert_eq!(
                __faber_rt_v1_valor_get_array_or(arena, std::ptr::null(), fb_i64),
                fb_i64
            );
            let int_val = arena.put(Present {
                tag: TAG_INT,
                bits: 42,
            });
            assert_eq!(
                __faber_rt_v1_valor_get_array_or(arena, int_val, fb_i64),
                fb_i64
            );

            // Raw list extracted as `list<i64>` keeps raw element tag.
            let raw_list = list_new_from(arena, &[(TAG_INT, 10), (TAG_INT, 20)]);
            let boxed_raw = arena.put(Present {
                tag: TAG_LIST,
                bits: raw_list.addr() as i64,
            });
            let as_i64: *mut RtArray = __faber_rt_v1_valor_get_array_or(arena, boxed_raw, fb_i64);
            assert_eq!((*as_i64).elem_tag, TAG_INT);
            assert_eq!(__faber_rt_v1_array_length(arena, as_i64), 2);

            // Mixed/raw list extracted as `list<value>` normalizes raw cells into `TAG_OPT`
            // without double-boxing already-boxed `TAG_OPT` entries.
            let already_boxed = arena.put(Present {
                tag: TAG_TEXT,
                bits: text_new(arena, b"ok").addr() as i64,
            });
            let mixed_list = list_new_from(
                arena,
                &[(TAG_INT, 7), (TAG_OPT, already_boxed.addr() as i64)],
            );
            let boxed_mixed = arena.put(Present {
                tag: TAG_LIST,
                bits: mixed_list.addr() as i64,
            });
            let as_val = __faber_rt_v1_valor_get_array_or(arena, boxed_mixed, fb_val);
            assert_eq!((*as_val).elem_tag, TAG_OPT);
            let items = list_ref((*as_val).list).items.as_slice();
            assert_eq!(items.len(), 2);
            assert_eq!(items[0].0, TAG_OPT);
            let p0 = &*(items[0].1 as *const Present);
            assert_eq!((p0.tag, p0.bits), (TAG_INT, 7));
            assert_eq!(items[1].0, TAG_OPT);
            assert_eq!(items[1].1, already_boxed.addr() as i64);

            // Empty list inherits fallback's element tag.
            let empty_list = list_new_from(arena, &[]);
            let boxed_empty = arena.put(Present {
                tag: TAG_LIST,
                bits: empty_list.addr() as i64,
            });
            let as_empty = __faber_rt_v1_valor_get_array_or(arena, boxed_empty, fb_i64);
            assert_eq!((*as_empty).elem_tag, TAG_INT);
            assert_eq!(__faber_rt_v1_array_length(arena, as_empty), 0);
        });
    }
}

#[test]
fn genus_field_extraction_is_atomic_and_bare_getters_reject_invalid_values() {
    unsafe {
        with_run_arena(Vec::new(), |raw| {
            let arena = raw.cast::<Arena>();
            let name = text_new(arena, b"x");
            let missing = text_new(arena, b"missing");
            let record = crate::values::__faber_clif_v1_record_new(arena, std::ptr::null(), 0);
            crate::values::__faber_clif_v1_record_set(arena, record, 0, name, TAG_INT, 42);
            let value = Present {
                tag: crate::values::TAG_STRUCT,
                bits: record as i64,
            };
            let names = [name, missing];
            let kinds = [4, 4];
            let mut policies = [0, 0];
            let mut outs = [7, 9];
            assert_eq!(
                __faber_rt_v1_valor_get_genus(
                    arena,
                    &value,
                    2,
                    names.as_ptr(),
                    kinds.as_ptr(),
                    policies.as_ptr(),
                    outs.as_mut_ptr()
                ),
                0
            );
            assert_eq!(outs, [7, 9]);
            policies[1] = 1;
            assert_eq!(
                __faber_rt_v1_valor_get_genus(
                    arena,
                    &value,
                    2,
                    names.as_ptr(),
                    kinds.as_ptr(),
                    policies.as_ptr(),
                    outs.as_mut_ptr()
                ),
                1
            );
            assert_eq!(outs, [42, 9]);
            assert!(
                !__faber_rt_v1_valor_get_genus_or(arena, &value, std::ptr::null_mut()).is_null()
            );
            assert!(__faber_rt_v1_valor_get_ascii(arena, &value).is_null());
            assert!(__faber_rt_v1_valor_get_octeti(arena, &value).is_null());
            assert!(__faber_rt_v1_valor_get_array(arena, &value).is_null());
        });
    }
}
