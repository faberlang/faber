//! Live execution parity tests for `rt_v1_containers` (`faber-rt-v1` C ABI facade
//! for regex, match, `Set`, `Ledger`, and container equality/formatting).

use crate::arena::Arena;
use crate::rt_v1::{
    __faber_rt_v1_array_get, __faber_rt_v1_array_length, __faber_rt_v1_array_new,
    __faber_rt_v1_array_push, __faber_rt_v1_map_new, __faber_rt_v1_map_put,
};
use crate::rt_v1_collections::{
    __faber_rt_v1_map_duplicate, __faber_rt_v1_map_length, __faber_rt_v1_text_length,
};
use crate::rt_v1_containers::{
    __faber_rt_v1_last_regex_error, __faber_rt_v1_ledger_eq, __faber_rt_v1_ledger_new,
    __faber_rt_v1_list_to_set, __faber_rt_v1_map_eq, __faber_rt_v1_map_text,
    __faber_rt_v1_match_end, __faber_rt_v1_match_group, __faber_rt_v1_match_named,
    __faber_rt_v1_match_start, __faber_rt_v1_match_text, __faber_rt_v1_regex_find,
    __faber_rt_v1_regex_find_all, __faber_rt_v1_regex_from_text, __faber_rt_v1_regex_get_text,
    __faber_rt_v1_regex_literal_1_ptr_to_ptr, __faber_rt_v1_regex_matches,
    __faber_rt_v1_regex_replace, __faber_rt_v1_regex_replace_each, __faber_rt_v1_regex_split,
    __faber_rt_v1_set_add, __faber_rt_v1_set_algebra, __faber_rt_v1_set_contains,
    __faber_rt_v1_set_delete, __faber_rt_v1_set_disjoint, __faber_rt_v1_set_duplicate,
    __faber_rt_v1_set_new, __faber_rt_v1_set_subset, __faber_rt_v1_text_escape,
};
use crate::text::{text_bytes, text_new, text_str};
use crate::with_run_arena;

const KIND_I64: i32 = 4;
const KIND_TEXT: i32 = 14;

fn with_arena(f: impl FnOnce(*const Arena)) {
    unsafe {
        with_run_arena(Vec::new(), |arena| f(arena.cast::<Arena>()));
    }
}

fn read_text(ptr: *const u8) -> String {
    assert!(!ptr.is_null(), "expected non-null text handle");
    text_str(unsafe { text_bytes(ptr) }).into_owned()
}

#[test]
fn regex_and_match_facade_executes_parity_ops() {
    with_arena(|arena| {
        let pat = text_new(arena, b"(?P<word>[a-z]+)-([0-9]+)");
        let re = unsafe { __faber_rt_v1_regex_literal_1_ptr_to_ptr(arena, pat) };
        assert!(!re.is_null());
        assert_eq!(
            read_text(unsafe { __faber_rt_v1_regex_get_text(arena, re) }),
            "(?P<word>[a-z]+)-([0-9]+)"
        );

        let haystack = text_new(arena, b"alpha-12 beta-34");
        assert_eq!(
            unsafe { __faber_rt_v1_regex_matches(arena, re, haystack) },
            1
        );
        let no_match_text = text_new(arena, b"no digits here");
        assert_eq!(
            unsafe { __faber_rt_v1_regex_matches(arena, re, no_match_text) },
            0
        );
        assert!(unsafe { __faber_rt_v1_regex_find(arena, re, no_match_text) }.is_null());

        let m = unsafe { __faber_rt_v1_regex_find(arena, re, haystack) };
        assert!(!m.is_null());
        assert_eq!(
            read_text(unsafe { __faber_rt_v1_match_text(arena, m) }),
            "alpha-12"
        );
        assert_eq!(unsafe { __faber_rt_v1_match_start(arena, m) }, 0);
        assert_eq!(unsafe { __faber_rt_v1_match_end(arena, m) }, 8);
        assert_eq!(
            read_text(unsafe { __faber_rt_v1_match_group(arena, m, 2) }),
            "12"
        );
        assert!(unsafe { __faber_rt_v1_match_group(arena, m, 99) }.is_null());
        let name = text_new(arena, b"word");
        assert_eq!(
            read_text(unsafe { __faber_rt_v1_match_named(arena, m, name) }),
            "alpha"
        );

        let all = unsafe { __faber_rt_v1_regex_find_all(arena, re, haystack) };
        assert_eq!(unsafe { __faber_rt_v1_array_length(arena, all) }, 2);

        let sep =
            unsafe { __faber_rt_v1_regex_literal_1_ptr_to_ptr(arena, text_new(arena, b",\\s*")) };
        let parts = unsafe { __faber_rt_v1_regex_split(arena, sep, text_new(arena, b"a, b,c")) };
        assert_eq!(unsafe { __faber_rt_v1_array_length(arena, parts) }, 3);
        assert_eq!(
            read_text(unsafe { __faber_rt_v1_array_get(arena, parts, 1) } as *const u8),
            "b"
        );

        let replaced =
            unsafe { __faber_rt_v1_regex_replace(arena, re, haystack, text_new(arena, b"X")) };
        assert_eq!(read_text(replaced), "X X");

        let repls = __faber_rt_v1_array_new(arena, KIND_TEXT);
        let repls =
            unsafe { __faber_rt_v1_array_push(arena, repls, text_new(arena, b"ONE") as i64) };
        let repls =
            unsafe { __faber_rt_v1_array_push(arena, repls, text_new(arena, b"TWO") as i64) };
        let replaced_each = unsafe { __faber_rt_v1_regex_replace_each(arena, re, haystack, repls) };
        assert_eq!(read_text(replaced_each), "ONE TWO");

        let escaped = unsafe { __faber_rt_v1_text_escape(arena, text_new(arena, b"a+b.c?")) };
        assert_eq!(read_text(escaped), r"a\+b\.c\?");

        let bad = unsafe { __faber_rt_v1_regex_from_text(arena, text_new(arena, b"[unclosed")) };
        assert!(bad.is_null());
        assert!(
            unsafe { __faber_rt_v1_text_length(arena, __faber_rt_v1_last_regex_error(arena)) } > 0
        );
    });
}

#[test]
fn set_algebra_relations_and_list_conversion_work() {
    with_arena(|arena| {
        let a = __faber_rt_v1_set_new(arena, KIND_I64);
        unsafe {
            __faber_rt_v1_set_add(arena, a, 1);
            __faber_rt_v1_set_add(arena, a, 2);
            __faber_rt_v1_set_add(arena, a, 2);
            __faber_rt_v1_set_add(arena, a, 3);
        }
        assert_eq!(unsafe { __faber_rt_v1_map_length(arena, a) }, 3);
        assert_eq!(unsafe { __faber_rt_v1_set_contains(arena, a, 2) }, 1);
        assert_eq!(unsafe { __faber_rt_v1_set_contains(arena, a, 9) }, 0);

        let b = __faber_rt_v1_set_new(arena, KIND_I64);
        unsafe {
            __faber_rt_v1_set_add(arena, b, 3);
            __faber_rt_v1_set_add(arena, b, 4);
        }

        let union = unsafe { __faber_rt_v1_set_algebra(arena, a, b, 0) };
        let inter = unsafe { __faber_rt_v1_set_algebra(arena, a, b, 1) };
        let diff = unsafe { __faber_rt_v1_set_algebra(arena, a, b, 2) };
        let sym = unsafe { __faber_rt_v1_set_algebra(arena, a, b, 3) };
        assert_eq!(unsafe { __faber_rt_v1_map_length(arena, union) }, 4);
        assert_eq!(unsafe { __faber_rt_v1_map_length(arena, inter) }, 1);
        assert_eq!(unsafe { __faber_rt_v1_map_length(arena, diff) }, 2);
        assert_eq!(unsafe { __faber_rt_v1_map_length(arena, sym) }, 3);

        assert_eq!(unsafe { __faber_rt_v1_set_subset(arena, inter, a, 0) }, 1);
        assert_eq!(unsafe { __faber_rt_v1_set_subset(arena, a, inter, 1) }, 1);
        assert_eq!(unsafe { __faber_rt_v1_set_subset(arena, inter, a, 2) }, 1);
        assert_eq!(unsafe { __faber_rt_v1_set_subset(arena, a, a, 2) }, 0);
        assert_eq!(unsafe { __faber_rt_v1_set_disjoint(arena, diff, b) }, 1);
        assert_eq!(unsafe { __faber_rt_v1_set_disjoint(arena, a, b) }, 0);

        let dup = unsafe { __faber_rt_v1_set_duplicate(arena, a) };
        assert_eq!(unsafe { __faber_rt_v1_set_delete(arena, dup, 1) }, 1);
        assert_eq!(unsafe { __faber_rt_v1_set_delete(arena, dup, 1) }, 0);
        assert_eq!(unsafe { __faber_rt_v1_map_length(arena, dup) }, 2);
        assert_eq!(unsafe { __faber_rt_v1_map_length(arena, a) }, 3);

        let arr = __faber_rt_v1_array_new(arena, KIND_I64);
        let arr = unsafe { __faber_rt_v1_array_push(arena, arr, 7) };
        let arr = unsafe { __faber_rt_v1_array_push(arena, arr, 7) };
        let arr = unsafe { __faber_rt_v1_array_push(arena, arr, 9) };
        let from_arr = unsafe { __faber_rt_v1_list_to_set(arena, arr) };
        assert_eq!(unsafe { __faber_rt_v1_map_length(arena, from_arr) }, 2);
        assert_eq!(unsafe { __faber_rt_v1_set_contains(arena, from_arr, 9) }, 1);
    });
}

#[test]
fn ledger_equality_is_order_sensitive_and_duplicate_preserves_flag() {
    with_arena(|arena| {
        let kb = text_new(arena, b"b") as i64;
        let ka = text_new(arena, b"a") as i64;

        let l1 = __faber_rt_v1_ledger_new(arena, KIND_TEXT, KIND_I64);
        let l2 = __faber_rt_v1_ledger_new(arena, KIND_TEXT, KIND_I64);
        let l3 = __faber_rt_v1_ledger_new(arena, KIND_TEXT, KIND_I64);
        unsafe {
            __faber_rt_v1_map_put(arena, l1, kb, 2);
            __faber_rt_v1_map_put(arena, l1, ka, 1);
            __faber_rt_v1_map_put(arena, l2, kb, 2);
            __faber_rt_v1_map_put(arena, l2, ka, 1);
            __faber_rt_v1_map_put(arena, l3, ka, 1);
            __faber_rt_v1_map_put(arena, l3, kb, 2);
        }
        assert_eq!(unsafe { __faber_rt_v1_ledger_eq(arena, l1, l2) }, 1);
        assert_eq!(unsafe { __faber_rt_v1_ledger_eq(arena, l1, l3) }, 0);
        assert_eq!(unsafe { __faber_rt_v1_map_eq(arena, l1, l3) }, 1);

        let dup = unsafe { __faber_rt_v1_map_duplicate(arena, l1) };
        assert_eq!(unsafe { __faber_rt_v1_ledger_eq(arena, dup, l1) }, 1);
        assert_eq!(unsafe { __faber_rt_v1_ledger_eq(arena, dup, l3) }, 0);
        assert_eq!(
            read_text(unsafe { __faber_rt_v1_map_text(arena, l1, 0) }),
            "{\"b\": 2, \"a\": 1}"
        );

        let m1 = __faber_rt_v1_map_new(arena, KIND_TEXT, KIND_I64);
        let m2 = __faber_rt_v1_map_new(arena, KIND_TEXT, KIND_I64);
        unsafe {
            __faber_rt_v1_map_put(arena, m1, kb, 2);
            __faber_rt_v1_map_put(arena, m1, ka, 1);
            __faber_rt_v1_map_put(arena, m2, ka, 1);
            __faber_rt_v1_map_put(arena, m2, kb, 2);
        }
        assert_eq!(unsafe { __faber_rt_v1_map_eq(arena, m1, m2) }, 1);
    });
}

#[test]
fn set_enum_membership_matches_tag_and_payload() {
    #[repr(C)]
    struct Key {
        tag: u32,
        padding: u32,
        payload: i64,
    }
    let words: [u32; 17] = [6, 2, 0, 2, 1, 8, 1, 4, 1, 2, 1, 8, 1, 4, 0, 0, 0];
    let desc: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    with_arena(|arena| unsafe {
        let set = __faber_rt_v1_set_new(arena, KIND_I64);
        crate::rt_v1::__faber_rt_v1_map_set_key_desc(arena, set, desc.as_ptr());
        let a = Key {
            tag: 0,
            padding: 9,
            payload: 42,
        };
        let same = Key {
            tag: 0,
            padding: 0,
            payload: 42,
        };
        let other_payload = Key {
            tag: 0,
            padding: 0,
            payload: 43,
        };
        let other_tag = Key {
            tag: 1,
            padding: 0,
            payload: 42,
        };
        let word = |k: &Key| k as *const Key as i64;
        __faber_rt_v1_set_add(arena, set, word(&a));
        assert_eq!(__faber_rt_v1_set_contains(arena, set, word(&same)), 1);
        assert_eq!(
            __faber_rt_v1_set_contains(arena, set, word(&other_payload)),
            0
        );
        assert_eq!(__faber_rt_v1_set_contains(arena, set, word(&other_tag)), 0);
        assert_eq!(__faber_rt_v1_set_delete(arena, set, word(&same)), 1);
        assert_eq!(__faber_rt_v1_set_contains(arena, set, word(&a)), 0);
    });
}
