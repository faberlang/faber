//! Per-arena display token scoping tests for `faber-host-clif`: defaults on uninitialized and null
//! arenas, alternating mixed-locale calls in one process, print/text/parse paths, and isolation
//! across independent runs.

use super::*;
use crate::list::{__faber_clif_v1_print_tuple, __faber_clif_v1_text_from_list, list_new_from};
use crate::text::__faber_clif_v1_text_parse_bool;
use crate::values::__faber_clif_v1_text_from_opt;
use std::sync::{Arc, Barrier, Mutex};

static OUT_TEST_LOCK: Mutex<()> = Mutex::new(());

fn install_tokens(arena: *const Arena, words: [&str; 4]) {
    // SAFETY: `arena` is either a live Arena or null (which the setter ignores) and each slice is
    // valid UTF-8 for its exact byte length.
    unsafe {
        __faber_clif_v1_set_display_tokens(
            arena,
            words[0].as_ptr(),
            i64::try_from(words[0].len()).unwrap(),
            words[1].as_ptr(),
            i64::try_from(words[1].len()).unwrap(),
            words[2].as_ptr(),
            i64::try_from(words[2].len()).unwrap(),
            words[3].as_ptr(),
            i64::try_from(words[3].len()).unwrap(),
        );
    }
}

struct RenderedSample {
    tuple_prefix: String,
    bool_true: String,
    bool_false: String,
    none: String,
    nested_tuple_list: String,
    parsed_true: i8,
    parsed_false: i8,
}

fn render_shared_helper(arena: *const Arena, true_word: &str, false_word: &str) -> RenderedSample {
    let prefix = __faber_clif_v1_text_tuple_prefix(arena);
    let bool_true = __faber_clif_v1_text_from_bool(arena, 1);
    let bool_false = __faber_clif_v1_text_from_bool(arena, 0);
    // SAFETY: null represents an absent optional value.
    let none = unsafe { __faber_clif_v1_text_from_opt(arena, std::ptr::null(), 0) };
    let inner_tuple = list_new_from(arena, &[(TAG_BOOL, 1), (TAG_OPT, 0)]);
    let outer_list = list_new_from(arena, &[(TAG_TUPLE, inner_tuple as i64)]);
    // SAFETY: `outer_list` is a live runtime list in `arena`.
    let nested_tuple_list = unsafe { __faber_clif_v1_text_from_list(arena, outer_list, 0) };
    let true_handle = text_new(arena, true_word.as_bytes());
    let false_handle = text_new(arena, false_word.as_bytes());
    // SAFETY: all handles were created in `arena` above.
    unsafe {
        RenderedSample {
            tuple_prefix: text_string(prefix),
            bool_true: text_string(bool_true),
            bool_false: text_string(bool_false),
            none: text_string(none),
            nested_tuple_list: text_string(nested_tuple_list),
            parsed_true: __faber_clif_v1_text_parse_bool(arena, true_handle),
            parsed_false: __faber_clif_v1_text_parse_bool(arena, false_handle),
        }
    }
}

#[test]
fn uninitialized_and_null_arenas_keep_default_tokens() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);

    // Null arena installation must be ignored without poisoning defaults.
    install_tokens(std::ptr::null(), ["verum", "falsum", "nihil", "iuncta"]);

    let sample = render_shared_helper(arena_ptr, "true", "false");
    assert_eq!(sample.tuple_prefix, "tuple [");
    assert_eq!(sample.bool_true, "true");
    assert_eq!(sample.bool_false, "false");
    assert_eq!(sample.none, "none");
    assert_eq!(sample.nested_tuple_list, "[tuple [true, none]]");
    assert_eq!(sample.parsed_true, 1);
    assert_eq!(sample.parsed_false, 0);

    let default_true = text_new(arena_ptr, b"true");
    let latin_true = text_new(arena_ptr, b"verum");
    // SAFETY: text handles are live; null arena falls back to default tokens.
    unsafe {
        assert_eq!(
            __faber_clif_v1_text_parse_bool(std::ptr::null(), default_true),
            1
        );
        assert_eq!(
            __faber_clif_v1_text_parse_bool(std::ptr::null(), latin_true),
            -1
        );
    }
}

#[test]
fn alternating_entries_follow_each_installation_in_one_process() {
    let english = ["true", "false", "none", "tuple"];
    let latin = ["verum", "falsum", "nihil", "iuncta"];

    // Separate fresh arenas alternating A / B / A (matching `with_run_arena`'s per-run arena
    // lifetime without calling `with_run_arena`'s process-global sermo/producer reset in parallel
    // with other lib unit tests).
    let mut prefixes = Vec::new();
    let mut bools = Vec::new();
    for words in [english, latin, english] {
        let arena = Arena::new();
        let arena_ptr = std::ptr::from_ref(&arena);
        install_tokens(arena_ptr, words);
        let sample = render_shared_helper(arena_ptr, words[0], words[1]);
        prefixes.push(sample.tuple_prefix);
        bools.push((sample.bool_true, sample.bool_false, sample.none));
        assert_eq!(sample.parsed_true, 1);
        assert_eq!(sample.parsed_false, 0);
        assert_eq!(
            sample.nested_tuple_list,
            format!("[{} [{}, {}]]", words[3], words[0], words[2])
        );
    }
    assert_eq!(prefixes, vec!["tuple [", "iuncta [", "tuple ["]);
    assert_eq!(
        bools,
        vec![
            ("true".to_owned(), "false".to_owned(), "none".to_owned()),
            ("verum".to_owned(), "falsum".to_owned(), "nihil".to_owned()),
            ("true".to_owned(), "false".to_owned(), "none".to_owned()),
        ]
    );

    // Reusing one arena across A / B / A must also replace the installed tokens.
    let reused = Arena::new();
    let reused_ptr = std::ptr::from_ref(&reused);
    let mut reused_prefixes = Vec::new();
    let mut reused_bools = Vec::new();
    for words in [english, latin, english] {
        install_tokens(reused_ptr, words);
        let sample = render_shared_helper(reused_ptr, words[0], words[1]);
        reused_prefixes.push(sample.tuple_prefix);
        reused_bools.push(sample.bool_true);
    }
    assert_eq!(reused_prefixes, vec!["tuple [", "iuncta [", "tuple ["]);
    assert_eq!(reused_bools, vec!["true", "verum", "true"]);
}

#[test]
fn print_tuple_and_print_bool_follow_executing_arena_tokens() {
    let _guard = OUT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let english = ["true", "false", "none", "tuple"];
    let latin = ["verum", "falsum", "nihil", "iuncta"];

    let mut rendered = Vec::new();
    for words in [english, latin, english] {
        let arena = Arena::new();
        let arena_ptr = std::ptr::from_ref(&arena);
        install_tokens(arena_ptr, words);
        let tuple = list_new_from(arena_ptr, &[(TAG_INT, 7), (TAG_BOOL, 1)]);
        OUT.lock().unwrap().clear();
        // SAFETY: `tuple` is a live runtime list in `arena`.
        unsafe {
            __faber_clif_v1_print_tuple(arena_ptr, 0, tuple, 0);
        }
        __faber_clif_v1_print_bool(arena_ptr, 0, 0);
        let bytes = std::mem::take(&mut *OUT.lock().unwrap());
        rendered.push(String::from_utf8(bytes).expect("utf-8 output"));
    }

    assert_eq!(
        rendered,
        vec![
            "tuple [7, true]\nfalse\n",
            "iuncta [7, verum]\nfalsum\n",
            "tuple [7, true]\nfalse\n",
        ]
    );
}

#[test]
fn independent_arenas_and_concurrent_runs_do_not_overwrite_each_other() {
    let english = ["true", "false", "none", "tuple"];
    let latin = ["verum", "falsum", "nihil", "iuncta"];

    // Interleaved live arenas on one thread.
    let arena_a = Arena::new();
    let arena_b = Arena::new();
    let arena_default = Arena::new();
    let ptr_a = std::ptr::from_ref(&arena_a);
    let ptr_b = std::ptr::from_ref(&arena_b);
    let ptr_default = std::ptr::from_ref(&arena_default);

    install_tokens(ptr_a, english);
    install_tokens(ptr_b, latin);

    assert_eq!(
        unsafe { text_string(__faber_clif_v1_text_tuple_prefix(ptr_a)) },
        "tuple ["
    );
    assert_eq!(
        unsafe { text_string(__faber_clif_v1_text_from_bool(ptr_a, 1)) },
        "true"
    );
    assert_eq!(
        unsafe { text_string(__faber_clif_v1_text_tuple_prefix(ptr_b)) },
        "iuncta ["
    );
    assert_eq!(
        unsafe { text_string(__faber_clif_v1_text_from_bool(ptr_b, 1)) },
        "verum"
    );
    assert_eq!(
        unsafe { text_string(__faber_clif_v1_text_tuple_prefix(ptr_default)) },
        "tuple ["
    );

    // Concurrent runs on separate threads synchronized so both installations overlap in time.
    let barrier = Arc::new(Barrier::new(2));
    let b1 = Arc::clone(&barrier);
    let b2 = Arc::clone(&barrier);
    let thread_a = std::thread::spawn(move || {
        let arena = Arena::new();
        let ptr = std::ptr::from_ref(&arena);
        install_tokens(ptr, english);
        b1.wait();
        render_shared_helper(ptr, "true", "false")
    });
    let thread_b = std::thread::spawn(move || {
        let arena = Arena::new();
        let ptr = std::ptr::from_ref(&arena);
        install_tokens(ptr, latin);
        b2.wait();
        render_shared_helper(ptr, "verum", "falsum")
    });

    let sample_a = thread_a.join().expect("thread A succeeded");
    let sample_b = thread_b.join().expect("thread B succeeded");
    assert_eq!(sample_a.tuple_prefix, "tuple [");
    assert_eq!(sample_a.bool_true, "true");
    assert_eq!(sample_b.tuple_prefix, "iuncta [");
    assert_eq!(sample_b.bool_true, "verum");
}
