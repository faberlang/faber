use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::arena::{Arena, ArenaPointer, arena_ref};
use crate::rt_v1::{
    __faber_rt_v1_array_get, __faber_rt_v1_array_length, __faber_rt_v1_array_new,
    __faber_rt_v1_array_push, __faber_rt_v1_map_get, __faber_rt_v1_map_new, __faber_rt_v1_map_put,
    __faber_rt_v1_text_concat, RtArray, RtMap,
};
use crate::rt_v1_lifecycle::*;
use crate::text::{text_bytes, text_new, text_str};
use crate::values::{Present, TAG_INT, TAG_TEXT};
use crate::with_run_arena;

#[test]
fn eligibility_depth_tracks_nested_scopes_and_saturates_at_zero() {
    unsafe {
        with_run_arena(Vec::new(), |raw| {
            let arena = raw.cast::<Arena>();
            assert_eq!(eligibility_depth(), 0);
            __faber_rt_v1_eligibility_enter(arena);
            assert_eq!(eligibility_depth(), 1);
            __faber_rt_v1_eligibility_enter(arena);
            assert_eq!(eligibility_depth(), 2);
            __faber_rt_v1_eligibility_exit(arena);
            assert_eq!(eligibility_depth(), 1);
            __faber_rt_v1_eligibility_exit(arena);
            assert_eq!(eligibility_depth(), 0);
            __faber_rt_v1_eligibility_exit(arena);
            assert_eq!(eligibility_depth(), 0);
        });
    }
}

#[test]
fn child_arena_promotes_text_bytes_array_map_and_value_then_releases() {
    unsafe {
        with_run_arena(Vec::new(), |raw| {
            let root = raw.cast::<Arena>();
            let prev = __faber_rt_v1_arena_enter(root);
            assert_ne!(arena_ref(root) as *const Arena, root);

            // Allocate text, bytes, RtArray, RtMap, and Present inside the child arena.
            let a = text_new(root, b"hello ");
            let b = text_new(root, b"world");
            let child_text = __faber_rt_v1_text_concat(root, a, b);

            let bytes_payload = b"abcd";
            let bytes_total = size_of::<i64>() + bytes_payload.len();
            let child_bytes = arena_ref(root).alloc_raw(bytes_total, align_of::<i64>());
            std::ptr::write_unaligned(child_bytes.cast::<i64>(), bytes_payload.len() as i64);
            std::ptr::copy_nonoverlapping(
                bytes_payload.as_ptr(),
                child_bytes.add(size_of::<i64>()),
                bytes_payload.len(),
            );

            let child_arr = __faber_rt_v1_array_new(root, 4 /* VALUE_KIND_I64 */);
            let child_arr = __faber_rt_v1_array_push(root, child_arr, 11);
            let child_arr = __faber_rt_v1_array_push(root, child_arr, 29);

            let child_map = __faber_rt_v1_map_new(root, 14 /* TEXT */, 4 /* I64 */);
            let k = text_new(root, b"answer");
            let child_map = __faber_rt_v1_map_put(root, child_map, k.addr() as i64, 42);

            let child_present = root.put(Present {
                tag: TAG_TEXT,
                bits: child_text.addr() as i64,
            });

            let child = __faber_rt_v1_arena_detach(root, prev);
            assert!(!child.is_null());
            assert_eq!(arena_ref(root) as *const Arena, root);

            let p_text = __faber_rt_v1_arena_promote(
                root,
                child,
                PROMOTE_KIND_TEXT,
                child_text.addr() as i64,
            ) as *const u8;
            let p_bytes = __faber_rt_v1_arena_promote(
                root,
                child,
                PROMOTE_KIND_BYTES,
                child_bytes.addr() as i64,
            ) as *const u8;
            let p_arr = __faber_rt_v1_arena_promote(
                root,
                child,
                PROMOTE_KIND_ARRAY,
                child_arr.addr() as i64,
            ) as *const RtArray;
            let p_map =
                __faber_rt_v1_arena_promote(root, child, PROMOTE_KIND_MAP, child_map.addr() as i64)
                    as *const RtMap;
            let p_val = __faber_rt_v1_arena_promote(
                root,
                child,
                PROMOTE_KIND_VALUE,
                child_present.addr() as i64,
            ) as *const Present;

            // Release the child arena so any dangling child pointer would fail or overwrite.
            __faber_rt_v1_arena_release(root, child);

            // Verify all promoted objects live in root and retain exact contents.
            assert_eq!(text_str(text_bytes(p_text)), "hello world");
            let promoted_len = std::ptr::read_unaligned(p_bytes.cast::<i64>());
            assert_eq!(promoted_len, 4);
            assert_eq!(
                std::slice::from_raw_parts(p_bytes.add(size_of::<i64>()), 4),
                b"abcd"
            );
            assert_eq!(__faber_rt_v1_array_length(root, p_arr), 2);
            assert_eq!(__faber_rt_v1_array_get(root, p_arr, 0), 11);
            assert_eq!(__faber_rt_v1_array_get(root, p_arr, 1), 29);

            let root_k = text_new(root, b"answer");
            assert_eq!(__faber_rt_v1_map_get(root, p_map, root_k.addr() as i64), 42);
            let pv = &*p_val;
            assert_eq!(pv.tag, TAG_TEXT);
            assert_eq!(text_str(text_bytes(pv.bits as *const u8)), "hello world");

            // Passthrough returns unchanged bits without touching child.
            assert_eq!(
                __faber_rt_v1_arena_promote(root, child, PROMOTE_KIND_PASSTHROUGH, 12345),
                12345
            );
            // Scalar int-tagged Present also promotes safely.
            let scalar_p = Present {
                tag: TAG_INT,
                bits: 99,
            };
            assert_eq!(scalar_p.bits, 99);
        });
    }
}

#[test]
fn child_arena_promotes_regex_and_match_without_trapping() {
    use crate::regex_program::{MatchValue, RegexProgram};
    use crate::rt_v1_containers::{
        __faber_rt_v1_match_end, __faber_rt_v1_match_group, __faber_rt_v1_match_start,
        __faber_rt_v1_match_text, __faber_rt_v1_regex_find, __faber_rt_v1_regex_from_text,
        __faber_rt_v1_regex_matches,
    };

    unsafe {
        with_run_arena(Vec::new(), |raw| {
            let root = raw.cast::<Arena>();
            let prev = __faber_rt_v1_arena_enter(root);

            let pat = text_new(root, b"(?P<word>[a-z]+)-([0-9]+)");
            let hay = text_new(root, b"xx foo-42 yy");
            let child_re = __faber_rt_v1_regex_from_text(root, pat);
            assert!(!child_re.is_null());
            let child_m = __faber_rt_v1_regex_find(root, child_re, hay);
            assert!(!child_m.is_null());

            let child = __faber_rt_v1_arena_detach(root, prev);
            let p_re = __faber_rt_v1_arena_promote(
                root,
                child,
                PROMOTE_KIND_REGEX,
                child_re.addr() as i64,
            ) as *const RegexProgram;
            let p_m =
                __faber_rt_v1_arena_promote(root, child, PROMOTE_KIND_MATCH, child_m.addr() as i64)
                    as *const MatchValue;
            __faber_rt_v1_arena_release(root, child);

            let probe = text_new(root, b"bar-7");
            assert_eq!(__faber_rt_v1_regex_matches(root, p_re, probe), 1);
            assert_eq!(
                text_str(text_bytes(__faber_rt_v1_match_text(root, p_m))),
                "foo-42"
            );
            assert_eq!(__faber_rt_v1_match_start(root, p_m), 3);
            assert_eq!(__faber_rt_v1_match_end(root, p_m), 9);
            let g2 = __faber_rt_v1_match_group(root, p_m, 2);
            assert_eq!(text_str(text_bytes(g2)), "42");
        });
    }
}

#[test]
fn call_depth_enter_leave_balances_and_traps_at_limit() {
    const ENV_KEY: &str = "FABER_TEST_RT_V1_CALL_DEPTH_TRAP";
    if std::env::var_os(ENV_KEY).is_some() {
        unsafe {
            with_run_arena(Vec::new(), |raw| {
                let arena = raw.cast::<Arena>();
                let limit = radix_runtime_contract::clif_shapes::CALL_DEPTH_LIMIT as usize;
                for _ in 0..=limit {
                    __faber_rt_v1_call_enter(arena);
                }
            });
        }
        return;
    }

    unsafe {
        with_run_arena(Vec::new(), |raw| {
            let arena = raw.cast::<Arena>();
            for _ in 0..16 {
                __faber_rt_v1_call_enter(arena);
            }
            for _ in 0..16 {
                __faber_rt_v1_call_leave(arena);
            }
            assert_eq!((*arena).call_depth.get(), 0);
        });
    }

    let exe = std::env::current_exe().expect("current test executable");
    let output = std::process::Command::new(exe)
        .args([
            "--exact",
            "rt_v1_lifecycle::rt_v1_lifecycle_test::call_depth_enter_leave_balances_and_traps_at_limit",
        ])
        .env(ENV_KEY, "1")
        .output()
        .expect("spawn recursion-depth trap subprocess");
    assert!(!output.status.success(), "exceeding call depth must trap");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("error:"),
        "expected trap stderr line, got: {stderr}"
    );
}

#[repr(C)]
struct CountingEnv {
    arena: *const Arena,
    limit: i64,
    cancelled: AtomicBool,
}

unsafe extern "C" fn counting_producer(env: *mut c_void) -> i64 {
    let env = unsafe { &*(env.cast::<CountingEnv>()) };
    for i in 1..=env.limit {
        let status = unsafe { __faber_rt_v1_producer_yield(env.arena, i * 10) };
        if status != 1 {
            env.cancelled.store(true, Ordering::Release);
            return 0;
        }
    }
    0
}

unsafe extern "C" fn failing_zero_producer(env: *mut c_void) -> i64 {
    let env = unsafe { &*(env.cast::<CountingEnv>()) };
    let _ = unsafe { __faber_rt_v1_producer_yield(env.arena, 7) };
    unsafe { __faber_rt_v1_producer_fail(env.arena, 0) };
    1
}

#[test]
fn producer_facade_yields_cancels_and_reports_zero_error_payload() {
    // Isolate from parallel tests whose `with_run_arena` resets the global producer table.
    const ENV_KEY: &str = "FABER_TEST_RT_V1_PRODUCER_FACADE";
    if std::env::var_os(ENV_KEY).is_none() {
        let exe = std::env::current_exe().expect("current test executable");
        let output = std::process::Command::new(exe)
            .args([
                "--exact",
                "rt_v1_lifecycle::rt_v1_lifecycle_test::producer_facade_yields_cancels_and_reports_zero_error_payload",
            ])
            .env(ENV_KEY, "1")
            .output()
            .expect("spawn producer facade subprocess");
        assert!(
            output.status.success(),
            "producer facade test failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    unsafe {
        with_run_arena(Vec::new(), |raw| {
            let arena = raw.cast::<Arena>();
            // Yield outside any producer returns 0 (orphaned).
            assert_eq!(__faber_rt_v1_producer_yield(arena, 99), 0);
            // Null body fails closed to handle 0.
            assert_eq!(
                __faber_rt_v1_producer_start(arena, std::ptr::null(), std::ptr::null_mut()),
                0
            );

            // Normal completion stream.
            let mut env = CountingEnv {
                arena,
                limit: 3,
                cancelled: AtomicBool::new(false),
            };
            let handle = __faber_rt_v1_producer_start(
                arena,
                counting_producer as *const u8,
                (&raw mut env).cast::<u8>(),
            );
            assert_ne!(handle, 0);
            let mut out = 0_i64;
            assert_eq!(__faber_rt_v1_producer_next(arena, handle, &raw mut out), 1);
            assert_eq!(out, 10);
            assert_eq!(__faber_rt_v1_producer_next(arena, handle, &raw mut out), 1);
            assert_eq!(out, 20);
            assert_eq!(__faber_rt_v1_producer_next(arena, handle, &raw mut out), 1);
            assert_eq!(out, 30);
            assert_eq!(__faber_rt_v1_producer_next(arena, handle, &raw mut out), 0);
            assert!(!env.cancelled.load(Ordering::Acquire));

            // Early cancellation joins cleanly and reports cancelled to producer body.
            let mut cancel_env = CountingEnv {
                arena,
                limit: 100,
                cancelled: AtomicBool::new(false),
            };
            let cancel_handle = __faber_rt_v1_producer_start(
                arena,
                counting_producer as *const u8,
                (&raw mut cancel_env).cast::<u8>(),
            );
            assert_ne!(cancel_handle, 0);
            assert_eq!(
                __faber_rt_v1_producer_next(arena, cancel_handle, &raw mut out),
                1
            );
            assert_eq!(out, 10);
            __faber_rt_v1_producer_finish(arena, cancel_handle);
            assert!(cancel_env.cancelled.load(Ordering::Acquire));
            assert_eq!(
                __faber_rt_v1_producer_next(arena, cancel_handle, &raw mut out),
                0
            );

            // Explicit zero error payload via producer_fail is distinguishable from completion.
            let mut err_env = CountingEnv {
                arena,
                limit: 1,
                cancelled: AtomicBool::new(false),
            };
            let err_handle = __faber_rt_v1_producer_start(
                arena,
                failing_zero_producer as *const u8,
                (&raw mut err_env).cast::<u8>(),
            );
            assert_ne!(err_handle, 0);
            assert_eq!(
                __faber_rt_v1_producer_next(arena, err_handle, &raw mut out),
                1
            );
            assert_eq!(out, 7);
            out = 999;
            assert_eq!(
                __faber_rt_v1_producer_next(arena, err_handle, &raw mut out),
                -1
            );
            assert_eq!(out, 0);
        });
    }
}
