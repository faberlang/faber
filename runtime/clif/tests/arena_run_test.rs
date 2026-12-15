use std::ffi::c_void;

use faber_rt_clif::{Arena, run_program, sermo};
use radix_runtime_contract::trap::Trap;

unsafe extern "C" fn open_conversation(arena: *const c_void) -> i32 {
    let route = b"tempus:monotonicum";
    let handle = unsafe {
        sermo::__faber_clif_v1_sermo_open(
            arena.cast::<Arena>(),
            route.as_ptr(),
            i64::try_from(route.len()).unwrap_or(0),
        )
    };
    i32::from(handle <= 0)
}

unsafe extern "C" fn trap_on_empty_list(arena: *const c_void) -> i32 {
    let list = faber_rt_clif::__faber_clif_v1_list_new(arena.cast::<Arena>());
    unsafe {
        faber_rt_clif::__faber_clif_v1_list_get(arena.cast::<Arena>(), list, 0);
    }
    0
}

#[test]
fn trap_stderr_child() {
    if std::env::var_os("FABER_CLIF_TRAP_STDERR_CHILD").is_none() {
        return;
    }

    // SAFETY: the callback exercises the emitted entry's arena argument and
    // exits from the runtime's checked list access before it can return.
    unsafe { run_program(Vec::new(), trap_on_empty_list) };
    panic!("an out-of-bounds list access must terminate the process");
}

#[test]
fn runtime_trap_flushes_stderr_before_process_exit() {
    let child = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args(["--exact", "trap_stderr_child", "--nocapture"])
        .env("FABER_CLIF_TRAP_STDERR_CHILD", "1")
        .output()
        .expect("spawn trap child");

    assert_eq!(child.status.code(), Some(70));
    let expected = format!("{}\n", Trap::ListIndexOutOfBounds.line());
    assert_eq!(child.stderr, expected.as_bytes());
}

#[test]
fn run_releases_arena_backed_conversations_before_returning() {
    for _ in 0..2 {
        // SAFETY: the callback uses the root arena only during its invocation
        // and has the entry signature emitted by the CLIF backend.
        let status = unsafe { run_program(Vec::new(), open_conversation) };
        assert_eq!(status, 0);
        assert_eq!(
            sermo::__faber_clif_v1_sermo_materialize_i64(std::ptr::null(), 1, 123),
            123,
            "a prior run's arena-backed handle must not survive its arena"
        );
    }
}

unsafe extern "C" fn trap_byte_list(arena: *const c_void) -> i32 {
    let arena = arena.cast::<Arena>();
    let text = std::env::var_os("FABER_BYTE_LIST_TEXT").is_some();
    let handle = if text {
        faber_rt_clif::text_from_utf8(unsafe { &*arena }, b"")
    } else {
        faber_rt_clif::__faber_clif_v1_list_new(arena)
            .cast_const()
            .cast()
    };
    let index = if std::env::var_os("FABER_BYTE_LIST_NEGATIVE").is_some() {
        -1
    } else {
        0
    };
    unsafe { faber_rt_clif::__faber_clif_v1_byte_list_get(arena, i64::from(text), handle, index) };
    0
}

#[test]
fn byte_list_trap_child() {
    if std::env::var_os("FABER_BYTE_LIST_TRAP_CHILD").is_some() {
        unsafe { run_program(Vec::new(), trap_byte_list) };
        panic!("invalid byte-list index must terminate the process");
    }
}

#[test]
fn byte_list_traps_match_list_index_failures() {
    for text in [false, true] {
        for negative in [false, true] {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command
                .args(["--exact", "byte_list_trap_child", "--nocapture"])
                .env("FABER_BYTE_LIST_TRAP_CHILD", "1");
            if text {
                command.env("FABER_BYTE_LIST_TEXT", "1");
            }
            if negative {
                command.env("FABER_BYTE_LIST_NEGATIVE", "1");
            }
            let child = command.output().expect("spawn byte-list trap child");
            assert_eq!(child.status.code(), Some(70));
            let expected = if negative {
                Trap::NegativeIndex
            } else {
                Trap::ListIndexOutOfBounds
            }
            .line();
            assert_eq!(child.stderr, format!("{expected}\n").as_bytes());
        }
    }
}

unsafe extern "C" fn contract_trap_route(arena: *const c_void) -> i32 {
    let arena = arena.cast::<Arena>();
    match std::env::var("FABER_CONTRACT_ROUTE").unwrap().as_str() {
        "window" => {
            let text = faber_rt_clif::text_from_utf8(unsafe { &*arena }, "é".as_bytes());
            unsafe { faber_rt_clif::__faber_clif_v1_text_slice(arena, text, 0, 2) };
        }
        "negative-window" => {
            let text = faber_rt_clif::text_from_utf8(unsafe { &*arena }, b"");
            unsafe { faber_rt_clif::__faber_clif_v1_text_slice(arena, text, -1, 0) };
        }
        "negative-find" => {
            let text = faber_rt_clif::text_from_utf8(unsafe { &*arena }, b"");
            unsafe { faber_rt_clif::__faber_clif_v1_text_find(arena, text, text, -1) };
        }
        "map" => {
            let map = faber_rt_clif::__faber_clif_v1_map_new(arena, 0);
            unsafe { faber_rt_clif::__faber_clif_v1_map_get(arena, map, 0, 0) };
        }
        "lookalike" => {
            let message = Trap::MapMissingKey.text();
            unsafe {
                faber_rt_clif::__faber_clif_v1_trap(arena, message.as_ptr(), message.len() as i64)
            };
        }
        _ => unreachable!(),
    }
    0
}

#[test]
fn contract_trap_route_child() {
    if std::env::var_os("FABER_CONTRACT_ROUTE").is_some() {
        unsafe { run_program(Vec::new(), contract_trap_route) };
        panic!("contract trap must terminate the process");
    }
}

#[test]
fn contract_trap_routes_keep_details_and_plain_user_text() {
    let cases = [
        (
            "window",
            Trap::TextWindowOutOfBounds {
                start: 0,
                end: 2,
                len: 1,
            }
            .line(),
        ),
        ("negative-window", Trap::NegativeIndex.line()),
        ("negative-find", Trap::NegativeIndex.line()),
        ("map", Trap::MapMissingKey.line()),
        (
            "lookalike",
            radix_runtime_contract::trap::trap_line(&Trap::MapMissingKey.text()),
        ),
    ];
    for (route, expected) in cases {
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "contract_trap_route_child", "--nocapture"])
            .env("FABER_CONTRACT_ROUTE", route)
            .output()
            .unwrap();
        assert_eq!(child.status.code(), Some(70), "{route}");
        assert_eq!(child.stderr, format!("{expected}\n").as_bytes(), "{route}");
    }
}
