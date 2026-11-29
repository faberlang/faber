use std::ffi::c_void;

use faber_rt_clif::{Arena, run_program, sermo};
use radix_runtime_contract::trap::{text::LIST_INDEX_OUT_OF_BOUNDS, trap_line};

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
    let expected = format!("{}\n", trap_line(LIST_INDEX_OUT_OF_BOUNDS));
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
    use radix_runtime_contract::trap::text::NEGATIVE_INDEX;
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
            let expected = trap_line(if negative {
                NEGATIVE_INDEX
            } else {
                LIST_INDEX_OUT_OF_BOUNDS
            });
            assert_eq!(child.stderr, format!("{expected}\n").as_bytes());
        }
    }
}
