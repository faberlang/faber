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
