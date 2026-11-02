use std::ffi::c_void;

use faber_rt_clif::{Arena, run_program, sermo};

unsafe extern "C" fn open_conversation(arena: *const c_void) -> i32 {
    let route = b"tempus:monotonicum";
    let handle = unsafe {
        sermo::__faber_clif_v1_sermo_open(
            arena.cast::<Arena>(),
            route.as_ptr(),
            i64::try_from(route.len()).unwrap_or(0),
        )
    };
    if handle > 0 { 0 } else { 1 }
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
