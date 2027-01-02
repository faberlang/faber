use super::*;

unsafe extern "C" fn body(_: *mut c_void) -> i64 {
    0
}

#[test]
fn unsupported_host_declines_and_uses_sync_fallback() {
    let result = unsafe { Fiber::new_abandonable(std::ptr::null(), body, std::ptr::null_mut()) };
    assert!(matches!(result, Err(error) if error.kind() == std::io::ErrorKind::Unsupported));
    assert!(!is_abandonable(std::ptr::null()));
    assert_eq!(__faber_clif_v1_async_timer_suspend(std::ptr::null(), 1), 0);
    assert_eq!(unsafe { suspend(1) }, 0);
    assert_eq!(
        unsafe { Fiber::step(std::ptr::null_mut(), std::ptr::null_mut(), 0) },
        -1
    );
}
