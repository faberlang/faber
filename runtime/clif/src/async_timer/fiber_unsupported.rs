//! No fiber admission on hosts without a supported coroutine stack.
use crate::Arena;
use std::ffi::c_void;

/// Fiber jobs are unavailable on this host; callers must use ordinary execution.
pub struct Fiber;

impl Fiber {
    /// Returns `Unsupported`; no body is executed.
    ///
    /// # Safety
    /// The arguments are not dereferenced on this host.
    pub unsafe fn new(
        _: *const Arena,
        _: unsafe extern "C" fn(*mut c_void) -> i64,
        _: *mut c_void,
    ) -> std::io::Result<Self> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "native timer fibers unavailable",
        ))
    }

    /// Returns `Unsupported`; no body is executed.
    ///
    /// # Safety
    /// The arguments are not dereferenced on this host.
    pub unsafe fn new_abandonable(
        root: *const Arena,
        body: unsafe extern "C" fn(*mut c_void) -> i64,
        env: *mut c_void,
    ) -> std::io::Result<Self> {
        unsafe { Self::new(root, body, env) }
    }

    /// No fiber can be admitted on this host.
    ///
    /// # Safety
    /// The arguments are not dereferenced on this host.
    pub unsafe extern "C" fn step(_: *mut u8, _: *mut i64, _: i8) -> i8 {
        -1
    }
}

/// Returns zero, requesting the ordinary blocking host path.
///
/// # Safety
/// No pointer is dereferenced.
pub unsafe fn suspend(_: i64) -> i8 {
    0
}

#[cfg_attr(not(test), unsafe(no_mangle))]
pub extern "C" fn __faber_clif_v1_async_timer_suspend(_: *const Arena, _: i64) -> i8 {
    0
}

pub(crate) fn is_abandonable(_: *const Arena) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn body(_: *mut c_void) -> i64 {
        0
    }

    #[test]
    fn unsupported_host_declines_and_uses_sync_fallback() {
        let result =
            unsafe { Fiber::new_abandonable(std::ptr::null(), body, std::ptr::null_mut()) };
        assert!(matches!(result, Err(error) if error.kind() == std::io::ErrorKind::Unsupported));
        assert!(!is_abandonable(std::ptr::null()));
        assert_eq!(__faber_clif_v1_async_timer_suspend(std::ptr::null(), 1), 0);
        assert_eq!(unsafe { suspend(1) }, 0);
        assert_eq!(
            unsafe { Fiber::step(std::ptr::null_mut(), std::ptr::null_mut(), 0) },
            -1
        );
    }
}
