//! Unit tests for the platform-neutral dynamic library loader helper.

use super::DynamicLibrary;

#[test]
fn open_missing_library_returns_error() {
    // SAFETY: nonexistent library name cannot execute initializers.
    let err = unsafe { DynamicLibrary::open("libfaber_nonexistent_test_library_9f8e7d6c.so") }
        .err()
        .expect("missing library must fail");
    assert!(!err.is_empty());
}

#[test]
fn open_rejects_interior_nul_byte() {
    // SAFETY: rejected before invoking OS loader.
    let err = unsafe { DynamicLibrary::open("bad\0name") }
        .err()
        .expect("interior NUL must fail");
    assert!(err.contains("NUL"), "unexpected error: {err}");
}

#[cfg(target_os = "macos")]
#[test]
fn open_system_library_and_resolve_symbol_on_macos() {
    // SAFETY: libSystem is already loaded in every macOS process.
    let lib = unsafe { DynamicLibrary::open("/usr/lib/libSystem.B.dylib") }
        .expect("open libSystem.B.dylib");
    // SAFETY: `getpid` is `extern "C" fn() -> i32`.
    let getpid: unsafe extern "C" fn() -> libc::pid_t =
        unsafe { lib.symbol("getpid\0") }.expect("resolve getpid");
    let pid = unsafe { getpid() };
    assert_eq!(pid, unsafe { libc::getpid() });

    let missing: Result<unsafe extern "C" fn(), String> =
        unsafe { lib.symbol("faber_definitely_missing_symbol_9f8e7d6c\0") };
    assert!(missing.is_err());

    let bad_nul: Result<unsafe extern "C" fn(), String> = unsafe { lib.symbol("getpid") };
    assert!(bad_nul.is_err());
}
