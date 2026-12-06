//! JIT receipts for entry-time arithmetic on lowered lockstep ranges.

use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
use radix_mir_clif::abi;
use std::ffi::c_void;
use std::io::Write;
use std::process::Command;

unsafe extern "C" fn tokens(
    _: *mut c_void,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
) {
}
unsafe extern "C" fn boundary(_: *mut c_void) {}
unsafe extern "C" fn trap(_: *mut c_void, ptr: *const u8, len: i64) {
    // SAFETY: the JIT passes its own constant trap text and byte length.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, usize::try_from(len).unwrap()) };
    let _ = writeln!(std::io::stdout(), "trap={}", String::from_utf8_lossy(bytes));
    std::process::exit(87);
}
unsafe extern "C" fn unexpected_store(_: *mut c_void, _: i64, _: *const u8, _: i64, _: i8) {
    std::process::exit(88);
}
unsafe extern "C" fn unexpected_wide_store(_: *mut c_void, _: i64, _: i64, _: *const u8, _: i64, _: i8) {
    std::process::exit(88);
}
unsafe extern "C" fn unexpected_print(_: *mut c_void, _: i32, _: *const c_void) {
    std::process::exit(88);
}
unsafe extern "C" fn unexpected_div(_: *mut c_void, _: i64, _: i64, _: i64, _: i64, _: i32) -> i64 {
    std::process::exit(88);
}
unsafe extern "C" fn unexpected_high(_: *mut c_void) -> i64 {
    std::process::exit(88);
}

#[test]
fn static_entry_intermediate_overflow_traps_in_jit() {
    const CASES: [&str; 3] = [
        include_str!("../../../../corpus/behavior/lockstep/range-static-intermediate-overflow/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-static-intermediate-start-overflow/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-static-intermediate-step-overflow/main.fab"),
    ];
    if let Ok(index) = std::env::var("LOCKSTEP_JIT_CHILD") {
        let case = CASES[index.parse::<usize>().unwrap()];
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        with_lowered_case_mode_and_interner(source, "en", false, true, |validated, interner| {
            let symbols = [
                (abi::SET_DISPLAY_TOKENS.name, tokens as *const u8),
                (abi::CALL_ENTER.name, boundary as *const u8),
                (abi::CALL_LEAVE.name, boundary as *const u8),
                (abi::TRAP.name, trap as *const u8),
                (abi::TRAP_STORE.name, unexpected_store as *const u8),
                (abi::TRAP_STORE_WIDE.name, unexpected_wide_store as *const u8),
                (abi::PRINT_TEXT.name, unexpected_print as *const u8),
                (abi::WIDE_DIV.name, unexpected_div as *const u8),
                (abi::WIDE_HI.name, unexpected_high as *const u8),
            ];
            let image = radix_mir_clif::emit_jit(validated, interner, &symbols).expect("JIT compilation");
            // SAFETY: token and call-boundary stubs ignore the dummy arena; execution must
            // trap before reaching any other runtime function.
            unsafe { (image.incipit())(std::ptr::null()) };
            panic!("overflow returned normally");
        });
        return;
    }
    for index in 0..CASES.len() {
        let output = Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg(format!(
                "{}::static_entry_intermediate_overflow_traps_in_jit",
                module_path!().split_once("::").unwrap().1
            ))
            .arg("--nocapture")
            .env("LOCKSTEP_JIT_CHILD", index.to_string())
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(87), "case {index}: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("integer overflow"),
            "case {index}: {output:?}"
        );
    }
}

// Text handles contain a native i64 length followed by UTF-8 bytes, as in the CLIF ABI.
fn test_text(bytes: &[u8]) -> *const u8 {
    let mut storage = vec![0u64; (8 + bytes.len()).div_ceil(8)].into_boxed_slice();
    let ptr = storage.as_mut_ptr().cast::<u8>();
    // SAFETY: storage has room for the header and payload and is leaked for the child process.
    unsafe {
        ptr.cast::<i64>().write(bytes.len() as i64);
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(8), bytes.len());
    }
    Box::leak(storage);
    ptr
}
unsafe fn test_text_bytes<'a>(ptr: *const u8) -> &'a [u8] {
    // SAFETY: CLIF supplies valid text handles, with a length header and live payload.
    unsafe { std::slice::from_raw_parts(ptr.add(8), *ptr.cast::<i64>() as usize) }
}
unsafe extern "C" fn text_from_i64(_: *const c_void, value: i64) -> *const u8 {
    test_text(value.to_string().as_bytes())
}
unsafe extern "C" fn text_join(_: *const c_void, count: i64, parts: *const *const u8) -> *const u8 {
    // SAFETY: CLIF supplies count live text handles.
    let handles = unsafe { std::slice::from_raw_parts(parts, count as usize) };
    let mut joined = Vec::new();
    for &handle in handles {
        // SAFETY: each handle is a live CLIF text.
        joined.extend_from_slice(unsafe { test_text_bytes(handle) });
    }
    test_text(&joined)
}
unsafe extern "C" fn text_concat(_: *const c_void, left: *const u8, right: *const u8) -> *const u8 {
    // SAFETY: both operands are live CLIF texts.
    let mut bytes = unsafe { test_text_bytes(left) }.to_vec();
    bytes.extend_from_slice(unsafe { test_text_bytes(right) });
    test_text(&bytes)
}
unsafe extern "C" fn print_text(_: *mut c_void, stream: i32, handle: *const u8) {
    assert_eq!(stream, 0);
    // SAFETY: CLIF supplies a live text handle.
    let bytes = unsafe { test_text_bytes(handle) };
    println!("{}", String::from_utf8_lossy(bytes));
}

unsafe extern "C" fn unexpected_print_i64(_: *mut c_void, _: i32, _: i64) {
    std::process::exit(88);
}

unsafe extern "C" fn unexpected_wide_from_i64(_: *mut c_void, _: *mut c_void, _: i64, _: i32, _: i32, _: i32) {
    std::process::exit(88);
}

unsafe extern "C" fn unexpected_wide_binop(_: *mut c_void, _: *mut c_void, _: i32, _: i64, _: i64, _: i32, _: i32) {
    std::process::exit(88);
}

unsafe extern "C" fn unexpected_wide_copy(_: *mut c_void, _: *mut c_void, _: i64, _: i32) {
    std::process::exit(88);
}

unsafe extern "C" fn unexpected_wide_narrow(
    _: *mut c_void,
    _: i64,
    _: i64,
    _: i64,
    _: i64,
    _: i64,
    _: i32,
    _: *const u8,
    _: i64,
) -> i64 {
    std::process::exit(88);
}

#[test]
fn mismatched_ranges_trap_before_jit_body() {
    const CASES: [(&str, &str, &str); 6] = [
        (
            include_str!("../../../../corpus/reference/concept/range-head-sugar-en/invalid-dynamic-aligned-empty.fab"),
            "en",
            "",
        ),
        (
            include_str!(
                "../../../../corpus/reference/concept/range-head-sugar-en/invalid-dynamic-aligned-empty-later.fab"
            ),
            "en",
            "",
        ),
        (
            include_str!(
                "../../../../corpus/reference/concept/range-head-sugar-en/invalid-dynamic-aligned-full-carrier.fab"
            ),
            "en",
            "",
        ),
        (
            include_str!(
                "../../../../corpus/reference/concept/range-head-sugar-la/invalid-dynamic-lockstep-length.fab"
            ),
            "la",
            "",
        ),
        (
            include_str!("../../../../corpus/reference/concept/range-head-sugar-en/invalid-carried-aligned-length.fab"),
            "en",
            "bound 9\nbound 2\n",
        ),
        (
            include_str!("../../../../corpus/reference/concept/range-head-sugar-en/invalid-dynamic-aligned-length.fab"),
            "en",
            "bound 10\nbound 0\nstep 3\nbound 3\nstep 1\nbound 0\nstep 2\n",
        ),
    ];
    if let Ok(index) = std::env::var("LOCKSTEP_EMPTY_JIT_CHILD") {
        let (case, locale, _) = CASES[index.parse::<usize>().unwrap()];
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        with_lowered_case_mode_and_interner(source, locale, false, true, |validated, interner| {
            let symbols = [
                (abi::SET_DISPLAY_TOKENS.name, tokens as *const u8),
                (abi::CALL_ENTER.name, boundary as *const u8),
                (abi::CALL_LEAVE.name, boundary as *const u8),
                (abi::TRAP.name, trap as *const u8),
                (abi::TRAP_STORE.name, unexpected_store as *const u8),
                (abi::TRAP_STORE_WIDE.name, unexpected_wide_store as *const u8),
                (abi::PRINT_TEXT.name, print_text as *const u8),
                (abi::PRINT_I64.name, unexpected_print_i64 as *const u8),
                (abi::WIDE_LIMBS_FROM_I64.name, unexpected_wide_from_i64 as *const u8),
                (abi::WIDE_LIMBS_BINOP.name, unexpected_wide_binop as *const u8),
                (abi::WIDE_LIMBS_COPY.name, unexpected_wide_copy as *const u8),
                (abi::WIDE_LIMBS_TO_NARROW_STORE.name, unexpected_wide_narrow as *const u8),
                (abi::TEXT_FROM_I64.name, text_from_i64 as *const u8),
                (abi::TEXT_JOIN.name, text_join as *const u8),
                (abi::TEXT_CONCAT.name, text_concat as *const u8),
                (abi::WIDE_DIV.name, unexpected_div as *const u8),
                (abi::WIDE_HI.name, unexpected_high as *const u8),
            ];
            let image = radix_mir_clif::emit_jit(validated, interner, &symbols).expect("JIT compilation");
            // SAFETY: the test runtime ignores the dummy arena and exits on a mismatch trap.
            unsafe { (image.incipit())(std::ptr::null()) };
            panic!("mismatch returned normally");
        });
        return;
    }
    for index in 0..CASES.len() {
        let output = Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg(format!(
                "{}::mismatched_ranges_trap_before_jit_body",
                module_path!().split_once("::").unwrap().1
            ))
            .arg("--nocapture")
            .env("LOCKSTEP_EMPTY_JIT_CHILD", index.to_string())
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(87), "case {index}: {output:?}");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let expected = format!("{}trap=iteration sources must have equal length\n", CASES[index].2);
        let actual = stdout
            .split_once("running 1 test\n")
            .expect("test harness output")
            .1;
        assert_eq!(actual, expected, "case {index}: {output:?}");
    }
}
