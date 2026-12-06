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
