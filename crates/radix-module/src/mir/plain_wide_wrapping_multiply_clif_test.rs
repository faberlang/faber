//! Wide dynamic operands of a `modulus<u8>` destination reduce in the word
//! before the ring operator, and a ring left shift takes its count exactly at
//! the count's own width. The store-policy case
//! `behavior/store-policy/plain-wide-wrapping-multiply` runs as a whole: every
//! product wraps as the ring says, and the oversized shift count shifts every
//! bit out instead of trapping.

use crate::Output;
use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session, compile};

#[cfg(feature = "mir-clif")]
fn run_clif_jit(source: &str) -> (i32, Vec<i64>, Vec<String>) {
    use std::ffi::c_void;
    use std::sync::Mutex;

    static TRAPS: Mutex<Vec<String>> = Mutex::new(Vec::new());

    extern "C" fn boundary(_: *const c_void) {}
    extern "C" fn tokens(
        _: *const c_void,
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
    unsafe extern "C" fn trap(suffix: *const u8, length: i64) {
        // SAFETY: the runtime hands a live suffix slice; the test records its text.
        let text = unsafe { std::slice::from_raw_parts(suffix, length.max(0) as usize) };
        TRAPS
            .lock()
            .unwrap()
            .push(String::from_utf8_lossy(text).into_owned());
    }
    unsafe extern "C" fn print_int(arena: *mut Vec<i64>, _: i32, value: i64) {
        // SAFETY: the test passes a live output vector as the arena for this invocation.
        unsafe { &mut *arena }.push(value);
    }
    extern "C" fn unexpected() {
        std::process::abort()
    }

    TRAPS.lock().unwrap().clear();
    let symbols = radix_mir_clif::abi::RUNTIME_SYMBOLS
        .iter()
        .map(|symbol| {
            (
                symbol.name,
                match symbol.name {
                    "__faber_clif_v1_call_enter" | "__faber_clif_v1_call_leave" => boundary as *const u8,
                    "__faber_clif_v1_set_display_tokens" => tokens as *const u8,
                    "__faber_clif_v1_print_i64" => print_int as *const u8,
                    "__faber_clif_v1_trap" => trap as *const u8,
                    _ => unexpected as *const u8,
                },
            )
        })
        .collect();
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale()
            .with_dev_locale_root()
            .with_clif_engine(crate::ClifEngine::Jit(crate::ClifRuntimeTable::new(symbols))),
    );
    let result = compile(
        &session,
        "plain-wide-wrapping-multiply.fab",
        source,
        ModuleCompileRequest::default(),
    );
    assert!(result.success(), "clif compile failed: {:?}", result.diagnostics);
    let Some(Output::ClifJit(output)) = result.output else {
        panic!("expected ClifJit output");
    };
    let mut printed = Vec::<i64>::new();
    // SAFETY: the JIT image stays alive and callbacks write into this live vector.
    let status = unsafe { (output.program.incipit())((&raw mut printed).cast()) };
    (status, printed, TRAPS.lock().unwrap().clone())
}

/// The whole store-policy case: both wide products and a wider shift count
/// reach the destination word, and nothing traps.
#[cfg(feature = "mir-clif")]
#[test]
fn plain_wide_wrapping_multiply_stores_wrap_on_clif_jit() {
    let case = "corpus/behavior/store-policy/plain-wide-wrapping-multiply/main.fab";
    let path = std::env::current_dir()
        .expect("current package directory")
        .join("../../")
        .join(case);
    let fixture = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {case}: {err}"));
    let (source, expected) = fixture
        .split_once("+++ faber\n")
        .expect("fixture has faber section")
        .1
        .split_once("+++ text stdout\n")
        .expect("fixture has stdout section");
    let (status, printed, traps) = run_clif_jit(source);
    assert_eq!(status, 0);
    assert!(traps.is_empty(), "unexpected traps: {traps:?}");
    assert_eq!(printed, [144, 188, 255, 168, 0, 0]);
    assert_eq!(
        printed
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n"),
        expected.trim()
    );
}
