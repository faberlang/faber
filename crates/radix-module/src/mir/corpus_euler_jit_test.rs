//! End-to-end clif-JIT execution over the checked-in Euler-identifier runtime
//! corpus cases.
//!
//! The retired-comparison emission pin proves both cases compile; this test runs
//! the generated image so the `exp` libcall, the abbreviated-identifier
//! normalization, and the printed float/bool text are exercised before a corpus
//! run. The harness copies the arena and callback pattern from
//! [`corpus_u64_jit_test`] deliberately: this case prints floats and locale
//! booleans, so it needs the canonical float renderer and the program's display
//! tokens rather than the integer harness's Rust `Display`.

#[cfg(feature = "mir-clif")]
#[test]
fn corpus_euler_jit_runtime_cases_execute() {
    use radix_runtime_contract::display::display_bivalens;
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_types::NumericWidth;
    use std::ffi::c_void;
    use std::sync::Mutex;

    static TRAPS: Mutex<Vec<String>> = Mutex::new(Vec::new());
    static UNSUPPORTED: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    static TOKENS: Mutex<Option<DisplayTokens>> = Mutex::new(None);

    extern "C" fn boundary(_: *const c_void) {}
    unsafe extern "C" fn tokens(
        _: *const c_void,
        true_pointer: *const u8,
        true_length: i64,
        false_pointer: *const u8,
        false_length: i64,
        none_pointer: *const u8,
        none_length: i64,
        tuple_pointer: *const u8,
        tuple_length: i64,
    ) {
        let word = |pointer: *const u8, length: i64| {
            // SAFETY: the runtime hands a live token slice for the declared length.
            let bytes = unsafe { std::slice::from_raw_parts(pointer, length.max(0) as usize) };
            String::from_utf8_lossy(bytes).into_owned()
        };
        *TOKENS.lock().unwrap() = Some(DisplayTokens {
            true_: word(true_pointer, true_length),
            false_: word(false_pointer, false_length),
            none: word(none_pointer, none_length),
            tuple: word(tuple_pointer, tuple_length),
        });
    }
    unsafe extern "C" fn trap(suffix: *const u8, length: i64) {
        // SAFETY: the runtime hands a live suffix slice; the test records its text.
        let text = unsafe { std::slice::from_raw_parts(suffix, length.max(0) as usize) };
        TRAPS
            .lock()
            .unwrap()
            .push(String::from_utf8_lossy(text).into_owned());
    }
    unsafe extern "C" fn trap_store(_value: i64, suffix: *const u8, length: i64, _unsigned: i8) {
        // SAFETY: the runtime hands a live suffix slice; the test records its text.
        let text = unsafe { std::slice::from_raw_parts(suffix, length.max(0) as usize) };
        TRAPS
            .lock()
            .unwrap()
            .push(String::from_utf8_lossy(text).into_owned());
    }
    unsafe extern "C" fn trap_conversion(suffix: *const u8, length: i64) {
        // SAFETY: the runtime hands a live suffix slice; the test records its text.
        let text = unsafe { std::slice::from_raw_parts(suffix, length.max(0) as usize) };
        TRAPS
            .lock()
            .unwrap()
            .push(String::from_utf8_lossy(text).into_owned());
    }
    unsafe extern "C" fn print_f64(arena: *mut Vec<String>, _: i32, value: f64, narrow: i32) {
        let width = if narrow == 0 {
            NumericWidth::F64
        } else {
            NumericWidth::F32
        };
        // SAFETY: the test passes a live output vector as the arena for this invocation.
        unsafe { &mut *arena }.push(radix_mir_values::value::display_float_at_width(value, Some(width)));
    }
    unsafe extern "C" fn print_bool(arena: *mut Vec<String>, _: i32, value: i8) {
        let tokens = TOKENS.lock().unwrap();
        let tokens = tokens
            .as_ref()
            .expect("the program installs display tokens before printing");
        let text = display_bivalens(value != 0, tokens).to_owned();
        // SAFETY: the test passes a live output vector as the arena for this invocation.
        unsafe { &mut *arena }.push(text);
    }
    // Every other runtime symbol is outside this harness: recording it keeps the
    // case honest instead of feeding the program a fabricated result.
    unsafe extern "C" fn unsupported() {
        UNSUPPORTED.lock().unwrap().push("runtime symbol");
    }

    for case in [
        "corpus/behavior/euler-identifier/en-runtime/main.fab",
        "corpus/behavior/euler-identifier/la-runtime/main.fab",
    ] {
        let path = std::env::current_dir()
            .expect("current package directory")
            .join("../../")
            .join(case);
        let fixture = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {case}: {err}"));
        let (prefix, faber_and_stdout) = fixture
            .split_once("+++ faber\n")
            .unwrap_or_else(|| panic!("{case} has no faber section"));
        let (source, expected_stdout) = match faber_and_stdout.split_once("+++ text stdout\n") {
            Some((source, expected)) => (source, expected.trim()),
            None => panic!("{case} has no stdout section"),
        };
        let source = format!("{prefix}+++ faber\n{source}");

        TRAPS.lock().unwrap().clear();
        UNSUPPORTED.lock().unwrap().clear();
        *TOKENS.lock().unwrap() = None;
        let symbols = radix_mir_clif::abi::RUNTIME_SYMBOLS
            .iter()
            .map(|symbol| {
                (
                    symbol.name,
                    match symbol.name {
                        "__faber_clif_v1_call_enter" | "__faber_clif_v1_call_leave" => boundary as *const u8,
                        "__faber_clif_v1_set_display_tokens" => tokens as *const u8,
                        "__faber_clif_v1_print_f64" => print_f64 as *const u8,
                        "__faber_clif_v1_print_bool" => print_bool as *const u8,
                        "__faber_clif_v1_trap" => trap as *const u8,
                        "__faber_clif_v1_trap_store" => trap_store as *const u8,
                        "__faber_clif_v1_trap_conversion" => trap_conversion as *const u8,
                        _ => unsupported as *const u8,
                    },
                )
            })
            .collect();
        let session = crate::Session::new(
            crate::Config::default()
                .with_target(crate::Target::MirClif)
                .with_latin_locale()
                .with_dev_locale_root()
                .with_clif_engine(crate::ClifEngine::Jit(crate::ClifRuntimeTable::new(symbols))),
        );
        let result =
            crate::driver::compile(&session, "corpus.fab", &source, crate::driver::ModuleCompileRequest::default());
        assert!(
            result.success(),
            "{case} declined to compile: {:?}",
            result.diagnostics.first().map(|d| format!("{:?}", d.code))
        );
        let Some(crate::Output::ClifJit(output)) = result.output else {
            panic!("{case} produced no JIT image");
        };
        let mut printed = Vec::<String>::new();
        // SAFETY: the image stays alive, and its invoked runtime callbacks use this live vector.
        let status = unsafe { (output.program.incipit())((&raw mut printed).cast()) };
        assert_eq!(status, 0, "{case} exited with {status}");
        assert!(TRAPS.lock().unwrap().is_empty(), "{case} trapped: {:?}", TRAPS.lock().unwrap());
        assert!(
            UNSUPPORTED.lock().unwrap().is_empty(),
            "{case} needs runtime symbols the harness does not provide"
        );
        assert_eq!(printed.join("\n"), expected_stdout, "{case} stdout mismatch");
    }
}
