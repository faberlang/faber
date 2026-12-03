//! End-to-end clif-JIT regressions over checked-in corpus programs.
//!
//! `u64_shift_high_bit_methods_execute_clif_jit` (in
//! [`integer_literal_method_test`]) pins the u64 shift-by-63 smoke case. These
//! companions pin the neighbouring corpus programs whose u64 values cross
//! calls — the exact-value ABI the shift fix rides on — so a regression in
//! pattern-slot tracking, generic witnesses, or mut-call writeback fails here
//! before it can fail a corpus run.

#[cfg(feature = "mir-clif")]
#[test]
fn u64_corpus_neighbors_execute_clif_jit() {
    use std::ffi::c_void;
    use std::sync::Mutex;

    static TRAPS: Mutex<Vec<String>> = Mutex::new(Vec::new());
    static UNSUPPORTED: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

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
    unsafe extern "C" fn trap_store(_value: i64, suffix: *const u8, length: i64, _unsigned: i8) {
        // SAFETY: the runtime hands a live suffix slice; the test records its text.
        let text = unsafe { std::slice::from_raw_parts(suffix, length.max(0) as usize) };
        TRAPS
            .lock()
            .unwrap()
            .push(String::from_utf8_lossy(text).into_owned());
    }
    unsafe extern "C" fn trap_store_wide(_low: i64, _high: i64, suffix: *const u8, length: i64, _unsigned: i8) {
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
    unsafe extern "C" fn print_wide(arena: *mut Vec<String>, _: i32, low: i64, high: i64) {
        // SAFETY: the test passes a live output vector as the arena for this invocation.
        unsafe { &mut *arena }.push(((i128::from(high) << 64) | i128::from(low as u64)).to_string());
    }
    unsafe extern "C" fn print_int(arena: *mut Vec<String>, _: i32, value: i64) {
        // SAFETY: the test passes a live output vector as the arena for this invocation.
        unsafe { &mut *arena }.push(value.to_string());
    }
    unsafe extern "C" fn print_f64(arena: *mut Vec<String>, _: i32, value: f64, _narrow: i32) {
        // SAFETY: the test passes a live output vector as the arena for this invocation.
        unsafe { &mut *arena }.push(format!("{value}"));
    }
    unsafe extern "C" fn print_bool(arena: *mut Vec<String>, _: i32, value: i8) {
        // SAFETY: the test passes a live output vector as the arena for this invocation.
        unsafe { &mut *arena }.push(if value != 0 { "true" } else { "false" }.to_string());
    }
    unsafe extern "C" fn print_text(arena: *mut Vec<String>, _: i32, _handle: *const c_void) {
        // SAFETY: the test passes a live output vector as the arena for this invocation.
        UNSUPPORTED.lock().unwrap().push("print_text");
        unsafe { &mut *arena }.push("<text>".to_string());
    }
    unsafe extern "C" fn print_bits(arena: *mut Vec<String>, _: i32, _pattern: i64, _width: i32) {
        // SAFETY: the test passes a live output vector as the arena for this invocation.
        UNSUPPORTED.lock().unwrap().push("print_bits");
        unsafe { &mut *arena }.push("<bits>".to_string());
    }
    // Every other runtime symbol is outside this harness: recording it keeps the
    // case honest instead of feeding the program a fabricated result.
    unsafe extern "C" fn unsupported() {
        UNSUPPORTED.lock().unwrap().push("runtime symbol");
    }

    // Corpus programs whose whole runtime surface is integer/boolean printing.
    let cases = [
        "keyword/numerus/sized-numerus.fab",
        "concept/unsigned-param/unsigned-param.fab",
        "concept/signed-param/nested-signed-param.fab",
        "type/u8/mixed-width-range.fab",
        "operator-group/u64-mut-call-writeback/u64-mut-call-writeback.fab",
        "operator-group/numerus/wrapping-store-rule.fab",
        "smoke/sinistrata/u64-shift-high-bit.fab",
        "../behavior/exact-integer/value-form-sinistrata-and-divisa-in-range-stores-pass/main.fab",
        "../behavior/numerus-faults/runner-shifts-numerus-by-exact-width-in-range/main.fab",
        "../behavior/saturating-word/saturating-word-shifts-saturate-at-the-store/main.fab",
    ];

    for case in cases {
        let path = format!("{}/../../corpus/reference/{case}", env!("CARGO_MANIFEST_DIR"));
        let fixture = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("{case} unreadable"));
        let source = fixture
            .split_once("+++ faber\n")
            .map(|(_, rest)| rest)
            .unwrap_or_else(|| panic!("{case} has no faber section"));
        let (source, expected_stdout) = match source.split_once("+++ text stdout\n") {
            Some((source, expected)) => (source, expected.trim()),
            None => (source, ""),
        };
        let source = format!("{}+++ faber\n{source}", fixture.split_once("+++ faber\n").unwrap().0);

        TRAPS.lock().unwrap().clear();
        UNSUPPORTED.lock().unwrap().clear();
        let symbols = radix_mir_clif::abi::RUNTIME_SYMBOLS
            .iter()
            .map(|symbol| {
                (
                    symbol.name,
                    match symbol.name {
                        "__faber_clif_v1_call_enter" | "__faber_clif_v1_call_leave" => boundary as *const u8,
                        "__faber_clif_v1_set_display_tokens" => tokens as *const u8,
                        "__faber_clif_v1_print_wide" => print_wide as *const u8,
                        "__faber_clif_v1_print_i64" => print_int as *const u8,
                        "__faber_clif_v1_print_f64" => print_f64 as *const u8,
                        "__faber_clif_v1_print_bool" => print_bool as *const u8,
                        "__faber_clif_v1_print_text" => print_text as *const u8,
                        "__faber_clif_v1_print_bits" => print_bits as *const u8,
                        "__faber_clif_v1_trap" => trap as *const u8,
                        "__faber_clif_v1_trap_store" => trap_store as *const u8,
                        "__faber_clif_v1_trap_store_wide" => trap_store_wide as *const u8,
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

/// A value-returning shift wider than the store's slot hands an exact `u64` across a call before
/// the slot stores it. The conversion to `int`/`numerus` and the checked store into a saturating
/// word both keep that exact value, so the program compiles instead of declining at the call
/// boundary.
#[cfg(feature = "mir-clif")]
#[test]
fn u64_shift_result_store_regressions_compile_through_clif() {
    for case in [
        "exact-integer/power-and-shift-methods-hold-at-every-word-width/main.fab",
        "saturating-word/saturating-word-shifts-saturate-at-the-store/main.fab",
    ] {
        let path = format!("{}/../../corpus/behavior/{case}", env!("CARGO_MANIFEST_DIR"));
        let fixture = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("{case} unreadable"));
        let source = fixture
            .split_once("+++ faber\n")
            .map(|(prefix, rest)| format!("{prefix}+++ faber\n{rest}"))
            .unwrap_or_else(|| panic!("{case} has no faber section"));
        let session = crate::Session::new(
            crate::Config::default()
                .with_target(crate::Target::MirClif)
                .with_latin_locale()
                .with_dev_locale_root(),
        );
        let result =
            crate::driver::compile(&session, "corpus.fab", &source, crate::driver::ModuleCompileRequest::default());
        assert!(
            result.success(),
            "{case} declined to compile: {:?}",
            result
                .diagnostics
                .iter()
                .map(|d| format!("{:?}", d.code))
                .collect::<Vec<_>>()
        );
    }
}

/// A comma head is nested: each inner entry evaluates its bound and stride,
/// and can depend on the enclosing binder.
#[cfg(feature = "mir-clif")]
#[test]
fn implied_range_nested_entry_effects_execute_clif_jit() {
    use std::sync::Mutex;

    static PRINTED: Mutex<Vec<String>> = Mutex::new(Vec::new());
    unsafe extern "C" fn print_int(_: *const std::ffi::c_void, _: i32, value: i64) {
        PRINTED.lock().unwrap().push(value.to_string());
    }
    let case = include_str!("../../../../corpus/behavior/implied-range/nested-entry-effects/main.fab");
    let (source, expected) = case.split_once("+++ text stdout\n").unwrap();
    faber_cli::package::register_clif_runtime();
    let mut symbols = crate::installed_clif_runtime().unwrap().symbols();
    for (name, address) in &mut symbols {
        if *name == "__faber_clif_v1_print_i64" {
            *address = print_int as *const u8;
        }
    }
    let session = crate::Session::new(
        crate::Config::default()
            .with_target(crate::Target::MirClif)
            .with_latin_locale()
            .with_dev_locale_root()
            .with_clif_engine(crate::ClifEngine::Jit(crate::ClifRuntimeTable::new(symbols))),
    );
    let result = crate::driver::compile(&session, "nested.fab", source, crate::driver::ModuleCompileRequest::default());
    assert!(result.success(), "compile failed: {:?}", result.diagnostics);
    let Some(crate::Output::ClifJit(output)) = result.output else {
        panic!("no JIT image");
    };
    PRINTED.lock().unwrap().clear();
    let mut status = None;
    // SAFETY: the registered runtime supplies the arena used by this live JIT image.
    unsafe {
        (crate::installed_clif_host_ops().unwrap().run_with_arena)(Vec::new(), &mut |arena| {
            status = Some((output.program.incipit())(arena.cast_mut()));
        });
    }
    assert_eq!(status, Some(0));
    assert_eq!(PRINTED.lock().unwrap().join("\n"), expected.trim());
}
