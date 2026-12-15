#![cfg(feature = "private-tests")]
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
    const CHILD_CASE: &str = "FABER_TEST_U64_JIT_CASE";
    const STDOUT_START: &str = "--- corpus stdout ---\n";
    const STDOUT_END: &str = "--- end corpus stdout ---\n";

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

    let child_case = std::env::var(CHILD_CASE).ok();
    let cases = match child_case.as_deref() {
        Some(case) => {
            let index = cases
                .iter()
                .position(|&candidate| candidate == case)
                .unwrap_or_else(|| panic!("unknown corpus case: {case}"));
            &cases[index..=index]
        }
        None => &cases[..],
    };
    for &case in cases {
        let path = format!("{}/../../corpus/reference/{case}", env!("CARGO_MANIFEST_DIR"));
        let fixture = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("{case} unreadable"));
        assert!(fixture.contains("+++ faber\n"), "{case} has no faber section");
        let (source, expected_stdout) = fixture
            .split_once("+++ text stdout\n")
            .unwrap_or_else(|| panic!("{case} has no stdout golden"));

        if child_case.is_none() {
            // A production runtime trap exits the process. Isolate each image so a trap
            // reports the failing corpus case instead of stopping the entire test binary.
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "mir::corpus_u64_jit_test::u64_corpus_neighbors_execute_clif_jit",
                    "--nocapture",
                ])
                .env(CHILD_CASE, case)
                .output()
                .unwrap_or_else(|err| panic!("{case}: could not spawn JIT test: {err}"));
            let stdout = String::from_utf8(output.stdout).expect("UTF-8 JIT output");
            assert!(
                output.status.success(),
                "{case}: JIT child failed ({}):\n{stdout}\n{}",
                output.status,
                String::from_utf8_lossy(&output.stderr),
            );
            let actual = stdout
                .split_once(STDOUT_START)
                .and_then(|(_, rest)| rest.rsplit_once(STDOUT_END))
                .unwrap_or_else(|| panic!("{case}: missing JIT output delimiters: {stdout:?}"))
                .0;
            assert_eq!(
                actual.strip_suffix('\n').unwrap_or(actual),
                expected_stdout.trim(),
                "{case} stdout mismatch"
            );
            continue;
        }

        faber_cli::package::register_clif_runtime();
        let runtime = crate::installed_clif_runtime().expect("linked CLIF runtime");
        let host = crate::installed_clif_host_ops().expect("linked CLIF host operations");
        let session = crate::Session::new(
            crate::Config::default()
                .with_target(crate::Target::MirClif)
                .with_latin_locale()
                .with_dev_locale_root()
                .with_clif_engine(crate::ClifEngine::Jit(runtime.clone())),
        );
        let result =
            crate::driver::compile(&session, "corpus.fab", source, crate::driver::ModuleCompileRequest::default());
        assert!(result.success(), "{case} declined to compile: {:?}", result.diagnostics);
        let Some(crate::Output::ClifJit(output)) = result.output else {
            panic!("{case} produced no JIT image");
        };
        print!("{STDOUT_START}");
        let mut status = None;
        // SAFETY: the arena and imports come from the same linked runtime, and
        // the image is live throughout the call.
        unsafe {
            (host.run_with_arena)(Vec::new(), &mut |arena| {
                status = Some((output.program.incipit())(arena.cast_mut()));
            });
        }
        assert_eq!(status, Some(0), "{case} failed");
        print!("{STDOUT_END}");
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
