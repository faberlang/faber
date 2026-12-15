//! A destination-typed rounding conversion (`let i8 a ← ⌊x⌉`, and its
//! `.floor()`/`.round()`/`.ceiling()`/`.truncate()` method twins) stores a
//! float-source rounded value into an integer slot narrower than the `i64`
//! carrier. Clif must round, check the declared width, and keep the store's own
//! trap instead of declining the pair as "conversion between representations".

use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, Config, ModuleCompileRequest, Session, compile};

#[cfg(feature = "mir-clif")]
fn run_clif_jit(source: &str) -> (i32, Vec<i64>) {
    use std::ffi::c_void;
    extern "C" fn unexpected() {
        std::process::abort()
    }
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
    unsafe extern "C" fn print_int(arena: *mut Vec<i64>, _: i32, value: i64) {
        // SAFETY: the JIT invocation passes a live vector as its arena.
        unsafe { &mut *arena }.push(value);
    }
    unsafe extern "C" fn trap_store(_: *mut c_void, value: i64, suffix: *const u8, length: i64, unsigned: i8) {
        use std::io::Write;
        // SAFETY: the generated code passes its live static suffix and length.
        let text = unsafe { std::slice::from_raw_parts(suffix, length as usize) };
        println!(
            "store-trap value={value} unsigned={unsigned} suffix={}",
            String::from_utf8_lossy(text)
        );
        std::io::stdout().flush().unwrap();
        std::process::exit(86);
    }
    let runtime_symbols = radix_mir_clif::abi::RUNTIME_SYMBOLS
        .iter()
        .map(|symbol| {
            (
                symbol.name,
                match symbol.name {
                    "__faber_clif_v1_call_enter" | "__faber_clif_v1_call_leave" => boundary as *const u8,
                    "__faber_clif_v1_set_display_tokens" => tokens as *const u8,
                    "__faber_clif_v1_print_i64" => print_int as *const u8,
                    "__faber_clif_v1_trap_store" => trap_store as *const u8,
                    _ => unexpected as *const u8,
                },
            )
        })
        .collect();
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root()
            .with_clif_engine(crate::ClifEngine::Jit(crate::ClifRuntimeTable::new(runtime_symbols))),
    );
    let result = compile(&session, "round-width.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "clif compile failed: {:?}", result.diagnostics);
    let Some(crate::Output::ClifJit(output)) = result.output else {
        panic!("expected JIT output")
    };
    let mut printed = Vec::<i64>::new();
    // SAFETY: the image and the callback arena remain live during the invocation.
    let status = unsafe { (output.program.incipit())((&raw mut printed).cast()) };
    (status, printed)
}

/// The reference case stores every rounding glyph into `i64`, `i32`, `i8`, `u8`
/// and `u16` slots; its checked stdout stays in the corpus.
#[cfg(feature = "mir-clif")]
#[test]
fn rounding_glyph_width_slot_stores_emit_on_clif_jit() {
    let case = "corpus/reference/operator-group/round-store-widths/rounding-i64-slot.fab";
    let path = std::env::current_dir()
        .expect("current package directory")
        .join("../../")
        .join(case);
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {case}: {err}"));
    let (source, expected) = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout\n")
        .unwrap();
    let (status, printed) = run_clif_jit(source);
    assert_eq!(status, 0);
    assert_eq!(printed, [2, 3, -3, -2, -2, 2, 4]);
    assert_eq!(
        printed
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n"),
        expected.trim()
    );
}

/// Neighbouring members of the same conversion: the non-failable rounding
/// method twins and a narrower float receiver reach the identical store path.
#[cfg(feature = "mir-clif")]
#[test]
fn rounding_method_and_f32_receiver_width_slot_stores_emit_on_clif_jit() {
    let source = r#"
main {
    let float up ← 2.5
    let i8 a ← up.floor()
    let u16 b ← up.round()
    let i32 c ← up.ceiling()
    let u8 d ← up.truncate()
    let f32 narrow ← 3.5
    let i8 e ← ⌊narrow⌉
    print a
    print b
    print c
    print d
    print e
}
"#;
    let (status, printed) = run_clif_jit(source);
    assert_eq!(status, 0);
    assert_eq!(printed, [2, 2, 3, 2, 4]);
}

/// A rounded value outside the declared width traps at the store, so the pair
/// must reach emission rather than being refused before any check exists.
#[cfg(feature = "mir-clif")]
#[test]
fn out_of_range_rounding_store_still_emits_on_clif_jit() {
    const CHILD: &str = "FABER_ROUND_STORE_TRAP_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let source = r#"
main {
    let float huge ← 300.5
    let i8 a ← ⌊huge⌉
    print a
}
"#;
        run_clif_jit(source);
        panic!("store did not trap");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["out_of_range_rounding_store_still_emits_on_clif_jit", "--nocapture"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(86), "child: {:?}", output);
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("store-trap value=300 unsigned=0 suffix= does not fit in `i8` (declaration of `a`)"),
        "{stdout}"
    );
}

/// The same plan is refused for `u64`, whose full range does not fit the signed
/// `i64` carrier: the rounding store keeps the planner's existing guard rather
/// than silently approximating the target.
#[test]
fn rounding_into_a_carrier_wide_u64_slot_is_refused() {
    let source = r#"
main {
    let float up ← 2.5
    let u64 a ← ⌊up⌉
    print a
}
"#;
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let unit = crate::driver::analyze_source(&session, "round-width-u64.fab", source, AnalyzeRequest::default())
        .expect("analysis succeeds");
    let result = crate::driver::compile_analyzed(&session, "round-width-u64.fab", source, unit);
    let refusals: Vec<crate::diagnostics::DiagnosticId> = result
        .diagnostics
        .iter()
        .filter_map(|diagnostic| diagnostic.diagnostic_id)
        .collect();
    assert!(!result.success(), "float to u64 must stay outside the clif subset");
    assert!(
        refusals.contains(&crate::diagnostics::DiagnosticId::CodegenSourceReemissionFailed),
        "unexpected diagnostics: {refusals:?}"
    );
}
