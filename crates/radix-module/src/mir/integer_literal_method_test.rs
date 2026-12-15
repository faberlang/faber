//! Integer `potentia` (`power`) and `sinistra`/`sinistrata` (`shift_left`/`shifted_left`)
//! with a literal argument or literal receiver across every integer word width,
//! through MIR lowering and validation.

use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, Config, Session};

fn dump_source(source: &str) -> String {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirRust),
    );
    let unit = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default())
        .unwrap_or_else(|errors| panic!("analysis failed for:\n{source}\nerrors: {errors:?}"));
    super::dump_analyzed_unit(unit.application_view())
        .unwrap_or_else(|err| panic!("MIR lowering/validation failed for:\n{source}\nerror: {err:?}"))
}

#[test]
fn power_with_literal_argument_and_literal_receiver_validates_all_widths() {
    for width in ["i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "numerus"] {
        let source = format!(
            "incipit {{\n\
             \tsit {width} b ← 2\n\
             \tsit {width} p1 ← b.power(3)\n\
             \tsit {width} p2 ← b.power(0)\n\
             \tsit {width} p3 ← 2.power(3)\n\
             \tsit {width} p4 ← 0.power(0)\n\
             \tnota p1\n\
             \tnota p2\n\
             \tnota p3\n\
             \tnota p4\n\
             }}\n"
        );
        let dump = dump_source(&source);
        assert!(!dump.is_empty(), "width {width}");
    }
}

#[test]
fn shift_left_with_literal_argument_and_literal_receiver_validates_all_widths() {
    for width in [
        "i8",
        "i16",
        "i32",
        "i64",
        "u8",
        "u16",
        "u32",
        "u64",
        "numerus",
        "modulus<i8>",
        "modulus<i16>",
        "modulus<i32>",
        "modulus<i64>",
        "modulus<u8>",
        "modulus<u16>",
        "modulus<u32>",
        "modulus<u64>",
    ] {
        let source = format!(
            "incipit {{\n\
             \tvaria {width} x ← 2\n\
             \tsit {width} s1 ← x.sinistrata(1)\n\
             \tsit {width} s2 ← 2.sinistrata(1)\n\
             \tx.sinistra(1)\n\
             \tnota s1\n\
             \tnota s2\n\
             \tnota x\n\
             }}\n"
        );
        let dump = dump_source(&source);
        assert!(!dump.is_empty(), "width {width}");
    }
}

#[test]
fn u64_shift_high_bit_helpers_validate() {
    let dump = dump_source(
        "incipit {\n sit u64 x ← 1\n nota x.sinistrata(63) ⊥ 0\n varia u64 v ← 1\n v.sinistra(63)\n nota v\n}\n",
    );
    assert!(dump.contains("const uint 18446744073709551615"));
    assert!(dump.contains("<<"));
    assert!(dump.contains("return_error"));
}

#[cfg(feature = "mir-clif")]
#[test]
fn u64_shift_high_bit_methods_execute_clif_jit() {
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
    unsafe extern "C" fn print_wide(arena: *mut Vec<i128>, _: i32, low: i64, high: i64) {
        // SAFETY: the test passes a live output vector as the arena for this invocation.
        unsafe { &mut *arena }.push((i128::from(high) << 64) | i128::from(low as u64));
    }
    unsafe extern "C" fn print_int(arena: *mut Vec<i128>, _: i32, value: i64) {
        // SAFETY: the test passes a live output vector as the arena for this invocation.
        unsafe { &mut *arena }.push(i128::from(value));
    }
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
    // Exercise the actual corpus program, so its source cannot drift from the JIT regression.
    let fixture = include_str!("../../../../corpus/reference/smoke/sinistrata/u64-shift-high-bit.fab");
    let source = fixture
        .split_once("+++ faber\n")
        .expect("Faber section")
        .1
        .split_once("+++ text stdout\n")
        .expect("stdout section")
        .0;
    let result = crate::driver::compile(&session, "shift.fab", source, crate::driver::ModuleCompileRequest::default());
    assert!(result.success(), "clif-jit emission failed: {:?}", result.diagnostics);
    let Some(crate::Output::ClifJit(output)) = result.output else {
        panic!("expected a JIT image")
    };
    let mut printed = Vec::<i128>::new();
    // SAFETY: the image stays alive, and its invoked runtime callbacks use this live vector.
    let status = unsafe { (output.program.incipit())((&raw mut printed).cast()) };
    assert_eq!(status, 0);
    assert_eq!(printed, [1_i128 << 63, 1_i128 << 63, 1_i128 << 63, 77]);
    let expected_stdout = fixture
        .split_once("+++ text stdout\n")
        .expect("stdout section")
        .1
        .trim();
    let actual_stdout = printed
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(actual_stdout, expected_stdout);
}
