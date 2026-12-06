//! Driver proof for the literal-table trap messages of Wasm inf conversions.

#[test]
fn wasm_inf_conversion_trap_text_matches_the_integer_family() {
    for (source, expected, stale) in [
        (
            include_str!("../../../corpus/behavior/inf/infinite-float-to-integer-trap/main.fab"),
            "float to integer conversion out of range",
            "float to inf conversion out of range",
        ),
        (
            include_str!("../../../corpus/behavior/inf/narrowing-integer-conversion-trap/main.fab"),
            "integer conversion out of range",
            "inf to integer conversion out of range",
        ),
    ] {
        let result = radix_module::program::compile_cli_source("inf-trap.fab", source, radix_module::Target::MirWasm);
        let Some(radix_module::Output::WasmText(output)) = result.output else {
            panic!("Wasm compilation failed: {:?}", result.diagnostics);
        };
        assert!(output.code.contains(expected), "{}", output.code);
        assert!(!output.code.contains(stale), "{}", output.code);
    }
}
