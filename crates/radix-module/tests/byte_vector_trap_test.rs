//! Byte-vector mismatch wording through the source-to-emitter pipeline.

const SOURCE: &str =
    include_str!("../../../corpus/behavior/register-conversio/byte-vector-short-live-payload/main.fab");

#[test]
fn byte_vector_trap_text_is_shared() {
    use radix_module::{Output, codegen::Target, program::compile_cli_source};
    for source in [
        SOURCE,
        include_str!("../../../corpus/behavior/register-conversio/byte-vector-partial-lane/main.fab"),
    ] {
        let mut outputs = Vec::new();
        #[cfg(feature = "hir-c")]
        {
            let result = compile_cli_source("byte-vector.fab", source, Target::HirC);
            let Some(Output::C(output)) = result.output else {
                panic!("C: {:?}", result.diagnostics)
            };
            outputs.push(output.code);
        }
        #[cfg(feature = "hir-python")]
        {
            let result = compile_cli_source("byte-vector.fab", source, Target::HirPython);
            let Some(Output::Python(output)) = result.output else {
                panic!("Python: {:?}", result.diagnostics)
            };
            outputs.push(output.code);
        }
        #[cfg(feature = "hir-rust")]
        {
            let result = compile_cli_source("byte-vector.fab", source, Target::HirRust);
            let Some(Output::Rust(output)) = result.output else {
                panic!("Rust: {:?}", result.diagnostics)
            };
            outputs.push(output.code);
        }
        #[cfg(feature = "mir-sexp")]
        {
            let result = compile_cli_source("byte-vector.fab", source, Target::MirSexp);
            let Some(Output::Sexp(output)) = result.output else {
                panic!("S-expression: {:?}", result.diagnostics)
            };
            outputs.push(output.code);
        }
        for code in outputs {
            assert!(
                code.contains(radix_runtime_contract::trap::text::BYTES_VECTOR_LENGTH_MISMATCH),
                "{code}"
            );
            assert!(
                code.contains(radix_runtime_contract::trap::text::BITS_LIST_LENGTH_MISMATCH),
                "{code}"
            );
            assert!(!code.contains("octeti vector length mismatch"), "{code}");
        }
    }
}
