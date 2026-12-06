//! Driver coverage for the source label of a failed matrix-to-tensor conversion.

#[cfg(feature = "mir-wasm")]
#[test]
fn matrix_tensor_trap_wasm_uses_matrix_source() {
    let fixture = include_str!("../../../corpus/behavior/conversio-error-sites/matrix-tensor-size-mismatch/main.fab");
    let source = fixture.split_once("+++ faber\n").unwrap().1;
    let result = radix_module::program::compile_cli_source("matrix-tensor.fab", source, radix_module::Target::MirWasm);
    let Some(radix_module::Output::WasmText(output)) = result.output else {
        panic!("Wasm compilation failed: {:?}", result.diagnostics);
    };
    assert!(output.code.contains("matrix to tensor conversion failed"), "{}", output.code);
    assert!(!output.code.contains("list to tensor conversion failed"), "{}", output.code);
}

#[cfg(feature = "mir-clif")]
#[test]
fn matrix_tensor_trap_compiles_to_clif() {
    use radix_module::driver::{Config, ModuleCompileRequest, Session, compile};
    use radix_module::{ClifEngine, Output, Target};
    let fixture = include_str!("../../../corpus/behavior/conversio-error-sites/matrix-tensor-size-mismatch/main.fab");
    let source = fixture.split_once("+++ faber\n").unwrap().1;
    faber_cli::package::register_clif_runtime();
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root()
            .with_clif_engine(ClifEngine::Jit(radix_module::installed_clif_runtime().unwrap().clone())),
    );
    let result = compile(&session, "matrix-tensor.fab", source, ModuleCompileRequest::default());
    assert!(matches!(result.output, Some(Output::ClifJit(_))), "{:?}", result.diagnostics);
}

#[cfg(feature = "hir-ts")]
#[test]
fn matrix_tensor_trap_typescript_uses_matrix_source() {
    let fixture = include_str!("../../../corpus/behavior/conversio-error-sites/matrix-tensor-size-mismatch/main.fab");
    let source = fixture.split_once("+++ faber\n").unwrap().1;
    let result =
        radix_module::program::compile_cli_source("matrix-tensor.fab", source, radix_module::Target::HirTypeScript);
    let Some(radix_module::Output::TypeScript(output)) = result.output else {
        panic!("TypeScript compilation failed: {:?}", result.diagnostics);
    };
    assert!(output.code.contains("matrix to tensor conversion failed"), "{}", output.code);
    assert!(!output.code.contains("tensor conversion expected"), "{}", output.code);
}

#[cfg(feature = "hir-ts")]
#[test]
fn vector_tensor_trap_typescript_uses_vector_source() {
    let fixture = include_str!(
        "../../../corpus/behavior/tensor-family-conversio/tensor-family-conversio-vector-to-tensor-runs/main.fab"
    );
    let source = fixture.split_once("+++ faber\n").unwrap().1;
    let source = source.split_once("\n+++ text stdout").unwrap().0;
    let result =
        radix_module::program::compile_cli_source("vector-tensor.fab", source, radix_module::Target::HirTypeScript);
    let Some(radix_module::Output::TypeScript(output)) = result.output else {
        panic!("TypeScript compilation failed: {:?}", result.diagnostics);
    };
    assert!(output.code.contains("vector to tensor conversion failed"), "{}", output.code);
    assert!(!output.code.contains("tensor conversion expected"), "{}", output.code);
}
