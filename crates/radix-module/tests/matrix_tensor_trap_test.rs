#![cfg(feature = "private-tests")]
//! Driver coverage for the source label of a failed matrix-to-tensor conversion.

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
