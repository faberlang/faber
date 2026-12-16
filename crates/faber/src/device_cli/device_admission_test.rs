use super::*;
use radix::module::codegen::Target;
use radix::module::driver::Config;

#[test]
fn constructor_abi_refusal_carries_kernel_argument_and_data_error_class() {
    let directory = tempfile::Builder::new()
        .prefix("device-abi-refusal")
        .tempdir()
        .expect("temp dir");
    let input = directory.path().join("scalar_kernel.fab");
    std::fs::write(
        &input,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ kernel\n@ public\nfn narrowed(i32 n) → i16 {\n    return n ↦ i16 ⊥ 0\n}\n",
    )
    .expect("write package");
    let config = Config::default().with_target(Target::MirClif);

    let diagnostics = with_lowered_package_mir(&config, &input, |lowered| {
        crate::device_cli::cpu_proba::open_case_dispatcher(&input, lowered, None)
    })
    .expect("package lowers")
    .err()
    .expect("the CPU device refuses the unsupported kernel ABI");
    let refusal = diagnostics
        .iter()
        .find(|diagnostic| {
            diagnostic.diagnostic_id
                == Some(radix::module::diagnostics::DiagnosticId::DeviceUnsupported)
        })
        .expect("unsupported-kernel diagnostic");

    assert!(
        refusal
            .args
            .iter()
            .any(|arg| arg.name == "kernel" && arg.value == "narrowed"),
        "diagnostic argument identifies the source kernel: {refusal:?}"
    );
    assert_eq!(
        crate::exit_status::status_for_run_diagnostic(refusal),
        crate::exit_status::DATA_ERROR,
        "package-time device capability refusal is EX_DATAERR (65)"
    );
}
