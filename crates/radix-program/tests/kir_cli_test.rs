//! Device KIR extraction from CLI packages does not require runtime arguments.

#[test]
fn cli_operand_emits_nvptx_kir() {
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, include_str!("fixtures/kir-cli-operand.fab")).unwrap();
    let config = faber_cli::package::product_locale_base();
    let text = faber_cli::package::kir_document::emit_documents(&config, &entry, "nvptx-sm80")
        .expect("emit KIR without runtime operands");
    let split = radix_module::driver::split_frontmatter(&text).unwrap();
    let programs = radix_kir::program_codec::decode_programs(split.kir_section().unwrap().content)
        .expect("decode KIR");
    assert!(!programs.is_empty());
    assert!(
        programs
            .iter()
            .all(|(_, target)| target.id.0 == "nvptx-sm80")
    );
    assert!(
        programs
            .iter()
            .any(|(program, _)| !program.stages.is_empty())
    );
}

#[test]
fn cli_operand_without_device_kernels_still_refuses_kir() {
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(
        &entry,
        "@ cli \"greet\"\n@ operand string name\nmain args args { print args.name }\n",
    )
    .unwrap();
    let diagnostics = faber_cli::package::kir_document::emit_documents(
        &faber_cli::package::product_locale_base(),
        &entry,
        "nvptx-sm80",
    )
    .expect_err("a CLI package without kernels has no KIR document");
    assert!(
        diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id
                == Some(radix_module::diagnostics::DiagnosticId::DeviceUnsupported)
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "reason" && arg.value == "no device kernels")
        }),
        "{diagnostics:?}"
    );
}
