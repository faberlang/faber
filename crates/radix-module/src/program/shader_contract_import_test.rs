use super::*;

#[test]
fn imported_integer_contract_facts_and_refusals() {
    let (_temp, root) = temp_dir("shader-contract-imported-constants");
    fs::write(
        root.join("contract.fab"),
        r#"+++
locale = "en"
+++
@ public
const signed LOCATION = 0
@ public
const signed FORMAT = 4
@ public
const signed BAD = 99
@ public
@ shader_contract "fragment_output"
fn fragment_output_matches(signed location, signed format, signed role) → bool {
    return true
}
"#,
    )
    .unwrap();
    let session = crate::driver::Session::new(english_config());
    let analyze_with_import = |imports: &str, body: &str| {
        let source = format!("+++\nlocale = \"en\"\n+++\n{imports}\nmain {{\n    {body}\n}}\n");
        let path = root.join("main.fab");
        fs::write(&path, &source).unwrap();
        super::super::analyze_prepared_program_path(&session, &path, &source).unwrap()
    };
    let analyze = |body: &str| analyze_with_import("import from \"./contract\" let contract", body);
    let literal = analyze("assert contract.fragment_output_matches(0, 4, 2)");
    let named = analyze("assert contract.fragment_output_matches(contract.LOCATION, contract.FORMAT, 2)");
    assert!(literal.diagnostics.is_empty(), "{:?}", literal.diagnostics);
    assert!(named.diagnostics.is_empty(), "{:?}", named.diagnostics);
    let a = &literal.graphics_source.shader_fragment_outputs[0];
    let b = &named.graphics_source.shader_fragment_outputs[0];
    assert_eq!((a.location, a.format, a.role), (b.location, b.format, b.role));
    assert_eq!(b.location, 0);
    assert_eq!(b.format, radix_mir::MirVertexInputFormat::Float32x4);
    assert_eq!(b.role, radix_mir::ShaderStageIoRole::Color);
    let selective = analyze_with_import(
        "import from \"./contract\" let contract\nimport from \"./contract\" const LOCATION as loc, FORMAT as fmt,",
        "assert contract.fragment_output_matches(loc, fmt, 2)",
    );
    assert!(
        selective
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id == Some(DiagnosticId::ImportBindingRetired)),
        "{:?}",
        selective.diagnostics
    );
    let c = &selective.graphics_source.shader_fragment_outputs[0];
    assert_eq!((a.location, a.format, a.role), (c.location, c.format, c.role));
    let runtime = analyze("let signed x ← 0\n    assert contract.fragment_output_matches(x, 4, 2)");
    assert!(
        runtime
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ShaderContractArgNonConstant)),
        "{:?}",
        runtime.diagnostics
    );
    let invalid = analyze("assert contract.fragment_output_matches(0, contract.BAD, 2)");
    assert!(
        invalid
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ShaderContractCodeUnsupported)),
        "{:?}",
        invalid.diagnostics
    );
}
