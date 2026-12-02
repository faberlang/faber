//! Locale diagnostic scaffold coverage uses catalog identities rather than rendered prose.

use super::{LocalePack, latin_locale_pack};
use std::collections::BTreeSet;

#[test]
fn latin_scaffold_covers_registered_diagnostic_codes_and_fault_codes() {
    let pack = latin_locale_pack();
    let codegen_code = radix_diagnostics::DiagnosticId::CodegenSourceReemissionFailed.code();

    let mut expected_codes: BTreeSet<String> = radix_diagnostics::DIAGNOSTIC_CODES
        .iter()
        .map(|entry| entry.code.to_owned())
        .collect();
    expected_codes.extend(
        radix_runtime_contract::fault_codes::FAULT_CODES
            .iter()
            .map(|fault| fault.code.to_owned()),
    );
    let scaffold_codes = pack.diagnostics.keys().cloned().collect::<BTreeSet<_>>();
    assert_eq!(scaffold_codes, expected_codes);
    assert!(scaffold_codes.contains(codegen_code));
}

#[test]
fn nested_issues_table_is_rejected_by_flat_pack_schema() {
    let err = LocalePack::from_toml_str(
        r#"
[pack]
id = "la"

[diagnostics.E0002.issues.c_constant_initialization_cycle]
message = "initialization cycle: {cycle}"

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect_err("retired nested [diagnostics.<CODE>.issues.*] table must be rejected");
    match err {
        super::LocalePackLoadError::Toml(parse_err) => {
            let rendered = parse_err.to_string();
            assert!(
                rendered.contains("unknown field `issues`"),
                "expected unknown field `issues` parse error, got: {rendered}"
            );
        }
        other => panic!("expected TOML parse error rejecting nested `issues`, got: {other:?}"),
    }
}

#[test]
fn float_class_diagnostic_templates_cover_reader_packs() {
    use radix_diagnostics::DiagnosticId;
    for id in super::installed_locale_registry().all_ids() {
        let pack = LocalePack::from_toml_path(format!(
            "{}/../../locale/{id}/pack.toml",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap_or_else(|err| panic!("load reader pack `{id}`: {err:?}"));
        for diag_id in [
            DiagnosticId::IsFiniteRequiresFloat,
            DiagnosticId::IsInfiniteRequiresFloat,
            DiagnosticId::IsNanRequiresFloat,
        ] {
            let flat_code = diag_id.code();
            assert!(
                pack.diagnostics.contains_key(flat_code),
                "{id}: {flat_code} ({diag_id:?})"
            );
        }
    }
}
