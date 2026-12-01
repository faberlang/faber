//! Locale diagnostic scaffold coverage uses catalog identities rather than rendered prose.

use super::{LocalePack, latin_locale_pack};
use std::collections::BTreeSet;

#[test]
fn latin_scaffold_covers_registered_diagnostic_codes_and_fault_codes() {
    let pack = latin_locale_pack();
    let codegen =
        &pack.diagnostics[radix_diagnostics::DiagnosticId::CodegenSourceReemissionFailed.code()];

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
    assert!(codegen.issues.is_empty());
}

#[test]
fn issue_only_diagnostic_parent_needs_no_message() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la"

[diagnostics.CODEGEN001.issues.c_constant_initialization_cycle]
message = "initialization cycle: {cycle}"

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect("an issue-only diagnostic family is a valid reader pack");

    let codegen = &pack.diagnostics["CODEGEN001"];
    assert!(
        codegen
            .issues
            .contains_key("c_constant_initialization_cycle")
    );
}

#[test]
fn float_class_diagnostic_templates_cover_reader_packs() {
    for id in super::installed_locale_registry().all_ids() {
        let pack = LocalePack::from_toml_path(format!(
            "{}/../../locale/{id}/pack.toml",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap_or_else(|err| panic!("load reader pack `{id}`: {err:?}"));
        for class in ["finite", "infinite", "nan"] {
            let key = format!("est_{class}_requires_float");
            let flat_code = radix_diagnostics::lookup_by_legacy("SEM011", Some(&key))
                .expect("float class issue must be registered")
                .code();
            assert!(
                pack.diagnostics.contains_key(flat_code),
                "{id}: {flat_code} ({key})"
            );
        }
    }
}
