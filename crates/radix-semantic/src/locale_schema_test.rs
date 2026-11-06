//! Locale pack schema assertions live apart from catalog-identity coverage.

use super::{LocalePack, known_diagnostic_codes, latin_locale_pack};
use std::collections::BTreeSet;

const CODEGEN_DIAGNOSTIC_CODE: &str = "CODEGEN001";

#[test]
fn latin_scaffold_includes_uncatalogued_codegen_envelope() {
    let pack = latin_locale_pack();
    let codegen = &pack.diagnostics[CODEGEN_DIAGNOSTIC_CODE];

    let mut expected_codes = known_diagnostic_codes();
    assert!(expected_codes.insert(CODEGEN_DIAGNOSTIC_CODE.to_string()));
    let scaffold_codes = pack.diagnostics.keys().cloned().collect::<BTreeSet<_>>();
    assert_eq!(scaffold_codes, expected_codes);
    assert_eq!(codegen.message, "CODEGEN001");
    assert!(codegen.help.is_none());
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
    assert!(codegen.message.is_empty());
    assert_eq!(
        codegen.issues["c_constant_initialization_cycle"].message,
        "initialization cycle: {cycle}"
    );
}
