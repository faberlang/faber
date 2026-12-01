//! Locale diagnostic scaffold coverage uses catalog identities rather than rendered prose.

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
    for id in ["ar", "en", "hi", "la", "th-TH", "vi", "zh-Hans", "zh-Hant"] {
        let pack = LocalePack::from_toml_path(format!(
            "{}/../../locale/{id}/pack.toml",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap_or_else(|err| panic!("load reader pack `{id}`: {err:?}"));
        for class in ["finite", "infinite", "nan"] {
            let key = format!("est_{class}_requires_float");
            assert!(
                pack.diagnostics["SEM011"].issues.contains_key(&key),
                "{id}: {key}"
            );
        }
    }
}
