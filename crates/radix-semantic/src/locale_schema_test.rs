//! Locale pack schema assertions live apart from catalog-identity coverage.

use super::{LocalePack, known_diagnostic_codes, latin_locale_pack};
use std::collections::BTreeSet;

const CODEGEN_DIAGNOSTIC_CODE: &str = "CODEGEN001";

#[test]
fn constructor_intrinsic_locale_rows_are_separate_from_value_methods() {
    use radix_intrinsics::IntrinsicReceiver;

    for (source, spelling) in [
        (include_str!("../../../locale/en/pack.toml"), "prefill"),
        (include_str!("../../../locale/la/pack.toml"), "praeimple"),
    ] {
        let pack = LocalePack::from_toml_str(source).expect("valid locale pack");
        assert_eq!(pack.intrinsic_surface("praeimple"), spelling);
        assert_eq!(
            pack.constructor_intrinsic_canonical(IntrinsicReceiver::List, spelling),
            Some("praeimple")
        );
        assert_eq!(
            pack.constructor_intrinsic_canonical(IntrinsicReceiver::Tensor, spelling),
            None
        );
        assert_eq!(
            pack.intrinsic_canonical(IntrinsicReceiver::List, spelling),
            None
        );
    }
}

#[test]
fn constructor_intrinsic_locale_aliases_are_family_scoped() {
    use radix_intrinsics::IntrinsicReceiver;

    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "test"
[intrinsics]
praeimple = { canonical = "prefill", aliases = ["fill"] }
[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect("constructor row is recognized");
    assert_eq!(
        pack.constructor_intrinsic_canonical(IntrinsicReceiver::List, "fill"),
        Some("praeimple")
    );
    assert_eq!(
        pack.constructor_intrinsic_canonical(IntrinsicReceiver::List, "praeimple"),
        None
    );
    assert_eq!(
        pack.constructor_intrinsic_canonical(IntrinsicReceiver::List, "append"),
        None
    );
}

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

#[test]
fn shared_range_word_and_scan_total_spelling_load_together() {
    // `exclusive` is both the `ante` range word and the `scan_exclusive`
    // total mode; `inclusive` is likewise `usque` and `scan_inclusive`.
    LocalePack::from_toml_str(
        r#"
[pack]
id = "en-test"
fallback = ["la"]

[keywords]
ante = "exclusive"
scan_exclusive = "exclusive"
usque = "inclusive"
scan_inclusive = "inclusive"

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect("a range word may repeat the scan-total spelling exactly");
}

#[test]
fn shared_range_word_exception_requires_equal_canonicals() {
    // The scan row may repeat the range word only when it is the same
    // spelling; an alias that repeats the range word is still a duplicate.
    let err = LocalePack::from_toml_str(
        r#"
[pack]
id = "en-test"
fallback = ["la"]

[keywords]
ante = "exclusive"
scan_exclusive = { canonical = "other", aliases = ["exclusive"] }

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect_err("an unequal canonical does not sanction the duplicate");

    let super::LocalePackLoadError::Validation(issues) = err else {
        panic!("expected validation error");
    };
    assert!(
        issues.contains(&super::LocalePackIssue::DuplicateSpelling {
            spelling: "exclusive".to_string()
        }),
        "expected DuplicateSpelling for 'exclusive' in issues: {issues:?}"
    );
}
