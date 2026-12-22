//! A function may share a reader-pack type spelling.
//!
//! Pack type words (`tensor`, `list`, `int`, ...) are contextual, not
//! reserved: `fn tensor(...)` declares a value that calls resolve to, the type
//! spelling stays usable in type position, and only a user-declared *type* of
//! the same name is a duplicate. The rule is the same under every pack.

use crate::locale::LocalePack;
use crate::{PassConfig, test_support};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn analyze_with(id: &str, source: &str) -> test_support::AnalyzedFixture {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(id))
            .expect("installed pack should load"),
    );
    test_support::analyze_source_with_config(source, config)
}

fn has_diagnostic(result: &test_support::AnalyzedFixture, id: DiagnosticId) -> bool {
    result
        .diagnostics
        .iter()
        .any(|error| error.diagnostic_id == Some(id))
}

const EN_FN: &str = r"
fn tensor(signed x) → signed {
    return x + 1
}

fn dim(tensor<f32, [2]> t) → signed {
    return 2
}

fn caller() → signed {
    return tensor(3)
}
";

const LA_FN: &str = r"
functio tensor(signatus x) → signatus {
    redde x + 1
}

functio dim(tensor<f32, [2]> t) → signatus {
    redde 2
}

functio caller() → signatus {
    redde tensor(3)
}
";

#[test]
fn en_function_may_share_a_pack_type_word() {
    let result = analyze_with("en", EN_FN);
    assert!(!has_diagnostic(&result, DiagnosticId::DuplicateDefinition));
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn la_function_may_share_a_pack_type_word() {
    let result = analyze_with("la", LA_FN);
    assert!(!has_diagnostic(&result, DiagnosticId::DuplicateDefinition));
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn user_type_of_a_pack_type_word_is_still_a_duplicate() {
    let result = analyze_with("en", "type tensor = signed\n");
    assert!(has_diagnostic(&result, DiagnosticId::DuplicateDefinition));
}

#[test]
fn function_and_user_type_of_one_name_are_still_a_duplicate() {
    let result = analyze_with(
        "en",
        "type thing = signed\nfn thing(signed x) → signed {\n    return x\n}\n",
    );
    assert!(has_diagnostic(&result, DiagnosticId::DuplicateDefinition));
}
