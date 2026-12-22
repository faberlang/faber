//! A value binding may share a built-in type word's spelling.
//!
//! Name slots take `IDENTIFIER` (`name_slot`, `varia_decl`), and type words are
//! locale-resolved claims in type positions, not reserved value names. These
//! tests pin the two reference-case shapes — a `mut int int ← 0` local
//! (`corpus/reference/keyword/itera/in-functione.fab`) and a
//! `map<string, int> map` parameter
//! (`corpus/reference/operator-group/ergo/ergo-redde.fab`) — so name resolution
//! never reads such a binding as a type. Norma's `csv.fab` names a parameter
//! `map` the same way. Tests load the English reader pack because the type
//! words under test (`int`, `map`) are that pack's spellings.

#![cfg(test)]

use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn error_ids(source: &str) -> Vec<Option<DiagnosticId>> {
    analyze_en(source)
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| d.diagnostic_id)
        .collect()
}

#[test]
fn local_named_after_a_type_word_resolves_as_a_value() {
    let errors = error_ids(
        "fn supra(list<signed> numeri, signed limen) → signed {\n    mut signed signed ← 0\n    for from numeri let n {\n        if n ≻ limen {\n            signed ← signed + 1\n        }\n    }\n    return signed\n}\n\nmain {\n    let list<signed> numeri ← [1, 2, 3]\n    print supra(numeri, 2)\n}\n",
    );
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn parameter_named_after_a_type_word_resolves_as_a_value() {
    let errors = error_ids(
        "fn habet(map<string, signed> map, string clavis) → bool {\n    for ref map let k {\n        if k ≡ clavis then return true\n    }\n    return false\n}\n\nmain {\n    let map<string, signed> numeri ← { \"a\": 1 }\n    print habet(numeri, \"a\")\n}\n",
    );
    assert!(errors.is_empty(), "{errors:?}");
}
