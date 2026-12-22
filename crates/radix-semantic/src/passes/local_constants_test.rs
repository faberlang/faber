//! Local compile-time constants, `fixum T x = e` (DECISIONS design note).
//!
//! Contract:
//! - the initializer is evaluated by the statics' evaluator: literals,
//!   arithmetic, other local constants, and `generis` statics all qualify;
//! - the value must fit the declared type whatever its overflow policy;
//! - a non-constant initializer is SEM060 `constant_initializer_not_constant`;
//! - `varia T x = e` is a parse error naming the `=` rule;
//! - a constant is an ordinary immutable local of type `T`, usable in
//!   arithmetic;
//! - `←` keeps its runtime meaning: `sit T x ← e` accepts a runtime value.

use crate::PassConfig;
use crate::locale::LocalePack;
use crate::test_support::{analyze_source_with_config, analyze_source_with_config_la};
use radix_hir::HirStatementKind;
use radix_target::Target;

#[test]
fn constant_is_recorded_in_the_presentation_sidecar() {
    let fixture = analyze_source_with_config_la(
        "functio f() → signatus {\n    fixum signatus n = 4\n    sit signatus m ← 5\n    redde n + m\n}\n",
        PassConfig::for_target(Target::HirRust),
    );
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
    let hir = fixture.result.hir.as_ref().expect("hir");
    let radix_hir::HirItemKind::Function(func) = &hir.items[0].kind else {
        panic!("expected function");
    };
    let locals: Vec<_> = func
        .body
        .as_ref()
        .expect("body")
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) => Some(local.def_id),
            _ => None,
        })
        .collect();
    let recorded: Vec<_> = fixture
        .result
        .presentation
        .decls
        .ids_with_mark(radix_hir::HirDefMarkKind::CompileTimeLocal)
        .collect();
    assert_eq!(recorded.as_slice(), &[locals[0]]);
}

fn en_config() -> PassConfig {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    config
}

#[test]
fn english_spelling_is_a_constant_too() {
    let ok = analyze_source_with_config(
        "fn f() → signed {\n    const signed n = 4 * 8\n    return n\n}\n",
        en_config(),
    );
    assert!(ok.is_ok(), "diagnostics: {:?}", ok.diagnostics);
    let bad = analyze_source_with_config(
        "fn f(signed p) → signed {\n    const signed n = p + 1\n    return n\n}\n",
        en_config(),
    );
    assert!(
        bad.diagnostics.iter().any(|err| err.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ConstantInitializerNotConstant)),
        "diagnostics: {:?}",
        bad.diagnostics
    );
}
