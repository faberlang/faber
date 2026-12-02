//! A math prefix word (`sin`, `exp`, …) is a built-in operator spelling, never
//! a keyword near-miss: a refused shadowed `sin(x)` draws `SEM001` alone, with
//! no `LOCALE002` guess that `sin` meant `bin` (#5707).

use radix_module::diagnostics::DiagnosticId;
use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
use radix_module::locale::{LocalePack, workspace_locale_pack_path};

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("installed en pack should load")
}

fn arg<'a>(diagnostic: &'a radix_module::Diagnostic, name: &str) -> Option<&'a str> {
    diagnostic
        .args
        .iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.as_str())
}

#[test]
fn shadowed_math_word_call_draws_no_keyword_guess() {
    let source = "fn sin(f64 v) → f64 {\n    return v\n}\n\nmain {\n    print sin(1.0)\n}\n";
    let session = Session::new(Config::default().with_locale_pack(en_pack()));
    let diagnostics = match analyze_source(&session, "math-word.fab", source, AnalyzeRequest::default()) {
        Ok(_) => panic!("a shadowed math word prefix must be refused"),
        Err(diagnostics) => diagnostics,
    };
    assert!(
        diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::MathWordShadowed)),
        "{diagnostics:?}"
    );
    assert!(
        !diagnostics.iter().any(|d| {
            matches!(
                d.diagnostic_id,
                Some(DiagnosticId::LocaleKeywordSuggestion | DiagnosticId::SourceReadsAsOtherLocale)
            ) && arg(d, "spelling") == Some("sin")
        }),
        "a math word is never a keyword near-miss: {diagnostics:?}"
    );
}
