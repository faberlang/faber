//! HIR v1 G2: target-neutral mode and access policy integration tests.

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use crate::semantic::{PassConfig, analyze};

fn analyze_base(source: &str) -> crate::semantic::SemanticResult {
    let la_pack = crate::locale::latin_locale_pack();
    let lex = crate::lexer::lex_with_locale_pack(source, &la_pack);
    let mut parsed = crate::parser::parse(lex);
    assert!(parsed.success(), "parse: {:?}", parsed.errors);
    let program = parsed.program.take().expect("program");
    // Base config: modes on, no Rust lifetime.
    let mut config = PassConfig::base();
    config.locale_pack = Some(la_pack.clone());
    analyze(&program, &config, &mut parsed.interner)
}

#[test]
fn mode_assign_to_ref_rejects_on_base_analysis() {
    let source = r"
genus Punctum { varia signatus x }
functio mutate(de Punctum p) → vacuum {
  p.x ← 2
}
incipit { }
";
    let result = analyze_base(source);
    assert!(
        !result.success(),
        "base analysis should reject assign through de: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::AssignThroughRef)),
        "missing AssignThroughRef: {:?}",
        result.diagnostics
    );
}

#[test]
fn mode_assign_to_ref_rejects_for_ts_go_targets() {
    let source = r"
genus Punctum { varia signatus x }
functio mutate(de Punctum p) → vacuum {
  p.x ← 2
}
incipit { }
";
    for target in [Target::HirTypeScript, Target::HirGo] {
        let la_pack = crate::locale::latin_locale_pack();
        let lex = crate::lexer::lex_with_locale_pack(source, &la_pack);
        let mut parsed = crate::parser::parse(lex);
        let program = parsed.program.take().expect("program");
        let mut config = PassConfig::for_target(target);
        config.borrow_analysis = false;
        config.locale_pack = Some(la_pack.clone());
        let result = analyze(&program, &config, &mut parsed.interner);
        assert!(
            !result.success(),
            "target {target:?} should reject assign through de: {:?}",
            result.diagnostics
        );
        assert!(
            result
                .diagnostics
                .iter()
                .any(|err| err.diagnostic_id == Some(DiagnosticId::AssignThroughRef)),
            "target {target:?}: {:?}",
            result.diagnostics
        );
    }
}
