//! IL-1 MIR and runner pins for non-finite literals.

use super::*;
use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, AnalyzedModule, Config, Session};

fn analyze(source: &str) -> AnalyzedModule {
    let session = Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_latin_locale(),
    );
    crate::driver::analyze_source(&session, "infinity.fab", source, AnalyzeRequest::default())
        .expect("analysis succeeds")
}

const SOURCE: &str = r"incipit {
    sit f32 positive ← ∞
    sit f32 quiet ← NaN
    sit f32 negative ← -∞
    nota positive
    nota quiet
    nota negative
}";

#[test]
fn non_finite_literals_lower_to_float_constants_and_neg_instruction() {
    let unit = analyze(SOURCE);
    let dump = dump_analyzed_unit(unit.application_view()).expect("MIR lowering succeeds");
    assert!(dump.contains("const float inf"), "infinity constant missing: {dump}");
    assert!(dump.contains("const float NaN"), "NaN constant missing: {dump}");
    assert!(dump.contains("neg %"), "negative infinity must use MIR negation: {dump}");
}

#[test]
fn float_classification_methods_lower_and_validate_in_mir_with_single_eval() {
    let source = r"functio next(f64 v) → f64 {
    redde v
}
incipit {
    sit f16 a ← 1.0
    sit bf16 b ← 1.0
    sit f32 c ← ∞
    sit f64 d ← NaN
    nota a.finite(), a.infinite(), a.nan()
    nota b.finite(), b.infinite(), b.nan()
    nota c.finite(), c.infinite(), c.nan()
    nota d.finite(), d.infinite(), d.nan()
    nota next(NaN).nan()
    nota next(∞).infinite()
    nota next(1.0).finite()
}";
    let unit = analyze(source);
    let dump = dump_analyzed_unit(unit.application_view()).expect("MIR lowering and validation succeed");
    assert!(dump.contains("!= "), "nan() must lower to IEEE self-inequality: {dump}");
    assert!(
        dump.contains("absolute("),
        "finite()/infinite() must lower through absolute(): {dump}"
    );
}
