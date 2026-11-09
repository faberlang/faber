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
    sit f32 quiet ← nonnumerus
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
