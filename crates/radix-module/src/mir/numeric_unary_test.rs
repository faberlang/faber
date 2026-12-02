//! MC2 — rows for the numeric-unary family (`nega`/`negativa`/
//! `complementa`/`complementata`).
//!
//! The run rows moved to `corpus/behavior/numeric-unary/`.
//! `complement*` are number-only: the float SEM011 admission gate is
//! pinned here as a NEGATIVE row (fail-closed stays law, never widened).

use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};

#[test]
fn complement_methods_reject_float_at_sem011() {
    let session = Session::new(Config::default().with_latin_locale());
    for call in ["x.complementa()", "x.complementata()"] {
        let source = format!(
            "incipit {{
    varia fractus x ← 1.5
    {call}
}}"
        );
        let result = analyze_source(&session, "complement-fractus.fab", &source, AnalyzeRequest::default());
        let Err(diagnostics) = result else {
            panic!("expected fractus complement to stay SEM011-fail-closed: {call}");
        };
        assert!(
            diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(crate::diagnostics::DiagnosticId::BitwiseMethodRequiresIntReceiver)),
            "expected BitwiseMethodRequiresIntReceiver for {call}, got: {diagnostics:?}"
        );
    }
}
