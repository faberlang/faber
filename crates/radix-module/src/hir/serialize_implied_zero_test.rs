//! The implied-zero range ruling on the FHIR handoff that plugin emitters read.
//!
//! `haskell`, `fortran`, `pascal`, `odin` and `cobol` are external `faber-emit-*`
//! plugins: the only in-tree seam for them is the `+++ sexp hir` document, whose
//! `range` nodes carry the ascending-only flag in place of a spelled start. Every
//! ruled form leaves analysis flagged, and explicit two-bound ranges keep the
//! bidirectional flag, so a plugin that reads the flag implements the ruling.

use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind, HirModule, HirRangeKind};

const SOURCE: &str = "+++ toml\nlocale = \"en\"\n+++ faber\n\
main {\n\
    let signed bound ← -3\n\
    for exclusive bound let i {}\n\
    for inclusive -1 let j {}\n\
    for exclusive 0 step 2 let k {}\n\
    for exclusive bound, inclusive 0 let a, b {}\n\
    for exclusive bound with inclusive 0 let c with d {}\n\
    for range 0 ‥ -3 let p {}\n\
    for range 10 … 0 step 5 let q {}\n\
    let signed s ← reduce via sum exclusive bound let e { return e }\n\
    let signed t ← reduce via product inclusive bound\n\
    let signed u ← reduce via sum from 0 ‥ -3\n\
}\n";

/// One `(implied_start, kind)` pair per `range` node, in walk order.
fn range_flags(hir: &HirModule) -> Vec<(bool, HirRangeKind)> {
    struct Scan(Vec<(bool, HirRangeKind)>);
    impl HirVisitor for Scan {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Range { implied_start, kind, .. } = &expr.kind {
                self.0.push((*implied_start, *kind));
            }
            walk_expr(self, expr);
        }
    }
    let mut scan = Scan(Vec::new());
    radix_hir::visit::walk_program(&mut scan, hir);
    scan.0
}

#[test]
fn fhir_handoff_flags_every_implied_zero_form_ascending_only() {
    let session = Session::new(Config::default().with_dev_locale_root());
    let unit = analyze_source(&session, "handoff.fab", SOURCE, AnalyzeRequest::default())
        .unwrap_or_else(|diagnostics| panic!("analyze: {diagnostics:?}"));

    use radix_hir::HirRangeKind::{Exclusive as X, Inclusive as I};
    let analyzed = range_flags(&unit.hir);
    // Single clauses (with and without a step), the nested comma pair, the
    // lockstep pair, two explicit walks, then the three reduction sources.
    let expected = [
        (true, X),
        (true, I),
        (true, X),
        (true, X),
        (true, I),
        (true, X),
        (true, I),
        (false, X),
        (false, I),
        (true, X),
        (true, I),
        (false, X),
    ];
    assert_eq!(analyzed, expected, "analyzed HIR range flags in walk order");

    // The document a plugin reads carries each flag in its `range` node: a
    // plugin-side decode of the encoded text yields the same flags.
    let artifact = crate::hir::serialize::from_analyzed(&unit, "test", "handoff.fab");
    let document = radix_hir_fhir::encode_sexp(&artifact).expect("encode FHIR document");
    let decoded = radix_hir_fhir::decode_sexp(&document).expect("decode FHIR document");
    assert_eq!(range_flags(&decoded.hir), expected, "decoded FHIR range flags");
}
