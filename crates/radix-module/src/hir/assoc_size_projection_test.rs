use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use radix_hir::visit::{HirVisitor, walk_expr, walk_function};
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirFunction};

#[test]
fn assoc_size_projection_artifact_roundtrip() {
    let session = Session::new(Config::default().with_latin_locale());
    let source = "implendum A { fixum magnitudo D } functio f<M implet A>() → signatus { redde magnitudo M.D + 1 }";
    let original = analyze_source(&session, "projection.fab", source, AnalyzeRequest::default()).expect("analysis");
    let artifact = crate::hir::serialize::from_analyzed(&original, "test", "projection.fab");
    let wire = radix_hir_fhir::encode_sexp(&artifact).expect("encode");
    let loaded = crate::hir::artifact::load_hir_sexp(&wire).expect("load");
    struct Paths {
        paths: Vec<DefId>,
        params: Vec<DefId>,
    }
    impl HirVisitor for Paths {
        fn visit_expr(&mut self, e: &HirExpression) {
            if let HirExpressionKind::Binary(_, lhs, _) = &e.kind
                && let HirExpressionKind::Path(id) = lhs.kind
            {
                self.paths.push(id);
            }
            walk_expr(self, e);
        }
        fn visit_function(&mut self, f: &HirFunction) {
            self.params.extend(f.type_params.iter().map(|p| p.def_id));
            walk_function(self, f);
        }
    }
    let mut paths = Paths { paths: vec![], params: vec![] };
    paths.visit_program(&loaded.hir);
    let (base, index) = paths
        .paths
        .iter()
        .find_map(|id| loaded.types.assoc_size_value_indices.get(id))
        .expect("projection path");
    assert!(paths.params.contains(base));
    let radix_types::IndexExpr::Param(symbol) = loaded.types.get_index(*index) else {
        panic!("symbolic index")
    };
    assert_eq!(
        radix_types::parse_assoc_size(loaded.interner.resolve(*symbol)),
        Some(("M", "D"))
    );
}
