use super::{HirArtifactError, load_fhir};
use crate::driver::AnalyzeRequest;
use std::path::Path;

#[test]
fn discard_bindings_survive_neutral_artifact() {
    use crate::driver::{Config, Session, analyze_source};
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/feature/name-hole/name-hole.fab");
    let source = std::fs::read_to_string(&path).expect("fixture reads");
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("English pack");
    let session = Session::new(Config::default().with_locale_pack(pack));
    let original = analyze_source(&session, &path.display().to_string(), &source, AnalyzeRequest::default())
        .expect("fixture analyzes");
    assert!(!original.discard_binding_exprs.is_empty());
    let mut artifact = crate::hir::serialize::from_analyzed(&original, "fixture", "fixture.fab");
    assert_eq!(artifact.discard_binding_exprs, original.discard_binding_exprs);
    let loaded = load_fhir(&postcard::to_allocvec(&artifact).unwrap()).expect("artifact loads");
    assert_eq!(loaded.discard_binding_exprs, original.discard_binding_exprs);
    artifact.presentation = radix_hir::HirPresentation::empty();
    let loaded = load_fhir(&postcard::to_allocvec(&artifact).unwrap()).expect("neutral artifact loads");
    assert_eq!(loaded.discard_binding_exprs, original.discard_binding_exprs);
    artifact
        .discard_binding_exprs
        .push(radix_hir::HirId(u32::MAX));
    assert!(matches!(
        load_fhir(&postcard::to_allocvec(&artifact).unwrap()),
        Err(HirArtifactError::DanglingIndex { kind: "HirId", .. })
    ));
}
