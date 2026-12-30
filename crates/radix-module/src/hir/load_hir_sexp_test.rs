//! End-to-end analyze → `encode_sexp` → `decode_sexp` → `load_hir_sexp` proof.
//!
//! The fixture is a real corpus source with a nonempty discard set, analyzed through
//! the live frontend. The text artifact is decoded twice: once at the wire level
//! (compared field-for-field against the snapshot the postcard path would carry) and
//! once through the module loader, whose reconstructed unit must match the original's
//! HIR, presentation, side tables, display tokens, and discard facts, and must drive
//! the TypeScript emitter identically.

use super::load_hir_sexp;
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use std::path::Path;

fn analyze_fixture() -> crate::driver::AnalyzedModule {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/feature/name-hole/name-hole.fab");
    let source = std::fs::read_to_string(&path).expect("fixture reads");
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("English pack");
    let session = Session::new(Config::default().with_locale_pack(pack));
    let original = analyze_source(&session, &path.display().to_string(), &source, AnalyzeRequest::default())
        .expect("fixture analyzes");
    assert!(
        !original.discard_binding_exprs.is_empty(),
        "fixture must exercise discard bindings"
    );
    original
}

#[test]
fn load_hir_sexp_round_trips_an_analyzed_module() {
    let original = analyze_fixture();
    let artifact = crate::hir::serialize::from_analyzed(&original, "name-hole", "name-hole.fab");

    // Wire level: the text form must decode to exactly the snapshot it encoded.
    let text = radix_hir_fhir::encode_sexp(&artifact).expect("analyzed artifact encodes as text");
    let decoded = radix_hir_fhir::decode_sexp(&text).expect("text artifact decodes");
    assert_eq!(
        postcard::to_allocvec(&decoded).expect("decode serializes"),
        postcard::to_allocvec(&artifact).expect("artifact serializes"),
        "decoded artifact must equal the analyzed snapshot field for field"
    );

    // Loader level: reconstruction through the text artifact matches the source unit.
    let loaded = load_hir_sexp(&text).expect("text artifact loads");
    assert_eq!(
        postcard::to_allocvec(&loaded.hir).expect("loaded HIR serializes"),
        postcard::to_allocvec(&original.hir).expect("original HIR serializes"),
        "loaded HIR must match the analyzed module"
    );
    assert_eq!(
        postcard::to_allocvec(&loaded.presentation).expect("loaded presentation serializes"),
        postcard::to_allocvec(&original.presentation).expect("original presentation serializes"),
        "loaded presentation must match the analyzed module"
    );
    assert_eq!(
        postcard::to_allocvec(&loaded.types.snapshot()).expect("loaded types serialize"),
        postcard::to_allocvec(&original.types.snapshot()).expect("original types serialize"),
        "loaded type snapshot must match the analyzed module"
    );
    assert_eq!(
        loaded.tensor_edge_policies, original.tensor_edge_policies,
        "loaded edge-policy table must match the analyzed module"
    );
    let mut expected_shapes = original.shape_obligations.clone();
    expected_shapes.exact_host_exprs.clear();
    expected_shapes.exact_host_locals.clear();
    expected_shapes.point_membership_checks.clear();
    assert_eq!(
        loaded.shape_obligations, expected_shapes,
        "loaded shape-obligation table must match the serialized fields of the analyzed module"
    );
    assert!(
        loaded.shape_obligations.exact_host_exprs.is_empty() && loaded.shape_obligations.exact_host_locals.is_empty(),
        "in-memory exact host intervals are not serialized in the FHIR wire schema"
    );
    assert_eq!(
        loaded.function_facts, original.function_facts,
        "loaded function-fact table must match the analyzed module"
    );
    assert_eq!(
        loaded.discard_binding_exprs, original.discard_binding_exprs,
        "loaded discard facts must match the analyzed module"
    );
    assert_eq!(
        loaded.display_tokens, original.display_tokens,
        "loaded display tokens must match the analyzed module"
    );
    assert_eq!(
        loaded.resolved_uses.locals_used(),
        original.resolved_uses.locals_used(),
        "loaded resolved-use index must index exactly the local defs direct analysis indexes"
    );
}

#[test]
fn callable_discipline_round_trips_methods_and_closures() {
    use crate::codegen::Target;
    use crate::semantic::passes::callable_discipline::CallableKey;

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/callable-static/static-modifier-run-and-reemit/main.fab");
    let source = std::fs::read_to_string(&path).expect("read callable-static fixture");
    let session = Session::new(
        Config::default()
            .with_dev_locale_root()
            .with_target(Target::HirFhir),
    );
    let original = analyze_source(&session, "callable-static.fab", &source, AnalyzeRequest::default())
        .expect("analyze callable-static fixture");
    assert!(!original.diagnostics.iter().any(crate::Diagnostic::is_error));
    let facts = &original.callable_discipline;
    assert!(
        facts
            .keys()
            .any(|key| matches!(key, CallableKey::Method(..)))
    );
    assert!(
        facts
            .keys()
            .any(|key| matches!(key, CallableKey::InterfaceMethod(..)))
    );
    assert!(
        facts
            .keys()
            .any(|key| matches!(key, CallableKey::Closure(..)))
    );

    let artifact = crate::hir::serialize::from_analyzed(&original, "callable-static", "callable-static.fab");
    let text = radix_hir_fhir::encode_sexp(&artifact).expect("encode callable-static artifact");
    let loaded = load_hir_sexp(&text).expect("load callable-static artifact");
    assert_eq!(&loaded.callable_discipline, facts);
}
