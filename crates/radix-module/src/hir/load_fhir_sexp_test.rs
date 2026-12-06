//! End-to-end analyze → `encode_sexp` → `decode_sexp` → `load_fhir_sexp` proof.
//!
//! The fixture is a real corpus source with a nonempty discard set, analyzed through
//! the live frontend. The text artifact is decoded twice: once at the wire level
//! (compared field-for-field against the snapshot the postcard path would carry) and
//! once through the module loader, whose reconstructed unit must match the original's
//! HIR, presentation, side tables, display tokens, and discard facts, and must drive
//! the TypeScript emitter identically.

use super::load_fhir_sexp;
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
fn load_fhir_sexp_round_trips_an_analyzed_module() {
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
    let loaded = load_fhir_sexp(&text).expect("text artifact loads");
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
    assert_eq!(
        loaded.shape_obligations, original.shape_obligations,
        "loaded shape-obligation table must match the analyzed module"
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
    let loaded = load_fhir_sexp(&text).expect("load callable-static artifact");
    assert_eq!(&loaded.callable_discipline, facts);
}

#[cfg(feature = "hir-ts")]
#[test]
fn load_fhir_sexp_emits_identical_typescript() {
    use crate::codegen::{Target, generate_from_analyzed};
    use crate::locale::LocalePack;

    // A real analysis of a discard-binding module whose types the TypeScript
    // carrier supports; the corpus name-hole fixture widens to `i128`, which
    // the TypeScript target refuses by design, so this inline module keeps the
    // discard facts while staying inside the emitter's carrier set.
    let source = concat!(
        "fn ignored(float ?) → float {\n",
        "    return 1.0\n",
        "}\n",
        "\n",
        "main {\n",
        "    let float ? ← 7.0\n",
        "    print ignored(9.0)\n",
        "}\n",
    );
    let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).expect("English pack");
    let session = Session::new(Config::default().with_locale_pack(pack));
    let original = analyze_source(&session, "discard-ts.fab", source, AnalyzeRequest::default())
        .expect("discard fixture analyzes");
    assert!(
        !original.discard_binding_exprs.is_empty(),
        "emitter fixture must exercise discard bindings"
    );
    let latin = crate::locale::latin_locale_pack();
    let surface = crate::locale::KeywordSurface::new(&latin);
    let direct = generate_from_analyzed(Target::HirTypeScript, &original, &surface).expect("direct TypeScript codegen");
    let direct_code = match &direct {
        crate::Output::TypeScript(output) => output.code.as_str(),
        _ => panic!("expected a TypeScript output"),
    }
    .to_owned();

    let artifact = crate::hir::serialize::from_analyzed(&original, "name-hole", "name-hole.fab");
    let text = radix_hir_fhir::encode_sexp(&artifact).expect("analyzed artifact encodes as text");
    let loaded = load_fhir_sexp(&text).expect("text artifact loads");
    let restored = generate_from_analyzed(Target::HirTypeScript, &loaded, &surface).expect("loaded TypeScript codegen");
    let restored_code = match &restored {
        crate::Output::TypeScript(output) => output.code.as_str(),
        _ => panic!("expected a TypeScript output"),
    };

    assert_eq!(
        direct_code, restored_code,
        "TypeScript emit must be identical after the S-expression round-trip"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn load_fhir_sexp_real_file_emits_identical_rust() {
    use crate::codegen::{Target, generate_from_analyzed};

    let original = analyze_fixture();
    let artifact = crate::hir::serialize::from_analyzed(&original, "name-hole", "name-hole.fab");
    let text = radix_hir_fhir::encode_sexp(&artifact).expect("artifact encodes");
    let loaded = load_fhir_sexp(&text).expect("artifact loads");
    let latin = crate::locale::latin_locale_pack();
    let surface = crate::locale::KeywordSurface::new(&latin);
    let code = |unit: &crate::driver::AnalyzedModule| match generate_from_analyzed(Target::HirRust, unit, &surface)
        .expect("Rust emission")
    {
        crate::Output::Rust(output) => output.code,
        _ => panic!("expected Rust output"),
    };
    assert_eq!(code(&original), code(&loaded));
}

#[cfg(feature = "hir-ts")]
#[test]
fn lean_loaded_unit_drives_typescript_emission() {
    use radix_codegen_shared::Codegen;
    let source = "fn square(float x) → float {\n    return x * x\n}\nmain {\n    print square(3.0)\n}\n";
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("English pack");
    let session = Session::new(Config::default().with_locale_pack(pack));
    let original = analyze_source(&session, "square.fab", source, AnalyzeRequest::default()).expect("analysis");
    let artifact = crate::hir::serialize::from_analyzed(&original, "square", "square.fab");
    let text = radix_hir_fhir::encode_sexp(&artifact).expect("text");
    let lean = radix_hir_fhir::loaded::load_sexp(&format!("+++ sexp hir\n{text}")).expect("lean load");
    let mut generator = crate::codegen::ts::TsCodegen::new(&lean.artifact.hir, &lean.types, &lean.interner);
    generator.set_display_tokens(lean.display_tokens.clone());
    generator.set_failable_facts(&lean.failable_facts);
    generator.set_library_registry(&lean.artifact.libraries);
    generator.set_ordo_order_rows(&lean.tensor_edge_policies.ordo_order.comparisons);
    let code = generator
        .generate(&lean.artifact.hir, &lean.types, &lean.interner)
        .expect("lean emission")
        .code;
    let latin = crate::locale::latin_locale_pack();
    let surface = crate::locale::KeywordSurface::new(&latin);
    let direct = crate::codegen::generate_from_analyzed(crate::codegen::Target::HirTypeScript, &original, &surface)
        .expect("direct emission");
    let crate::Output::TypeScript(direct) = direct else {
        panic!("expected TypeScript")
    };
    assert_eq!(code, direct.code);
    assert!(code.contains("square"));
    assert!(radix_hir_fhir::loaded::load_sexp("(artifact").is_err());
}
