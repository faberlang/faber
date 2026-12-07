use super::{HirArtifactError, load_fhir_sexp};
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
    let loaded = load_fhir_sexp(&radix_hir_fhir::encode_sexp(&artifact).unwrap()).expect("artifact loads");
    assert_eq!(loaded.discard_binding_exprs, original.discard_binding_exprs);
    artifact.presentation = radix_hir::HirPresentation::empty();
    let loaded = load_fhir_sexp(&radix_hir_fhir::encode_sexp(&artifact).unwrap()).expect("neutral artifact loads");
    assert_eq!(loaded.discard_binding_exprs, original.discard_binding_exprs);
    artifact
        .discard_binding_exprs
        .push(radix_hir::HirId(u32::MAX));
    assert!(matches!(
        load_fhir_sexp(&radix_hir_fhir::encode_sexp(&artifact).unwrap()),
        Err(HirArtifactError::DanglingIndex { kind: "HirId", .. })
    ));
}

#[test]
fn sexp_module_components_from_analysis() {
    use crate::driver::{Config, Session, analyze_source};
    use radix_hir_fhir::sexp::*;
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/feature/name-hole/name-hole.fab");
    let source = std::fs::read_to_string(&path).unwrap();
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap();
    let session = Session::new(Config::default().with_locale_pack(pack));
    let original = analyze_source(&session, &path.display().to_string(), &source, AnalyzeRequest::default()).unwrap();
    let artifact = crate::hir::serialize::from_analyzed(&original, "fixture", "fixture.fab");
    assert!(!artifact.discard_binding_exprs.is_empty());
    let mut interner = original.interner.clone();
    let type_text = encode_type_table_snapshot(&artifact.types, &original.interner)
        .unwrap()
        .to_string_compact();
    let types = decode_type_table(&parse_text(&type_text).unwrap(), &mut interner).unwrap();
    assert_eq!(
        postcard::to_allocvec(&artifact.types).unwrap(),
        postcard::to_allocvec(&types.snapshot()).unwrap()
    );
    let calls = decode_resolved_generic_calls(
        &parse_text(
            &encode_resolved_generic_calls(&artifact.resolved_generic_calls, &original.interner)
                .unwrap()
                .to_string_compact(),
        )
        .unwrap(),
        &mut interner,
    )
    .unwrap();
    let edge = decode_tensor_edge_policies(
        &parse_text(
            &encode_tensor_edge_policies(&artifact.tensor_edge_policies)
                .unwrap()
                .to_string_compact(),
        )
        .unwrap(),
    )
    .unwrap();
    let shape = decode_shape_obligations(
        &parse_text(
            &encode_shape_obligations(&artifact.shape_obligations)
                .unwrap()
                .to_string_compact(),
        )
        .unwrap(),
    )
    .unwrap();
    let provenance = decode_provenance(
        &parse_text(
            &encode_provenance(&artifact.capability_provenance)
                .unwrap()
                .to_string_compact(),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        postcard::to_allocvec(&calls).unwrap(),
        postcard::to_allocvec(&artifact.resolved_generic_calls).unwrap()
    );
    assert_eq!(
        postcard::to_allocvec(&edge).unwrap(),
        postcard::to_allocvec(&artifact.tensor_edge_policies).unwrap()
    );
    assert_eq!(
        postcard::to_allocvec(&shape).unwrap(),
        postcard::to_allocvec(&artifact.shape_obligations).unwrap()
    );
    assert_eq!(
        postcard::to_allocvec(&provenance).unwrap(),
        postcard::to_allocvec(&artifact.capability_provenance).unwrap()
    );
    let facts = decode_function_facts(
        &parse_text(
            &encode_function_facts(&artifact.function_facts)
                .unwrap()
                .to_string_compact(),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        postcard::to_allocvec(&facts).unwrap(),
        postcard::to_allocvec(&artifact.function_facts).unwrap()
    );
    let tables = ModuleSideTables {
        resolved_generic_calls: &calls,
        tensor_edge_policies: Some(&edge),
        shape_obligations: Some(&shape),
        capability_provenance: Some(&provenance),
        kernel_requirements: Some(&artifact.kernel_requirements),
        discard_binding_exprs: &artifact.discard_binding_exprs,
    };
    let text = encode_hir_module(&original.hir, &original.interner)
        .unwrap()
        .to_string_compact();
    let decoded = decode_hir_module(&parse_text(&text).unwrap(), &mut interner, &types, &tables).unwrap();
    assert_eq!(
        postcard::to_allocvec(&original.hir).unwrap(),
        postcard::to_allocvec(&decoded).unwrap()
    );
    assert_eq!(
        encode_hir_module(&decoded, &interner)
            .unwrap()
            .to_string_compact(),
        text
    );
    let bad = [crate::hir::HirId(u32::MAX)];
    let bad_tables = ModuleSideTables { discard_binding_exprs: &bad, ..tables };
    assert!(decode_hir_module(&parse_text(&text).unwrap(), &mut interner, &types, &bad_tables).is_err());
    let tokens = decode_display_tokens(
        &parse_text(&encode_display_tokens(&artifact.display_tokens).to_string_compact()).unwrap(),
    )
    .unwrap();
    assert_eq!(tokens, artifact.display_tokens);
}

#[test]
fn sexp_formatted_output_from_analysis() {
    use crate::driver::{Config, Session, analyze_source};
    use radix_hir_fhir::sexp::{ModuleSideTables, decode_hir_module, encode_hir_module, parse_text};
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/keyword/scribe/nota.fab");
    let source = std::fs::read_to_string(&path).unwrap();
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap();
    let session = Session::new(Config::default().with_locale_pack(pack));
    let original = analyze_source(&session, &path.display().to_string(), &source, AnalyzeRequest::default()).unwrap();
    let text = encode_hir_module(&original.hir, &original.interner)
        .unwrap()
        .to_string_compact();
    assert!(text.contains("format-call"));
    let mut interner = original.interner.clone();
    let decoded = decode_hir_module(
        &parse_text(&text).unwrap(),
        &mut interner,
        &original.types,
        &ModuleSideTables::default(),
    )
    .unwrap();
    assert_eq!(
        postcard::to_allocvec(&original.hir).unwrap(),
        postcard::to_allocvec(&decoded).unwrap()
    );
}

#[test]
fn sexp_conversion_from_analysis() {
    use crate::driver::{Config, Session, analyze_source};
    use radix_hir_fhir::sexp::{ModuleSideTables, decode_hir_module, encode_hir_module, parse_text};
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/operator-group/inf-valor/inf-valor.fab");
    let source = std::fs::read_to_string(&path).unwrap();
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap();
    let session = Session::new(Config::default().with_locale_pack(pack));
    let original = analyze_source(&session, &path.display().to_string(), &source, AnalyzeRequest::default()).unwrap();
    let text = encode_hir_module(&original.hir, &original.interner)
        .unwrap()
        .to_string_compact();
    assert!(text.contains("conversion"));
    let mut interner = original.interner.clone();
    let decoded = decode_hir_module(
        &parse_text(&text).unwrap(),
        &mut interner,
        &original.types,
        &ModuleSideTables::default(),
    )
    .unwrap();
    assert_eq!(
        postcard::to_allocvec(&original.hir).unwrap(),
        postcard::to_allocvec(&decoded).unwrap()
    );
}

#[test]
fn sexp_type_checks_from_analysis() {
    use crate::driver::{Config, Session, analyze_source};
    use radix_hir_fhir::sexp::{ModuleSideTables, decode_hir_module, encode_hir_module, parse_text};
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/keyword/est/est.fab");
    let source = std::fs::read_to_string(&path).unwrap();
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap();
    let session = Session::new(Config::default().with_locale_pack(pack));
    let original = analyze_source(&session, &path.display().to_string(), &source, AnalyzeRequest::default()).unwrap();
    let text = encode_hir_module(&original.hir, &original.interner)
        .unwrap()
        .to_string_compact();
    assert!(text.contains("type-check"));
    let mut interner = original.interner.clone();
    let decoded = decode_hir_module(
        &parse_text(&text).unwrap(),
        &mut interner,
        &original.types,
        &ModuleSideTables::default(),
    )
    .unwrap();
    assert_eq!(
        postcard::to_allocvec(&original.hir).unwrap(),
        postcard::to_allocvec(&decoded).unwrap()
    );
}
