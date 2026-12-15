//! The `+++ lean model` freshness stamp: toml header, body, and imported-interface digests.

use super::portable_lean_input::{LEAN_FRESHNESS_SCHEMA_VERSION, portable_lean_freshness_stamp};

#[test]
fn lean_stamp_is_stable_for_the_same_inputs() {
    let a = vec!["a".to_owned(), "b".to_owned()];
    let b = vec!["b".to_owned(), "a".to_owned()];
    assert_eq!(
        portable_lean_freshness_stamp("locale = \"en\"\n", "corpus mihi salutem\n", &a),
        portable_lean_freshness_stamp("locale = \"en\"\n", "corpus mihi salutem\n", &b),
        "digest order must not matter"
    );
}

#[test]
fn lean_stamp_changes_with_every_freshness_input() {
    let base = portable_lean_freshness_stamp("locale = \"en\"\n", "corpus\n", &["a".to_owned()]);
    let header = portable_lean_freshness_stamp("locale = \"la\"\n", "corpus\n", &["a".to_owned()]);
    let body = portable_lean_freshness_stamp("locale = \"en\"\n", "corpus \n", &["a".to_owned()]);
    let digests = portable_lean_freshness_stamp("locale = \"en\"\n", "corpus\n", &["b".to_owned()]);
    for (name, stamp) in [("toml header", header), ("body", body), ("digests", digests)] {
        assert_ne!(base, stamp, "stamp must change with {name}");
    }
}

#[test]
fn lean_stamp_frames_header_and_digests_against_concatenation() {
    let framed = portable_lean_freshness_stamp("ab", "c", &["de".to_owned()]);
    assert_ne!(framed, portable_lean_freshness_stamp("a", "bc", &["de".to_owned()]));
    assert_ne!(
        framed,
        portable_lean_freshness_stamp("ab", "c", &["d".to_owned(), "e".to_owned()])
    );
    assert_ne!(
        portable_lean_freshness_stamp("", "λ\n", &["ab".to_owned(), "c".to_owned()]),
        portable_lean_freshness_stamp("", "λ\n", &["a".to_owned(), "bc".to_owned()])
    );
}

#[test]
fn lean_stamp_differs_from_mir_stamp() {
    let digests = vec!["iface".to_owned()];
    let lean = portable_lean_freshness_stamp("locale = \"en\"\n", "λ\n", &digests);
    let policy = super::PortableMirLoweringPolicy {
        schema_version: LEAN_FRESHNESS_SCHEMA_VERSION,
        device_kernels: false,
        infer_kernel_helpers: true,
        range_guard_i64_edges: true,
    };
    assert_ne!(lean, super::portable_mir_freshness_stamp("λ\n", &digests, &policy));
}

#[cfg(feature = "hir-fhir")]
#[test]
fn lean_stamp_differs_from_hir_stamp() {
    let digests = vec!["iface".to_owned()];
    let lean = portable_lean_freshness_stamp("locale = \"en\"\n", "λ\n", &digests);
    assert_ne!(lean, super::portable_hir_input::portable_hir_freshness_stamp("λ\n", &digests));
}

#[cfg(feature = "hir-fhir")]
#[test]
fn lean_freshness_matches_rejects_unresolvable_imports() {
    use super::portable_lean_input::portable_lean_freshness_matches;
    use super::{AnalyzeRequest, Config, ModuleImportContract, Session, analyze_source};

    let source = "main {}\n";
    let mut analysis = analyze_source(&Session::new(Config::default()), "t.fab", source, AnalyzeRequest::default())
        .expect("plain source analyzes");
    let path = analysis.interner.intern("norma:console");
    let name = analysis.interner.intern("out");
    analysis.hir.items.push(crate::hir::HirItem {
        id: crate::hir::HirId(9999),
        def_id: crate::hir::DefId(9999),
        annotations: Vec::new(),
        kind: crate::hir::HirItemKind::Import(crate::hir::HirImport {
            path,
            visibility: crate::syntax::Visibility::Public,
            items: vec![crate::hir::HirImportItem { def_id: crate::hir::DefId(9998), name, alias: None }],
            selective: false,
            target: None,
        }),
        span: crate::lexer::Span { start: 0, end: 0 },
    });
    let contract = ModuleImportContract::default();
    let empty_digest_stamp = portable_lean_freshness_stamp("", source, &[]);
    assert!(
        !portable_lean_freshness_matches(&empty_digest_stamp, "", source, &analysis.hir, &analysis.interner, &contract,),
        "unresolvable imports must not match a body-only stamp"
    );
}
