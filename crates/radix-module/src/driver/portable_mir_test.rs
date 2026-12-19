//! The `+++ sexp mir` freshness stamp: body, imported-interface digests and lowering policy.

use super::portable_mir_input::{PortableMirLoweringPolicy, portable_mir_freshness_stamp};

fn policy() -> PortableMirLoweringPolicy {
    PortableMirLoweringPolicy {
        schema_version: 2,
        device_kernels: false,
        infer_kernel_helpers: true,
        range_guard_i64_edges: true,
    }
}

#[test]
fn mir_stamp_is_stable_for_the_same_inputs() {
    let a = vec!["a".to_owned(), "b".to_owned()];
    let b = vec!["b".to_owned(), "a".to_owned()];
    assert_eq!(
        portable_mir_freshness_stamp("corpus mihi salutem\n", &a, &policy()),
        portable_mir_freshness_stamp("corpus mihi salutem\n", &b, &policy()),
        "digest order must not matter"
    );
}

#[test]
fn mir_stamp_changes_with_every_freshness_input() {
    let base = portable_mir_freshness_stamp("corpus\n", &["a".to_owned()], &policy());
    let body = portable_mir_freshness_stamp("corpus \n", &["a".to_owned()], &policy());
    let digests = portable_mir_freshness_stamp("corpus\n", &["b".to_owned()], &policy());
    let mut other = policy();
    other.device_kernels = true;
    let kernels = portable_mir_freshness_stamp("corpus\n", &["a".to_owned()], &other);
    let mut other = policy();
    other.infer_kernel_helpers = false;
    let inferred = portable_mir_freshness_stamp("corpus\n", &["a".to_owned()], &other);
    let mut other = policy();
    other.range_guard_i64_edges = false;
    let guard = portable_mir_freshness_stamp("corpus\n", &["a".to_owned()], &other);
    let mut other = policy();
    other.schema_version = 4;
    let schema = portable_mir_freshness_stamp("corpus\n", &["a".to_owned()], &other);
    for (name, stamp) in [
        ("body", body),
        ("digests", digests),
        ("device kernels", kernels),
        ("helper inference", inferred),
        ("edge guard", guard),
        ("schema", schema),
    ] {
        assert_ne!(base, stamp, "stamp must change with {name}");
    }
}

#[test]
fn mir_stamp_differs_from_the_hir_stamp_and_frames_digests() {
    let a = vec!["ab".to_owned(), "c".to_owned()];
    let b = vec!["a".to_owned(), "bc".to_owned()];
    let mir = portable_mir_freshness_stamp("λ\n", &a, &policy());
    assert_ne!(mir, portable_mir_freshness_stamp("λ\n", &b, &policy()));
    assert_ne!(mir, super::portable_hir_input::portable_hir_freshness_stamp("λ\n", &a));
}

#[cfg(feature = "hir-fhir")]
#[test]
fn mir_freshness_matches_rejects_unresolvable_imports() {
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
    let contract = ModuleImportContract {
        namespace_exports: std::collections::BTreeMap::new(),
        file_interfaces: std::collections::BTreeMap::new(),
        namespace_seams: std::collections::BTreeMap::new(),
        namespace_declarations: std::collections::BTreeMap::new(),
        default_import_names: std::collections::BTreeMap::new(),
        self_test_import: None,
        is_test_section: false,
    };
    let empty_digest_stamp = portable_mir_freshness_stamp(source, &[], &policy());
    assert!(
        !super::portable_mir_freshness_matches(
            &empty_digest_stamp,
            source,
            &analysis.hir,
            &analysis.interner,
            &contract,
            &policy(),
        ),
        "unresolvable imports cannot prove freshness"
    );
}

#[cfg(feature = "hir-fhir")]
#[test]
fn mir_freshness_matches_accepts_matching_stamp_with_no_imports() {
    use super::{AnalyzeRequest, Config, ModuleImportContract, Session, analyze_source};
    let source = "main {}\n";
    let analysis = analyze_source(&Session::new(Config::default()), "t.fab", source, AnalyzeRequest::default())
        .expect("plain source analyzes");
    let contract = ModuleImportContract {
        namespace_exports: std::collections::BTreeMap::new(),
        file_interfaces: std::collections::BTreeMap::new(),
        namespace_seams: std::collections::BTreeMap::new(),
        namespace_declarations: std::collections::BTreeMap::new(),
        default_import_names: std::collections::BTreeMap::new(),
        self_test_import: None,
        is_test_section: false,
    };
    let stamp = portable_mir_freshness_stamp(source, &[], &policy());
    assert!(
        super::portable_mir_freshness_matches(&stamp, source, &analysis.hir, &analysis.interner, &contract, &policy(),),
        "a matching stamp with no imports proves freshness"
    );
    assert!(
        !super::portable_mir_freshness_matches(
            "deadbeef",
            source,
            &analysis.hir,
            &analysis.interner,
            &contract,
            &policy(),
        ),
        "a wrong stamp must not match"
    );
}
