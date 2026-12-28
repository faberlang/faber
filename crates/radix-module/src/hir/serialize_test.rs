//! Authored size arguments of a size-generic application survive nesting.

use super::record_named_size_args_in_form;
use radix_hir::{HirTypeForm, HirTypeFormArg, HirTypeFormHead};
use radix_types::{AppliedArg, DefId, IndexExpr, Type, TypeTable};

#[test]
fn alignment_does_not_consume_a_size_child_as_a_type_argument() {
    let mut types = TypeTable::new();
    let base = types.intern(Type::Struct(DefId(7)));
    let three = types.intern_index(IndexExpr::Literal(3));
    let four = types.intern_index(IndexExpr::Literal(4));
    let applied = types.intern(Type::Applied(base, vec![AppliedArg::Type(base), AppliedArg::Size(three)]));
    let mut form = HirTypeForm {
        ty: applied,
        head: HirTypeFormHead::Named { def_id: DefId(7), path: Vec::new() },
        args: vec![HirTypeFormArg::Size(four)],
        label: None,
    };

    record_named_size_args_in_form(&mut form, &types);

    assert_eq!(form.args, vec![HirTypeFormArg::Size(four)]);
}

#[test]
fn a_size_generic_application_under_a_union_gets_its_size_child() {
    let mut types = TypeTable::new();
    let base = types.intern(Type::Struct(DefId(7)));
    let three = types.intern_index(IndexExpr::Literal(3));
    let applied = types.intern(Type::Applied(base, vec![AppliedArg::Size(three)]));
    let optional = types.intern(Type::Option(applied));
    let mut form = HirTypeForm {
        ty: optional,
        head: HirTypeFormHead::Semantic(radix_syntax::TypeFormLevel::LONG),
        args: vec![HirTypeFormArg::Type(Box::new(HirTypeForm {
            ty: applied,
            head: HirTypeFormHead::Named { def_id: DefId(7), path: Vec::new() },
            args: Vec::new(),
            label: None,
        }))],
        label: None,
    };

    record_named_size_args_in_form(&mut form, &types);

    let [HirTypeFormArg::Type(child)] = form.args.as_slice() else {
        panic!("the optional keeps its one child: {:?}", form.args);
    };
    assert_eq!(child.args, vec![HirTypeFormArg::Size(three)]);
}

#[test]
fn wire_digest_from_artifact_matches_unit_digest_and_restores_fields() {
    use super::{
        from_analyzed_with_omitted_providers, own_module_wire_digest, own_module_wire_digest_from_artifact,
        provider_closure_wire_digest, provider_closure_wire_digest_from_wire,
    };
    use crate::driver::{AnalyzeRequest, CarriedProviderUnit, ProviderUnit, ProviderUnitView, Session, analyze_source};
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::{Arc, Mutex};

    let session = Session::new(crate::Config::default());
    let unit = analyze_source(
        &session,
        "main.fab",
        "fn f(signed x) → signed { return x + 1 }\n",
        AnalyzeRequest::default(),
    )
    .expect("analyze unit");
    let mut nested = ProviderUnitView::default();
    nested.insert("./broken", CarriedProviderUnit::Failed { message: "boom".to_owned() });
    let mut unit_with_providers = unit.clone();
    unit_with_providers.provider_units.insert(
        "./leaf",
        CarriedProviderUnit::Unit(Arc::new(Mutex::new(ProviderUnit {
            hir: unit.hir.clone(),
            types: unit.types.clone(),
            interner: unit.interner.clone(),
            resolver: unit.resolver.clone(),
            tensor_edge_policies: unit.tensor_edge_policies.clone(),
            radix_lanes: unit.radix_lanes.clone(),
            kernel_eligibility: unit.kernel_eligibility.clone(),
            shape_obligations: unit.shape_obligations.clone(),
            diagnostics: Vec::new(),
            nested,
            local_constant_facts: unit.local_constant_facts.clone(),
        }))),
    );
    unit_with_providers
        .provider_units
        .insert("./omitted", CarriedProviderUnit::Failed { message: "retain".to_owned() });

    let omitted = BTreeSet::new();
    let expected_own = own_module_wire_digest(&unit_with_providers, "", "main.fab").expect("own digest");
    let mut memo = BTreeMap::new();
    let expected_closure = provider_closure_wire_digest(&unit_with_providers.provider_units, Some(&omitted), &mut memo)
        .expect("closure digest");

    let mut artifact = from_analyzed_with_omitted_providers(&unit_with_providers, "abc123", "main.fab", &omitted);
    artifact.analysis_stamp = 42;
    let provider_keys_before: Vec<String> = artifact.provider_units.keys().cloned().collect();

    let actual_own = own_module_wire_digest_from_artifact(&mut artifact).expect("artifact own digest");
    let actual_closure =
        provider_closure_wire_digest_from_wire(&mut artifact.provider_units).expect("wire closure digest");

    assert_eq!(actual_own, expected_own);
    assert_eq!(actual_closure, expected_closure);
    assert_eq!(artifact.analysis_stamp, 42);
    assert_eq!(artifact.source_identity.content_hash, "abc123");
    assert_eq!(
        artifact.provider_units.keys().cloned().collect::<Vec<_>>(),
        provider_keys_before
    );
}

#[test]
fn partial_tuple_element_hole_snapshot_round_trips_and_rejects_illegal_sibling() {
    use super::from_analyzed;
    use crate::codegen::Target;
    use crate::driver::{Config, Session};
    use crate::hir::artifact::load_canonical_snapshot;
    use radix_hir::{HirTypeFormHead, HirTypeSlot};
    use radix_hir_fhir::{
        HirArtifactError, decode_canonical_bfab, decode_canonical_sexp, encode_canonical_bfab,
        encode_canonical_sexp_compact, validate_hir_artifact,
    };
    use std::path::PathBuf;

    let library_home = crate::import_resolve::in_tree_library_home().expect("<repo>/native exists in the tree");
    struct LibraryHomeGuard(Option<PathBuf>);
    impl Drop for LibraryHomeGuard {
        fn drop(&mut self) {
            let _ = crate::import_resolve::library_home_test_support::set_thread_library_home(self.0.take());
        }
    }
    let _guard = LibraryHomeGuard(crate::import_resolve::library_home_test_support::set_thread_library_home(Some(
        library_home,
    )));

    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/partial-hole-run/a-tuple-with-a-partial-element-hole-indexes-its-string/main.fab");
    let source = std::fs::read_to_string(&fixture_path).expect("read partial-hole fixture");
    let path_str = fixture_path.to_str().expect("utf8 fixture path");

    let session = Session::new(Config::default().with_target(Target::HirFaber));
    let (live, _) = crate::program::compile::analyze_prepared_program_with_contract(&session, path_str, &source, true)
        .expect("analyze partial-hole fixture");

    let artifact = from_analyzed(&live, "partial-hole-hash", path_str);
    validate_hir_artifact(&artifact).expect("partial tuple element hole artifact validates");

    let compact = encode_canonical_sexp_compact(&artifact).expect("encode canonical compact");
    let bfab = encode_canonical_bfab(&artifact).expect("encode canonical bfab");

    let compact_doc = decode_canonical_sexp(&compact).expect("decode canonical compact");
    let bfab_doc = decode_canonical_bfab(&bfab).expect("decode canonical bfab");

    let reloaded_compact = load_canonical_snapshot(compact_doc).expect("reload compact snapshot");
    let reloaded_bfab = load_canonical_snapshot(bfab_doc).expect("reload bfab snapshot");

    let find_tuple_hole = |unit: &crate::driver::AnalyzedModule| {
        unit.presentation
            .authored_types
            .iter()
            .filter(|authored| {
                matches!(authored.site.slot, HirTypeSlot::TupleTypeArgument(0))
                    && matches!(authored.form.head, HirTypeFormHead::Infer)
            })
            .map(|authored| unit.types.get(authored.form.ty).clone())
            .collect::<Vec<_>>()
    };

    let live_holes = find_tuple_hole(&live);
    assert_eq!(live_holes.len(), 1, "expected one TupleTypeArgument(0) Infer hole");
    assert_eq!(find_tuple_hole(&reloaded_compact), live_holes);
    assert_eq!(find_tuple_hole(&reloaded_bfab), live_holes);

    // Invalid sibling record: a UnionHole at TupleTypeArgument(0) must still fail closed.
    let mut invalid = artifact.clone();
    let entry = invalid
        .presentation
        .authored_types
        .iter_mut()
        .find(|authored| matches!(authored.site.slot, HirTypeSlot::TupleTypeArgument(0)))
        .expect("TupleTypeArgument(0) authored entry");
    entry.form.head = HirTypeFormHead::UnionHole;
    let err = validate_hir_artifact(&invalid).expect_err("UnionHole at TupleTypeArgument(0) must fail closed");
    assert!(
        matches!(err, HirArtifactError::InvalidPresentation { issue: "hole_in_illegal_slot", .. }),
        "unexpected validation error: {err:?}"
    );
}
