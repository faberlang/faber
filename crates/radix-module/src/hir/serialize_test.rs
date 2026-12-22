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
