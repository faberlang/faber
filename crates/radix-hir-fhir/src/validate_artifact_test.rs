//! Parity tests comparing direct [`crate::validate_hir_artifact`] against
//! the full S-expression round trip [`crate::encode_sexp`] + [`crate::decode_sexp`].

use crate::artifact::{ProviderCarriageEntryWire, ProviderUnitWire};
use crate::error::HirArtifactError;
use crate::test_support::text_stub_artifact;
use crate::{SCHEMA_VERSION, decode_sexp, encode_sexp, validate_hir_artifact, wire_shape_hash};
use radix_hir::{HirBlock, HirExpression, HirExpressionKind, HirId, HirItemKind};
use radix_lexer::{KeywordId, Span};
use radix_types::{DefId, IndexExpr, IndexVar, TypeTable, TypeTableSnapshot, USER_DEF_ID_BASE};
use std::collections::BTreeMap;

fn provider_unit(types: TypeTableSnapshot) -> ProviderCarriageEntryWire {
    let base = text_stub_artifact();
    ProviderCarriageEntryWire::Unit(Box::new(ProviderUnitWire {
        hir: base.hir,
        types,
        authored_wide_int: base.authored_wide_int,
        resolved_generic_calls: base.resolved_generic_calls,
        conversion_policy_verdicts: base.conversion_policy_verdicts,
        interner: base.interner,
        resolver: base.resolver,
        conversation_constructor: base.conversation_constructor,
        tensor_edge_policies: base.tensor_edge_policies,
        shape_obligations: base.shape_obligations,
        radix_lanes: base.radix_lanes,
        kernel_eligibility: base.kernel_eligibility,
        nested: BTreeMap::new(),
        local_constant_facts: base.local_constant_facts,
    }))
}

fn assert_matching_err(artifact: &crate::HirArtifact) -> HirArtifactError {
    let direct = validate_hir_artifact(artifact).expect_err("direct validation must reject");
    let encoded = encode_sexp(artifact).expect("artifact encodes to sexp");
    let round_trip = decode_sexp(&encoded).expect_err("decode_sexp must reject");
    assert_eq!(format!("{direct:?}"), format!("{round_trip:?}"));
    direct
}

#[test]
fn valid_artifact_passes_with_and_without_nested_providers() {
    let mut artifact = text_stub_artifact();
    let inner = provider_unit(TypeTable::new().snapshot());
    let mut outer = provider_unit(TypeTable::new().snapshot());
    if let ProviderCarriageEntryWire::Unit(unit) = &mut outer {
        unit.nested.insert("inner".to_owned(), inner);
    }
    artifact.provider_units.insert("outer".to_owned(), outer);
    validate_hir_artifact(&artifact).expect("direct validation accepts valid artifact");
    let encoded = encode_sexp(&artifact).expect("encodes");
    decode_sexp(&encoded).expect("decode_sexp accepts valid artifact");
}

#[test]
fn rejects_schema_and_wire_shape_mismatch_identically() {
    let mut bad_schema = text_stub_artifact();
    bad_schema.schema_version = SCHEMA_VERSION + 1;
    assert!(matches!(
        assert_matching_err(&bad_schema),
        HirArtifactError::UnsupportedSchemaVersion { found, expected }
            if found == SCHEMA_VERSION + 1 && expected == SCHEMA_VERSION
    ));

    let mut bad_shape = text_stub_artifact();
    bad_shape.shape_hash = wire_shape_hash().wrapping_add(1);
    assert!(matches!(
        assert_matching_err(&bad_shape),
        HirArtifactError::UnsupportedWireShape { .. }
    ));
}

#[test]
fn rejects_dangling_def_id_in_root_and_nested_provider() {
    let mut root_bad = text_stub_artifact();
    let dangling = DefId(USER_DEF_ID_BASE + 999);
    let expr = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(dangling),
        ty: None,
        span: Span::default(),
    };
    if let HirItemKind::Function(func) = &mut root_bad.hir.items[0].kind {
        func.body = Some(HirBlock::simple(
            Vec::new(),
            Some(Box::new(expr.clone())),
            Span::default(),
        ));
    }
    assert!(matches!(
        assert_matching_err(&root_bad),
        HirArtifactError::DanglingIndex { kind: "DefId", index, .. } if index == dangling.0
    ));

    let mut nested_bad = text_stub_artifact();
    let mut inner = provider_unit(TypeTable::new().snapshot());
    if let ProviderCarriageEntryWire::Unit(unit) = &mut inner {
        unit.hir.entry = Some(HirBlock::simple(
            Vec::new(),
            Some(Box::new(expr)),
            Span::default(),
        ));
    }
    nested_bad.provider_units.insert("prov".to_owned(), inner);
    assert!(matches!(
        assert_matching_err(&nested_bad),
        HirArtifactError::DanglingIndex { kind: "DefId", index, .. } if index == dangling.0
    ));
}

#[test]
fn rejects_stale_next_index_var_in_root_and_nested_provider() {
    let base = TypeTable::new().snapshot();
    let mut indices = base.indices().to_vec();
    indices.push(IndexExpr::Infer(IndexVar(base.next_index_var())));
    let bad_snapshot = TypeTableSnapshot::from_parts(
        base.types().to_vec(),
        indices,
        base.unspecified_shape(),
        base.next_index_var(),
        base.authored_bits(),
        base.authored_page_width(),
    );

    let mut root_bad = text_stub_artifact();
    root_bad.types = bad_snapshot.clone();
    assert!(matches!(
        assert_matching_err(&root_bad),
        HirArtifactError::MalformedSnapshot { kind: "sexp", ref detail }
            if detail == "next index variable is not fresh"
    ));

    let mut nested_bad = text_stub_artifact();
    nested_bad
        .provider_units
        .insert("prov".to_owned(), provider_unit(bad_snapshot));
    assert!(matches!(
        assert_matching_err(&nested_bad),
        HirArtifactError::MalformedSnapshot { kind: "sexp", ref detail }
            if detail == "next index variable is not fresh"
    ));
}

#[test]
fn rejects_duplicate_policy_sites_and_words() {
    let base = TypeTable::new().snapshot();
    let dup_site = base
        .clone()
        .with_forwarded_builtin_policy_words(vec![(1, Vec::new()), (1, Vec::new())]);
    let mut artifact = text_stub_artifact();
    artifact.types = dup_site;
    assert!(matches!(
        assert_matching_err(&artifact),
        HirArtifactError::MalformedSnapshot { kind: "sexp", ref detail }
            if detail == "duplicate policy site"
    ));

    let dup_word = base.clone().with_forwarded_builtin_policy_words(vec![(
        1,
        vec![
            ("alpha".to_owned(), KeywordId::Ad),
            ("alpha".to_owned(), KeywordId::Ad),
        ],
    )]);
    let mut nested_bad = text_stub_artifact();
    nested_bad
        .provider_units
        .insert("prov".to_owned(), provider_unit(dup_word));
    assert!(matches!(
        assert_matching_err(&nested_bad),
        HirArtifactError::MalformedSnapshot { kind: "sexp", ref detail }
            if detail == "duplicate policy word"
    ));
}

#[test]
fn rejects_missing_primitive_in_type_table_snapshot() {
    let base = TypeTable::new().snapshot();
    let empty_types = TypeTableSnapshot::from_parts(
        Vec::new(),
        base.indices().to_vec(),
        None,
        base.next_index_var(),
        base.authored_bits(),
        base.authored_page_width(),
    );
    let mut artifact = text_stub_artifact();
    artifact.types = empty_types;
    assert!(matches!(
        assert_matching_err(&artifact),
        HirArtifactError::MalformedSnapshot { kind: "sexp", ref detail }
            if detail.contains("missing primitive type")
    ));
}
