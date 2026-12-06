use super::*;
use crate::test_support::stub_artifact;

#[test]
fn loaded_provider_arenas_and_failures_survive_both_codecs() {
    let mut artifact = stub_artifact();
    let id = radix_types::DefId(radix_types::USER_DEF_ID_BASE + 1);
    artifact.hir.items[0].def_id = id;
    artifact.kernel_eligibility.functions[0].0 = id;
    let mut nested = BTreeMap::new();
    nested.insert(
        "missing".to_owned(),
        ProviderCarriageEntryWire::Failed {
            message: "unavailable".to_owned(),
        },
    );
    let mut provider_types = radix_types::TypeTable::new();
    let width = radix_types::NumericWidth::SignedBits(128);
    provider_types.inferred_int(width);
    let provider = ProviderUnitWire {
        hir: artifact.hir.clone(),
        types: provider_types.snapshot(),
        authored_wide_int: Some(crate::AuthoredWideIntWire { first: None }),
        resolved_generic_calls: artifact.resolved_generic_calls.clone(),
        interner: artifact.interner.clone(),
        resolver: artifact.resolver.clone(),
        tensor_edge_policies: artifact.tensor_edge_policies.clone(),
        shape_obligations: artifact.shape_obligations.clone(),
        nested,
    };
    artifact.provider_units.insert(
        "provider".to_owned(),
        ProviderCarriageEntryWire::Unit(Box::new(provider)),
    );
    let bytes = crate::encode(&artifact).expect("encode");
    let text = crate::encode_sexp(&artifact).expect("encode sexp");
    for loaded in [
        load(&bytes).expect("load bytes"),
        load_sexp(&text).expect("load text"),
        load_sexp(&format!("+++ sexp hir\r\n{text}")).expect("load section"),
    ] {
        let LoadedProviderEntry::Unit(provider) = &loaded.provider_units["provider"] else {
            panic!("provider")
        };
        assert_eq!(provider.interner.resolve(radix_lexer::Symbol(0)), "main");
        assert_eq!(provider.types.snapshot(), provider_types.snapshot());
        assert_eq!(provider.types.first_wide_int(), Some(width));
        assert_eq!(provider.types.first_authored_wide_int(), None);
        assert!(
            matches!(&provider.nested["missing"], LoadedProviderEntry::Failed { message } if message == "unavailable")
        );
    }
}

#[test]
fn loaded_rejects_duplicate_provider_symbols() {
    let mut artifact = stub_artifact();
    let provider = ProviderUnitWire {
        hir: artifact.hir.clone(),
        types: artifact.types.clone(),
        authored_wide_int: artifact.authored_wide_int,
        resolved_generic_calls: vec![],
        interner: vec!["same".into(), "same".into()],
        resolver: artifact.resolver.clone(),
        tensor_edge_policies: artifact.tensor_edge_policies.clone(),
        shape_obligations: artifact.shape_obligations.clone(),
        nested: BTreeMap::new(),
    };
    artifact.provider_units.insert(
        "provider".into(),
        ProviderCarriageEntryWire::Unit(Box::new(provider)),
    );
    let bytes = crate::encode(&artifact).unwrap();
    assert!(load(&bytes).is_err());
}

#[test]
fn loaded_section_rejects_trailing_documents_and_wrong_headers() {
    let mut artifact = stub_artifact();
    let id = radix_types::DefId(radix_types::USER_DEF_ID_BASE + 1);
    artifact.hir.items[0].def_id = id;
    artifact.kernel_eligibility.functions[0].0 = id;
    let text = crate::encode_sexp(&artifact).expect("encode");
    assert!(load_sexp(&format!("+++ sexp hir\n{text}\n+++ sexp mir\n(mir)")).is_err());
    assert!(load_sexp(&format!("+++ sexp mir\n{text}")).is_err());
}
