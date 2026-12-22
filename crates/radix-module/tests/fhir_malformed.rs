#![cfg(feature = "hir-fhir")]

//! Corrupt real analyzed units at the public loader boundary, before arena rebuild.

use radix_hir_fhir::{HirArtifact, HirArtifactError, ProviderCarriageEntryWire, ProviderUnitWire};
use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
use radix_module::hir::serialize::from_analyzed;
use serde_json::{Value, json};
use std::collections::BTreeMap;

fn artifact() -> HirArtifact {
    let pack =
        radix_module::locale::LocalePack::from_toml_path(&radix_module::locale::workspace_locale_pack_path("en"))
            .expect("English pack");
    let session = Session::new(Config::default().with_locale_pack(pack));
    let source = r#"
class Cell { mut signed value }
fn make<T, size N>(list<T> xs) → tensor<T, [N]> ⇥ string {
    return xs ↦ tensor<T, [N]>
}
fn total(tensor<signed, [4]> cells) → signed { return 0 }
fn extent(signed n) → signed { return n }
@ kernel
@ public
fn guarded<size N>(tensor<f32, [N]> values) → void {}
main {
    let list<signed> data ← [5, 6, 7, 8]
    let tensor<signed, [4]> row ← make<signed, size 4>(data)
    print total(row)
    let signed guard_n ← 4
    let tensor<f32, [size guard_n]> guard_values ← tf32[size guard_n] {}
    guarded(guard_values)
    let signed n ← extent(4)
    let tensor<signed, [size n]> dynamic ← data ↦ tensor<signed, [size n]>
    let signed wide ← 300
    let u8 narrow ← wide
    print narrow
}
"#;
    let unit =
        analyze_source(&session, "corrupt.fab", source, AnalyzeRequest::default()).expect("valid analyzed fixture");
    let artifact = from_analyzed(&unit, "corrupt-test", "corrupt.fab");
    let text = radix_hir_fhir::encode_sexp(&artifact).unwrap();
    radix_module::hir::artifact::load_package_unit_sexp(&text).expect("unmodified unit must load");
    artifact
}

fn refuse_text(artifact: &HirArtifact) -> HirArtifactError {
    let text = radix_hir_fhir::encode_sexp(artifact).expect("encode corrupt unit");
    radix_module::hir::artifact::load_package_unit_sexp(&text)
        .err()
        .expect("corruption must be refused")
}

// Remove the symbol from the serialized interner while retaining its HIR use.
// Text symbols are spelled by value, so the reader will intern the missing name
// outside the declared snapshot and the integrity walk must reject the reference.
fn refuse_missing_symbol(artifact: &HirArtifact, missing: &str) -> HirArtifactError {
    use radix_sexp::sexp::Sexp;
    fn remove(value: &mut Sexp, missing: &str) -> usize {
        let Sexp::List(items) = value else { return 0 };
        let mut removed = 0;
        if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "interner") {
            let before = items.len();
            items.retain(|item| !matches!(item, Sexp::Str(text) if text == missing));
            removed += before - items.len();
        }
        removed
            + items
                .iter_mut()
                .map(|item| remove(item, missing))
                .sum::<usize>()
    }
    let text = radix_hir_fhir::encode_sexp(artifact).unwrap();
    let mut document = radix_hir_fhir::sexp::parse_text(&text).unwrap();
    assert_eq!(remove(&mut document, missing), 1);
    radix_module::hir::artifact::load_package_unit_sexp(&document.to_string_pretty())
        .err()
        .expect("missing symbol must be refused")
}

fn patch_first(value: &mut Value, key: &str, replacement: &Value) -> bool {
    match value {
        Value::Object(map) => {
            if let Some(field) = map.get_mut(key) {
                *field = replacement.clone();
                return true;
            }
            map.values_mut()
                .any(|child| patch_first(child, key, replacement))
        }
        Value::Array(items) => items
            .iter_mut()
            .any(|child| patch_first(child, key, replacement)),
        _ => false,
    }
}

fn mutate(artifact: &HirArtifact, f: impl FnOnce(&mut Value)) -> HirArtifact {
    let mut value = serde_json::to_value(artifact).unwrap();
    f(&mut value);
    serde_json::from_value(value).unwrap()
}

#[test]
fn self_referential_applied_and_two_entry_cycle_are_refused() {
    let original = artifact();
    let value = serde_json::to_value(&original).unwrap();
    let types = value["types"]["types"].as_array().unwrap();
    let index = types
        .iter()
        .position(|ty| ty.get("Struct").is_some())
        .expect("nominal type");
    let corrupt = mutate(&original, |value| {
        value["types"]["types"][index] = json!({"Applied": [index, []]});
    });
    assert!(matches!(
        refuse_text(&corrupt),
        HirArtifactError::MalformedSnapshot { kind: "types", .. }
    ));
    let corrupt = mutate(&original, |value| {
        let types = value["types"]["types"].as_array_mut().unwrap();
        let next = types.len();
        types[index] = json!({"Applied": [next, []]});
        types.push(json!({"Applied": [index, []]}));
    });
    assert!(matches!(
        refuse_text(&corrupt),
        HirArtifactError::MalformedSnapshot { kind: "types", .. }
    ));
}

#[test]
fn undeclared_conversion_route_and_store_symbol_are_refused() {
    let original = artifact();
    let corrupt = mutate(&original, |value| {
        assert!(patch_first(
            &mut value["hir"],
            "route",
            &json!({"Function": {"def_id": 123456789, "failable": false}})
        ));
    });
    assert!(matches!(
        refuse_text(&corrupt),
        HirArtifactError::DanglingIndex { kind: "DefId", .. }
    ));
    let missing = "__missing_store_symbol__";
    let mut corrupt = original.clone();
    let index = corrupt.interner.len();
    corrupt.interner.push(missing.into());
    let corrupt = mutate(&corrupt, |value| {
        assert!(patch_first(&mut value["hir"], "slot", &json!(index)));
    });
    assert!(matches!(
        refuse_missing_symbol(&corrupt, missing),
        HirArtifactError::DanglingIndex { kind: "Symbol", .. }
    ));
}

#[test]
fn duplicate_shape_call_cannot_erase_guard_relations() {
    let original = artifact();
    assert!(
        original
            .shape_obligations
            .calls
            .iter()
            .any(|row| !row.relations.is_empty()),
        "fixture needs retained guards"
    );
    let corrupt = mutate(&original, |value| {
        let calls = value["shape_obligations"]["calls"].as_array_mut().unwrap();
        let mut duplicate = calls
            .iter()
            .find(|row| !row["relations"].as_array().unwrap().is_empty())
            .unwrap()
            .clone();
        duplicate["relations"] = json!([]);
        calls.push(duplicate);
    });
    assert!(matches!(
        refuse_text(&corrupt),
        HirArtifactError::MalformedSnapshot { kind: "shape obligations", .. }
    ));
}

#[test]
fn duplicate_interner_row_and_symbol_referring_to_it_are_refused() {
    use radix_sexp::sexp::Sexp;
    let mut original = artifact();
    original.hir.entry_args_name = Some(radix_lexer::Symbol(0));
    let text = radix_hir_fhir::encode_sexp(&original).unwrap();
    let mut document = radix_hir_fhir::sexp::parse_text(&text).unwrap();
    let Sexp::List(ref mut sections) = document else {
        panic!("artifact list")
    };
    let interner = sections
        .iter_mut()
        .find_map(|section| match section {
            Sexp::List(items) if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "interner") => Some(items),
            _ => None,
        })
        .expect("interner section");
    interner.push(interner[1].clone());
    assert!(matches!(
        radix_module::hir::artifact::load_package_unit_sexp(&document.to_string_pretty()),
        Err(HirArtifactError::MalformedSnapshot { kind: "interner", .. })
    ));
}

fn provider(artifact: &HirArtifact) -> ProviderUnitWire {
    ProviderUnitWire {
        hir: artifact.hir.clone(),
        types: artifact.types.clone(),
        authored_wide_int: artifact.authored_wide_int,
        resolved_generic_calls: artifact.resolved_generic_calls.clone(),
        conversion_policy_verdicts: artifact.conversion_policy_verdicts.clone(),
        interner: artifact.interner.clone(),
        resolver: artifact.resolver.clone(),
        conversation_constructor: artifact.conversation_constructor,
        tensor_edge_policies: artifact.tensor_edge_policies.clone(),
        shape_obligations: artifact.shape_obligations.clone(),
        radix_lanes: artifact.radix_lanes.clone(),
        kernel_eligibility: artifact.kernel_eligibility.clone(),
        nested: BTreeMap::new(),
        local_constant_facts: Vec::new(),
    }
}

#[test]
fn nested_provider_symbols_and_interners_are_validated() {
    let mut artifact = artifact();
    let good = provider(&artifact);
    artifact
        .provider_units
        .insert("outer".into(), ProviderCarriageEntryWire::Unit(Box::new(good.clone())));
    let text = radix_hir_fhir::encode_sexp(&artifact).unwrap();
    radix_module::hir::artifact::load_package_unit_sexp(&text).expect("valid provider");
    for duplicate in [false, true] {
        let mut bad = good.clone();
        if duplicate {
            bad.interner.push(bad.interner[0].clone());
        } else {
            let symbol = radix_lexer::Symbol(bad.interner.len() as u32);
            bad.interner.push("__missing_provider_symbol__".into());
            bad.hir.entry_args_name = Some(symbol);
        }
        let mut outer = good.clone();
        outer
            .nested
            .insert("inner".into(), ProviderCarriageEntryWire::Unit(Box::new(bad)));
        artifact
            .provider_units
            .insert("outer".into(), ProviderCarriageEntryWire::Unit(Box::new(outer)));
        if duplicate {
            assert!(matches!(
                refuse_text(&artifact),
                HirArtifactError::MalformedSnapshot { kind: "interner", .. }
            ));
        } else {
            assert!(matches!(
                refuse_missing_symbol(&artifact, "__missing_provider_symbol__"),
                HirArtifactError::DanglingIndex { kind: "Symbol", .. }
            ));
        }
    }
}

#[test]
fn trailing_text_is_refused() {
    let mut text = radix_hir_fhir::encode_sexp(&artifact()).unwrap();
    text.push_str(" (extra)");
    assert!(matches!(
        radix_module::hir::artifact::load_package_unit_sexp(&text),
        Err(HirArtifactError::MalformedSnapshot { .. })
    ));
}
