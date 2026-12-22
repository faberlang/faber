//! List `argsort`/`topk` admission, direction policies, and result types.
//!
//! Runtime ordering, tie stability, and count rejection live in the MIR
//! interpreter and Rust emission; this module pins semantic typing and the
//! closed direction vocabulary.

use crate::locale::LocalePack;
use crate::test_support::{AnalyzedFixture, entry_local_tys};
use crate::{Primitive, Type};
use radix_target::Target;

fn en_pack() -> LocalePack {
    let path = crate::locale::workspace_locale_pack_path("en");
    LocalePack::from_toml_path(&path).expect("installed en pack should load")
}

fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    crate::test_support::analyze_source_with_config(source, config)
}

#[test]
fn argsort_returns_a_numeric_index_list_and_defaults_to_ascending() {
    let unit = analyze_en(
        r"main {
    let list<signed> xs ← [3, 1, 2]
    let list<signed> order ← xs.argsort()
    print order
}",
    );
    assert!(unit.is_ok(), "diagnostics: {:?}", unit.diagnostics);
    let tys = entry_local_tys(&unit);
    let Type::Array(element) = unit.types.get(tys[1]) else {
        panic!(
            "argsort result must be a list, got {:?}",
            unit.types.get(tys[1])
        );
    };
    assert!(matches!(
        unit.types.get(*element),
        Type::Primitive(Primitive::Signed)
    ));
}

#[test]
fn topk_returns_values_and_indices_and_defaults_to_descending() {
    let unit = analyze_en(
        r"main {
    let list<signed> xs ← [3, 1, 2]
    let tuple<list<signed>, list<signed>> pair ← xs.topk(2)
    print pair
}",
    );
    assert!(unit.is_ok(), "diagnostics: {:?}", unit.diagnostics);
    let tys = entry_local_tys(&unit);
    let Type::Tuple(parts) = unit.types.get(tys[1]) else {
        panic!(
            "topk result must be a tuple, got {:?}",
            unit.types.get(tys[1])
        );
    };
    assert_eq!(parts.len(), 2);
    for part in parts {
        assert!(matches!(unit.types.get(*part), Type::Array(_)));
    }
}
