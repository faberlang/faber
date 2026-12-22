//! Built-in `via` policy words name a specialized clone by one English spelling,
//! whichever reader pack spelled the word, and distinct policies never collide.

use super::SpecializationSelector;
use crate::test_support::{analyze_source_for_target_la, analyze_source_with_config};
use radix_hir::HirItemKind;
use radix_target::Target;

const SOURCE: &str = r#"
functio ordered<via Dir>(lista<signatus> xs) → lista<signatus> {
    redde ordinata via Dir ex xs
}

functio round_up<via R>(fractus x) → signatus {
    redde x ↦ signatus via R ⊥ 0
}

functio pair<via R, via Dir>(fractus x) → lista<signatus> {
    redde ordered<via Dir>([round_up<via R>(x)])
}

functio relay<via R, via Dir>(fractus x) → lista<signatus> {
    redde pair<via R, via Dir>(x)
}

functio edge<via P>(signatus x) → signatus {
    redde x
}

incipit {
    sit lista<signatus> c ← ordered<via ascendens>([3, 1])
    sit lista<signatus> d ← ordered<via descendens>([3, 1])
    sit signatus e ← round_up<via ceil>(2.5)
    sit signatus f ← round_up<via trunc>(2.5)
    sit lista<signatus> g ← pair<via ceil, via descendens>(2.5)
    sit lista<signatus> h ← pair<via trunc, via ascendens>(2.5)
    sit lista<signatus> i ← relay<via ceil, via descendens>(2.5)
    sit signatus j ← edge<via clampa>(1)
    sit signatus k ← edge<via reflexa>(1)
    sit signatus l ← edge<via involuta>(1)
}
"#;

/// Latin source read with the workspace `la` pack.
fn latin_names() -> Vec<String> {
    let fixture = analyze_source_for_target_la(SOURCE, Target::MirClif);
    named(&fixture, &crate::test_support::latin_pack())
}

/// The same program read through the English pack (`sum`, `desc`, ...).
fn english_names() -> Vec<String> {
    let source = SOURCE
        .replace("functio", "fn")
        .replace("redde", "return")
        .replace("lista<signatus>", "list<signed>")
        .replace("signatus", "signed")
        .replace("fractus", "f64")
        .replace("incipit", "main")
        .replace("sit ", "let ")
        .replace("vacua", "empty")
        .replace("ordinata via Dir ex xs", "sort via Dir from xs")
        .replace("summa", "sum")
        .replace("maxima", "max")
        .replace("ascendens", "asc")
        .replace("descendens", "desc")
        .replace("clampa", "clamp")
        .replace("reflexa", "reflect")
        .replace("involuta", "wrap");
    let mut config = crate::PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let pack = config.locale_pack.clone();
    named(
        &analyze_source_with_config(&source, config),
        pack.as_ref().expect("en pack"),
    )
}

fn named(
    fixture: &crate::test_support::AnalyzedFixture,
    locale_pack: &crate::LocalePack,
) -> Vec<String> {
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.clone().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();
    crate::passes::numeric_specialize::materialize_checked(
        &mut hir,
        &mut lanes,
        &mut types,
        &mut interner,
        &fixture.resolver,
        Some(locale_pack),
        &[],
        &[],
        SpecializationSelector::NumericAll,
        true,
    )
    .expect("specialization succeeds");
    hir.items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(function) => Some(interner.resolve(function.name).to_owned()),
            _ => None,
        })
        .collect()
}

#[test]
fn builtin_policy_suffixes_use_one_english_name_in_every_reader_locale() {
    let latin = latin_names();
    let english = english_names();
    assert_eq!(
        latin, english,
        "la and en readers must name the same clones"
    );
    for expected in [
        "ordered__asc",
        "ordered__desc",
        "round_up__ceil",
        "round_up__trunc",
        "pair__trunc__asc",
        "relay__ceil__desc",
        "edge__clamp",
        "edge__reflect",
        "edge__wrap",
    ] {
        assert!(
            latin.iter().any(|name| name == expected),
            "expected {expected} in {latin:?}"
        );
    }
    // No Latin canonical key or type-policy spelling leaks into a generated name.
    for leaked in ["ascendens", "descendens", "clampa", "reflexa", "involuta"] {
        assert!(
            latin.iter().all(|name| !name.contains(leaked)),
            "{leaked} leaked into {latin:?}"
        );
    }
}

#[test]
fn distinct_policies_and_ordered_combinations_do_not_collide() {
    let names = latin_names();
    let unique: std::collections::BTreeSet<_> = names.iter().cloned().collect();
    assert_eq!(
        unique.len(),
        names.len(),
        "duplicate clone names: {names:?}"
    );
    // Two policies from different domains in one combination stay distinct per policy
    // and per slot; forwarding the same two through another template names that template.
    for distinct in ["pair__ceil__desc", "pair__trunc__asc", "relay__ceil__desc"] {
        assert_eq!(names.iter().filter(|name| *name == distinct).count(), 1);
    }
}
