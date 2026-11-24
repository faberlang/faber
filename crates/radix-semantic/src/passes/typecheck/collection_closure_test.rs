//! F1-SET-FILTER: set predicate closure typecheck pins.
//!
//! `copia<T>.filtrata(pred)` / en `set<T>.filter(pred)` mirrors the live
//! list predicate path: one-argument predicate over the element type,
//! result is `set<T>` (set uniqueness preserved — the result stays a copia,
//! never a list). No new admission machinery: these rows ride the existing
//! `Predicate` param kind and `SetInner` return kind.

use crate::locale::LocalePack;
use radix_target::Target;

fn en_pack() -> LocalePack {
    let path = crate::locale::workspace_locale_pack_path("en");
    LocalePack::from_toml_path(&path).expect("installed en pack should load")
}

#[test]
fn set_filter_named_predicate_returns_set_of_element() {
    crate::test_support::assert_accepts_la(
        r"functio keep(numerus n) → bivalens {
    redde n ≻ 2
}

functio large(copia<numerus> s) → copia<numerus> {
    redde s.filtrata(keep)
}",
    );
}

#[test]
fn set_filter_inline_predicate_closure_typechecks() {
    crate::test_support::assert_accepts_la(
        r"functio large(copia<numerus> s) → copia<numerus> {
    redde s.filtrata(_ n ∴ n ≻ 2)
}",
    );
}

#[test]
fn set_filter_result_is_a_set_not_a_list() {
    let unit = crate::test_support::analyze_ok_la(
        r"functio large(copia<numerus> s) → copia<numerus> {
    redde s.filtrata(_ n ∴ n ≻ 2)
}",
    );
    let hir = unit.hir.as_ref().expect("HIR");
    let item = hir.items.first().expect("function item");
    let radix_hir::HirItemKind::Function(function) = &item.kind else {
        panic!("expected function item, got {:?}", item.kind);
    };
    let Some(ret) = function.ret_ty else {
        panic!("return type must be inferred");
    };
    assert!(
        matches!(
            unit.types.get(ret),
            crate::Type::Set(element)
                if unit.types.equals(*element, unit.types.primitive(crate::Primitive::Numerus))
        ),
        "filtrata on a copia receiver must return set<T>"
    );
}

#[test]
fn english_set_filter_surface_resolves_to_latin_filter_method() {
    let source = r"fn keep(int n) → bool {
    return n ≻ 2
}

fn large(set<int> s) → set<int> {
    return s.filter(keep)
}";
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn en_set_filter_result_is_not_a_list() {
    let source = r"fn keep(int n) → bool {
    return n ≻ 2
}

fn bad(set<int> s) → list<int> {
    return s.filter(keep)
}";
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(
        !result.is_ok(),
        "set filter result must be a set, not a list"
    );
}

// ── F2-SET-MAP: set image closure (set<U> result) ───────────────────────
//
// `copia<T>.mappata(f)` / en `set<T>.map(f)` mirrors the list mapper path:
// one-argument mapper over the element type, result is `set<U>` where `U` is
// the mapper return type. The existing set-element admissibility relation
// (`TypeTable::set`, total over element types — the same relation every other
// set-construction site rides) accepts `U`; no new admission machinery.

#[test]
fn set_map_named_mapper_returns_set_of_mapped_element() {
    crate::test_support::assert_accepts_la(
        r#"functio label(numerus n) → textus {
    redde "§"(n)
}

functio labels(copia<numerus> s) → copia<textus> {
    redde s.mappata(label)
}"#,
    );
}

#[test]
fn set_map_inline_mapper_closure_typechecks() {
    crate::test_support::assert_accepts_la(
        r"functio doubled(copia<numerus> s) → copia<numerus> {
    redde s.mappata(numerus n ∴ n * 2)
}",
    );
}

#[test]
fn set_map_result_is_a_set_of_mapped_type() {
    let unit = crate::test_support::analyze_ok_la(
        r"functio doubled(copia<numerus> s) → copia<numerus> {
    redde s.mappata(numerus n ∴ n * 2)
}",
    );
    let hir = unit.hir.as_ref().expect("HIR");
    let item = hir.items.first().expect("function item");
    let radix_hir::HirItemKind::Function(function) = &item.kind else {
        panic!("expected function item, got {:?}", item.kind);
    };
    let Some(ret) = function.ret_ty else {
        panic!("return type must be inferred");
    };
    assert!(
        matches!(
            unit.types.get(ret),
            crate::Type::Set(element)
                if unit.types.equals(*element, unit.types.primitive(crate::Primitive::Numerus))
        ),
        "mappata on a copia receiver must return set<U>"
    );
}

#[test]
fn english_set_map_surface_resolves_to_latin_map_method() {
    let source = r#"fn label(int n) → string {
    return "§"(n)
}

fn labels(set<int> s) → set<string> {
    return s.map(label)
}"#;
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn en_set_map_result_is_not_a_list() {
    let source = r#"fn label(int n) → string {
    return "§"(n)
}

fn bad(set<int> s) → list<string> {
    return s.map(label)
}"#;
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(!result.is_ok(), "set map result must be a set, not a list");
}
