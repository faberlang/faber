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
fn set_filter_result_is_a_set_not_a_list() {
    let unit = crate::test_support::analyze_ok_la(
        r"functio large(copia<numerus> s) → copia<numerus> {
    redde s.filtrata(functio (_ n) ∴ n ≻ 2)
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
                if unit.types.equals(*element, unit.types.primitive(crate::Primitive::Int))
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
fn set_map_result_is_a_set_of_mapped_type() {
    let unit = crate::test_support::analyze_ok_la(
        r"functio doubled(copia<numerus> s) → copia<numerus> {
    redde s.mappata(functio (numerus n) ∴ n * 2)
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
                if unit.types.equals(*element, unit.types.primitive(crate::Primitive::Int))
        ),
        "mappata on a copia receiver must return set<U>"
    );
}

#[test]
fn mapped_collection_context_checks_inline_and_named_callbacks() {
    let source = r"functio doubled(lista<numerus> s) → lista<numerus> {
    redde s.mappata(functio (numerus n) ∴ n * 2)
}

functio scaled(copia<numerus> s, numerus factor) → copia<numerus> {
    redde s.mappata(functio (numerus n) captura ∴ n * factor)
}

functio increment(numerus n) → numerus {
    redde n + 1
}

functio incremented(copia<numerus> s) → copia<numerus> {
    redde s.mappata(increment)
}";
    let result = crate::test_support::analyze_source_la(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn mapped_collection_context_rejects_incompatible_callback_result() {
    let source = r"functio bad(copia<numerus> s) → copia<bivalens> {
    redde s.mappata(functio (numerus n) ∴ n * 2)
}";
    let result = crate::test_support::analyze_source_la(source);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ExpressionTypeMismatch)),
        "numeric callback must not produce a set of booleans: {:?}",
        result.diagnostics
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

#[test]
fn reducer_explicit_accumulator_keeps_checked_return_store() {
    for source in [
        "fn fold(list<int> xs) → int { return xs.reduce(fn (int acc, int x) ∴ acc + x, 0) }",
        "fn scan(list<int> xs) → list<int> { return xs.cumulate(fn (int acc, int x) ∴ acc + x, 0) }",
    ] {
        let mut config = crate::PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(en_pack());
        let result = crate::test_support::analyze_source_with_config(source, config);
        assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
        struct Stores(usize);
        impl radix_hir::visit::HirVisitor for Stores {
            fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
                if matches!(&expr.kind, radix_hir::HirExpressionKind::Conversion {
                    implicit: Some(site), ..
                } if site.kind == radix_hir::HirStoreKind::Return)
                {
                    self.0 += 1;
                }
                radix_hir::visit::walk_expr(self, expr);
            }
        }
        let mut stores = Stores(0);
        radix_hir::visit::walk_program(&mut stores, result.hir.as_ref().unwrap());
        assert_eq!(stores.0, 1, "closure result needs a checked return store");
    }
}

#[test]
fn reducer_rejects_incompatible_seed_and_element() {
    for (source, expected) in [
        (
            "fn bad(list<int> xs) → int { return xs.reduce(fn (int acc, int x) ∴ acc + x, false) }",
            radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
        ),
        (
            "fn bad(list<int> xs) → int { return xs.reduce(fn (int acc, bool x) ∴ acc, 0) }",
            radix_diagnostics::DiagnosticId::ClosureParameterTypeMismatch,
        ),
    ] {
        let mut config = crate::PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(en_pack());
        let result = crate::test_support::analyze_source_with_config(source, config);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(expected)),
            "expected {expected:?} for {source}: {:?}",
            result.diagnostics
        );
    }
}
