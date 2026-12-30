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
        r"functio large(copia<signatus> s) → copia<signatus> {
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
    let source = r"fn keep(signed n) → bool {
    return n ≻ 2
}

fn large(set<signed> s) → set<signed> {
    return s.filter(keep)
}";
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn en_set_filter_result_is_not_a_list() {
    let source = r"fn keep(signed n) → bool {
    return n ≻ 2
}

fn bad(set<signed> s) → list<signed> {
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
        r"functio doubled(copia<signatus> s) → copia<signatus> {
    redde s.mappata(functio (signatus n) ∴ n * 2)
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
    let source = r"functio doubled(lista<signatus> s) → lista<signatus> {
    redde s.mappata(functio (signatus n) ∴ n * 2)
}

functio scaled(copia<signatus> s, signatus factor) → copia<signatus> {
    redde s.mappata(functio (signatus n) captura ∴ n * factor)
}

functio increment(signatus n) → signatus {
    redde n + 1
}

functio incremented(copia<signatus> s) → copia<signatus> {
    redde s.mappata(increment)
}";
    let result = crate::test_support::analyze_source_la(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn mapped_collection_context_rejects_incompatible_callback_result() {
    let source = r"functio bad(copia<signatus> s) → copia<bivalens> {
    redde s.mappata(functio (signatus n) ∴ n * 2)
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
    let source = r#"fn label(signed n) → string {
    return "§"(n)
}

fn labels(set<signed> s) → set<string> {
    return s.map(label)
}"#;
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn en_set_map_result_is_not_a_list() {
    let source = r#"fn label(signed n) → string {
    return "§"(n)
}

fn bad(set<signed> s) → list<string> {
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
        "fn fold(list<signed> xs) → signed { return xs.reduce(fn (signed acc, signed x) ∴ acc + x, 0) }",
        "fn scan(list<signed> xs) → list<signed> { return xs.cumulate(fn (signed acc, signed x) ∴ acc + x, 0) }",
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
            "fn bad(list<signed> xs) → signed { return xs.reduce(fn (signed acc, signed x) ∴ acc + x, false) }",
            radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
        ),
        (
            "fn bad(list<signed> xs) → signed { return xs.reduce(fn (signed acc, bool x) ∴ acc, 0) }",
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

#[test]
fn collection_callbacks_preserve_authored_capture() {
    // The capturing signature synthesized for collection callbacks admits
    // both authored forms, but it must not repaint a non-capturing callback
    // node as capturing: source re-emission reads the qualifier from the
    // closure node's type and would otherwise invent `captura`.
    struct Closures(Vec<radix_types::TypeId>);

    impl radix_hir::visit::HirVisitor for Closures {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if matches!(expr.kind, radix_hir::HirExpressionKind::Closure(..)) {
                self.0.push(expr.ty.expect("typed closure"));
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }

    let fixture = crate::test_support::analyze_source_la(
        r#"
functio kept(lista<signatus> xs) → lista<signatus> {
    redde xs.filtrata(functio (signatus v) ∴ v % 3 ≢ 0)
}
functio mapped(lista<signatus> xs) → lista<signatus> {
    redde xs.mappata(functio (signatus v) ∴ v + 1)
}
functio folded(lista<signatus> xs) → signatus {
    redde xs.reducta(functio (signatus acc, signatus v) ∴ acc + v, 0)
}
functio scaled(lista<signatus> xs, signatus factor) → lista<signatus> {
    redde xs.mappata(functio (signatus v) captura ∴ v * factor)
}
"#,
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let mut closures = Closures(Vec::new());
    radix_hir::visit::walk_program(&mut closures, fixture.hir.as_ref().expect("hir"));
    let flags: Vec<bool> = closures
        .0
        .iter()
        .map(|id| match fixture.types.get(*id) {
            crate::Type::Func(sig) => sig.is_capturing,
            other => panic!("expected closure Func type, got {other:?}"),
        })
        .collect();
    assert_eq!(flags, [false, false, false, true]);
}
