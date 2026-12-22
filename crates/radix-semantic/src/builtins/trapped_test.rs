#![cfg(feature = "private-tests")]
//! F9D8A611: the builtin generic genus `trapped<R, T>`.
//!
//! `trapped<R, T>` resolves as a two-variant generic union carrying the
//! `capta { … }` outcome: `returned { value: R }` and `thrown { error: T }`.
//! These tests pin the builtin's registration cost and the shape of the
//! synthesized HIR declaration. Variant matching, payload bindings at the
//! applied witnesses, and the `capta` re-typing itself live in
//! `passes::typecheck::trap_test`.
//!
//! Fixtures use latin spellings (`functio`, `redde`, `capta`, `sit`, `nota`)
//! because the radix unit-test harness compiles bare source without the
//! en-locale lex pack.

use crate::test_support::analyze_source_la;
use radix_hir::{HirEnum, HirItem, HirItemKind, HirModule};
use radix_lexer::Interner;

#[test]
fn builtin_registration_keeps_user_ids_at_base() {
    let mut types = crate::TypeTable::new();
    let mut resolver = crate::Resolver::new();
    let mut interner = radix_lexer::Interner::new();
    crate::builtins::register(&mut resolver, &mut types, &mut interner);
    assert_eq!(
        resolver.fresh_def_id(),
        crate::DefId(crate::scope::USER_DEF_ID_BASE),
        "builtin registration must not consume user DefIds"
    );
}

#[test]
fn capture_boundary_appends_one_generic_declaration() {
    let mut unit = analyze_source_la(concat!(
        "functio f() → signatus ⇥ textus {\n    redde 42\n}\n\n",
        "incipit {\n    sit _ r ← capta { f() }\n    nota r\n}\n",
    ));
    assert!(unit.is_ok(), "expected no errors: {:?}", unit.diagnostics);
    let module = unit.result.hir.as_ref().expect("analysis must lower HIR");
    let item = trapped_item(module, &unit.interner).expect("a capta boundary injects the genus");
    assert!(
        item.def_id.is_builtin(),
        "the injected declaration carries the registered builtin id"
    );

    let genus = trapped_enum(item);
    assert_eq!(genus.type_params.len(), 2, "one parameter per capture slot");
    assert_eq!(unit.interner.resolve(genus.type_params[0].name), "R");
    assert_eq!(unit.interner.resolve(genus.type_params[1].name), "T");

    assert_eq!(genus.variants.len(), 2);
    let [returned, thrown] = &genus.variants[..] else {
        panic!("the genus carries exactly two variants");
    };
    assert_eq!(unit.interner.resolve(returned.name), "returned");
    assert_eq!(unit.interner.resolve(thrown.name), "thrown");

    let [value] = &returned.fields[..] else {
        panic!("returned carries exactly one payload field");
    };
    let [error] = &thrown.fields[..] else {
        panic!("thrown carries exactly one payload field");
    };
    assert_eq!(unit.interner.resolve(value.name), "value");
    assert_eq!(unit.interner.resolve(error.name), "error");
    assert!(matches!(
        unit.result.types.get(value.ty),
        crate::Type::Param(param) if *param == genus.type_params[0].name
    ));
    assert!(matches!(
        unit.result.types.get(error.ty),
        crate::Type::Param(param) if *param == genus.type_params[1].name
    ));

    // The injected rows are the ones registration entered, so patterns
    // already resolved against them keep pointing at one identity.
    let returned_name = unit.interner.intern("returned");
    assert_eq!(
        unit.result
            .resolver
            .variant_child(item.def_id, returned_name),
        Some(returned.def_id)
    );
}

#[test]
fn unused_genus_injects_no_declaration() {
    let unit = analyze_source_la("incipit {\n    nota 42\n}\n");
    assert!(unit.is_ok(), "expected no errors: {:?}", unit.diagnostics);
    let module = unit.result.hir.as_ref().expect("analysis must lower HIR");
    assert!(
        trapped_item(module, &unit.interner).is_none(),
        "a program that never names or captures the genus gets no declaration"
    );
}

#[test]
fn repeated_injection_appends_the_declaration_once() {
    let mut types = crate::TypeTable::new();
    let mut resolver = crate::Resolver::new();
    let mut interner = Interner::new();
    crate::builtins::trapped::register(&mut resolver, &mut types, &mut interner);
    // A capture boundary marks the use before its applied type exists; the
    // flag alone arms injection, and the def_id guard keeps one item.
    resolver.mark_builtin_trapped_applied();

    let mut items = Vec::new();
    crate::builtins::trapped::inject_hir_item(&mut items, &mut resolver, &mut types, &mut interner);
    crate::builtins::trapped::inject_hir_item(&mut items, &mut resolver, &mut types, &mut interner);
    assert_eq!(items.len(), 1, "the def_id guard rejects the duplicate");
}

/// The one item named `trapped`, if the analysis injected it.
fn trapped_item<'a>(module: &'a HirModule, interner: &Interner) -> Option<&'a HirItem> {
    module.items.iter().find(
        |item| matches!(&item.kind, HirItemKind::Enum(g) if interner.resolve(g.name) == "trapped"),
    )
}

fn trapped_enum(item: &HirItem) -> &HirEnum {
    let HirItemKind::Enum(genus) = &item.kind else {
        panic!("the trapped item must be an enum declaration");
    };
    genus
}
