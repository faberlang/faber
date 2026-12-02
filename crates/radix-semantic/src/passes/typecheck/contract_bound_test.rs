//! D1.1/D1.2 contract bounds and generic `implet` (operator default F1:
//! contracts are generic and a bound is written in full, `T implet C<T>`).
//!
//! Fixtures use latin spellings because the radix unit-test harness compiles
//! bare source without the en-locale lex pack.

use radix_diagnostics::DiagnosticArg;

use crate::test_support;

const CONTRACT: &str = "\
implendum Comparabile<T> {
    functio confer(T alius) → numerus
}

genus Arca implet Comparabile<Arca> {
    varia numerus pondus

    functio confer(Arca alius) → numerus { redde ego.pondus - alius.pondus }
}

genus Saccus implet Comparabile<Saccus> {
    varia numerus massa

    functio confer(Saccus alius) → numerus { redde ego.massa - alius.massa }
}

genus Lapis {
    varia numerus massa
}

functio maior<T implet Comparabile<T>>(T a, T b) → T {
    si a.confer(b) ≻ 0 { redde a }
    redde b
}

";

fn with_contract(body: &str) -> String {
    format!("{CONTRACT}{body}")
}

#[test]
fn conforming_types_instantiate_the_bound() {
    test_support::assert_accepts_la(&with_contract(
        "incipit {\n    sit Arca x ← maior(Arca { pondus = 3 }, Arca { pondus = 5 })\n    \
         sit Saccus y ← maior(Saccus { massa = 2 }, Saccus { massa = 1 })\n    \
         nota x.pondus\n    nota y.massa\n}\n",
    ));
}

#[test]
fn non_conforming_type_names_type_and_contract() {
    test_support::assert_rejects_with_id_and_args_la(
        &with_contract(
            "incipit {\n    sit Lapis z ← maior(Lapis { massa = 1 }, Lapis { massa = 2 })\n    \
             nota z.massa\n}\n",
        ),
        radix_diagnostics::DiagnosticId::GenericTypeArgBound,
        &[
            DiagnosticArg::new("rejected", "Lapis"),
            DiagnosticArg::new("param", "T"),
            DiagnosticArg::new("contract", "Comparabile<Lapis>"),
        ],
    );
}

#[test]
fn contract_with_other_arguments_does_not_satisfy_the_bound() {
    test_support::assert_rejects_with_id_la(
        &with_contract(
            "genus Mixtum implet Comparabile<Arca> {\n    varia numerus m\n\n    \
             functio confer(Arca alius) → numerus { redde 0 }\n}\n\n\
             incipit {\n    sit Mixtum z ← maior(Mixtum { m = 1 }, Mixtum { m = 2 })\n    \
             nota z.m\n}\n",
        ),
        radix_diagnostics::DiagnosticId::GenericTypeArgBound,
    );
}

#[test]
fn bounded_parameter_satisfies_the_same_bound_at_a_nested_call() {
    test_support::assert_accepts_la(&with_contract(
        "functio maximus<U implet Comparabile<U>>(U a, U b, U c) → U {\n    \
         redde maior(maior(a, b), c)\n}\n",
    ));
}

#[test]
fn unbounded_parameter_does_not_satisfy_a_bound_at_a_nested_call() {
    test_support::assert_rejects_with_id_la(
        &with_contract("functio maximus<U>(U a, U b) → U {\n    redde maior(a, b)\n}\n"),
        radix_diagnostics::DiagnosticId::GenericTypeArgBound,
    );
}

#[test]
fn generic_contract_requires_its_type_arguments() {
    test_support::assert_rejects_with_id_and_args_la(
        "implendum Comparabile<T> {\n    functio confer(T alius) → numerus\n}\n\n\
         genus Arca implet Comparabile {\n    varia numerus pondus\n\n    \
         functio confer(Arca alius) → numerus { redde 0 }\n}\n",
        radix_diagnostics::DiagnosticId::ImplementsContractArity,
        &[
            DiagnosticArg::new("contract", "Comparabile"),
            DiagnosticArg::new("expected", "1"),
            DiagnosticArg::new("found", "0"),
        ],
    );
}

#[test]
fn implements_missing_method_names_record_contract_method() {
    test_support::assert_rejects_with_id_and_args_la(
        "implendum Salutans {\n    functio saluta() → textus\n    functio vale() → textus\n}\n\n\
         genus Persona implet Salutans {\n    varia textus nomen\n\n    \
         functio saluta() → textus { redde ego.nomen }\n}\n\nincipit { }\n",
        radix_diagnostics::DiagnosticId::ImplementsMissingMethod,
        &[
            DiagnosticArg::new("genus", "Persona"),
            DiagnosticArg::new("contract", "Salutans"),
            DiagnosticArg::new("method", "vale"),
        ],
    );
}

#[test]
fn interface_assoc_size_is_refused_until_conformance_is_available() {
    for source in [
        "implendum Forma { fixum magnitudo N }",
        "implendum Forma { fixum magnitudo N functio lege() → numerus } genus P implet Forma { functio lege() → numerus { redde 1 } }",
    ] {
        test_support::assert_rejects_with_id_la(
            source,
            radix_diagnostics::DiagnosticId::InterfaceAssocSizeUnsupportedNotYet,
        );
    }
    test_support::assert_accepts_la("implendum Forma { functio lege() → numerus }");
}

#[test]
fn interface_assoc_size_collection_preserves_order_and_deduplicates() {
    use radix_hir::HirItemKind;
    use radix_target::Target;

    let parsed = radix_parser::parse(crate::test_support::lex_latin(
        "implendum Forma { fixum magnitudo N fixum magnitudo M fixum magnitudo N }\nimplendum Vacuum { }",
    ));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let mut interner = parsed.interner;
    let n = interner.intern("N");
    let m = interner.intern("M");
    let mut resolver = crate::scope::Resolver::new();
    let mut types = crate::TypeTable::new();
    let mut lowerer = crate::lower::Lowerer::new_with_contracts(
        &mut resolver,
        &mut types,
        &mut interner,
        None,
        None,
        None,
    );
    let module = lowerer.lower_program(&parsed.program.unwrap());
    assert!(lowerer.take_errors().is_empty());
    let ids: Vec<_> = module
        .items
        .iter()
        .filter_map(|item| matches!(item.kind, HirItemKind::Interface(_)).then_some(item.def_id))
        .collect();
    assert_eq!(ids.len(), 2);
    let mut checker =
        super::TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker.collect_items(&module);
    assert_eq!(checker.interface_sizes.get(&ids[0]), Some(&vec![n, m]));
    assert_eq!(checker.interface_sizes.get(&ids[1]), Some(&vec![]));
}
