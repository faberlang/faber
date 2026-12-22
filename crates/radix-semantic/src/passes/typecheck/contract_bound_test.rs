//! design note/design note contract bounds and generic `implet` (operator default F1:
//! contracts are generic and a bound is written in full, `T implet C<T>`).
//!
//! Fixtures use latin spellings because the radix unit-test harness compiles
//! bare source without the en-locale lex pack.

use radix_diagnostics::DiagnosticArg;

use crate::test_support;

const CONTRACT: &str = "\
implendum Comparabile<T> {
    functio confer(T alius) → signatus
}

genus Arca implet Comparabile<Arca> {
    varia signatus pondus

    functio confer(Arca alius) → signatus { redde ego.pondus - alius.pondus }
}

genus Saccus implet Comparabile<Saccus> {
    varia signatus massa

    functio confer(Saccus alius) → signatus { redde ego.massa - alius.massa }
}

genus Lapis {
    varia signatus massa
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
            "genus Mixtum implet Comparabile<Arca> {\n    varia signatus m\n\n    \
             functio confer(Arca alius) → signatus { redde 0 }\n}\n\n\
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
        "implendum Comparabile<T> {\n    functio confer(T alius) → signatus\n}\n\n\
         genus Arca implet Comparabile {\n    varia signatus pondus\n\n    \
         functio confer(Arca alius) → signatus { redde 0 }\n}\n",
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
fn interface_assoc_size_rows_and_checked_supplies_are_accepted() {
    test_support::assert_accepts_la("implendum Forma { fixum magnitudo N }");
    test_support::assert_accepts_la(
        "implendum Forma { fixum magnitudo N functio lege() → signatus } genus P implet Forma { fixum magnitudo N = 1 functio lege() → signatus { redde 1 } }",
    );
    test_support::assert_accepts_la(
        "implendum Forma { fixum magnitudo N functio lege() → signatus } genus P<magnitudo D> implet Forma { fixum magnitudo N = D functio lege() → signatus { redde 1 } }",
    );
    test_support::assert_accepts_la("implendum Forma { functio lege() → signatus }");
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
    assert_eq!(
        checker.contracts.interface_sizes.get(&ids[0]),
        Some(&vec![n, m])
    );
    assert_eq!(
        checker.contracts.interface_sizes.get(&ids[1]),
        Some(&vec![])
    );
}

#[test]
fn contract_bound_receiver_is_independent_of_contract_type_argument() {
    use radix_hir::{HirItemKind, HirTypeParamConstraint};
    use radix_types::{Primitive, Type};

    let source = "\
implendum Comparabile<T> { functio confer(T alius) → signatus }
\
genus Arca implet Comparabile<signatus> {
    functio confer(signatus alius) → signatus { redde alius }
}
\
functio f<U implet Comparabile<signatus>>(U a) → signatus { redde a.confer(1) }
";
    let fixture = test_support::analyze_ok_la(source);
    let module = fixture.hir.as_ref().expect("analyzed HIR");
    let types = &fixture.types;
    let function = module
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(function) => Some(function),
            _ => None,
        })
        .unwrap();
    let HirTypeParamConstraint::Implements(bounds) = &function.type_params[0].constraint else {
        panic!("expected contract bound");
    };
    assert_eq!(bounds.len(), 1);
    assert_eq!(bounds[0].args.len(), 1);
    assert_eq!(
        types.get(bounds[0].args[0]),
        &Type::Primitive(Primitive::Signed)
    );
    assert_eq!(
        types.get(function.params[0].ty),
        &Type::Param(function.type_params[0].name)
    );
    assert_ne!(function.params[0].ty, bounds[0].args[0]);
}

#[test]
fn contract_bound_receiver_exists_without_contract_type_arguments() {
    use radix_hir::{HirItemKind, HirTypeParamConstraint};
    use radix_types::Type;

    let source = "\
implendum Nominatum { functio nomen() → signatus }
\
genus Arca implet Nominatum { functio nomen() → signatus { redde 1 } }
\
functio f<U implet Nominatum>(U a) → signatus { redde a.nomen() }
";
    let fixture = test_support::analyze_ok_la(source);
    let module = fixture.hir.as_ref().expect("analyzed HIR");
    let function = module
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(function) => Some(function),
            _ => None,
        })
        .unwrap();
    let HirTypeParamConstraint::Implements(bounds) = &function.type_params[0].constraint else {
        panic!("expected contract bound");
    };
    assert_eq!(bounds.len(), 1);
    assert!(bounds[0].args.is_empty());
    assert_eq!(
        fixture.types.get(function.params[0].ty),
        &Type::Param(function.type_params[0].name)
    );
}

#[test]
fn interface_assoc_size_missing_conformance_reports_name() {
    let result = test_support::analyze_source_la(
        "implendum Forma { fixum magnitudo N fixum magnitudo M } genus P implet Forma { fixum magnitudo N = 3 }",
    );
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
    let missing: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|err| {
            err.is_error()
                && err.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ImplementsMissingAssocSize)
        })
        .collect();
    assert_eq!(
        missing.len(),
        1,
        "one diagnostic per unsatisfied row: {:?}",
        result.diagnostics
    );
    assert_eq!(
        missing[0].args,
        vec![
            DiagnosticArg::new("genus", "P"),
            DiagnosticArg::new("contract", "Forma"),
            DiagnosticArg::new("size", "M"),
        ]
    );
}

#[test]
fn interface_assoc_size_ordinary_const_is_not_supply() {
    test_support::assert_rejects_with_id_and_args_la(
        "implendum Forma { fixum magnitudo N } genus P implet Forma { fixum signatus N = 3 }",
        radix_diagnostics::DiagnosticId::ImplementsMissingAssocSize,
        &[
            DiagnosticArg::new("genus", "P"),
            DiagnosticArg::new("contract", "Forma"),
            DiagnosticArg::new("size", "N"),
        ],
    );
}

#[test]
fn interface_assoc_size_instance_field_is_not_supply() {
    test_support::assert_rejects_with_id_and_args_la(
        "implendum Forma { fixum magnitudo N } genus P implet Forma { varia signatus N }",
        radix_diagnostics::DiagnosticId::ImplementsMissingAssocSize,
        &[
            DiagnosticArg::new("genus", "P"),
            DiagnosticArg::new("contract", "Forma"),
            DiagnosticArg::new("size", "N"),
        ],
    );
}

#[test]
fn interface_assoc_size_missing_from_second_contract_reports_its_owner() {
    let source = "implendum Forma { fixum magnitudo N } implendum Mensura { fixum magnitudo M } genus P implet Forma, Mensura { varia signatus M }";
    for (contract, size) in [("Forma", "N"), ("Mensura", "M")] {
        test_support::assert_rejects_with_id_and_args_la(
            source,
            radix_diagnostics::DiagnosticId::ImplementsMissingAssocSize,
            &[
                DiagnosticArg::new("genus", "P"),
                DiagnosticArg::new("contract", contract),
                DiagnosticArg::new("size", size),
            ],
        );
    }
}

#[test]
fn assoc_size_imported_unavailable_requirements_fail_closed() {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceMethodExport,
        InterfaceNominalExport, InterfaceTypeSnapshot,
    };
    use crate::passes::visibility_annotation::VisibilityTier;
    use std::collections::BTreeMap;

    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Forma".to_owned(),
        kind: FileExportKind::Interface(InterfaceNominalExport {
            name: "Forma".to_owned(),
            params: Vec::new(),
            methods: vec![InterfaceMethodExport {
                name: "lege".to_owned(),
                callable: InterfaceCallable {
                    mutates_receiver: Some(false),
                    type_params: Vec::new(),
                    params: Vec::new(),
                    ret: Box::new(InterfaceTypeSnapshot::Primitive(crate::Primitive::Signed)),
                    err: None,
                    is_async: false,
                    is_generator: false,
                    tensor_edge_policy_requirements: Vec::new(),
                    eligibility: None,
                    device: None,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                },
                visibility: radix_syntax::MemberVisibility::Public,
                unavailable: Vec::new(),
            }],
            variants: Vec::new(),
            shared_fields: Vec::new(),
            radix_contract: None,
        }),
    });
    let result = test_support::analyze_source_with_import_contract_la(
        "importa ex \"./lib\" fixum Forma\n\ngenus P implet Forma { varia signatus x }",
        BTreeMap::from([(
            "./lib".to_owned(),
            BTreeMap::from([("Forma".to_owned(), VisibilityTier::Public)]),
        )]),
        BTreeMap::from([("./lib".to_owned(), interface)]),
    );
    for id in [
        radix_diagnostics::DiagnosticId::PackageFeatureNotYet,
        radix_diagnostics::DiagnosticId::ImplementsMissingMethod,
    ] {
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(id)),
            "{:?}",
            result.diagnostics
        );
    }
}

#[test]
fn assoc_size_imported_requirements_check_supply_and_known_empty() {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceNominalExport,
    };
    use crate::passes::visibility_annotation::VisibilityTier;
    use std::collections::BTreeMap;
    for (sizes, body, expected) in [
        (vec!["N"], "fixum magnitudo N = 4", None),
        (
            vec!["N"],
            "fixum signatus N = 4",
            Some(radix_diagnostics::DiagnosticId::ImplementsMissingAssocSize),
        ),
        (vec![], "", None),
    ] {
        let mut interface = FileInterface::new();
        interface.insert(FileExport {
            name: "Forma".into(),
            kind: FileExportKind::Interface(InterfaceNominalExport {
                name: "Forma".into(),
                params: vec![],
                methods: vec![],
                variants: vec![],
                shared_fields: vec![],
                radix_contract: None,
            }),
        });
        interface.assoc_size_requirements.insert(
            "Forma".into(),
            sizes.into_iter().map(str::to_owned).collect(),
        );
        let source = format!("importa ex \"./lib\" fixum Forma\ngenus P implet Forma {{ {body} }}");
        let result = test_support::analyze_source_with_import_contract_la(
            &source,
            BTreeMap::from([(
                "./lib".into(),
                BTreeMap::from([("Forma".into(), VisibilityTier::Public)]),
            )]),
            BTreeMap::from([("./lib".into(), interface)]),
        );
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        match expected {
            None => assert!(errors.is_empty(), "{:?}", errors),
            Some(id) => assert_eq!(
                errors
                    .iter()
                    .filter(|d| d.diagnostic_id == Some(id))
                    .count(),
                1,
                "{:?}",
                errors
            ),
        }
    }
}

#[test]
fn assoc_size_methodless_import_without_parameter_metadata_is_installed() {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceNominalExport,
    };
    use crate::{Resolver, TypeTable};
    use radix_lexer::Interner;
    use radix_target::Target;
    use std::collections::BTreeMap;
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Forma".into(),
        kind: FileExportKind::Interface(InterfaceNominalExport {
            name: "Forma".into(),
            params: vec![],
            methods: vec![],
            variants: vec![],
            shared_fields: vec![],
            radix_contract: None,
        }),
    });
    interface
        .assoc_size_requirements
        .insert("Forma".into(), vec!["N".into()]);
    let mut resolver = Resolver::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("lib".into(), interface)]),
            &mut interner,
            &mut types,
        )
        .unwrap();
    let id = resolver.imported_file_interface_surfaces()[0].0;
    resolver.forget_imported_contract_params(id);
    assert!(resolver.imported_contract_type_params(id).is_none());
    let n = interner.intern("N");
    let mut checker =
        super::TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker.collect_imported_file_interfaces();
    assert!(checker.contracts.interfaces.contains_key(&id));
    assert_eq!(checker.contracts.interface_sizes.get(&id), Some(&vec![n]));
}
