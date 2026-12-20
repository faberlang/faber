use super::callable_discipline::{
    AuthoredDiscipline, StaticSignatureConflicts, collect, settled_static_closures,
};
use crate::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceMethodExport,
    InterfaceNominalExport, InterfaceNominalKind, InterfaceNominalType, InterfaceParam,
    InterfaceStructExport, InterfaceTypeSnapshot,
};
use crate::passes::visibility_annotation::VisibilityTier;
use crate::test_support::{
    analyze_source_la, analyze_source_with_import_contract_la, assert_accepts_la,
};
use crate::{Primitive, SemanticError, SemanticParamMode};
use radix_diagnostics::DiagnosticId;
use std::collections::BTreeMap;

fn has_id(error: &SemanticError, expected: DiagnosticId) -> bool {
    error.diagnostic_id == Some(expected)
}

fn allocation_families(diagnostics: &[SemanticError]) -> Vec<&str> {
    diagnostics
        .iter()
        .filter(|d| has_id(d, DiagnosticId::StaticAllocationForbidden))
        .filter_map(|d| {
            d.args
                .iter()
                .find(|arg| arg.name == "family")
                .map(|arg| arg.value.as_str())
        })
        .collect()
}

fn assert_has_only_id_la(source: &str, expected: DiagnosticId) -> Vec<SemanticError> {
    let fixture = analyze_source_la(source);
    let errors: Vec<_> = fixture
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .cloned()
        .collect();
    assert!(
        !errors.is_empty() && errors.iter().all(|d| has_id(d, expected)),
        "expected only {expected:?}, got: {errors:?}"
    );
    errors
}

#[test]
fn static_diagnostic_codes_round_trip_flat_ids() {
    assert_eq!(
        DiagnosticId::from_code("E1809"),
        Some(DiagnosticId::StaticAllocationForbidden)
    );
    assert_eq!(
        DiagnosticId::from_code("E1810"),
        Some(DiagnosticId::StaticCallForbidden)
    );
    assert_eq!(
        DiagnosticId::from_code("E1811"),
        Some(DiagnosticId::StaticCaptureForbidden)
    );
    assert_eq!(
        DiagnosticId::from_code("E1812"),
        Some(DiagnosticId::StaticAsyncForbidden)
    );
    assert_eq!(DiagnosticId::StaticAllocationForbidden.code(), "E1809");
    assert_eq!(DiagnosticId::StaticCallForbidden.code(), "E1810");
    assert_eq!(DiagnosticId::StaticCaptureForbidden.code(), "E1811");
    assert_eq!(DiagnosticId::StaticAsyncForbidden.code(), "E1812");
}

#[test]
fn static_signature_pair_checks_require_an_authored_static_mark() {
    for is_static in [false, true] {
        for is_capturing in [false, true] {
            for is_async in [false, true] {
                for is_pure in [false, true] {
                    let marks = AuthoredDiscipline {
                        is_static,
                        is_capturing,
                        is_async,
                        is_pure,
                    };
                    assert_eq!(
                        marks.static_signature_conflicts(),
                        StaticSignatureConflicts {
                            capture: is_static && is_capturing,
                            asynchronous: is_static && is_async,
                        }
                    );
                }
            }
        }
    }
}

#[test]
fn collects_authored_function_and_closure_marks() {
    let fixture = analyze_source_la(
        r"
functio duplica(numerus x) purus generis → numerus { redde x + x }
functio ordinaria() → numerus { redde 1 }
incipit {
    sit (numerus) generis → numerus f ← functio (numerus n) generis → numerus ∴ n + 1
    sit (numerus) → numerus g ← functio (numerus n) → numerus ∴ n + 1
}
",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let marks = collect(fixture.hir.as_ref().unwrap(), &fixture.resolver);
    assert!(
        marks
            .declarations
            .values()
            .chain(marks.closures.values())
            .all(|m| { m.static_signature_conflicts() == StaticSignatureConflicts::default() })
    );
    assert!(
        marks
            .declarations
            .values()
            .any(|m| m.is_pure && m.is_static)
    );
    assert!(
        marks
            .declarations
            .values()
            .any(|m| !m.is_pure && !m.is_static)
    );
    assert_eq!(marks.closures.len(), 2);
    assert_eq!(marks.closures.values().filter(|m| m.is_static).count(), 1);
    assert!(
        marks
            .closures
            .values()
            .all(|m| !m.is_capturing && !m.is_async)
    );
}

#[test]
fn collects_methods_interfaces_and_nested_capture() {
    let fixture = analyze_source_la(
        r"
implendum Lectum { functio lege() generis → numerus }
genus Capsa {
    functio lege() generis → numerus { redde 1 }
}
functio lente() fiet → numerus { redde 1 }
incipit {
    sit numerus x ← 2
    sit () captura → numerus f ← functio () captura → numerus ∴ x
    sit () → () generis → numerus g ← functio () → () generis → numerus ∴ functio () generis → numerus ∴ 1
}
",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let marks = collect(fixture.hir.as_ref().unwrap(), &fixture.resolver);
    assert_eq!(
        marks.declarations.values().filter(|m| m.is_static).count(),
        2
    );
    assert_eq!(
        marks.declarations.values().filter(|m| m.is_async).count(),
        1
    );
    assert_eq!(marks.closures.len(), 3);
    assert_eq!(
        marks.closures.values().filter(|m| m.is_capturing).count(),
        1
    );
    assert_eq!(marks.closures.values().filter(|m| m.is_static).count(), 1);
}

#[test]
fn static_rejects_capture_and_async_pairs_and_inner_capture_closures() {
    assert_has_only_id_la(
        r"
incipit {
    sit numerus x ← 1
    sit () captura generis → numerus f ← functio () captura generis → numerus ∴ x
}
",
        DiagnosticId::StaticCaptureForbidden,
    );

    assert_has_only_id_la(
        r"
functio f(numerus x) generis → () captura → numerus {
    redde functio () captura → numerus ∴ x
}
",
        DiagnosticId::StaticCaptureForbidden,
    );

    assert_has_only_id_la(
        r"
functio pete() generis fiet → numerus { redde 1 }
",
        DiagnosticId::StaticAsyncForbidden,
    );

    assert_has_only_id_la(
        r"
implendum Servus {
    functio pete() generis fiet → numerus
}
",
        DiagnosticId::StaticAsyncForbidden,
    );

    assert_has_only_id_la(
        r"
genus Servus {
    functio pete() generis fiet → numerus { redde 1 }
}
",
        DiagnosticId::StaticAsyncForbidden,
    );

    // Non-static async and capturing closures remain accepted.
    assert_accepts_la(
        r"
functio lente() fiet → numerus { redde 1 }
incipit {
    sit numerus x ← 2
    sit () captura → numerus f ← functio () captura → numerus ∴ x
}
",
    );
}

#[test]
fn static_allows_scalars_bounded_buffers_and_non_allocating_unbounded_reads() {
    assert_accepts_la(
        r#"
implendum Mensura {
    functio gradus() generis → numerus
}
genus Punctum {
    sit numerus x
    sit f32 y

    functio summa(numerus a) generis → numerus {
        redde ego.x + a
    }
}
functio longitudo_textus(textus s) generis → numerus {
    redde s.longitudo()
}
functio redde_param(textus s) generis → textus {
    redde s
}
functio comparat_textus(textus a, textus b) generis → bivalens {
    redde a ≡ b
}
functio mensura_directa(Mensura m) generis → numerus {
    sit Mensura alias ← m
    redde alias.gradus()
}
functio terminata(Punctum p, varia lista<numerus, magnitudo 8> xs) generis → numerus {
    sit textus<magnitudo 5> s ← "salve"
    sit textus lit ← "salve"
    sit ratio<x: numerus, y: f32> r ← ratio<x: numerus, y: f32> { x = 3, y = 1.5 }
    fac { xs.appende(p.summa(r.x)) } cape err {}
    sit lista<numerus, magnitudo 8> dup ← exemplum xs
    redde s.longitudo() + lit.longitudo() + dup.longitudo()
}
"#,
    );
}

#[test]
fn static_rejects_unbounded_formation_format_concat_copy_conversion_and_growth() {
    // Text concat
    let errors = assert_has_only_id_la(
        r"
functio f(textus a, textus b) generis → textus {
    redde a + b
}
",
        DiagnosticId::StaticAllocationForbidden,
    );
    assert_eq!(allocation_families(&errors), vec!["textus"]);

    // Literal text concat still allocates dynamically
    let errors = assert_has_only_id_la(
        r#"
functio f() generis → textus {
    redde "a" + "b"
}
"#,
        DiagnosticId::StaticAllocationForbidden,
    );
    assert_eq!(allocation_families(&errors), vec!["textus"]);

    // FormatCall ("§")
    let errors = assert_has_only_id_la(
        r#"
functio f(numerus n) generis → textus {
    redde "n=§"(n)
}
"#,
        DiagnosticId::StaticAllocationForbidden,
    );
    assert_eq!(allocation_families(&errors), vec!["textus"]);

    // Format operator (¶)
    let errors = assert_has_only_id_la(
        r#"
functio f(numerus n) generis → textus {
    redde n ¶ "d"
}
"#,
        DiagnosticId::StaticAllocationForbidden,
    );
    assert_eq!(allocation_families(&errors), vec!["textus"]);

    // Unbounded array literal
    let errors = assert_has_only_id_la(
        r"
functio f() generis → lista<numerus> {
    redde [1, 2, 3]
}
",
        DiagnosticId::StaticAllocationForbidden,
    );
    assert_eq!(allocation_families(&errors), vec!["lista"]);

    // Class construction allocates even with non-allocating or allocating fields
    let errors = assert_has_only_id_la(
        r"
genus Arca {
    sit lista<numerus> res
}
functio f(lista<numerus> xs) generis → Arca {
    redde Arca { res ← xs }
}
",
        DiagnosticId::StaticAllocationForbidden,
    );
    assert_eq!(allocation_families(&errors), vec!["genus"]);

    // Tuple containing unbounded element
    let errors = assert_has_only_id_la(
        r"
functio f(textus s) generis → iuncta<numerus, textus> {
    redde [1, s]
}
",
        DiagnosticId::StaticAllocationForbidden,
    );
    assert_eq!(allocation_families(&errors), vec!["textus"]);

    // Copy of unbounded value (binding + assignment)
    let errors = assert_has_only_id_la(
        r"
functio f(lista<numerus> xs) generis → lista<numerus> {
    varia lista<numerus> dup ← exemplum xs
    dup ← exemplum xs
    redde dup
}
",
        DiagnosticId::StaticAllocationForbidden,
    );
    assert_eq!(allocation_families(&errors), vec!["lista", "lista"]);

    // Conversion to unbounded integer `inf`
    let errors = assert_has_only_id_la(
        r"
functio f(numerus n) generis → inf {
    redde n ↦ inf
}
",
        DiagnosticId::StaticAllocationForbidden,
    );
    assert_eq!(allocation_families(&errors), vec!["inf"]);

    // Unbounded receiver growth (`.appende`)
    let errors = assert_has_only_id_la(
        r"
functio f(varia lista<numerus> xs) generis → vacuum {
    xs.appende(1)
}
",
        DiagnosticId::StaticAllocationForbidden,
    );
    assert_eq!(allocation_families(&errors), vec!["lista"]);

    // Authored static closure allocating
    let errors = assert_has_only_id_la(
        r#"
incipit {
    sit (numerus) generis → textus f ← functio (numerus n) generis → textus ∴ "x=§"(n)
}
"#,
        DiagnosticId::StaticAllocationForbidden,
    );
    assert_eq!(allocation_families(&errors), vec!["textus"]);
}

#[test]
fn static_rejects_interface_boxing() {
    let errors = assert_has_only_id_la(
        r"
implendum Lectum {
    functio lege() generis → numerus
}
genus Liber implet Lectum {
    sit numerus paginae
    functio lege() generis → numerus { redde ego.paginae }
}
functio in_capsu(Liber l) generis → numerus {
    sit Lectum p ← l
    redde p.lege()
}
",
        DiagnosticId::StaticAllocationForbidden,
    );
    assert_eq!(allocation_families(&errors), vec!["pactum"]);

    let errors = assert_has_only_id_la(
        r"
implendum Lectum {
    functio lege() generis → numerus
}
genus Liber implet Lectum {
    sit numerus paginae
    functio lege() generis → numerus { redde ego.paginae }
}
functio redde_pactum(Liber l) generis → Lectum {
    redde l
}
",
        DiagnosticId::StaticAllocationForbidden,
    );
    assert_eq!(allocation_families(&errors), vec!["pactum"]);
}

#[test]
fn static_rejects_interface_boxing_in_same_module_method_arguments() {
    let errors = assert_has_only_id_la(
        r"
implendum Lectum {
    functio lege() generis → numerus
}
genus Liber implet Lectum {
    sit numerus paginae
    functio lege() generis → numerus { redde ego.paginae }
}
genus Capsa {
    functio accipit(Lectum x) generis → numerus { redde x.lege() }
}
implendum Portus {
    functio accipit(Lectum x) generis → numerus
}
functio per_genus(Capsa c, Liber l) generis → numerus {
    redde c.accipit(l)
}
functio per_implendum(Portus p, Liber l) generis → numerus {
    redde p.accipit(l)
}
",
        DiagnosticId::StaticAllocationForbidden,
    );
    assert_eq!(allocation_families(&errors), vec!["pactum", "pactum"]);

    // Passing an existing interface value to the same static methods stays accepted.
    assert_accepts_la(
        r"
implendum Lectum {
    functio lege() generis → numerus
}
genus Capsa {
    functio accipit(Lectum x) generis → numerus { redde x.lege() }
}
implendum Portus {
    functio accipit(Lectum x) generis → numerus
}
functio per_genus(Capsa c, Lectum x) generis → numerus {
    redde c.accipit(x)
}
functio per_implendum(Portus p, Lectum x) generis → numerus {
    redde p.accipit(x)
}
",
    );
}

#[test]
fn static_rejects_interface_boxing_in_imported_method_and_namespace_arguments() {
    let iface_ty = InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
        kind: InterfaceNominalKind::Interface,
        name: "Lectum".to_owned(),
        identity: None,
        kind_guessed: false,
    });
    let iface_param = InterfaceParam {
        ty: iface_ty.clone(),
        mode: SemanticParamMode::Owned,
        optional: false,
        sponte: false,
        axis: false,
        has_default: false,
    };
    let static_taking_iface = InterfaceCallable {
        mutates_receiver: Some(false),
        type_params: vec![],
        tensor_edge_policy_requirements: vec![],
        params: vec![iface_param],
        ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
        err: None,
        is_async: false,
        is_generator: false,
        eligibility: None,
        device: None,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: true,
    };
    let read_method = InterfaceMethodExport {
        name: "lege".into(),
        callable: InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: vec![],
            tensor_edge_policy_requirements: vec![],
            params: vec![],
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
            err: None,
            is_async: false,
            is_generator: false,
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: true,
        },
        visibility: radix_syntax::MemberVisibility::Public,
        unavailable: vec![],
    };
    let accept_method = InterfaceMethodExport {
        name: "accipit".into(),
        callable: static_taking_iface.clone(),
        visibility: radix_syntax::MemberVisibility::Public,
        unavailable: vec![],
    };
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Lectum".into(),
        kind: FileExportKind::Interface(InterfaceNominalExport {
            name: "Lectum".into(),
            params: vec![],
            methods: vec![read_method.clone()],
            variants: vec![],
            shared_fields: vec![],
            radix_contract: None,
        }),
    });
    interface.insert(FileExport {
        name: "Liber".into(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            name: "Liber".into(),
            is_json: false,
            implements: vec![iface_ty],
            params: vec![],
            fields: vec![],
            methods: vec![read_method],
            annotation_contract: None,
        }),
    });
    interface.insert(FileExport {
        name: "Capsa".into(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            name: "Capsa".into(),
            is_json: false,
            implements: vec![],
            params: vec![],
            fields: vec![],
            methods: vec![accept_method.clone()],
            annotation_contract: None,
        }),
    });
    interface.insert(FileExport {
        name: "Portus".into(),
        kind: FileExportKind::Interface(InterfaceNominalExport {
            name: "Portus".into(),
            params: vec![],
            methods: vec![accept_method],
            variants: vec![],
            shared_fields: vec![],
            radix_contract: None,
        }),
    });
    interface.insert(FileExport {
        name: "accipit_fn".into(),
        kind: FileExportKind::Function(static_taking_iface),
    });

    let namespace_exports = BTreeMap::from([(
        "lib".into(),
        BTreeMap::from([
            ("Lectum".into(), VisibilityTier::Public),
            ("Liber".into(), VisibilityTier::Public),
            ("Capsa".into(), VisibilityTier::Public),
            ("Portus".into(), VisibilityTier::Public),
            ("accipit_fn".into(), VisibilityTier::Public),
        ]),
    )]);
    let file_interfaces = BTreeMap::from([("lib".into(), interface)]);

    let boxing = analyze_source_with_import_contract_la(
        r#"
importa ex "./lib" sit lib
functio a(lib.Capsa c, lib.Liber l) generis → numerus { redde c.accipit(l) }
functio b(lib.Portus p, lib.Liber l) generis → numerus { redde p.accipit(l) }
functio c(lib.Liber l) generis → numerus { redde lib.accipit_fn(l) }
"#,
        namespace_exports.clone(),
        file_interfaces.clone(),
    );
    let boxing_errors: Vec<_> = boxing
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .cloned()
        .collect();
    assert_eq!(
        allocation_families(&boxing_errors),
        vec!["pactum", "pactum", "pactum"],
        "expected 3 interface boxing E1809 errors, got: {boxing_errors:?}"
    );
    assert_eq!(boxing_errors.len(), 3);

    let passthrough = analyze_source_with_import_contract_la(
        r#"
importa ex "./lib" sit lib
functio a(lib.Capsa c, lib.Lectum x) generis → numerus { redde c.accipit(x) }
functio b(lib.Portus p, lib.Lectum x) generis → numerus { redde p.accipit(x) }
functio c(lib.Lectum x) generis → numerus { redde lib.accipit_fn(x) }
"#,
        namespace_exports,
        file_interfaces,
    );
    let passthrough_errors: Vec<_> = passthrough
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .collect();
    assert!(
        passthrough_errors.is_empty(),
        "expected interface passthrough ok, got: {passthrough_errors:?}"
    );
}

#[test]
fn static_checks_same_module_callees_methods_and_closure_bindings() {
    // Same-module unlabeled effect-free function settles static and is allowed
    assert_accepts_la(
        r"
functio ordinaria(numerus x) → numerus { redde x + 1 }
functio voca(numerus x) generis → numerus { redde ordinaria(x) }
",
    );

    // Same-module authored static function allowed
    assert_accepts_la(
        r"
functio parva(numerus x) generis → numerus { redde x + 1 }
functio voca(numerus x) generis → numerus { redde parva(x) }
",
    );

    // Same-module unlabeled effect-free struct method settles static; interface method stays signature-only
    assert_accepts_la(
        r"
genus Faber {
    functio fac(numerus x) → numerus { redde x + 1 }
}
functio voca(Faber f) generis → numerus { redde f.fac(1) }
",
    );

    assert_has_only_id_la(
        r"
implendum Opus {
    functio fac(numerus x) → numerus
}
functio voca(Opus o) generis → numerus { redde o.fac(1) }
",
        DiagnosticId::StaticCallForbidden,
    );

    // Closure-valued binding: static function-type param allowed; non-static refused
    assert_accepts_la(
        r"
functio applica((numerus) generis → numerus f, numerus x) generis → numerus {
    redde f(x)
}
",
    );

    assert_has_only_id_la(
        r"
functio applica((numerus) → numerus f, numerus x) generis → numerus {
    redde f(x)
}
",
        DiagnosticId::StaticCallForbidden,
    );

    // Non-static caller calling a binding stays allowed (mirrors static-modifier-run-and-reemit)
    assert_accepts_la(
        r"
functio applica((numerus) → numerus f, numerus x) → numerus {
    redde f(x)
}
",
    );
}

#[test]
fn static_checks_imported_namespace_struct_and_interface_contracts() {
    for is_static in [false, true] {
        let callable = InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: vec![],
            tensor_edge_policy_requirements: vec![],
            params: vec![],
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
            err: None,
            is_async: false,
            is_generator: false,
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static,
        };
        let method = InterfaceMethodExport {
            name: "lege".into(),
            callable: callable.clone(),
            visibility: radix_syntax::MemberVisibility::Public,
            unavailable: vec![],
        };
        let mut interface = FileInterface::new();
        interface.insert(FileExport {
            name: "auxilium".into(),
            kind: FileExportKind::Function(callable),
        });
        interface.insert(FileExport {
            name: "Machina".into(),
            kind: FileExportKind::Struct(InterfaceStructExport {
                name: "Machina".into(),
                is_json: false,
                implements: vec![],
                params: vec![],
                fields: vec![],
                methods: vec![method.clone()],
                annotation_contract: None,
            }),
        });
        interface.insert(FileExport {
            name: "Pactum".into(),
            kind: FileExportKind::Interface(InterfaceNominalExport {
                name: "Pactum".into(),
                params: vec![],
                methods: vec![method],
                variants: vec![],
                shared_fields: vec![],
                radix_contract: None,
            }),
        });

        let namespace_exports = BTreeMap::from([(
            "lib".into(),
            BTreeMap::from([
                ("auxilium".into(), VisibilityTier::Public),
                ("Machina".into(), VisibilityTier::Public),
                ("Pactum".into(), VisibilityTier::Public),
            ]),
        )]);
        let file_interfaces = BTreeMap::from([("lib".into(), interface)]);

        let fixture = analyze_source_with_import_contract_la(
            r#"
importa ex "./lib" sit lib
functio a() generis → numerus { redde lib.auxilium() }
functio b(lib.Machina m) generis → numerus { redde m.lege() }
functio c(lib.Pactum p) generis → numerus { redde p.lege() }
"#,
            namespace_exports,
            file_interfaces,
        );
        let errors: Vec<_> = fixture
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .collect();
        if is_static {
            assert!(
                errors.is_empty(),
                "expected static imports ok, got: {errors:?}"
            );
        } else {
            assert_eq!(
                errors.len(),
                3,
                "expected 3 StaticCallForbidden errors, got: {errors:?}"
            );
            assert!(
                errors
                    .iter()
                    .all(|d| has_id(d, DiagnosticId::StaticCallForbidden)),
                "unexpected diagnostics: {errors:?}"
            );
        }
    }
}

#[test]
fn unlabeled_allocating_chain_is_silent_but_static_caller_is_refused() {
    let chain = r#"
functio alloca(numerus n) → textus { redde "n=§"(n) }
functio media(numerus n) → textus { redde alloca(n) }
"#;
    assert_accepts_la(chain);
    let source =
        format!("{chain}\nfunctio voca(numerus n) generis → textus {{ redde media(n) }}\n");
    assert_has_only_id_la(&source, DiagnosticId::StaticCallForbidden);
}

#[test]
fn unlabeled_method_allocating_chain_is_refused_by_static_caller() {
    let chain = r#"
genus Faber {
    functio alloca(numerus n) → textus { redde "n=§"(n) }
    functio media(Faber other, numerus n) → textus { redde other.alloca(n) }
}
"#;
    assert_accepts_la(chain);
    let source = format!(
        "{chain}\nfunctio voca(Faber f, numerus n) generis → textus {{ redde f.media(f, n) }}\n"
    );
    assert_has_only_id_la(&source, DiagnosticId::StaticCallForbidden);
}

#[test]
fn static_accepts_unlabeled_effect_free_chain_methods_and_mutual_recursion() {
    assert_accepts_la(
        r"
functio folium(numerus x) → numerus { redde x + 1 }
functio media(numerus x) → numerus { redde folium(x) * 2 }
functio par(numerus n) → bivalens {
    si n ≡ 0 ergo redde verum
    redde impar(n - 1)
}
functio impar(numerus n) → bivalens {
    si n ≡ 0 ergo redde falsum
    redde par(n - 1)
}
genus Computor {
    sit numerus basis
    functio adde(numerus x) → numerus { redde ego.basis + folium(x) }
    functio duplex(Computor other, numerus x) → numerus { redde ego.adde(x) + other.adde(x) }
}
functio summa(Computor c, numerus n) generis → numerus {
    si par(n) {
        redde media(n) + c.duplex(c, n)
    }
    redde media(n)
}
",
    );
}

#[test]
fn static_refuses_unlabeled_chains_with_copy_growth_boxing_capture_or_async() {
    let cases = [
        // Copy argument
        (
            r"
functio dup(copy lista<numerus> xs) → numerus { redde xs.longitudo() }
functio media(lista<numerus> xs) → numerus { redde dup(copy xs) }
",
            "functio voca(lista<numerus> xs) generis → numerus { redde media(xs) }",
        ),
        // Unbounded receiver growth
        (
            r"
functio cresce(varia lista<numerus> xs) → vacuum { xs.appende(1) }
functio media(varia lista<numerus> xs) → vacuum { cresce(in xs) }
",
            "functio voca(varia lista<numerus> xs) generis → vacuum { media(in xs) }",
        ),
        // Interface boxing in argument position
        (
            r"
implendum Lectum { functio lege() generis → numerus }
genus Liber implet Lectum {
    sit numerus paginae
    functio lege() generis → numerus { redde ego.paginae }
}
functio accipit(Lectum p) → numerus { redde p.lege() }
functio media(Liber l) → numerus { redde accipit(l) }
",
            "functio voca(Liber l) generis → numerus { redde media(l) }",
        ),
        // Capturing closure formation
        (
            r"
functio crea(numerus x) → () captura → numerus { redde functio () captura → numerus ∴ x }
functio media(numerus x) → numerus {
    sit () captura → numerus f ← crea(x)
    redde x
}
",
            "functio voca(numerus x) generis → numerus { redde media(x) }",
        ),
        // Unlabeled async callee
        (
            r"
functio lente() fiet → numerus { redde 1 }
functio media() → fiet<numerus> { redde lente() }
",
            "functio voca() generis → fiet<numerus> { redde media() }",
        ),
        // Indirect non-static function-value call
        (
            r"
functio applica((numerus) → numerus f, numerus x) → numerus { redde f(x) }
functio media((numerus) → numerus f, numerus x) → numerus { redde applica(f, x) }
",
            "functio voca((numerus) → numerus f, numerus x) generis → numerus { redde media(f, x) }",
        ),
    ];

    for (unlabeled, caller) in cases {
        assert_accepts_la(unlabeled);
        let source = format!("{unlabeled}\n{caller}\n");
        assert_has_only_id_la(&source, DiagnosticId::StaticCallForbidden);
    }
}

#[test]
fn interface_dispatch_stays_signature_only_even_when_implementor_body_is_clean() {
    let base = r"
implendum Lectum {
    functio lege() → numerus
}
genus Liber implet Lectum {
    sit numerus paginae
    functio lege() → numerus { redde ego.paginae }
}
";
    // Direct call on concrete Liber uses settled struct method fact and accepts.
    assert_accepts_la(&format!(
        "{base}\nfunctio per_genus(Liber l) generis → numerus {{ redde l.lege() }}\n"
    ));
    // Dispatch through unlabeled interface stays signature-only and refuses E1810.
    assert_has_only_id_la(
        &format!(
            "{base}\nfunctio per_implendum(Lectum p) generis → numerus {{ redde p.lege() }}\n"
        ),
        DiagnosticId::StaticCallForbidden,
    );
    // Unlabeled wrapper calling through unlabeled interface also settles non-static.
    assert_has_only_id_la(
        &format!(
            "{base}\nfunctio media(Lectum p) → numerus {{ redde p.lege() }}\nfunctio voca(Lectum p) generis → numerus {{ redde media(p) }}\n"
        ),
        DiagnosticId::StaticCallForbidden,
    );
}

#[test]
fn unlabeled_wrapper_over_imported_callable_respects_imported_signature_only() {
    for is_static in [false, true] {
        let callable = InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: vec![],
            tensor_edge_policy_requirements: vec![],
            params: vec![],
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
            err: None,
            is_async: false,
            is_generator: false,
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static,
        };
        let mut interface = FileInterface::new();
        interface.insert(FileExport {
            name: "auxilium".into(),
            kind: FileExportKind::Function(callable),
        });
        let namespace_exports = BTreeMap::from([(
            "lib".into(),
            BTreeMap::from([("auxilium".into(), VisibilityTier::Public)]),
        )]);
        let file_interfaces = BTreeMap::from([("lib".into(), interface)]);

        let fixture = analyze_source_with_import_contract_la(
            r#"
importa ex "./lib" sit lib
functio media() → numerus { redde lib.auxilium() }
functio voca() generis → numerus { redde media() }
"#,
            namespace_exports,
            file_interfaces,
        );
        let errors: Vec<_> = fixture
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .collect();
        if is_static {
            assert!(
                errors.is_empty(),
                "expected static import chain ok, got: {errors:?}"
            );
        } else {
            assert_eq!(
                errors.len(),
                1,
                "expected 1 StaticCallForbidden error, got: {errors:?}"
            );
            assert!(has_id(errors[0], DiagnosticId::StaticCallForbidden));
        }
    }
}

#[test]
fn authored_static_mark_is_never_downgraded_during_verification() {
    // `fracta` is authored `generis` but allocates; it must report its own E1809,
    // while `voca` calling `fracta` directly must not receive a downgraded E1810.
    let errors = assert_has_only_id_la(
        r#"
functio fracta(numerus n) generis → textus { redde "alloc=§"(n) }
functio voca(numerus n) generis → textus { redde fracta(n) }
"#,
        DiagnosticId::StaticAllocationForbidden,
    );
    assert_eq!(allocation_families(&errors), vec!["textus"]);
}

#[test]
fn unlabeled_pure_wrapper_respects_imported_signature_only() {
    for is_pure in [false, true] {
        let callable = InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: vec![],
            tensor_edge_policy_requirements: vec![],
            params: vec![],
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
            err: None,
            is_async: false,
            is_generator: false,
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure,
            is_readonly: false,
            is_static: false,
        };
        let mut interface = FileInterface::new();
        interface.insert(FileExport {
            name: "auxilium".into(),
            kind: FileExportKind::Function(callable),
        });
        let fixture = analyze_source_with_import_contract_la(
            r#"
importa ex "./lib" sit lib
functio media() → numerus { redde lib.auxilium() }
functio voca() purus → numerus { redde media() }
"#,
            BTreeMap::from([(
                "lib".into(),
                BTreeMap::from([("auxilium".into(), VisibilityTier::Public)]),
            )]),
            BTreeMap::from([("lib".into(), interface)]),
        );
        let errors: Vec<_> = fixture
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .collect();
        assert_eq!(errors.len(), usize::from(!is_pure), "{errors:?}");
        if !is_pure {
            assert!(has_id(errors[0], DiagnosticId::PureImpureCallForbidden));
        }
    }
}

#[test]
fn allocating_intrinsic_methods_and_read_line_are_rejected_in_static() {
    let errors = assert_has_only_id_la(
        r#"
functio f1(textus s) generis → textus { redde s.recide() }
functio f2(lista<numerus, magnitudo 4> xs) generis → lista<numerus> { redde xs.ordinata() }
functio f3(tabula<textus, numerus> m) generis → lista<textus> { redde m.claves() }
functio f4() generis → textus ∪ nihil { redde lege }
"#,
        DiagnosticId::StaticAllocationForbidden,
    );
    assert_eq!(errors.len(), 4, "got: {errors:?}");

    // Non-allocating intrinsic methods remain accepted in `generis`.
    assert_accepts_la(
        r#"
functio ok_reads(textus s, lista<numerus, magnitudo 4> xs, matrix<f64, [2, 2]> m) generis → numerus {
    sit matrix<f64, [2, 2]> m2 ← m.transpose()
    redde s.longitudo() + xs.longitudo() + (m2.longitudo() ↦ numerus)
}
functio ok_append(varia lista<numerus, magnitudo 4> xs) generis {
    fac { xs.appende(1) } cape err {}
}
"#,
    );

    // An unlabeled wrapper calling an allocating intrinsic settles non-static so a `generis`
    // caller calling it gets `StaticCallForbidden`.
    let wrapper_errors = assert_has_only_id_la(
        r#"
functio wrapper(textus s) → textus { redde s.recide() }
functio caller(textus s) generis → textus { redde wrapper(s) }
"#,
        DiagnosticId::StaticCallForbidden,
    );
    assert_eq!(wrapper_errors.len(), 1, "got: {wrapper_errors:?}");
}

#[test]
fn settled_static_closures_tracks_authored_and_inferred_static_closures() {
    let fixture = analyze_source_la(
        r#"
functio usa() → numerus {
    sit numerus k ← 3
    sit (numerus) generis → numerus f_authored ← functio (numerus x) generis → numerus ∴ x * 2
    sit (numerus) → numerus f_inferred ← functio (numerus x) → numerus ∴ x + 1
    sit (numerus) captura → numerus f_capturing ← functio (numerus x) captura → numerus ∴ x + k
    sit (textus) → textus f_allocating ← functio (textus s) → textus ∴ s.recide()
    sit textus ignored ← f_allocating("a")
    redde f_authored(1) + f_inferred(2) + f_capturing(3) + ignored.longitudo()
}
"#,
    );
    let errors: Vec<_> = fixture
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .collect();
    assert!(
        errors.is_empty(),
        "expected clean analysis, got: {errors:?}"
    );
    let static_closures = settled_static_closures(&fixture.callable_discipline);
    assert_eq!(
        static_closures.len(),
        2,
        "expected exactly authored + inferred static closures, got: {static_closures:?}"
    );
}

fn analyze_en(source: &str) -> crate::test_support::AnalyzedFixture {
    let mut config = crate::PassConfig::base();
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    crate::test_support::analyze_source_with_config(source, config)
}

#[test]
fn higher_order_coercion_admits_unlabeled_closures_and_same_module_fns() {
    let fixture = analyze_en(
        r#"
type PureOp = (f32) pure static → f32

class BoxedOp {
    let (f32) pure static → f32 op
}

fn leaf(f32 x) → f32 {
    return x + 1.0
}

fn inc(f32 x) → f32 {
    return leaf(x)
}

fn apply((f32) pure static → f32 f, f32 x) pure static → f32 {
    return f(x)
}

fn pick_fn(bool flag) → (f32) pure static → f32 {
    if flag {
        return inc
    }
    return fn (f32 x) → f32 ∴ x + 2.0
}

fn run_capture(() capture pure → int f) → int {
    return f()
}

fn use_all(f32 x) → f32 {
    let (f32) pure static → f32 b1 ← inc
    let (f32) pure static → f32 b2 ← fn (f32 y) → f32 ∴ y + 3.0
    let (f32) pure static → f32 b3 ← fn (f32 y) pure → f32 ∴ y + 4.0
    let (f32) pure static → f32 b4 ← fn (f32 y) static → f32 ∴ y + 5.0
    mut (f32) pure static → f32 m ← inc
    m ← fn (f32 y) → f32 ∴ y + 6.0
    let BoxedOp h1 ← BoxedOp { op ← inc }
    let BoxedOp h2 ← BoxedOp { op ← fn (f32 y) → f32 ∴ y + 7.0 }
    let PureOp ∪ none maybe ← inc
    let int bias ← 10
    let int cap ← run_capture(fn () capture → int ∴ bias + 1)
    let f32 chosen ← pick_fn(true)(x)
    let f32 maybe_val ← maybe ⊨ none ✓ 0.0 ✗ 1.0
    return apply(inc, x)
        + apply(fn (f32 y) → f32 ∴ y + 1.0, x)
        + b1(x) + b2(x) + b3(x) + b4(x) + m(x)
        + h1.op(x) + h2.op(x)
        + chosen + (cap ↦ f32) + maybe_val
}
"#,
    );
    let errors: Vec<_> = fixture
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .collect();
    assert!(
        errors.is_empty(),
        "expected clean analysis, got: {errors:?}"
    );
}

#[test]
fn unannotated_mut_binding_keeps_plain_function_type_and_refuses_pure_static_slots() {
    // Reassigning an unannotated `mut` closure binding to an impure/allocating callable stays valid.
    let ok = analyze_en(
        r#"
fn noisy(int x) → int {
    print x
    return x
}

fn check() → int {
    mut _ f ← fn (int x) → int ∴ x + 1
    f ← noisy
    return f(4)
}
"#,
    );
    let errors: Vec<_> = ok.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(
        errors.is_empty(),
        "expected clean analysis, got: {errors:?}"
    );

    // Passing that unannotated `mut` binding (or a plain parameter) into a `pure`/`static` slot is rejected.
    for source in [
        r#"
fn apply_static((int) static → int f, int x) → int { return f(x) }
fn bad() → int {
    mut _ f ← fn (int x) → int ∴ x + 1
    return apply_static(f, 1)
}
"#,
        r#"
fn apply_pure((int) pure → int f, int x) → int { return f(x) }
fn bad((int) → int p) → int {
    return apply_pure(p, 1)
}
"#,
    ] {
        let fixture = analyze_en(source);
        assert!(
            fixture
                .diagnostics
                .iter()
                .any(|d| d.is_error()
                    && d.diagnostic_id == Some(DiagnosticId::ExpressionTypeMismatch)),
            "expected ExpressionTypeMismatch for:\n{source}\ngot: {:?}",
            fixture.diagnostics
        );
    }
}

#[test]
fn higher_order_coercion_rejects_impure_allocating_mutating_capture_and_readonly() {
    // Impure closure/fn and allocating closure/fn are rejected when coerced.
    for source in [
        r#"
fn apply_pure((f32) pure → f32 f, f32 x) → f32 { return f(x) }
fn noisy(f32 x) → f32 { print x return x }
fn bad(f32 x) → f32 { return apply_pure(noisy, x) }
"#,
        r#"
fn apply_pure((f32) pure → f32 f, f32 x) → f32 { return f(x) }
fn bad(f32 x) → f32 { return apply_pure(fn (f32 y) → f32 { print y return y }, x) }
"#,
        r#"
fn apply_static((string) static → string f, string s) → string { return f(s) }
fn alloc(string s) → string { return s.trim() }
fn bad(string s) → string { return apply_static(alloc, s) }
"#,
        r#"
fn apply_static((string) static → string f, string s) → string { return f(s) }
fn bad(string s) → string { return apply_static(fn (string t) → string ∴ t.trim(), s) }
"#,
        // `readonly` is explicit-only and never inferred on unlabeled closures.
        r#"
fn apply_ro(() capture readonly → int f) → int { return f() }
fn bad(int x) → int { return apply_ro(fn () capture → int ∴ x + 1) }
"#,
    ] {
        let fixture = analyze_en(source);
        assert!(
            fixture
                .diagnostics
                .iter()
                .any(|d| d.is_error()
                    && d.diagnostic_id == Some(DiagnosticId::ExpressionTypeMismatch)),
            "expected ExpressionTypeMismatch for:\n{source}\ngot: {:?}",
            fixture.diagnostics
        );
    }

    // Unlabeled capturing closure mutating outer binding is rejected when coerced to `capture pure`.
    let capture_mut = analyze_en(
        r#"
fn run_capture(() capture pure → int f) → int { return f() }
fn bad() → int {
    mut int x ← 1
    return run_capture(fn () capture → int { x ↑ return x })
}
"#,
    );
    assert!(
        capture_mut
            .diagnostics
            .iter()
            .any(|d| d.is_error()
                && d.diagnostic_id == Some(DiagnosticId::PureCaptureMutationForbidden)),
        "expected PureCaptureMutationForbidden, got: {:?}",
        capture_mut.diagnostics
    );
}

#[test]
fn higher_order_coercion_does_not_infer_across_imported_plain_functions() {
    let callable = InterfaceCallable {
        mutates_receiver: Some(false),
        type_params: vec![],
        tensor_edge_policy_requirements: vec![],
        params: vec![],
        ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
        err: None,
        is_async: false,
        is_generator: false,
        eligibility: None,
        device: None,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "auxilium".into(),
        kind: FileExportKind::Function(callable),
    });
    let fixture = analyze_source_with_import_contract_la(
        r#"
importa ex "./lib" sit { auxilium }
functio applica(() generis → numerus f) → numerus { redde f() }
functio mala() → numerus { redde applica(auxilium) }
"#,
        BTreeMap::from([(
            "lib".into(),
            BTreeMap::from([("auxilium".into(), VisibilityTier::Public)]),
        )]),
        BTreeMap::from([("lib".into(), interface)]),
    );
    assert!(
        fixture
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::ExpressionTypeMismatch)),
        "expected imported plain fn to be rejected, got: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn do_block_static_scope() {
    for source in [
        "incipit { fac generis { sit textus s ← \"salve §\"(1) } }",
        "incipit { itera ∞ { fac generis { sit textus s ← \"salve §\"(1) } rumpe } }",
        "incipit { fac generis { fac purus { sit textus s ← \"salve §\"(1) } } }",
    ] {
        assert_has_only_id_la(source, DiagnosticId::StaticAllocationForbidden);
    }
    assert_accepts_la("incipit { fac generis { sit textus s ← \"salve\" } }");
    assert_accepts_la("incipit { fac generis { tacet } sit textus s ← \"salve §\"(1) }");
    assert_accepts_la(
        "incipit { fac generis { sit (numerus) → textus f ← functio (numerus n) → textus ∴ \"salve §\"(n) } }",
    );
}

fn assert_has_only_id_en(source: &str, expected: DiagnosticId) -> Vec<SemanticError> {
    let fixture = analyze_en(source);
    let errors: Vec<_> = fixture
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .cloned()
        .collect();
    assert!(
        !errors.is_empty() && errors.iter().all(|d| has_id(d, expected)),
        "expected only {expected:?} for:\n{source}\ngot: {errors:?}"
    );
    errors
}

fn assert_accepts_en(source: &str) {
    let fixture = analyze_en(source);
    let errors: Vec<_> = fixture
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .collect();
    assert!(
        errors.is_empty(),
        "expected clean analysis for:\n{source}\ngot: {errors:?}"
    );
}

#[test]
fn static_rejects_class_tensor_sparse_and_pages_construction() {
    // Class construction (explicit, default/empty, `from` copy-update, `copy`)
    for source in [
        "class Box { let int x }\nfn mk(int v) static → Box { return Box { x ← v } }",
        "class Box { let int x = 1 }\nfn mk() static → Box { return Box {} }",
        "class Box { let int x }\nfn mk(Box orig) static → Box { return Box { x = 2 } from orig }",
        "class Box { let int x }\nfn mk(Box orig) static → Box { let Box dup ← copy orig\n return dup }",
    ] {
        let errors = assert_has_only_id_en(source, DiagnosticId::StaticAllocationForbidden);
        assert_eq!(allocation_families(&errors), vec!["genus"], "{source}");
    }

    // Host tensor construction (zero-init `{}`, long-form `{}`, empty, conversion, binary op, intrinsic, copy)
    for source in [
        "fn mk() static → tf32[4] { return tf32[4] {} }",
        "fn mk() static → tensor<f32, [4]> { return tensor<f32, [4]> {} }",
        "fn mk() static → tf32[4] { return empty }",
        "fn mk(list<f32, size 4> xs) static → tf32[4] { return xs ↦ tf32[4] }",
        "fn mk(tf32[4] a, tf32[4] b) static → tf32[4] { return a + b }",
        "fn mk(tf32[4] t) static → tf32[4] { return t.exp() }",
        "fn mk(tf32[4] t) static → tf32[4] { return t.materialize() }",
        "fn mk(tf32[4] t) static → tf32[4] { let tf32[4] dup ← copy t\n return dup }",
    ] {
        let errors = assert_has_only_id_en(source, DiagnosticId::StaticAllocationForbidden);
        assert_eq!(allocation_families(&errors), vec!["tensor"], "{source}");
    }

    // Sparse tensor construction (empty, conversion, mutating set, copy, densify -> tensor)
    for (source, expected_family) in [
        (
            "fn mk() static → sparse<f32, [4]> { return empty }",
            "sparsa",
        ),
        (
            "fn mk(tf32[4] t) static → sparse<f32, [4]> { return t ↦ sparse<f32, [4]> }",
            "sparsa",
        ),
        (
            "fn mk(mut sparse<f32, [4]> s) static { let list<int, size 1> idx ← [0]\n s.set(idx, 1.0) }",
            "sparsa",
        ),
        (
            "fn mk(sparse<f32, [4]> s) static → sparse<f32, [4]> { let sparse<f32, [4]> dup ← copy s\n return dup }",
            "sparsa",
        ),
        (
            "fn mk(sparse<f32, [4]> s) static → tf32[4] { return s.densify() }",
            "tensor",
        ),
    ] {
        let errors = assert_has_only_id_en(source, DiagnosticId::StaticAllocationForbidden);
        assert_eq!(
            allocation_families(&errors),
            vec![expected_family],
            "{source}"
        );
    }

    // `pages[N]` construction (conversions, bitwise ops, unary not, copy)
    for source in [
        "fn mk(list<words[32], [32]> ws) static → pages[1] { return ws ↦ pages[1] }",
        "fn mk(ref pages[1] p) static → pages[1] { return p ↦ pages[1] }",
        "fn mk(pages[1] a, pages[1] b) static → pages[1] { return a ∧ b }",
        "fn mk(pages[1] a) static → pages[1] { return ∼a }",
        "fn mk(pages[1] a) static → pages[1] { let pages[1] dup ← copy a\n return dup }",
    ] {
        let errors = assert_has_only_id_en(source, DiagnosticId::StaticAllocationForbidden);
        assert_eq!(allocation_families(&errors), vec!["paginae"], "{source}");
    }

    // Unlabeled functions constructing these types settle non-static (static callers get E1810).
    for source in [
        "class Box { let int x }\nfn mk(int v) → Box { return Box { x ← v } }\nfn caller(int v) static → Box { return mk(v) }",
        "fn mk() → tf32[4] { return tf32[4] {} }\nfn caller() static → tf32[4] { return mk() }",
        "fn mk() → sparse<f32, [4]> { return empty }\nfn caller() static → sparse<f32, [4]> { return mk() }",
        "fn mk(list<words[32], [32]> ws) → pages[1] { return ws ↦ pages[1] }\nfn caller(list<words[32], [32]> ws) static → pages[1] { return mk(ws) }",
    ] {
        assert_has_only_id_en(source, DiagnosticId::StaticCallForbidden);
    }
}

#[test]
fn static_allows_bare_string_literals_value_records_and_non_allocating_reads() {
    assert_accepts_en(
        r#"
class Box {
    mut int x
}

fn bare_return() static → string {
    return "hi"
}

fn bare_local() static → string {
    let string s ← "hi"
    return s
}

fn bare_optional(bool flag) static → string ∪ none {
    if flag {
        return "hi"
    }
    return null
}

fn unlabeled_literal() → string {
    return "hi"
}

fn call_inferred_literal() static → string {
    return unlabeled_literal()
}

fn value_types_and_reads(
    mut Box b,
    mut tf32[4] t,
    sparse<f32, [4]> sp,
    ref pages[1] pg
) static → f32 {
    let record<a: int, b: f32> rec ← record<a: int, b: f32> { a = b.x, b = 1.0 }
    let vf32[4] vec ← vf32[4] {}
    let matrix<f32, [2, 2]> mat ← matrix<f32, [2, 2]> {}
    let string[2] bounded_s ← "hi"
    let list<int, size 4> bounded_l ← [1, 2]
    let list<int, size 1> idx ← [0]
    b.x ← rec.a + bounded_s.length() + bounded_l.length() + sp.count_nonzero()
    t[0] ← vec[0] + mat[[0, 0]] + sp.get(idx)
    let b32 word ← pg[0][0]
    let bool same ← word ≡ word
    if same {
        return t[0]
    }
    return 0.0
}
"#,
    );
}

#[test]
fn static_admits_borrowed_class_in_stack_aggregates_but_rejects_constructing_it() {
    assert_accepts_en(
        r#"
class Cell {
    mut int value
}

class Box {
    let Cell child
}

fn wrapped(Box input) static → record<item: Cell> {
    return record<item: Cell> { item = input.child }
}

fn wrap_bounded(Cell input) static → list<Cell, size 2> {
    return [input, input]
}

fn wrap_tuple(Cell input) static → tuple<int, Cell> {
    return [1, input]
}

fn wrap_optional(Cell input, bool flag) static → Cell ∪ none {
    if flag {
        return input
    }
    return null
}
"#,
    );

    let errors = assert_has_only_id_en(
        r#"
class Cell {
    mut int value
}

fn alloc_inside_record() static → record<item: Cell> {
    return record<item: Cell> { item = Cell { value = 1 } }
}

fn copy_record_with_class(record<item: Cell> r) static → record<item: Cell> {
    let record<item: Cell> dup ← copy r
    return dup
}
"#,
        DiagnosticId::StaticAllocationForbidden,
    );
    assert_eq!(allocation_families(&errors), vec!["genus", "genus"]);
}

#[test]
fn do_block_static_rejects_call_and_capture() {
    assert_has_only_id_la(
        "functio voca((numerus) → numerus f) → vacuum { fac generis { sit numerus x ← f(1) } }",
        DiagnosticId::StaticCallForbidden,
    );
    assert_has_only_id_la(
        "incipit { sit numerus x ← 1 fac generis { sit () captura → numerus f ← functio () captura → numerus ∴ x } }",
        DiagnosticId::StaticCaptureForbidden,
    );
}
