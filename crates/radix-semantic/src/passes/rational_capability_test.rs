//! Rational capability checks over source and existing pass-level fixtures.
use crate::test_support::analyze_source_la;
use radix_diagnostics::DiagnosticId;
use radix_hir::{DefId, HirItemKind, HirStatementKind};
use radix_types::{IndexExpr, Type};

fn install(f: &mut crate::test_support::AnalyzedFixture, site: &str, nested: bool) {
    let rational = f.result.types.rational();
    let alias = f.result.types.intern(Type::Alias(DefId(99999), rational));
    let ty = if nested {
        f.result.types.option(alias)
    } else {
        rational
    };
    let hir = f.result.hir.as_mut().unwrap();
    let function = hir
        .items
        .iter_mut()
        .find_map(|item| match &mut item.kind {
            HirItemKind::Function(fun) => Some(fun),
            _ => None,
        })
        .unwrap();
    match site {
        "parameter" => function.params[0].ty = ty,
        "return" => function.ret_ty = Some(ty),
        "local" => {
            let local = function
                .body
                .as_mut()
                .unwrap()
                .statements
                .iter_mut()
                .find_map(|s| match &mut s.kind {
                    HirStatementKind::Local(l) => Some(l),
                    _ => None,
                })
                .unwrap();
            local.ty = Some(ty);
        }
        _ => unreachable!(),
    }
}

#[test]
fn rational_capability_kernel_sites_are_named() {
    let source = "@ nucleum\nfunctio k(i32 x) → i32 { sit i32 y ← 1\n redde x }\n";
    for site in ["parameter", "return", "local"] {
        for nested in [false, true] {
            let mut f = analyze_source_la(source);
            assert!(f.is_ok(), "{:?}", f.diagnostics);
            install(&mut f, site, nested);
            let report = super::kernel_legality::check(
                f.result.hir.as_ref().unwrap(),
                &f.result.resolver,
                &f.result.types,
                &f.interner,
                &f.result.tensor_edge_policies,
            );
            assert!(
                report
                    .errors
                    .iter()
                    .any(|e| e.diagnostic_id == Some(DiagnosticId::KernelHostType)
                        && e.args
                            .iter()
                            .any(|a| a.name == "family" && a.value == "rational")),
                "{site} {nested}: {:?}",
                report.errors
            );
        }
    }
}

#[test]
fn rational_capability_air_sites_are_named() {
    let source = "@ radix lane \"air\"\nfunctio k(i32 x) → i32 { sit i32 y ← 1\n redde x }\n";
    for site in ["parameter", "return", "local"] {
        for nested in [false, true] {
            let mut f = analyze_source_la(source);
            assert!(f.is_ok(), "{:?}", f.diagnostics);
            install(&mut f, site, nested);
            let r = &mut f.result;
            let errors = super::air_purity::check(
                r.hir.as_mut().unwrap(),
                &mut r.radix_lanes,
                &mut f.interner,
                &r.types,
            )
            .unwrap_err();
            assert!(
                errors
                    .iter()
                    .any(|e| e.diagnostic_id == Some(DiagnosticId::AirRational)
                        && e.args.iter().any(|a| a.name == "lane" && a.value == "air")),
                "{site} {nested}: {errors:?}"
            );
        }
    }
}

#[test]
fn rational_capability_shaped_elements_and_host_list() {
    for family in 0..4 {
        let mut f = analyze_source_la("functio k(i32 x) → i32 { redde x }\n");
        let r = &mut f.result;
        let rational = r.types.rational();
        let alias = r.types.intern(Type::Alias(DefId(99999), rational));
        let shape = r.types.intern_index(IndexExpr::Literal(2));
        let shaped = r.types.intern(match family {
            0 => Type::Tensor(alias, shape),
            1 => Type::Vector(alias, shape),
            2 => Type::Matrix(alias, shape),
            _ => Type::Sparse(alias, shape),
        });
        let function = r
            .hir
            .as_mut()
            .unwrap()
            .items
            .iter_mut()
            .find_map(|i| match &mut i.kind {
                HirItemKind::Function(f) => Some(f),
                _ => None,
            })
            .unwrap();
        function.ret_ty = Some(shaped);
        let errors =
            super::typecheck::typecheck(r.hir.as_mut().unwrap(), &r.resolver, &mut r.types)
                .unwrap_err();
        assert!(
            errors
                .iter()
                .any(|e| e.diagnostic_id == Some(DiagnosticId::TensorElementRational)),
            "{family}: {errors:?}"
        );
    }
    let mut f = analyze_source_la("functio k(i32 x) → i32 { redde 1 }\n");
    let r = &mut f.result;
    let rational = r.types.rational();
    let list = r.types.array(rational);
    let function = r
        .hir
        .as_mut()
        .unwrap()
        .items
        .iter_mut()
        .find_map(|i| match &mut i.kind {
            HirItemKind::Function(f) => Some(f),
            _ => None,
        })
        .unwrap();
    function.params[0].ty = list;
    let result = super::typecheck::typecheck(r.hir.as_mut().unwrap(), &r.resolver, &mut r.types);
    assert!(result.is_ok(), "{result:?}");
}

#[test]
fn rational_capability_nominal_and_alias_nesting() {
    for air in [false, true] {
        let annotation = if air {
            "@ radix lane \"air\""
        } else {
            "@ nucleum"
        };
        let source = format!(
            "genus Wrap {{ varia i32 field }}\n{annotation}\nfunctio k(Wrap x) → i32 {{ redde 1 }}\n"
        );
        let mut f = analyze_source_la(&source);
        assert!(f.result.hir.is_some(), "{:?}", f.diagnostics);
        let rational = f.result.types.rational();
        let alias = f.result.types.intern(Type::Alias(DefId(99999), rational));
        for item in &mut f.result.hir.as_mut().unwrap().items {
            if let HirItemKind::Struct(s) = &mut item.kind {
                s.fields[0].ty = alias;
            }
        }
        if air {
            let r = &mut f.result;
            let errors = super::air_purity::check(
                r.hir.as_mut().unwrap(),
                &mut r.radix_lanes,
                &mut f.interner,
                &r.types,
            )
            .unwrap_err();
            assert!(
                errors
                    .iter()
                    .any(|e| e.diagnostic_id == Some(DiagnosticId::AirRational)),
                "{errors:?}"
            );
        } else {
            let r = &f.result;
            let report = super::kernel_legality::check(
                r.hir.as_ref().unwrap(),
                &r.resolver,
                &r.types,
                &f.interner,
                &r.tensor_edge_policies,
            );
            assert!(
                report
                    .errors
                    .iter()
                    .any(|e| e.diagnostic_id == Some(DiagnosticId::KernelHostType)
                        && e.args
                            .iter()
                            .any(|a| a.name == "family" && a.value == "rational")),
                "{:?}",
                report.errors
            );
        }
    }
}

#[test]
fn rational_capability_nominal_element_is_rejected() {
    let mut f =
        analyze_source_la("genus Wrap { varia i32 field }\nfunctio k(i32 x) → i32 { redde 1 }\n");
    let r = &mut f.result;
    let rational = r.types.rational();
    let alias = r.types.intern(Type::Alias(DefId(99999), rational));
    let hir = r.hir.as_mut().unwrap();
    let mut def = None;
    for item in &mut hir.items {
        if let HirItemKind::Struct(s) = &mut item.kind {
            s.fields[0].ty = alias;
            def = Some(item.def_id);
        }
    }
    let nominal = r.types.intern(Type::Struct(def.unwrap()));
    let shape = r.types.intern_index(IndexExpr::Literal(2));
    let shaped = r.types.intern(Type::Tensor(nominal, shape));
    let function = hir
        .items
        .iter_mut()
        .find_map(|i| match &mut i.kind {
            HirItemKind::Function(f) => Some(f),
            _ => None,
        })
        .unwrap();
    function.ret_ty = Some(shaped);
    let errors = super::typecheck::typecheck(hir, &r.resolver, &mut r.types).unwrap_err();
    assert!(
        errors
            .iter()
            .any(|e| e.diagnostic_id == Some(DiagnosticId::TensorElementRational)),
        "{errors:?}"
    );
}

#[test]
fn rational_capability_source_pipeline() {
    let mut failures = Vec::new();
    for (annotation, expected) in [
        ("@ nucleum", DiagnosticId::KernelHostType),
        ("@ radix lane \"air\"", DiagnosticId::AirRational),
    ] {
        for (declarations, ty) in [
            ("", "rationalis"),
            ("typus R = rationalis\n", "R"),
            ("typus R = rationalis\ntypus S = R ∪ nihil\n", "S"),
            ("genus Wrap { varia rationalis field }\n", "Wrap"),
            ("genus Wrap<T> { varia T field }\n", "Wrap<rationalis>"),
        ] {
            let source =
                format!("{declarations}{annotation}\nfunctio k({ty} x) → i32 {{ redde 1 }}\n");
            let f = analyze_source_la(&source);
            if !f
                .diagnostics
                .iter()
                .any(|e| e.diagnostic_id == Some(expected))
            {
                failures.push(format!("{source}: {:?}", f.diagnostics));
            }
        }
    }
    let source =
        "@ nucleum\nfunctio k(rationalis x) → rationalis { sit rationalis y ← x\n redde y }\n";
    let f = analyze_source_la(source);
    for site in ["parameter", "return", "local"] {
        if !f.diagnostics.iter().any(|e| {
            e.diagnostic_id == Some(DiagnosticId::KernelHostType)
                && e.args
                    .iter()
                    .any(|a| a.name == "family" && a.value == "rational")
                && e.args.iter().any(|a| a.name == "site" && a.value == site)
        }) {
            failures.push(format!("{site}: {:?}", f.diagnostics));
        }
    }
    let source = "@ radix lane \"air\"\nfunctio k(rationalis x) → rationalis { sit rationalis y ← x\n redde y }\n";
    let f = analyze_source_la(source);
    let air_errors = f
        .diagnostics
        .iter()
        .filter(|e| {
            e.diagnostic_id == Some(DiagnosticId::AirRational)
                && e.args.iter().any(|a| a.name == "lane" && a.value == "air")
        })
        .count();
    if air_errors < 3 {
        failures.push(format!(
            "AIR parameter, return and local: {:?}",
            f.diagnostics
        ));
    }
    for family in ["tensor", "vector", "matrix", "sparsa"] {
        for (declarations, element) in [
            ("", "rationalis"),
            ("typus R = rationalis\n", "R"),
            ("genus Wrap { varia rationalis field }\n", "Wrap"),
        ] {
            let shape = if family == "matrix" { "[2, 2]" } else { "[2]" };
            let source = format!(
                "{declarations}functio k({family}<{element}, {shape}> x) → i32 {{ redde 1 }}\n"
            );
            let f = analyze_source_la(&source);
            let expected = if family == "sparsa" && element == "Wrap" {
                DiagnosticId::SparsaElementNotNumeric
            } else {
                DiagnosticId::TensorElementRational
            };
            if !f
                .diagnostics
                .iter()
                .any(|e| e.diagnostic_id == Some(expected))
            {
                failures.push(format!("{source}: {:?}", f.diagnostics));
            }
        }
    }
    for source in [
        "functio k(lista<rationalis> x) → i32 { redde 1 }\n",
        "typus R = rationalis\nfunctio k(lista<R> x) → i32 { redde 1 }\n",
        "genus Wrap { varia rationalis field }\nfunctio k(Wrap x) → i32 { redde 1 }\n",
    ] {
        let f = analyze_source_la(source);
        if !f.is_ok() {
            failures.push(format!("{source}: {:?}", f.diagnostics));
        }
    }
    // Imported generic fields are instantiated in the consumer, even though the
    // portable interface itself cannot carry a concrete rational type.
    {
        use crate::file_interface::{
            FileExport, FileExportKind, FileInterface, InterfaceGenericParam,
            InterfaceStructExport, InterfaceStructField, InterfaceTypeSnapshot,
        };
        use crate::passes::visibility_annotation::VisibilityTier;
        use crate::test_support::analyze_source_with_import_contract_la;
        use std::collections::BTreeMap;

        let mut interface = FileInterface::new();
        interface.insert(FileExport {
            name: "Wrap".into(),
            kind: FileExportKind::Struct(InterfaceStructExport {
                is_json: false,
                implements: vec![],
                params: vec![InterfaceGenericParam::new(
                    "T",
                    radix_syntax::GenericParamKind::Type,
                )],
                name: "Wrap".into(),
                fields: vec![InterfaceStructField {
                    name: "field".into(),
                    ty: InterfaceTypeSnapshot::Param("T".into()),
                    optional: false,
                    required: true,
                    default: None,
                    modifier: None,
                    visibility: radix_syntax::MemberVisibility::Public,
                }],
                methods: vec![],
                annotation_contract: None,
            }),
        });
        for (annotation, ty, expected) in [
            (
                "@ nucleum",
                "lib.Wrap<rationalis>",
                Some(DiagnosticId::KernelHostType),
            ),
            (
                concat!("@ radix ", "lane \"air\""),
                "lib.Wrap<rationalis>",
                Some(DiagnosticId::AirRational),
            ),
            (
                "",
                "tensor<lib.Wrap<rationalis>, [2]>",
                Some(DiagnosticId::TensorElementRational),
            ),
            ("", "lib.Wrap<rationalis>", None),
        ] {
            let source = format!(
                "importa ex \"./lib\" sit lib\n{annotation}\nfunctio k({ty} x) → i32 {{ redde 1 }}\n"
            );
            let f = analyze_source_with_import_contract_la(
                &source,
                BTreeMap::from([(
                    "lib".into(),
                    BTreeMap::from([("Wrap".into(), VisibilityTier::Public)]),
                )]),
                BTreeMap::from([("lib".into(), interface.clone())]),
            );
            if let Some(id) = expected {
                if !f.diagnostics.iter().any(|e| e.diagnostic_id == Some(id)) {
                    failures.push(format!("{source}: {:?}", f.diagnostics));
                }
            } else if !f.is_ok() {
                failures.push(format!("{source}: {:?}", f.diagnostics));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
