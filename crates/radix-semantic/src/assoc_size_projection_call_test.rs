use crate::{IndexExpr, Type, test_support};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind};
use radix_types::{ExplicitSize, GenericBindingSource, GenericWitness};

#[test]
fn assoc_size_projection_call_witness() {
    let source = "implendum Forma { fixum magnitudo D }\n\
        functio consume<T, magnitudo N>(tensor<T, [N]> x) {}\n\
        functio forward<M implet Forma>(tensor<f32, [M.D]> x) { sit signatus M ← 7
 consume<f32, magnitudo M.D>(x) }";
    let fixture = test_support::analyze_source_la(source);
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    #[derive(Default)]
    struct Calls(Vec<Vec<radix_types::TypeId>>);
    impl HirVisitor for Calls {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Call(_, args, _, _) = &expr.kind {
                self.0.push(args.clone());
            }
            walk_expr(self, expr);
        }
    }
    let mut calls = Calls::default();
    calls.visit_program(fixture.hir.as_ref().unwrap());
    let args = &calls.0[0];
    assert_eq!(args.len(), 2);
    let Type::Param(marked) = fixture.types.get(args[1]) else {
        panic!("{:?}", fixture.types.get(args[1]))
    };
    let Some(ExplicitSize::Name(inner)) =
        radix_types::parse_explicit_size(fixture.interner.resolve(*marked))
    else {
        panic!()
    };
    assert_eq!(radix_types::parse_assoc_size(inner), Some(("M", "D")));
    let binding = fixture
        .types
        .resolved_generic_calls
        .iter()
        .flat_map(|row| &row.bindings)
        .find(|binding| fixture.interner.resolve(binding.name) == "N")
        .unwrap();
    assert_eq!(binding.source, GenericBindingSource::Explicit);
    let GenericWitness::Size(index) = binding.witness else {
        panic!("{:?}", binding.witness)
    };
    let IndexExpr::Param(symbol) = fixture.types.get_index(index) else {
        panic!("{:?}", fixture.types.get_index(index))
    };
    assert_eq!(fixture.interner.resolve(*symbol), inner);
    let forward = fixture
        .hir
        .as_ref()
        .unwrap()
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(f)
                if fixture.interner.resolve(f.name) == "forward" =>
            {
                Some(f)
            }
            _ => None,
        })
        .unwrap();
    let Type::Tensor(_, shape) = fixture.types.get(forward.params[0].ty) else {
        panic!()
    };
    let IndexExpr::Tuple(dims) = fixture.types.get_index(*shape) else {
        panic!()
    };
    let IndexExpr::Param(extent_symbol) = fixture.types.get_index(dims[0]) else {
        panic!()
    };
    assert_eq!(extent_symbol, symbol);
    assert!(fixture.shape_obligations.call_size_bindings.is_empty());
    assoc_size_projection_call_diagnostics();
}

fn assoc_size_projection_call_diagnostics() {
    use radix_diagnostics::DiagnosticId;
    for (source, id) in [
        ("functio consume<magnitudo N>() {} functio f<M>() { sit signatus M ← 7
 consume<magnitudo M.D>() }", DiagnosticId::AssocSizeParamUnbounded),
        ("implendum A {} functio consume<magnitudo N>() {} functio f<M implet A>() { sit signatus M ← 7
 consume<magnitudo M.D>() }", DiagnosticId::AssocSizeMemberUnknown),
    ] {
        let fixture = test_support::analyze_source_la(source);
        let error = fixture.diagnostics.iter().find(|e| e.diagnostic_id == Some(id)).unwrap_or_else(|| panic!("{:?}", fixture.diagnostics));
        assert_eq!(&source[error.span.start as usize..error.span.end as usize], "M.D");
        assert!(error.args.iter().any(|a| a.name == "base" && a.value == "M"));
        assert!(error.args.iter().any(|a| a.name == "member" && a.value == "D"));
    }
}

#[test]
fn assoc_size_projection_unmarked_call() {
    use radix_diagnostics::DiagnosticId;
    let decl = "implendum Forma { fixum magnitudo D }\n\
        functio consume<magnitudo N>(tensor<f32, [N]> x) {}\n";
    for (arg, marked) in [("M.D", false), ("magnitudo M.D", true)] {
        let source = format!(
            "{decl}functio forward<M implet Forma>(tensor<f32, [M.D]> x) {{ consume<{arg}>(x) }}"
        );
        let fixture = test_support::analyze_source_la(&source);
        if marked {
            assert!(fixture.success(), "{:?}", fixture.diagnostics);
        } else {
            let errors: Vec<_> = fixture
                .diagnostics
                .iter()
                .filter(|d| d.diagnostic_id == Some(DiagnosticId::SizeMarkerRequired))
                .collect();
            assert_eq!(errors.len(), 1, "{:?}", fixture.diagnostics);
            assert_eq!(
                &source[errors[0].span.start as usize..errors[0].span.end as usize],
                "M.D"
            );
            assert_eq!(fixture.diagnostics.len(), 1, "{:?}", fixture.diagnostics);
        }
    }
}

#[test]
fn assoc_size_projection_call_controls() {
    use crate::file_interface::{FileExport, FileExportKind, FileInterface, InterfaceStructExport};
    use crate::passes::visibility_annotation::VisibilityTier;
    use radix_diagnostics::DiagnosticId;
    use std::collections::BTreeMap;
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "D".into(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            name: "D".into(),
            is_json: false,
            implements: vec![],
            params: vec![],
            fields: vec![],
            methods: vec![],
            annotation_contract: None,
        }),
    });
    let fixture = test_support::analyze_source_with_import_contract_la(
        "importa ex \"./lib\" M\nfunctio consume<T>() {} functio f() { consume<M.D>() }",
        BTreeMap::from([(
            "M".into(),
            BTreeMap::from([("D".into(), VisibilityTier::Public)]),
        )]),
        BTreeMap::from([("M".into(), interface)]),
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    for (source, id) in [
        (
            "functio consume<magnitudo N>() {} functio f() { consume<4>() }",
            DiagnosticId::SizeMarkerRequired,
        ),
        (
            "functio consume<T>() {} functio f() { consume<signatus, magnitudo 4>() }",
            DiagnosticId::SizeMarkerUnexpected,
        ),
    ] {
        let fixture = test_support::analyze_source_la(source);
        assert!(
            fixture
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(id)),
            "{:?}",
            fixture.diagnostics
        );
    }
}

#[test]
fn assoc_size_projection_call_infers_implements_param() {
    let fixture = test_support::analyze_source_la(
        "implendum Forma { fixum magnitudo D }\n\
         genus Fixed implet Forma { fixum magnitudo D = 3 }\n\
         functio f<M implet Forma>(tensor<f32, [M.D, 2]> x) {}\n\
         functio call(tensor<f32, [3, 2]> x) { f(x) }",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let call = fixture
        .types
        .resolved_generic_calls
        .iter()
        .find(|call| {
            call.bindings
                .iter()
                .any(|binding| fixture.interner.resolve(binding.name) == "M")
        })
        .expect("resolved call to f");
    assert_eq!(call.bindings.len(), 1, "{:?}", call.bindings);
    let binding = &call.bindings[0];
    assert_eq!(binding.source, GenericBindingSource::Inferred);
    let GenericWitness::Type(ty) = binding.witness else {
        panic!("{:?}", binding.witness)
    };
    let fixed = fixture
        .hir
        .as_ref()
        .unwrap()
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Struct(s) if fixture.interner.resolve(s.name) == "Fixed" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("Fixed declaration");
    assert!(
        matches!(fixture.types.get(ty), Type::Struct(id) if *id == fixed),
        "{:?}",
        fixture.types.get(ty)
    );
    use crate::passes::air_specialize::{
        AirSpecializationRequest, SpecializationSelector, specialize_checked,
    };
    let mut fixture = test_support::analyze_source_la(concat!(
        "implendum Forma { fixum magnitudo D } genus Fixed implet Forma { fixum magnitudo D = 3 } ",
        "@ radix lane \"air\" functio f<M implet Forma>(tensor<f32, [M.D]> x) → tensor<f32, [M.D]> { redde x } functio call(tensor<f32, [3]> x) → tensor<f32, [3]> { redde f(x) }"
    ));
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let binding = fixture
        .types
        .resolved_generic_calls
        .iter()
        .flat_map(|call| &call.bindings)
        .find(|b| fixture.interner.resolve(b.name) == "M")
        .unwrap()
        .clone();
    let result = &mut fixture.result;
    let mut hir = result.hir.take().unwrap();
    let template = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(f) if fixture.interner.resolve(f.name) == "f" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap();
    let request = AirSpecializationRequest {
        template,
        bindings: vec![binding],
    };
    let report = specialize_checked(
        &mut hir,
        &mut result.radix_lanes,
        &mut result.types,
        &mut fixture.interner,
        &[request],
        SpecializationSelector::AirLane,
        false,
        None,
        &result.resolver,
    );
    assert_eq!(report.instance_defs.len(), 1);
    let def = report.instance_defs[0].1;
    let function = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(f) if item.def_id == def => Some(f),
            _ => None,
        })
        .unwrap();
    let Type::Tensor(_, shape) = result.types.get(function.params[0].ty) else {
        panic!()
    };
    let IndexExpr::Tuple(dims) = result.types.get_index(*shape) else {
        panic!()
    };
    assert_eq!(
        radix_types::evaluate_index_dimension(dims[0], &result.types),
        Ok(Some(3))
    );
}

#[test]
fn assoc_size_projection_kernel_call_infers_implements_param() {
    let fixture = test_support::analyze_source_la(
        "implendum Forma { fixum magnitudo D }\n\
         genus Fixed implet Forma { fixum magnitudo D = 3 }\n\
         nucleum f<M implet Forma>(tensor<f32, [M.D]> x) {}\n\
         nucleum call(tensor<f32, [3]> x) { f(x) }",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let call = fixture
        .types
        .resolved_generic_calls
        .iter()
        .find(|call| {
            call.bindings
                .iter()
                .any(|binding| fixture.interner.resolve(binding.name) == "M")
        })
        .expect("resolved call to kernel f");
    assert_eq!(call.bindings.len(), 1, "{:?}", call.bindings);
    let binding = &call.bindings[0];
    assert_eq!(binding.source, GenericBindingSource::Inferred);
    let fixed = fixture
        .hir
        .as_ref()
        .unwrap()
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Struct(s) if fixture.interner.resolve(s.name) == "Fixed" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("Fixed declaration");
    assert!(
        matches!(binding.witness, GenericWitness::Type(ty) if matches!(fixture.types.get(ty), Type::Struct(id) if *id == fixed)),
        "{:?}",
        binding.witness
    );
}

#[test]
fn assoc_size_projection_call_intersection_filtering() {
    use radix_diagnostics::DiagnosticId;
    let declarations = "implendum Forma { fixum magnitudo D }\n\
        implendum Altera { fixum magnitudo E }\n\
        genus OnlyForma implet Forma { fixum magnitudo D = 3 }\n\
        genus Rejected implet Forma { fixum magnitudo D = 5 }\n\
        genus Both implet Forma, Altera { fixum magnitudo D = 3 fixum magnitudo E = 4 }\n\
        functio f<M implet Forma ∩ Altera>(tensor<f32, [M.D]> x) {}\n";
    let source = format!("{declarations} functio call(tensor<f32, [3]> x) {{ f(x) }}");
    let fixture = test_support::analyze_source_la(&source);
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let binding = fixture
        .types
        .resolved_generic_calls
        .iter()
        .flat_map(|c| &c.bindings)
        .find(|b| fixture.interner.resolve(b.name) == "M")
        .unwrap();
    assert_eq!(binding.source, GenericBindingSource::Inferred);
    let GenericWitness::Type(ty) = binding.witness else {
        panic!("{:?}", binding.witness)
    };
    let both = fixture
        .hir
        .as_ref()
        .unwrap()
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Struct(s) if fixture.interner.resolve(s.name) == "Both" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap();
    assert!(matches!(fixture.types.get(ty), Type::Struct(id) if *id == both));

    let source = format!("{declarations} functio call(tensor<f32, [5]> x) {{ f(x) }}");
    let fixture = test_support::analyze_source_la(&source);
    assert!(
        fixture.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(DiagnosticId::CannotInferSizeParam)
            && d.args.iter().any(|a| a.name == "param" && a.value == "M")),
        "{:?}",
        fixture.diagnostics
    );
}

#[test]
fn assoc_size_projection_call_selection_and_refusal() {
    use radix_diagnostics::DiagnosticId;
    let declarations = "implendum Forma { fixum magnitudo D fixum magnitudo E }\n\
        genus A implet Forma { fixum magnitudo D = 3 fixum magnitudo E = 4 }\n\
        genus B implet Forma { fixum magnitudo D = 3 fixum magnitudo E = 5 }\n\
        functio f<M implet Forma>(tensor<f32, [M.D]> x, tensor<f32, [M.E]> y) {}\n";
    for (call, success) in [("f(x, y)", true), ("f(x, z)", true), ("f(x, w)", false)] {
        let source = format!(
            "{declarations} functio call(tensor<f32, [3]> x, tensor<f32, [4]> y, tensor<f32, [5]> z, tensor<f32, [6]> w) {{ {call} }}"
        );
        let fixture = test_support::analyze_source_la(&source);
        assert_eq!(
            fixture.success(),
            success,
            "{call}: {:?}",
            fixture.diagnostics
        );
        if !success {
            assert!(
                fixture.diagnostics.iter().any(|d| d.diagnostic_id
                    == Some(DiagnosticId::CannotInferSizeParam)
                    && d.args.iter().any(|a| a.name == "param" && a.value == "M")),
                "{:?}",
                fixture.diagnostics
            );
        }
    }
    let source = "implendum Forma { fixum magnitudo D }\n\
        genus A implet Forma { fixum magnitudo D = 3 }\n\
        genus B implet Forma { fixum magnitudo D = 3 }\n\
        functio f<M implet Forma>(tensor<f32, [M.D]> x) {}\n\
        functio call(tensor<f32, [3]> x) { f(x) }";
    let fixture = test_support::analyze_source_la(source);
    assert!(
        fixture.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(DiagnosticId::CannotInferSizeParam)
            && d.args.iter().any(|a| a.name == "param" && a.value == "M")),
        "{:?}",
        fixture.diagnostics
    );
    let source = "implendum Forma { fixum magnitudo D }\n\
        genus A<magnitudo N> implet Forma { fixum magnitudo D = N }\n\
        functio f<M implet Forma>(tensor<f32, [M.D]> x) {}\n\
        functio call(tensor<f32, [3]> x) { f(x) }";
    let fixture = test_support::analyze_source_la(source);
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    {
        use crate::file_interface::{
            FileExport, FileExportKind, FileInterface, InterfaceAssocSizeSupply,
            InterfaceAssocSizeSupplyRow, InterfaceNominalExport, InterfaceNominalKind,
            InterfaceNominalType, InterfaceStructExport, InterfaceTypeSnapshot,
        };
        use crate::passes::visibility_annotation::VisibilityTier;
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
        interface.insert(FileExport {
            name: "Fixed".into(),
            kind: FileExportKind::Struct(InterfaceStructExport {
                name: "Fixed".into(),
                is_json: false,
                implements: vec![InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
                    kind: InterfaceNominalKind::Interface,
                    name: "Forma".into(),
                    identity: None,
                    kind_guessed: false,
                })],
                params: vec![],
                fields: vec![],
                methods: vec![],
                annotation_contract: None,
            }),
        });
        let producer = test_support::analyze_source_la(
            "implendum Forma { fixum magnitudo D } functio f<M implet Forma>(tensor<f32, [M.D]> x) {} ",
        );
        assert!(producer.success(), "{:?}", producer.diagnostics);
        let (def, function) = producer
            .hir
            .as_ref()
            .unwrap()
            .items
            .iter()
            .find_map(|item| match &item.kind {
                radix_hir::HirItemKind::Function(f) if producer.interner.resolve(f.name) == "f" => {
                    Some((item.def_id, f))
                }
                _ => None,
            })
            .unwrap();
        let sig = radix_types::FuncSig {
            type_params: producer
                .result
                .resolver
                .generic_param_descriptors(def)
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| radix_hir::HirTypeParam::descriptors(&function.type_params)),
            params: function
                .params
                .iter()
                .map(|p| radix_types::ParamType {
                    ty: p.ty,
                    mode: radix_types::SemanticParamMode::Owned,
                    optional: p.optional,
                    sponte: p.sponte,
                })
                .collect(),
            ret: function.ret_ty.unwrap(),
            err: function.err_ty,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        };
        let callable = crate::file_interface::snapshot_interface_callable_with_resolver(
            &sig,
            &producer.types,
            &producer.interner,
            &producer.result.resolver,
        )
        .expect("portable callable");
        interface.insert(FileExport {
            name: "f".into(),
            kind: FileExportKind::Function(callable),
        });
        interface
            .assoc_size_requirements
            .insert("Forma".into(), vec!["D".into()]);
        interface.assoc_size_supplies.insert(
            "Fixed".into(),
            vec![InterfaceAssocSizeSupplyRow {
                name: "D".into(),
                supply: InterfaceAssocSizeSupply::Literal(3),
            }],
        );
        let fixture = test_support::analyze_source_with_import_contract_la(
            "importa ex \"./lib\" fixum Forma, Fixed, f functio call(tensor<f32, [3]> x) { f(x) }",
            BTreeMap::from([(
                "./lib".into(),
                BTreeMap::from([
                    ("Forma".into(), VisibilityTier::Public),
                    ("Fixed".into(), VisibilityTier::Public),
                    ("f".into(), VisibilityTier::Public),
                ]),
            )]),
            BTreeMap::from([("./lib".into(), interface)]),
        );
        assert!(fixture.success(), "{:?}", fixture.diagnostics);
        assert!(
            fixture
                .types
                .resolved_generic_calls
                .iter()
                .flat_map(|c| &c.bindings)
                .any(|b| fixture.interner.resolve(b.name) == "M"
                    && b.source == GenericBindingSource::Inferred)
        );
    }

    let nested = "implendum Forma { fixum magnitudo D } genus A implet Forma { fixum magnitudo D = 3 } genus B implet Forma { fixum magnitudo D = 3 } functio inner<T>(T x) → T { redde x } functio f<M implet Forma>(tensor<f32, [M.D]> x) {} functio call(tensor<f32, [3]> x) { f(inner(x)) }";
    let fixture = test_support::analyze_source_la(nested);
    assert!(
        fixture.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(DiagnosticId::CannotInferSizeParam)
            && d.args.iter().any(|a| a.name == "param" && a.value == "M")),
        "{:?}",
        fixture.diagnostics
    );
    let nested = "implendum Forma { fixum magnitudo D } genus A implet Forma { fixum magnitudo D = 3 } functio inner<T>(T x) → T { redde x } functio f<M implet Forma>(tensor<f32, [M.D]> x) {} functio call(tensor<f32, [3]> x) { f(inner(x)) }";
    let fixture = test_support::analyze_source_la(nested);
    assert!(fixture.success(), "{:?}", fixture.diagnostics);

    for (source, success) in [
        (
            "implendum Forma { fixum magnitudo D } genus A implet Forma { fixum magnitudo D = 3 } functio f<M implet Forma>(tensor<f32, [M.D]> x, tensor<f32, [M.D]> y) {} functio call(tensor<f32, [3]> x, tensor<f32, [4]> y) { f(x,y) }",
            false,
        ),
        (
            "implendum Forma { fixum magnitudo D } genus A implet Forma { fixum magnitudo D = 3 } functio id(tensor<f32, [3]> x) → tensor<f32, [3]> { redde x } functio f<M implet Forma>(tensor<f32, [M.D]> x) {} functio call(tensor<f32, [3]> x) { f(id(x)) }",
            true,
        ),
        (
            "implendum Forma { fixum magnitudo D } genus A implet Forma { fixum magnitudo D = 3 } genus B implet Forma { fixum magnitudo D = 3 } functio f<M implet Forma>(tensor<f32, [M.D]> x) {} functio call(tensor<f32, [3]> x) { f(id(x)) } functio id(tensor<f32, [3]> x) → tensor<f32, [3]> { redde x }",
            false,
        ),
        (
            "implendum Forma { fixum magnitudo D } genus A implet Forma { fixum magnitudo D = 3 } genus B implet Forma { fixum magnitudo D = 3 } functio f<M implet Forma>(M v, tensor<f32, [M.D]> x) {} functio call(A a, tensor<f32, [3]> x) { f(a,x) }",
            true,
        ),
        (
            "implendum Forma { fixum magnitudo D } genus A implet Forma { fixum magnitudo D = 3 } functio f<M implet Forma>(M v, tensor<f32, [M.D]> x) {} functio call(A a, tensor<f32, [4]> x) { f(a,x) }",
            false,
        ),
        (
            "implendum Forma { fixum magnitudo D } genus A implet Forma { fixum magnitudo D = 3 } functio f<M implet Forma>(tensor<f32, [M.D]> x) → tensor<f32, [M.D]> { redde x } functio call(tensor<f32, [3]> x) → tensor<f32, [3]> { redde f(x) }",
            true,
        ),
        (
            "implendum Forma { fixum magnitudo D } genus A<magnitudo N, magnitudo X> implet Forma { fixum magnitudo D = N } genus B implet Forma { fixum magnitudo D = 3 } functio f<M implet Forma>(tensor<f32, [M.D]> x) {} functio call(tensor<f32, [3]> x) { f(x) }",
            false,
        ),
    ] {
        let fixture = test_support::analyze_source_la(source);
        assert_eq!(fixture.success(), success, "{:?}", fixture.diagnostics);
        if !success {
            assert!(!fixture.diagnostics.is_empty());
        }
    }
}

#[test]
fn assoc_size_projection_infers_with_explicit_size_argument() {
    let fixture = test_support::analyze_source_la(
        "implendum Forma { fixum magnitudo D }\n\
         genus Fixed implet Forma { fixum magnitudo D = 3 }\n\
         functio f<M implet Forma, magnitudo N>(tensor<f32, [M.D, N]> x) {}\n\
         functio call(tensor<f32, [3, 2]> x) { f<magnitudo 2>(x) }",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let bindings = &fixture
        .types
        .resolved_generic_calls
        .iter()
        .find(|c| {
            c.bindings
                .iter()
                .any(|b| fixture.interner.resolve(b.name) == "M")
        })
        .expect("resolved call")
        .bindings;
    assert!(bindings.iter().any(|b| fixture.interner.resolve(b.name) == "M"
        && b.source == GenericBindingSource::Inferred
        && matches!(b.witness, GenericWitness::Type(ty) if matches!(fixture.types.get(ty), Type::Struct(_)))));
    assert!(
        bindings
            .iter()
            .any(|b| fixture.interner.resolve(b.name) == "N"
                && b.source == GenericBindingSource::Explicit)
    );
}

#[test]
fn assoc_size_projection_infers_through_tensor_alias() {
    let fixture = test_support::analyze_source_la(
        "implendum Forma { fixum magnitudo D }\n\
         genus Fixed implet Forma { fixum magnitudo D = 3 }\n\
         typus Vec<magnitudo N> = tensor<f32, [N]>\n\
         functio f<M implet Forma>(Vec<magnitudo M.D> x) {}\n\
         functio call(tensor<f32, [3]> x) { f(x) }",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let call = fixture
        .types
        .resolved_generic_calls
        .iter()
        .find(|call| {
            call.bindings
                .iter()
                .any(|binding| fixture.interner.resolve(binding.name) == "M")
        })
        .expect("resolved call to f");
    assert_eq!(call.bindings.len(), 1, "{:?}", call.bindings);
    let binding = &call.bindings[0];
    assert_eq!(binding.source, GenericBindingSource::Inferred);
    let fixed = fixture
        .hir
        .as_ref()
        .unwrap()
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Struct(s) if fixture.interner.resolve(s.name) == "Fixed" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("Fixed declaration");
    assert!(
        matches!(binding.witness, GenericWitness::Type(ty) if matches!(fixture.types.get(ty), Type::Struct(id) if *id == fixed))
    );
}

#[test]
fn assoc_size_projection_infers_from_applied_argument_alias() {
    let fixture = test_support::analyze_source_la(
        "implendum Forma { fixum magnitudo D }\n\
         genus Fixed implet Forma { fixum magnitudo D = 3 }\n\
         typus Vec<magnitudo N> = tensor<f32, [N]>\n\
         functio f<M implet Forma>(tensor<f32, [M.D]> x) {}\n\
         functio call(Vec<magnitudo 3> x) { f(x) }",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let binding = fixture
        .types
        .resolved_generic_calls
        .iter()
        .flat_map(|call| &call.bindings)
        .find(|binding| fixture.interner.resolve(binding.name) == "M")
        .expect("inferred M");
    assert_eq!(binding.source, GenericBindingSource::Inferred);
    let fixed = fixture
        .hir
        .as_ref()
        .unwrap()
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Struct(s) if fixture.interner.resolve(s.name) == "Fixed" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("Fixed declaration");
    assert!(
        matches!(binding.witness, GenericWitness::Type(ty) if matches!(fixture.types.get(ty), Type::Struct(id) if *id == fixed))
    );
}

#[test]
fn assoc_size_projection_missing_observations() {
    use radix_diagnostics::DiagnosticId;
    let declarations = "implendum Forma { fixum magnitudo D }\n\
        genus A implet Forma { fixum magnitudo D = 3 }\n\
        genus B implet Forma { fixum magnitudo D = 3 }\n\
        functio f<M implet Forma>(tensor<f32, [M.D]> x) {}\n";
    for (call, expected) in [
        ("f()", DiagnosticId::WrongNumberOfArguments),
        ("f(7)", DiagnosticId::SemanticArgumentTypeMismatch),
        ("f(missing)", DiagnosticId::UnknownIdentifier),
    ] {
        let source = format!("{declarations} functio call() {{ {call} }}");
        let fixture = test_support::analyze_source_la(&source);
        assert!(
            fixture
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(expected)),
            "{call}: {:?}",
            fixture.diagnostics
        );
        assert!(
            !fixture
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::CannotInferSizeParam)),
            "{call}: {:?}",
            fixture.diagnostics
        );
    }
    let source =
        format!("{declarations} functio forward<magnitudo N>(tensor<f32, [N]> x) {{ f(x) }}");
    let fixture = test_support::analyze_source_la(&source);
    let error = fixture.diagnostics.iter().find(|d| {
        d.diagnostic_id == Some(DiagnosticId::CannotInferSizeParam)
            && d.args.iter().any(|a| a.name == "param" && a.value == "M")
    });
    assert!(error.is_some(), "{:?}", fixture.diagnostics);

    // A single visible candidate must not turn a symbolic dimension into evidence.
    let source = "implendum Forma { fixum magnitudo D }\n\
        genus A implet Forma { fixum magnitudo D = 3 }\n\
        functio f<M implet Forma>(tensor<f32, [M.D]> x) {}\n\
        functio forward<magnitudo N>(tensor<f32, [N]> x) { f(x) }";
    let fixture = test_support::analyze_source_la(source);
    assert!(
        fixture.diagnostics.iter().any(|d| {
            d.diagnostic_id == Some(DiagnosticId::CannotInferSizeParam)
                && d.args.iter().any(|a| a.name == "param" && a.value == "M")
        }),
        "{:?}",
        fixture.diagnostics
    );

    let source = format!("{declarations} functio call(tensor<f32, [3]> x) {{ f(x) }}");
    let fixture = test_support::analyze_source_la(&source);
    assert!(
        fixture
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::CannotInferSizeParam)),
        "{:?}",
        fixture.diagnostics
    );
}

#[test]
fn assoc_size_projection_kernel_call_infers_witness() {
    let fixture = test_support::analyze_source_la(
        "implendum Forma { fixum magnitudo D }\n\
         genus Fixed implet Forma { fixum magnitudo D = 3 }\n\
         @ nucleum\n\
         @ publica\n\
         functio f<M implet Forma>(tensor<f32, [M.D]> x) {}\n\
         functio call(tensor<f32, [3]> x) { f(x) }",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let binding = fixture
        .types
        .resolved_generic_calls
        .iter()
        .flat_map(|call| &call.bindings)
        .find(|binding| fixture.interner.resolve(binding.name) == "M")
        .expect("kernel witness");
    assert_eq!(binding.source, GenericBindingSource::Inferred);
    let GenericWitness::Type(ty) = binding.witness else {
        panic!("{:?}", binding.witness)
    };
    let fixed = fixture
        .hir
        .as_ref()
        .unwrap()
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Struct(s) if fixture.interner.resolve(s.name) == "Fixed" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap();
    assert!(matches!(fixture.types.get(ty), Type::Struct(id) if *id == fixed));
    assert_eq!(
        fixture
            .types
            .resolved_generic_calls
            .iter()
            .find(|call| call
                .bindings
                .iter()
                .any(|b| fixture.interner.resolve(b.name) == "M"))
            .unwrap()
            .bindings
            .len(),
        1
    );

    let ambiguous = test_support::analyze_source_la(
        "implendum Forma { fixum magnitudo D }\n\
         genus A implet Forma { fixum magnitudo D = 3 }\n\
         genus B implet Forma { fixum magnitudo D = 3 }\n\
         @ nucleum\n\
         @ publica\n\
         functio f<M implet Forma>(tensor<f32, [M.D]> x) {}\n\
         functio call(tensor<f32, [3]> x) { f(x) }",
    );
    assert!(
        ambiguous.diagnostics.iter().any(|d| {
            d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::CannotInferSizeParam)
                && d.args.iter().any(|a| a.name == "param" && a.value == "M")
        }),
        "{:?}",
        ambiguous.diagnostics
    );
}

#[test]
fn assoc_size_projection_symbolic_extent_with_independent_error() {
    use radix_diagnostics::DiagnosticId;
    let fixture = test_support::analyze_source_la(
        "implendum Forma { fixum magnitudo D }
\
         genus Fixed implet Forma { fixum magnitudo D = 3 }
\
         functio f<M implet Forma>(tensor<f32, [M.D]> x, i32 y) {}
\
         functio call<magnitudo N>(tensor<f32, [N]> x) { f(x, verum) }",
    );
    assert!(
        fixture.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(DiagnosticId::CannotInferSizeParam)
            && d.args.iter().any(|a| a.name == "param" && a.value == "M")),
        "{:?}",
        fixture.diagnostics
    );
    assert!(
        fixture
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::SemanticArgumentTypeMismatch)),
        "{:?}",
        fixture.diagnostics
    );
    let fixture = test_support::analyze_source_la(
        "implendum Forma<T> { fixum magnitudo D }\n\
         genus Fixed implet Forma<Fixed> { fixum magnitudo D = 3 }\n\
         genus Wrong implet Forma<Fixed> { fixum magnitudo D = 3 }\n\
         functio f<M implet Forma<M>>(tensor<f32, [M.D]> x) {}\n\
         functio call(tensor<f32, [3]> x) { f(x) }",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let binding = fixture
        .types
        .resolved_generic_calls
        .iter()
        .flat_map(|c| &c.bindings)
        .find(|b| fixture.interner.resolve(b.name) == "M")
        .unwrap();
    let GenericWitness::Type(ty) = binding.witness else {
        panic!("{:?}", binding.witness)
    };
    let fixed = fixture
        .hir
        .as_ref()
        .unwrap()
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Struct(s) if fixture.interner.resolve(s.name) == "Fixed" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap();
    assert!(matches!(fixture.types.get(ty), Type::Struct(id) if *id == fixed));

    let nested = test_support::analyze_source_la(
        "implendum Forma<T> { fixum magnitudo D }\n\
         genus Arca<T> {}\n\
         genus Fixed implet Forma<Arca<Fixed>> { fixum magnitudo D = 3 }\n\
         functio f<M implet Forma<Arca<M>>>(tensor<f32, [M.D]> x) {}\n\
         functio call(tensor<f32, [3]> x) { f(x) }",
    );
    assert!(nested.success(), "{:?}", nested.diagnostics);

    let direct = test_support::analyze_source_la(
        "implendum Forma<T> { fixum magnitudo D }\n\
         genus Arca<T> {}\n\
         genus Fixed implet Forma<Arca<Fixed>> { fixum magnitudo D = 3 }\n\
         functio f<M implet Forma<Arca<M>>>(M v, tensor<f32, [M.D]> x) {}\n\
         functio call(Fixed v, tensor<f32, [3]> x) { f(v, x) f<Fixed>(v, x) }",
    );
    assert!(direct.success(), "{:?}", direct.diagnostics);

    let inferred_bound = test_support::analyze_source_la(
        "implendum Forma<T> { fixum magnitudo D }\n\
         genus Arca<T> {}\n\
         genus Fixed implet Forma<Arca<i32>> { fixum magnitudo D = 3 }\n\
         functio f<T, M implet Forma<Arca<T>>>(T v, tensor<f32, [M.D]> x) {}\n\
         functio call(i32 v, tensor<f32, [3]> x) { f(v, x) }",
    );
    assert!(inferred_bound.success(), "{:?}", inferred_bound.diagnostics);

    let applied_bound = test_support::analyze_source_la(
        "implendum Forma<T> { fixum magnitudo D }\n\
         genus Arca<magnitudo N> {}\n\
         genus Generic<magnitudo N> implet Forma<Arca<magnitudo N>> { fixum magnitudo D = N }\n\
         functio f<M implet Forma<Arca<magnitudo 3>>>(tensor<f32, [M.D]> x) {}\n\
         functio g<M implet Forma<Arca<magnitudo 3>>>(M v, tensor<f32, [M.D]> x) {}\n\
         functio call(Generic<magnitudo 3> v, tensor<f32, [3]> x) { f(x) g(v, x) g<Generic<magnitudo 3>>(v, x) }",
    );
    assert!(applied_bound.success(), "{:?}", applied_bound.diagnostics);
    let applied = applied_bound
        .types
        .resolved_generic_calls
        .iter()
        .flat_map(|c| &c.bindings)
        .find(|b| applied_bound.interner.resolve(b.name) == "M")
        .unwrap();
    let GenericWitness::Type(ty) = applied.witness else {
        panic!("{:?}", applied.witness)
    };
    let Type::Applied(_, args) = applied_bound.types.get(ty) else {
        panic!("{:?}", applied_bound.types.get(ty))
    };
    let [radix_types::AppliedArg::Size(size)] = args.as_slice() else {
        panic!("{args:?}")
    };
    assert_eq!(
        radix_types::evaluate_index_dimension(*size, &applied_bound.types),
        Ok(Some(3))
    );

    let wrong_applied_bound = test_support::analyze_source_la(
        "implendum Forma<T> { fixum magnitudo D }\n\
         genus Arca<magnitudo N> {}\n\
         genus Generic<magnitudo N> implet Forma<Arca<magnitudo N>> { fixum magnitudo D = N }\n\
         functio f<M implet Forma<Arca<magnitudo 4>>>(tensor<f32, [M.D]> x) {}\n\
         functio call(tensor<f32, [3]> x) { f(x) }",
    );
    assert!(
        wrong_applied_bound
            .diagnostics
            .iter()
            .any(
                |d| d.diagnostic_id == Some(DiagnosticId::CannotInferSizeParam)
                    && d.args.iter().any(|a| a.name == "param" && a.value == "M")
            ),
        "{:?}",
        wrong_applied_bound.diagnostics
    );

    // A generic conformer whose type argument is not determined by the
    // projections may still satisfy the bound and must prevent uniqueness.
    let incomplete = test_support::analyze_source_la(
        "implendum Forma<T> { fixum magnitudo D }\n\
         genus Generic<T> implet Forma<T> { fixum magnitudo D = 3 }\n\
         genus Fixed implet Forma<i32> { fixum magnitudo D = 3 }\n\
         functio f<M implet Forma<i32>>(tensor<f32, [M.D]> x) {}\n\
         functio call(tensor<f32, [3]> x) { f(x) }",
    );
    assert!(
        incomplete.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(DiagnosticId::CannotInferSizeParam)
            && d.args.iter().any(|a| a.name == "param" && a.value == "M")),
        "{:?}",
        incomplete.diagnostics
    );

    let rigid_incomplete = test_support::analyze_source_la(
        "implendum Forma<T> { fixum magnitudo D }\n\
         genus Arca<magnitudo N> {}\n\
         genus Generic<T, magnitudo N> implet Forma<Arca<magnitudo N>> { fixum magnitudo D = N }\n\
         genus Fixed implet Forma<Arca<magnitudo 4>> { fixum magnitudo D = 3 }\n\
         functio f<M implet Forma<Arca<magnitudo 4>>>(tensor<f32, [M.D]> x) {}\n\
         functio call(tensor<f32, [3]> x) { f(x) }",
    );
    assert!(
        rigid_incomplete.success(),
        "{:?}",
        rigid_incomplete.diagnostics
    );

    let bindings = &rigid_incomplete
        .types
        .resolved_generic_calls
        .iter()
        .find(|call| {
            call.bindings
                .iter()
                .any(|b| rigid_incomplete.interner.resolve(b.name) == "M")
        })
        .expect("resolved call")
        .bindings;
    assert_eq!(bindings.len(), 1);
    assert_eq!(bindings[0].source, GenericBindingSource::Inferred);
    let GenericWitness::Type(ty) = bindings[0].witness else {
        panic!("{:?}", bindings[0].witness)
    };
    let fixed = rigid_incomplete
        .hir
        .as_ref()
        .unwrap()
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Struct(s)
                if rigid_incomplete.interner.resolve(s.name) == "Fixed" =>
            {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap();
    assert!(matches!(rigid_incomplete.types.get(ty), Type::Struct(id) if *id == fixed));

    let nonrigid_incomplete = test_support::analyze_source_la(
        "implendum Forma<T> { fixum magnitudo D }\n\
         genus Arca<T, magnitudo N> {}\n\
         genus Generic<T, magnitudo N> implet Forma<Arca<T, magnitudo N>> { fixum magnitudo D = N }\n\
         genus Fixed implet Forma<Arca<i32, magnitudo 4>> { fixum magnitudo D = 3 }\n\
         functio f<M implet Forma<Arca<i32, magnitudo 4>>>(tensor<f32, [M.D]> x) {}\n\
         functio call(tensor<f32, [3]> x) { f(x) }",
    );
    assert!(
        nonrigid_incomplete
            .diagnostics
            .iter()
            .any(
                |d| d.diagnostic_id == Some(DiagnosticId::CannotInferSizeParam)
                    && d.args.iter().any(|a| a.name == "param" && a.value == "M")
            ),
        "{:?}",
        nonrigid_incomplete.diagnostics
    );

    let incompatible = test_support::analyze_source_la(
        "implendum Forma<T> { fixum magnitudo D }\n\
         genus Generic<T> implet Forma<T> { fixum magnitudo D = 4 }\n\
         genus Fixed implet Forma<i32> { fixum magnitudo D = 3 }\n\
         functio f<M implet Forma<i32>>(tensor<f32, [M.D]> x) {}\n\
         functio call(tensor<f32, [3]> x) { f(x) }",
    );
    assert!(incompatible.success(), "{:?}", incompatible.diagnostics);

    let incompatible_contract = test_support::analyze_source_la(
        "implendum Forma<T> { fixum magnitudo D }\n\
         genus Generic<T> implet Forma<f32> { fixum magnitudo D = 3 }\n\
         genus Fixed implet Forma<i32> { fixum magnitudo D = 3 }\n\
         functio f<M implet Forma<i32>>(tensor<f32, [M.D]> x) {}\n\
         functio call(tensor<f32, [3]> x) { f(x) }",
    );
    assert!(
        incompatible_contract.success(),
        "{:?}",
        incompatible_contract.diagnostics
    );

    let incompatible_size_generic = test_support::analyze_source_la(
        "implendum Forma<T> { fixum magnitudo D }\n\
         genus Generic<T, magnitudo N> implet Forma<f32> { fixum magnitudo D = 3 }\n\
         genus Fixed implet Forma<i32> { fixum magnitudo D = 3 }\n\
         functio f<M implet Forma<i32>>(tensor<f32, [M.D]> x) {}\n\
         functio call(tensor<f32, [3]> x) { f(x) }",
    );
    assert!(
        incompatible_size_generic.success(),
        "{:?}",
        incompatible_size_generic.diagnostics
    );

    let ambiguous = test_support::analyze_source_la(
        "implendum Forma<T> { fixum magnitudo D }\n\
         genus A implet Forma<A> { fixum magnitudo D = 3 }\n\
         genus B implet Forma<B> { fixum magnitudo D = 3 }\n\
         functio f<M implet Forma<M>>(tensor<f32, [M.D]> x) {}\n\
         functio call(tensor<f32, [3]> x) { f(x) }",
    );
    assert!(
        ambiguous.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(DiagnosticId::CannotInferSizeParam)
            && d.args.iter().any(|a| a.name == "param" && a.value == "M")),
        "{:?}",
        ambiguous.diagnostics
    );
}
