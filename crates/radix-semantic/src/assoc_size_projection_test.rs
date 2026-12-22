use crate::{IndexExpr, Type, test_support};
use radix_types::{AppliedArg, RuntimeExtentId};

#[test]
fn assoc_size_projection_checked_classes_and_witnesses() {
    let mut fixture = test_support::analyze_ok_la(
        "genus A<T, magnitudo X, magnitudo Y> { fixum magnitudo N = Y fixum magnitudo Z = 0 }\n\
         genus B { fixum magnitudo N = 7 }",
    );
    let a = fixture.interner.intern("A");
    let b = fixture.interner.intern("B");
    let n = fixture.interner.intern("N");
    let z = fixture.interner.intern("Z");
    let missing = fixture.interner.intern("missing");
    let symbolic = fixture.interner.intern("Q");
    let result = &mut fixture.result;
    let a_def = result.resolver.lookup_type(a).unwrap();
    let b_def = result.resolver.lookup_type(b).unwrap();
    let a_ty = result.types.intern(Type::Struct(a_def));
    let b_ty = result.types.intern(Type::Struct(b_def));
    let zero = result.types.intern_index(IndexExpr::Literal(0));
    let seven = result.types.intern_index(IndexExpr::Literal(7));
    let other = result.types.intern_index(IndexExpr::Literal(3));
    let param = result.types.intern_index(IndexExpr::Param(symbolic));
    let runtime1 = result
        .types
        .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(
            radix_hir::DefId(900),
        )));
    let runtime2 = result
        .types
        .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(
            radix_hir::DefId(901),
        )));
    for witness in [zero, seven, param, runtime1, runtime2] {
        let applied = result.types.intern(Type::Applied(
            a_ty,
            vec![
                AppliedArg::Type(b_ty),
                AppliedArg::Size(other),
                AppliedArg::Size(witness),
            ],
        ));
        assert_eq!(
            result
                .resolver
                .resolve_assoc_size(applied, n, &mut result.types),
            Some(witness)
        );
        let literal = result
            .resolver
            .resolve_assoc_size(applied, z, &mut result.types)
            .unwrap();
        assert_eq!(result.types.get_index(literal), &IndexExpr::Literal(0));
        assert_eq!(
            result
                .resolver
                .resolve_assoc_size(applied, missing, &mut result.types),
            None
        );
    }
    assert_ne!(runtime1, runtime2);
    let literal = result
        .resolver
        .resolve_assoc_size(b_ty, n, &mut result.types)
        .unwrap();
    assert_eq!(result.types.get_index(literal), &IndexExpr::Literal(7));
    assert_eq!(
        result
            .resolver
            .resolve_assoc_size(b_ty, z, &mut result.types),
        None
    );
    assert_eq!(
        result
            .resolver
            .resolve_assoc_size(a_ty, n, &mut result.types),
        None
    );
    let short = result.types.intern(Type::Applied(
        a_ty,
        vec![AppliedArg::Type(b_ty), AppliedArg::Size(other)],
    ));
    assert_eq!(
        result
            .resolver
            .resolve_assoc_size(short, n, &mut result.types),
        None
    );
    let wrong = result.types.intern(Type::Applied(
        a_ty,
        vec![
            AppliedArg::Type(b_ty),
            AppliedArg::Size(other),
            AppliedArg::Type(b_ty),
        ],
    ));
    assert_eq!(
        result
            .resolver
            .resolve_assoc_size(wrong, n, &mut result.types),
        None
    );
}

#[test]
fn assoc_size_projection_imported_metadata() {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceAssocSizeSupply,
        InterfaceAssocSizeSupplyRow, InterfaceGenericParam, InterfaceStructExport,
    };
    use crate::passes::visibility_annotation::VisibilityTier;
    use radix_syntax::GenericParamKind;
    use std::collections::BTreeMap;

    for available in [true, false] {
        let mut interface = FileInterface::new();
        interface.insert(FileExport {
            name: "Box".into(),
            kind: FileExportKind::Struct(InterfaceStructExport {
                name: "Box".into(),
                is_json: false,
                implements: vec![],
                params: vec![
                    InterfaceGenericParam::new("T", GenericParamKind::Type),
                    InterfaceGenericParam::new("D", GenericParamKind::Size),
                ],
                fields: vec![],
                methods: vec![],
                annotation_contract: None,
            }),
        });
        if available {
            interface.assoc_size_supplies.insert(
                "Box".into(),
                vec![InterfaceAssocSizeSupplyRow {
                    name: "N".into(),
                    supply: InterfaceAssocSizeSupply::ParamRef("D".into()),
                }],
            );
        }
        let mut fixture = test_support::analyze_source_with_import_contract_la(
            "importa ex \"./lib\" fixum Box\nincipit { }",
            BTreeMap::from([(
                "./lib".into(),
                BTreeMap::from([("Box".into(), VisibilityTier::Public)]),
            )]),
            BTreeMap::from([("./lib".into(), interface)]),
        );
        assert!(fixture.success(), "{:?}", fixture.diagnostics);
        let n = fixture.interner.intern("N");
        let result = &mut fixture.result;
        let owner = result.resolver.imported_file_structs()[0].0;
        let base = result.types.intern(Type::Struct(owner));
        let witness = result.types.intern_index(IndexExpr::Literal(19));
        let applied = result.types.intern(Type::Applied(
            base,
            vec![AppliedArg::Type(base), AppliedArg::Size(witness)],
        ));
        assert_eq!(
            result
                .resolver
                .resolve_assoc_size(applied, n, &mut result.types),
            available.then_some(witness)
        );
    }
}

#[test]
fn assoc_size_projection_bracketed_extents() {
    use radix_diagnostics::DiagnosticId;
    let source = "implendum A { fixum magnitudo D }\nimplendum B { fixum magnitudo D }\nfunctio f<M implet A ∩ B ∩ A>(tensor<f32, [M.D, 2]> x, lista<f32, [M.D]> y) {}";
    let fixture = test_support::analyze_source_la(source);
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let function = fixture
        .hir
        .as_ref()
        .unwrap()
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(f) if fixture.interner.resolve(f.name) == "f" => {
                Some(f)
            }
            _ => None,
        })
        .unwrap();
    let Type::Tensor(_, shape) = fixture.types.get(function.params[0].ty) else {
        panic!("{:?}", fixture.types.get(function.params[0].ty))
    };
    let IndexExpr::Tuple(dims) = fixture.types.get_index(*shape) else {
        panic!()
    };
    let Type::BoundedArray { capacity, .. } = fixture.types.get(function.params[1].ty) else {
        panic!("{:?}", fixture.types.get(function.params[1].ty))
    };
    for index in [dims[0], *capacity] {
        let IndexExpr::Param(symbol) = fixture.types.get_index(index) else {
            panic!("{:?}", fixture.types.get_index(index))
        };
        assert_eq!(
            radix_types::parse_assoc_size(fixture.interner.resolve(*symbol)),
            Some(("M", "D"))
        );
        assert_eq!(
            crate::format_figura(index, &fixture.types, &fixture.interner),
            "M.D"
        );
    }
    for (source, id) in [
        (
            "functio f<M>(tensor<f32, [M.D]> x) {}",
            DiagnosticId::AssocSizeParamUnbounded,
        ),
        (
            "implendum A {}\nfunctio f<M implet A>(lista<f32, [M.D]> x) {}",
            DiagnosticId::AssocSizeMemberUnknown,
        ),
        (
            "functio f(signatus M, tensor<f32, [M.D]> x) {}",
            DiagnosticId::AssocSizeParamUnbounded,
        ),
        (
            "genus Holder { varia signatus M functio f(tensor<f32, [M.D]> x) {} }",
            DiagnosticId::AssocSizeParamUnbounded,
        ),
        (
            "implendum A { functio D() → signatus }\nfunctio f<M implet A>(tensor<f32, [M.D]> x) {}",
            DiagnosticId::AssocSizeMemberUnknown,
        ),
    ] {
        let fixture = test_support::analyze_source_la(source);
        let error = fixture
            .diagnostics
            .iter()
            .find(|e| e.diagnostic_id == Some(id))
            .unwrap_or_else(|| panic!("{:?}", fixture.diagnostics));
        assert_eq!(
            &source[error.span.start as usize..error.span.end as usize],
            "M.D"
        );
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "base" && a.value == "M")
        );
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "member" && a.value == "D")
        );
    }
}

#[test]
fn assoc_size_projection_substitution_and_witnesses() {
    use crate::passes::typecheck::TypeChecker;
    use handroll::FxHashMap;
    use radix_target::Target;
    let source = "implendum Forma { fixum magnitudo D }\n\
        genus Fixed implet Forma { fixum magnitudo D = 3 }\n\
        genus Forward<magnitudo N> implet Forma { fixum magnitudo D = N }\n\
        functio f<M implet Forma>(tensor<f32, [M.D, 2]> x, lista<f32, [M.D]> y) {}";
    let mut fixture = test_support::analyze_ok_la(source);
    let m = fixture.interner.intern("M");
    let n = fixture.interner.intern("N");
    let projection = fixture
        .interner
        .intern(&radix_types::spell_assoc_size("M", "D"));
    let fixed = fixture.interner.intern("Fixed");
    let forward = fixture.interner.intern("Forward");
    let result = &mut fixture.result;
    let fixed_def = result.resolver.lookup_type(fixed).unwrap();
    let forward_def = result.resolver.lookup_type(forward).unwrap();
    let fixed_ty = result.types.intern(Type::Struct(fixed_def));
    let forward_ty = result.types.intern(Type::Struct(forward_def));
    let dim = result.types.intern_index(IndexExpr::Param(projection));
    let size = result.types.intern_index(IndexExpr::Param(n));
    let two = result.types.intern_index(IndexExpr::Literal(2));
    let three = result.types.intern_index(IndexExpr::Literal(3));
    let five = result.types.intern_index(IndexExpr::Literal(5));
    let sum = result
        .types
        .intern_index(IndexExpr::Add { lhs: dim, rhs: two });
    let shape = result.types.intern_index(IndexExpr::Tuple(vec![sum, size]));
    let scalar = result.types.primitive(radix_types::Primitive::Float);
    let tensor = result.types.tensor_with_shape(scalar, shape);
    let bounded = result.types.bounded_array(scalar, dim);
    let applied = result.types.intern(Type::Applied(
        forward_ty,
        vec![AppliedArg::Size(dim), AppliedArg::Size(size)],
    ));
    let mut checker = TypeChecker::new(
        &result.resolver,
        &mut result.types,
        Some(&fixture.interner),
        Target::HirRust,
    );
    let mut vars = FxHashMap::default();
    vars.insert(m, fixed_ty);
    let actual = checker.substitute_type_params(tensor, &mut vars, None);
    let expected_shape = checker
        .types
        .intern_index(IndexExpr::Tuple(vec![five, size]));
    let Type::Tensor(_, actual_shape) = checker.types.get(actual) else {
        panic!()
    };
    assert!(checker.types.index_equals(*actual_shape, expected_shape));
    let actual = checker.substitute_type_params(bounded, &mut vars, None);
    let Type::BoundedArray { capacity, .. } = checker.types.get(actual) else {
        panic!()
    };
    assert!(checker.types.index_equals(*capacity, three));
    let mut sizes = FxHashMap::default();
    sizes.insert(n, two);
    sizes.insert(projection, five);
    let actual = checker.substitute_type_params(applied, &mut vars, Some(&mut sizes));
    let Type::Applied(_, args) = checker.types.get(actual) else {
        panic!()
    };
    let [AppliedArg::Size(a), AppliedArg::Size(b)] = args.as_slice() else {
        panic!()
    };
    assert!(checker.types.index_equals(*a, three));
    assert!(checker.types.index_equals(*b, two));
    vars.clear();
    let unresolved = checker.substitute_type_params(bounded, &mut vars, Some(&mut sizes));
    assert_eq!(unresolved, bounded);
    assert_eq!(
        radix_types::evaluate_index_dimension(dim, checker.types).unwrap(),
        None
    );
    for id in [900, 901] {
        let witness =
            checker
                .types
                .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(
                    radix_hir::DefId(id),
                )));
        let concrete = checker
            .types
            .intern(Type::Applied(forward_ty, vec![AppliedArg::Size(witness)]));
        vars.insert(m, concrete);
        let actual = checker.substitute_type_params(bounded, &mut vars, None);
        let Type::BoundedArray { capacity, .. } = checker.types.get(actual) else {
            panic!()
        };
        assert_eq!(*capacity, witness);
    }
}

#[test]
fn assoc_size_projection_explicit_call_rejects_mismatch() {
    let declarations = "implendum Forma { fixum magnitudo D }\n\
        genus Fixed implet Forma { fixum magnitudo D = 3 }\n\
        functio f<M implet Forma>(tensor<f32, [M.D, 2]> x) {}\n";
    for (dim, expected) in [(3, true), (4, false)] {
        let source =
            format!("{declarations}functio call(tensor<f32, [{dim}, 2]> x) {{ f<Fixed>(x) }}");
        let fixture = test_support::analyze_source_la(&source);
        assert_eq!(
            fixture.success(),
            expected,
            "{dim}: {:?}",
            fixture.diagnostics
        );
        if !expected {
            assert!(
                fixture.diagnostics.iter().any(|d| d.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::IncompatibleTensorIndex)),
                "{:?}",
                fixture.diagnostics
            );
        }
    }
    let source = format!(
        "{declarations}functio symbolic<M implet Forma>(tensor<f32, [4, 2]> x) {{ f<M>(x) }}"
    );
    let fixture = test_support::analyze_source_la(&source);
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    assert!(
        fixture
            .shape_obligations
            .calls
            .values()
            .flatten()
            .any(|relation| {
                matches!(fixture.types.get_index(relation.right), IndexExpr::Param(sym)
            if radix_types::parse_assoc_size(fixture.interner.resolve(*sym)) == Some(("M", "D")))
            }),
        "{:?}",
        fixture.shape_obligations.calls
    );
    assert!(fixture.shape_obligations.call_size_bindings.is_empty());
}

#[test]
fn assoc_size_projection_air_specialization() {
    use crate::passes::air_specialize::{
        AirSpecializationRequest, SpecializationSelector, specialize_checked,
    };
    use radix_hir::HirItemKind;
    use radix_types::{GenericBindingSource, GenericWitness, ResolvedGenericBinding};

    let mut fixture = test_support::analyze_ok_la(
        "implendum Forma { fixum magnitudo D }\n\
         genus Fixed implet Forma { fixum magnitudo D = 3 }\n\
         genus Forward<magnitudo N> implet Forma { fixum magnitudo D = N }\n\
         @ radix lane \"air\"\n\
         functio f<M implet Forma>(tensor<f32, [M.D]> x, lista<tensor<f32, [M.D]>, [M.D]> y) {}\n\
         functio g<fractus F, M implet Forma>(tensor<F, [M.D]> x) {}\n\
         @ radix lane \"air\"\n\
         functio sizes<magnitudo N>(tensor<f32, [N]> x) {}",
    );
    let m = fixture.interner.intern("M");
    let fixed = fixture.interner.intern("Fixed");
    let forward = fixture.interner.intern("Forward");
    let result = &mut fixture.result;
    let fixed_ty = result
        .types
        .intern(Type::Struct(result.resolver.lookup_type(fixed).unwrap()));
    let forward_ty = result
        .types
        .intern(Type::Struct(result.resolver.lookup_type(forward).unwrap()));
    let seven = result.types.intern_index(IndexExpr::Literal(7));
    let applied = result
        .types
        .intern(Type::Applied(forward_ty, vec![AppliedArg::Size(seven)]));
    let unknown = result
        .types
        .intern_index(IndexExpr::Param(fixture.interner.intern("Unknown")));
    let runtime = result
        .types
        .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(
            radix_hir::DefId(900),
        )));
    let unknown_ty = result
        .types
        .intern(Type::Applied(forward_ty, vec![AppliedArg::Size(unknown)]));
    let runtime_ty = result
        .types
        .intern(Type::Applied(forward_ty, vec![AppliedArg::Size(runtime)]));
    let mut hir = result.hir.take().unwrap();
    let template = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if fixture.interner.resolve(f.name) == "f" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap();
    let requests: Vec<_> = [fixed_ty, applied, unknown_ty, runtime_ty]
        .into_iter()
        .map(|ty| AirSpecializationRequest {
            template,
            bindings: vec![ResolvedGenericBinding {
                name: m,
                source: GenericBindingSource::Explicit,
                witness: GenericWitness::Type(ty),
            }],
        })
        .collect();
    let report = specialize_checked(
        &mut hir,
        &mut result.radix_lanes,
        &mut result.types,
        &mut fixture.interner,
        &requests,
        SpecializationSelector::AirLane,
        false,
        None,
        &result.resolver,
    );
    assert_eq!(report.instance_defs.len(), 2);
    assert_eq!(
        radix_types::evaluate_index_dimension(unknown, &result.types),
        Ok(None)
    );
    assert_eq!(
        radix_types::evaluate_index_dimension(runtime, &result.types),
        Ok(None)
    );
    for ((_, def), expected) in report.instance_defs.iter().zip([3, 7]) {
        let f = hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Function(f) if item.def_id == *def => Some(f),
                _ => None,
            })
            .unwrap();
        let Type::Tensor(_, shape) = result.types.get(f.params[0].ty) else {
            panic!()
        };
        let IndexExpr::Tuple(dims) = result.types.get_index(*shape) else {
            panic!()
        };
        assert_eq!(
            radix_types::evaluate_index_dimension(dims[0], &result.types),
            Ok(Some(expected))
        );
        let Type::BoundedArray { element, capacity } = result.types.get(f.params[1].ty) else {
            panic!()
        };
        let Type::Tensor(_, nested) = result.types.get(*element) else {
            panic!()
        };
        let IndexExpr::Tuple(dims) = result.types.get_index(*nested) else {
            panic!()
        };
        assert_eq!(
            radix_types::evaluate_index_dimension(dims[0], &result.types),
            Ok(Some(expected))
        );
        assert_eq!(
            radix_types::evaluate_index_dimension(*capacity, &result.types),
            Ok(Some(expected))
        );
    }
    let g = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if fixture.interner.resolve(f.name) == "g" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap();
    let float_name = fixture.interner.intern("F");
    let float_ty = result.types.primitive(radix_types::Primitive::Float);
    let request = AirSpecializationRequest {
        template: g,
        bindings: vec![
            ResolvedGenericBinding {
                name: float_name,
                source: GenericBindingSource::Explicit,
                witness: GenericWitness::Type(float_ty),
            },
            ResolvedGenericBinding {
                name: m,
                source: GenericBindingSource::Explicit,
                witness: GenericWitness::Type(runtime_ty),
            },
        ],
    };
    let report = specialize_checked(
        &mut hir,
        &mut result.radix_lanes,
        &mut result.types,
        &mut fixture.interner,
        &[request],
        SpecializationSelector::NumericHost,
        false,
        None,
        &result.resolver,
    );
    assert_eq!(report.instance_defs.len(), 1);
    let f = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if item.def_id == report.instance_defs[0].1 => Some(f),
            _ => None,
        })
        .unwrap();
    let Type::Tensor(_, shape) = result.types.get(f.params[0].ty) else {
        panic!()
    };
    let IndexExpr::Tuple(dims) = result.types.get_index(*shape) else {
        panic!()
    };
    assert_eq!(dims[0], runtime);

    let size_template = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if fixture.interner.resolve(f.name) == "sizes" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap();
    let n = fixture.interner.intern("N");
    let report = specialize_checked(
        &mut hir,
        &mut result.radix_lanes,
        &mut result.types,
        &mut fixture.interner,
        &[AirSpecializationRequest {
            template: size_template,
            bindings: vec![ResolvedGenericBinding {
                name: n,
                source: GenericBindingSource::Explicit,
                witness: GenericWitness::Size(seven),
            }],
        }],
        SpecializationSelector::AirLane,
        false,
        None,
        &result.resolver,
    );
    assert_eq!(report.instance_defs.len(), 1);
    let f = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if item.def_id == report.instance_defs[0].1 => Some(f),
            _ => None,
        })
        .unwrap();
    let Type::Tensor(_, shape) = result.types.get(f.params[0].ty) else {
        panic!()
    };
    let IndexExpr::Tuple(dims) = result.types.get_index(*shape) else {
        panic!()
    };
    assert_eq!(
        radix_types::evaluate_index_dimension(dims[0], &result.types),
        Ok(Some(7))
    );
}

#[test]
fn assoc_size_projection_applied_types() {
    use radix_diagnostics::DiagnosticId;
    let source = "implendum Forma { fixum magnitudo D }\ngenus Slot<magnitudo N> {}\nfunctio f<M implet Forma>(Slot<magnitudo M.D> x, tensor<f32, [M.D]> y) {}";
    let fixture = test_support::analyze_ok_la(source);
    let function = fixture
        .result
        .hir
        .as_ref()
        .unwrap()
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(f) if fixture.interner.resolve(f.name) == "f" => {
                Some(f)
            }
            _ => None,
        })
        .unwrap();
    let Type::Applied(_, args) = fixture.result.types.get(function.params[0].ty) else {
        panic!("{:?}", fixture.result.types.get(function.params[0].ty))
    };
    let [AppliedArg::Size(size)] = args.as_slice() else {
        panic!("{args:?}")
    };
    let size = *size;
    let Type::Tensor(_, shape) = fixture.result.types.get(function.params[1].ty) else {
        panic!()
    };
    let IndexExpr::Tuple(dims) = fixture.result.types.get_index(*shape) else {
        panic!()
    };
    assert!(
        fixture.result.types.index_equals(size, dims[0]),
        "{:?} {:?}",
        fixture.result.types.get_index(size),
        fixture.result.types.get_index(dims[0])
    );
    let IndexExpr::Param(symbol) = fixture.result.types.get_index(size) else {
        panic!()
    };
    assert_eq!(
        radix_types::parse_assoc_size(fixture.interner.resolve(*symbol)),
        Some(("M", "D"))
    );
    let fixed_source = "implendum Forma { fixum magnitudo D }\ngenus Fixed implet Forma { fixum magnitudo D = 3 }\ngenus Slot<magnitudo N> {}\nfunctio f<M implet Forma>(Slot<magnitudo M.D> x) {}";
    let mut concrete = test_support::analyze_ok_la(fixed_source);
    let function = concrete
        .result
        .hir
        .as_ref()
        .unwrap()
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(f) if concrete.interner.resolve(f.name) == "f" => {
                Some(f)
            }
            _ => None,
        })
        .unwrap();
    let applied = function.params[0].ty;
    let fixed = concrete.interner.intern("Fixed");
    let m2 = concrete.interner.intern("M");
    let fixed_def = concrete.result.resolver.lookup_type(fixed).unwrap();
    let fixed_ty = concrete.result.types.intern(Type::Struct(fixed_def));
    let mut checker = crate::passes::typecheck::TypeChecker::new(
        &concrete.result.resolver,
        &mut concrete.result.types,
        Some(&concrete.interner),
        radix_target::Target::HirRust,
    );
    let mut vars = handroll::FxHashMap::default();
    vars.insert(m2, fixed_ty);
    let substituted = checker.substitute_type_params(applied, &mut vars, None);
    let Type::Applied(_, args) = checker.types.get(substituted) else {
        panic!()
    };
    let [AppliedArg::Size(index)] = args.as_slice() else {
        panic!()
    };
    assert!(matches!(
        checker.types.get_index(*index),
        IndexExpr::Literal(3)
    ));
    for (source, id) in [
        (
            "genus Slot<magnitudo N> {}\nfunctio f<M>(Slot<magnitudo M.D> x) {}",
            DiagnosticId::AssocSizeParamUnbounded,
        ),
        (
            "implendum Forma {}\ngenus Slot<magnitudo N> {}\nfunctio f<M implet Forma>(Slot<magnitudo M.D> x) {}",
            DiagnosticId::AssocSizeMemberUnknown,
        ),
    ] {
        let result = test_support::analyze_source_la(source);
        let error = result
            .diagnostics
            .iter()
            .find(|e| e.diagnostic_id == Some(id))
            .unwrap_or_else(|| panic!("{:?}", result.diagnostics));
        assert_eq!(
            &source[error.span.start as usize..error.span.end as usize],
            "M.D"
        );
    }
}

#[test]
fn assoc_size_projection_nested_call_specialization() {
    use crate::passes::air_specialize::{
        AirSpecializationRequest, SpecializationSelector, specialize_checked,
    };
    use radix_hir::{HirExpressionKind, HirItemKind};
    use radix_types::{ExplicitSize, GenericBindingSource, GenericWitness, ResolvedGenericBinding};

    let mut fixture = test_support::analyze_ok_la(
        "implendum Forma { fixum magnitudo D }\n\
         genus Fixed implet Forma { fixum magnitudo D = 3 }\n\
         genus Forward<magnitudo N> implet Forma { fixum magnitudo D = N }\n\
         @ radix lane \"air\"\n\
         functio f<M implet Forma>(tensor<f32, [M.D]> x) { sizes<magnitudo M.D>(x) }\n\
         functio g<fractus F, M implet Forma>(tensor<f32, [M.D]> x) { sizes<magnitudo M.D>(x) }\n\
         @ radix lane \"air\"\n\
         functio h<fractus F, magnitudo N>(tensor<F, [N]> x) { consume<F, magnitudo N>(x) }\n\
         @ radix lane \"air\"\n\
         functio consume<fractus F, magnitudo N>(tensor<F, [N]> x) {}\n\
         @ radix lane \"air\"\n\
         functio sizes<magnitudo N>(tensor<f32, [N]> x) {}",
    );
    let m = fixture.interner.intern("M");
    let fixed = fixture.interner.intern("Fixed");
    let forward = fixture.interner.intern("Forward");
    let unknown_name = fixture.interner.intern("Unknown");
    let result = &mut fixture.result;
    let fixed_ty = result
        .types
        .intern(Type::Struct(result.resolver.lookup_type(fixed).unwrap()));
    let forward_ty = result
        .types
        .intern(Type::Struct(result.resolver.lookup_type(forward).unwrap()));
    let seven = result.types.intern_index(IndexExpr::Literal(7));
    let unknown = result.types.intern_index(IndexExpr::Param(unknown_name));
    let runtime = result
        .types
        .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(
            radix_hir::DefId(900),
        )));
    let applied: Vec<_> = [seven, unknown, runtime]
        .into_iter()
        .map(|i| {
            result
                .types
                .intern(Type::Applied(forward_ty, vec![AppliedArg::Size(i)]))
        })
        .collect();
    let mut hir = result.hir.take().unwrap();
    let find = |name: &str| {
        hir.items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Function(f) if fixture.interner.resolve(f.name) == name => {
                    Some(item.def_id)
                }
                _ => None,
            })
            .unwrap()
    };
    let f = find("f");
    let sizes = find("sizes");
    let h = find("h");
    let consume = find("consume");
    let f32_ty = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(fun) if item.def_id == f => {
                match result.types.get(fun.params[0].ty) {
                    Type::Tensor(element, _) => Some(*element),
                    _ => None,
                }
            }
            _ => None,
        })
        .unwrap();
    let float_param = fixture.interner.intern("F");
    let size_param = fixture.interner.intern("N");
    let mut requests: Vec<_> = [fixed_ty, applied[0], applied[1], applied[2]]
        .into_iter()
        .map(|ty| AirSpecializationRequest {
            template: f,
            bindings: vec![ResolvedGenericBinding {
                name: m,
                source: GenericBindingSource::Explicit,
                witness: GenericWitness::Type(ty),
            }],
        })
        .collect();
    requests.push(AirSpecializationRequest {
        template: h,
        bindings: vec![
            ResolvedGenericBinding {
                name: float_param,
                source: GenericBindingSource::Explicit,
                witness: GenericWitness::Type(f32_ty),
            },
            ResolvedGenericBinding {
                name: size_param,
                source: GenericBindingSource::Explicit,
                witness: GenericWitness::Size(seven),
            },
        ],
    });
    let report = specialize_checked(
        &mut hir,
        &mut result.radix_lanes,
        &mut result.types,
        &mut fixture.interner,
        &requests,
        SpecializationSelector::AirLane,
        false,
        None,
        &result.resolver,
    );
    assert_eq!(
        report
            .instance_defs
            .iter()
            .filter(|(key, _)| key.template == f)
            .count(),
        2
    );
    let size_instances: Vec<_> = report
        .instance_defs
        .iter()
        .filter(|(key, _)| key.template == sizes)
        .collect();
    assert_eq!(size_instances.len(), 2);
    for (key, def) in report
        .instance_defs
        .iter()
        .filter(|(key, _)| key.template == f)
    {
        let expected = if key.witnesses == vec![GenericWitness::Type(fixed_ty)] {
            3
        } else {
            7
        };
        let function = hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Function(f) if item.def_id == *def => Some(f),
                _ => None,
            })
            .unwrap();
        let radix_hir::HirStatementKind::Expr(expr) =
            &function.body.as_ref().unwrap().statements[0].kind
        else {
            panic!()
        };
        let HirExpressionKind::Call(callee, args, _, _) = &expr.kind else {
            panic!()
        };
        let HirExpressionKind::Path(target) = callee.kind else {
            panic!()
        };
        // Retargeting consumes the explicit arguments after they select the instance.
        assert!(args.is_empty());
        let (size_key, _) = size_instances.iter().find(|(_, id)| *id == target).unwrap();
        let [GenericWitness::Size(index)] = size_key.witnesses.as_slice() else {
            panic!()
        };
        assert_eq!(
            result.types.get_index(*index),
            &IndexExpr::Literal(expected)
        );
        let size_fn = hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Function(f) if item.def_id == target => Some(f),
                _ => None,
            })
            .unwrap();
        let Type::Tensor(_, shape) = result.types.get(size_fn.params[0].ty) else {
            panic!()
        };
        let IndexExpr::Tuple(dims) = result.types.get_index(*shape) else {
            panic!()
        };
        assert_eq!(
            radix_types::evaluate_index_dimension(dims[0], &result.types),
            Ok(Some(expected))
        );
    }
    let h_def = report
        .instance_defs
        .iter()
        .find(|(key, _)| key.template == h)
        .unwrap()
        .1;
    let h_fn = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(fun) if item.def_id == h_def => Some(fun),
            _ => None,
        })
        .unwrap();
    let radix_hir::HirStatementKind::Expr(expr) = &h_fn.body.as_ref().unwrap().statements[0].kind
    else {
        panic!()
    };
    let HirExpressionKind::Call(callee, args, _, _) = &expr.kind else {
        panic!()
    };
    assert!(args.is_empty());
    let HirExpressionKind::Path(target) = callee.kind else {
        panic!()
    };
    let (key, _) = report
        .instance_defs
        .iter()
        .find(|(key, id)| key.template == consume && *id == target)
        .unwrap();
    assert_eq!(
        key.witnesses,
        vec![GenericWitness::Type(f32_ty), GenericWitness::Size(seven)]
    );
    let consume_fn = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(fun) if item.def_id == target => Some(fun),
            _ => None,
        })
        .unwrap();
    let Type::Tensor(element, shape) = result.types.get(consume_fn.params[0].ty) else {
        panic!()
    };
    assert_eq!(*element, f32_ty);
    let IndexExpr::Tuple(dims) = result.types.get_index(*shape) else {
        panic!()
    };
    assert_eq!(
        radix_types::evaluate_index_dimension(dims[0], &result.types),
        Ok(Some(7))
    );
    let g = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if fixture.interner.resolve(f.name) == "g" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap();
    let float_name = fixture.interner.intern("F");
    let float_ty = result.types.primitive(radix_types::Primitive::Float);
    let numeric_request = AirSpecializationRequest {
        template: g,
        bindings: vec![
            ResolvedGenericBinding {
                name: float_name,
                source: GenericBindingSource::Explicit,
                witness: GenericWitness::Type(float_ty),
            },
            ResolvedGenericBinding {
                name: m,
                source: GenericBindingSource::Explicit,
                witness: GenericWitness::Type(applied[2]),
            },
        ],
    };
    let report = specialize_checked(
        &mut hir,
        &mut result.radix_lanes,
        &mut result.types,
        &mut fixture.interner,
        &[numeric_request],
        SpecializationSelector::NumericHost,
        false,
        None,
        &result.resolver,
    );
    assert_eq!(report.instance_defs.len(), 1);
    let function = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if item.def_id == report.instance_defs[0].1 => Some(f),
            _ => None,
        })
        .unwrap();
    let radix_hir::HirStatementKind::Expr(expr) =
        &function.body.as_ref().unwrap().statements[0].kind
    else {
        panic!()
    };
    let HirExpressionKind::Call(_, args, _, _) = &expr.kind else {
        panic!()
    };
    let [arg] = args.as_slice() else {
        panic!("{args:?}")
    };
    let Type::Param(symbol) = result.types.get(*arg) else {
        panic!()
    };
    let Some(ExplicitSize::Name(name)) =
        radix_types::parse_explicit_size(fixture.interner.resolve(*symbol))
    else {
        panic!()
    };
    assert_eq!(radix_types::parse_assoc_size(name), Some(("M", "D")));

    let resolved_request = AirSpecializationRequest {
        template: g,
        bindings: vec![
            ResolvedGenericBinding {
                name: float_name,
                source: GenericBindingSource::Explicit,
                witness: GenericWitness::Type(float_ty),
            },
            ResolvedGenericBinding {
                name: m,
                source: GenericBindingSource::Explicit,
                witness: GenericWitness::Type(fixed_ty),
            },
        ],
    };
    let resolved = specialize_checked(
        &mut hir,
        &mut result.radix_lanes,
        &mut result.types,
        &mut fixture.interner,
        &[resolved_request],
        SpecializationSelector::NumericHost,
        false,
        None,
        &result.resolver,
    );
    assert_eq!(resolved.instance_defs.len(), 1);
    let function = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(fun) if item.def_id == resolved.instance_defs[0].1 => Some(fun),
            _ => None,
        })
        .unwrap();
    let radix_hir::HirStatementKind::Expr(expr) =
        &function.body.as_ref().unwrap().statements[0].kind
    else {
        panic!()
    };
    let HirExpressionKind::Call(callee, args, _, _) = &expr.kind else {
        panic!()
    };
    assert!(matches!(callee.kind, HirExpressionKind::Path(id) if id == sizes));
    let [arg] = args.as_slice() else {
        panic!("{args:?}")
    };
    let Type::Param(symbol) = result.types.get(*arg) else {
        panic!()
    };
    assert_eq!(
        radix_types::parse_explicit_size(fixture.interner.resolve(*symbol)),
        Some(ExplicitSize::Natural(3))
    );
}
