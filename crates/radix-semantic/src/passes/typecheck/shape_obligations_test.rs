use super::*;

#[test]
fn runtime_extent_kernel_call_records_one_relation_and_one_size_binding() {
    let source = r#"
@ kernel
@ public
fn consume<size N>(tensor<f32, [N]> values) → void {}

main {
    let signed n ← 4
    let tensor<f32, [size n]> values ← tf32[size n] {}
    consume(values)
}
"#;
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(result.is_ok(), "{:?}", result.diagnostics);

    assert_eq!(result.result.shape_obligations.calls.len(), 1);
    let (call, relations) = result
        .result
        .shape_obligations
        .calls
        .iter()
        .next()
        .expect("kernel call should retain its runtime boundary relation");
    assert_eq!(relations.len(), 1, "{relations:?}");
    assert_eq!(relations[0].boundary, ShapeRelationBoundary::Call);

    let bindings = result
        .result
        .shape_obligations
        .call_size_bindings
        .get(call)
        .expect("the generic size witness should be bound at this call");
    assert_eq!(bindings.len(), 1, "{bindings:?}");
    assert_eq!(bindings[0].parameter, 0);
}

#[test]
fn runtime_extent_to_fixed_call_is_rejected_with_generic_remedy() {
    let source = r#"
@ kernel
@ public
fn first(tf32[4] xs) → tf32[4] {
    return xs * 2.0
}

main {
    let size N ← 4
    let tensor<f32, [size N]> a ← tf32[size N] {}
    print first(a)
}
"#;
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(
        !result.is_ok(),
        "fixed-size kernel call with a runtime extent was accepted"
    );
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|diagnostic| {
            diagnostic.is_error()
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::RuntimeExtentFixedCallUnsupported)
        })
        .expect("the checker should explain the unsupported runtime-to-fixed call");
    let help = crate::catalog_semantic::semantic_help_for_id(
        diagnostic.diagnostic_id,
        diagnostic.kind,
        &diagnostic.args,
    )
    .expect("the fixed-call diagnostic has issue-specific help");
    assert!(help.contains("<size N>"), "help: {help}");
    assert!(help.contains("tf32[4]"), "help: {help}");
}

#[test]
fn duplicate_call_relations_ignore_spans_and_resolve_distinct_ids() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let call = HirId(43);
    checker.shape_site.call = Some(call);

    let left = checker
        .types
        .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(
            11,
        ))));
    let right = checker
        .types
        .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(
            12,
        ))));
    checker.record_shape_relation(
        left,
        right,
        radix_lexer::Span::new(1, 2),
        ShapeRelationBoundary::Call,
    );

    let duplicate_left =
        checker
            .types
            .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(
                11,
            ))));
    let duplicate_right =
        checker
            .types
            .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(
                12,
            ))));
    assert_ne!(left, duplicate_left);
    assert_ne!(right, duplicate_right);
    checker.record_shape_relation(
        duplicate_left,
        duplicate_right,
        radix_lexer::Span::new(3, 4),
        ShapeRelationBoundary::Call,
    );

    let relations = checker
        .shape_obligations
        .calls
        .get(&call)
        .expect("the first call relation remains recorded");
    assert_eq!(relations.len(), 1);
    assert_eq!(relations[0].span, radix_lexer::Span::new(1, 2));
}

#[test]
fn dynamic_call_shape_mismatch_becomes_a_call_obligation() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let call = HirId(41);
    let actual_dim = checker
        .types
        .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(7))));
    let expected_dim = checker
        .types
        .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(8))));
    let actual_shape = checker
        .types
        .intern_index(IndexExpr::Tuple(vec![actual_dim]));
    let expected_shape = checker
        .types
        .intern_index(IndexExpr::Tuple(vec![expected_dim]));
    checker.shape_site.call = Some(call);
    checker.shape_site.argument = Some(1);

    let unified = checker
        .unify_shape_at_boundary(actual_shape, expected_shape, radix_lexer::Span::default())
        .expect("call context should use the runtime shape path")
        .expect("dynamic extents should be deferred to the call boundary");

    assert!(matches!(
        checker.types.get_index(unified),
        IndexExpr::Tuple(_)
    ));
    let relations = checker
        .shape_obligations
        .calls
        .get(&call)
        .expect("call relation should be keyed by the outer HIR call");
    assert_eq!(relations.len(), 1);
    assert_eq!(relations[0].boundary, ShapeRelationBoundary::Call);
    assert!(matches!(
        checker.types.get_index(relations[0].left),
        IndexExpr::Runtime(RuntimeExtentId::CallArgumentAxis {
            argument: 1,
            axis: 0
        })
    ));
    assert_eq!(relations[0].right, expected_dim);
}

#[test]
fn dynamic_return_shape_mismatch_becomes_a_return_obligation() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let function = DefId(8);
    let expression = HirId(45);
    let actual_dim = checker
        .types
        .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(9))));
    let expected_dim =
        checker
            .types
            .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(
                10,
            ))));
    let actual = checker
        .types
        .intern_index(IndexExpr::Tuple(vec![actual_dim]));
    let expected = checker
        .types
        .intern_index(IndexExpr::Tuple(vec![expected_dim]));
    checker.fn_scope.def_id = Some(function);
    checker.shape_site.return_expr = Some(expression);

    checker
        .unify_shape_at_boundary(actual, expected, radix_lexer::Span::default())
        .expect("return context should use the runtime shape path")
        .expect("dynamic return shapes should be checked before return");

    let relations = checker
        .shape_obligations
        .functions
        .get(&function)
        .expect("return relation should be stored with its function");
    assert_eq!(relations.len(), 1);
    assert_eq!(relations[0].boundary, ShapeRelationBoundary::FunctionReturn);
    assert!(matches!(
        checker.types.get_index(relations[0].left),
        IndexExpr::Runtime(RuntimeExtentId::ExpressionAxis {
            expression: 45,
            axis: 0
        })
    ));
    assert_eq!(relations[0].right, expected_dim);
}

#[test]
fn static_call_shape_mismatch_remains_a_type_error() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    checker.shape_site.call = Some(HirId(42));
    checker.shape_site.argument = Some(0);
    let actual_dim = checker.types.intern_index(IndexExpr::Literal(2));
    let expected_dim = checker.types.intern_index(IndexExpr::Literal(3));
    let actual = checker
        .types
        .intern_index(IndexExpr::Tuple(vec![actual_dim]));
    let expected = checker
        .types
        .intern_index(IndexExpr::Tuple(vec![expected_dim]));

    assert!(
        checker
            .unify_shape_at_boundary(actual, expected, radix_lexer::Span::default())
            .expect("call context should use the runtime shape path")
            .is_err()
    );
    assert!(checker.shape_obligations.calls.is_empty());
    assert_eq!(checker.errors.len(), 1);
}

#[test]
fn affine_call_shape_keeps_actual_dimension_after_solving_generic_base() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    checker.shape_site.call = Some(HirId(46));
    checker.shape_site.argument = Some(0);
    let size = checker.fresh_index_hole();
    let expected_dim = radix_types::add_index_constant(&mut checker.types, size, -1)
        .expect("affine generic dimension");
    let actual_dim = checker.types.intern_index(IndexExpr::Literal(3));
    let actual = checker
        .types
        .intern_index(IndexExpr::Tuple(vec![actual_dim]));
    let expected = checker
        .types
        .intern_index(IndexExpr::Tuple(vec![expected_dim]));

    let unified = checker
        .unify_shape_at_boundary(actual, expected, radix_lexer::Span::default())
        .expect("call context should use the runtime shape path")
        .expect("N - 1 should infer N from a concrete actual shape");
    let IndexExpr::Tuple(dims) = checker.types.get_index(unified) else {
        panic!("expected a rank-one shape");
    };
    assert!(matches!(
        checker.types.get_index(dims[0]),
        IndexExpr::Literal(3)
    ));
    let inferred_size = checker.canonicalize_index(size);
    assert!(matches!(
        checker.types.get_index(inferred_size),
        IndexExpr::Literal(4)
    ));
}

#[test]
fn concrete_inexact_generic_division_rejects_instead_of_becoming_runtime_relation() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let size = checker.fresh_index_hole();
    let five = checker.types.intern_index(IndexExpr::Literal(5));
    {
        let mut unifier = checker.index_infer.unifier(checker.types);
        unifier
            .unify(size, five)
            .expect("first argument binds D = 5");
    }
    let divided = radix_types::divide_index_exact(checker.types, size, 2)
        .expect("symbolic exact-divide term");
    let actual_dim = checker.types.intern_index(IndexExpr::Literal(2));
    let actual = checker
        .types
        .intern_index(IndexExpr::Tuple(vec![actual_dim]));
    let expected = checker.types.intern_index(IndexExpr::Tuple(vec![divided]));
    checker.shape_site.call = Some(HirId(47));
    checker.shape_site.argument = Some(1);

    assert!(
        checker
            .unify_shape_at_boundary(actual, expected, radix_lexer::Span::default())
            .expect("call context should use the runtime shape path")
            .is_err()
    );
    assert!(checker.shape_obligations.calls.is_empty());
    assert!(checker.errors.iter().any(|error| {
        error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::IncompatibleTensorIndex)
    }));
}

#[test]
fn same_runtime_local_extent_keeps_declared_tensor_shape_consistent() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let n = checker
        .types
        .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(
            21,
        ))));
    let two = checker.types.intern_index(IndexExpr::Literal(2));
    let shape = checker.types.intern_index(IndexExpr::Tuple(vec![n, two]));
    let element = checker
        .types
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let tensor = checker.types.tensor_with_shape(element, shape);

    let unified = checker.unify_carrier_assign(
        tensor,
        tensor,
        radix_lexer::Span::default(),
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );

    assert!(matches!(checker.types.get(unified), Type::Tensor(_, _)));
    assert!(checker.errors.is_empty());
}

#[test]
fn unrelated_runtime_local_initializer_is_rejected_without_false_shape_fact() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let actual_n = checker
        .types
        .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(
            22,
        ))));
    let expected_n =
        checker
            .types
            .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(
                23,
            ))));
    let two = checker.types.intern_index(IndexExpr::Literal(2));
    let actual_shape = checker
        .types
        .intern_index(IndexExpr::Tuple(vec![actual_n, two]));
    let expected_shape = checker
        .types
        .intern_index(IndexExpr::Tuple(vec![expected_n, two]));
    let element = checker
        .types
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let actual = checker.types.tensor_with_shape(element, actual_shape);
    let expected = checker.types.tensor_with_shape(element, expected_shape);

    let unified = checker.unify_carrier_assign(
        actual,
        expected,
        radix_lexer::Span::default(),
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );

    assert!(matches!(checker.types.get(unified), Type::Error));
    assert!(!checker.errors.is_empty());
    assert!(checker.shape_obligations.calls.is_empty());
    assert!(checker.shape_obligations.functions.is_empty());
}

#[test]
fn runtime_tensor_constructor_and_annotation_share_the_same_local_extent() {
    let source = r#"
fn runtime_extent(signed value) → signed { return value }

main {
    let signed n ← runtime_extent(2)
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    let tf32[size n, 2] tensor ← flat ↦ tf32[size n, 2]
    let tf32[size n, 2] same_shape ← tensor
    print same_shape.shape()
}
"#;
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn unrelated_runtime_local_annotation_is_rejected() {
    // Z3 (47bd2c173): a bare value name in an annotation extent is the invisible
    // int-to-size crossing and is refused before any shape comparison, so the
    // unrelated-extents source is rejected at the annotation, not at the unifier.
    // The unifier-level rejection is pinned by
    // `unrelated_runtime_local_initializer_is_rejected_without_false_shape_fact`.
    let source = r#"
fn runtime_extent(signed value) → signed { return value }

main {
    let signed n ← runtime_extent(2)
    let signed m ← runtime_extent(3)
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let tf32[m, 2] tensor_m ← flat ↦ tf32[size m, 2]
    let tf32[n, 2] invalid ← tensor_m
    print invalid.shape()
}
"#;
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(
        !result.is_ok(),
        "source with unrelated extents was accepted"
    );
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.is_error()
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::AnnotationExtentBareValueName)
        }),
        "diagnostics: {:?}",
        result.diagnostics
    );
}

#[test]
fn whole_shape_hole_does_not_infer_an_unknown_rank_at_a_call() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    checker.shape_site.call = Some(HirId(43));
    checker.shape_site.argument = Some(0);
    let unknown_rank = checker.fresh_index_hole();
    let three = checker.types.intern_index(IndexExpr::Literal(3));
    let rank_one = checker.types.intern_index(IndexExpr::Tuple(vec![three]));

    assert!(
        checker
            .unify_shape_at_boundary(unknown_rank, rank_one, radix_lexer::Span::default())
            .expect("call context should enforce the rank rule")
            .is_err()
    );
    assert!(checker.errors.iter().any(|error| {
        error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::CannotInferTensorShape)
    }));
    assert!(checker.shape_obligations.calls.is_empty());
}

#[test]
fn runtime_size_binding_uses_generic_ordinal_and_keeps_runtime_source() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut interner = radix_lexer::Interner::new();
    let n = interner.intern("N");
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    let scalar = checker
        .types
        .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarParameter {
            parameter: 2,
        }));
    let witness = radix_types::add_index_constant(&mut checker.types, scalar, -1)
        .expect("runtime affine extent");
    checker.shape_site.call = Some(HirId(44));
    let params = [radix_types::GenericParamDescriptor {
        domain: None,
        name: n,
        sort: radix_types::GenericParamSort::Size,
        constraint: radix_types::TypeParamConstraint::Any,
        default: None,
    }];
    let mut shape_vars = FxHashMap::default();
    shape_vars.insert(n, witness);

    let runtime_symbols = checker.capture_runtime_call_size_bindings(
        &params,
        &shape_vars,
        radix_lexer::Span::default(),
    );

    assert!(runtime_symbols.contains(&n));
    let binding = checker
        .shape_obligations
        .call_size_bindings
        .get(&HirId(44))
        .and_then(|rows| rows.first())
        .expect("dynamic size witness should be retained for backend lowering");
    assert_eq!(binding.parameter, 0);
    assert_eq!(binding.witness, witness);
    assert!(matches!(
        checker.types.get_index(binding.witness),
        IndexExpr::Affine {
            base,
            offset: -1
        } if matches!(checker.types.get_index(*base), IndexExpr::Runtime(
            RuntimeExtentId::ScalarParameter { parameter: 2 }
        ))
    ));
}

#[test]
fn affine_record_field_size_binding_uses_formal_axes_and_checks_repeats() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut interner = radix_lexer::Interner::new();
    let n = interner.intern("N");
    let grid = interner.intern("grid");
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    let element = checker
        .types
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let param_n = checker.types.intern_index(IndexExpr::Param(n));
    let shape_n_minus_one = radix_types::add_index_constant(&mut checker.types, param_n, -1)
        .expect("symbolic affine dimension");
    let shape = checker
        .types
        .intern_index(IndexExpr::Tuple(vec![shape_n_minus_one]));
    let tensor = checker.types.tensor_with_shape(element, shape);
    let record = checker.types.record(vec![(grid, tensor)]);
    let parameter = |def_id, name| HirParam {
        def_id,
        name,
        ty: record,
        mode: radix_hir::HirParamMode::Mut,
        optional: false,
        sponte: false,
        default: None,
        span: radix_lexer::Span::default(),
    };
    let generic = radix_hir::HirTypeParam {
        domain: None,
        def_id: DefId(9),
        kind: radix_syntax::GenericParamKind::Size,
        name: n,
        span: radix_lexer::Span::default(),
        constraint: radix_hir::HirTypeParamConstraint::Any,
        default: None,
    };
    checker.fn_scope.def_id = Some(DefId(10));
    checker.install_function_shape_sources(
        &[generic],
        &[parameter(DefId(11), n), parameter(DefId(12), n)],
    );

    let size_binding = checker
        .shape_obligations
        .function_size_bindings
        .get(&DefId(10))
        .and_then(|rows| rows.first())
        .expect("generic size should be witnessed by the first formal axis");
    assert_eq!(size_binding.parameter, 0);
    let IndexExpr::Affine { base, offset: 1 } = checker.types.get_index(size_binding.witness)
    else {
        panic!("generic size witness should add one to the first field axis");
    };
    assert!(matches!(
        checker.types.get_index(*base),
        IndexExpr::Runtime(RuntimeExtentId::FunctionParameterFieldAxis {
            parameter: 0,
            fields,
            axis: 0
        }) if fields.as_slice() == &[grid]
    ));
    let relations = checker
        .shape_obligations
        .functions
        .get(&DefId(10))
        .expect("repeated size symbol should create an entry relation");
    assert_eq!(relations.len(), 1);
    assert_eq!(relations[0].boundary, ShapeRelationBoundary::FunctionEntry);
    assert!(matches!(
        checker.types.get_index(relations[0].left),
        IndexExpr::Runtime(RuntimeExtentId::FunctionParameterFieldAxis {
            parameter: 1,
            fields,
            axis: 0
        }) if fields.as_slice() == &[grid]
    ));

    checker.shape_site.call = Some(HirId(44));
    let call_witness = checker.runtime_substitute_shape_params(param_n);
    let IndexExpr::Affine { base, offset: 1 } = checker.types.get_index(call_witness) else {
        panic!("caller record witness should retain the inverse affine offset");
    };
    assert!(
        matches!(
            checker.types.get_index(*base),
            IndexExpr::Runtime(RuntimeExtentId::TensorFieldAxis { binding: DefId(11), fields, axis: 0 })
                if fields.as_slice() == &[grid]
        ),
        "a nested call reads the caller record binding, not callee parameter 0"
    );
}

#[test]
fn list_element_size_binding_is_witnessed_by_the_first_element_after_tensor_axes() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut interner = radix_lexer::Interner::new();
    let n = interner.intern("N");
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    let element = checker
        .types
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let param_n = checker.types.intern_index(IndexExpr::Param(n));
    let shape = checker.types.intern_index(IndexExpr::Tuple(vec![param_n]));
    let tensor = checker.types.tensor_with_shape(element, shape);
    let list = checker.types.array(tensor);
    let parameter = |def_id, ty| HirParam {
        def_id,
        name: n,
        ty,
        mode: radix_hir::HirParamMode::Mut,
        optional: false,
        sponte: false,
        default: None,
        span: radix_lexer::Span::default(),
    };
    let generic = radix_hir::HirTypeParam {
        domain: None,
        def_id: DefId(9),
        kind: radix_syntax::GenericParamKind::Size,
        name: n,
        span: radix_lexer::Span::default(),
        constraint: radix_hir::HirTypeParamConstraint::Any,
        default: None,
    };

    // The list comes first, but a tensor parameter supplies the size when there is one.
    checker.fn_scope.def_id = Some(DefId(10));
    checker.install_function_shape_sources(
        &[generic.clone()],
        &[parameter(DefId(11), list), parameter(DefId(12), tensor)],
    );
    let binding = checker
        .shape_obligations
        .function_size_bindings
        .get(&DefId(10))
        .and_then(|rows| rows.first())
        .expect("size should be witnessed");
    assert!(matches!(
        checker.types.get_index(binding.witness),
        IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
            parameter: 1,
            axis: 0
        })
    ));

    // A list alone carries the size through its first element, and a nested call reads the
    // caller's list binding.
    checker.fn_scope.shape_sources.sources.clear();
    checker.fn_scope.shape_sources.call_sources.clear();
    checker.fn_scope.def_id = Some(DefId(20));
    checker.install_function_shape_sources(&[generic], &[parameter(DefId(21), list)]);
    let binding = checker
        .shape_obligations
        .function_size_bindings
        .get(&DefId(20))
        .and_then(|rows| rows.first())
        .expect("a list of tensors should witness its size");
    assert!(matches!(
        checker.types.get_index(binding.witness),
        IndexExpr::Runtime(RuntimeExtentId::FunctionParameterElementAxis {
            parameter: 0,
            axis: 0
        })
    ));
    assert!(
        checker
            .shape_obligations
            .functions
            .get(&DefId(20))
            .is_none_or(Vec::is_empty),
        "a list element has no entry equation"
    );
    checker.shape_site.call = Some(HirId(44));
    let call_witness = checker.runtime_substitute_shape_params(param_n);
    assert!(matches!(
        checker.types.get_index(call_witness),
        IndexExpr::Runtime(RuntimeExtentId::TensorBindingElementAxis {
            binding: DefId(21),
            axis: 0
        })
    ));
}

fn tensor_param(
    checker: &mut TypeChecker<'_>,
    def_id: DefId,
    name: radix_lexer::Symbol,
    dim: IndexId,
) -> HirParam {
    let element = checker
        .types
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = checker.types.intern_index(IndexExpr::Tuple(vec![dim]));
    HirParam {
        def_id,
        name,
        ty: checker.types.tensor_with_shape(element, shape),
        mode: radix_hir::HirParamMode::Mut,
        optional: false,
        sponte: false,
        default: None,
        span: radix_lexer::Span::default(),
    }
}

fn size_param(def_id: DefId, name: radix_lexer::Symbol) -> radix_hir::HirTypeParam {
    radix_hir::HirTypeParam {
        domain: None,
        def_id,
        kind: radix_syntax::GenericParamKind::Size,
        name,
        span: radix_lexer::Span::default(),
        constraint: radix_hir::HirTypeParamConstraint::Any,
        default: None,
    }
}

fn entry_relation_count(device_function: bool, static_extent: bool) -> usize {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut interner = radix_lexer::Interner::new();
    let n = interner.intern("N");
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    let dim = if static_extent {
        checker.types.intern_index(IndexExpr::Literal(5))
    } else {
        checker.types.intern_index(IndexExpr::Param(n))
    };
    let first = tensor_param(&mut checker, DefId(11), n, dim);
    let second = tensor_param(&mut checker, DefId(12), n, dim);
    checker.fn_scope.def_id = Some(DefId(10));
    checker.set_device_function_for_test(device_function);
    let generics = if static_extent {
        vec![]
    } else {
        vec![size_param(DefId(9), n)]
    };
    checker.install_function_shape_sources(&generics, &[first, second]);
    checker
        .shape_obligations
        .functions
        .get(&DefId(10))
        .map_or(0, Vec::len)
}

#[test]
fn host_function_keeps_the_repeated_size_entry_check() {
    assert_eq!(entry_relation_count(false, false), 1);
}

#[test]
fn device_function_records_no_entry_shape_relation() {
    // Q3: kernels and kernel fragments are checked at the typed call site
    // and the host launch boundary, never by a runtime call at entry.
    assert_eq!(entry_relation_count(true, false), 0);
}

#[test]
fn statically_known_extent_records_no_entry_shape_relation() {
    // A literal extent is a compile-time fact proven at each typed call site.
    assert_eq!(entry_relation_count(false, true), 0);
    assert_eq!(entry_relation_count(true, true), 0);
}

#[test]
fn whole_shape_generic_hole_is_left_to_the_ordinary_unifier() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let actual_dim = checker.types.intern_index(IndexExpr::Literal(2));
    let actual_shape = checker
        .types
        .intern_index(IndexExpr::Tuple(vec![actual_dim, actual_dim]));
    let hole = checker.fresh_index_hole();
    checker.shape_site.call = Some(HirId(41));
    checker.shape_site.argument = Some(0);

    assert!(
        checker
            .unify_shape_at_boundary(actual_shape, hole, radix_lexer::Span::default())
            .is_none(),
        "a root `size Shape` hole must fall through to ordinary unification"
    );
    assert!(checker.shape_obligations.calls.is_empty());
}

#[test]
fn callers_own_size_param_binds_the_callee_hole_without_runtime_rebase() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut interner = radix_lexer::Interner::new();
    let m = interner.intern("M");
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    let caller_dim = checker.types.intern_index(IndexExpr::Param(m));
    let actual_shape = checker
        .types
        .intern_index(IndexExpr::Tuple(vec![caller_dim]));
    let hole_dim = checker.fresh_index_hole();
    let expected_shape = checker.types.intern_index(IndexExpr::Tuple(vec![hole_dim]));
    checker.shape_site.call = Some(HirId(42));
    checker.shape_site.argument = Some(0);

    let unified = checker
        .unify_shape_at_boundary(actual_shape, expected_shape, radix_lexer::Span::default())
        .expect("call context should use the runtime shape path")
        .expect("a rigid caller size parameter should unify with a hole");

    let IndexExpr::Tuple(dims) = checker.types.get_index(unified).clone() else {
        panic!("tuple shape should stay a tuple");
    };
    let bound = checker.resolve_index(hole_dim);
    assert_eq!(bound, caller_dim, "hole binds the caller's own parameter");
    assert_eq!(checker.resolve_index(dims[0]), caller_dim);
    assert!(checker.shape_obligations.calls.is_empty());
}

#[test]
fn rank_tuple_size_argument_records_no_entry_shape_relation() {
    // `Pondo<[D]>` passes a rank tuple where the genus expects one extent. A
    // non-scalar term has no per-axis equation, so no entry relation (which
    // no backend could lower) is recorded for it.
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut interner = radix_lexer::Interner::new();
    let name = interner.intern("w");
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    let literal = checker.types.intern_index(IndexExpr::Literal(1));
    let rank_tuple = checker.types.intern_index(IndexExpr::Tuple(vec![literal]));
    let param = tensor_param(&mut checker, DefId(11), name, rank_tuple);
    checker.fn_scope.def_id = Some(DefId(10));
    checker.install_function_shape_sources(&[], &[param]);
    assert!(checker.shape_obligations.functions.is_empty());
}

#[test]
fn unresolved_actual_shape_binds_to_a_whole_shape_expectation() {
    // `return data ↦ tensor<T, Shape>` in `fn f<size Shape>(...) →
    // tensor<T, Shape>`: the intrinsic's root hole meets the rigid whole-shape
    // parameter, which has no rank either. Ordinary unification binds it.
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut interner = radix_lexer::Interner::new();
    let shape = interner.intern("Shape");
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker.shape_site.return_expr = Some(HirId(44));
    let unresolved = checker.fresh_index_hole();
    let whole_shape = checker.types.intern_index(IndexExpr::Param(shape));

    assert!(
        checker
            .unify_shape_at_boundary(unresolved, whole_shape, radix_lexer::Span::default())
            .is_none()
    );
    assert!(checker.errors.is_empty());
}

#[test]
fn functions_own_size_param_returns_with_its_identity_and_no_relation() {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut interner = radix_lexer::Interner::new();
    let n = interner.intern("N");
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    let function = DefId(8);
    let own_dim = checker.types.intern_index(IndexExpr::Param(n));
    let formal_witness =
        checker
            .types
            .intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
                parameter: 0,
                axis: 0,
            }));
    let shape = checker.types.intern_index(IndexExpr::Tuple(vec![own_dim]));
    checker.fn_scope.def_id = Some(function);
    checker.shape_site.return_expr = Some(HirId(45));
    checker
        .fn_scope
        .shape_sources
        .sources
        .insert(n, formal_witness);

    let unified = checker
        .unify_shape_at_boundary(shape, shape, radix_lexer::Span::default())
        .expect("return context should use the runtime shape path")
        .expect("the function's own size parameter matches itself");

    let IndexExpr::Tuple(dims) = checker.types.get_index(unified).clone() else {
        panic!("tuple shape should stay a tuple");
    };
    assert_eq!(
        dims,
        vec![own_dim],
        "the returned axis keeps the symbolic N"
    );
    assert!(
        checker.shape_obligations.functions.is_empty(),
        "N == N is a compile-time identity, not a runtime return relation"
    );
}

#[test]
fn concrete_function_kernel_call_over_applied_class_fields_succeeds() {
    let source = r#"
class Workspace<size D> {
    mut tensor<f32, [D]> xn
    let tensor<f32, [D]> w
    mut tensor<f32, [D]> q
}

@ kernel
@ public
fn fixed_scale(tensor<f32, [4]> x, mut tensor<f32, [4]> o) → void {
    o ⇇ x * 2.0
}

@ kernel
@ public
fn generic_scale<size D>(tensor<f32, [D]> w, tensor<f32, [D]> x, mut tensor<f32, [D]> o) → void {
    o ⇇ x + w
}

@ public
fn step_mut(mut Workspace<4> ws, tensor<f32, [4]> w) → void {
    fixed_scale(ws.xn, mut ws.q)
    generic_scale(w, ws.xn, mut ws.q)
}

@ public
fn step_ref(ref Workspace<4> ws, mut tensor<f32, [4]> out) → void {
    fixed_scale(ws.xn, mut out)
    generic_scale(ws.w, ws.xn, mut out)
}
"#;
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
}

#[test]
fn optional_tensor_field_before_required_does_not_steal_size_witness() {
    let source = r#"
class OnlyOpt<size N> {
    let tensor<f32, [N]> extra optional
}

class OptFirst<size N> {
    let tensor<f32, [N]> extra optional
    let tensor<f32, [N]> buf
}

@ public
fn go_only_opt<size N>(OnlyOpt<N> ge, tensor<f32, [N]> gdom) → void {
    let _ x ← gdom
}

@ public
fn go_opt_first<size N>(OptFirst<N> ge) → void {
    let _ x ← ge.buf
}
"#;
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let analyzed = crate::test_support::analyze_source_with_config(source, config);
    assert!(analyzed.is_ok(), "{:?}", analyzed.diagnostics);
    let interner = &analyzed.interner;
    for (fn_name, expected_field) in [("go_only_opt", None), ("go_opt_first", Some("buf"))] {
        let def_id = analyzed
            .hir
            .as_ref()
            .expect("hir")
            .items
            .iter()
            .find_map(|item| match &item.kind {
                radix_hir::HirItemKind::Function(func)
                    if interner.resolve(func.name) == fn_name =>
                {
                    Some(item.def_id)
                }
                _ => None,
            })
            .expect("function def_id");
        let bindings = analyzed
            .result
            .shape_obligations
            .function_size_bindings
            .get(&def_id)
            .expect("size binding for N");
        assert_eq!(bindings.len(), 1);
        match (
            analyzed.types.get_index(bindings[0].witness),
            expected_field,
        ) {
            (
                IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis { parameter, .. }),
                None,
            ) => {
                assert_eq!(
                    *parameter, 1,
                    "required gdom must witness N before optional ge"
                );
            }
            (
                IndexExpr::Runtime(RuntimeExtentId::FunctionParameterFieldAxis {
                    parameter,
                    fields,
                    ..
                }),
                Some(field),
            ) => {
                assert_eq!(*parameter, 0);
                assert_eq!(fields.len(), 1);
                assert_eq!(
                    interner.resolve(fields[0]),
                    field,
                    "required buf must witness N before optional extra"
                );
            }
            (other, expected) => {
                panic!("unexpected witness for {fn_name} (expected {expected:?}): {other:?}")
            }
        }
    }
}

#[test]
fn union_none_generic_tensor_param_accepts_concrete_tensor() {
    let source = r#"
fn u4<size N>(tensor<f32, [N]> gdom, mut tensor<f32, [N]> gout, tensor<f32, [N]> ∪ none gx) → void {
    if gx ⊭ none {
        let _ y ← gx
    } else {
        let _ y ← gdom
    }
}

main {
    let tensor<f32, [4]> dom ← tf32[4] {}
    mut tensor<f32, [4]> out ← tf32[4] {}
    u4(dom, mut out, dom)
    u4(dom, mut out, null)
}
"#;
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let analyzed = crate::test_support::analyze_source_with_config(source, config);
    assert!(analyzed.is_ok(), "{:?}", analyzed.diagnostics);
}

#[test]
fn finite_recursive_reapplication_preserves_tensor_field_witness() {
    let source = r#"
class Carrier<T, size N> {
    let Carrier<tensor<f32, [N]>, N> next optional
    let T value
}
@ public
fn use_carrier<size N>(Carrier<f32, N> carrier) → void {}
"#;
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let analyzed = crate::test_support::analyze_source_with_config(source, config);
    assert!(analyzed.is_ok(), "{:?}", analyzed.diagnostics);
    let def = analyzed
        .hir
        .as_ref()
        .unwrap()
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(func)
                if analyzed.interner.resolve(func.name) == "use_carrier" =>
            {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap();
    let bindings = analyzed
        .result
        .shape_obligations
        .function_size_bindings
        .get(&def)
        .expect("nested tensor supplies N");
    assert_eq!(bindings.len(), 1);
    match analyzed.types.get_index(bindings[0].witness) {
        IndexExpr::Runtime(RuntimeExtentId::FunctionParameterFieldAxis { fields, .. }) => {
            let names: Vec<_> = fields
                .iter()
                .map(|name| analyzed.interner.resolve(*name))
                .collect();
            assert_eq!(names, ["next", "value"]);
        }
        witness => panic!("unexpected witness: {witness:?}"),
    }
}
