//! Exercise test-package linking with a ten-size bank and list-of-tensor fields.

use super::*;

#[test]
fn eight_large_bank_tests_link() {
    let dir = crate::test_support::test_temp_dir("large-bank-test-link");
    let src = dir.as_ref().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(dir.as_ref().join("faber.toml"), "[package]\nname = \"large-bank\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n").unwrap();
    fs::write(
        src.join("main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    print \"ok\"\n}\n",
    )
    .unwrap();
    fs::write(
        src.join("suite.fab"),
        include_str!("../../../corpus/behavior/test-section/ten-size-tensor-bank/main.fab"),
    )
    .unwrap();
    let root = dir.as_ref().to_path_buf();
    let config = Config::default().with_library_home(root.clone());
    let mut package = crate::analyze::analyze_package_for_tests(
        &config,
        &root,
        None,
        &crate::test_support::test_analysis_seams(),
    )
    .unwrap_or_else(|errors| panic!("analysis: {errors:?}"));
    let path = src.join("suite.fab::test");
    let (id, _) = package.node_by_path(&path).expect("test unit");
    let id = id.clone();
    let included = package.imports.local_closure(std::iter::once(&id));
    package.nodes.retain(|key, _| included.contains(key));
    package.entry = Some(id.clone());
    package.roots = vec![id];
    let functions: Vec<_> = package
        .nodes
        .values()
        .filter(|unit| unit.path == path)
        .flat_map(|unit| {
            unit.analysis.hir.items.iter().filter_map(move |item| {
                if let HirItemKind::Function(function) = &item.kind
                    && function.test.is_some()
                {
                    Some((unit.path.clone(), item.def_id))
                } else {
                    None
                }
            })
        })
        .collect();
    assert_eq!(functions.len(), 8);
    let scope = TestPackageScope::for_program(&package, functions.clone());
    with_linked_test_package_lowered_mir(
        package,
        &scope,
        &config,
        &crate::test_support::test_mir_seams(),
        |lowered, ids| {
            assert_eq!(ids.len(), 8);
            #[cfg(feature = "mir-clif")]
            for (index, (path, def)) in functions.iter().enumerate() {
                let entry = ids[&(path.clone(), *def)];
                let session = faber_cli::package::CaseDeviceSession::Absent;
                let mut executor = faber_cli::package::JitCaseExecutor::new(
                    |_| Some(entry),
                    |id| {
                        faber_cli::package::run_test_case(
                            &lowered.validated,
                            &lowered.interner,
                            id,
                            &session,
                        )
                    },
                );
                let case = proba::TestCase {
                    def_id: *def,
                    name: format!("bank {index}"),
                    suite_path: "suite.fab".to_owned(),
                    span: radix_module::lexer::Span::default(),
                    modifiers: Vec::new(),
                };
                let attempt = proba::CaseExecutor::run_attempt(
                    &mut executor,
                    &case,
                    Some(std::time::Duration::from_secs(45)),
                );
                assert!(
                    matches!(attempt.verdict, proba::AttemptVerdict::Completed),
                    "case {index}: {attempt:?}"
                );
            }
            #[cfg(not(feature = "mir-clif"))]
            let _ = lowered;
        },
    )
    .unwrap_or_else(|errors| panic!("test linking: {errors:?}"));
}

#[test]
fn large_bank_refusal_retains_runtime_shape_issue() {
    let dir = crate::test_support::test_temp_dir("large-bank-shape-refusal");
    let entry = dir.as_ref().join("main.fab");
    fs::write(
        &entry,
        include_str!("../../../corpus/behavior/tensor/return-only-runtime-size-without-explicit-argument-is-refused/main.fab"),
    )
    .unwrap();
    let errors = with_interpreted_lowered_package_mir(
        &Config::default(),
        &entry,
        &crate::test_support::test_mir_seams(),
        |_| (),
    )
    .expect_err("runtime size without a formal carrier must be refused");
    assert!(errors.iter().any(|error| {
        error.diagnostic_id
            == Some(radix_module::diagnostics::DiagnosticId::InvalidMirRuntimeGenericShapeHasNoStableFormalCarrierWitness)
    }), "expected specific package refusal: {errors:?}");
}

#[cfg(feature = "mir-clif")]
#[test]
fn forwarded_size_supplies_hidden_scalar_carrier() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-program/tests/fixtures/forwarded-size-carrier");
    let path = root.join("src/main.fab::test");
    let config = Config::default();
    let mut package = crate::analyze::analyze_package_for_tests(
        &config,
        &root,
        None,
        &crate::test_support::test_analysis_seams(),
    )
    .expect("analyze fixture");
    let (id, unit) = package.node_by_path(&path).expect("test unit");
    let cases = proba::inventory_cases(&unit.analysis.hir, &unit.analysis.interner);
    let case = cases
        .iter()
        .find(|case| case.name == "generic allocator linkage")
        .unwrap()
        .clone();
    let case_id = case.def_id;
    let id = id.clone();
    let included = package.imports.local_closure(std::iter::once(&id));
    package.nodes.retain(|key, _| included.contains(key));
    package.entry = Some(id.clone());
    package.roots = vec![id];
    let scope = TestPackageScope::for_program(&package, vec![(path.clone(), case_id)]);
    with_linked_test_package_lowered_mir(
        package,
        &scope,
        &config,
        &crate::test_support::test_mir_seams(),
        |lowered, ids| {
            let entry = ids[&(path.clone(), case_id)];
            let session = faber_cli::package::CaseDeviceSession::Absent;
            let mut executor = faber_cli::package::JitCaseExecutor::new(
                |_| Some(entry),
                |id| {
                    faber_cli::package::run_test_case(
                        &lowered.validated,
                        &lowered.interner,
                        id,
                        &session,
                    )
                },
            );
            let attempt = proba::CaseExecutor::run_attempt(
                &mut executor,
                &case,
                Some(std::time::Duration::from_secs(20)),
            );
            assert!(
                matches!(attempt.verdict, proba::AttemptVerdict::Completed),
                "{attempt:?}"
            );
        },
    )
    .expect("link fixture");
}

#[cfg(feature = "mir-clif")]
#[test]
fn imported_owner_keeps_private_field_before_public_field() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-program/tests/fixtures/private-field-order/probe.fab");
    let path = PathBuf::from(format!("{}::test", root.display()));
    let config = Config::default();
    let mut package = crate::analyze::analyze_package_for_tests(
        &config,
        &root,
        None,
        &crate::test_support::test_analysis_seams(),
    )
    .expect("analyze fixture");
    let (id, unit) = package.node_by_path(&path).expect("test unit");
    let case = proba::inventory_cases(&unit.analysis.hir, &unit.analysis.interner)
        .into_iter()
        .find(|case| case.name == "private list before public scalar")
        .unwrap();
    let id = id.clone();
    let included = package.imports.local_closure(std::iter::once(&id));
    package.nodes.retain(|key, _| included.contains(key));
    package.entry = Some(id.clone());
    package.roots = vec![id];
    let scope = TestPackageScope::for_program(&package, vec![(path.clone(), case.def_id)]);
    with_linked_test_package_lowered_mir(
        package,
        &scope,
        &config,
        &crate::test_support::test_mir_seams(),
        |lowered, ids| {
            let entry = ids[&(path.clone(), case.def_id)];
            let session = faber_cli::package::CaseDeviceSession::Absent;
            let mut executor = faber_cli::package::JitCaseExecutor::new(
                |_| Some(entry),
                |id| {
                    faber_cli::package::run_test_case(
                        &lowered.validated,
                        &lowered.interner,
                        id,
                        &session,
                    )
                },
            );
            let attempt = proba::CaseExecutor::run_attempt(
                &mut executor,
                &case,
                Some(std::time::Duration::from_secs(20)),
            );
            assert!(
                matches!(attempt.verdict, proba::AttemptVerdict::Completed),
                "{attempt:?}"
            );
        },
    )
    .expect("link fixture");
}

#[test]
fn imported_owner_private_field_remains_inaccessible() {
    let dir = crate::test_support::test_temp_dir("private-field-access");
    let owner = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-program/tests/fixtures/private-field-order/owner.fab");
    fs::copy(owner, dir.join("owner.fab")).unwrap();
    let input = dir.join("main.fab");
    fs::write(&input, "import from \"./owner\"\nmain {\n    let _ catalog ← owner.make_catalog()\n    let _ entries ← catalog.entries\n}\n").unwrap();
    let diagnostics = crate::analyze::check_package(
        &Config::default(),
        &input,
        &crate::test_support::test_analysis_seams(),
    );
    assert!(
        diagnostics.iter().any(|diagnostic| matches!(
            diagnostic.diagnostic_id,
            Some(
                radix_module::diagnostics::DiagnosticId::UnknownStructField
                    | radix_module::diagnostics::DiagnosticId::MemberPrivateRead
            )
        )),
        "private field read must remain inaccessible: {diagnostics:?}"
    );
}

#[cfg(feature = "mir-clif")]
#[test]
fn space_domains_survive_package_generic_specialization() {
    let input = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/typecheck/space-loop-generic/main.fab");
    let input = fs::canonicalize(input).unwrap();
    let path = PathBuf::from(format!("{}::test", input.display()));
    let config = Config::default();
    let mut package = crate::analyze::analyze_package_for_tests(
        &config,
        &input,
        None,
        &crate::test_support::test_analysis_seams(),
    )
    .expect("analyze fixture");
    let (id, unit) = package.node_by_path(&path).expect("test unit");
    let cases = proba::inventory_cases(&unit.analysis.hir, &unit.analysis.interner);
    assert_eq!(cases.len(), 2);
    let id = id.clone();
    let included = package.imports.local_closure(std::iter::once(&id));
    package.nodes.retain(|key, _| included.contains(key));
    package.entry = Some(id.clone());
    package.roots = vec![id];
    let scope = TestPackageScope::for_program(
        &package,
        cases
            .iter()
            .map(|case| (path.clone(), case.def_id))
            .collect(),
    );
    with_linked_test_package_lowered_mir(
        package,
        &scope,
        &config,
        &crate::test_support::test_mir_seams(),
        |lowered, ids| {
            let session = faber_cli::package::CaseDeviceSession::Absent;
            let mut executor = faber_cli::package::JitCaseExecutor::new(
                |case| ids.get(&(path.clone(), case.def_id)).copied(),
                |id| {
                    faber_cli::package::run_test_case(
                        &lowered.validated,
                        &lowered.interner,
                        id,
                        &session,
                    )
                },
            );
            for case in &cases {
                let attempt = proba::CaseExecutor::run_attempt(
                    &mut executor,
                    case,
                    Some(std::time::Duration::from_secs(20)),
                );
                assert!(
                    matches!(attempt.verdict, proba::AttemptVerdict::Completed),
                    "{}: {attempt:?}",
                    case.name
                );
            }
        },
    )
    .expect("link fixture");
}

#[test]
fn space_domains_survive_bound_package_route() {
    let input = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/typecheck/space-loop-binders/main.fab");
    let input = fs::canonicalize(input).unwrap();
    let mut host = radix_mir_values::BufferHost::default();
    with_interpreted_bound_package_mir(
        &Config::default(),
        &input,
        &mut host,
        &crate::test_support::test_mir_seams(),
        |_, _, _, _| Ok(()),
    )
    .expect("bind and validate space loop");
}

#[cfg(feature = "mir-clif")]
#[test]
fn sibling_space_loop_survives_symbol_rehoming() {
    let input = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-program/tests/fixtures/space-symbol-rehome/main.fab");
    let path = PathBuf::from(format!("{}::test", input.display()));
    let config = Config::default();
    let mut package = crate::analyze::analyze_package_for_tests(
        &config,
        &input,
        None,
        &crate::test_support::test_analysis_seams(),
    )
    .expect("analyze fixture");
    let (id, unit) = package.node_by_path(&path).expect("test unit");
    let cases = proba::inventory_cases(&unit.analysis.hir, &unit.analysis.interner);
    assert_eq!(cases.len(), 1);
    let id = id.clone();
    let included = package.imports.local_closure(std::iter::once(&id));
    package.nodes.retain(|key, _| included.contains(key));
    package.entry = Some(id.clone());
    package.roots = vec![id];
    let scope = TestPackageScope::for_program(
        &package,
        cases
            .iter()
            .map(|case| (path.clone(), case.def_id))
            .collect(),
    );
    with_linked_test_package_lowered_mir(
        package,
        &scope,
        &config,
        &crate::test_support::test_mir_seams(),
        |lowered, ids| {
            let session = faber_cli::package::CaseDeviceSession::Absent;
            let mut executor = faber_cli::package::JitCaseExecutor::new(
                |case| ids.get(&(path.clone(), case.def_id)).copied(),
                |id| {
                    faber_cli::package::run_test_case(
                        &lowered.validated,
                        &lowered.interner,
                        id,
                        &session,
                    )
                },
            );
            let attempt = proba::CaseExecutor::run_attempt(
                &mut executor,
                &cases[0],
                Some(std::time::Duration::from_secs(20)),
            );
            assert!(
                matches!(attempt.verdict, proba::AttemptVerdict::Completed),
                "{attempt:?}"
            );
        },
    )
    .expect("link sibling space loop");
}

#[cfg(feature = "mir-clif")]
#[test]
fn imported_space_point_method_executes() {
    let input = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-program/tests/fixtures/imported-space-method/main.fab");
    let path = PathBuf::from(format!("{}::test", input.display()));
    let config = Config::default();
    let mut package = crate::analyze::analyze_package_for_tests(
        &config,
        &input,
        None,
        &crate::test_support::test_analysis_seams(),
    )
    .expect("analyze fixture");
    let (id, unit) = package.node_by_path(&path).expect("test unit");
    let cases = proba::inventory_cases(&unit.analysis.hir, &unit.analysis.interner);
    assert_eq!(cases.len(), 1);
    let id = id.clone();
    let included = package.imports.local_closure(std::iter::once(&id));
    package.nodes.retain(|key, _| included.contains(key));
    package.entry = Some(id.clone());
    package.roots = vec![id];
    let scope = TestPackageScope::for_program(
        &package,
        cases
            .iter()
            .map(|case| (path.clone(), case.def_id))
            .collect(),
    );
    with_linked_test_package_lowered_mir(
        package,
        &scope,
        &config,
        &crate::test_support::test_mir_seams(),
        |lowered, ids| {
            let session = faber_cli::package::CaseDeviceSession::Absent;
            let mut executor = faber_cli::package::JitCaseExecutor::new(
                |case| ids.get(&(path.clone(), case.def_id)).copied(),
                |id| {
                    faber_cli::package::run_test_case(
                        &lowered.validated,
                        &lowered.interner,
                        id,
                        &session,
                    )
                },
            );
            let attempt = proba::CaseExecutor::run_attempt(
                &mut executor,
                &cases[0],
                Some(std::time::Duration::from_secs(20)),
            );
            assert!(
                matches!(attempt.verdict, proba::AttemptVerdict::Completed),
                "{attempt:?}"
            );
        },
    )
    .expect("link imported point method");
}

#[test]
fn refined_point_transplants_refuse_without_checked_keys() {
    fn collect_refine_spans(space: &radix_types::SpaceRef, out: &mut Vec<(u32, u32)>) {
        match space {
            radix_types::SpaceRef::Named(_) => {}
            radix_types::SpaceRef::Specialize { base, .. }
            | radix_types::SpaceRef::Apply { base, .. } => collect_refine_spans(base, out),
            radix_types::SpaceRef::Refine { base, span } => {
                out.push(*span);
                collect_refine_spans(base, out);
            }
            radix_types::SpaceRef::Mapping {
                domain: left,
                codomain: right,
            }
            | radix_types::SpaceRef::Binder {
                domain: left,
                body: right,
                ..
            }
            | radix_types::SpaceRef::Binary { left, right, .. }
            | radix_types::SpaceRef::Relation { left, right } => {
                collect_refine_spans(left, out);
                collect_refine_spans(right, out);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-program/tests/fixtures/refined-point-transplants");
    let config = Config::default();
    let seams = crate::test_support::test_mir_seams();
    let caller_predicate = radix_types::SpacePredicateExpr::Binary {
        op: radix_types::SpacePredicateBinOp::Eq,
        lhs: Box::new(radix_types::SpacePredicateExpr::Axis(0)),
        rhs: Box::new(radix_types::SpacePredicateExpr::Value(
            radix_types::SpaceAxisValue::Int(2),
        )),
    };
    for (file, provider_file) in [
        ("default.fab", "owner.fab"),
        ("constant.fab", "owner.fab"),
        ("space_method.fab", "space_owner.fab"),
        ("control.fab", "owner.fab"),
    ] {
        let entry = root.join(file);
        let provider_path = root.join(provider_file);
        let provider_source = fs::read_to_string(&provider_path).expect("read provider source");
        let caller_source = fs::read_to_string(&entry).expect("read caller source");
        let package =
            crate::analyze::analyze_package_for_tests(&config, &entry, None, &seams.analysis)
                .unwrap_or_else(|diags| panic!("{file} analyze: {diags:?}"));
        let entry_unit = package
            .nodes
            .values()
            .find(|node| node.path == entry)
            .expect("entry unit");
        let provider_unit = package
            .nodes
            .values()
            .find(|node| node.path == provider_path)
            .expect("provider unit");
        let mut provider_spans = Vec::new();
        for index in 0..provider_unit.analysis.types.type_count() {
            if let radix_types::Type::Point(space) = provider_unit
                .analysis
                .types
                .get(radix_types::TypeId(u32::try_from(index).unwrap()))
            {
                collect_refine_spans(space, &mut provider_spans);
            }
        }
        provider_spans.sort_unstable();
        provider_spans.dedup();
        let collisions: Vec<_> = provider_spans
            .iter()
            .copied()
            .filter_map(|span| {
                let caller_pred = entry_unit.analysis.types.space_refinement(span)?;
                Some((span, caller_pred))
            })
            .collect();
        let entry_refs: Vec<_> = entry_unit.analysis.types.space_refinements().collect();
        assert!(
            !collisions.is_empty(),
            "{file}: expected provider refined-point span to collide with caller refinement\nprovider_spans={provider_spans:?}\nentry_refs={entry_refs:?}"
        );
        let ((start, end), caller_pred) = collisions[0];
        let provider_slice = &provider_source[start as usize..end as usize];
        let caller_slice = &caller_source[start as usize..end as usize];
        assert_eq!(provider_slice, "{ with x ≡ 1 }", "{file} provider span");
        assert_eq!(caller_slice, "{ with x ≡ 2 }", "{file} caller span");
        assert_ne!(provider_slice, caller_slice, "{file} distinct predicates");
        assert_eq!(caller_pred, &caller_predicate, "{file} caller predicate");
    }
    for file in ["default.fab", "constant.fab", "space_method.fab"] {
        let diagnostics = with_check_lowered_package_mir(&config, &root.join(file), &seams, |_| ())
            .expect_err("refined point without rehomed key must be refused");
        assert!(
            diagnostics.iter().any(|diagnostic| diagnostic
                .message
                .contains("refined point without a checked refinement mapping")),
            "{file}: {diagnostics:?}"
        );
    }
    with_check_lowered_package_mir(&config, &root.join("control.fab"), &seams, |_| ())
        .expect("unrelated default and constant imports remain supported");
}
