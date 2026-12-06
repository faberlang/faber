//! Integration tests for the semantic analysis pipeline.
//!
//! These tests prove that the semantic orchestrator (collection, resolution,
//! lowering, typecheck) and pass configuration produce expected diagnostics
//! and structured issue arguments across error, warning, and success paths.

use super::{
    PassConfig, SemanticError, SemanticErrorKind, WarningKind, analyze, is_use_site_only_error,
};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

use crate::Primitive;
use crate::file_interface::{FileExport, FileExportKind, FileInterface, InterfaceTypeSnapshot};
use crate::test_support::args_have_no_legacy_message;

#[test]
fn hir_lowering_bridge_uses_structured_issue_arg() {
    let lex = crate::test_support::lex_latin("sit numerus x\n");
    let mut parsed = radix_parser::parse(lex);
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.expect("program");
    let config = PassConfig::for_target(Target::HirRust);

    let result = analyze(&program, &config, &mut parsed.interner);
    let err = result
        .diagnostics
        .iter()
        .find(|err| err.kind == SemanticErrorKind::LoweringError)
        .expect("HIR lowering diagnostic");

    assert!(err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::TopLevelInitializer));
    assert!(args_have_no_legacy_message(&err.args));
}

#[test]
fn pass_config_file_interfaces_hook_defaults_empty_and_accepts_contracts() {
    let mut config = PassConfig::for_target(Target::HirRust);
    assert!(config.file_interfaces.is_empty());

    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "nomen".to_owned(),
        kind: FileExportKind::Const(InterfaceTypeSnapshot::Primitive(Primitive::String), None),
    });
    config.file_interfaces.insert("path".to_owned(), interface);

    assert_eq!(config.file_interfaces["path"].exports.len(), 1);
}

// ---------------------------------------------------------------------------
// em-u2 — pre-lowering gate classification (use-site vs coherence-class).
// ---------------------------------------------------------------------------

#[test]
fn gate_classification_is_conservative() {
    // Direct classification regression for the pre-lowering gate predicate. The
    // missing-symbol-on-use family (`UndefinedVariable` /
    // `UndefinedFunction` / `UndefinedMember`) is the ONLY set allowed past
    // the pre-lowering gate; every coherence-class / definition-identity /
    // shape / context kind keeps the gate firing. Classification must be
    // conservative: when in doubt, the gate stops before lowering.
    for kind in [
        SemanticErrorKind::VariableUndefined,
        SemanticErrorKind::FunctionUndefined,
        SemanticErrorKind::MemberUndefined,
    ] {
        assert!(
            is_use_site_only_error(&SemanticError::structured(
                kind,
                radix_lexer::Span::default()
            )),
            "{kind:?} is a use-site name-resolution miss and must reach lowering"
        );
    }
    for kind in [
        // Definition-identity / coherence class: breaks the table lowering
        // assumes, so the gate must keep firing.
        SemanticErrorKind::DefinitionDuplicate,
        SemanticErrorKind::ImportAbsent,
        SemanticErrorKind::CircularDependency,
        SemanticErrorKind::TypeUndefined,
        SemanticErrorKind::LoweringError,
        SemanticErrorKind::AnnotationInvalid,
        SemanticErrorKind::CliValidation,
        // Pre-lowering shape / context / type kinds are also not use-site-only.
        SemanticErrorKind::TypeMismatch,
        SemanticErrorKind::ReturnOutsideFunction,
        SemanticErrorKind::BreakOutsideBreakable,
        SemanticErrorKind::ContinueOutsideLoop,
        SemanticErrorKind::UseBeforeInit,
        SemanticErrorKind::NonExhaustiveMatch,
        SemanticErrorKind::ReturnAbsent,
        SemanticErrorKind::Warning(WarningKind::FileInterfaceExportSkipped),
    ] {
        assert!(
            !is_use_site_only_error(&SemanticError::structured(
                kind,
                radix_lexer::Span::default()
            )),
            "{kind:?} must keep the pre-lowering gate firing"
        );
    }
}

#[test]
fn use_site_only_errors_reach_lowering() {
    // em-u2 gate classification, integration: a program whose ONLY
    // pre-lowering errors are use-site name-resolution misses must reach
    // lowering. `unknown_thing` is a use-site miss (resolve reports
    // `UndefinedVariable` / `unknown_identifier`); the lowerer then folds in
    // its own `undefined_name` diagnostic — which is absent when the
    // pre-lowering gate stops the pipeline.
    let lex =
        crate::test_support::lex_latin("functio f() → numerus {\n    redde unknown_thing\n}\n");
    let mut parsed = radix_parser::parse(lex);
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.expect("program");
    let config = PassConfig::for_target(Target::HirRust);

    let result = analyze(&program, &config, &mut parsed.interner);

    assert!(
        result
            .diagnostics
            .iter()
            .any(|err| err.kind == SemanticErrorKind::VariableUndefined),
        "resolve must report the use-site miss, got: {:?}",
        result.diagnostics
    );
    assert!(
        result.diagnostics.iter().any(|err| {
            err.kind == SemanticErrorKind::LoweringError
                && err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UndefinedName)
        }),
        "lowering must have run and folded its undefined_name in before the complete-set gate, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn coherence_class_errors_stop_before_lowering() {
    // em-u2 gate classification regression: definition-identity errors
    // (duplicate definitions) still stop the pipeline BEFORE lowering — no
    // lowering-own diagnostic may be folded in.
    let lex = crate::test_support::lex_latin("functio dup() {}\nfunctio dup() {}\n");
    let mut parsed = radix_parser::parse(lex);
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.expect("program");
    let config = PassConfig::for_target(Target::HirRust);

    let result = analyze(&program, &config, &mut parsed.interner);

    assert!(
        result
            .diagnostics
            .iter()
            .any(|err| err.kind == SemanticErrorKind::DefinitionDuplicate),
        "duplicate definitions must be reported, got: {:?}",
        result.diagnostics
    );
    assert!(
        result.hir.is_none(),
        "coherence-class errors must stop before lowering (hir must be None)"
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|err| err.kind == SemanticErrorKind::LoweringError),
        "lowering must not have run for a coherence-class error, got: {:?}",
        result.diagnostics
    );
}

// ---------------------------------------------------------------------------
// format-data-loss TL-1 — executable top-level statements beside `incipit`.
// ---------------------------------------------------------------------------

/// Parse `source` and return the [`DiagnosticId`] of every `LoweringError`, with its span line.
fn lowering_diagnostics(source: &str) -> Vec<(DiagnosticId, usize)> {
    let lex = crate::test_support::lex_latin(source);
    let mut parsed = radix_parser::parse(lex);
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.expect("program");
    let config = PassConfig::for_target(Target::HirRust);
    let result = analyze(&program, &config, &mut parsed.interner);
    result
        .diagnostics
        .iter()
        .filter(|err| err.kind == SemanticErrorKind::LoweringError)
        .map(|err| {
            let id = err.diagnostic_id.expect("diagnostic id");
            (
                id,
                source[..err.span.start as usize].matches('\n').count() + 1,
            )
        })
        .collect()
}

#[test]
fn top_level_statements_beside_entrypoint_are_rejected_one_per_statement() {
    let diagnostics = lowering_diagnostics(
        "sit numerus a ← 25\nsi a ≻ 1 {\n    scribe \"x\"\n}\nsi a ≻ 2 {\n    scribe \"y\"\n}\nsi a ≻ 3 {\n    scribe \"z\"\n}\nincipit {\n    scribe \"m\"\n}\n",
    );
    assert_eq!(
        diagnostics,
        vec![
            (DiagnosticId::TopLevelStatementBesideEntry, 2),
            (DiagnosticId::TopLevelStatementBesideEntry, 5),
            (DiagnosticId::TopLevelStatementBesideEntry, 8),
        ]
    );
}

#[test]
fn top_level_statements_without_entrypoint_keep_the_implicit_entry() {
    let diagnostics = lowering_diagnostics("sit numerus a ← 25\nsi a ≻ 1 {\n    scribe \"x\"\n}\n");
    assert!(
        diagnostics.is_empty(),
        "unexpected diagnostics: {diagnostics:?}"
    );
}

#[test]
fn failed_top_level_declaration_beside_entrypoint_has_only_its_own_error() {
    let diagnostics = lowering_diagnostics("sit numerus x\nincipit {\n    scribe \"m\"\n}\n");
    assert_eq!(diagnostics, vec![(DiagnosticId::TopLevelInitializer, 1)]);
}

// ---------------------------------------------------------------------------
// locale-pack type spellings — edge-policy rows stay out of type position.
// ---------------------------------------------------------------------------

#[test]
fn locale_numeric_width_metadata_tracks_only_ruled_primitives() {
    use radix_types::numeric_width::NumericWidth;

    let lex = crate::test_support::lex_latin("functio f() {}\n");
    let mut parsed = radix_parser::parse(lex);
    let program = parsed.program.expect("program");
    let mut config = PassConfig::base();
    config.locale_pack = Some(crate::locale::latin_locale_pack());
    let result = analyze(&program, &config, &mut parsed.interner);

    for (name, width) in [
        ("numerus", Some(NumericWidth::I64)),
        ("fractus", Some(NumericWidth::F64)),
        ("textus", None),
    ] {
        let symbol = parsed.interner.intern(name);
        let def = result.resolver.lookup_type(symbol).expect("pack type");
        assert_eq!(result.resolver.width_marker(def), width, "{name}");
    }
}

#[test]
fn locale_pack_type_spellings_skip_edge_policy_rows() {
    // `register_locale_pack_type_spellings` deliberately skips `Frame` and
    // `TensorEdgePolicy` rows: those names resolve in type position through
    // the parser/lowerer and must not become type aliases a user value
    // binding could collide with. `modulus_t` is a non-skipped row from the
    // same pack, proving the registration loop actually ran.
    let lex = crate::test_support::lex_latin("functio f() {}\n");
    let mut parsed = radix_parser::parse(lex);
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let program = parsed.program.expect("program");
    let mut config = PassConfig::base();
    config.locale_pack = Some(crate::locale::latin_locale_pack());

    let result = analyze(&program, &config, &mut parsed.interner);

    let modulus_t = parsed.interner.intern("modulus_t");
    assert!(
        result.resolver.lookup_type(modulus_t).is_some(),
        "the pack's non-skipped rows must register"
    );
    for policy in crate::BuiltinTensorEdgePolicy::ALL {
        let symbol = parsed.interner.intern(policy.latin());
        assert!(
            result.resolver.lookup_type(symbol).is_none(),
            "edge-policy spelling {} must stay out of type position",
            policy.latin()
        );
    }
}

#[test]
fn carried_reduction_lowers_and_checks_cleanly() {
    let diagnostics = lowering_diagnostics(
        "incipit { sit numerus r ← reducta ex [1, 2] fer 0 ut total sit item { siste } }",
    );
    assert!(
        diagnostics.is_empty(),
        "expected clean lowering/check, got {diagnostics:?}"
    );
}

#[test]
fn lockstep_reduction_with_equal_shapes_typechecks() {
    // Equal-shaped tensor sources retain their separate binders.
    let diagnostics = lowering_diagnostics(
        "functio t(tensor<numerus, [4]> a, tensor<numerus, [4]> b) → numerus { redde reducta via summa ex a cum b sit x cum y { redde x * y } }",
    );
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
}

#[test]
fn euler_runtime_corpus_analyzes_in_both_locales() {
    for (locale, corpus) in [
        (
            "en",
            include_str!("../../../corpus/behavior/euler-identifier/en-runtime/main.fab"),
        ),
        (
            "la",
            include_str!("../../../corpus/behavior/euler-identifier/la-runtime/main.fab"),
        ),
        (
            "en",
            include_str!("../../../corpus/reference/operator-group/math-atom/math-atom.fab"),
        ),
    ] {
        let source = corpus
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout")
            .unwrap()
            .0;
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                locale,
            ))
            .unwrap(),
        );
        let fixture = crate::test_support::analyze_source_with_config(source, config);
        assert!(
            fixture.result.success(),
            "{locale}: {:?}",
            fixture.result.diagnostics
        );
    }
}

#[test]
fn inf_est_reference_analyzes_for_clif() {
    let corpus = include_str!("../../../corpus/reference/operator-group/inf-est/inf-est.fab");
    let source = corpus
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let fixture = crate::test_support::analyze_source_with_config(source, config);
    assert!(fixture.result.success(), "{:?}", fixture.result.diagnostics);
}

#[test]
fn explicit_return_only_implet_bound_accepts_analyzes_in_latin() {
    let corpus = include_str!(
        "../../../corpus/behavior/generic-call/explicit-return-only-implet-bound-accepts/main.fab"
    );
    let source = corpus.split_once("+++ faber\n").unwrap().1;
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
            .unwrap(),
    );
    let fixture = crate::test_support::analyze_source_with_config(source, config);
    assert!(
        fixture.result.success(),
        "latin check-only case refused: {:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn euler_unbound_corpus_reports_unknown_identifier_in_both_locales() {
    for (locale, corpus) in [
        (
            "en",
            include_str!("../../../corpus/behavior/euler-identifier/en-unbound/main.fab"),
        ),
        (
            "la",
            include_str!("../../../corpus/behavior/euler-identifier/la-unbound/main.fab"),
        ),
    ] {
        let source = corpus.split_once("+++ faber\n").unwrap().1;
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                locale,
            ))
            .unwrap(),
        );
        let fixture = crate::test_support::analyze_source_with_config(source, config);
        assert!(
            fixture
                .result
                .diagnostics
                .iter()
                .any(|d| d.kind == SemanticErrorKind::VariableUndefined
                    && d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnknownIdentifier)),
            "{locale}: {:?}",
            fixture.result.diagnostics
        );
    }
}

#[test]
fn euler_runtime_keeps_output_call_refusal() {
    let corpus = include_str!(
        "../../../corpus/behavior/resolve/write-family-callee-hints-bare-output-form/main.fab"
    );
    let source = corpus.split_once("+++ faber\n").unwrap().1;
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
            .unwrap(),
    );
    let fixture = crate::test_support::analyze_source_with_config(source, config);
    assert!(
        fixture
            .result
            .diagnostics
            .iter()
            .any(|d| d.kind == SemanticErrorKind::VariableUndefined
                && d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WriteCallee)),
        "{:?}",
        fixture.result.diagnostics
    );
}

// Exercise the lowering guard directly in addition to the source-pipeline tests.
#[test]
fn filum_group_reduction_mode_lowering_guard() {
    use radix_syntax::{ExprKind, IfBody, StmtKind};
    for (head, is_scan) in [
        (
            "reducta via summa ex [1, 2] apud [i] filum lane sit s { redde s }",
            false,
        ),
        (
            "scan via summa ex [1, 2] apud [i] filum lane sit s { redde s }",
            true,
        ),
    ] {
        for word in ["group", "lane"] {
            let source = format!("incipit {{ redde {head} }}");
            let mut parsed = radix_parser::parse(crate::test_support::lex_latin(&source));
            assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
            let mut program = parsed.program.take().unwrap();
            let StmtKind::Entry(entry) = &mut program.statements[0].kind else {
                panic!("entry")
            };
            let IfBody::Block(block) = &mut entry.body else {
                panic!("block")
            };
            let StmtKind::Return(ret) = &mut block.statements[0].kind else {
                panic!("return")
            };
            let expr = ret.value.as_mut().unwrap();
            let directive = match &mut expr.kind {
                ExprKind::Reduce(reduce) if !is_scan => reduce.filum.as_mut().unwrap(),
                ExprKind::Scan(scan) if is_scan => &mut scan.filum,
                _ => panic!("unexpected expression"),
            };
            directive.name = parsed.interner.intern(word);
            let span = directive.span;
            let mut resolver = crate::scope::Resolver::new();
            let mut types = crate::TypeTable::new();
            let mut lowerer = crate::lower::Lowerer::new_with_contracts(
                &mut resolver,
                &mut types,
                &mut parsed.interner,
                None,
                None,
                None,
            );
            lowerer.lower_program(&program);
            let errors = lowerer.take_errors();
            let found: Vec<_> = errors
                .iter()
                .filter(|e| {
                    e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::LaneGroupReductionMode)
                })
                .collect();
            assert_eq!(
                found.len(),
                usize::from(word == "group"),
                "{head}: {errors:?}"
            );
            if let Some(error) = found.first() {
                assert_eq!(error.span, span);
            }
        }
    }
}

#[test]
fn filum_group_refusals_reach_semantic_pipeline() {
    for (locale, corpus, expected) in [
        (
            "en",
            include_str!("../../../corpus/behavior/filum-group/en-nested/main.fab"),
            DiagnosticId::LaneGroupNested,
        ),
        (
            "la",
            include_str!("../../../corpus/behavior/filum-group/la-nested/main.fab"),
            DiagnosticId::LaneGroupNested,
        ),
        (
            "en",
            include_str!("../../../corpus/behavior/filum-group/en-reduce/main.fab"),
            DiagnosticId::LaneGroupReductionMode,
        ),
        (
            "la",
            include_str!("../../../corpus/behavior/filum-group/la-reduce/main.fab"),
            DiagnosticId::LaneGroupReductionMode,
        ),
        (
            "en",
            include_str!("../../../corpus/behavior/filum-group/en-scan/main.fab"),
            DiagnosticId::LaneGroupReductionMode,
        ),
        (
            "la",
            include_str!("../../../corpus/behavior/filum-group/la-scan/main.fab"),
            DiagnosticId::LaneGroupReductionMode,
        ),
    ] {
        let source = corpus.split_once("+++ faber\n").unwrap().1;
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                locale,
            ))
            .unwrap(),
        );
        let fixture = crate::test_support::analyze_source_with_config(source, config);
        assert!(!fixture.result.success());
        if expected != DiagnosticId::LaneGroupNested {
            assert_eq!(
                fixture.result.diagnostics.len(),
                1,
                "{locale}: {:?}",
                fixture.result.diagnostics
            );
        }
        assert_eq!(
            fixture
                .result
                .diagnostics
                .iter()
                .filter(|d| d.is_error())
                .count(),
            1,
            "{locale}: {:?}",
            fixture.result.diagnostics
        );
        assert!(
            fixture.result.diagnostics.iter().any(|d| d.kind
                == if expected == DiagnosticId::LaneGroupNested {
                    SemanticErrorKind::TypeMismatch
                } else {
                    SemanticErrorKind::LoweringError
                }
                && d.diagnostic_id == Some(expected)),
            "{locale}: {source}: {:?}",
            fixture.result.diagnostics
        );
    }
}

#[test]
fn filum_group_nested_through_sequential_loop_is_refused() {
    let source = "incipit { itera ex [1, 2] filum lane sit a { itera ex [1, 2] sit b { itera ex [1, 2] filum group sit c { tacet } } } }";
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
            .unwrap(),
    );
    let fixture = crate::test_support::analyze_source_with_config(source, config);
    assert!(
        fixture
            .result
            .diagnostics
            .iter()
            .any(|d| d.kind == SemanticErrorKind::TypeMismatch
                && d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::LaneGroupNested)),
        "{:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn filum_group_nested_comma_head_reports_once() {
    let source = "incipit { itera ex [1, 2] filum lane sit a { itera ex [1, 2], ex [3, 4] filum group sit b, c { tacet } } }";
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
            .unwrap(),
    );
    let fixture = crate::test_support::analyze_source_with_config(source, config);
    let errors: Vec<_> = fixture
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .collect();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(
        errors[0].diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::LaneGroupNested)
    );
}

#[test]
fn filum_group_loop_guard_covers_multi_source_heads() {
    // Multi-source heads stay refused: a comma head lowers as a nest with one
    // shared `HirFilum`, so a group head becomes a group loop inside a group
    // loop and is refused as nested; a joined `cum` head is not a single
    // source for a thread loop.
    for (source, expected) in [
        (
            "incipit { itera ex [1, 2], ex [3, 4] filum group sit a, b { tacet } }",
            radix_diagnostics::DiagnosticId::LaneGroupNested,
        ),
        (
            "incipit { itera ex [1, 2] cum [3, 4] filum group sit a cum b { tacet } }",
            radix_diagnostics::DiagnosticId::ForLoopLaneRequiresSingleSource,
        ),
    ] {
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "la",
            ))
            .unwrap(),
        );
        let fixture = crate::test_support::analyze_source_with_config(source, config);
        assert!(!fixture.result.success());
        assert!(
            fixture
                .result
                .diagnostics
                .iter()
                .any(|d| d.is_error() && d.diagnostic_id == Some(expected)),
            "{source}: {:?}",
            fixture.result.diagnostics
        );
    }
}

#[test]
fn filum_group_mode_is_preserved_in_lowered_recovery_hir() {
    use radix_hir::visit::{HirVisitor, walk_expr};
    use radix_hir::{HirExpression, HirExpressionKind, HirFilum, HirFilumMode};
    #[derive(Default)]
    struct Modes(Vec<HirFilum>);
    impl HirVisitor for Modes {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::For { filum: Some(f), .. } = &expr.kind {
                self.0.push(*f);
            }
            walk_expr(self, expr);
        }
    }
    for (word, mode) in [("lane", HirFilumMode::Lane), ("group", HirFilumMode::Group)] {
        let source =
            format!("incipit {{ itera ex [1, 2], ex [3, 4] filum {word} sit x, y {{ }} }}");
        let parsed = radix_parser::parse(crate::test_support::lex_latin(&source));
        assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
        let mut interner = parsed.interner;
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
        let mut modes = Modes::default();
        modes.visit_program(&module);
        assert_eq!(modes.0.len(), 2, "{word}: {:?}", modes.0);
        assert_eq!(modes.0[0].mode, mode);
        assert_eq!(modes.0[0], modes.0[1]);
        let errors = lowerer.take_errors();
        assert!(errors.is_empty(), "{word}: {errors:?}");
    }
}

#[test]
fn filum_group_single_head_lowers_cleanly() {
    for word in ["lane", "group"] {
        let source = format!("incipit {{ itera ex [1, 2] filum {word} sit v {{ }} }}");
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "la",
            ))
            .unwrap(),
        );
        let fixture = crate::test_support::analyze_source_with_config(&source, config);
        assert!(
            fixture.result.success(),
            "{word}: {:?}",
            fixture.result.diagnostics
        );
    }
}

#[test]
fn filum_group_loop_corpus_sources_are_admitted() {
    for (locale, corpus) in [
        (
            "en",
            include_str!("../../../corpus/behavior/filum-group/en-loop/main.fab"),
        ),
        (
            "la",
            include_str!("../../../corpus/behavior/filum-group/la-loop/main.fab"),
        ),
    ] {
        let source = corpus
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("+++ text stdout")
            .unwrap()
            .0;
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                locale,
            ))
            .unwrap(),
        );
        let fixture = crate::test_support::analyze_source_with_config(source, config);
        assert!(
            fixture.result.success(),
            "{locale}: {:?}",
            fixture.result.diagnostics
        );
    }
}

#[test]
fn symbolic_operator_ast_slots_lower_only_enclosing_policy_names() {
    use radix_hir::visit::{HirVisitor, walk_expr};
    use radix_hir::{HirExpression, HirExpressionKind, HirReductionOp, HirSortDirection};

    #[derive(Default)]
    struct Slots(Vec<radix_lexer::Symbol>);
    impl HirVisitor for Slots {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Reduction {
                    op: HirReductionOp::Param(name),
                    ..
                }
                | HirExpressionKind::Scan {
                    op: HirReductionOp::Param(name),
                    ..
                }
                | HirExpressionKind::Sort {
                    direction: HirSortDirection::Param(name),
                    ..
                } => self.0.push(*name),
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    for (template, expected, list_arg) in [
        (
            "reducta via {WORD} ex xs",
            DiagnosticId::ReductionUnknownOperator,
            "operators",
        ),
        (
            "scan via {WORD} ex xs apud [i] filum lane sit x { redde x }",
            DiagnosticId::ScanUnknownOperator,
            "operators",
        ),
        (
            "ordinata via {WORD} ex xs",
            DiagnosticId::SortUnknownDirection,
            "directions",
        ),
    ] {
        for (name, accepted) in [
            ("V", true),
            ("T", false),
            ("xs", false),
            ("W", false),
            ("missing", false),
        ] {
            let body = template.replace("{WORD}", name);
            let source = format!(
                "functio f<T, via V>(tensor<numerus, [4]> xs) {{ redde {body} }} functio other<via W>() {{ }}"
            );
            let mut parsed = radix_parser::parse(crate::test_support::lex_latin(&source));
            assert!(parsed.errors.is_empty(), "{source}: {:?}", parsed.errors);
            let symbol = parsed.interner.intern(name);
            let program = parsed.program.as_ref().unwrap();
            let marker = format!("via {name}");
            let start = (source.find(&marker).unwrap() + "via ".len()) as u32;
            let span = radix_lexer::Span {
                start,
                end: start + name.len() as u32,
            };
            let mut resolver = crate::scope::Resolver::new();
            let mut types = crate::TypeTable::new();
            let mut lowerer = crate::lower::Lowerer::new_with_contracts(
                &mut resolver,
                &mut types,
                &mut parsed.interner,
                None,
                None,
                None,
            );
            let module = lowerer.lower_program(program);
            let mut slots = Slots::default();
            slots.visit_program(&module);
            assert_eq!(slots.0, vec![symbol]);
            let errors = lowerer.take_errors();
            let diagnostic = errors
                .iter()
                .find(|error| error.diagnostic_id == Some(expected));
            assert_eq!(diagnostic.is_none(), accepted, "{name}: {errors:?}");
            if let Some(error) = diagnostic {
                assert_eq!(error.kind, SemanticErrorKind::TypeMismatch);
                assert_eq!(error.span, span);
                assert!(
                    error
                        .args
                        .iter()
                        .any(|arg| arg.name == "word" && arg.value == name)
                );
                assert!(
                    error
                        .args
                        .iter()
                        .any(|arg| arg.name == list_arg && !arg.value.is_empty())
                );
            }
        }
    }
}

#[test]
fn interface_size_rows_are_preserved_by_lowering() {
    use radix_hir::HirItemKind;
    use radix_syntax::{Ident, InterfaceSize, StmtKind};

    let parsed = radix_parser::parse(crate::test_support::lex_latin(
        "implendum Forma { functio lege() → numerus }",
    ));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let mut interner = parsed.interner;
    let mut program = parsed.program.unwrap();
    let StmtKind::Interface(interface) = &mut program.statements[0].kind else {
        panic!("expected interface");
    };
    let span = interface.methods[0].span;
    let names = [interner.intern("N"), interner.intern("M")];
    for name in names {
        interface.sizes.push(InterfaceSize {
            leading_trivia: Vec::new(),
            annotations: Vec::new(),
            name: Ident { name, span },
            span,
        });
    }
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
    let module = lowerer.lower_program(&program);
    assert!(lowerer.take_errors().is_empty());
    let interface = module
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Interface(interface) => Some(interface),
            _ => None,
        })
        .expect("interface HIR");
    assert_eq!(interface.methods.len(), 1);
    assert_eq!(interface.sizes.len(), 2);
    assert_eq!(
        interface
            .sizes
            .iter()
            .map(|size| size.name)
            .collect::<Vec<_>>(),
        names
    );
    assert!(interface.sizes.iter().all(|size| size.span == span));
}

#[test]
fn conversion_via_slots_admit_only_enclosing_policy_params() {
    use radix_hir::visit::{HirVisitor, walk_expr};
    use radix_hir::{HirExpression, HirExpressionKind};

    #[derive(Default)]
    struct Params(Vec<Vec<radix_lexer::Symbol>>);
    impl HirVisitor for Params {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Conversion { params, .. }
                | HirExpressionKind::ConversionAssign { params, .. } => {
                    self.0.push(params.clone());
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }

    let ok_source = concat!(
        "@ publica\nfunctio value_form<via V>(f64 x) → i32 { redde x ↦ i32 via V ⊥ 0 }\n",
        "@ publica\nfunctio assign_form<via V>(f64 x) → i32 { varia i32 dst ← 0\n dst ↤ x via V ⊥ 0\n redde dst }\n",
    );
    let fixture = crate::test_support::analyze_source_la(ok_source);
    assert!(
        fixture.result.diagnostics.is_empty(),
        "expected clean analysis for enclosing policy conversion via clauses: {:?}",
        fixture.result.diagnostics
    );
    let mut collected = Params::default();
    collected.visit_program(fixture.result.hir.as_ref().expect("hir"));
    let expected = radix_types::spell_explicit_policy("V");
    assert_eq!(collected.0.len(), 2);
    for params in &collected.0 {
        assert_eq!(params.len(), 1);
        assert_eq!(fixture.interner.resolve(params[0]), expected);
    }
}

#[test]
fn generic_widen_accept_and_reject() {
    use radix_hir::visit::{HirVisitor, walk_expr};
    struct ImplicitConversions(usize);
    impl HirVisitor for ImplicitConversions {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if matches!(
                expr.kind,
                radix_hir::HirExpressionKind::Conversion {
                    implicit: Some(_),
                    ..
                }
            ) {
                self.0 += 1;
            }
            walk_expr(self, expr);
        }
    }
    for (source, expected) in [
        (
            include_str!("../../../corpus/behavior/param-int/generic-widen/main.fab"),
            None,
        ),
        (
            include_str!(
                "../../../corpus/behavior/param-int/reject-generic-widen-narrowing/main.fab"
            ),
            Some(radix_diagnostics::DiagnosticId::IncompatibleTensorIndex),
        ),
        (
            include_str!("../../../corpus/behavior/param-int/reject-generic-widen-family/main.fab"),
            Some(radix_diagnostics::DiagnosticId::ExpressionTypeMismatch),
        ),
        (
            include_str!(
                "../../../corpus/behavior/param-int/reject-generic-widen-unrelated/main.fab"
            ),
            Some(radix_diagnostics::DiagnosticId::IncompatibleTensorIndex),
        ),
    ] {
        let source = source
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let fixture = crate::test_support::analyze_source_with_config(source, config);
        if let Some(id) = expected {
            assert!(
                fixture
                    .result
                    .diagnostics
                    .iter()
                    .any(|d| d.diagnostic_id == Some(id)),
                "{:?}",
                fixture.result.diagnostics
            );
            assert!(
                fixture.result.diagnostics.iter().any(|d| d.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ReturnTypeMismatch))
            );
        } else {
            assert!(fixture.result.success(), "{:?}", fixture.result.diagnostics);
            assert!(
                fixture.result.diagnostics.is_empty(),
                "{:?}",
                fixture.result.diagnostics
            );
            let mut conversions = ImplicitConversions(0);
            conversions.visit_program(fixture.result.hir.as_ref().unwrap());
            assert_eq!(conversions.0, 0);
        }
    }
}

#[test]
fn optional_reduction_cells_reference_analyzes() {
    for corpus in [
        include_str!(
            "../../../corpus/reference/concept/range-head-sugar-en/optional-reduction-cells.fab"
        ),
        include_str!("../../../corpus/behavior/range-reduction-descending/main.fab"),
    ] {
        let source = corpus
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout")
            .unwrap()
            .0;
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let fixture = crate::test_support::analyze_source_with_config(source, config);
        assert!(fixture.result.success(), "{:?}", fixture.result.diagnostics);
    }
}

#[test]
fn empty_explicit_range_reduction_refuses_plain_cell() {
    let corpus = include_str!("../../../corpus/behavior/range-reduction-empty-refused/main.fab");
    let source = corpus.split_once("+++ faber\n").unwrap().1;
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let fixture = crate::test_support::analyze_source_with_config(source, config);
    assert!(
        fixture.result.diagnostics.iter().any(|d| d.is_error()
            && d.diagnostic_id == Some(DiagnosticId::ReductionNullableResultRequiresCoalesce)),
        "{:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn thread_ordered_collectives_fail_closed() {
    use radix_diagnostics::DiagnosticId;
    for (locale, head) in [
        (
            "la",
            "reducta via summa ex [1, 2] apud [i] filum ordered sit s { redde s }",
        ),
        (
            "la",
            "scan via summa ex [1, 2] apud [i] filum ordered sit s { redde s }",
        ),
        (
            "en",
            "reduce via sum from [1, 2] at [i] thread ordered let s { return s }",
        ),
        (
            "en",
            "scan via sum from [1, 2] at [i] thread ordered let s { return s }",
        ),
    ] {
        let source = if locale == "en" {
            format!("main {{ return {head} }}")
        } else {
            format!("incipit {{ redde {head} }}")
        };
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                locale,
            ))
            .unwrap(),
        );
        let fixture = crate::test_support::analyze_source_with_config(&source, config);
        assert!(
            fixture
                .result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::ThreadOrderedCollectiveNotBuilt)),
            "{locale}: {:?}",
            fixture.result.diagnostics
        );
    }
}

#[test]
fn thread_ordered_corpus_refusals() {
    use radix_diagnostics::DiagnosticId;
    for (locale, corpus, expected) in [
        (
            "en",
            include_str!("../../../corpus/behavior/thread-ordered/en-loop/main.fab"),
            DiagnosticId::ThreadOrderedLoopNoCombine,
        ),
        (
            "la",
            include_str!("../../../corpus/behavior/thread-ordered/la-loop/main.fab"),
            DiagnosticId::ThreadOrderedLoopNoCombine,
        ),
        (
            "en",
            include_str!("../../../corpus/behavior/thread-ordered/en-unknown/main.fab"),
            DiagnosticId::ThreadModeUnknown,
        ),
        (
            "la",
            include_str!("../../../corpus/behavior/thread-ordered/la-unknown/main.fab"),
            DiagnosticId::ThreadModeUnknown,
        ),
    ] {
        let source = corpus.split_once("+++ faber\n").unwrap().1;
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                locale,
            ))
            .unwrap(),
        );
        let fixture = crate::test_support::analyze_source_with_config(source, config);
        assert!(
            fixture
                .result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(expected)),
            "{locale}: {:?}",
            fixture.result.diagnostics
        );
    }
}

#[test]
fn en_print_call_hints_the_console_namespace_or_a_bound_value() {
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let fixture = crate::test_support::analyze_source_with_config("incipit { print(1) }", config);
    assert!(
        fixture
            .result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WriteCallee)),
        "`print(1)` under `en` must report E0508: {:?}",
        fixture.result.diagnostics
    );
}
