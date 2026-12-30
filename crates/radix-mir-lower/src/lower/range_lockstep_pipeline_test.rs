#![cfg(feature = "private-tests")]
//! End-to-end MIR lowering of aligned range lockstep walks from Faber source.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;
/// Lower one behavior case body through parse, semantic analysis, MIR lowering,
/// and MIR validation, then hand the validated program to `inspect`. Requires an
/// analysis success and no lowering errors.
pub(super) fn with_lowered_case_mode_and_interner<R>(
    source: &str,
    locale: &str,
    device: bool,
    check_capability: bool,
    inspect: impl FnOnce(&ValidatedMir<'_>, &Interner) -> R,
) -> R {
    with_lowered_case_and_templates(source, locale, device, check_capability, |validated, interner, _| {
        inspect(validated, interner)
    })
}

pub(super) fn with_lowered_case_and_templates<R>(
    source: &str,
    locale: &str,
    device: bool,
    check_capability: bool,
    inspect: impl FnOnce(&ValidatedMir<'_>, &Interner, &[MirFunction]) -> R,
) -> R {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed source");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    config.file_interfaces.insert(
        radix_semantic::deprecated_io::CONSOLE.to_owned(),
        radix_semantic::test_support::console_stand_in(),
    );
    config
        .file_interfaces
        .insert("console".to_owned(), radix_semantic::test_support::console_stand_in());
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic analysis failed: {:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
        hir,
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &function_facts,
        resolved_uses: &resolved_uses,
        qualified_identities: &qualified_identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("aligned range lockstep MIR failed: {errors:?}"));
    let capability = if device {
        radix_mir_clif::capability::classify_with_types_and_device(
            lowered.validated.program(),
            &lowered.validated.validation().types,
            &radix_mir_clif::capability::DeviceRoute::default(),
        )
    } else {
        radix_mir_clif::capability::classify_with_interner(
            lowered.validated.program(),
            &lowered.validated.validation().types,
            &lowered.interner,
        )
    };
    assert!(
        !check_capability || matches!(capability, radix_types::vocabulary::Lowerability::Capable),
        "CLIF capability: {capability:?}"
    );
    inspect(&lowered.validated, &lowered.interner, &lowered.generic_templates)
}

fn with_lowered_case_mode<R>(
    source: &str,
    locale: &str,
    device: bool,
    check_capability: bool,
    inspect: impl FnOnce(&ValidatedMir<'_>) -> R,
) -> R {
    with_lowered_case_mode_and_interner(source, locale, device, check_capability, |validated, _| inspect(validated))
}

fn with_lowered_case_capability<R>(
    source: &str,
    locale: &str,
    check_capability: bool,
    inspect: impl FnOnce(&ValidatedMir<'_>) -> R,
) -> R {
    with_lowered_case_mode(source, locale, false, check_capability, inspect)
}

pub(super) fn with_lowered_case_allow_empty<R>(
    source: &str,
    locale: &str,
    inspect: impl FnOnce(&ValidatedMir<'_>) -> R,
) -> R {
    with_lowered_case_capability(source, locale, true, inspect)
}

fn with_lowered_case<R>(source: &str, locale: &str, inspect: impl FnOnce(&ValidatedMir<'_>) -> R) -> R {
    with_lowered_case_allow_empty(source, locale, |validated| {
        assert!(
            validated
                .program()
                .functions
                .iter()
                .any(|function| function.blocks.len() > 1),
            "the aligned walks lowered to control flow"
        );
        inspect(validated)
    })
}

/// Lower and validate a behavior case with control flow.
fn lower_case(source: &str, locale: &str) {
    with_lowered_case(source, locale, |_| ());
}
#[test]
fn implied_lockstep_length_mismatch_refused_in_both_locales() {
    for (source, locale) in [
        (
            include_str!(
                "../../../../corpus/reference/concept/range-head-sugar-en/invalid-lockstep-implied-descending-mismatch.fab"
            ),
            "en",
        ),
        (
            include_str!(
                "../../../../corpus/reference/concept/range-head-sugar-la/invalid-lockstep-implied-descending-mismatch.fab"
            ),
            "la",
        ),
    ] {
        let body = source.split_once("+++ faber\n").unwrap().1;
        let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).unwrap();
        let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(body, &pack));
        assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(pack);
        let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
        assert!(
            analysis
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch)),
            "{:?}",
            analysis.diagnostics
        );
    }
}

#[test]
fn stepped_descending_lockstep_length_mismatch_is_refused() {
    let source = include_str!(
        "../../../../corpus/reference/concept/range-head-sugar-en/invalid-lockstep-descending-step-mismatch.fab"
    );
    let body = source.split_once("+++ faber\n").unwrap().1;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(body, &pack));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    assert!(
        analysis
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch)),
        "{:?}",
        analysis.diagnostics
    );
    lower_case(
        "main { for reverse 0 … 10 step 5 with 0 … 10 step 5 let i with j { let signed value ← i + j } }",
        "en",
    );
}

#[test]
fn real_complex_mixed_width_is_refused_with_e1119() {
    let source = include_str!("../../../../corpus/behavior/complex/mixed-width-real-complex/main.fab");
    let (_, after_header) = source
        .split_once("+++ faber\n")
        .expect("mixed-width real-complex case declares a Faber source section");
    let body = after_header
        .split_once("\n+++ ")
        .map_or(after_header, |(body, _)| body);
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(body, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed source");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    config.file_interfaces.insert(
        radix_semantic::deprecated_io::CONSOLE.to_owned(),
        radix_semantic::test_support::console_stand_in(),
    );
    config
        .file_interfaces
        .insert("console".to_owned(), radix_semantic::test_support::console_stand_in());
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    let errors: Vec<_> = analysis
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .collect();
    assert!(
        !errors.is_empty(),
        "expected E1119 diagnostics for mixed-width real-complex case"
    );
    assert!(
        errors
            .iter()
            .all(|diagnostic| diagnostic.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ComplexOperandMismatch)),
        "expected only E1119 ComplexOperandMismatch diagnostics, got: {errors:?}"
    );
}

/// Same-width real–complex arithmetic with `mut` parameters, inferred bindings, `const`
/// floats, and shaped integer literals lowers CLIF-capable and executes on CLIF JIT.
#[test]
fn carried_increment_and_decrement_statement_sites_resolve() {
    let source = r#"
@ kernel
@ public
fn step(wrapping<u32> input) → wrapping<u32> {
    mut wrapping<u32> x ← 4294967295
    x ↑
    return x
}
@ kernel
@ public
fn step_down(wrapping<i32> input) → wrapping<i32> {
    mut wrapping<i32> x ← -2147483648
    x ↓
    return x
}
@ kernel
@ public
fn widen(i32 input) → i32 {
    mut i32 x ← 2147483647
    x ↑
    x ↓
    let i32 product ← input * 3
    return product
}
@ kernel
@ public
fn negate(i32 x) → i32 { return -x }
main {}
"#;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().unwrap();
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
        hir,
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &function_facts,
        resolved_uses: &resolved_uses,
        qualified_identities: &qualified_identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &parsed.interner,
    };
    // Value IDs are only unique inside a function: seeding one must not affect another.
    let host = lower_analyzed_unit(
        view,
        MirLoweringOptions { kernel_lowering: KernelLowering::Host, ..MirLoweringOptions::default() },
    )
    .expect("host lowering");
    let mut program = host.validated.program().clone();
    let mut types = (*host.validated.validation().types).clone();
    let site = |program: &MirProgram, name: &str, op: MirBinOp| {
        program.functions.iter().find(|f| f.name.is_some_and(|n| parsed.interner.resolve(n) == name))
            .and_then(|f| f.blocks.iter().flat_map(|b| &b.statements).find_map(|s| match &s.kind {
                MirStatementKind::Assign { value, .. } if matches!(value.kind, MirValueKind::Binary { op: found, .. } if found == op) => Some((f.id, value.id, value.ty)),
                _ => None,
            })).expect("increment/decrement value")
    };
    let (up_fn, up_id, up_ty) = site(&program, "step", MirBinOp::Add);
    let (down_fn, down_id, down_ty) = site(&program, "step_down", MirBinOp::Sub);
    assert_ne!(up_fn, down_fn);
    assert_eq!(up_id, down_id, "the regression needs colliding function-local IDs");
    let seeds = FxHashMap::from_iter([(up_fn, FxHashSet::from_iter([up_id]))]);
    carriers::carry_flagged_intermediates(&seeds, &mut types, &mut program);
    let (_, _, carried_ty) = site(&program, "step", MirBinOp::Add);
    let (_, after_down_id, after_down_ty) = site(&program, "step_down", MirBinOp::Sub);
    assert_ne!(carried_ty, up_ty);
    assert!(matches!(
        types.get(carried_ty.semantic_id()),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I64)
    ));
    assert_eq!((after_down_id, after_down_ty), (down_id, down_ty));
    let lowered = lower_analyzed_unit(
        view,
        MirLoweringOptions { kernel_lowering: KernelLowering::Device, ..MirLoweringOptions::default() },
    )
    .expect("device lowering");
    for (name, expected_op) in [("step", MirBinOp::Add), ("step_down", MirBinOp::Sub)] {
        let (_, _, ty) = site(lowered.validated.program(), name, expected_op);
        assert!(
            matches!(
                lowered.validated.validation().types.get(ty.semantic_id()),
                Type::SizedNumeric(Primitive::Int, NumericWidth::I64)
            ),
            "{name}"
        );
    }
    // The callable seeds use HIR identities, even when all expression and statement spans
    // have been erased after semantic analysis.
    struct EraseSpans;
    impl radix_hir::visit::HirVisitorMut for EraseSpans {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            expr.span = Span::default();
            radix_hir::visit::walk_expr_mut(self, expr);
        }
        fn visit_stmt_mut(&mut self, stmt: &mut HirStatement) {
            stmt.span = Span::default();
            radix_hir::visit::walk_stmt_mut(self, stmt);
        }
    }
    let mut erased = hir.clone();
    radix_hir::visit::HirVisitorMut::visit_program_mut(&mut EraseSpans, &mut erased);
    let erased_view = AnalyzedModuleApplicationView { hir: &erased, ..view };
    let erased_lowered = lower_analyzed_unit(erased_view, MirLoweringOptions::default()).expect("zero-span lowering");
    let carrier_facts = |lowered: &LoweredMirUnit<'_>| {
        lowered.validated.program().functions.iter().map(|f| {
            let computations = f.blocks.iter().flat_map(|b| &b.statements).filter_map(|s| match &s.kind {
                MirStatementKind::Assign { value, .. } if matches!(value.kind, MirValueKind::Binary { .. })
                    && matches!(lowered.validated.validation().types.get(value.ty.semantic_id()), Type::SizedNumeric(Primitive::Int, NumericWidth::I64)) => Some(value.id),
                _ => None,
            }).collect::<Vec<_>>();
            let checks = f.blocks.iter().flat_map(|b| &b.statements).filter(|s| matches!(&s.kind,
                MirStatementKind::RuntimeCall { call, .. } if matches!(&call.intrinsic, radix_mir::MirIntrinsic::Convert(c) if c.store.is_some())
            )).count();
            (f.id, computations, checks)
        }).collect::<Vec<_>>()
    };
    let wide = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|f| {
            f.name
                .is_some_and(|n| parsed.interner.resolve(n) == "widen")
        })
        .expect("wide kernel");
    assert!(wide.blocks.iter().flat_map(|b| &b.statements).any(|s| {
        match &s.kind {
            MirStatementKind::Assign { value, .. } => {
                matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Mul, .. })
                    && matches!(
                        lowered
                            .validated
                            .validation()
                            .types
                            .get(value.ty.semantic_id()),
                        Type::SizedNumeric(Primitive::Int, NumericWidth::I64)
                    )
            }
            _ => false,
        }
    }));
    assert!(wide.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(&s.kind,
        MirStatementKind::RuntimeCall { call, .. } if matches!(&call.intrinsic, radix_mir::MirIntrinsic::Convert(c) if c.store.is_some() && matches!(lowered.validated.validation().types.get(c.source_ty.semantic_id()), Type::SizedNumeric(Primitive::Int, NumericWidth::I64)))
    )));
    let original_facts = carrier_facts(&lowered);
    assert!(
        original_facts
            .iter()
            .any(|(_, computations, checks)| !computations.is_empty() && *checks > 0)
    );
    assert_eq!(original_facts, carrier_facts(&erased_lowered));
    fn without_spans(mut program: MirProgram) -> MirProgram {
        for function in &mut program.functions {
            function.span = Span::default();
            for param in &mut function.params {
                param.span = Span::default();
            }
            for local in &mut function.locals {
                local.span = Span::default();
            }
            for temp in &mut function.temps {
                temp.span = Span::default();
            }
            for block in &mut function.blocks {
                block.span = Span::default();
                block.terminator.span = Span::default();
                for stmt in &mut block.statements {
                    stmt.span = Span::default();
                    if let MirStatementKind::Assign { value, .. } = &mut stmt.kind {
                        value.span = Span::default();
                    }
                }
            }
        }
        program
    }
    assert_eq!(
        without_spans(lowered.validated.program().clone()),
        without_spans(erased_lowered.validated.program().clone())
    );
}

#[test]
fn descending_range_computed_list_index_validates() {
    let source = include_str!("../../../../corpus/behavior/loop/descending-list-carry/main.fab");
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("Faber source section");
    lower_case(body, "en");
}

#[test]
fn implied_range_reductions_and_explicit_inverted_lower_through_pipeline() {
    let source = include_str!("../../../../corpus/reference/concept/range-head-sugar-en/mir-implied-ranges.fab");
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ text stdout\n"))
        .expect("case declares source and stdout")
        .0;
    with_lowered_case(body, "en", |validated| {
        let dump = dump_program(validated.program());
        // Entry validates the authored step before the ascending admission test.
        assert!(dump.contains("%2 = _2 > const signed 0: ty#3\n    branch %2 bb3 bb4"), "{dump}");
        assert!(dump.contains("bb4:\n    runtime panic"), "{dump}");
        assert!(dump.contains("%4 = _0 < _1: ty#3\n    branch %4 bb5 bb7"), "{dump}");
        // The inclusive product folds only on admission and starts at identity 1.
        assert!(dump.contains("%47 = const signed 1: ty#40"), "{dump}");
        assert!(dump.contains("%52 = _29 <= _30: ty#3\n    branch %52 bb51 bb53"), "{dump}");
        assert!(dump.contains("%47 = %47 * %53"), "{dump}");
    });
}

#[test]
fn explicit_inverted_range_lowers_with_ascending_admission() {
    with_lowered_case("main { for range 10 … 0 step 5 let i { } }", "en", |validated| {
        let dump = dump_program(validated.program());
        assert!(dump.contains(" <= "), "{dump}");
        assert!(!dump.contains(" >= "), "{dump}");
    });
}

#[test]
fn explicit_product_axes_use_ascending_admission() {
    with_lowered_case(
        "main { for range 10 … 0 step 5, range 4 … 1 let i, j { } for range 8 ‥ 0 step 0, range 0 ‥ 2 let i, j { } }",
        "en",
        |validated| {
            let dump = dump_program(validated.program());
            assert!(dump.matches(" <= ").count() >= 2, "{dump}");
            assert!(!dump.contains(" >= "), "{dump}");
            assert!(!dump.contains("const signed -1"), "{dump}");
            assert!(dump.contains("runtime panic"), "{dump}");
        },
    );
}

#[test]
fn empty_batched_matmul_corpus_lowers() {
    let case = include_str!("../../../../corpus/behavior/device-programs/empty-batched-matmul/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    with_lowered_case_mode_and_interner(source, "en", true, false, |validated, _interner| {
        assert!(
            validated
                .program()
                .functions
                .iter()
                .flat_map(|f| &f.blocks)
                .flat_map(|b| &b.statements)
                .any(|s| matches!(
                    &s.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if call.intrinsic == MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorGet)
                )),
            "indexed output read must lower to TensorGet"
        );
    });
}

#[test]
fn joined_dynamic_tensor_range_reductions_lower() {
    let case = include_str!("../../../../corpus/behavior/reduction/joined-dynamic-tensor-range/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    with_lowered_case_mode_and_interner(source, "en", true, true, |validated, interner| {
        let mismatch = validated
            .program()
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.statements)
            .filter(|s| {
                matches!(&s.kind,
                    MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Panic)
                        && matches!(call.args.as_slice(), [MirOperand::Constant(MirConstant::String(message))]
                            if interner.resolve(*message) == "iteration sources must have equal length")
                )
            })
            .count();
        assert!(mismatch >= 3, "each dynamic mixed reduction must guard its extent");
        let step_checks = validated
            .program()
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.statements)
            .filter(|s| {
                matches!(&s.kind,
                    MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Panic)
                        && matches!(call.args.as_slice(), [MirOperand::Constant(MirConstant::String(message))]
                            if interner.resolve(*message) == "range step must be positive")
                )
            })
            .count();
        assert!(step_checks >= 2, "dynamic steps must be checked");
        assert!(
            !radix_mir_clif::emit_object_with_device(validated, interner, &Default::default())
                .expect("routed CLIF emission")
                .bytes
                .is_empty()
        );
    });
    for case in [
        include_str!("../../../../corpus/behavior/reduction/joined-dynamic-tensor-mismatch/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-dynamic-range-tensor-mismatch/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-dynamic-wide-extent-mismatch/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-dynamic-tensor-source-order/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-range-tensor-rank-two-refused/main.fab"),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        with_lowered_case_mode_and_interner(source, "en", true, true, |validated, interner| {
            assert!(
                !radix_mir_clif::emit_object_with_device(validated, interner, &Default::default())
                    .expect("routed CLIF emission")
                    .bytes
                    .is_empty()
            );
        });
    }
}

#[test]
fn joined_range_reduction_corpus_lowers_through_the_pipeline() {
    for case in [
        include_str!("../../../../corpus/behavior/reduction/range-lockstep-folds/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-empty-invalid-step/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-static-mismatch-invalid-step/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-range-invalid-step-rejected/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-range-negative-step-rejected/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-empty-primary-step-trap/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-empty-dynamic-steps/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-inclusive-zero-steps/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/range-lockstep-implied/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/range-lockstep-mixed-direction/main.fab"),
    ] {
        let body = case
            .split_once("+++ faber\n")
            .map(|(_, body)| body.split_once("\n+++ ").map_or(body, |(body, _)| body))
            .expect("behavior case has a Faber source section");
        lower_case(body, "en");
    }
}

#[test]
fn static_mismatch_invalid_step_reaches_range_step_panic() {
    for case in [
        include_str!("../../../../corpus/behavior/lockstep/static-mismatch-later-invalid-step/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-static-mismatch-invalid-step/main.fab"),
    ] {
        let source = case.split_once("+++ faber\n").unwrap().1;
        with_lowered_case_mode_and_interner(source, "en", false, true, |validated, interner| {
            let has_step_panic = validated
                .program()
                .functions
                .iter()
                .flat_map(|f| &f.blocks)
                .flat_map(|block| &block.statements)
                .any(|statement| {
                    matches!(&statement.kind,
                        MirStatementKind::RuntimeCall { call, .. }
                        if matches!(call.intrinsic, MirIntrinsic::Panic)
                            && matches!(call.args.as_slice(), [MirOperand::Constant(MirConstant::String(message))]
                                if interner.resolve(*message) == radix_runtime_contract::trap::text::RANGE_STEP))
                });
            assert!(has_step_panic, "missing RangeStep panic");
        });
    }
}

#[test]
fn joined_range_reduction_reference_cases_lower_through_the_pipeline() {
    for (case, locale) in [
        (
            include_str!(
                "../../../../corpus/reference/concept/reducta-range-en/reducta-lockstep-implied-range-source.fab"
            ),
            "en",
        ),
        (
            include_str!("../../../../corpus/reference/concept/reducta-range-la/reducta-lockstep-range-source.fab"),
            "la",
        ),
    ] {
        let body = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ ")
            .unwrap()
            .0;
        lower_case(body, locale);
    }
}

#[test]
fn complex_vector_cross_pipeline() {
    let source = include_str!("../../../../corpus/behavior/complex/vector-cross/main.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_allow_empty(body, "en", |validated| {
        let dump = dump_program(validated.program());
        assert!(dump.contains("complex_mul"), "{dump}");
        assert!(dump.contains("complex_sub"), "{dump}");
    });
}

#[test]
fn complex_vector_dot_method_pipeline() {
    let source = include_str!("../../../../corpus/behavior/complex/vector-dot-method/main.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_allow_empty(body, "en", |validated| {
        let dump = dump_program(validated.program());
        assert!(dump.contains("complex_mul"), "{dump}");
        assert!(dump.contains("complex_add"), "{dump}");
    });
}

#[test]
fn joined_range_identity_conversion_lowers_through_pipeline() {
    let source = include_str!("../../../../corpus/behavior/reduction/joined-range-identity-conversion/main.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    lower_case(body, "en");
}

#[test]
fn joined_range_tensor_fold_lowers_through_pipeline() {
    let source = include_str!("../../../../corpus/behavior/reduction/joined-range-tensor-fold/main.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_mode(body, "en", true, true, |validated| {
        let dump = dump_program(validated.program());
        assert!(dump.contains("tensor_get"), "{dump}");
    });
}

#[test]
fn implied_empty_positive_step_corpus_lowers_through_pipeline() {
    let source = include_str!("../../../../corpus/behavior/reduction/implied-empty-positive-step/main.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    lower_case(body, "en");
}

#[test]
fn implied_empty_invalid_step_corpus_lowers_through_pipeline() {
    for source in [
        include_str!("../../../../corpus/behavior/reduction/implied-empty-zero-step-traps/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/implied-empty-negative-step-traps/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/implied-negative-bound-step-traps/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/implied-negative-bound-zero-step-traps/main.fab"),
    ] {
        let body = source
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ ")
            .unwrap()
            .0;
        lower_case(body, "en");
    }
}

#[test]
fn complex_vector_elementwise_methods_pipeline() {
    let source = include_str!("../../../../corpus/behavior/complex/vector-method-arithmetic/main.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_allow_empty(body, "en", |validated| {
        let dump = dump_program(validated.program());
        assert!(dump.matches("complex_add").count() >= 4, "{dump}");
        assert!(dump.matches("complex_sub").count() >= 2, "{dump}");
    });
}

#[test]
fn complex_vector_elementwise_mul_div_pipeline() {
    let source = include_str!("../../../../corpus/behavior/complex/vector-method-mul-div/main.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_allow_empty(body, "en", |validated| {
        let dump = dump_program(validated.program());
        assert!(dump.matches("complex_mul").count() >= 4, "{dump}");
        assert!(dump.matches("complex_div").count() >= 2, "{dump}");
    });
}

#[test]
fn complex_tensor_reads_reach_validated_mir() {
    for source in [
        include_str!("../../../../corpus/behavior/complex/tensor-f64-cell-reads/main.fab"),
        include_str!("../../../../corpus/behavior/complex/tensor-narrow-optional-read-clif/main.fab"),
    ] {
        let body = source
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        // The standalone classifier lacks the device bridge used by these tensor cases;
        // this test checks MIR validation, not CLIF capability or execution.
        with_lowered_case_capability(body, "en", false, |validated| {
            let dump = dump_program(validated.program());
            assert!(dump.contains("tensor_get"), "{dump}");
        });
    }
}

#[test]
fn carried_fragment_composition_preserves_computations_and_checked_returns() {
    let source = r#"
@ kernel
fn scale(i32 x) → i32 {
    return x * 3
}
@ kernel
@ public
fn outer(i32 x) → i32 {
    return scale(x)
}
main {}
"#;
    with_lowered_case_mode(source, "en", true, false, |validated| {
        let program = validated.program();
        let outer = program.functions.iter().find(|f| f.source.is_some() && f.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(&s.kind, MirStatementKind::Assign { value, .. } if matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Mul, .. })))).expect("composed multiplication");
        let statements = outer
            .blocks
            .iter()
            .flat_map(|b| &b.statements)
            .collect::<Vec<_>>();
        assert!(statements.iter().any(|s| matches!(&s.kind, MirStatementKind::Assign { value, .. } if matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Mul, .. }) && matches!(validated.validation().types.get(value.ty.semantic_id()), Type::SizedNumeric(Primitive::Int, NumericWidth::I64)))));
        assert!(statements.iter().any(|s| matches!(&s.kind, MirStatementKind::RuntimeCall { call, .. } if matches!(&call.intrinsic, radix_mir::MirIntrinsic::Convert(c) if c.store.is_some()))));
    });
}

#[test]
fn carried_kernel_call_body_survives_composition() {
    let source = r#"
@ kernel
@ public
fn total(ti32[4] a) → i32 {
    return reduce via sum from a at [i] thread lane let v {
        return v * 3
    }
}
@ kernel
@ public
fn caller(ti32[4] a) → i32 {
    return total(a)
}
main {}
"#;
    with_lowered_case_mode(source, "en", true, false, |validated| {
        let program = validated.program();
        let functions_with_carrier = program
            .functions
            .iter()
            .filter(|f| {
                f.blocks
                    .iter()
                    .flat_map(|b| &b.statements)
                    .any(|s| match &s.kind {
                        MirStatementKind::Assign { value, .. }
                            if matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Mul, .. })
                                && matches!(
                                    validated.validation().types.get(value.ty.semantic_id()),
                                    Type::SizedNumeric(Primitive::Int, NumericWidth::I64)
                                ) =>
                        {
                            true
                        }
                        _ => false,
                    })
            })
            .count();
        assert!(
            functions_with_carrier >= 2,
            "launch and composed caller must both carry the multiplication: {functions_with_carrier}"
        );
    });
}

#[test]
fn carried_generic_instance_keeps_template_value_seeds() {
    let source = r#"
@ kernel
fn scaled<size N>(ti32[N] a) → i32 {
    return reduce via sum from a at [i] thread lane let v { return v * 3 }
}
@ kernel
@ public
fn caller(ti32[4] a) → i32 { return scaled(a) }
main {}
"#;
    with_lowered_case_mode(source, "en", true, false, |validated| {
        assert!(
            validated
                .program()
                .functions
                .iter()
                .flat_map(|f| &f.blocks)
                .flat_map(|b| &b.statements)
                .any(|s| match &s.kind {
                    MirStatementKind::Assign { value, .. } =>
                        matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Mul, .. })
                            && matches!(
                                validated.validation().types.get(value.ty.semantic_id()),
                                Type::SizedNumeric(Primitive::Int, NumericWidth::I64)
                            ),
                    _ => false,
                }),
            "specialized multiplication must use the carrier"
        );
    });
}

#[test]
fn joined_range_length_rejections_precede_lowering() {
    for (case, expected) in [
        (
            include_str!("../../../../corpus/behavior/reduction/joined-range-tensor-length-mismatch/main.fab"),
            radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch,
        ),
        (
            include_str!("../../../../corpus/behavior/reduction/joined-range-length-unproven/main.fab"),
            radix_diagnostics::DiagnosticId::ForLoopLockstepLengthUnproven,
        ),
    ] {
        let source = case.split_once("+++ faber\n").unwrap().1;
        let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
        let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
        assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(pack);
        let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
        assert!(
            analysis
                .diagnostics
                .iter()
                .any(|error| error.diagnostic_id == Some(expected)),
            "{:?}",
            analysis.diagnostics
        );
    }
}

#[test]
fn empty_implied_range_mismatch_is_rejected_through_pipeline() {
    for case in [
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/invalid-lockstep-empty-mismatch.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-empty-static-step-mismatch/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/nested-descending-length-mismatch/main.fab"),
        include_str!(
            "../../../../corpus/reference/concept/range-head-sugar-en/invalid-lockstep-full-width-mismatch.fab"
        ),
    ] {
        let source = case.split_once("+++ faber\n").unwrap().1;
        let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
        let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
        assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(pack);
        let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
        assert!(
            analysis
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch)),
            "{:?}",
            analysis.diagnostics
        );
    }
}
#[path = "device_i16_pipeline_test.rs"]
mod device_i16_pipeline_test;

#[path = "transitive_vector_pipeline_test.rs"]
mod transitive_vector_pipeline_test;

#[test]
fn static_aligned_empty_mismatch_is_rejected_through_pipeline() {
    let source =
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/invalid-static-aligned-empty.fab");
    let case_body = source.split_once("+++ faber\n").unwrap().1;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(case_body, &pack));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    assert!(
        analysis
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch)),
        "{:?}",
        analysis.diagnostics
    );
}

#[test]
fn joined_reduction_evaluates_constant_companion_expressions() {
    for case in [
        include_str!("../../../../corpus/behavior/reduction/joined-companion-bound-overflow/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-companion-start-overflow/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-companion-step-overflow/main.fab"),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        with_lowered_case_allow_empty(source, "en", |validated| {
            let dump = dump_program(validated.program());
            assert_eq!(
                dump.matches("const signed 9223372036854775807 + const signed 1")
                    .count(),
                1,
                "{dump}"
            );
            assert!(dump.contains(" - const signed 9223372036854775807"), "{dump}");
        });
    }
}

#[test]
fn joined_reduction_primary_precedes_tensor_capture() {
    for case in [
        include_str!("../../../../corpus/behavior/reduction/joined-primary-before-tensor/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-companion-before-tensor/main.fab"),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        with_lowered_case_mode(source, "en", true, true, |validated| {
            let dump = dump_program(validated.program());
            let overflow = dump
                .find("const signed 9223372036854775807 + const signed 1")
                .unwrap();
            let tensor_call = dump[overflow..].find("call def#").expect(&dump) + overflow;
            assert!(overflow < tensor_call, "{dump}");
        });
    }
}

#[test]
fn joined_reduction_tensor_precedes_later_range() {
    let case = include_str!("../../../../corpus/behavior/reduction/joined-tensor-before-companion-overflow/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    with_lowered_case_mode(source, "en", true, true, |validated| {
        let dump = dump_program(validated.program());
        let call = dump.find("call def#").expect(&dump);
        let overflow = dump
            .find("const signed 9223372036854775807 + const signed 1")
            .expect(&dump);
        assert!(call < overflow, "{dump}");
        assert_eq!(dump.matches("call def#").count(), 1, "{dump}");
    });
}

#[test]
fn joined_empty_dynamic_mismatches_lower_with_entry_traps() {
    for case in [
        include_str!("../../../../corpus/behavior/reduction/joined-empty-dynamic-negative-step-mismatch/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-empty-dynamic-zero-step-mismatch/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-empty-dynamic-step-mismatch/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-dynamic-tensor-invalid-step/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-dynamic-range-invalid-step/main.fab"),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        with_lowered_case_mode_and_interner(source, "en", true, true, |validated, interner| {
            let dump = dump_program(validated.program());
            let function = validated
                .program()
                .functions
                .iter()
                .find(|f| {
                    f.blocks.iter().any(|b| {
                        b.statements.iter().any(|s| {
                            matches!(&s.kind,
                    MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Panic))
                        })
                    })
                })
                .unwrap();
            let trap = |text: &str| {
                function
                    .blocks
                    .iter()
                    .find(|block| {
                        block.statements.iter().any(|s| {
                            matches!(&s.kind, MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::Panic)
                    && matches!(call.args.as_slice(), [MirOperand::Constant(MirConstant::String(message))]
                        if interner.resolve(*message) == text))
                        })
                    })
                    .unwrap()
                    .id
            };
            let step = trap("range step must be positive");
            let mismatch = trap("iteration sources must have equal length");
            let check = function
                .blocks
                .iter()
                .find(|block| {
                    matches!(block.terminator.kind,
                MirTerminatorKind::Branch { else_block, .. } if else_block == step)
                })
                .unwrap();
            let mut pending = vec![check.id];
            let mut seen = Vec::new();
            while let Some(id) = pending.pop() {
                if seen.contains(&id) {
                    continue;
                }
                seen.push(id);
                match &function.block_by_id(id).unwrap().terminator.kind {
                    MirTerminatorKind::Goto(next) => pending.push(*next),
                    MirTerminatorKind::Branch {
                        condition: MirOperand::Constant(MirConstant::Bool(true)),
                        then_block,
                        ..
                    } => pending.push(*then_block),
                    MirTerminatorKind::Branch { then_block, else_block, .. } => {
                        pending.extend([*then_block, *else_block])
                    }
                    _ => {}
                }
            }
            assert!(seen.contains(&mismatch), "{dump}");
            let mut pending = vec![MirBlockId(0)];
            let mut without_check = Vec::new();
            while let Some(id) = pending.pop() {
                if id == check.id || without_check.contains(&id) {
                    continue;
                }
                without_check.push(id);
                pending.extend(radix_mir::visit::block_successors(function.block_by_id(id).unwrap()));
            }
            assert!(!without_check.contains(&mismatch), "step check must dominate mismatch: {dump}");
            assert!(matches!(
                function.block_by_id(mismatch).unwrap().terminator.kind,
                MirTerminatorKind::Unreachable
            ));
            assert!(
                !radix_mir_clif::emit_object_with_device(validated, interner, &Default::default())
                    .expect("CLIF emission")
                    .bytes
                    .is_empty()
            );
        });
    }
}

#[test]
fn joined_empty_dynamic_steps_are_checked_in_source_order() {
    let case = include_str!("../../../../corpus/behavior/reduction/joined-empty-dynamic-steps/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    with_lowered_case_mode_and_interner(source, "en", false, true, |validated, interner| {
        let dump = dump_program(validated.program());
        assert_eq!(dump.matches("call def#").count(), 2, "{dump}");
        let panics: Vec<_> = validated
            .program()
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.statements)
            .filter_map(|s| match &s.kind {
                MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Panic) => {
                    match call.args.as_slice() {
                        [MirOperand::Constant(MirConstant::String(message))] => Some(interner.resolve(*message)),
                        _ => None,
                    }
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            panics
                .iter()
                .filter(|text| **text == "range step must be positive")
                .count(),
            2,
            "{dump}"
        );
        assert!(panics.contains(&"iteration sources must have equal length"), "{dump}");
    });
}

#[test]
fn mixed_collection_range_lowers_through_pipeline() {
    let source = r#"
fn bound(signed n) → signed { return n }
fn probe(list<signed> xs, signed n, signed step_size) → signed {
    mut signed total ← 0
    for from xs with exclusive bound(n) let x with i { total ← total + x + i }
    for inclusive bound(n) with xs with 3 … 1 let i with x with j { total ← total + i + x + j }
    for from xs with exclusive bound(n) step step_size let x with i { total ← total + x + i }
    return total
}
"#;
    with_lowered_case(source, "en", |validated| {
        let dump = dump_program(validated.program());
        assert_eq!(dump.matches("call def#").count(), 3, "{dump}");
        assert!(dump.matches("runtime panic").count() >= 4, "{dump}");
    });
}

#[test]
fn mixed_latin_cum_lowers_through_pipeline() {
    let source = include_str!("../../../../corpus/behavior/lockstep/mixed-latin-cum/main.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    let body = body
        .replace("importa ex \"norma:console\"", "")
        .replace("console.out ⇇ \"§ §\\n\"(x, i)", "sit signatus sum ← x + i")
        .replace("console.out ⇇ \"§ § §\\n\"(i, x, j)", "sit signatus sum ← i + x + j");
    with_lowered_case_mode_and_interner(&body, "la", false, true, |validated, interner| {
        assert!(
            !radix_mir_clif::emit_object(validated, interner)
                .expect("CLIF emission")
                .bytes
                .is_empty()
        );
    });
    let source = include_str!("../../../../corpus/behavior/lockstep/mixed-capture-before-effect/main.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    let body = body
        .replace("import from \"norma:console\"", "")
        .replace("console.out ⇇ \"§ §\\n\"(x, i)", "let signed sum ← x + i")
        .replace(
            "console.out ⇇ \"§ §\\n\"(values[0], values[1])",
            "let signed sum ← values[0] + values[1]",
        );
    with_lowered_case_mode_and_interner(&body, "en", false, true, |validated, interner| {
        assert!(
            !radix_mir_clif::emit_object(validated, interner)
                .expect("CLIF emission")
                .bytes
                .is_empty()
        );
        let dump = dump_program(validated.program());
        let capture = dump.find("%1 = _0:").expect("fresh collection capture");
        let call = dump.find("call def#").expect("later effect");
        let length = dump
            .find("runtime collection length(%1)")
            .expect("captured length");
        let body = dump.find("%1[_20]").expect("captured body element");
        let mismatch = dump.find("runtime panic").expect("length trap");
        assert_eq!(dump.matches("call def#").count(), 1, "{dump}");
        assert!(
            capture < call && call < length && length < mismatch && mismatch < body,
            "{dump}"
        );
    });
    with_lowered_case_mode_and_interner(
        r#"
fn bound(i32 n) → i32 { return n }
fn take(i32 n) → i32 { return n }
fn probe() → i32 {
    mut i32 total ← 0
    for from [1, 2, 3] with exclusive bound(3) let x with i {
        total ← total + take(i)
    }
    for exclusive bound(3) with [1, 2, 3] let i with x {
        total ← total + take(i)
    }
    return total
}
"#,
        "en",
        false,
        true,
        |validated, interner| {
            assert!(
                !radix_mir_clif::emit_object(validated, interner)
                    .expect("CLIF emission")
                    .bytes
                    .is_empty()
            );
        },
    );
    with_lowered_case_mode_and_interner(
        r#"
fn probe(list<signed> xs, signed m, signed stride) → signed {
    mut signed total ← 0
    for from xs with exclusive 0 with inclusive m step stride let x with i with j {
        total ← total + 777
    }
    return total
}
"#,
        "en",
        false,
        true,
        |validated, interner| {
            use radix_mir::{
                MirBlockId, MirConstant, MirIntrinsic, MirOperand, MirStatementKind, MirTerminatorKind, MirValueKind,
            };
            let function = validated
                .program()
                .functions
                .iter()
                .find(|f| f.name.is_some_and(|n| interner.resolve(n) == "probe"))
                .unwrap();
            let trap_blocks = |text: &str| -> Vec<_> {
                function.blocks.iter().filter(|block| block.statements.iter().any(|statement| {
                    matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. }
                        if matches!(call.intrinsic, MirIntrinsic::Panic)
                        && matches!(call.args.as_slice(), [MirOperand::Constant(MirConstant::String(s))] if interner.resolve(*s) == text))
                })).map(|block| block.id).collect()
            };
            let step = trap_blocks("range step must be positive");
            let mismatch = trap_blocks("iteration sources must have equal length");
            assert_eq!(step.len(), 1);
            assert_eq!(mismatch.len(), 2);
            let predecessor = |target| {
                function.blocks.iter().find(|block| matches!(block.terminator.kind,
                MirTerminatorKind::Branch { then_block, else_block, .. } if then_block == target || else_block == target)).unwrap().id
            };
            let reachable_avoiding = |target: MirBlockId, blocked: MirBlockId| {
                let mut pending = vec![MirBlockId(0)];
                let mut seen = Vec::new();
                while let Some(id) = pending.pop() {
                    if id == blocked || seen.contains(&id) {
                        continue;
                    }
                    if id == target {
                        return true;
                    }
                    seen.push(id);
                    match &function.block_by_id(id).unwrap().terminator.kind {
                        MirTerminatorKind::Goto(next) => pending.push(*next),
                        MirTerminatorKind::Branch { then_block, else_block, .. } => {
                            pending.extend([*then_block, *else_block])
                        }
                        MirTerminatorKind::Switch { cases, default, .. } => {
                            pending.push(*default);
                            pending.extend(cases.iter().map(|case| case.target));
                        }
                        MirTerminatorKind::TryCall { ok_block, error_block, .. } => {
                            pending.extend([*ok_block, *error_block])
                        }
                        _ => {}
                    }
                }
                false
            };
            let body = function.blocks.iter().find(|block| block.statements.iter().any(|statement| {
                matches!(&statement.kind, MirStatementKind::Assign { value, .. }
                    if matches!(&value.kind, MirValueKind::Binary { rhs: MirOperand::Constant(MirConstant::Int(777)), .. }))
            })).unwrap().id;
            let step_check = predecessor(step[0]);
            assert!(reachable_avoiding(mismatch[0], MirBlockId(u32::MAX)));
            for trap in mismatch {
                assert!(!reachable_avoiding(trap, step_check), "step check must dominate mismatch");
                assert!(!reachable_avoiding(body, predecessor(trap)), "length check must dominate body");
            }
            assert!(
                !radix_mir_clif::emit_object(validated, interner)
                    .expect("CLIF emission")
                    .bytes
                    .is_empty()
            );
        },
    );
    with_lowered_case_mode(
        r#"
fn values() → tensor<signed, [3]> { return [10, 11, 12] ↦ tensor<signed, [3]> }
fn probe() → signed { return reduce via sum exclusive 3 with values() let i with j { return i + j } }
"#,
        "en",
        true,
        true,
        |_| (),
    );
    let source = include_str!("../../../../corpus/behavior/lockstep/mixed-wide-mismatch/main.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    let body = body
        .replace("import from \"norma:console\"", "")
        .replace("console.out ⇇ \"body § §\\n\"(i, x)", "let signed sum ← i + x");
    with_lowered_case_mode_and_interner(&body, "en", false, true, |validated, interner| {
        assert!(
            !radix_mir_clif::emit_object(validated, interner)
                .expect("CLIF emission")
                .bytes
                .is_empty()
        );
        let dump = dump_program(validated.program());
        assert_eq!(dump.matches("call def#").count(), 2, "{dump}");
        assert!(dump.contains("runtime panic"), "{dump}");
    });
}

#[test]
fn countdown_single_walk_uses_admission_and_subtraction() {
    let source = "main { for reverse 0 … 3 step 2 let i { } }";
    with_lowered_case_mode(source, "en", false, false, |validated| {
        let dump = dump_program(validated.program());
        assert!(dump.contains(" >= _"), "{dump}");
        assert!(dump.contains(" - _"), "{dump}");
    });
}

#[test]
fn regression_range_and_reduction_cases_lower() {
    for (source, locale) in [
        (
            include_str!(
                "../../../../corpus/reference/concept/reducta-lockstep-roundtrip-en/reducta-lockstep-roundtrip-en.fab"
            ),
            "en",
        ),
        (
            include_str!(
                "../../../../corpus/reference/concept/reducta-lockstep-roundtrip-la/reducta-lockstep-roundtrip-la.fab"
            ),
            "la",
        ),
    ] {
        let source = source
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        with_lowered_case_mode(source, locale, false, false, |_| ());
    }
}

#[test]
fn dynamic_direct_lockstep_runs_in_both_directions() {
    let source = r#"
fn bound(signed n) → signed { return n }
fn probe() → signed {
    mut signed total ← 0
    for inclusive bound(4) step bound(2) with reverse bound(7) … bound(9) let i with j {
        total ← total + i * 10 + j
    }
    for exclusive bound(-1) with inclusive bound(-1) let i with j { total ← total + i + j }
    return total
}
"#;
    with_lowered_case_mode_and_interner(source, "en", false, true, |validated, interner| {
        let function = validated
            .program()
            .functions
            .iter()
            .find(|f| f.name.is_some_and(|n| interner.resolve(n) == "probe"))
            .unwrap();
        let symbols = crate::clif_jit_test::clif_jit_symbols();
        let image = radix_mir_clif::emit_jit_value(validated, interner, &symbols, function.id).expect("JIT");
        let mut cell = [0_i64; 2];
        let mut host = crate::clif_jit_test::ClifJitHost::default();
        // SAFETY: the JIT receives a live host and a two-word result cell.
        unsafe { (image.value_entry())((&raw mut host).cast(), cell.as_mut_ptr()) };
        assert_eq!(cell[1], 84);
    });
}

fn is_wide_int_ty(types: &TypeTable, ty: MirType, expect_unsigned: Option<bool>) -> bool {
    matches!(
        types.get(types.peel_access_marker(ty.semantic_id()).1),
        Type::SizedNumeric(Primitive::Int, w)
            if w.is_wide_int() && expect_unsigned.is_none_or(|want| w.is_unsigned_int() == want)
    )
}

fn find_fn<'a>(validated: &'a ValidatedMir<'_>, interner: &Interner, name: &str) -> &'a MirFunction {
    validated
        .program()
        .functions
        .iter()
        .find(|f| f.name.is_some_and(|n| interner.resolve(n) == name))
        .unwrap_or_else(|| panic!("missing function {name}"))
}

fn assert_wide_lockstep_function(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    name: &str,
    expected_past_op: MirBinOp,
    expect_unsigned: bool,
    expect_mismatch_guard: bool,
) {
    let types = validated.validation().types.as_table();
    let function = find_fn(validated, interner, name);
    let is_wide = |ty: MirType| is_wide_int_ty(types, ty, Some(expect_unsigned));

    let has_wide_stride_local = function.locals.iter().any(|l| is_wide(l.ty));
    assert!(has_wide_stride_local, "{name}: stride local must stay wide");

    let has_wide_extent_key = function.blocks.iter().any(|block| {
        let has_div = block.statements.iter().any(|s| {
            matches!(
                &s.kind,
                MirStatementKind::Assign {
                    value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Div, .. }, ty, .. },
                    ..
                } if is_wide(*ty)
            )
        });
        let has_mod = block.statements.iter().any(|s| {
            matches!(
                &s.kind,
                MirStatementKind::Assign {
                    value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Mod, .. }, ty, .. },
                    ..
                } if is_wide(*ty)
            )
        });
        has_div && has_mod
    });
    assert!(
        has_wide_extent_key,
        "{name}: extent key must compute Div and Mod in wide carrier"
    );

    let has_wide_advance = function.blocks.iter().any(|block| {
        let MirTerminatorKind::Branch { condition: MirOperand::Temp(cond), then_block, else_block } =
            block.terminator.kind
        else {
            return false;
        };
        let Some(remaining_temp) = block.statements.iter().find_map(|s| match &s.kind {
            MirStatementKind::Assign {
                place: MirPlace { base: MirPlaceBase::Temp(temp), projections },
                value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Sub, .. }, ty, .. },
            } if projections.is_empty() && is_wide(*ty) => Some(*temp),
            _ => None,
        }) else {
            return false;
        };
        let compares_step = block.statements.iter().any(|s| {
            matches!(
                &s.kind,
                MirStatementKind::Assign {
                    place: MirPlace { base: MirPlaceBase::Temp(temp), projections },
                    value: MirValue {
                        kind: MirValueKind::Binary { op, rhs: MirOperand::Temp(rhs), .. },
                        ..
                    },
                } if projections.is_empty() && temp == &cond && *op == expected_past_op && *rhs == remaining_temp
            )
        });
        if !compares_step {
            return false;
        }
        let find = |id| function.blocks.iter().find(|b| b.id == id);
        let advance_counter = find(else_block).and_then(|advance| {
            let adds_wide = advance.statements.iter().any(|s| {
                matches!(
                    &s.kind,
                    MirStatementKind::Assign {
                        value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Add, .. }, ty, .. },
                        ..
                    } if is_wide(*ty)
                )
            });
            if !adds_wide {
                return None;
            }
            if expect_unsigned {
                let MirTerminatorKind::Branch { then_block: pos_bb, else_block: neg_bb, .. } = advance.terminator.kind
                else {
                    return None;
                };
                let pos_converts = find(pos_bb).is_some_and(|b| {
                    b.statements.iter().any(|s| {
                        matches!(
                            &s.kind,
                            MirStatementKind::RuntimeCall { call, .. }
                                if matches!(call.intrinsic, MirIntrinsic::Convert(_))
                        )
                    })
                });
                let neg_converts = find(neg_bb).is_some_and(|b| {
                    b.statements.iter().any(|s| {
                        matches!(
                            &s.kind,
                            MirStatementKind::RuntimeCall { call, .. }
                                if matches!(call.intrinsic, MirIntrinsic::Convert(_))
                        )
                    })
                });
                if !(pos_converts && neg_converts) {
                    return None;
                }
                find(pos_bb).and_then(|b| {
                    b.statements.iter().rev().find_map(|s| match &s.kind {
                        MirStatementKind::Assign {
                            place: MirPlace { base: MirPlaceBase::Local(local), projections },
                            ..
                        } if projections.is_empty() => Some(*local),
                        _ => None,
                    })
                })
            } else {
                let converts = advance.statements.iter().any(|s| {
                    matches!(
                        &s.kind,
                        MirStatementKind::RuntimeCall { call, .. }
                            if matches!(call.intrinsic, MirIntrinsic::Convert(_))
                    )
                });
                if !converts {
                    return None;
                }
                advance.statements.iter().rev().find_map(|s| match &s.kind {
                    MirStatementKind::Assign {
                        place: MirPlace { base: MirPlaceBase::Local(local), projections },
                        ..
                    } if projections.is_empty() => Some(*local),
                    _ => None,
                })
            }
        });
        let Some(counter_local) = advance_counter else {
            return false;
        };
        let exit_skips_counter_update = find(then_block).is_some_and(|exit| {
            !exit.statements.iter().any(|s| {
                matches!(
                    &s.kind,
                    MirStatementKind::Assign {
                        place: MirPlace { base: MirPlaceBase::Local(local), projections },
                        ..
                    } if projections.is_empty() && *local == counter_local
                )
            })
        });
        exit_skips_counter_update
    });
    assert!(
        has_wide_advance,
        "{name}: ascending wide stride must guard advance with {expected_past_op:?} before narrowing"
    );

    if expect_mismatch_guard {
        let has_mismatch_panic = function.blocks.iter().any(|b| {
            b.statements.iter().any(|s| {
                matches!(
                    &s.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if matches!(call.intrinsic, MirIntrinsic::Panic)
                            && call.args.iter().any(|arg| matches!(
                                arg,
                                MirOperand::Constant(MirConstant::String(sym))
                                    if interner.resolve(*sym).contains("equal length")
                            ))
                )
            })
        });
        assert!(has_mismatch_panic, "{name}: must guard mismatch with equal-length panic");
    }

    let has_pos_step_trap = function.blocks.iter().any(|b| {
        b.statements.iter().any(|s| {
            matches!(
                &s.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::Panic)
                        && call.args.iter().any(|arg| matches!(
                            arg,
                            MirOperand::Constant(MirConstant::String(sym))
                                if interner.resolve(*sym).contains("positive")
                        ))
            )
        })
    });
    assert!(has_pos_step_trap, "{name}: must validate positive wide stride before narrowing");
}

#[test]
fn dynamic_lockstep_preserves_wide_ascending_strides() {
    let source = r#"
fn eval_start(mut list<signed> counts) → signed {
    counts[0] ← counts[0] + 1
    return 0
}
fn eval_end(mut list<signed> counts, signed v) → signed {
    counts[1] ← counts[1] + 1
    return v
}
fn eval_step(mut list<signed> counts, signed[128] s) → signed[128] {
    counts[2] ← counts[2] + 1
    return s
}
fn walk_issue_3982(signed n, signed[128] stride) → signed {
    mut signed visits ← 0
    for range 0 … n step stride with exclusive 1 let i with j { visits ↑ }
    return visits
}
fn walk_wide_second(signed n, signed[128] stride) → signed {
    mut signed visits ← 0
    for exclusive 1 with 0 … n step stride let j with i { visits ↑ }
    return visits
}
fn walk_exclusive_over_max(signed start, signed end, signed[128] stride) → signed {
    mut signed visits ← 0
    for range start ‥ end step stride with exclusive 1 let i with j { visits ↑ }
    return visits
}
fn walk_inclusive_over_max_first(signed start, signed end, signed[128] stride) → signed {
    mut signed visits ← 0
    for range start … end step stride with exclusive 2 let i with j { visits ↑ }
    return visits
}
fn walk_inclusive_over_max_second(signed start, signed end, signed[128] stride) → signed {
    mut signed visits ← 0
    for exclusive 2 with start … end step stride let j with i { visits ↑ }
    return visits
}
fn walk_unsigned_wide(signed start, signed end, u128 stride) → signed {
    mut signed visits ← 0
    for range start … end step stride with exclusive 2 let i with j { visits ↑ }
    return visits
}
fn walk_mixed_list_wide(signed end, signed[128] stride) → signed {
    let list<signed> xs ← [10, 20]
    mut signed visits ← 0
    for from xs with 0 … end step stride let x with i { visits ↑ }
    return visits
}
fn walk_with_descending_first(signed start, signed end, signed[128] stride) → signed {
    mut signed visits ← 0
    for reverse 0 ‥ 2 with start … end step stride let j with i { visits ↑ }
    return visits
}
fn walk_with_descending_second(signed start, signed end, signed[128] stride) → signed {
    mut signed visits ← 0
    for range start … end step stride with reverse 0 ‥ 2 let i with j { visits ↑ }
    return visits
}
fn walk_single_eval(signed n, signed[128] stride) → signed {
    mut list<signed> counts ← [0, 0, 0]
    mut signed visits ← 0
    for range eval_start(mut counts) … eval_end(mut counts, n) step eval_step(mut counts, stride) with exclusive 1 let i with j {
        visits ↑
    }
    return visits + counts[0] + counts[1] + counts[2]
}
fn walk_small_constant_distance(signed[128] stride) → signed {
    mut signed visits ← 0
    for range 0 … 10 step stride with exclusive 1 let i with j { visits ↑ }
    return visits
}
fn body_marker() → signed { return 0 }
fn walk_mismatch_before_body(signed start, signed end, signed[128] stride) → signed {
    mut signed hit ← 0
    for range start … end step stride with exclusive 1 let i with j {
        hit ← body_marker()
    }
    return hit
}
fn main_anchor() → signed {
    let signed min ← -9223372036854775807 - 1
    let signed max ← 9223372036854775807
    let signed[128] s_max ← max
    let signed[128] two_63 ← s_max + 1
    let signed[128] two_64_minus_1 ← two_63 + s_max
    let signed[128] two_64 ← two_64_minus_1 + 1
    let u128 u_max ← max
    let u128 u_two_64_minus_1 ← u_max + u_max + 1
    return walk_issue_3982(max, two_63)
        + walk_wide_second(max, two_63)
        + walk_exclusive_over_max(min, max, two_64)
        + walk_inclusive_over_max_first(min, max, two_64_minus_1)
        + walk_inclusive_over_max_second(min, max, two_64_minus_1)
        + walk_unsigned_wide(min, max, u_two_64_minus_1)
        + walk_mixed_list_wide(max, s_max)
        + walk_with_descending_first(min, max, two_64_minus_1)
        + walk_with_descending_second(min, max, two_64_minus_1)
        + walk_single_eval(max, two_63)
        + walk_small_constant_distance(two_63)
        + walk_mismatch_before_body(min, max, two_64_minus_1)
}
"#;
    with_lowered_case_mode_and_interner(source, "en", false, true, |validated, interner| {
        for (name, op, unsigned) in [
            ("walk_issue_3982", MirBinOp::Gt, false),
            ("walk_wide_second", MirBinOp::Gt, false),
            ("walk_exclusive_over_max", MirBinOp::GtEq, false),
            ("walk_inclusive_over_max_first", MirBinOp::Gt, false),
            ("walk_inclusive_over_max_second", MirBinOp::Gt, false),
            ("walk_unsigned_wide", MirBinOp::Gt, true),
            ("walk_mixed_list_wide", MirBinOp::Gt, false),
            ("walk_with_descending_first", MirBinOp::Gt, false),
            ("walk_with_descending_second", MirBinOp::Gt, false),
            ("walk_single_eval", MirBinOp::Gt, false),
            ("walk_mismatch_before_body", MirBinOp::Gt, false),
        ] {
            assert_wide_lockstep_function(validated, interner, name, op, unsigned, true);
        }

        // Single evaluation: each helper is called exactly once in MIR.
        let single_eval = find_fn(validated, interner, "walk_single_eval");
        for helper in ["eval_start", "eval_end", "eval_step"] {
            let helper_fn = find_fn(validated, interner, helper);
            let calls = single_eval
                .blocks
                .iter()
                .flat_map(|b| &b.statements)
                .filter(|s| match &s.kind {
                    MirStatementKind::Call { callee: MirCallee::Function(fid), .. } => *fid == helper_fn.id,
                    MirStatementKind::Call { callee: MirCallee::Definition { source, .. }, .. } => {
                        helper_fn.source == Some(*source)
                    }
                    _ => false,
                })
                .count();
            assert_eq!(calls, 1, "{helper} must be evaluated exactly once");
        }

        // Mismatch and positive-step panics must never follow the loop body block.
        let mismatch_fn = find_fn(validated, interner, "walk_mismatch_before_body");
        let block_has_panic = |block: &MirBlock, needle: &str| {
            block.statements.iter().any(|s| {
                matches!(
                    &s.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if matches!(call.intrinsic, MirIntrinsic::Panic)
                            && call.args.iter().any(|arg| matches!(
                                arg,
                                MirOperand::Constant(MirConstant::String(sym))
                                    if interner.resolve(*sym).contains(needle)
                            ))
                )
            })
        };
        let marker_fn = find_fn(validated, interner, "body_marker");
        let body_id = mismatch_fn
            .blocks
            .iter()
            .find(|b| {
                b.statements.iter().any(|s| match &s.kind {
                    MirStatementKind::Call { callee: MirCallee::Function(fid), .. } => *fid == marker_fn.id,
                    MirStatementKind::Call { callee: MirCallee::Definition { source, .. }, .. } => {
                        marker_fn.source == Some(*source)
                    }
                    _ => false,
                })
            })
            .expect("body marker block")
            .id;
        let mismatch_id = mismatch_fn
            .blocks
            .iter()
            .find(|b| block_has_panic(b, "equal length"))
            .expect("mismatch panic block")
            .id;
        let pos_id = mismatch_fn
            .blocks
            .iter()
            .find(|b| block_has_panic(b, "positive"))
            .expect("positive step panic block")
            .id;
        let entry = mismatch_fn.blocks[0].id;
        let reachable_without = |from: MirBlockId, blocked: MirBlockId| {
            let mut seen = vec![from];
            let mut stack = vec![from];
            while let Some(id) = stack.pop() {
                if id == blocked {
                    continue;
                }
                let Some(block) = mismatch_fn.blocks.iter().find(|b| b.id == id) else {
                    continue;
                };
                for succ in match block.terminator.kind {
                    MirTerminatorKind::Goto(t) => vec![t],
                    MirTerminatorKind::Branch { then_block, else_block, .. } => vec![then_block, else_block],
                    _ => Vec::new(),
                } {
                    if !seen.contains(&succ) {
                        seen.push(succ);
                        stack.push(succ);
                    }
                }
            }
            seen
        };
        let pre_body = reachable_without(entry, body_id);
        assert!(pre_body.contains(&pos_id), "positive-step check must be reachable before body");
        assert!(pre_body.contains(&mismatch_id), "mismatch check must be reachable before body");
        let after_body = reachable_without(body_id, MirBlockId(u32::MAX));
        assert!(!after_body.contains(&pos_id), "positive-step check must not follow body");
        assert!(!after_body.contains(&mismatch_id), "mismatch check must not follow body");

        // Constant small-distance walk still clamps/narrows without emitting wide advance.
        let types = validated.validation().types.as_table();
        let small = find_fn(validated, interner, "walk_small_constant_distance");
        let has_wide_advance_sub = small.blocks.iter().any(|b| {
            b.statements.iter().any(|s| {
                matches!(
                    &s.kind,
                    MirStatementKind::Assign {
                        value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Div, .. }, ty, .. },
                        ..
                    } if is_wide_int_ty(types, *ty, None)
                )
            })
        });
        assert!(
            !has_wide_advance_sub,
            "constant distance < carrier_max should still narrow via lower_wide_range_step_narrow"
        );
    });
}

#[test]
fn widened_extrema_corpus_cases_lower_on_device() {
    for path in [
        "../../corpus/behavior/kernel-extremum/widened-operands/main.fab",
        "../../corpus/behavior/kernel-extremum/widened-maximum-traps/main.fab",
    ] {
        let source = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path))
            .expect("corpus case exists");
        let program = source.split_once("+++ faber\n").expect("Faber section").1;
        with_lowered_case_mode_and_interner(program, "en", true, false, |validated, interner| {
            use radix_kir::printer::Printer;
            for function in validated
                .program()
                .functions
                .iter()
                .filter(|f| f.shader_stage.is_some())
            {
                let signature =
                    radix_mir::abi::MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
                        function,
                        validated.validation(),
                        interner,
                    )
                    .expect("kernel ABI");
                let lane = radix_kir_lower::lane::LaneKernel {
                    name: "extrema",
                    function,
                    signature: &signature,
                    context: validated.validation(),
                    domain: Some(0),
                    rank: 1,
                    nested_workgroup: None,
                    functions: &validated.program().functions,
                    recoverable: &[],
                    checked_slots: &[],
                };
                let target = radix_kir::Target::metal();
                let kir = radix_kir_lower::lane::lower_lane_kernel(
                    &lane,
                    &target,
                    radix_kir::KernelTier::Default,
                    radix_kir::Determinism::Bounded,
                )
                .expect("Metal KIR");
                radix_kir::validate(&kir, &target).expect("valid Metal KIR");
                let printed = faber_emit_metal::kir::MetalPrinter
                    .print(&kir, &target)
                    .expect("Metal emission");
                assert!(!printed.artifact.text().expect("Metal source").is_empty());
            }
        });
    }
}
