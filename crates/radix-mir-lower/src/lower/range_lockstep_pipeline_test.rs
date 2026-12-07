//! End-to-end MIR lowering of aligned range lockstep walks from Faber source.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;
use std::panic::{AssertUnwindSafe, catch_unwind};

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
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed source");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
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
    inspect(&lowered.validated, &lowered.interner)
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
fn adjacent_pair_windows_lower_through_validation() {
    let source =
        include_str!("../../../../corpus/behavior/lockstep/adjacent-pair-windows-admit-one-immutable-list/main.fab");
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("behavior case has a Faber source section");
    lower_case(body, "la");
}

#[test]
fn range_lockstep_walks_lower_through_the_pipeline() {
    let source = include_str!("../../../../corpus/behavior/lockstep/range-heads-walk-one-shared-index/main.fab");
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("behavior case has a Faber source section");
    lower_case(body, "en");
}

#[test]
fn aligned_versus_product_corpus_lowers_through_the_pipeline() {
    let source = include_str!("../../../../corpus/reference/concept/range-head-sugar-en/aligned-versus-product.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case(body, "en", |validated| {
        let dump = dump_program(validated.program());
        // Both aligned binders are derived from the same index before the
        // product's outer and inner cursor loops are entered.
        assert!(dump.contains("%1 = _0 * const int 1"), "{dump}");
        assert!(dump.contains("%3 = _0 * const int 1"), "{dump}");
        assert!(dump.contains("%4 = const int 3 - %3"), "{dump}");
        assert!(dump.contains("%10 = _3 < _4"), "{dump}");
        assert!(dump.contains("%17 = _6 < _7"), "{dump}");
        assert!(dump.contains("%16 = _6 > _7"), "{dump}");
    });
}

#[test]
fn dynamic_aligned_versus_product_corpus_lowers_through_the_pipeline() {
    let source =
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/dynamic-aligned-versus-product.fab");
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
fn range_head_sugar_english_lowers_through_the_pipeline() {
    let source = include_str!("../../../../corpus/reference/concept/range-head-sugar-en/range-head-sugar-en.fab");
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("Faber source section");
    lower_case(body, "en");
}

#[test]
fn range_head_sugar_latin_lowers_through_the_pipeline() {
    let source = include_str!("../../../../corpus/reference/concept/range-head-sugar-la/range-head-sugar-la.fab");
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("Faber source section");
    lower_case(body, "la");
}

/// The same Latin reference case, run through the shared MIR interpreter, prints
/// exactly the stdout its corpus oracle declares: the `ante`/`usque` heads, `per`
/// steps, `cum` lockstep and explicit `ab` walks keep their asserted values.
#[test]
fn range_head_sugar_latin_reference_case_prints_its_declared_stdout() {
    let source = include_str!("../../../../corpus/reference/concept/range-head-sugar-la/range-head-sugar-la.fab");
    let (body, oracle) = source
        .split_once("+++ faber\n")
        .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
        .expect("case declares its Faber source and stdout");
    let printed = with_lowered_case(body, "la", |validated| {
        let mut host = radix_mir_interpreter::BufferHost::default();
        radix_mir_interpreter::run_entry(validated, &mut host)
            .unwrap_or_else(|errors| panic!("the Latin range-head-sugar case failed: {errors:?}"));
        host.stdout_lines
    });
    assert_eq!(format!("{}\n", printed.join("\n")), oracle);
}

/// The English dynamic-lockstep reference case runs through the shared MIR
/// interpreter and prints exactly the stdout its corpus oracle declares: each
/// head calls its bound functions once per axis in source order, even on empty
/// walks, with equal-length dynamic heads.
#[test]
fn effectful_loop_bounds_prints_its_declared_stdout() {
    let source = include_str!("../../../../corpus/reference/concept/range-head-sugar-en/effectful-loop-bounds.fab");
    let (body, oracle) = source
        .split_once("+++ faber\n")
        .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
        .expect("case declares its Faber source and stdout");
    let printed = with_lowered_case(body, "en", |validated| {
        let mut host = radix_mir_interpreter::BufferHost::default();
        radix_mir_interpreter::run_entry(validated, &mut host)
            .unwrap_or_else(|errors| panic!("the effectful-loop-bounds case failed: {errors:?}"));
        host.stdout_lines
    });
    assert_eq!(format!("{}\n", printed.join("\n")), oracle);
}

/// Unequal dynamic aligned lengths trap at entry: every head's bound and step
/// expressions print once in source order, then the walk aborts with the
/// equal-length message before any body member runs. The case's corpus oracle
/// pins the stdout; exit 70 is the after-merge clif-jit receipt.
#[test]
fn dynamic_aligned_length_mismatch_traps_after_entry_effects() {
    let source =
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/invalid-dynamic-aligned-length.fab");
    let (body, oracle) = source
        .split_once("+++ faber\n")
        .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
        .expect("case declares its Faber source and stdout");
    let mut host = radix_mir_interpreter::BufferHost::default();
    let outcome = with_lowered_case(body, "en", |validated| {
        catch_unwind(AssertUnwindSafe(|| radix_mir_interpreter::run_entry(validated, &mut host)))
    });
    assert!(outcome.is_err(), "unequal dynamic aligned lengths must abort the walk");
    assert_eq!(format!("{}\n", host.stdout_lines.join("\n")), oracle);
    assert_eq!(host.last_abort.as_deref(), Some("iteration sources must have equal length"));
}

/// The invalid-step reduction concept case evaluates its entry expressions in
/// source order (`bound`, then `step`) and aborts with the range-step trap
/// before any reduction body member runs: the body's division would trap on
/// its zero denominator first if the empty walk ever reached it.
#[test]
fn invalid_body_reduction_step_traps_before_any_body_member() {
    let source =
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/invalid-body-reduction-step.fab");
    let (body, oracle) = source
        .split_once("+++ faber\n")
        .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
        .expect("case declares its Faber source and stdout");
    let mut host = radix_mir_interpreter::BufferHost::default();
    let outcome = with_lowered_case(body, "en", |validated| {
        catch_unwind(AssertUnwindSafe(|| radix_mir_interpreter::run_entry(validated, &mut host)))
    });
    assert!(
        outcome.is_err(),
        "an invalid reduction step must trap before any body member, not return"
    );
    assert_eq!(format!("{}\n", host.stdout_lines.join("\n")), oracle);
    assert_eq!(host.last_abort.as_deref(), Some(radix_runtime_contract::trap::text::RANGE_STEP));
}

#[test]
fn empty_product_reduction_step_case_lowers_through_pipeline() {
    let source = include_str!(
        "../../../../corpus/reference/concept/range-head-sugar-en/invalid-empty-product-reduction-step.fab"
    );
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
        .expect("case declares its Faber source and stdout")
        .0;
    lower_case(body, "en");
}

#[test]
fn latin_lockstep_implied_boundaries_lower_through_the_pipeline() {
    let source =
        include_str!("../../../../corpus/reference/concept/range-head-sugar-la/lockstep-implied-boundaries.fab");
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("Faber source section");
    lower_case(body, "la");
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
        "main { for range 10 … 0 step 5 with 0 … 10 step 5 let i with j { print i, j } }",
        "en",
    );
}

#[test]
fn range_head_sugar_lockstep_control_flow_reaches_clif_capability() {
    let source = include_str!("../../../../corpus/reference/concept/range-head-sugar-en/mir-implied-lockstep.fab");
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("Faber source section");
    lower_case(body, "en");
}

#[test]
fn range_lockstep_uses_guarded_cursors_for_overflowing_indexed_offsets() {
    for head in [
        "range -9223372036854775807 … 9223372036854775807 step 9223372036854775807 with -9223372036854775807 … 9223372036854775807 step 9223372036854775807",
        "range 9223372036854775807 … -9223372036854775807 step 9223372036854775807 with 9223372036854775807 … -9223372036854775807 step 9223372036854775807",
        "range -10 … 10 step 10 with -9223372036854775807 … 9223372036854775807 step 9223372036854775807",
    ] {
        let source = format!("main {{ for {head} let a with b {{ print a, b }} }}");
        lower_case(&source, "en");
    }
    lower_case(
        "main { for range -10 … 10 step 10 with 10 … -10 step 10 let a with b { print a, b } }",
        "en",
    );
    lower_case(
        "main { for range -9223372036854775807 … 0 step 9223372036854775807 with 0 … 9223372036854775807 step 9223372036854775807 let a with b { print a, b } }",
        "en",
    );
    with_lowered_case_allow_empty(
        "main { for exclusive -1 step 9223372036854775807 with inclusive -1 step 9223372036854775807 let a with b { print a, b } }",
        "en",
        |validated| {
            assert!(
                validated
                    .program()
                    .functions
                    .iter()
                    .all(|function| function.blocks.len() == 1),
                "empty ranges need no walk"
            )
        },
    );
}

#[test]
fn dynamic_lockstep_ranges_lower_through_the_pipeline() {
    let source = include_str!("../../../../corpus/reference/concept/range-head-sugar-en/effectful-loop-bounds.fab");
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .unwrap();
    lower_case(body, "en");
    let source =
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/invalid-empty-lockstep-step.fab");
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .unwrap();
    lower_case(body, "en");
    for source in [
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/mir-implied-lockstep.fab"),
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/invalid-dynamic-lockstep-step.fab"),
    ] {
        let body = source
            .split_once("+++ faber\n")
            .and_then(|(_, body)| body.split_once("\n+++ "))
            .map(|(body, _)| body)
            .unwrap();
        lower_case(body, "en");
    }
}

#[test]
fn lockstep_entry_scope_cases_lower_through_the_pipeline() {
    for (source, locale) in [
        (
            include_str!("../../../../corpus/reference/concept/range-head-sugar-en/lockstep-entry-scope.fab"),
            "en",
        ),
        (
            include_str!("../../../../corpus/reference/concept/range-head-sugar-la/lockstep-entry-scope.fab"),
            "la",
        ),
    ] {
        let body = source
            .split_once("+++ faber\n")
            .and_then(|(_, body)| body.split_once("\n+++ "))
            .map(|(body, _)| body)
            .unwrap();
        lower_case(body, locale);
    }
}

/// A later dynamic step is checked even when an earlier implied range is empty:
/// the lowered case evaluates `bound`/`step` in source order, prints exactly the
/// oracle's four lines, and aborts with the range-step trap before the body's
/// `print "unreachable"` runs.
#[test]
fn later_dynamic_step_after_empty_range_lowers_with_a_trap() {
    for (source, locale) in [
        (
            include_str!("../../../../corpus/reference/concept/range-head-sugar-en/invalid-later-dynamic-step.fab"),
            "en",
        ),
        (
            include_str!("../../../../corpus/reference/concept/range-head-sugar-la/invalid-later-dynamic-step.fab"),
            "la",
        ),
    ] {
        let (body, oracle) = source
            .split_once("+++ faber\n")
            .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
            .expect("case declares its Faber source and stdout");
        let mut host = radix_mir_interpreter::BufferHost::default();
        let outcome = with_lowered_case(body, locale, |validated| {
            catch_unwind(AssertUnwindSafe(|| radix_mir_interpreter::run_entry(validated, &mut host)))
        });
        assert!(
            outcome.is_err(),
            "the later dynamic step must trap before the body runs ({locale})"
        );
        assert_eq!(format!("{}\n", host.stdout_lines.join("\n")), oracle, "{locale}");
        assert_eq!(
            host.last_abort.as_deref(),
            Some(radix_runtime_contract::trap::text::RANGE_STEP),
            "{locale}"
        );
    }
}

#[test]
fn invalid_lockstep_stride_does_not_suppress_dynamic_axis_in_pipeline() {
    for source in [
        "main { let int n ← 3
 for exclusive 0 step -2 with exclusive n let a with b { print a, b } }",
        "main { let int n ← 3
 for exclusive 0 step -2 with exclusive 3 step n let a with b { print a, b } }",
    ] {
        with_lowered_case_allow_empty(source, "en", |validated| {
            let mut host = radix_mir_interpreter::BufferHost::default();
            let outcome = catch_unwind(AssertUnwindSafe(|| radix_mir_interpreter::run_entry(validated, &mut host)));
            assert!(outcome.is_err(), "invalid stride must trap");
            assert_eq!(host.last_abort.as_deref(), Some(radix_runtime_contract::trap::text::RANGE_STEP));
        });
    }
}

#[test]
fn decimal_comparison_integer_literal_uses_scaled_carrier() {
    let source = r"
incipit {
    varia d64 a ← 1.0
    varia numerus n ← 1
    nota a ≅ 1
    nota 1 ≅ a
    nota a ≅ n
    si a ≅ 1.0 { nota a }
}
";
    with_lowered_case(source, "la", |mir| {
        let dump = dump_program(mir.program());
        assert_eq!(dump.matches("const int 100000000").count(), 4, "{dump}");
        assert!(dump.contains("_0 == _1"), "{dump}");
    });
}

/// dec1 (ruling 22): a `d64` compares on its true value against a written constant of
/// either numeric family and against a float/integer variable. The written constant joins
/// the decimal at its scale-8 carrier; integer and decimal literals share that carrier.
///
/// The run-this-program oracle lives in the behavior case's `+++ text stdout` section; this
/// test shares its source and pins the MIR carriers and conversions that make it exact.
#[test]
fn decimal_comparison_keeps_exact_value_for_float_and_integer_peers() {
    let case = include_str!("../../../../corpus/behavior/decimal-comparison/exact-numeric-peers/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("behavior case has a Faber source section");
    let dump = with_lowered_case(source, "la", |validated| dump_program(validated.program()));
    // The written 4.2 beside `d64` is already the scale-8 carrier 420000000: the variable's
    // store and both comparisons (the `≅ 4.2` and the `si`) read that one exact value.
    assert_eq!(dump.matches("const int 420000000").count(), 3, "{dump}");
    // Integer literals are lowered directly as scale-8 decimal carriers.
    assert_eq!(dump.matches("runtime convert runtime").count(), 0, "{dump}");
    // Variable peers keep the exact cross-carrier comparison instead of a scaled join.
    assert!(dump.contains("== _1"), "float variable compared directly: {dump}");
    assert!(dump.contains("< _1"), "float variable ordered directly: {dump}");
    assert!(dump.contains("== _2"), "integer variable compared directly: {dump}");
}

/// The behavior case's declared stdout oracle is a runtime receipt as well: the shared
/// source runs on the MIR interpreter and must match the eleven `+++ text stdout` lines
/// byte for byte, so an oracle edit cannot silently retarget the row. Corpus CI runs the
/// behavior suite on clif-jit only; this Rust receipt is what exercises the interpreter
/// route for the case.
#[test]
fn decimal_comparison_behavior_case_prints_its_declared_stdout() {
    let case = include_str!("../../../../corpus/behavior/decimal-comparison/exact-numeric-peers/main.fab");
    let (body, oracle) = case
        .split_once("+++ faber\n")
        .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
        .expect("decimal comparison case declares its Faber source and stdout");
    let printed = with_lowered_case(body, "la", |validated| {
        let mut host = radix_mir_interpreter::BufferHost::default();
        radix_mir_interpreter::run_entry(validated, &mut host)
            .unwrap_or_else(|errors| panic!("decimal comparison case failed: {errors:?}"));
        host.stdout_lines
    });
    assert_eq!(format!("{}\n", printed.join("\n")), oracle);
}

#[test]
fn decimal_arithmetic_reference_lowering() {
    let case = include_str!("../../../../corpus/reference/operator-group/d64-arithmetic/arithmetic.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout\n")
        .unwrap()
        .0;
    with_lowered_case(source, "en", |mir| {
        let dump = dump_program(mir.program());
        assert!(dump.contains("_7 = const int 500000000"), "{dump}");
        assert!(dump.contains("_0 + const int 100000000"), "{dump}");
        assert!(dump.contains("_0 * const int 200000000"), "{dump}");
        assert!(dump.contains("const int 420000000"), "{dump}");
    });
}

#[test]
fn decimal_integer_literals_keep_sign_and_plain_integer_peers() {
    let source = r"
main {
    let d64 a ← -5
    let int n ← 5
    print a ≅ -5
    print a ≅ n
    print a + 0
    if true { print a }
}
";
    with_lowered_case(source, "en", |mir| {
        let dump = dump_program(mir.program());
        assert_eq!(dump.matches("const int -500000000").count(), 2, "{dump}");
        assert!(dump.contains("_1 = const int 5"), "{dump}");
        assert!(dump.contains("_0 == _1"), "{dump}");
        assert!(dump.contains("_0 + const int 0"), "{dump}");
    });
}

/// Real–complex arithmetic corpus case executes through the shared MIR interpreter and
/// matches its declared stdout oracle byte for byte, while also clearing CLIF capability.
/// Any divergence from the oracle is a lowering or interpreter defect to fix in that
/// phase — never edit `+++ text stdout` to silence a mismatch.
#[test]
fn real_complex_arithmetic_prints_its_declared_stdout() {
    let source = include_str!("../../../../corpus/behavior/complex/real-complex-arithmetic/main.fab");
    let (body, oracle) = source
        .split_once("+++ faber\n")
        .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
        .expect("real-complex arithmetic case declares its Faber source and stdout");
    let printed = with_lowered_case_allow_empty(body, "en", |validated| {
        let mut host = radix_mir_interpreter::BufferHost::default();
        radix_mir_interpreter::run_entry(validated, &mut host)
            .unwrap_or_else(|errors| panic!("real-complex arithmetic case failed: {errors:?}"));
        host.stdout_lines
    });
    assert_eq!(format!("{}\n", printed.join("\n")), oracle);
}

/// Mixed-width real–complex arithmetic corpus case is refused semantically with E1119
/// (`ComplexOperandMismatch`) on every reported error.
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
/// floats, and shaped integer literals lowers CLIF-capable and executes on the interpreter.
#[test]
fn real_complex_mut_params_and_const_literals_print_expected_stdout() {
    let source = r"
fn add_mut(mut f32 x, mut cf32 z) → cf32 {
    x ← x + 1.0
    z ← z - 1.0
    return x + z
}

const f32 K = 2.0

main {
    let cf32 a ← cf32 { re ← 4.0, im ← 4.0 }
    let cf64 b ← cf64 { re ← 4.0, im ← 4.0 }
    let _ inferred32 ← 2.0 * a
    let _ inferred64 ← 2.0 * b
    print inferred32
    print inferred64
    print 2 + a
    print a * 2
    print 2 + b
    print b * 2
    print -2.0 + a
    print -2 + a
    print K + a
    mut f32 m ← 3.0
    mut cf32 w ← cf32 { re ← 4.0, im ← 4.0 }
    print add_mut(mut m, mut w)
}
";
    let printed = with_lowered_case_allow_empty(source, "en", |validated| {
        let mut host = radix_mir_interpreter::BufferHost::default();
        radix_mir_interpreter::run_entry(validated, &mut host)
            .unwrap_or_else(|errors| panic!("real-complex mut/literal case failed: {errors:?}"));
        host.stdout_lines
    });
    assert_eq!(
        printed,
        [
            "8.0 + 8.0i",
            "8.0 + 8.0i",
            "6.0 + 4.0i",
            "8.0 + 8.0i",
            "6.0 + 4.0i",
            "8.0 + 8.0i",
            "2.0 + 4.0i",
            "2.0 + 4.0i",
            "6.0 + 4.0i",
            "7.0 + 4.0i",
        ]
    );
}

#[test]
fn scalar_complex_norm_prints_its_declared_stdout() {
    let source = include_str!("../../../../corpus/behavior/complex/scalar-norm/main.fab");
    let (body, oracle) = source
        .split_once("+++ faber\n")
        .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
        .expect("scalar-norm case declares its Faber source and stdout");
    let printed = with_lowered_case_allow_empty(body, "en", |validated| {
        let abs_calls = validated
            .program()
            .functions
            .iter()
            .flat_map(|f| f.blocks.iter())
            .flat_map(|b| b.statements.iter())
            .filter(|stmt| {
                matches!(
                    &stmt.kind,
                    radix_mir::MirStatementKind::RuntimeCall { call, .. }
                        if matches!(
                            call.intrinsic,
                            radix_mir::MirIntrinsic::Complex(radix_types::MirComplexOp::Abs)
                        )
                )
            })
            .count();
        assert!(
            abs_calls >= 12,
            "expected .norm() and .abs() calls to lower to MirComplexOp::Abs, got {abs_calls}"
        );
        let mut host = radix_mir_interpreter::BufferHost::default();
        radix_mir_interpreter::run_entry(validated, &mut host)
            .unwrap_or_else(|errors| panic!("scalar-norm case failed: {errors:?}"));
        host.stdout_lines
    });
    // `with_lowered_case_allow_empty` passes `DisplayTokens::latin()` to MIR lowering.
    let expected_latin_bools = oracle.replace("true", "verum");
    assert_eq!(format!("{}\n", printed.join("\n")), expected_latin_bools);

    let la_printed = with_lowered_case_allow_empty(
        "incipit {\n    sit cf32 z ← cf32 { re ← 3.0, im ← 4.0 }\n    sit f32 n ← z.norm()\n    nota n ≡ z.abs()\n    nota n\n}\n",
        "la",
        |validated| {
            let mut host = radix_mir_interpreter::BufferHost::default();
            radix_mir_interpreter::run_entry(validated, &mut host)
                .unwrap_or_else(|errors| panic!("latin scalar-norm failed: {errors:?}"));
            host.stdout_lines
        },
    );
    assert_eq!(la_printed, ["verum", "5.0"]);
}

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
fn implied_range_reductions_and_explicit_descending_lower_through_pipeline() {
    let source = include_str!("../../../../corpus/reference/concept/range-head-sugar-en/mir-implied-ranges.fab");
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ text stdout\n"))
        .expect("case declares source and stdout")
        .0;
    with_lowered_case(body, "en", |validated| {
        let dump = dump_program(validated.program());
        // Entry validates the authored step before the ascending admission test.
        assert!(dump.contains("%2 = _2 > const int 0: ty#3\n    branch %2 bb3 bb4"), "{dump}");
        assert!(dump.contains("bb4:\n    runtime panic"), "{dump}");
        assert!(dump.contains("%4 = _0 < _1: ty#3\n    branch %4 bb5 bb7"), "{dump}");
        // The inclusive product folds only on admission and starts at identity 1.
        assert!(dump.contains("%44 = const int 1: ty#35"), "{dump}");
        assert!(dump.contains("%49 = _29 <= _30: ty#3\n    branch %49 bb51 bb53"), "{dump}");
        assert!(dump.contains("%44 = %44 * %50"), "{dump}");
        // The authored two-bound walk retains its descending comparison.
        assert!(dump.contains("%145 = _62 >= _63: ty#3\n    branch %145 bb137 bb139"), "{dump}");
    });
}

#[test]
fn joined_range_reduction_corpus_lowers_through_the_pipeline() {
    for case in [
        include_str!("../../../../corpus/behavior/reduction/range-lockstep-folds/main.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-empty-invalid-step/main.fab"),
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
            .and_then(|(_, body)| body.split_once("\n+++ "))
            .map(|(body, _)| body)
            .expect("behavior case has a Faber source section");
        lower_case(body, "en");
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
fn early_exit_range_cases_lower_through_the_pipeline() {
    for source in [
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/effectful-product-worker.fab"),
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/single-range-early-exits.fab"),
    ] {
        let body = source
            .split_once("+++ faber\n")
            .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
            .expect("case declares source and stdout")
            .0;
        lower_case(body, "en");
    }
}

/// A range body that always breaks or returns leaves the increment block without
/// an incoming edge: the walk must not emit that unreachable back edge, and the
/// early exits must keep their authored targets (return out of the loop, break
/// out of the walk, continue to the next iteration).
#[test]
fn early_exit_range_cases_print_their_declared_stdout() {
    for source in [
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/effectful-product-worker.fab"),
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/single-range-early-exits.fab"),
    ] {
        let (body, oracle) = source
            .split_once("+++ faber\n")
            .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
            .expect("case declares its Faber source and stdout");
        let printed = with_lowered_case(body, "en", |validated| {
            let mut host = radix_mir_interpreter::BufferHost::default();
            radix_mir_interpreter::run_entry(validated, &mut host)
                .unwrap_or_else(|errors| panic!("the early-exit range case failed: {errors:?}"));
            host.stdout_lines
        });
        assert_eq!(format!("{}\n", printed.join("\n")), oracle);
    }
}

#[test]
fn proven_length_reference_lowers_through_pipeline() {
    let source = include_str!("../../../../corpus/reference/keyword/itera/lockstep-proven-length.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_mode_and_interner(body, "en", false, true, |validated, interner| {
        let object = radix_mir_clif::emit_object(validated, interner).expect("CLIF object emission");
        assert!(!object.bytes.is_empty());
    });
}

#[test]
fn narrow_list_window_with_break_lowers_through_pipeline() {
    let source = include_str!("../../../../corpus/behavior/lockstep/narrow-list-windows/main.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_mode_and_interner(body, "en", false, true, |validated, interner| {
        let object = radix_mir_clif::emit_object(validated, interner).expect("CLIF object emission");
        assert!(!object.bytes.is_empty());
    });
}

#[test]
fn constant_lockstep_entries_preserve_arithmetic_evaluation() {
    for case in [
        include_str!("../../../../corpus/behavior/lockstep/range-static-intermediate-overflow/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-static-intermediate-start-overflow/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-static-intermediate-step-overflow/main.fab"),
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
            assert!(dump.contains("const int 9223372036854775807 + const int 1"), "{dump}");
            assert!(dump.contains(" - const int 9223372036854775807"), "{dump}");
            assert!(
                dump.contains(" = %0: ty#1"),
                "intermediate must be stored before subtraction: {dump}"
            );
        });
    }
}

#[test]
fn range_lockstep_length_regressions_lower_to_clif() {
    for case in [
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/dynamic-empty-lockstep.fab"),
        include_str!("../../../../corpus/behavior/lockstep/explicit-dynamic-equal/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/explicit-dynamic-mismatch/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/explicit-dynamic-step/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/explicit-dynamic-first-step/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/explicit-dynamic-full-width/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/explicit-dynamic-full-width-mismatch/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-length-mismatch-before-break/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-negative-endpoint-equal/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-negative-endpoint-mismatch/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-length-full-width-mismatch/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-step-before-length-mismatch/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-step-third-axis-before-mismatch/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-static-intermediate-overflow/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-static-intermediate-start-overflow/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-static-intermediate-step-overflow/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-static-expression-fits/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/dynamic-range-wide-bound-narrows/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/dynamic-range-wide-bound-mismatch/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/entry-scope-empty-mismatch/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-static-step-before-wide-endpoint/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-static-step-before-wide-start/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-static-wide-start-before-step/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-static-wide-stride-before-step/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-static-wide-endpoint-before-step/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-static-wide-explicit-endpoint/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-length-equal-full-width/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-length-static-full-width-equal/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-length-inclusive-zero-mismatch/main.fab"),
        include_str!("../../../../corpus/behavior/lockstep/range-first-step-before-later-bound/main.fab"),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        with_lowered_case_mode_and_interner(source, "en", false, true, |validated, interner| {
            let object = radix_mir_clif::emit_object(validated, interner).expect("CLIF object emission");
            assert!(!object.bytes.is_empty());
        });
    }
}

#[test]
fn lockstep_entry_scope_examples_lower_to_clif() {
    for (locale, case) in [
        (
            "en",
            include_str!("../../../../corpus/reference/concept/range-head-sugar-en/lockstep-entry-scope.fab"),
        ),
        (
            "la",
            include_str!("../../../../corpus/reference/concept/range-head-sugar-la/lockstep-entry-scope.fab"),
        ),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        with_lowered_case_mode_and_interner(source, locale, false, true, |validated, interner| {
            let object = radix_mir_clif::emit_object(validated, interner).expect("CLIF object emission");
            assert!(!object.bytes.is_empty());
        });
    }
}

#[test]
fn empty_implied_range_mismatch_is_rejected_through_pipeline() {
    for case in [
        include_str!("../../../../corpus/reference/concept/range-head-sugar-en/invalid-lockstep-empty-mismatch.fab"),
        include_str!("../../../../corpus/behavior/reduction/joined-empty-dynamic-step-mismatch/main.fab"),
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

#[test]
fn carried_range_lockstep_reference_cases_lower_through_pipeline() {
    for (case, locale) in [
        (
            include_str!(
                "../../../../corpus/reference/concept/reducta-carry-range-lockstep-en/reducta-carry-range-lockstep-en.fab"
            ),
            "en",
        ),
        (
            include_str!(
                "../../../../corpus/reference/concept/reducta-carry-range-lockstep-la/reducta-carry-range-lockstep-la.fab"
            ),
            "la",
        ),
    ] {
        let body = case
            .split_once("+++ faber\n")
            .expect("Faber source section")
            .1;
        lower_case(body, locale);
    }
}

#[test]
fn nullable_carry_reference_cases_lower_to_clif() {
    for (case, locale) in [
        (
            include_str!(
                "../../../../corpus/reference/concept/reducta-carry-nullable-en/reducta-carry-nullable-en.fab"
            ),
            "en",
        ),
        (
            include_str!(
                "../../../../corpus/reference/concept/reducta-carry-nullable-la/reducta-carry-nullable-la.fab"
            ),
            "la",
        ),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        with_lowered_case_allow_empty(source, locale, |_| ());
    }
}

#[path = "device_i16_pipeline_test.rs"]
mod device_i16_pipeline_test;

#[path = "transitive_vector_pipeline_test.rs"]
mod transitive_vector_pipeline_test;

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
                dump.matches("const int 9223372036854775807 + const int 1")
                    .count(),
                1,
                "{dump}"
            );
            assert!(dump.contains(" - const int 9223372036854775807"), "{dump}");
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
                .find("const int 9223372036854775807 + const int 1")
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
            .find("const int 9223372036854775807 + const int 1")
            .expect(&dump);
        assert!(call < overflow, "{dump}");
        assert_eq!(dump.matches("call def#").count(), 1, "{dump}");
    });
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
    with_lowered_case_allow_empty(source, "en", |validated| {
        let dump = dump_program(validated.program());
        assert_eq!(dump.matches("call def#").count(), 2, "{dump}");
        assert_eq!(dump.matches("runtime panic").count(), 2, "{dump}");
    });
}
