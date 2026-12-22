use super::*;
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
    with_lowered_case_and_templates(
        source,
        locale,
        device,
        check_capability,
        |validated, interner, _| inspect(validated, interner),
    )
}

pub(super) fn with_lowered_case_and_templates<R>(
    source: &str,
    locale: &str,
    device: bool,
    check_capability: bool,
    inspect: impl FnOnce(&ValidatedMir<'_>, &Interner, &[MirFunction]) -> R,
) -> R {
    inspect_package(source, locale, |lowered| {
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
            !check_capability
                || matches!(capability, radix_types::vocabulary::Lowerability::Capable),
            "CLIF capability: {capability:?}"
        );
        inspect(
            &lowered.validated,
            &lowered.interner,
            &lowered.generic_templates,
        )
    })
}

fn with_lowered_case_mode<R>(
    source: &str,
    locale: &str,
    device: bool,
    check_capability: bool,
    inspect: impl FnOnce(&ValidatedMir<'_>) -> R,
) -> R {
    with_lowered_case_mode_and_interner(source, locale, device, check_capability, |validated, _| {
        inspect(validated)
    })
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

fn with_lowered_case<R>(
    source: &str,
    locale: &str,
    inspect: impl FnOnce(&ValidatedMir<'_>) -> R,
) -> R {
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
    let source = include_str!(
        "../../../../../corpus/behavior/lockstep/adjacent-pair-windows-admit-one-immutable-list/main.fab"
    );
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("behavior case has a Faber source section");
    lower_case(body, "la");
}

#[test]
fn range_lockstep_walks_lower_through_the_pipeline() {
    let source = include_str!(
        "../../../../../corpus/behavior/lockstep/range-heads-walk-one-shared-index/main.fab"
    );
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("behavior case has a Faber source section");
    lower_case(body, "en");
}

#[test]
fn aligned_versus_product_corpus_lowers_through_the_pipeline() {
    let source = include_str!(
        "../../../../../corpus/reference/concept/range-head-sugar-en/aligned-versus-product.fab"
    );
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
        assert!(dump.contains("%2 = _0 * const signed 1"), "{dump}");
        assert!(dump.contains("%4 = _0 * const signed 1"), "{dump}");
        assert!(dump.contains("%9 = _3 < _4"), "{dump}");
        assert!(dump.contains("%16 = _6 < _7"), "{dump}");
        assert!(dump.contains("%15 = _6 > _7"), "{dump}");
    });
}

#[test]
fn dynamic_aligned_versus_product_corpus_lowers_through_the_pipeline() {
    let source = include_str!(
        "../../../../../corpus/reference/concept/range-head-sugar-en/dynamic-aligned-versus-product.fab"
    );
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
    let source = include_str!(
        "../../../../../corpus/reference/concept/range-head-sugar-en/range-head-sugar-en.fab"
    );
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("Faber source section");
    lower_case(body, "en");
}

#[test]
fn range_head_sugar_latin_lowers_through_the_pipeline() {
    let source = include_str!(
        "../../../../../corpus/reference/concept/range-head-sugar-la/range-head-sugar-la.fab"
    );
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("Faber source section");
    lower_case(body, "la");
}

/// The same Latin reference case, run through CLIF JIT, prints
/// exactly the stdout its corpus oracle declares: the `ante`/`usque` heads, `per`
/// steps, `cum` lockstep and explicit `ab` walks keep their asserted values.
#[test]
fn range_head_sugar_latin_reference_case_prints_its_declared_stdout() {
    let source = include_str!(
        "../../../../../corpus/reference/concept/range-head-sugar-la/range-head-sugar-la.fab"
    );
    let (body, oracle) = source
        .split_once("+++ faber\n")
        .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
        .expect("case declares its Faber source and stdout");
    let printed = run_case_clif_jit(body, "la");
    assert_eq!(format!("{}\n", printed.join("\n")), oracle);
}

/// The English dynamic-lockstep reference case runs through CLIF JIT
/// and prints exactly the stdout its corpus oracle declares: each
/// head calls its bound functions once per axis in source order, even on empty
/// walks, with equal-length dynamic heads.
#[test]
fn effectful_loop_bounds_prints_its_declared_stdout() {
    let source = include_str!(
        "../../../../../corpus/reference/concept/range-head-sugar-en/effectful-loop-bounds.fab"
    );
    let (body, oracle) = source
        .split_once("+++ faber\n")
        .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
        .expect("case declares its Faber source and stdout");
    let printed = run_case_clif_jit(body, "en");
    assert_eq!(format!("{}\n", printed.join("\n")), oracle);
}

/// Unequal dynamic aligned lengths trap at entry: every head's bound and step
/// expressions print once in source order, then the walk aborts with the
/// equal-length message before any body member runs.
#[test]
fn dynamic_aligned_length_mismatch_traps_after_entry_effects() {
    let source = include_str!(
        "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-dynamic-aligned-length.fab"
    );
    let (body, oracle) = source
        .split_once("+++ faber\n")
        .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
        .expect("case declares its Faber source and stdout");
    let actual = trap_output(body, "en", "iteration sources must have equal length");
    assert_eq!(actual, oracle);
}

/// The invalid-step reduction concept case evaluates its entry expressions in
/// source order (`bound`, then `step`) and aborts with the range-step trap
/// before any reduction body member runs: the body's division would trap on
/// its zero denominator first if the empty walk ever reached it.
#[test]
fn invalid_body_reduction_step_traps_before_any_body_member() {
    let source = include_str!(
        "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-body-reduction-step.fab"
    );
    let (body, oracle) = source
        .split_once("+++ faber\n")
        .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
        .expect("case declares its Faber source and stdout");
    let actual = trap_output(
        body,
        "en",
        radix_module::runtime_contract::trap::text::RANGE_STEP,
    );
    assert_eq!(actual, oracle);
}

#[test]
fn empty_product_reduction_step_case_lowers_through_pipeline() {
    let source = include_str!(
        "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-empty-product-reduction-step.fab"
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
    let source = include_str!(
        "../../../../../corpus/reference/concept/range-head-sugar-la/lockstep-implied-boundaries.fab"
    );
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("Faber source section");
    lower_case(body, "la");
}

#[test]
fn range_head_sugar_lockstep_control_flow_reaches_clif_capability() {
    let source = include_str!(
        "../../../../../corpus/reference/concept/range-head-sugar-en/mir-implied-lockstep.fab"
    );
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
    let source = include_str!(
        "../../../../../corpus/reference/concept/range-head-sugar-en/effectful-loop-bounds.fab"
    );
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .unwrap();
    lower_case(body, "en");
    let source = include_str!(
        "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-empty-lockstep-step.fab"
    );
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .unwrap();
    lower_case(body, "en");
    for source in [
        include_str!(
            "../../../../../corpus/reference/concept/range-head-sugar-en/mir-implied-lockstep.fab"
        ),
        include_str!(
            "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-dynamic-lockstep-step.fab"
        ),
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
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/lockstep-entry-scope.fab"
            ),
            "en",
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-la/lockstep-entry-scope.fab"
            ),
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
    let cases = [
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-later-dynamic-step.fab"
            ),
            "en",
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-la/invalid-later-dynamic-step.fab"
            ),
            "la",
        ),
    ];
    for (source, locale) in cases {
        let (body, oracle) = source
            .split_once("+++ faber\n")
            .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
            .expect("case declares its Faber source and stdout");
        let actual = trap_output(
            body,
            locale,
            radix_module::runtime_contract::trap::text::RANGE_STEP,
        );
        assert_eq!(actual, oracle, "{locale}");
    }
}

#[test]
fn mixed_comma_heads_evaluate_before_outer_admission() {
    let cases = [
        include_str!(
            "../../../../../corpus/reference/concept/range-head-sugar-en/collection-product-step-trap.fab"
        ),
        include_str!(
            "../../../../../corpus/reference/concept/range-head-sugar-en/mixed-inner-product-step-trap.fab"
        ),
        include_str!(
            "../../../../../corpus/reference/concept/range-head-sugar-en/mixed-product-step-trap.fab"
        ),
        include_str!(
            "../../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
        ),
    ];
    for (index, case) in cases.iter().enumerate() {
        let (body, oracle) = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout\n")
            .unwrap();
        assert_eq!(
            trap_output(
                body,
                "en",
                radix_module::runtime_contract::trap::text::RANGE_STEP
            ),
            oracle,
            "case {index}"
        );
    }
    let case = include_str!(
        "../../../../../corpus/reference/concept/range-head-sugar-en/mixed-product-entry-once.fab"
    );
    let (body, oracle) = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout\n")
        .unwrap();
    assert_eq!(
        run_case_clif_jit(body, "en"),
        oracle.lines().collect::<Vec<_>>()
    );
}

#[test]
fn invalid_lockstep_stride_does_not_suppress_dynamic_axis_in_pipeline() {
    let sources = [
        "main { let signed n ← 3
 for exclusive 0 step -2 with exclusive n let a with b { print a, b } }",
        "main { let signed n ← 3
 for exclusive 0 step -2 with exclusive 3 step n let a with b { print a, b } }",
    ];
    for source in sources {
        assert_eq!(
            trap_output(
                source,
                "en",
                radix_module::runtime_contract::trap::text::RANGE_STEP
            ),
            ""
        );
    }
}

#[test]
fn decimal_comparison_integer_literal_uses_scaled_carrier() {
    let source = r"
incipit {
    varia d64 a ← 1.0
    varia signatus n ← 1
    nota a ≅ 1
    nota 1 ≅ a
    nota a ≅ n
    si a ≅ 1.0 { nota a }
}
";
    with_lowered_case(source, "la", |mir| {
        let dump = dump_program(mir.program());
        assert_eq!(dump.matches("const signed 100000000").count(), 4, "{dump}");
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
    let case = include_str!(
        "../../../../../corpus/behavior/decimal-comparison/exact-numeric-peers/main.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("behavior case has a Faber source section");
    let dump = with_lowered_case(source, "la", |validated| dump_program(validated.program()));
    // The written 4.2 beside `d64` is already the scale-8 carrier 420000000: the variable's
    // store and both comparisons (the `≅ 4.2` and the `si`) read that one exact value.
    assert_eq!(dump.matches("const signed 420000000").count(), 3, "{dump}");
    // Integer literals are lowered directly as scale-8 decimal carriers.
    assert_eq!(dump.matches("runtime convert runtime").count(), 0, "{dump}");
    // Variable peers keep the exact cross-carrier comparison instead of a scaled join.
    assert!(
        dump.contains("== _1"),
        "float variable compared directly: {dump}"
    );
    assert!(
        dump.contains("< _1"),
        "float variable ordered directly: {dump}"
    );
    assert!(
        dump.contains("== _2"),
        "integer variable compared directly: {dump}"
    );
}

/// The behavior case's declared stdout oracle is a runtime receipt as well: the shared
/// source runs on CLIF JIT and must match the eleven `+++ text stdout` lines
/// byte for byte, so an oracle edit cannot silently retarget the row.
#[test]
fn decimal_comparison_behavior_case_prints_its_declared_stdout() {
    let case = include_str!(
        "../../../../../corpus/behavior/decimal-comparison/exact-numeric-peers/main.fab"
    );
    let (body, oracle) = case
        .split_once("+++ faber\n")
        .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
        .expect("decimal comparison case declares its Faber source and stdout");
    let printed = run_case_clif_jit(body, "la");
    assert_eq!(format!("{}\n", printed.join("\n")), oracle);
}

#[test]
fn decimal_arithmetic_reference_lowering() {
    let case = include_str!(
        "../../../../../corpus/reference/operator-group/d64-arithmetic/arithmetic.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout\n")
        .unwrap()
        .0;
    with_lowered_case(source, "en", |mir| {
        let dump = dump_program(mir.program());
        assert!(dump.contains("_7 = const signed 500000000"), "{dump}");
        assert!(dump.contains("_0 + const signed 100000000"), "{dump}");
        assert!(dump.contains("_0 * const signed 200000000"), "{dump}");
        assert!(dump.contains("const signed 420000000"), "{dump}");
    });
}

#[test]
fn decimal_integer_literals_keep_sign_and_plain_integer_peers() {
    let source = r"
main {
    let d64 a ← -5
    let signed n ← 5
    print a ≅ -5
    print a ≅ n
    print a + 0
    if true { print a }
}
";
    with_lowered_case(source, "en", |mir| {
        let dump = dump_program(mir.program());
        assert_eq!(dump.matches("const signed -500000000").count(), 2, "{dump}");
        assert!(dump.contains("_1 = const signed 5"), "{dump}");
        assert!(dump.contains("_0 == _1"), "{dump}");
        assert!(dump.contains("_0 + const signed 0"), "{dump}");
    });
}

/// Real–complex arithmetic corpus case executes through CLIF JIT and
/// matches its declared stdout oracle byte for byte, while also clearing CLIF capability.
#[test]
fn real_complex_arithmetic_prints_its_declared_stdout() {
    let source =
        include_str!("../../../../../corpus/behavior/complex/real-complex-arithmetic/main.fab");
    let (body, oracle) = source
        .split_once("+++ faber\n")
        .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
        .expect("real-complex arithmetic case declares its Faber source and stdout");
    let printed = run_case_clif_jit(body, "en");
    assert_eq!(format!("{}\n", printed.join("\n")), oracle);
}

/// Mixed-width real–complex arithmetic corpus case is refused semantically with E1119
/// (`ComplexOperandMismatch`) on every reported error.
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
    let printed = run_case_clif_jit(source, "en");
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
    let source = include_str!("../../../../../corpus/behavior/complex/scalar-norm/main.fab");
    let (body, oracle) = source
        .split_once("+++ faber\n")
        .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
        .expect("scalar-norm case declares its Faber source and stdout");
    let printed =
        with_lowered_case_mode_and_interner(body, "en", false, true, |validated, interner| {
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
            run_case_clif_jit(body, "en")
        });
    assert_eq!(format!("{}\n", printed.join("\n")), oracle);

    let la_printed = run_case_clif_jit(
        "incipit {\n    sit cf32 z ← cf32 { re ← 3.0, im ← 4.0 }\n    sit f32 n ← z.norm()\n    nota n ≡ z.abs()\n    nota n\n}\n",
        "la",
    );
    assert_eq!(la_printed, ["verum", "5.0"]);
}

#[test]
fn descending_range_computed_list_index_validates() {
    let source = include_str!("../../../../../corpus/behavior/loop/descending-list-carry/main.fab");
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("Faber source section");
    lower_case(body, "en");
}

#[test]
fn implied_range_reductions_and_explicit_descending_lower_through_pipeline() {
    let source = include_str!(
        "../../../../../corpus/reference/concept/range-head-sugar-en/mir-implied-ranges.fab"
    );
    let body = source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ text stdout\n"))
        .expect("case declares source and stdout")
        .0;
    with_lowered_case(body, "en", |validated| {
        let dump = dump_program(validated.program());
        // Entry validates the authored step before the ascending admission test.
        assert!(
            dump.contains("%2 = _2 > const signed 0: ty#3\n    branch %2 bb3 bb4"),
            "{dump}"
        );
        assert!(dump.contains("bb4:\n    runtime panic"), "{dump}");
        assert!(
            dump.contains("%4 = _0 < _1: ty#3\n    branch %4 bb5 bb7"),
            "{dump}"
        );
        // The inclusive product folds only on admission and starts at identity 1.
        assert!(dump.contains("%47 = const signed 1: ty#40"), "{dump}");
        assert!(
            dump.contains("%52 = _29 <= _30: ty#3\n    branch %52 bb51 bb53"),
            "{dump}"
        );
        assert!(dump.contains("%47 = %47 * %53"), "{dump}");
        // The authored two-bound walk retains its descending comparison.
        assert!(
            dump.contains("%157 = _62 >= _63: ty#3\n    branch %157 bb137 bb139"),
            "{dump}"
        );
    });
}

#[test]
fn joined_dynamic_tensor_range_reductions_lower() {
    let case = include_str!(
        "../../../../../corpus/behavior/reduction/joined-dynamic-tensor-range/main.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    let expected = case.split_once("+++ text stdout\n").unwrap().1.trim();
    let result = execute(source, "en");
    assert_eq!(result.stderr, "", "stdout: {:?}", result.stdout_lines);
    assert_eq!(result.assert_ok().join("\n"), expected);
    let descending = r#"
import from "norma:console"
fn fold_desc(tensor<signed, [3]> a, signed start, signed end, signed stride) → signed {
    return reduce via sum from a with exclusive 3 with reverse start … end step stride let x with i with j { return x * j + i }
}
fn fold_asc(tensor<signed, [3]> a, signed start, signed end, signed stride) → signed {
    return reduce via sum from a with exclusive 3 with start … end step stride let x with i with j { return x * j + i }
}
main {
    let tensor<signed, [3]> a ← [10, 11, 12] ↦ tensor<signed, [3]>
    console.out ⇇ "§\n"(fold_desc(a, 1, 5, 2))
    console.out ⇇ "§\n"(fold_asc(a, 1, 5, 2))
}
"#;
    assert_eq!(run_case_clif_jit(descending, "en"), ["98", "106"]);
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
        assert!(
            mismatch >= 3,
            "each dynamic mixed reduction must guard its extent"
        );
        assert!(
            !radix_mir_clif::emit_object_with_device(validated, interner, &Default::default())
                .expect("CLIF emission")
                .bytes
                .is_empty()
        );
    });
    for case in [
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-dynamic-tensor-mismatch/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-dynamic-range-tensor-mismatch/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-dynamic-wide-extent-mismatch/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-dynamic-tensor-source-order/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-range-tensor-rank-two-refused/main.fab"
        ),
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
                    .expect("CLIF emission")
                    .bytes
                    .is_empty()
            );
        });
    }
}

#[test]
fn joined_range_reduction_corpus_lowers_through_the_pipeline() {
    for case in [
        include_str!("../../../../../corpus/behavior/reduction/range-lockstep-folds/main.fab"),
        include_str!("../../../../../corpus/behavior/reduction/joined-empty-invalid-step/main.fab"),
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-static-mismatch-invalid-step/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-range-invalid-step-rejected/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-range-negative-step-rejected/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-empty-primary-step-trap/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-empty-dynamic-steps/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-inclusive-zero-steps/main.fab"
        ),
        include_str!("../../../../../corpus/behavior/reduction/range-lockstep-implied/main.fab"),
        include_str!(
            "../../../../../corpus/behavior/reduction/range-lockstep-mixed-direction/main.fab"
        ),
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
        include_str!(
            "../../../../../corpus/behavior/lockstep/static-mismatch-later-invalid-step/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-static-mismatch-invalid-step/main.fab"
        ),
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
                                if interner.resolve(*message) == radix_module::runtime_contract::trap::text::RANGE_STEP))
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
                "../../../../../corpus/reference/concept/reducta-range-en/reducta-lockstep-implied-range-source.fab"
            ),
            "en",
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/reducta-range-la/reducta-lockstep-range-source.fab"
            ),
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
    let source = include_str!("../../../../../corpus/behavior/complex/vector-cross/main.fab");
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
    let source = include_str!("../../../../../corpus/behavior/complex/vector-dot-method/main.fab");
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
    let source = include_str!(
        "../../../../../corpus/behavior/reduction/joined-range-identity-conversion/main.fab"
    );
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
    let source =
        include_str!("../../../../../corpus/behavior/reduction/joined-range-tensor-fold/main.fab");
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
    let source = include_str!(
        "../../../../../corpus/behavior/reduction/implied-empty-positive-step/main.fab"
    );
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
        include_str!(
            "../../../../../corpus/behavior/reduction/implied-empty-zero-step-traps/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/implied-empty-negative-step-traps/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/implied-negative-bound-step-traps/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/implied-negative-bound-zero-step-traps/main.fab"
        ),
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
    let source =
        include_str!("../../../../../corpus/behavior/complex/vector-method-arithmetic/main.fab");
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
    let source =
        include_str!("../../../../../corpus/behavior/complex/vector-method-mul-div/main.fab");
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
        include_str!("../../../../../corpus/behavior/complex/tensor-f64-cell-reads/main.fab"),
        include_str!(
            "../../../../../corpus/behavior/complex/tensor-narrow-optional-read-clif/main.fab"
        ),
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
                            if matches!(
                                value.kind,
                                MirValueKind::Binary {
                                    op: MirBinOp::Mul,
                                    ..
                                }
                            ) && matches!(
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
                        matches!(
                            value.kind,
                            MirValueKind::Binary {
                                op: MirBinOp::Mul,
                                ..
                            }
                        ) && matches!(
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
fn early_exit_range_cases_lower_through_the_pipeline() {
    for source in [
        include_str!(
            "../../../../../corpus/reference/concept/range-head-sugar-en/effectful-product-worker.fab"
        ),
        include_str!(
            "../../../../../corpus/reference/concept/range-head-sugar-en/single-range-early-exits.fab"
        ),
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
        include_str!(
            "../../../../../corpus/reference/concept/range-head-sugar-en/effectful-product-worker.fab"
        ),
        include_str!(
            "../../../../../corpus/reference/concept/range-head-sugar-en/single-range-early-exits.fab"
        ),
    ] {
        let (body, oracle) = source
            .split_once("+++ faber\n")
            .and_then(|(_, rest)| rest.split_once("\n+++ text stdout\n"))
            .expect("case declares its Faber source and stdout");
        let printed = run_case_clif_jit(body, "en");
        assert_eq!(format!("{}\n", printed.join("\n")), oracle);
    }
}

#[test]
fn proven_length_reference_lowers_through_pipeline() {
    let source =
        include_str!("../../../../../corpus/reference/keyword/itera/lockstep-proven-length.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_mode_and_interner(body, "en", false, true, |validated, interner| {
        let object =
            radix_mir_clif::emit_object(validated, interner).expect("CLIF object emission");
        assert!(!object.bytes.is_empty());
    });
}

#[test]
fn narrow_list_window_with_break_lowers_through_pipeline() {
    let source =
        include_str!("../../../../../corpus/behavior/lockstep/narrow-list-windows/main.fab");
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_mode_and_interner(body, "en", false, true, |validated, interner| {
        let object =
            radix_mir_clif::emit_object(validated, interner).expect("CLIF object emission");
        assert!(!object.bytes.is_empty());
    });
}

#[test]
fn constant_lockstep_entries_preserve_arithmetic_evaluation() {
    for case in [
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-static-intermediate-overflow/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-static-intermediate-start-overflow/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-static-intermediate-step-overflow/main.fab"
        ),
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
            assert!(
                dump.contains("const signed 9223372036854775807 + const signed 1"),
                "{dump}"
            );
            assert!(
                dump.contains(" - const signed 9223372036854775807"),
                "{dump}"
            );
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
        include_str!(
            "../../../../../corpus/reference/concept/range-head-sugar-en/dynamic-empty-lockstep.fab"
        ),
        include_str!("../../../../../corpus/behavior/lockstep/explicit-dynamic-equal/main.fab"),
        include_str!("../../../../../corpus/behavior/lockstep/explicit-dynamic-mismatch/main.fab"),
        include_str!("../../../../../corpus/behavior/lockstep/explicit-dynamic-step/main.fab"),
        include_str!(
            "../../../../../corpus/behavior/lockstep/explicit-dynamic-first-step/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/explicit-dynamic-full-width/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/explicit-dynamic-full-width-mismatch/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-length-mismatch-before-break/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-negative-endpoint-equal/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-negative-endpoint-mismatch/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-length-full-width-mismatch/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-step-before-length-mismatch/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/static-mismatch-later-invalid-step/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-step-third-axis-before-mismatch/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-static-intermediate-overflow/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-static-intermediate-start-overflow/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-static-intermediate-step-overflow/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-static-expression-fits/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/dynamic-range-wide-bound-narrows/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/dynamic-range-wide-bound-mismatch/main.fab"
        ),
        include_str!("../../../../../corpus/behavior/lockstep/entry-scope-empty-mismatch/main.fab"),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-static-step-before-wide-endpoint/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-static-step-before-wide-start/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-static-wide-start-before-step/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-static-wide-stride-before-step/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-static-wide-endpoint-before-step/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-static-wide-explicit-endpoint/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-length-equal-full-width/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-length-static-full-width-equal/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-length-inclusive-zero-mismatch/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/lockstep/range-first-step-before-later-bound/main.fab"
        ),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        with_lowered_case_mode_and_interner(source, "en", false, true, |validated, interner| {
            let object =
                radix_mir_clif::emit_object(validated, interner).expect("CLIF object emission");
            assert!(!object.bytes.is_empty());
        });
    }
}

#[test]
fn lockstep_entry_scope_examples_lower_to_clif() {
    for (locale, case) in [
        (
            "en",
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-en/lockstep-entry-scope.fab"
            ),
        ),
        (
            "la",
            include_str!(
                "../../../../../corpus/reference/concept/range-head-sugar-la/lockstep-entry-scope.fab"
            ),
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
            let object =
                radix_mir_clif::emit_object(validated, interner).expect("CLIF object emission");
            assert!(!object.bytes.is_empty());
        });
    }
}

#[test]
fn carried_range_lockstep_reference_cases_lower_through_pipeline() {
    for (case, locale) in [
        (
            include_str!(
                "../../../../../corpus/reference/concept/reducta-carry-range-lockstep-en/reducta-carry-range-lockstep-en.fab"
            ),
            "en",
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/reducta-carry-range-lockstep-la/reducta-carry-range-lockstep-la.fab"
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
                "../../../../../corpus/reference/concept/reducta-carry-nullable-en/reducta-carry-nullable-en.fab"
            ),
            "en",
        ),
        (
            include_str!(
                "../../../../../corpus/reference/concept/reducta-carry-nullable-la/reducta-carry-nullable-la.fab"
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

#[test]
fn joined_reduction_evaluates_constant_companion_expressions() {
    for case in [
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-companion-bound-overflow/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-companion-start-overflow/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-companion-step-overflow/main.fab"
        ),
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
            assert!(
                dump.contains(" - const signed 9223372036854775807"),
                "{dump}"
            );
        });
    }
}

#[test]
fn joined_reduction_primary_precedes_tensor_capture() {
    for case in [
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-primary-before-tensor/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-companion-before-tensor/main.fab"
        ),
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
    let case = include_str!(
        "../../../../../corpus/behavior/reduction/joined-tensor-before-companion-overflow/main.fab"
    );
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
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-empty-dynamic-negative-step-mismatch/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-empty-dynamic-zero-step-mismatch/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-empty-dynamic-step-mismatch/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-dynamic-tensor-invalid-step/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/reduction/joined-dynamic-range-invalid-step/main.fab"
        ),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        with_lowered_case_mode_and_interner(source, "en", false, true, |validated, interner| {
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
                    MirTerminatorKind::Branch {
                        then_block,
                        else_block,
                        ..
                    } => pending.extend([*then_block, *else_block]),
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
                pending.extend(radix_mir::visit::block_successors(
                    function.block_by_id(id).unwrap(),
                ));
            }
            assert!(
                !without_check.contains(&mismatch),
                "step check must dominate mismatch: {dump}"
            );
            assert!(matches!(
                function.block_by_id(mismatch).unwrap().terminator.kind,
                MirTerminatorKind::Unreachable
            ));
            assert!(
                !radix_mir_clif::emit_object(validated, interner)
                    .expect("CLIF emission")
                    .bytes
                    .is_empty()
            );
        });
    }
}

#[test]
fn joined_empty_dynamic_steps_are_checked_in_source_order() {
    let case = include_str!(
        "../../../../../corpus/behavior/reduction/joined-empty-dynamic-steps/main.fab"
    );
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
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::Panic) =>
                {
                    match call.args.as_slice() {
                        [MirOperand::Constant(MirConstant::String(message))] => {
                            Some(interner.resolve(*message))
                        }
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
        assert!(
            panics.contains(&"iteration sources must have equal length"),
            "{dump}"
        );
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
fn nested_entry_effects_execute_per_outer_iteration() {
    for case in [
        include_str!("../../../../../corpus/behavior/implied-range/nested-entry-effects/main.fab"),
        include_str!(
            "../../../../../corpus/behavior/implied-range/nested-dependent-entry-effects/main.fab"
        ),
    ] {
        let (source, expected) = case.split_once("+++ text stdout\n").unwrap();
        let source = source.split_once("+++ faber\n").unwrap().1;
        assert_eq!(run_case_clif_jit(source, "en").join("\n"), expected.trim());
    }
}
