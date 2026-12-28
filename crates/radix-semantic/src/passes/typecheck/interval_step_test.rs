use super::test_support::{assert_accepts_la, assert_rejects_with_id_la};

#[test]
fn implied_literal_nonpositive_steps_reach_runtime_validation() {
    for head in ["ante 0", "ante -3", "usque 0", "usque -3"] {
        for step in ["0", "-2"] {
            let source =
                format!("incipit {{\n    itera {head} per {step} sit i {{ nota i }}\n}}\n");
            assert_accepts_la(&source);
        }
    }
}

#[test]
fn explicit_loop_literal_nonpositive_steps_reach_the_entry_trap() {
    // Every loop head is a direct walk entry: a literal or folded nonpositive
    // step is deferred to the walk's `RangeStep` entry trap instead of the
    // static rejection, for the ordinary, product and lockstep heads alike.
    use crate::test_support::analyze_ok_la;
    for head in ["0…3", "0‥3", "10 ‥ 3", "3 ‥ 3", "0 ‥ ∞"] {
        for step in ["0", "-2", "(1 - 1)"] {
            let source =
                format!("incipit {{\n    itera ab {head} per {step} sit i {{ nota i }}\n}}\n");
            assert_accepts_la(&source);
        }
    }
    for step in ["0", "-2"] {
        let _ = analyze_ok_la(&format!(
            "incipit {{ itera ab 0 ‥ 3, ab 0 ‥ 3 per {step} sit i, j {{ }} }}"
        ));
        let _ = analyze_ok_la(&format!(
            "incipit {{ itera ab 0 ‥ 3 cum 0 ‥ 3 per {step} sit i cum j {{ }} }}"
        ));
        let _ = analyze_ok_la(&format!(
            "incipit {{ itera ab 0 ‥ 3 cum 0 ‥ 3 sit i cum j {{ }} }}"
        ));
    }
}

#[test]
fn nested_stored_nonpositive_steps_keep_the_diagnostic_under_explicit_loop_heads() {
    use radix_diagnostics::DiagnosticId::RangeStepNotPositive;
    let prefix = "functio take(intervallum<signatus> r) → signatus { redde 1 }\n";
    for head in [
        "itera ab take(0 ‥ 3 per 0) ‥ 5 sit i { nota i }",
        "itera ab 0 ‥ take(0 ‥ 3 per 0) sit i { nota i }",
        "itera ab 0 ‥ 5 per take(0 ‥ 3 per 0) sit i { nota i }",
        "itera ab 0 ‥ 5, ab take(0 ‥ 3 per 0) ‥ 5 sit i, j { nota j }",
        "itera ab 0 ‥ 5 cum 0 ‥ take(0 ‥ 3 per 0) sit i cum j { nota j }",
    ] {
        assert_rejects_with_id_la(
            &format!("{prefix}incipit {{ {head} }}"),
            RangeStepNotPositive,
        );
    }
    // A stored interval value keeps the static rejection outside any walk.
    assert_rejects_with_id_la(
        "incipit { sit intervallum<signatus> x ← 0 ‥ 3 per 0 }",
        RangeStepNotPositive,
    );
}

#[test]
fn explicit_reduction_literal_nonpositive_steps_reach_the_entry_trap() {
    // A range reduction source is a direct walk: a literal nonpositive step
    // is deferred to the consumer's `RangeStep` entry trap instead of the
    // static rejection, so the classification below the checker can see it.
    for step in ["0", "-2", "(1 - 1)"] {
        let source = format!(
            "incipit {{\n    nota reducta via summa ex 0 ‥ 3 per {step} sit i {{ redde i }}\n}}\n"
        );
        assert_accepts_la(&source);
    }
}

#[test]
fn fractional_steps_are_rejected_in_loops_and_reductions() {
    use radix_diagnostics::DiagnosticId::SemanticRangeStepMustBeNumeric011;
    for step in ["1.5", "stride"] {
        for head in ["itera ante 3", "itera usque 3", "itera ab 0 ‥ 3"] {
            let source = format!(
                "incipit {{ sit fractus stride ← 1.5\n {head} per {step} sit i {{ nota i }} }}"
            );
            assert_rejects_with_id_la(&source, SemanticRangeStepMustBeNumeric011);
        }
        let source = format!(
            "incipit {{ sit fractus stride ← 1.5\n nota reducta via summa ante 3 per {step} }}"
        );
        assert_rejects_with_id_la(&source, SemanticRangeStepMustBeNumeric011);
    }
}

#[test]
fn decimal_width_steps_are_rejected_in_loops_and_reductions() {
    use radix_diagnostics::DiagnosticId::SemanticRangeStepMustBeNumeric011;
    for head in [
        "itera ante 3",
        "itera usque 3",
        "itera ab 0 ‥ 3",
        "itera ab 0 ‥ ∞",
    ] {
        let source =
            format!("incipit {{ sit d64 stride ← 0.5\n {head} per stride sit i {{ nota i }} }}");
        assert_rejects_with_id_la(&source, SemanticRangeStepMustBeNumeric011);
    }
    assert_rejects_with_id_la(
        "incipit { sit d64 stride ← 0.5\n nota reducta via summa ante 3 per stride }",
        SemanticRangeStepMustBeNumeric011,
    );
    assert_rejects_with_id_la(
        "incipit { sit d64 stride ← 0.5\n nota reducta via summa ante 3 per stride sit i { redde i } }",
        SemanticRangeStepMustBeNumeric011,
    );
}

#[test]
fn integer_generic_steps_remain_valid_for_bounded_and_unbounded_loops() {
    for head in [
        "itera ante 3",
        "itera usque 3",
        "itera ab 0 ‥ 3",
        "itera ab 0 ‥ ∞",
    ] {
        let source = format!(
            "functio somma<signatus I>(I stride) → signatus {{\n    varia signatus total ← 0\n    {head} per stride sit i {{ total ← total + i }}\n    redde total\n}}\nincipit {{ nota somma<i32>(2) }}"
        );
        assert_accepts_la(&source);
    }
}

#[test]
fn integer_steps_remain_valid_for_bounded_and_unbounded_loops() {
    for head in [
        "itera ante 3",
        "itera usque 3",
        "itera ab 0 ‥ 3",
        "itera ab 0 ‥ ∞",
    ] {
        let source =
            format!("incipit {{ sit signatus stride ← 2\n {head} per stride sit i {{ }} }}");
        assert_accepts_la(&source);
    }
}

#[test]
fn unbounded_loop_rejects_fractional_steps() {
    assert_rejects_with_id_la(
        "incipit { itera ab 0 ‥ ∞ per 1.5 sit i { } }",
        radix_diagnostics::DiagnosticId::SemanticRangeStepMustBeNumeric011,
    );
}

#[test]
fn fractional_step_reject_corpus_reaches_semantic_analysis() {
    let case =
        include_str!("../../../../../corpus/reference/reject/fractional-range-step/main.fab");
    let (_, source) = case
        .split_once("+++ faber\n")
        .expect("Faber source section");
    assert_rejects_with_id_la(
        source,
        radix_diagnostics::DiagnosticId::SemanticRangeStepMustBeNumeric011,
    );
}

#[test]
fn decimal_step_reject_corpus_reaches_semantic_analysis() {
    let case = include_str!("../../../../../corpus/reference/reject/decimal-range-step/main.fab");
    let (_, source) = case
        .split_once("+++ faber\n")
        .expect("Faber source section");
    assert_rejects_with_id_la(
        source,
        radix_diagnostics::DiagnosticId::SemanticRangeStepMustBeNumeric011,
    );
}

#[test]
fn nested_stored_steps_in_direct_walk_operands_are_rejected() {
    use radix_diagnostics::DiagnosticId::IntervalValueStepUnsupported;
    let prefix = "functio take(intervallum<signatus> r) → signatus { redde 1 }\n";
    for head in [
        "itera ab take(0 ‥ 3 per 0) ‥ 5 sit i { nota i }",
        "itera ab 0 ‥ take(0 ‥ 3 per 0) sit i { nota i }",
        "itera ab 0 ‥ 5 per take(0 ‥ 3 per 0) sit i { nota i }",
        "itera ab take(0 ‥ 3 per 0) ‥ ∞ sit i { nota i }",
        "itera ab 0 ‥ ∞ per take(0 ‥ 3 per 0) sit i { nota i }",
        "nota reducta via summa ex take(0 ‥ 3 per 0) ‥ 5 sit i { redde i }",
        "nota reducta via summa ex 0 ‥ take(0 ‥ 3 per 0) sit i { redde i }",
        "nota reducta via summa ex 0 ‥ 5 per take(0 ‥ 3 per 0) sit i { redde i }",
        "itera ab 0 ‥ 5, ab take(0 ‥ 3 per 0) ‥ 5 sit i, j { nota j }",
        "itera ab 0 ‥ 5, ab 0 ‥ take(0 ‥ 3 per 0) sit i, j { nota j }",
        "itera ab 0 ‥ 5, ab 0 ‥ 5 per take(0 ‥ 3 per 0) sit i, j { nota j }",
        "itera ab 0 ‥ 5 cum take(0 ‥ 3 per 0) ‥ 5 sit i cum j { nota j }",
        "itera ab 0 ‥ 5 cum 0 ‥ take(0 ‥ 3 per 0) sit i cum j { nota j }",
        "itera ab 0 ‥ 5 cum 0 ‥ 5 per take(0 ‥ 3 per 0) sit i cum j { nota j }",
        "nota reducta via summa ex 0 ‥ 5 cum take(0 ‥ 3 per 0) ‥ 5 sit i cum j { redde i }",
        "nota reducta via summa ex 0 ‥ 5 cum 0 ‥ take(0 ‥ 3 per 0) sit i cum j { redde i }",
        "nota reducta via summa ex 0 ‥ 5 cum 0 ‥ 5 per take(0 ‥ 3 per 0) sit i cum j { redde i }",
    ] {
        assert_rejects_with_id_la(
            &format!("{prefix}incipit {{ {head} }}"),
            IntervalValueStepUnsupported,
        );
    }
}

#[test]
fn range_membership_peels_mutable_carriers() {
    use radix_diagnostics::DiagnosticId::{RangeOperandMustBeNumeric, RangeOperandTypeMismatch};
    for glyph in ["∈", "∉"] {
        assert_accepts_la(&format!(
            "genus P {{ varia signatus x }}
functio probe(P p) → bivalens {{ redde p.x {glyph} 0‥10 }}"
        ));
        assert_accepts_la(&format!(
            "functio probe(varia signatus x) → bivalens {{ redde x {glyph} 0‥10 }}"
        ));
        assert_rejects_with_id_la(
            &format!("functio probe(varia instans x) → bivalens {{ redde x {glyph} 0‥10 }}"),
            RangeOperandTypeMismatch,
        );
        assert_rejects_with_id_la(
            &format!("functio probe(varia textus x) → bivalens {{ redde x {glyph} 0‥10 }}"),
            RangeOperandMustBeNumeric,
        );
    }
}
