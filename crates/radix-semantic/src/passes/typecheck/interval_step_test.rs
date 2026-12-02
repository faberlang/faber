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
fn explicit_range_literal_nonpositive_steps_keep_the_diagnostic() {
    for head in ["0…3", "0‥3"] {
        for step in ["0", "-2"] {
            let source =
                format!("incipit {{\n    itera ab {head} per {step} sit i {{ nota i }}\n}}\n");
            assert_rejects_with_id_la(
                &source,
                radix_diagnostics::DiagnosticId::RangeStepNotPositive,
            );
        }
    }
}
