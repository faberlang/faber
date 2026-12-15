//! The structured facts of recoverable conversion failures: prose unchanged,
//! declared fault identity attached, and the identity exactly the
//! `(family, variant)` pair `Trap` names for the same failure.

use radix_lexer::Span;
use radix_runtime_contract::trap::{ConversionTrap, Trap, text};

use super::RunnerError;

/// The text→numerus parse failure keeps its prose and gains the declared
/// `ConversioFault.Failed` identity with the site's source and target names.
#[test]
fn failed_conversion_keeps_prose_and_carries_declared_identity() {
    let trap = ConversionTrap::failed("textus", "numerus");
    let error =
        RunnerError::conversion(Span::default(), trap.text()).with_conversion_fault_identity(&trap);

    assert_eq!(error.arg("detail"), Some(trap.text().as_str()));
    let (family, variant) = Trap::Conversion(trap.clone())
        .fault_identity()
        .expect("conversion traps are family-named");
    assert_eq!(error.arg("fault_family"), Some(family));
    assert_eq!(error.arg("fault_variant"), Some(variant));
    assert_eq!(error.arg("fault_from"), Some("textus"));
    assert_eq!(error.arg("fault_to"), Some("numerus"));
}

/// The out-of-range shape answers its own variant, and the attachment never
/// disturbs the prose the caught value and the uncaught report read.
#[test]
fn out_of_range_variant_identity_and_prose_are_stable() {
    let trap = ConversionTrap::out_of_range("textus", "numerus");
    let error =
        RunnerError::conversion(Span::default(), trap.text()).with_conversion_fault_identity(&trap);

    assert_eq!(
        error.arg("detail"),
        Some("text to integer conversion out of range")
    );
    assert_eq!(error.arg("fault_variant"), Some("OutOfRange"));
    assert_eq!(error.arg("fault_from"), Some("textus"));
    assert_eq!(error.arg("fault_to"), Some("numerus"));
    assert_eq!(error.arg("fault_family"), Some("ConversioFault"));
}

/// A trap-class failure keeps its prose and carries its declared
/// `(family, variant)` identity, the same pair the uncaught report names.
#[test]
fn trap_failure_keeps_prose_and_carries_declared_identity() {
    let trap = Trap::ListIndexOutOfBounds;
    let error = RunnerError::trap(Span::default(), &trap);

    assert_eq!(error.arg("detail"), Some(trap.text().as_str()));
    let (family, variant) = trap.fault_identity().expect("index traps are family-named");
    assert_eq!(error.arg("fault_family"), Some(family));
    assert_eq!(error.arg("fault_variant"), Some(variant));
}

/// User-facing arithmetic and index wording does not change the established issue identity.
#[test]
fn shared_runtime_trap_issue_identities_do_not_follow_the_english_text() {
    for (message, issue) in [
        (text::MAP_MISSING_KEY, "runner_tabula_missing_key"),
        (
            text::TENSOR_CONSTRUCTION_COUNT_MISMATCH,
            "runner_tensor_structa_element_count_does_not_match_shape",
        ),
        (
            text::ASCII_PACK_NEGATIVE_SOURCE,
            "runner_ascii_pack_negative_source",
        ),
        (
            text::ASCII_PACK_WIDTH_OVERFLOW,
            "runner_ascii_pack_width_overflow",
        ),
        (
            text::FORMAT_VALUE_OPERAND,
            "runner_format_value_operand_not_admitted_by",
        ),
        (
            text::SORT_BY_KEYS_LENGTH_MISMATCH,
            "runner_sort_by_keys_length_mismatch",
        ),
        (text::NUMERUS_OVERFLOW, "runner_numerus_overflow"),
        (
            text::NUMERUS_DIVISION_FAILED,
            "runner_numerus_division_failed",
        ),
        (
            text::NEGATIVE_EXPONENT,
            "runner_numerus_potentia_failed_negative_exponent",
        ),
        (
            text::NEGATIVE_INDEX,
            "runner_expected_non_negative_numerus_index",
        ),
    ] {
        assert_eq!(RunnerError::internal(Span::default(), message).issue, issue);
    }
}

/// An unfamilied trap attaches no identity, so a record built from it still
/// routes on its ordinary text path.
#[test]
fn unfamilied_trap_carries_no_fault_facts() {
    let error = RunnerError::trap(Span::default(), &Trap::Mori("done".to_owned()));
    assert_eq!(error.arg("fault_family"), None);
    assert_eq!(error.arg("fault_variant"), None);
}

/// A plain conversion failure without a trap keeps no fault facts, so a
/// record built from it still routes on its ordinary text path.
#[test]
fn plain_conversion_error_carries_no_fault_facts() {
    let error = RunnerError::conversion(Span::default(), "text to integer conversion failed");
    assert_eq!(error.arg("fault_family"), None);
    assert_eq!(error.arg("fault_variant"), None);
}

/// Table guard: `not_yet` ends its issue with the shared suffix, while
/// `unsupported` and `impossible` keep the unsuffixed issue.
#[test]
fn not_yet_issues_carry_the_suffix_and_other_refusals_do_not() {
    let span = Span::default();
    for (error, suffixed) in [
        (RunnerError::not_yet(span, "host env_get"), true),
        (RunnerError::unsupported(span, "host env_get"), false),
        (RunnerError::impossible(span, "host env_get"), false),
    ] {
        assert_eq!(
            error
                .issue
                .ends_with(radix_codegen_shared::NOT_YET_ISSUE_SUFFIX),
            suffixed,
            "{}",
            error.issue
        );
    }
    assert_eq!(
        RunnerError::not_yet(span, "host env_get").issue,
        "runner_faberscript_unsupported_host_env_get_not_yet"
    );
}
