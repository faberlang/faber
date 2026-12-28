//! `rumpe` and `redde` that would end a whole `filum` loop from inside one
//! lane are refused by name; `perge`, loop-local `rumpe`, and `redde` in a
//! closure or a reduction term body stay legal.
//!
//! Latin fixtures use the test parser's explicit Latin surface.

use crate::test_support::{analyze_source_for_target_la, analyze_source_la};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

const BREAK: DiagnosticId = DiagnosticId::BreakInThreadBody;
const RETURN: DiagnosticId = DiagnosticId::ReturnInThreadBody;

fn diagnostic_ids(source: &str) -> Vec<DiagnosticId> {
    analyze_source_la(source)
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .filter_map(|d| d.diagnostic_id)
        .collect()
}

fn refused(source: &str, expected: DiagnosticId) {
    let found = diagnostic_ids(source);
    assert!(!found.is_empty(), "unexpectedly accepted");
    assert!(
        found.iter().all(|found| *found == expected),
        "expected only {expected:?}, got {found:?}"
    );
}

fn accepted(source: &str) {
    let result = analyze_source_la(source);
    assert!(result.success(), "{:?}", result.diagnostics);
}

/// A function whose `filum` body is `body`; `src` drives the loop and `out`
/// is written at the lane's own coordinate.
fn lane(body: &str) -> String {
    format!(
        r"@ nucleum
@ publica
functio k(in tensor<f32, [4]> out, de tensor<f32, [4]> src) → vacuum {{
    itera ex src apud [i] filum lane sit value {{
        {body}
    }}
}}
"
    )
}

#[test]
fn break_that_targets_the_thread_loop_is_refused() {
    refused(&lane("si value ≻ 1.0 { rumpe }\n out[i] ← value"), BREAK);
}

#[test]
fn return_from_the_function_inside_the_thread_loop_is_refused() {
    refused(&lane("si value ≻ 1.0 { redde }\n out[i] ← value"), RETURN);
}

#[test]
fn both_refusals_are_reported_with_their_own_names() {
    let found = diagnostic_ids(&lane(
        "si value ≻ 1.0 { rumpe }\n si value ≻ 2.0 { redde }\n out[i] ← value",
    ));
    assert!(found.contains(&BREAK), "{found:?}");
    assert!(found.contains(&RETURN), "{found:?}");
}

#[test]
fn continue_skips_one_lane_and_is_accepted() {
    accepted(&lane("si value ≻ 1.0 { perge }\n out[i] ← value"));
}

#[test]
fn break_and_continue_in_a_sequential_loop_inside_the_lane_are_accepted() {
    accepted(&lane(
        "itera ab 1 … 4 sit n {
            si n ≡ 2 { perge }
            si n ≡ 3 { rumpe }
        }
        out[i] ← value",
    ));
}

#[test]
fn return_inside_a_sequential_loop_inside_the_lane_is_still_refused() {
    refused(
        &lane(
            "itera ab 1 … 4 sit n {
            si n ≡ 2 { redde }
        }
        out[i] ← value",
        ),
        RETURN,
    );
}

#[test]
fn break_in_a_breakable_block_inside_the_lane_targets_that_block() {
    accepted(&lane(
        "fac {
            si value ≻ 1.0 { rumpe }
        }
        out[i] ← value",
    ));
}

#[test]
fn break_that_targets_a_thread_loop_inside_a_sequential_loop_is_refused() {
    refused(
        r"@ nucleum
@ publica
functio k(in tensor<f32, [4]> out, de tensor<f32, [4]> src) → vacuum {
    itera ab 1 … 3 sit round {
        itera ex src apud [i] filum lane sit value {
            si value ≻ 1.0 { rumpe }
            out[i] ← value
        }
    }
}
",
        BREAK,
    );
}

#[test]
fn break_that_targets_a_nested_thread_loop_is_refused() {
    refused(
        r"@ nucleum
@ publica
functio k(in tensor<f32, [2, 2]> out, de tensor<f32, [2]> rows, de tensor<f32, [2]> cols) → vacuum {
    itera ex rows apud [i] filum lane sit row {
        itera ex cols apud [j] filum lane sit col {
            si col ≻ 1.0 { rumpe }
            out[[i, j]] ← row + col
        }
    }
}
",
        BREAK,
    );
}

#[test]
fn thread_return_outside_a_lane_is_refused_by_issue_code() {
    refused(
        "functio f() → vacuum { redde filum }",
        DiagnosticId::ReturnThreadOutsideLane,
    );
}

#[test]
fn thread_return_with_a_value_is_refused_by_issue_code() {
    refused(&lane("redde filum 1"), DiagnosticId::ReturnThreadWithValue);
}

#[test]
fn thread_return_in_a_nested_closure_body_is_refused_by_issue_code() {
    // The independence proof also declines the closure on its own account;
    // the placement refusal must be among the reasons.
    let found = diagnostic_ids(&lane(
        "sit (f32) → vacuum f ← functio (f32 x) → vacuum { redde filum }",
    ));
    assert!(
        found.contains(&DiagnosticId::ReturnThreadInNestedBody),
        "{found:?}"
    );
}

#[test]
fn thread_return_in_a_closure_outside_any_lane_is_refused_as_outside() {
    refused(
        r"functio f() → vacuum {
    sit (f32) → vacuum g ← functio (f32 x) → vacuum { redde filum }
}
",
        DiagnosticId::ReturnThreadOutsideLane,
    );
}

#[test]
fn thread_return_at_any_depth_of_its_lane_is_accepted_on_mir() {
    let result = analyze_source_for_target_la(
        &lane("varia i32 n ← 0\n itera ∞ dum n ≺ 4 { redde filum }"),
        Target::MirClif,
    );
    assert!(result.success(), "{:?}", result.diagnostics);
}

#[test]
fn correctly_placed_thread_return_is_allowed_for_faber_reemission() {
    let result = analyze_source_for_target_la(&lane("redde filum"), Target::HirFaber);
    assert!(result.success(), "{:?}", result.diagnostics);
}

#[test]
fn invalid_thread_return_placement_stays_refused_for_faber_reemission() {
    let result =
        analyze_source_for_target_la("functio f() → vacuum { redde filum }", Target::HirFaber);
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.is_error()
                && diagnostic.diagnostic_id == Some(DiagnosticId::ReturnThreadOutsideLane)
        }),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn return_inside_a_closure_in_the_lane_is_not_a_thread_return() {
    // The independence proof declines closures in a thread body on its own
    // account; the refusal under test must not be among the reasons.
    let found = diagnostic_ids(&lane(
        "sit (f32) → f32 twice ← functio (f32 x) ∴ x * 2.0\n out[i] ← twice(value)",
    ));
    assert!(
        found.contains(&DiagnosticId::LaneIndependenceUnproven),
        "{found:?}"
    );
    assert!(
        !found
            .iter()
            .any(|found| *found == RETURN || *found == BREAK),
        "{found:?}"
    );
}

#[test]
fn thread_return_target_gate_preserves_placement_diagnostics() {
    let valid = lane("itera ab 1 … 4 sit n { redde filum }");
    for (target, accepted) in [
        (Target::HirFaber, true),
        (Target::MirClif, true),
        (Target::MirStepper, true),
        (Target::MirWasm, true),
        (Target::MirAmd, true),
        (Target::MirMetal, true),
        (Target::MirScena, true),
        (Target::HirRust, false),
        (Target::HirTypeScript, false),
        (Target::HirGo, false),
        (Target::HirSwift, false),
        (Target::HirPython, false),
        (Target::HirFhir, false),
    ] {
        let result = analyze_source_for_target_la(&valid, target);
        if accepted {
            assert!(result.success(), "{:?}", result.diagnostics);
        } else {
            assert!(
                result
                    .diagnostics
                    .iter()
                    .any(|d| d.diagnostic_id == Some(DiagnosticId::ReturnThreadLoweringPending)),
                "{:?}",
                result.diagnostics
            );
        }
        for (source, expected) in [
            (
                "functio f() → vacuum { redde filum }".to_owned(),
                DiagnosticId::ReturnThreadOutsideLane,
            ),
            (lane("redde filum 1"), DiagnosticId::ReturnThreadWithValue),
            (
                lane("sit (f32) → vacuum f ← functio (f32 x) → vacuum { redde filum }"),
                DiagnosticId::ReturnThreadInNestedBody,
            ),
        ] {
            let result = analyze_source_for_target_la(&source, target);
            assert!(
                result
                    .diagnostics
                    .iter()
                    .any(|d| d.diagnostic_id == Some(expected)),
                "{:?}",
                result.diagnostics
            );
        }
    }
}
