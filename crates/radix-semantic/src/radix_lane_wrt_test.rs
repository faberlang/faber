//! `wrt` selection on braced `@ radix` backward annotations: parsing, written order,
//! and the structured refusals for malformed, empty, duplicate, unknown, dotted and
//! non-differentiable selections.

use super::RadixLaneMetadata;
use crate::{PassConfig, SemanticError, SemanticErrorKind};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn analyze(source: &str) -> (RadixLaneMetadata, Vec<SemanticError>) {
    let lex = crate::test_support::lex_latin(source);
    let mut parse = radix_parser::parse(lex);
    let program = parse.program.expect("parse");
    let config = PassConfig::for_target(Target::MirWasm);
    let result = crate::analyze(&program, &config, &mut parse.interner);
    (result.radix_lanes, result.diagnostics)
}

/// Resolve the one backward request's selected names, in stored order.
fn selected(lanes: &RadixLaneMetadata, interner: &radix_lexer::Interner) -> Option<Vec<String>> {
    let (_, backward) = lanes.iter_backward().next()?;
    backward.selected_params.as_ref().map(|names| {
        names
            .iter()
            .map(|name| interner.resolve(*name).to_owned())
            .collect()
    })
}

fn expect_error(errors: &[SemanticError], id: DiagnosticId, expected_args: &[(&str, &str)]) {
    let err = errors
        .iter()
        .find(|err| {
            err.kind == SemanticErrorKind::AnnotationInvalid
                && err.diagnostic_id == Some(id)
                && expected_args.iter().all(|(name, value)| {
                    err.args
                        .iter()
                        .any(|arg| arg.name == *name && arg.value == *value)
                })
        })
        .unwrap_or_else(|| panic!("missing {id:?} {expected_args:?} in {errors:?}"));
    assert!(
        crate::test_support::args_have_no_legacy_message(&err.args),
        "migrated diagnostic should not choose prose at emit site"
    );
}

fn lora(annotations: &str) -> String {
    format!(
        "{annotations}\nfunctio loss(tf32[2] a, tf32[2] b, signatus n) → tf32[2] {{\n    redde a ⊙ b\n}}\n"
    )
}

fn analyze_lora(
    annotations: &str,
) -> (RadixLaneMetadata, Vec<SemanticError>, radix_lexer::Interner) {
    let lex = crate::test_support::lex_latin(&lora(annotations));
    let mut parse = radix_parser::parse(lex);
    let program = parse.program.expect("parse");
    let config = PassConfig::for_target(Target::MirWasm);
    let result = crate::analyze(&program, &config, &mut parse.interner);
    let errors = result
        .diagnostics
        .into_iter()
        .filter(SemanticError::is_error)
        .collect();
    (result.radix_lanes, errors, parse.interner)
}

#[test]
fn braced_backward_wrt_keeps_written_order() {
    let (lanes, errors, interner) =
        analyze_lora(r#"@ radix { lane = "air", backward = "loss_backward", wrt = ["b", "a"] }"#);
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(
        selected(&lanes, &interner).as_deref(),
        Some(&["b".to_owned(), "a".to_owned()][..])
    );
}

#[test]
fn braced_backward_wrt_separate_from_lane_annotation() {
    let (lanes, errors, interner) = analyze_lora(&format!(
        "{}\n{}",
        r#"@ radix { lane = "air" }"#,
        r#"@ radix { backward = "loss_backward", wrt = ["a", "b"] }"#,
    ));
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(
        selected(&lanes, &interner).as_deref(),
        Some(&["a".to_owned(), "b".to_owned()][..])
    );
}

#[test]
fn braced_backward_without_wrt_selects_nothing_explicitly() {
    let (lanes, errors, interner) =
        analyze_lora(r#"@ radix { lane = "air", backward = "loss_backward" }"#);
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(selected(&lanes, &interner), None);
}

#[test]
fn statement_backward_has_no_explicit_selection() {
    let (lanes, errors, interner) = analyze_lora(concat!(
        r#"@ radix lane "air""#,
        "\n",
        r#"@ radix backward "loss_backward""#,
    ));
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(selected(&lanes, &interner), None);
}

#[test]
fn braced_wrt_conflicts_with_statement_backward() {
    let (lanes, errors, _) = analyze_lora(&format!(
        "{}\n{}",
        concat!(
            r#"@ radix lane "air""#,
            "\n",
            r#"@ radix backward "loss_backward""#,
        ),
        r#"@ radix { backward = "other_backward", wrt = ["a"] }"#,
    ));
    expect_error(
        &errors,
        DiagnosticId::ConflictingBackward,
        &[("annotation", "@ radix backward")],
    );
    // Errors suppress publication: neither request reaches the metadata.
    assert_eq!(lanes.iter_backward().count(), 0);
}

#[test]
fn wrt_empty_rejects() {
    let (_, errors, _) =
        analyze_lora(r#"@ radix { lane = "air", backward = "loss_backward", wrt = [] }"#);
    expect_error(
        &errors,
        DiagnosticId::BackwardWrtEmpty,
        &[("annotation", "@ radix backward")],
    );
}

#[test]
fn wrt_duplicate_rejects() {
    let (_, errors, _) = analyze_lora(
        r#"@ radix { lane = "air", backward = "loss_backward", wrt = ["a", "b", "a"] }"#,
    );
    expect_error(
        &errors,
        DiagnosticId::BackwardWrtDuplicateParam,
        &[("param", "a")],
    );
}

#[test]
fn wrt_unknown_param_rejects() {
    let (_, errors, _) =
        analyze_lora(r#"@ radix { lane = "air", backward = "loss_backward", wrt = ["a", "zz"] }"#);
    expect_error(
        &errors,
        DiagnosticId::BackwardWrtUnknownParam,
        &[("param", "zz")],
    );
}

#[test]
fn wrt_non_differentiable_param_rejects() {
    let (_, errors, _) =
        analyze_lora(r#"@ radix { lane = "air", backward = "loss_backward", wrt = ["a", "n"] }"#);
    expect_error(
        &errors,
        DiagnosticId::BackwardWrtNonDifferentiable,
        &[("param", "n")],
    );
}

#[test]
fn wrt_record_param_rejects_as_non_differentiable() {
    let source = r#"
genus Params { tensor<f32, [2, 2]> a }

@ radix { lane = "air", backward = "loss_backward", wrt = ["p"] }
functio loss(Params p, tensor<f32, [2, 2]> x) → tensor<f32, [2, 2]> {
    redde x
}
"#;
    let (_, errors) = analyze(source);
    expect_error(
        &errors,
        DiagnosticId::BackwardWrtNonDifferentiable,
        &[("param", "p")],
    );
}

#[test]
fn wrt_dotted_path_rejects_as_invalid() {
    let (_, errors, _) =
        analyze_lora(r#"@ radix { lane = "air", backward = "loss_backward", wrt = ["params.a"] }"#);
    expect_error(
        &errors,
        DiagnosticId::BackwardWrtInvalidValue,
        &[("value", "params.a")],
    );
}

#[test]
fn wrt_non_string_element_rejects_as_invalid() {
    let (_, errors, _) =
        analyze_lora(r#"@ radix { lane = "air", backward = "loss_backward", wrt = [a] }"#);
    expect_error(
        &errors,
        DiagnosticId::BackwardWrtInvalidValue,
        &[("value", "not a string")],
    );
}

#[test]
fn wrt_non_list_rejects_as_invalid() {
    let (_, errors, _) =
        analyze_lora(r#"@ radix { lane = "air", backward = "loss_backward", wrt = "a" }"#);
    expect_error(
        &errors,
        DiagnosticId::BackwardWrtInvalidValue,
        &[("value", "not a list")],
    );
}

#[test]
fn wrt_without_backward_name_rejects() {
    let (_, errors, _) = analyze_lora(r#"@ radix { lane = "air", wrt = ["a"] }"#);
    expect_error(
        &errors,
        DiagnosticId::MissingBackwardName,
        &[("annotation", "@ radix backward")],
    );
}

#[test]
fn braced_backward_non_string_name_rejects() {
    let (_, errors, _) = analyze_lora(r#"@ radix { lane = "air", backward = 42 }"#);
    expect_error(
        &errors,
        DiagnosticId::NotStringBackwardName,
        &[("annotation", "@ radix backward")],
    );
}
