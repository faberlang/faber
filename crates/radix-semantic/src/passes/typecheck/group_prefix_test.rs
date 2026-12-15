//! AC-5: a `thread group` collection head may bind a strict prefix of a ranked
//! tensor's coordinates (`1 ≤ G ≤ R`); zero and over-rank counts stay arity errors.
//!
//! Assertions are structured (`DiagnosticId`), never rendered prose.

use radix_diagnostics::DiagnosticId;
use radix_lexer::Span;

use crate::PassConfig;
use crate::test_support;
use radix_target::Target;

fn analyze(source: &str) -> test_support::AnalyzedFixture {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap();
    let config = PassConfig {
        locale_pack: Some(pack),
        ..PassConfig::for_target(Target::MirClif)
    };
    test_support::analyze_source_with_config(source, config)
}

fn arity_errors(result: &test_support::AnalyzedFixture) -> Vec<String> {
    result
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::ForLoopApudArityMismatch))
        .map(|d| {
            d.args
                .iter()
                .map(|a| format!("{}={}", a.name, a.value))
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect()
}

fn unproven_indexes(result: &test_support::AnalyzedFixture) -> Vec<Span> {
    result
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::UnprovenKernelIndex))
        .map(|d| d.span)
        .collect()
}

#[test]
fn group_head_binds_a_strict_prefix_of_a_ranked_tensor() {
    let result = analyze(
        "kernel work(tensor<f32, [2, 3, 4]> src, mut tensor<f32, [2, 3, 4]> dst) → void {\n    for from src at [i, j] thread group {\n        for from src at [k] thread lane {\n            dst[[i, j, k]] ← src[[i, j, k]]\n        }\n    }\n}",
    );
    assert!(
        arity_errors(&result).is_empty(),
        "strict prefix refused: {:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics.iter().any(|d| d.is_error()),
        "strict prefix head produced errors: {:?}",
        result.diagnostics
    );
}

#[test]
fn lane_head_binds_a_suffix_inside_a_strict_prefix_group() {
    let result = analyze(
        "kernel work(tensor<f32, [2, 4]> src, mut tensor<f32, [2, 4]> dst) → void {\n    for from src at [i] thread group {\n        for from src at [j] thread lane {\n            dst[[i, j]] ← src[[i, j]]\n        }\n    }\n}",
    );
    assert!(
        !result.diagnostics.iter().any(|d| d.is_error()),
        "suffix lane head produced errors: {:?}",
        result.diagnostics
    );
    // The prefix and the suffix bind each name their axes' extents, so the
    // store by both binders is proven in range.
    assert!(
        unproven_indexes(&result).is_empty(),
        "binders of a partial bind have no extents: {:?}",
        result.diagnostics
    );
}

#[test]
fn lane_reduce_binds_a_suffix_inside_a_strict_prefix_group() {
    let result = analyze(
        "kernel work(tensor<f32, [2, 4]> src, mut tensor<f32, [2, 4]> dst, mut tensor<f32, [2]> maxima) → void {\n    for from src at [i] thread group {\n        let f32 m ← reduce via max from src at [j] thread lane let v { return v }\n        maxima[[i]] ← m\n        for from src at [j] thread lane let v {\n            dst[[i, j]] ← v / m\n        }\n    }\n}",
    );
    assert!(
        arity_errors(&result).is_empty(),
        "suffix lane reduce refused: {:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics.iter().any(|d| d.is_error()),
        "suffix lane reduce produced errors: {:?}",
        result.diagnostics
    );
    assert!(
        unproven_indexes(&result).is_empty(),
        "suffix lane reduce left its indexes unproven: {:?}",
        result.diagnostics
    );
}

#[test]
fn lane_reduce_with_another_partial_count_stays_refused() {
    let result = analyze(
        "kernel work(tensor<f32, [2, 3, 4]> src, mut tensor<f32, [2]> maxima) → void {\n    for from src at [i] thread group {\n        let f32 m ← reduce via max from src at [j] thread lane let v { return v }\n        maxima[[i]] ← m\n    }\n}",
    );
    assert_eq!(
        arity_errors(&result),
        vec!["expected=3,actual=1".to_string()],
        "a one-coordinate reduce under a one-axis group names 1 of the 2 suffix axes"
    );
}

#[test]
fn lane_reduce_over_another_tensor_stays_refused() {
    let result = analyze(
        "kernel work(tensor<f32, [2, 4]> src, tensor<f32, [2, 4]> other, mut tensor<f32, [2]> maxima) → void {\n    for from src at [i] thread group {\n        let f32 m ← reduce via max from other at [j] thread lane let v { return v }\n        maxima[[i]] ← m\n    }\n}",
    );
    assert_eq!(
        arity_errors(&result),
        vec!["expected=2,actual=1".to_string()],
        "the suffix bind is admitted over the group's own source only"
    );
}

#[test]
fn lane_head_over_another_tensor_stays_refused() {
    let result = analyze(
        "kernel work(tensor<f32, [2, 4]> src, tensor<f32, [2, 4]> other, mut tensor<f32, [2, 4]> dst) → void {\n    for from src at [i] thread group {\n        for from other at [j] thread lane {\n            dst[[i, j]] ← other[[i, j]]\n        }\n    }\n}",
    );
    assert_eq!(
        arity_errors(&result),
        vec!["expected=2,actual=1".to_string()],
        "a same-type different tensor is not the group's source"
    );
}

#[test]
fn lane_head_with_another_partial_count_stays_refused() {
    let result = analyze(
        "kernel work(tensor<f32, [2, 3, 4]> src, mut tensor<f32, [2, 3, 4]> dst) → void {\n    for from src at [i] thread group {\n        for from src at [j] thread lane {\n            dst[[i, j, 0]] ← src[[i, j, 0]]\n        }\n    }\n}",
    );
    assert_eq!(
        arity_errors(&result),
        vec!["expected=3,actual=1".to_string()],
        "a one-coordinate lane under a one-axis group names 1 of the 2 suffix axes"
    );
}

#[test]
fn group_head_refuses_zero_and_over_rank_coordinates() {
    let zero = analyze(
        "kernel work(tensor<f32, [2, 4]> src, mut tensor<f32, [2, 4]> dst) → void {\n    for from src thread group let v {\n        dst[[0, 0]] ← v\n    }\n}",
    );
    assert_eq!(arity_errors(&zero), vec!["expected=2,actual=0".to_string()]);

    let over = analyze(
        "kernel work(tensor<f32, [2, 4]> src, mut tensor<f32, [2, 4]> dst) → void {\n    for from src at [i, j, k] thread group let v {\n        dst[[0, 0]] ← v\n    }\n}",
    );
    assert_eq!(arity_errors(&over), vec!["expected=2,actual=3".to_string()]);
}

#[test]
fn ordinary_head_still_requires_the_full_rank() {
    let result = analyze(
        "kernel work(tensor<f32, [2, 4]> src, mut tensor<f32, [2, 4]> dst) → void {\n    for from src at [i] {\n        dst[[i, i]] ← src[[i, i]]\n    }\n}",
    );
    assert_eq!(
        arity_errors(&result),
        vec!["expected=2,actual=1".to_string()]
    );
}
