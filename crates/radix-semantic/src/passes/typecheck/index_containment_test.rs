//! One containment reader for literal, window and ranged-cell index evidence
//! (`index_containment`), and the failable `accipe` rule it feeds: a read whose
//! index provably stays inside the receiver needs no error sink, an authored
//! `⊥` handler on a declared-cell proof stays typed and its default is
//! recorded dead, and every symbolic or contradicted case keeps the ordinary
//! runtime contract.
//!
//! Fixtures use Latin spellings (bare source, no en lex pack). Assertions name
//! diagnostic identity only: issue slugs, argument pairs, and the dead-default
//! record. No rendered message text is matched.

use super::test_support;
use radix_diagnostics::DiagnosticArg;

/// A function over a `[8]` tensor whose body reads `tabula.accipe([ordo])`.
fn get_fn(cell: &str) -> String {
    format!(
        "functio lege(tensor<f32, [8]> tabula, {cell} ordo) → fractus {{\n    redde tabula.accipe([ordo])\n}}\n"
    )
}

/// The same read with an authored `⊥` default at the spot.
fn get_default_fn(cell: &str) -> String {
    format!(
        "functio lege(tensor<f32, [8]> tabula, {cell} ordo) → fractus {{\n    redde tabula.accipe([ordo]) ⊥ 0.0\n}}\n"
    )
}

fn unproven_count(source: &str) -> usize {
    let analysis = test_support::analyze_source_la(source);
    analysis
        .diagnostics
        .iter()
        .filter(|diag| {
            diag.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnprovenKernelIndex)
        })
        .count()
}

// --- a contained ranged cell proves its read -------------------------------

#[test]
fn a_contained_ranged_cell_get_needs_no_handler() {
    let _ = test_support::analyze_ok_la(&get_fn("exactus<i32, 0 ‥ 8>"));
}

#[test]
fn an_authored_handler_on_a_contained_ranged_get_stays_legal() {
    let result = test_support::analyze_source_la(&get_default_fn("exactus<i32, 0 ‥ 8>"));
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    // The declared-cell proof makes the whole failable body proven, so the
    // authored default is unreachable: recorded, never diagnosed.
    assert_eq!(result.dead_call_defaults.len(), 1);
}

#[test]
fn a_literal_in_range_get_with_a_handler_is_still_infallible() {
    let source = "functio lege(tensor<f32, [8]> tabula) → fractus {\n    redde tabula.accipe([3]) ⊥ 0.0\n}\n";
    test_support::assert_rejects_with_id_la(
        source,
        radix_diagnostics::DiagnosticId::CallDefaultOnInfallibleCall,
    );
}

#[test]
fn a_literal_out_of_range_get_is_still_reported_with_its_arguments() {
    let source =
        "functio lege(tensor<f32, [8]> tabula) → fractus {\n    redde tabula.accipe([8])\n}\n";
    test_support::assert_rejects_with_id_and_args_la(
        source,
        radix_diagnostics::DiagnosticId::IndexProvablyOutOfBounds,
        &[
            DiagnosticArg::new("index", "8"),
            DiagnosticArg::new("bound", "8"),
            DiagnosticArg::new("axis", "0"),
        ],
    );
}

// --- symbolic and contradicted cells keep the runtime contract --------------

#[test]
fn a_wider_ranged_cell_get_is_refused() {
    test_support::assert_rejects_with_id_la(
        &get_fn("exactus<i32, 0 ‥ 16>"),
        radix_diagnostics::DiagnosticId::IndexRangeNotContained,
    );
}

#[test]
fn a_negative_lo_ranged_cell_get_is_refused() {
    test_support::assert_rejects_with_id_la(
        &get_fn("exactus<i32, -1 ‥ 4>"),
        radix_diagnostics::DiagnosticId::IndexRangeNotContained,
    );
}

#[test]
fn an_inclusive_end_ranged_cell_get_at_bound_is_refused_with_arguments() {
    test_support::assert_rejects_with_id_and_args_la(
        &get_fn("exactus<i32, 0 … 8>"),
        radix_diagnostics::DiagnosticId::IndexRangeNotContained,
        &[
            DiagnosticArg::new("range", "0…8"),
            DiagnosticArg::new("bound", "8"),
            DiagnosticArg::new("axis", "0"),
        ],
    );
}

#[test]
fn a_not_contained_ranged_cell_get_with_a_handler_is_refused() {
    test_support::assert_rejects_with_id_la(
        &get_default_fn("exactus<i32, 0 ‥ 16>"),
        radix_diagnostics::DiagnosticId::IndexRangeNotContained,
    );
}

#[test]
fn a_witness_cell_on_another_axis_get_needs_a_handler() {
    let source = "functio lege<magnitudo B, magnitudo A>(tensor<f32, [A, 16]> tabula, exactus<i32, 0 ‥ B> ordo) → fractus {\n    redde tabula.accipe([[1, ordo]])\n}\n";
    test_support::assert_rejects_with_id_la(
        source,
        radix_diagnostics::DiagnosticId::FailableCallRequiresHandler,
    );
}

#[test]
fn a_kernel_binder_on_its_own_axis_stays_proven() {
    // The axis-ended range binder proves an index on its own axis.
    let source = r"
@ nucleum
functio k<magnitudo A>(tensor<f32, [A, 16]> src) → vacuum {
    itera ab 0‥A sit i {
        sit f32 v ← src[[i, 0]]
    }
}
";
    let analysis = test_support::analyze_source_la(source);
    assert!(
        analysis.diagnostics.iter().all(|diag| !diag.is_error()),
        "{:?}",
        analysis.diagnostics
    );
    assert_eq!(unproven_count(source), 0);
}

#[test]
fn a_kernel_binder_on_another_axis_warns() {
    let source = r"
@ nucleum
functio k<magnitudo B, magnitudo A>(tensor<f32, [A, 16]> src) → vacuum {
    itera ab 0‥B sit i {
        sit f32 v ← src[[i, 0]]
    }
}
";
    assert_eq!(unproven_count(source), 1);
}

#[test]
fn an_affine_binder_high_end_warns_in_a_kernel() {
    let source = r"
@ nucleum
functio k<magnitudo A>(tensor<f32, [A, 16]> src) → vacuum {
    itera ab 0‥A - 1 sit i {
        sit f32 v ← src[[i, 0]]
    }
}
";
    assert_eq!(unproven_count(source), 1);
}

// --- literal windows and coordinates are unchanged --------------------------

#[test]
fn a_window_beyond_the_extent_is_still_reported_with_its_arguments() {
    let source =
        "functio lege(tensor<f32, [4]> tabula) → vacuum {\n    sit _ fenestra ← tabula[2‥5]\n}\n";
    test_support::assert_rejects_with_id_and_args_la(
        source,
        radix_diagnostics::DiagnosticId::IndexProvablyOutOfBounds,
        &[
            DiagnosticArg::new("index", "[2, 4]"),
            DiagnosticArg::new("bound", "4"),
            DiagnosticArg::new("axis", "0"),
        ],
    );
}

#[test]
fn mixed_literal_and_ranged_cell_index_reports_literal_oob() {
    let source = "functio lege(tensor<f32, [8, 8]> tabula, exactus<signatus, 0 ‥ 8> ordo) → fractus {\n    redde tabula[[ordo, 9]]\n}\n";
    test_support::assert_rejects_with_id_and_args_la(
        source,
        radix_diagnostics::DiagnosticId::IndexProvablyOutOfBounds,
        &[
            DiagnosticArg::new("index", "9"),
            DiagnosticArg::new("bound", "8"),
            DiagnosticArg::new("axis", "1"),
        ],
    );
}

#[test]
fn negative_lo_symbolic_range_is_not_contained_and_refused_in_kernel() {
    use super::flow_range::{AxisIdentity, BoundKey, Endpoint, IntRange};
    use super::tensor_index::{Containment, ContainmentSource, declared_range_containment};
    use radix_lexer::Symbol;

    let axis = AxisIdentity::Param(Symbol(42));
    let range = IntRange {
        lo: Some(Endpoint::new(BoundKey::Const(-1), false)),
        hi: Some(Endpoint::new(BoundKey::Axis(axis.clone()), true)),
        extra_hi: Vec::new(),
    };
    assert_eq!(
        declared_range_containment(&range, &BoundKey::Axis(axis)),
        Containment::NotContained {
            lo: -1,
            hi: None,
            extent: None,
            source: ContainmentSource::DeclaredCell,
        }
    );

    let source = r"
@ nucleum
functio k<magnitudo A>(tensor<f32, [A]> src, exactus<i32, -1 ‥ A> idx) → vacuum {
    sit f32 v ← src[[idx]]
}
";
    test_support::assert_rejects_with_id_la(
        source,
        radix_diagnostics::DiagnosticId::IndexRangeNotContained,
    );
}

#[test]
fn negative_lo_symbolic_axis_scalar_index_is_refused_by_name() {
    let source = r"
@ nucleum
functio k<magnitudo A>(tensor<f32, [A]> src, exactus<i32, -1 ‥ A> idx) → vacuum {
    sit f32 v ← src[idx]
}
";
    test_support::assert_rejects_with_id_and_args_la(
        source,
        radix_diagnostics::DiagnosticId::IndexRangeNotContained,
        &[
            DiagnosticArg::new("range", "-1…∞"),
            DiagnosticArg::new("bound", "A"),
            DiagnosticArg::new("axis", "0"),
        ],
    );
    // The decisive classification is the error itself; the advisory warning is silent.
    assert_eq!(unproven_count(source), 0);
}

#[test]
fn negative_lo_symbolic_axis_host_scalar_index_is_refused_by_name() {
    let source = r"
functio k<magnitudo A>(tensor<f32, [A]> src, exactus<i32, -1 ‥ A> idx) → vacuum {
    sit f32 v ← src[idx]
}
";
    test_support::assert_rejects_with_id_la(
        source,
        radix_diagnostics::DiagnosticId::IndexRangeNotContained,
    );
}

#[test]
fn contained_witness_cell_on_its_own_symbolic_axis_needs_no_diagnostic() {
    let source = r"
@ nucleum
functio k<magnitudo A>(tensor<f32, [A]> src, exactus<i32, 0 ‥ A> idx) → vacuum {
    sit f32 v ← src[idx]
}
";
    let analysis = test_support::analyze_source_la(source);
    assert!(
        analysis.success(),
        "diagnostics: {:?}",
        analysis.diagnostics
    );
    assert_eq!(unproven_count(source), 0);
}

#[test]
fn a_different_witness_axis_on_a_symbolic_extent_stays_unproven() {
    let source = r"
@ nucleum
functio k<magnitudo A, magnitudo B>(tensor<f32, [A]> src, exactus<i32, 0 ‥ B> idx) → vacuum {
    sit f32 v ← src[idx]
}
";
    let analysis = test_support::analyze_source_la(source);
    assert!(
        analysis.diagnostics.iter().all(|diag| !diag.is_error()),
        "diagnostics: {:?}",
        analysis.diagnostics
    );
    assert_eq!(unproven_count(source), 1);
}

#[test]
fn negative_lo_kernel_scalar_index_with_literal_extent_is_refused_by_name() {
    let source = r"
@ nucleum
functio k(tensor<f32, [8]> src, exactus<i32, -1 ‥ 8> idx) → vacuum {
    sit f32 v ← src[idx]
}
";
    test_support::assert_rejects_with_id_la(
        source,
        radix_diagnostics::DiagnosticId::IndexRangeNotContained,
    );
}

#[test]
fn negative_lo_host_scalar_index_with_literal_extent_is_refused_by_name() {
    let source = r"
functio k(tensor<f32, [8]> src, exactus<i32, -1 ‥ 8> idx) → vacuum {
    sit f32 v ← src[idx]
}
";
    test_support::assert_rejects_with_id_la(
        source,
        radix_diagnostics::DiagnosticId::IndexRangeNotContained,
    );
}

#[test]
fn witness_cell_on_its_own_axis_proves_host_index_infallibly() {
    let source = "functio lege<magnitudo A>(tensor<f32, [A, 16]> tabula, exactus<signatus, 0 ‥ A> ordo) → fractus {\n    redde tabula[[ordo, 0]]\n}\n";
    let _ = test_support::analyze_ok_la(source);
}

#[test]
fn tensor_window_literal_out_of_bounds_is_reported() {
    for index in ["8", "-1"] {
        let source = format!(
            "functio lege(tensor<f32, [8, 4]> tabula) → vacuum {{\n    nota tabula[{index}]\n}}\n"
        );
        test_support::assert_rejects_with_id_la(
            &source,
            radix_diagnostics::DiagnosticId::IndexProvablyOutOfBounds,
        );
    }
}

#[test]
fn tensor_window_bounds_do_not_change_matrix_or_in_bounds_indices() {
    for (receiver, index) in [("tensor<f32, [8, 4]>", "7"), ("matrix<f32, [8, 4]>", "8")] {
        let source =
            format!("functio lege({receiver} tabula) → vacuum {{\n    nota tabula[{index}]\n}}\n");
        let result = test_support::analyze_source_la(&source);
        assert!(
            result.diagnostics.iter().all(|diag| diag.diagnostic_id
                != Some(radix_diagnostics::DiagnosticId::IndexProvablyOutOfBounds)),
            "{:?}",
            result.diagnostics
        );
    }
}

#[test]
fn contained_kernel_scalar_ranged_index_is_accepted_without_warning() {
    let source = r"
@ nucleum
functio k(tensor<f32, [8]> src, exactus<i32, 0 ‥ 8> idx) → vacuum {
    sit f32 v ← src[idx]
}
";
    let analysis = test_support::analyze_source_la(source);
    assert!(
        analysis.diagnostics.iter().all(|diag| !diag.is_error()),
        "{:?}",
        analysis.diagnostics
    );
    assert_eq!(unproven_count(source), 0);
}

#[test]
fn ranged_tensor_slots_are_checked_per_axis_on_reads_and_writes() {
    for (generics, shape, cell, bound) in [
        ("", "[4, 8]", "-1 ‥ 8", "8"),
        ("<magnitudo A>", "[4, A]", "-1 ‥ A", "A"),
    ] {
        for body in ["sit f32 v ← src[[0, idx]]", "src[[0, idx]] ← 1.0"] {
            let source = format!(
                "functio k{generics}(varia tensor<f32, {shape}> src, exactus<i32, {cell}> idx) → vacuum {{\n    {body}\n}}\n"
            );
            test_support::assert_rejects_with_id_and_args_la(
                &source,
                radix_diagnostics::DiagnosticId::IndexRangeNotContained,
                &[
                    DiagnosticArg::new("range", if bound == "8" { "-1…7" } else { "-1…∞" }),
                    DiagnosticArg::new("bound", bound),
                    DiagnosticArg::new("axis", "1"),
                ],
            );
        }
    }
}

#[test]
fn tensor_slot_windows_and_runtime_indices_remain_accepted() {
    let source = r"
functio k(varia tensor<f32, [4, 8]> src, i32 idx) → vacuum {
    sit _ window ← src[[0, 1‥4]]
    sit f32 v ← src[[0, idx]]
    src[[0, idx]] ← v
}
functio bounded(varia tensor<f32, [4, 8]> src, exactus<i32, 0 ‥ 8> idx) → vacuum {
    sit f32 v ← src[[0, idx]]
    src[[0, idx]] ← v
}
";
    let _ = test_support::analyze_ok_la(source);
}

#[test]
fn ranged_tensor_slot_beside_window_is_refused() {
    let source = r"
functio k(tensor<f32, [4, 8]> src, exactus<i32, -1 ‥ 8> idx) → vacuum {
    sit _ window ← src[[0‥2, idx]]
}
";
    test_support::assert_rejects_with_id_and_args_la(
        source,
        radix_diagnostics::DiagnosticId::IndexRangeNotContained,
        &[
            DiagnosticArg::new("range", "-1…7"),
            DiagnosticArg::new("bound", "8"),
            DiagnosticArg::new("axis", "1"),
        ],
    );
}

#[test]
fn ranged_tensor_slot_high_endpoint_is_checked_with_symbolic_neighbor() {
    let source = r"
functio k<magnitudo A>(tensor<f32, [A, 8]> src, exactus<i32, 0 … 8> idx) → vacuum {
    sit f32 v ← src[[0, idx]]
}
";
    test_support::assert_rejects_with_id_and_args_la(
        source,
        radix_diagnostics::DiagnosticId::IndexRangeNotContained,
        &[
            DiagnosticArg::new("range", "0…8"),
            DiagnosticArg::new("bound", "8"),
            DiagnosticArg::new("axis", "1"),
        ],
    );
}

#[test]
fn negative_symbolic_ranged_kernel_slot_write_is_refused() {
    let source = r"
@ nucleum
functio k<magnitudo A>(varia tensor<f32, [A]> dst, exactus<i32, -1 ‥ A> idx) → vacuum {
    dst[[idx]] ← 1.0
}
";
    test_support::assert_rejects_with_id_and_args_la(
        source,
        radix_diagnostics::DiagnosticId::IndexRangeNotContained,
        &[
            DiagnosticArg::new("range", "-1…∞"),
            DiagnosticArg::new("bound", "A"),
            DiagnosticArg::new("axis", "0"),
        ],
    );
}
