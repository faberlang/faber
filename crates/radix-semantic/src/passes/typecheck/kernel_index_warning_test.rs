//! The unproven-index warning inside a kernel (gpu-reset K11).
//!
//! Every case asserts the structured issue slug, never rendered prose.

use crate::test_support::analyze_source_la;
use crate::{SemanticErrorKind, WarningKind};

fn unproven_count(source: &str) -> usize {
    let analysis = analyze_source_la(source);
    let hits: Vec<_> = analysis
        .diagnostics
        .iter()
        .filter(|diag| {
            diag.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnprovenKernelIndex)
        })
        .collect();
    for hit in &hits {
        assert_eq!(
            hit.kind,
            SemanticErrorKind::Warning(WarningKind::UnprovenKernelIndex)
        );
        assert!(!hit.is_error(), "the index warning must never be an error");
    }
    hits.len()
}

#[test]
fn kernel_index_warning_fires_for_arithmetic_and_parameter_indexes() {
    let arithmetic = r"
@ nucleum
functio k(tensor<f32, [8]> src, tensor<f32, [8]> dst) → vacuum {
    itera ex src apud [i] filum lane sit v {
        dst[i + 1] ← v
    }
}
";
    assert_eq!(unproven_count(arithmetic), 1);
    let parameter = r"
@ nucleum
functio k(tensor<f32, [8]> src, signatus j) → f32 ∪ nihil {
    redde src[j]
}
";
    assert_eq!(unproven_count(parameter), 1);
}

#[test]
fn kernel_index_warning_is_silent_for_binders_and_in_range_literals() {
    let binder = r"
@ nucleum
functio k(tensor<f32, [8]> src, tensor<f32, [8]> dst) → vacuum {
    itera ex src apud [i] filum lane sit v {
        dst[i] ← v
    }
}
";
    assert_eq!(unproven_count(binder), 0);
    let rank_two = r"
@ nucleum
functio k<magnitudo H, magnitudo W>(tensor<f32, [H, W]> src, tensor<f32, [H, W]> dst) → vacuum {
    itera ex src apud [i, j] filum lane sit v {
        dst[[i, j]] ← v
    }
}
";
    assert_eq!(unproven_count(rank_two), 0);
    let literal = r"
@ nucleum
functio k(tensor<f32, [8]> src) → f32 ∪ nihil {
    redde src[3]
}
";
    assert_eq!(unproven_count(literal), 0);
}

#[test]
fn kernel_index_warning_proves_matching_reduction_coordinate_extents() {
    let source = r"
@ nucleum
functio dot<magnitudo N>(tensor<f32, [N]> a, tensor<f32, [N]> b, varia tensor<f32, [1]> out) → vacuum {
    out[0] ← reducta via summa ex a apud [i] filum lane sit x { redde x * b[i] }
}
";
    let analysis = analyze_source_la(source);
    assert!(
        analysis.diagnostics.iter().all(|diag| !diag.is_error()),
        "{:?}",
        analysis.diagnostics
    );
    assert_eq!(unproven_count(source), 0);
}

#[test]
fn kernel_index_warning_proves_a_range_binder_against_the_same_generic_extent() {
    let source = r"
@ nucleum
functio matmul<magnitudo M, magnitudo K, magnitudo N>(tensor<f32, [M, K]> left, tensor<f32, [K, N]> right, tensor<f32, [M, N]> output) → vacuum {
    itera ex output apud [i, j] filum lane sit cell {
        itera ab 0‥K sit k {
            sit f32 product ← left[[i, k]] * right[[k, j]]
        }
    }
}
";
    let analysis = analyze_source_la(source);
    assert!(
        analysis.diagnostics.iter().all(|diag| !diag.is_error()),
        "{:?}",
        analysis.diagnostics
    );
    assert_eq!(unproven_count(source), 0);
}

#[test]
fn kernel_index_warning_uses_finite_flattened_arithmetic_proofs() {
    let source = r"
@ nucleum
functio k(tensor<f32, [12]> src) → vacuum {
    itera ab 0‥4 sit node {
        itera ab 0‥3 sit component {
            sit f32 direct ← src[3 * node + component]
            sit i32 index ← 3 * node + component
            sit f32 indirect ← src[index]
            sit f32 one_past ← src[index + 1]
        }
    }
}
";
    let analysis = analyze_source_la(source);
    assert!(
        analysis.diagnostics.iter().all(|diag| !diag.is_error()),
        "{:?}",
        analysis.diagnostics
    );
    assert_eq!(unproven_count(source), 1);
}

#[test]
fn kernel_index_warning_keeps_a_different_generic_extent_unproven() {
    let source = r"
@ nucleum
functio k<magnitudo N, magnitudo K>(tensor<f32, [N]> src) → vacuum {
    itera ab 0‥K sit i {
        sit f32 value ← src[i]
    }
}
";
    assert_eq!(unproven_count(source), 1);
}

#[test]
fn kernel_index_warning_keeps_one_past_a_generic_extent_unproven() {
    let source = r"
@ nucleum
functio k<magnitudo K>(tensor<f32, [K]> src) → vacuum {
    itera ab 0‥K sit i {
        sit f32 value ← src[i + 1]
    }
}
";
    assert_eq!(unproven_count(source), 1);
}

#[test]
fn kernel_index_warning_keeps_a_mutated_range_binder_unproven() {
    let source = r"
@ nucleum
functio k<magnitudo K>(tensor<f32, [K]> src) → vacuum {
    itera ab 0‥K varia i {
        i ← K
        sit f32 value ← src[i]
    }
}
";
    assert_eq!(unproven_count(source), 1);
}

#[test]
fn kernel_index_warning_keeps_an_inclusive_generic_extent_unproven() {
    // Size parameters may be zero, in which case the inclusive loop reads src[0].
    let source = r"
@ nucleum
functio k<magnitudo K>(tensor<f32, [K]> src) → vacuum {
    itera ab 0…K sit i {
        sit f32 value ← src[i]
    }
}
";
    assert_eq!(unproven_count(source), 1);
}

#[test]
fn kernel_index_warning_keeps_mismatched_reduction_extents_unproven() {
    let source = r"
@ nucleum
functio dot<magnitudo N, magnitudo M>(tensor<f32, [N]> a, tensor<f32, [M]> b, varia tensor<f32, [1]> out) → vacuum {
    out[0] ← reducta via summa ex a apud [i] filum lane sit x { redde x * b[i] }
}
";
    let analysis = analyze_source_la(source);
    assert!(
        analysis.diagnostics.iter().all(|diag| !diag.is_error()),
        "{:?}",
        analysis.diagnostics
    );
    assert_eq!(unproven_count(source), 1);
}

#[test]
fn kernel_index_warning_accepts_a_shorter_iteration_extent() {
    let source = r"
@ nucleum
functio k(tensor<f32, [4]> small, tensor<f32, [8]> big) → vacuum {
    itera ex small apud [i] filum lane sit v {
        sit f32 value ← big[i]
    }
}
";
    assert_eq!(unproven_count(source), 0);
}

#[test]
fn kernel_index_warning_keeps_the_reverse_extent_mismatch_unproven() {
    let source = r"
@ nucleum
functio k<magnitudo Small, magnitudo Big>(tensor<f32, [Small]> small, tensor<f32, [Big]> big) → vacuum {
    itera ex big apud [i] filum lane sit v {
        sit f32 value ← small[i]
    }
}
";
    assert_eq!(unproven_count(source), 1);
}

#[test]
fn kernel_index_warning_keeps_unproven_runtime_index_on_concrete_extents() {
    let source = r"
@ nucleum
functio k(tensor<f32, [4]> small, tensor<f32, [8]> big, signatus j) → vacuum {
    itera ex big apud [i] filum lane sit v {
        sit f32 value ← small[j]
    }
}
";
    assert_eq!(unproven_count(source), 1);
}

#[test]
fn kernel_index_warning_is_silent_outside_a_kernel() {
    let source = r"
functio k(tensor<f32, [8]> src, signatus j) → f32 ∪ nihil {
    redde src[j]
}
";
    assert_eq!(unproven_count(source), 0);
}

#[test]
fn kernel_index_warning_is_silent_for_a_constant_index_in_range() {
    // A module constant, and a constant expression over one, are proven
    // exactly like the literal they fold to.
    for index in ["K", "K + 1", "[K]"] {
        let source = format!(
            r"
fixum signatus K = 2

@ nucleum
functio k(tensor<f32, [8]> src) → f32 ∪ nihil {{
    redde src[{index}]
}}
"
        );
        assert_eq!(unproven_count(&source), 0, "src[{index}]");
    }
    let local = r"
@ nucleum
functio k(tensor<f32, [8]> src) → f32 ∪ nihil {
    fixum signatus K = 2
    redde src[K]
}
";
    assert_eq!(unproven_count(local), 0, "a local compile-time constant");
}

#[test]
fn kernel_index_warning_proves_a_runtime_let_point_within_a_literal_extent() {
    // The value is still runtime state, but its checked initializer gives it a point range.
    let source = r"
@ nucleum
functio k(tensor<f32, [8]> src) → vacuum {
    sit signatus i ← 2
    sit f32 value ← src[i]
}
";
    assert_eq!(unproven_count(source), 0);
}

#[test]
fn kernel_index_warning_keeps_a_runtime_parameter_copy_unproven() {
    let source = r"
@ nucleum
functio k(tensor<f32, [8]> src, signatus j) → vacuum {
    sit signatus i ← j
    sit f32 value ← src[i]
}
";
    assert_eq!(unproven_count(source), 1);
}

#[test]
fn a_constant_index_out_of_range_is_refused_at_compile_time() {
    let source = r"
fixum signatus K = 8

@ nucleum
functio k(tensor<f32, [8]> src) → f32 ∪ nihil {
    redde src[K]
}
";
    let analysis = analyze_source_la(source);
    assert!(
        analysis.diagnostics.iter().any(|diag| diag.is_error()
            && diag.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::IndexProvablyOutOfBounds)),
        "{:?}",
        analysis.diagnostics
    );
    assert_eq!(unproven_count(source), 0);
}

#[test]
fn kernel_index_warning_is_silent_in_an_unsafe_tier_kernel() {
    // `@ nucleum intutus` drops the checks the checker cannot prove, so no
    // compare stays checked and the advisory would name a check it elides.
    let arithmetic = r"
@ nucleum intutus
functio k(tensor<f32, [8]> src, tensor<f32, [8]> dst) → vacuum {
    itera ex src apud [i] filum lane sit v {
        dst[i + 1] ← v
    }
}
";
    assert_eq!(unproven_count(arithmetic), 0);
    let parameter = r"
@ nucleum intutus
functio k(tensor<f32, [8]> src, signatus j) → f32 ∪ nihil {
    redde src[j]
}
";
    assert_eq!(unproven_count(parameter), 0);
}

#[test]
fn kernel_index_warning_survives_the_relaxed_tier() {
    // Only the unsafe tier elides index checks; `laxus` still checks them.
    let source = r"
@ nucleum laxus
functio k(tensor<f32, [8]> src, signatus j) → f32 ∪ nihil {
    redde src[j]
}
";
    assert_eq!(unproven_count(source), 1);
}
