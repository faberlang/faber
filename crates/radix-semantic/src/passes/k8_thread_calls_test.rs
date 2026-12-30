//! K8 look-through of same-module synchronous helper calls (gpu-reset rule 12.7).
//!
//! A call inside a `filum` body (or a reduction term) to a private `@ nucleum` helper or an
//! ordinary function is analysed as if inlined: the helper's tensor parameters take the
//! argument storage, its coordinate parameters take the argument coordinates,
//! and its reads and writes meet the rules of the enclosing body. Anything
//! the analysis cannot see through keeps the named decline.

use crate::test_support::{
    AnalyzedFixture, analyze_source_la, analyze_source_with_config_la, assert_accepts_la,
    assert_rejects_with_id_la,
};
use radix_target::Target;
use std::fmt::Write;

const GRID: &str = "tensor<f32, [4]>";

fn accepted(source: &str) {
    let result = analyze_source_la(source);
    assert!(result.success(), "{:?}", result.diagnostics);
}

fn inferred_helpers(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.infer_kernel_helpers = true;
    analyze_source_with_config_la(source, config)
}

fn accepted_with_inferred_helpers(source: &str) {
    let result = inferred_helpers(source);
    assert!(result.success(), "{:?}", result.diagnostics);
}

fn rejected_with_inferred_helpers(source: &str, reason: &str) {
    let result = inferred_helpers(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(
        errors.iter().any(|diagnostic| diagnostic.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)),
        "missing independence rejection: {errors:?}"
    );
    assert!(
        errors.iter().any(|diagnostic| {
            diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "reason" && arg.value == reason)
        }),
        "missing reason {reason}: {errors:?}"
    );
}

fn rejected(source: &str, reason: &str) {
    let result = analyze_source_la(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(!errors.is_empty(), "body unexpectedly certified");
    assert!(
        errors
            .iter()
            .all(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)),
        "not independence errors: {errors:?}"
    );
    assert!(
        errors.iter().any(|d| d
            .args
            .iter()
            .any(|arg| arg.name == "reason" && arg.value == reason)),
        "missing reason {reason}: {errors:?}"
    );
}

/// A public kernel whose `filum` body is `statement`; `out` is written, `src`
/// drives the loop, `value` is the element.
fn kernel(helpers: &str, statement: &str) -> String {
    format!(
        r"{helpers}
@ nucleum
@ publica
functio k(in {GRID} out, de {GRID} src) → vacuum {{
    itera ex src apud [i] filum lane sit value {{
        {statement}
    }}
}}
"
    )
}

// =============================================================================
// Writes and reads through a helper
// =============================================================================

const STORE: &str = r"
@ nucleum
functio store(varia tensor<f32, [4]> target, i32 at, f32 v) → vacuum {
    target[at] ← v
}
";

#[test]
fn helper_writing_through_a_mut_param_at_the_loop_coordinate_is_accepted() {
    accepted(&kernel(STORE, "store(varia out, i, value + 1.0)"));
}

#[test]
fn helper_scalar_value_arguments_and_returns_are_accepted() {
    accepted(&kernel(
        r"
@ nucleum
functio twice(f32 x) → f32 { redde x * 2.0 }
",
        "out[i] ← twice(value)",
    ));
}

#[test]
fn helper_reading_a_neighbour_of_the_written_tensor_is_rejected() {
    let peek = r"
@ nucleum
functio peek(de tensor<f32, [4]> t, i32 at) → f32 { redde t[at + 1] }
";
    rejected(
        &kernel(peek, "out[i] ← peek(out, i)"),
        "written_storage_neighbor_read",
    );
}

#[test]
fn helper_reading_a_neighbour_of_an_unwritten_tensor_is_accepted() {
    let peek = r"
@ nucleum
functio peek(de tensor<f32, [4]> t, i32 at) → f32 { redde t[at + 1] }
";
    accepted(&kernel(peek, "out[i] ← peek(src, i)"));
}

#[test]
fn helper_reading_the_written_tensor_at_the_own_coordinate_is_accepted() {
    let read = r"
@ nucleum
functio read(de tensor<f32, [4]> t, i32 at) → f32 { redde t[at] }
";
    accepted(&kernel(read, "out[i] ← read(out, i) + value"));
}

#[test]
fn helper_writing_at_another_coordinate_is_rejected() {
    let poke = r"
@ nucleum
functio poke(varia tensor<f32, [4]> target, f32 v) → vacuum { target[0] ← v }
";
    rejected(
        &kernel(poke, "poke(varia out, value)"),
        "write_not_own_coordinate",
    );
    // A coordinate the analysis cannot map is not the own coordinate.
    let non_affine = r"
@ nucleum
functio poke(varia tensor<f32, [4]> target, i32 at, f32 v) → vacuum { target[at * at] ← v }
";
    rejected(
        &kernel(non_affine, "poke(varia out, i, value)"),
        "write_not_own_coordinate",
    );
    // An injective lane-invariant offset through a helper is accepted.
    let shifted = r"
@ nucleum
functio poke(varia tensor<f32, [4]> target, i32 at, f32 v) → vacuum { target[at + 1] ← v }
";
    accepted(&kernel(shifted, "poke(varia out, i, value)"));
}

#[test]
fn helper_argument_that_is_not_the_loop_coordinate_is_not_an_own_write() {
    rejected(
        &kernel(STORE, "store(varia out, 0, value)"),
        "write_not_own_coordinate",
    );
}

#[test]
fn two_mut_params_given_one_tensor_are_a_borrow_error_not_an_independence_one() {
    let both = r"
@ nucleum
functio both(varia tensor<f32, [4]> left, varia tensor<f32, [4]> right, i32 at) → vacuum {
    left[at] ← 1.0
    right[at] ← 2.0
}
";
    let result = analyze_source_la(&kernel(both, "both(varia out, varia out, i)"));
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(
        errors.iter().any(|d| {
            matches!(
                d.diagnostic_id,
                Some(
                    radix_diagnostics::DiagnosticId::MutableBorrowConflict
                        | radix_diagnostics::DiagnosticId::SharedBorrowConflict
                )
            )
        }),
        "{errors:?}"
    );
    assert!(
        errors
            .iter()
            .all(|d| d.diagnostic_id
                != Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)),
        "borrow owns the overlap: {errors:?}"
    );
}

#[test]
fn helper_reading_a_neighbour_through_an_alias_argument_is_rejected() {
    let peek = r"
@ nucleum
functio peek(de tensor<f32, [4]> t, i32 at) → f32 { redde t[at + 1] }
";
    let source = kernel(peek, "out[i] ← peek(alias, i)").replace(
        "    itera ex src",
        &format!("    varia {GRID} alias ← out\n    itera ex src"),
    );
    rejected(&source, "written_storage_neighbor_read");
}

#[test]
fn helper_local_alias_of_a_parameter_keeps_the_parameter_storage() {
    let aliased = r"
@ nucleum
functio peek(de tensor<f32, [4]> t, i32 at) → f32 {
    sit tensor<f32, [4]> view ← t
    redde view[at + 1]
}
";
    rejected(
        &kernel(aliased, "out[i] ← peek(out, i)"),
        "written_storage_neighbor_read",
    );
    accepted(&kernel(aliased, "out[i] ← peek(src, i)"));
}

#[test]
fn mut_helper_param_and_unmarked_reader_param_follow_the_caller_roots() {
    // Reading A: an unmarked helper parameter is a shared read-only view, so
    // only the `mut` (`in`) one is written. A `mut` caller parameter never
    // overlaps an unmarked one, so the write and the neighbour read are
    // independent; the helper's write still meets the neighbour-read rule.
    let copy = r"
@ nucleum
functio copy(varia tensor<f32, [4]> to, tensor<f32, [4]> from, i32 at) → vacuum {
    to[at] ← from[at + 1]
}
";
    accepted(&kernel(copy, "copy(varia out, src, i)"));
    // Reading the written parameter's own neighbour through the helper's
    // other parameter would need the same storage twice, which the call-site
    // borrow rule owns; the helper reading its own `mut` parameter does not.
    let self_read = r"
@ nucleum
functio shift(varia tensor<f32, [4]> to, i32 at) → vacuum {
    to[at] ← to[at + 1]
}
";
    rejected(
        &kernel(self_read, "shift(varia out, i)"),
        "written_storage_neighbor_read",
    );
}

#[test]
fn unmarked_helper_param_cannot_be_written() {
    // The old scenario (a helper writing an unmarked parameter) is impossible
    // by construction under reading A: it is rejected at the helper itself.
    let copy = r"
@ nucleum
functio copy(tensor<f32, [4]> to, tensor<f32, [4]> from, i32 at) → vacuum {
    to[at] ← from[at + 1]
}
";
    assert_rejects_with_id_la(
        &kernel(copy, "copy(out, src, i)"),
        radix_diagnostics::DiagnosticId::AssignToNonmutTensorParam,
    );
}

#[test]
fn a_write_and_a_neighbour_read_in_two_helper_calls_are_rejected() {
    let peek = r"
@ nucleum
functio peek(de tensor<f32, [4]> t, i32 at) → f32 { redde t[at + 1] }
";
    let both = format!("{STORE}{peek}");
    rejected(
        &kernel(
            &both,
            "store(varia out, i, value)\n        sit f32 next ← peek(out, i)",
        ),
        "written_storage_neighbor_read",
    );
}

// =============================================================================
// Helper-local counted reads in a lane-owned row
//
// A serial counted loop inside a read-only helper reads `keys[[r, q, j]]`
// under a `[r, q]` lane: the leading axes name the lane's own row (the row
// the caller's `keys[[r, q, 2]]` write certifies) and `j` is a helper-local
// serial binder the frame cannot map to a caller coordinate.
// =============================================================================

fn counted_row_kernel(helpers: &str, prelude: &str, statement: &str) -> String {
    format!(
        r"{helpers}
@ nucleum
@ publica
functio select_row(in tensor<i32, [2, 3, 4]> keys, in tensor<i32, [2, 3]> out) → vacuum {{
    {prelude}
    itera ex out apud [r, q] filum lane sit value {{
        {statement}
    }}
}}
"
    )
}

fn counted_read_helper(read: &str) -> String {
    format!(
        r"
@ nucleum
functio read_cell(de tensor<i32, [2, 3, 4]> keys, i32 r, i32 q) → i32 {{
    adfirma r ∈ 0 … 1 et q ∈ 0 … 2
    varia i32 found ← 0
    itera ab 0‥4 sit j {{
        found ← keys[[{read}]]
    }}
    redde found
}}
"
    )
}

const COUNTED_ROW_STATEMENT: &str = "sit i32 result ← read_cell(keys, r, q)\n        keys[[r, q, 2]] ← result\n        out[[r, q]] ← result";

#[test]
fn helper_local_counted_read_matches_inlined_read() {
    // Through the helper: `j` is absent from the call frame, so the read
    // mapping must preserve the serial suffix beside `[r, q]`.
    accepted(&counted_row_kernel(
        &counted_read_helper("r, q, j"),
        "",
        COUNTED_ROW_STATEMENT,
    ));
    // Inlined in the caller, the same serial loop reads the same row.
    accepted(&counted_row_kernel(
        "",
        "",
        "varia i32 result ← 0\n        itera ab 0‥4 sit j { result ← keys[[r, q, j]] }\n        keys[[r, q, 2]] ← result\n        out[[r, q]] ← result",
    ));
}

#[test]
fn helper_local_counted_read_with_shifted_prefix_is_rejected() {
    // Preserving `j` must not rescue a shifted leading axis: `[r + 1, q]`
    // is another lane's row, not the certified `[r, q]` prefix.
    rejected(
        &counted_row_kernel(
            &counted_read_helper("r + 1, q, j"),
            "",
            COUNTED_ROW_STATEMENT,
        ),
        "written_storage_neighbor_read",
    );
}

#[test]
fn helper_local_counted_read_with_foreign_prefix_is_rejected() {
    // A swapped leading prefix names a foreign row order, and a constant
    // leading axis names one fixed row for every lane; neither is the
    // certified `[r, q]` prefix, however the counted suffix is preserved.
    rejected(
        &counted_row_kernel(&counted_read_helper("q, r, j"), "", COUNTED_ROW_STATEMENT),
        "written_storage_neighbor_read",
    );
    rejected(
        &counted_row_kernel(&counted_read_helper("0, q, j"), "", COUNTED_ROW_STATEMENT),
        "written_storage_neighbor_read",
    );
}

#[test]
fn helper_local_counted_read_from_unknown_storage_is_rejected() {
    // An `own` parameter gets no storage root, so the helper read cannot
    // be placed in (or out of) a written row, however its counted suffix
    // would map.
    rejected(
        &format!(
            r"{}
@ nucleum
@ publica
functio select_row(own tensor<i32, [2, 3, 4]> keys, in tensor<i32, [2, 3]> out) → vacuum {{
    itera ex out apud [r, q] filum lane sit value {{
        sit i32 result ← read_cell(keys, r, q)
        out[[r, q]] ← result
    }}
}}
",
            counted_read_helper("r, q, j")
        ),
        "unknown_read_storage_identity",
    );
}

#[test]
fn helper_local_counted_read_used_as_loop_bound_is_rejected() {
    // The bound read keeps the stricter rule: a counted-loop bound selects
    // lane control flow, so even the certified cell `keys[[r, q, 2]]` may
    // not be read from written storage to bound the helper's loop,
    // although the body's counted read on its own is preserved.
    let bound_helper = r"
@ nucleum
functio read_cell(de tensor<i32, [2, 3, 4]> keys, i32 r, i32 q) → i32 {
    adfirma r ∈ 0 … 1 et q ∈ 0 … 2
    varia i32 found ← 0
    itera ab 0‥keys[[r, q, 2]] sit j {
        found ← keys[[r, q, j]]
    }
    redde found
}
";
    rejected(
        &counted_row_kernel(bound_helper, "", COUNTED_ROW_STATEMENT),
        "written_storage_neighbor_read",
    );
}

#[test]
fn helper_local_counted_read_with_unmapped_parameter_is_rejected() {
    // A parameter whose argument has no coordinate (`r * r`, or the lane
    // element `value`) stays unknown: preserving the serial suffix must
    // not manufacture a leading prefix for it.
    let helper = counted_read_helper("r, q, j");
    rejected(
        &counted_row_kernel(
            &helper,
            "",
            "sit i32 result ← read_cell(keys, r * r, q)\n        keys[[r, q, 2]] ← result\n        out[[r, q]] ← result",
        ),
        "written_storage_neighbor_read",
    );
    rejected(
        &counted_row_kernel(
            &helper,
            "",
            "sit i32 result ← read_cell(keys, value, q)\n        keys[[r, q, 2]] ← result\n        out[[r, q]] ← result",
        ),
        "written_storage_neighbor_read",
    );
}

// =============================================================================
// Depth, recursion and the callees that stay declined
// =============================================================================

#[test]
fn nested_helper_calls_are_accepted() {
    let nested = format!(
        "{STORE}
@ nucleum
functio outer(varia tensor<f32, [4]> target, i32 at, f32 v) → vacuum {{
    store(varia target, at, v + 1.0)
}}
"
    );
    accepted(&kernel(&nested, "outer(varia out, i, value)"));
}

#[test]
fn nested_helper_that_writes_elsewhere_is_rejected() {
    let nested = format!(
        "{STORE}
@ nucleum
functio outer(varia tensor<f32, [4]> target, f32 v) → vacuum {{
    store(varia target, 0, v)
}}
"
    );
    rejected(
        &kernel(&nested, "outer(varia out, value)"),
        "write_not_own_coordinate",
    );
}

#[test]
fn direct_recursion_is_declined_by_name() {
    let spin = r"
functio spin(f32 x) → f32 { redde spin(x) }
";
    rejected_with_inferred_helpers(&kernel(spin, "out[i] ← spin(value)"), "recursive_call");
}

#[test]
fn mutual_recursion_is_declined_by_name() {
    let pingpong = r"
functio ping(f32 x) → f32 { redde pong(x) }
functio pong(f32 x) → f32 { redde ping(x) }
";
    rejected_with_inferred_helpers(&kernel(pingpong, "out[i] ← ping(value)"), "recursive_call");
}

#[test]
fn chain_past_the_inline_depth_is_declined_by_name() {
    let mut helpers = String::from("@ nucleum\nfunctio h0(f32 x) → f32 { redde x }\n");
    for level in 1..=9 {
        writeln!(
            helpers,
            "@ nucleum\nfunctio h{level}(f32 x) → f32 {{ redde h{}(x) }}",
            level - 1
        )
        .expect("write to a string");
    }
    accepted(&kernel(&helpers, "out[i] ← h7(value)"));
    rejected(
        &kernel(&helpers, "out[i] ← h9(value)"),
        "inline_depth_exceeded",
    );
}

#[test]
fn ordinary_function_call_is_inlined_when_its_body_is_pure() {
    let helper = r"
functio host(f32 x) → f32 { redde x }
";
    accepted_with_inferred_helpers(&kernel(helper, "out[i] ← host(value)"));
}

#[test]
fn two_level_ordinary_pure_helper_calls_are_accepted() {
    let helpers = r"
functio leaf(f32 x) → f32 { redde x * 1.25 }
functio affine(f32 x) → f32 { redde leaf(x) + 0.1 }
";
    accepted_with_inferred_helpers(&kernel(helpers, "out[i] ← affine(value)"));
}

#[test]
fn ordinary_helper_that_prints_in_filum_is_declined() {
    let helper = r"
functio host_effect(f32 x) → f32 {
    nota x
    redde x
}
";
    rejected_with_inferred_helpers(
        &kernel(helper, "out[i] ← host_effect(value)"),
        "unproved_call_effect",
    );
}

#[test]
fn transitive_host_effect_in_a_lane_is_declined() {
    let helpers = r"
functio noisy(f32 x) → f32 { nota x redde x }
functio wrapper(f32 x) → f32 { redde noisy(x) }
";
    rejected_with_inferred_helpers(
        &kernel(helpers, "out[i] ← wrapper(value)"),
        "unproved_call_effect",
    );
}

#[test]
fn ordinary_helper_writing_a_tensor_parameter_outside_the_lane_is_declined() {
    let helper = r"
functio poke(varia tensor<f32, [4]> target, f32 value) → vacuum {
    target[0] ← value
}
";
    rejected_with_inferred_helpers(
        &kernel(helper, "poke(varia out, value)"),
        "write_not_own_coordinate",
    );
}

#[test]
fn public_kernel_call_is_looked_through() {
    // Rule 12.7 (extended 2026-10-04): a public kernel called from a kernel is
    // just a call; its body is analysed as inlined.
    let public = r"
@ nucleum
@ publica
functio shown(f32 x) → f32 { redde x }
";
    accepted(&kernel(public, "out[i] ← shown(value)"));
}

#[test]
fn helper_with_a_host_call_inside_is_declined_at_the_effect() {
    let leaky = r"
functio host_effect(f32 x) → f32 {
    nota x
    redde x
}
@ nucleum
functio leaky(f32 x) → f32 { redde host_effect(x) }
";
    rejected_with_inferred_helpers(
        &kernel(leaky, "out[i] ← leaky(value)"),
        "unproved_call_effect",
    );
}

#[test]
fn non_thread_lockstep_inside_lane_is_declined() {
    rejected(
        r"
@ nucleum
@ publica
functio k(in tensor<f32, [4]> out, de tensor<f32, [4]> src, de tensor<f32, [4]> other) → vacuum {
    itera ex src apud [i] filum lane sit value {
        itera ex src cum other apud [j] sit a cum b { out[i] ← a + b }
    }
}
",
        "unproved_loop_form",
    );
}

#[test]
fn aliased_lockstep_sources_inside_lane_are_declined() {
    rejected(
        &kernel(
            "",
            "itera ex src cum src apud [j] sit a cum b { out[i] ← a + b }",
        ),
        "source_alias",
    );
}

#[test]
fn helper_with_a_parallel_loop_is_declined() {
    let looped = r"
@ nucleum
functio sweep(varia tensor<f32, [4]> target) → vacuum {
    itera ex target apud [j] filum lane sit cell { target[j] ← cell }
}
";
    rejected(&kernel(looped, "sweep(varia out)"), "unproved_loop_form");
}

// =============================================================================
// Callee locals
// =============================================================================

#[test]
fn helper_locals_are_iteration_local() {
    accepted(&kernel(
        r"
@ nucleum
functio ramp(f32 x) → f32 {
    varia f32 acc ← x
    acc ← acc + 1.0
    acc ← acc * 2.0
    redde acc
}
",
        "out[i] ← ramp(value)",
    ));
}

#[test]
fn helper_reassigning_a_tensor_parameter_is_declined() {
    let swap = r"
@ nucleum
functio swap(varia tensor<f32, [4]> target, de tensor<f32, [4]> other) → vacuum {
    target ← other
}
";
    let result = analyze_source_la(&kernel(swap, "swap(varia out, src)"));
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(
        errors.iter().any(|d| {
            d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)
                && d.args
                    .iter()
                    .any(|arg| arg.name == "reason" && arg.value == "outer_local_mutation")
        }),
        "{errors:?}"
    );
}

// =============================================================================
// Reduction terms
// =============================================================================

const SQUARE: &str = r"
@ nucleum
functio square(f32 x) → f32 { redde x * x }
";

#[test]
fn reduction_term_may_call_a_pure_private_helper() {
    assert_accepts_la(&format!(
        r"{SQUARE}
@ nucleum
functio k(tensor<f32, [32]> xs) → f32 {{
    redde reducta via summa ex xs apud [i] filum lane sit s {{ redde square(s) }}
}}
"
    ));
    assert_accepts_la(&format!(
        r"{SQUARE}
@ nucleum
functio k(tensor<f32, [4]> xs) → f32 {{
    redde reducta via summa ex xs apud [i] sit s {{ redde square(s) }}
}}
"
    ));
}

#[test]
fn reduction_term_may_call_a_helper_that_calls_a_helper() {
    assert_accepts_la(&format!(
        r"{SQUARE}
@ nucleum
functio speed(f32 x) → f32 {{ redde square(x) + 1.0 }}
@ nucleum
functio k(tensor<f32, [32]> xs) → f32 {{
    redde reducta via summa ex xs apud [i] filum lane sit s {{ redde speed(s) }}
}}
"
    ));
}

#[test]
fn reduction_term_helper_that_writes_is_rejected() {
    let result = analyze_source_la(
        r"
@ nucleum
functio dirty(varia tensor<f32, [32]> t, f32 x) → f32 {
    t[0] ← x
    redde x
}
@ nucleum
functio k(varia tensor<f32, [32]> xs) → f32 {
    redde reducta via summa ex xs apud [i] filum lane sit s { redde dirty(varia xs, s) }
}
",
    );
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(
        errors.iter().any(|d| d.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ReductionBodyEffect)
            && d.args
                .iter()
                .any(|arg| arg.name == "reason" && arg.value == "captured_mut_host")),
        "{errors:?}"
    );
}

#[test]
fn reduction_term_helper_with_a_host_call_inside_is_rejected() {
    let result = analyze_source_la(
        r"
functio host(f32 x) → vacuum { nota x }
@ nucleum
functio leaky(f32 x) → f32 { host(x)
    redde x }
@ nucleum
functio k(tensor<f32, [32]> xs) → f32 {
    redde reducta via summa ex xs apud [i] filum lane sit s { redde leaky(s) }
}
",
    );
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(
        errors
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ReductionBodyEffect)),
        "{errors:?}"
    );
}

// =============================================================================
// What a call outside the loop can disturb
// =============================================================================

fn host_function(statements: &str) -> String {
    format!(
        r"
functio log(f32 x) → vacuum {{ }}
functio log_grid(de {GRID} t) → vacuum {{ }}
genus Counter {{
    varia i32 count
    functio bump() → vacuum {{ ego.count ← ego.count + 1 }}
}}
functio kernel(in {GRID} out, de {GRID} src) → vacuum {{
    varia {GRID} scratch ← tf32[4] {{}}
    varia Counter counter ← Counter {{ count = 0 }}
    {statements}
    itera ex src apud [i] filum lane sit value {{
        out[i] ← value
    }}
}}
incipit {{
}}"
    )
}

#[test]
fn host_call_before_the_loop_keeps_parameter_roots() {
    accepted(&host_function("log(1.0)"));
    // Only the argument's own storage is in reach of the call.
    accepted(&host_function("log_grid(scratch)"));
}

#[test]
fn inert_helper_call_before_the_loop_keeps_parameter_roots() {
    let total = r"
@ nucleum
functio total(de tensor<f32, [4]> t) → f32 { redde t[0] }
";
    for argument in ["src", "out"] {
        accepted(&kernel(total, "out[i] ← value + z").replace(
            "    itera ex src",
            &format!("    sit f32 z ← total({argument})\n    itera ex src"),
        ));
    }
}

#[test]
fn host_call_taking_the_written_parameter_is_proved_inert() {
    accepted(&host_function("log_grid(out)"));
}

#[test]
fn opaque_effect_before_the_loop_still_poisons_the_function() {
    rejected(&host_function("counter.bump()"), "unknown_storage_identity");
}

// =============================================================================
// Register-class components and views
// =============================================================================

#[test]
fn lane_store_on_an_outer_vector_local_is_outer_local_mutation() {
    rejected(
        r"
functio k(de tensor<vector<f32, magnitudo 4>, [4]> state, varia tensor<f32, [4]> out) → vacuum {
    varia vector<f32, magnitudo 4> acc ← state[0]
    itera ex state apud [i] filum lane sit c {
        acc[0] ← c[0]
        out[i] ← acc[0]
    }
}
incipit {
}",
        "outer_local_mutation",
    );
}

#[test]
fn vector_tensor_written_in_place_still_rejects_neighbour_reads() {
    rejected(
        r"
functio k(varia tensor<vector<f32, magnitudo 4>, [4]> state) → vacuum {
    itera ex state apud [i] filum lane sit c {
        state[i] ← state[i + 1]
    }
}
incipit {
}",
        "written_storage_neighbor_read",
    );
}

/// Unmarked tensor parameters: a shifted view needs a plain tensor receiver.
fn view_kernel(statement: &str) -> String {
    format!(
        r"
functio k(in {GRID} out, {GRID} src) → vacuum {{
    itera ex src apud [i] filum lane sit value {{
        {statement}
    }}
}}
incipit {{
}}"
    )
}

#[test]
fn edge_view_of_an_unwritten_tensor_is_accepted() {
    accepted(&view_kernel(
        "sit tensor<f32, [4]> west ← src.disloco([1]).limes<via clampa>()\n        out[i] ← west[i] + value",
    ));
    accepted(
        r"
functio k(varia tensor<f32, [4]> out, tensor<f32, [4]> src) → vacuum {
    sit tensor<f32, [4]> west ← src.disloco([1]).limes<via reflexa>()
    itera ex src apud [i] filum lane sit value {
        out[i] ← west[i] + value
    }
}
incipit {
}",
    );
}

#[test]
fn edge_view_of_the_written_tensor_is_rejected() {
    // The written parameter is `mut` (reading A), so the K8 check, not the
    // unmarked-write error, judges the view that reaches the written tensor.
    rejected(
        r"
functio k(varia tensor<f32, [4]> out, tensor<f32, [4]> src) → vacuum {
    varia tensor<f32, [4]> alias ← out
    sit tensor<f32, [4]> west ← alias.disloco([1]).limes<via clampa>()
    itera ex src apud [i] filum lane sit value {
        out[i] ← west[i] + value
    }
}
incipit {
}",
        "written_storage_neighbor_read",
    );
}

// =============================================================================
// A helper with a `⇥ text` error channel (KTHROW, ruling 2026-10-08)
// =============================================================================

const FAILABLE: &str = r"
@ nucleum
functio h(f32 x) → f32 ⇥ textus {
    si x ≺ 0.0 {
        iace 'negative'
    }
    redde x
}
";

/// A public kernel that can itself fail, so a failable helper call
/// propagates through its own `⇥ text`.
fn failable_kernel(helpers: &str, statement: &str) -> String {
    kernel(helpers, statement).replace("→ vacuum {", "→ vacuum ⇥ textus {")
}

#[test]
fn failable_helper_is_admitted_in_a_lane_body() {
    accepted(&failable_kernel(FAILABLE, "out[i] ← h(value)"));
}

#[test]
fn failable_helper_without_a_failing_caller_stays_a_named_error() {
    // The failure has no handler in the lane body and the kernel cannot
    // propagate it: it must not disappear.
    assert_rejects_with_id_la(
        &kernel(FAILABLE, "out[i] ← h(value)"),
        radix_diagnostics::DiagnosticId::FailableCallRequiresHandler,
    );
}

#[test]
fn failable_helper_is_still_held_to_the_independence_rules() {
    let peek = r"
@ nucleum
functio peek(de tensor<f32, [4]> t, i32 at) → f32 ⇥ textus {
    si at ≺ 0 {
        iace 'negative'
    }
    redde t[at + 1]
}
";
    rejected(
        &failable_kernel(peek, "out[i] ← peek(out, i)"),
        "written_storage_neighbor_read",
    );
}

#[test]
fn lane_local_vector_literal_conversion_is_independent() {
    accepted(&kernel(
        "",
        "sit vector<f32, [3]> v ↤ [value, value + 1.0, value + 2.0]\n        out[i] ← v ⋅ v",
    ));
}

#[test]
fn lane_rank_two_lockstep_reduction_analyzes() {
    accepted(
        r"
@ nucleum
@ publica
functio k(de tensor<f32, [2, 3]> a, de tensor<f32, [2, 3]> b, in tensor<f32, [1]> out) → vacuum {
    out[0] ← reducta via summa ex a cum b apud [i, j] filum lane sit x cum y { redde x * y }
}
",
    );
}

#[test]
fn vector_literal_does_not_hide_neighbor_reads() {
    rejected(
        &kernel(
            "",
            "sit vector<f32, [3]> v ↤ [value, value, out[i + 1]]\n        out[i] ← v[0]",
        ),
        "written_storage_neighbor_read",
    );
}

#[test]
fn lane_conversion_to_storage_is_still_unproved() {
    rejected(
        &kernel("", "out[i] ↤ \"5\" ⊥ 0.0"),
        "unproved_conversion_effect",
    );
}

#[test]
fn lane_lockstep_shape_mismatch_is_rejected() {
    assert_rejects_with_id_la(
        r"
@ nucleum
functio k(de tensor<f32, [2, 3]> a, de tensor<f32, [2, 4]> b, in tensor<f32, [1]> out) → vacuum {
    out[0] ← reducta via summa ex a cum b apud [i, j] filum lane sit x cum y { redde x * y }
}
",
        radix_diagnostics::DiagnosticId::ReductionLockstepShapeUnproven,
    );
}

#[test]
fn lane_lockstep_field_shape_mismatch_is_rejected() {
    assert_rejects_with_id_la(
        r"
genus Inputs { sit tensor<f32, [3, 2]> b }
@ nucleum
functio k(de tensor<f32, [2, 3]> a, de Inputs inputs, in tensor<f32, [1]> out) → vacuum {
    out[0] ← reducta via summa ex a cum inputs.b apud [i, j] filum lane sit x cum y { redde x * y }
}
",
        radix_diagnostics::DiagnosticId::ReductionLockstepShapeUnproven,
    );
}

#[test]
fn wrapping_u32_conversion_forms_are_independent() {
    let case = include_str!("../../../../corpus/behavior/kernel-wrapping-u32-conversion/main.fab");
    let source = case.split_once("+++ faber\n").unwrap().1;
    let mut config = crate::PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale"),
    );
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(result.success(), "{:?}", result.diagnostics);
}
