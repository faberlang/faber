#![cfg(feature = "private-tests")]
//! Kernel argument exclusivity (ruling 7b25889f R6 K1): a kernel's arguments
//! are device buffers live simultaneously for a whole launch, so a writable
//! argument (`mut`, `own`) must not overlap any other argument of the same
//! call — whole tensor, `←` alias, or view of one storage. Where overlap
//! cannot be proven absent the call is refused with
//! `kernel_argument_overlap`. Read-only duplicates, read-only overlapping
//! views, disjoint tensors and `copy`/`materialize()` independence stay legal.
//! View-shaped overlaps stay with `tensor_view_read_only`; ordinary (non
//! kernel) calls keep their call-scoped borrow behavior.

use crate::SemanticErrorKind;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;

const PRELUDE: &str = r"@ kernel
@ public
fn k_read_write(mut tf32[2, 2] a, tf32[2, 2] b) → void {
    a ⇇ b
}

@ kernel
@ public
fn k_write_read(tf32[2, 2] a, mut tf32[2, 2] b) → void {
    b ⇇ a
}

@ kernel
@ public
fn k_read_read(tf32[2, 2] a, tf32[2, 2] b) → void {
    let f32 v ← a[[0, 0]] + b[[0, 0]]
}

@ kernel
@ public
fn k_two_writable(mut tf32[2, 2] a, mut tf32[2, 2] b) → void {
    a ⇇ b
}

@ kernel
@ public
fn k_own_read(own tf32[2, 2] a, tf32[2, 2] b) → void {
    let f32 v ← a[[0, 0]] + b[[0, 0]]
}

@ kernel
@ public
fn k_two_own(own tf32[2, 2] a, own tf32[2, 2] b) → void {
    let f32 v ← a[[0, 0]] + b[[0, 0]]
}

@ kernel
@ public
fn k_writable_scalar(mut tf32[2, 2] a, i32 n) → void {
    let f32 v ← (n ↦ f32) + a[[0, 0]]
}

fn host_read_write(mut tf32[2, 2] a, tf32[2, 2] b) → void {
    a ⇇ b
}

fn host_write_read(tf32[2, 2] a, mut tf32[2, 2] b) → void {
    b ⇇ a
}

class Pair {
    mut tf32[2, 2] a
    mut tf32[2, 2] b
}

class Nest {
    mut Pair inner
    mut Pair other
}

class PairWriter {
    mut tf32[2, 2] a
    mut tf32[2, 2] b

    fn write_both(tf32[2, 2] src) → void {
        add_two(src, mut self.a, mut self.b)
    }
}

fn mk_pair(tf32[2, 2] a, tf32[2, 2] b) → Pair {
    return Pair { a = a, b = b }
}

@ kernel
@ public
fn add_two(tf32[2, 2] x, mut tf32[2, 2] a, mut tf32[2, 2] b) → void {
    a ⇇ x
    b ⇇ x
}

@ kernel
@ public
fn add_one(tf32[2, 2] a, mut tf32[2, 2] b) → void {
    b ⇇ a
}

@ kernel
@ public
fn k_rec(Pair p, mut tf32[2, 2] a) → void {
    a ⇇ p.a
}
";

/// The fixtures are written in the English surface.
fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

/// `body` runs in `main` after `g` (a tensor) and `fresh` (an unrelated one).
fn program(body: &str) -> String {
    format!(
        r"{PRELUDE}
main {{
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    mut tf32[2, 2] g ← flat ↦ tf32[2, 2]
    mut tf32[2, 2] fresh ← flat ↦ tf32[2, 2]
{body}
}}
"
    )
}

fn errors(body: &str) -> Vec<(SemanticErrorKind, Option<DiagnosticId>)> {
    analyze_en(&program(body))
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| (d.kind.clone(), d.diagnostic_id))
        .collect()
}

fn assert_accepts(body: &str) {
    let found = errors(body);
    assert!(found.is_empty(), "expected no error, got: {found:?}");
}

fn assert_rejects(body: &str, expected: DiagnosticId) {
    let found = errors(body);
    assert!(
        found.iter().any(|(_, id)| *id == Some(expected)),
        "expected {expected:?}, got: {found:?}"
    );
}

fn assert_rejects_overlap(body: &str) {
    let found = errors(body);
    assert!(
        found.iter().any(|(kind, id)| {
            *kind == SemanticErrorKind::ModeMismatch
                && *id == Some(DiagnosticId::KernelArgumentOverlap)
        }),
        "expected ModeMismatch/KernelArgumentOverlap, got: {found:?}"
    );
}

fn assert_lacks(body: &str, unwanted: DiagnosticId) {
    let found = errors(body);
    assert!(
        !found.iter().any(|(_, id)| *id == Some(unwanted)),
        "did not expect {unwanted:?}, got: {found:?}"
    );
}

// =============================================================================
// Rejected: a writable kernel argument overlaps another argument
// =============================================================================

#[test]
fn writable_after_the_same_tensor_is_rejected() {
    assert_rejects(
        "    k_read_write(mut g, g)",
        DiagnosticId::KernelArgumentOverlap,
    );
}

#[test]
fn writable_before_the_same_tensor_is_rejected() {
    assert_rejects(
        "    k_write_read(g, mut g)",
        DiagnosticId::KernelArgumentOverlap,
    );
}

#[test]
fn writable_after_an_alias_is_rejected() {
    assert_rejects(
        "    mut tf32[2, 2] alias ← g\n    k_read_write(mut g, alias)",
        DiagnosticId::KernelArgumentOverlap,
    );
}

#[test]
fn writable_before_an_alias_is_rejected() {
    assert_rejects(
        "    mut tf32[2, 2] alias ← g\n    k_write_read(alias, mut g)",
        DiagnosticId::KernelArgumentOverlap,
    );
}

#[test]
fn two_writable_arguments_through_an_alias_are_rejected_once() {
    let found = errors("    mut tf32[2, 2] alias ← g\n    k_two_writable(mut g, mut alias)");
    assert_eq!(
        found
            .iter()
            .filter(|(_, id)| *id == Some(DiagnosticId::KernelArgumentOverlap))
            .count(),
        1,
        "one diagnostic for one overlapping pair, got: {found:?}"
    );
}

#[test]
fn own_argument_overlapping_an_alias_is_rejected() {
    assert_rejects(
        "    mut tf32[2, 2] alias ← g\n    k_own_read(own g, alias)",
        DiagnosticId::KernelArgumentOverlap,
    );
}

#[test]
fn two_own_arguments_sharing_storage_are_rejected() {
    assert_rejects(
        "    mut tf32[2, 2] alias ← g\n    k_two_own(own g, own alias)",
        DiagnosticId::KernelArgumentOverlap,
    );
}

#[test]
fn a_view_of_the_writable_argument_keeps_its_own_diagnostic() {
    // The view overlap is `tensor_view_read_only`'s to name; the exclusivity
    // rule must not stack a second diagnostic on the same pair.
    let found = errors("    k_read_write(mut g, g.transpose())");
    assert!(
        found
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::TensorViewReadOnly)),
        "{found:?}"
    );
    assert_lacks(
        "    k_read_write(mut g, g.transpose())",
        DiagnosticId::KernelArgumentOverlap,
    );
}

// =============================================================================
// Accepted: no writable overlap, or overlap that is only read/read
// =============================================================================

// =============================================================================
// Scope: the rule is the kernel call's, not the ordinary call's
// =============================================================================

#[test]
fn ordinary_calls_keep_their_call_scoped_borrow_behavior() {
    // Read-before-writable stays legal on an ordinary call: only the kernel
    // contract refuses it.
    assert_accepts("    host_write_read(g, mut g)");
    assert_accepts("    mut tf32[2, 2] alias ← g\n    host_write_read(alias, mut g)");
    // Writable-first keeps its borrow conflict on both kinds of call.
    assert_rejects(
        "    host_read_write(mut g, g)",
        DiagnosticId::UseWhileMutablyBorrowed,
    );
}

// =============================================================================
// Field-path provenance for local bindings of record fields
// =============================================================================

#[test]
fn local_bindings_of_distinct_record_fields_are_accepted_in_kernel_call() {
    assert_accepts(
        "    mut tf32[2, 2] other ← flat ↦ tf32[2, 2]\n    mut Pair p ← Pair { a = g, b = other }\n    mut tf32[2, 2] pa ← p.a\n    mut tf32[2, 2] pb ← p.b\n    add_two(fresh, mut pa, mut pb)",
    );
}

#[test]
fn local_bindings_of_same_record_field_are_rejected_in_kernel_call() {
    let found = errors(
        "    mut tf32[2, 2] other ← flat ↦ tf32[2, 2]\n    mut Pair p ← Pair { a = g, b = other }\n    mut tf32[2, 2] pa ← p.a\n    mut tf32[2, 2] pb ← p.a\n    add_two(fresh, mut pa, mut pb)",
    );
    assert!(
        found.iter().any(|(kind, id)| {
            *kind == SemanticErrorKind::ModeMismatch
                && *id == Some(DiagnosticId::KernelArgumentOverlap)
        }),
        "expected ModeMismatch/KernelArgumentOverlap, got: {found:?}"
    );
}

#[test]
fn local_binding_of_record_field_overlaps_whole_record_in_kernel_call() {
    let found = errors(
        "    mut tf32[2, 2] other ← flat ↦ tf32[2, 2]\n    mut Pair p ← Pair { a = g, b = other }\n    let tf32[2, 2] a ← p.a\n    k_write_read(a, mut p.a)",
    );
    assert!(
        found.iter().any(|(kind, id)| {
            *kind == SemanticErrorKind::ModeMismatch
                && *id == Some(DiagnosticId::KernelArgumentOverlap)
        }),
        "expected ModeMismatch/KernelArgumentOverlap, got: {found:?}"
    );
}

#[test]
fn call_result_record_field_bindings_stay_conservative_in_kernel_call() {
    let found = errors(
        "    mut tf32[2, 2] other ← flat ↦ tf32[2, 2]\n    mut Pair p ← mk_pair(g, other)\n    mut tf32[2, 2] pa ← p.a\n    mut tf32[2, 2] pb ← p.b\n    add_two(fresh, mut pa, mut pb)",
    );
    assert!(
        found.iter().any(|(kind, id)| {
            *kind == SemanticErrorKind::ModeMismatch
                && *id == Some(DiagnosticId::KernelArgumentOverlap)
        }),
        "expected ModeMismatch/KernelArgumentOverlap, got: {found:?}"
    );
}

#[test]
fn shared_storage_record_field_bindings_stay_conservative_in_kernel_call() {
    let found = errors(
        "    mut tf32[2, 2] other ← flat ↦ tf32[2, 2]\n    mut Pair p ← Pair { a = g, b = other }\n    mut Pair q ← p\n    mut tf32[2, 2] pa ← p.a\n    mut tf32[2, 2] pb ← q.b\n    add_two(fresh, mut pa, mut pb)",
    );
    assert!(
        found.iter().any(|(kind, id)| {
            *kind == SemanticErrorKind::ModeMismatch
                && *id == Some(DiagnosticId::KernelArgumentOverlap)
        }),
        "expected ModeMismatch/KernelArgumentOverlap, got: {found:?}"
    );
}

// =============================================================================
// Field paths: sibling fields of one record are disjoint for the launch; the
// same field, a prefix path, and the whole record are not
// =============================================================================

#[test]
fn sibling_record_fields_are_disjoint_outputs() {
    assert_accepts(
        "    mut tf32[2, 2] other ← flat ↦ tf32[2, 2]\n    mut Pair p ← Pair { a = g, b = fresh }\n    add_two(other, mut p.a, mut p.b)",
    );
    assert_accepts("    mut Pair p ← Pair { a = g, b = fresh }\n    add_one(p.a, mut p.b)");
}

#[test]
fn a_method_writes_its_own_sibling_fields() {
    assert_accepts(
        "    mut tf32[2, 2] other ← flat ↦ tf32[2, 2]\n    mut PairWriter w ← PairWriter { a = g, b = fresh }\n    w.write_both(other)",
    );
}

#[test]
fn nested_sibling_paths_of_one_root_are_disjoint_outputs() {
    assert_accepts(
        "    mut tf32[2, 2] other ← flat ↦ tf32[2, 2]\n    mut Nest n ← Nest { inner = Pair { a = g, b = fresh }, other = Pair { a = fresh, b = g } }\n    add_two(other, mut n.inner.a, mut n.inner.b)",
    );
}

#[test]
fn the_same_field_twice_is_rejected() {
    assert_rejects_overlap("    mut Pair p ← Pair { a = g, b = fresh }\n    add_one(p.a, mut p.a)");
}

#[test]
fn a_whole_record_argument_overlaps_its_field() {
    assert_rejects_overlap("    mut Pair p ← Pair { a = g, b = fresh }\n    k_rec(p, mut p.a)");
}

#[test]
fn a_struct_typed_divergence_stays_conservative() {
    // `n.inner` and `n.other` are records, so `places_overlap` cannot prove
    // the leaf tensors independent and the call is refused.
    assert_rejects_overlap(
        "    mut Nest n ← Nest { inner = Pair { a = g, b = fresh }, other = Pair { a = fresh, b = g } }\n    add_two(g, mut n.inner.a, mut n.other.a)",
    );
}

#[test]
fn record_field_overlaps_the_tensor_it_was_built_from() {
    assert_rejects_overlap(
        "    mut Pair p ← Pair { a = g, b = fresh }\n    add_two(g, mut p.a, mut p.b)",
    );
}

#[test]
fn constructing_shared_sibling_record_alone_is_accepted() {
    assert_accepts("    mut Pair p ← Pair { a = g, b = g }");
    assert_accepts("    mut Pair p ← Pair { a = g, b = g }\n    k_read_read(p.a, p.b)");
}

#[test]
fn shared_sibling_record_fields_overlap_in_kernel_call() {
    assert_rejects_overlap(
        "    mut Pair p ← Pair { a = g, b = g }\n    add_two(fresh, mut p.a, mut p.b)",
    );
    assert_rejects_overlap("    mut Pair p ← Pair { a = g, b = g }\n    add_one(p.a, mut p.b)");
}

#[test]
fn local_bindings_of_shared_sibling_record_fields_overlap_in_kernel_call() {
    assert_rejects_overlap(
        "    mut Pair p ← Pair { a = g, b = g }\n    mut tf32[2, 2] pa ← p.a\n    mut tf32[2, 2] pb ← p.b\n    add_two(fresh, mut pa, mut pb)",
    );
}

#[test]
fn field_write_creating_shared_sibling_storage_overlaps_in_kernel_call() {
    assert_rejects_overlap(
        "    mut Pair p ← Pair { a = g, b = fresh }\n    p.b ← g\n    add_two(fresh, mut p.a, mut p.b)",
    );
}

#[test]
fn field_write_restoring_disjoint_storage_is_accepted_in_kernel_call() {
    assert_accepts(
        "    mut tf32[2, 2] other ← flat ↦ tf32[2, 2]\n    mut Pair p ← Pair { a = g, b = g }\n    p.b ← fresh\n    add_two(other, mut p.a, mut p.b)",
    );
}

#[test]
fn rebinding_source_tensor_keeps_shared_sibling_record_fields_overlapping() {
    assert_rejects_overlap(
        "    mut tf32[2, 2] other ← flat ↦ tf32[2, 2]\n    mut Pair p ← Pair { a = g, b = g }\n    g ← other\n    add_two(fresh, mut p.a, mut p.b)",
    );
}

#[test]
fn mut_record_parameter_sibling_fields_are_disjoint_in_kernel_call() {
    let source = format!(
        r"{PRELUDE}
fn run_pair(mut Pair ws, tf32[2, 2] src) → void {{
    add_two(src, mut ws.a, mut ws.b)
}}

main {{
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    mut tf32[2, 2] g ← flat ↦ tf32[2, 2]
    mut tf32[2, 2] fresh ← flat ↦ tf32[2, 2]
    mut tf32[2, 2] other ← flat ↦ tf32[2, 2]
    mut Pair ws ← Pair {{ a = g, b = fresh }}
    run_pair(mut ws, other)
}}
"
    );
    let found: Vec<_> = analyze_en(&source)
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| (d.kind.clone(), d.diagnostic_id))
        .collect();
    assert!(found.is_empty(), "expected no error, got: {found:?}");
}

/// Extract the `+++ faber` block of a committed corpus case so the crate test drives the
/// same authored body the corpus lane runs.
fn committed_case_body(case: &str) -> String {
    let body = case
        .split_once("+++ faber\n")
        .expect("corpus case carries a faber block")
        .1;
    body.split_once("\n+++ ")
        .map_or(body, |(source, _)| source)
        .to_owned()
}

/// The committed read-only-duplicate case analyzes clean at the `MirClif` device target.
///
/// Its ported scalar parameter is the sized `i32` the origin fixture declared, so the
/// kernel legality pass raises no unsized-int refusal (`E0680`) ahead of the exclusivity
/// rule and the duplicate read-only argument stays legal, as the case asserts.
#[test]
fn committed_read_only_duplicates_case_analyzes_clean_at_mir_clif() {
    let source = committed_case_body(include_str!(
        "../../../../corpus/behavior/kernel-arg-exclusivity/read-only-duplicates-stay-legal/main.fab"
    ));
    let mut config = crate::PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let fixture = analyze_source_with_config(&source, config);
    assert!(
        fixture.result.success(),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn kernel_parameter_trust_tracks_plain_parameters_and_aliases() {
    for body in [
        "    k_write_read(a, mut b)",
        "    mut tf32[2, 2] alias ← b\n    k_write_read(a, mut alias)",
    ] {
        let source = format!(
            r"{PRELUDE}
fn forward(tf32[2, 2] a, tf32[2, 2] b) → void {{
{body}
}}
main {{ }}
"
        );
        let found = analyze_en(&source).result.diagnostics;
        assert!(
            found
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::KernelArgumentOverlap)),
            "{found:?}"
        );
    }
}

#[test]
fn kernel_parameter_trust_allows_exclusive_and_read_only_pairs() {
    let source = format!(
        r"{PRELUDE}
fn forward(tf32[2, 2] a, mut tf32[2, 2] b) → void {{
    k_write_read(a, mut b)
}}
fn read(tf32[2, 2] a, tf32[2, 2] b) → void {{
    k_read_read(a, b)
}}
main {{ }}
"
    );
    let found = analyze_en(&source).result.diagnostics;
    assert!(!found.iter().any(|d| d.is_error()), "{found:?}");
}

#[test]
fn kernel_field_storage_from_plain_parameters_may_overlap() {
    let source = format!(
        r"{PRELUDE}
fn forward(tf32[2, 2] a, tf32[2, 2] b, mut tf32[2, 2] src) → void {{
    mut Pair p ← Pair {{ a = a, b = b }}
    add_two(src, mut p.a, mut p.b)
}}
main {{ }}
"
    );
    let found = analyze_en(&source).result.diagnostics;
    assert!(
        found
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::KernelArgumentOverlap)),
        "{found:?}"
    );
}

#[test]
fn indexed_record_list_element_provenance() {
    let prefix = "class Lists { mut list<tf32[2, 2]> keys\n mut list<tf32[2, 2]> values\n}\n";
    let check = |body: &str| {
        let source = format!("{prefix}{}", program(body));
        analyze_en(&source)
            .result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .map(|d| d.diagnostic_id)
            .collect::<Vec<_>>()
    };
    let call = "k_two_writable(mut p.keys[0], mut p.values[0])";
    let distinct = format!("mut Lists p ← Lists {{ keys = [g], values = [fresh] }}\n    {call}");
    let shared = format!("mut Lists p ← Lists {{ keys = [g], values = [g] }}\n    {call}");
    assert!(check(&distinct).is_empty(), "{:?}", check(&distinct));
    assert!(
        check(&shared).contains(&Some(DiagnosticId::KernelArgumentOverlap)),
        "{:?}",
        check(&shared)
    );
    let same = "mut Lists p ← Lists { keys = [g], values = [fresh] }\n    k_two_writable(mut p.keys[0], mut p.keys[1])";
    assert!(
        check(same).contains(&Some(DiagnosticId::KernelArgumentOverlap)),
        "{:?}",
        check(same)
    );
    let source = format!(
        "{prefix}{PRELUDE}\nfn store(mut Lists p) → void {{ k_two_writable(mut p.keys[0], mut p.values[0]) }}\nmain {{}}\n"
    );
    let ids: Vec<_> = analyze_en(&source)
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| d.diagnostic_id)
        .collect();
    assert!(
        ids.contains(&Some(DiagnosticId::KernelArgumentOverlap)),
        "{ids:?}"
    );
    let rebound = "mut Lists p ← Lists { keys = [g], values = [fresh] }\n    p.values ← [g]\n    k_two_writable(mut p.keys[0], mut p.values[0])";
    assert!(
        check(rebound).contains(&Some(DiagnosticId::KernelArgumentOverlap)),
        "{:?}",
        check(rebound)
    );
}
