//! Regression tests for #2803: preserving `flow_range` bounds across mutable
//! integer initializers/assignments and `when ... then ... else ...` expressions,
//! while keeping loop back-edges, postfix updates, and `mut` call arguments sound.

use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind};
use radix_target::Target;

use super::flow_range::{BoundKey, Endpoint, IntRange};
use super::flow_range_probe::{clear_reads, reads_of};
use crate::locale::LocalePack;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("installed en pack should load")
}

fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    analyze_source_with_config(source, config)
}

fn reads_en(source: &str, name: &str) -> Vec<Option<IntRange>> {
    clear_reads();
    let result = analyze_en(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    reads_of(name)
}

#[derive(Default)]
struct TensorIndexIds(Vec<radix_hir::HirId>);

impl HirVisitor for TensorIndexIds {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if matches!(expr.kind, HirExpressionKind::Index(..)) {
            self.0.push(expr.id);
        }
        walk_expr(self, expr);
    }
}

fn assert_no_w0053_and_all_indexes_proven(source: &str) {
    let result = analyze_en(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::UnprovenKernelIndex)),
        "expected zero UnprovenKernelIndex (W0053), got diagnostics: {:?}",
        result.diagnostics
    );
    let mut ids = TensorIndexIds::default();
    ids.visit_program(result.hir.as_ref().expect("hir"));
    assert!(!ids.0.is_empty(), "expected at least one tensor index");
    let proven: Vec<bool> = ids
        .0
        .iter()
        .map(|id| result.shape_obligations.proven_indexes.contains(id))
        .collect();
    assert!(
        proven.iter().all(|&is_proven| is_proven),
        "expected all tensor indexes proven, got {proven:?}"
    );
}

fn assert_failable_list_at_requires_handler(source: &str) {
    let result = analyze_en(source);
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|diag| diag.is_error())
        .collect();
    assert!(
        errors
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::FailableCallRequiresHandler)),
        "expected FailableCallRequiresHandler, got diagnostics: {:?}",
        result.diagnostics
    );
}

#[test]
fn mutable_clamp_if_preserves_bounds_for_loop_and_kernel_tensor_indexing() {
    let kernel = r"
@ kernel
@ public
fn clamp_copy<size R, size C>(
    tensor<f32, [R, C]> src,
    mut tensor<f32, [R, C]> dst,
    i32 active_cols
) → void {
    let i32 c_len ← C
    mut i32 n ← active_cols
    if n ≻ c_len { n ← c_len }
    if n ≺ 0 { n ← 0 }
    if R ≽ 1 {
        for range 0 ‥ n let j {
            dst[[0, j]] ← src[[0, j]]
        }
    }
}
";
    assert_no_w0053_and_all_indexes_proven(kernel);
}

#[test]
fn mutable_clamp_if_with_guarded_nonneg_param_proves_list_loop_access() {
    let source = r"
fn sum_prefix(list<signed> xs, i32 active_cols, i32 c_len) → i32 {
    if c_len ≺ 0 or c_len ≻ xs.length() {
        return 0
    }
    mut i32 n ← active_cols
    if n ≻ c_len { n ← c_len }
    if n ≺ 0 { n ← 0 }
    mut i32 total ← 0
    for range 0 ‥ n let j {
        total ← total + xs.at(j)
    }
    return total
}
";
    let result = analyze_en(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn when_clamp_expression_preserves_upper_and_zero_bounds() {
    let upper_only = r"
fn clamp_hi(i32 n0, i32 c_len) → i32 {
    let i32 n ← when n0 ≻ c_len then c_len else n0
    return n
}
";
    let seen = reads_en(upper_only, "n");
    assert_eq!(seen.len(), 1);
    let range = seen[0].as_ref().expect("when retains upper bound");
    assert!(
        range.hi.is_some(),
        "expected upper ceiling <= c_len, got {range:?}"
    );

    let full_clamp = r"
@ kernel
@ public
fn clamp_when_copy<size R, size C>(
    tensor<f32, [R, C]> src,
    mut tensor<f32, [R, C]> dst,
    i32 n0
) → void {
    let i32 c_len ← C
    let i32 n_hi ← when n0 ≻ c_len then c_len else n0
    let i32 n ← when n_hi ≺ 0 then 0 else n_hi
    if R ≽ 1 {
        for range 0 ‥ n let j {
            dst[[0, j]] ← src[[0, j]]
        }
    }
}
";
    assert_no_w0053_and_all_indexes_proven(full_clamp);

    let loop_bound_when = r"
@ kernel
@ public
fn clamp_when_loop_bound_copy<size R, size C>(
    tensor<f32, [R, C]> src,
    mut tensor<f32, [R, C]> dst,
    i32 n0
) → void {
    let i32 c_len ← C
    let i32 n_hi ← when n0 ≻ c_len then c_len else n0
    if R ≽ 1 {
        for range 0 ‥ (when n_hi ≺ 0 then 0 else n_hi) let j {
            dst[[0, j]] ← src[[0, j]]
        }
    }
}
";
    assert_no_w0053_and_all_indexes_proven(loop_bound_when);
}

#[test]
fn loop_mutated_counter_drops_stale_init_inside_and_after_loop() {
    let source = r"
fn count_steps(i32 k) → i32 {
    mut i32 acc ← 0
    let i32 before ← acc
    for range 0 ‥ k let idx {
        let i32 inside ← acc
        acc ← acc + 1
    }
    return acc
}
";
    let seen = reads_en(source, "acc");
    assert_eq!(
        seen[0],
        Some(IntRange {
            lo: Some(Endpoint::new(BoundKey::Const(0), false)),
            hi: Some(Endpoint::new(BoundKey::Const(0), false)),
            extra_hi: Vec::new(),
        }),
        "pre-loop acc init is [0, 0]: {seen:?}"
    );
    assert_eq!(
        seen[1], None,
        "loop entry must drop acc before reading inside loop: {seen:?}"
    );
    assert_eq!(
        seen[2], None,
        "loop entry must drop acc before acc + 1: {seen:?}"
    );
    assert_eq!(
        seen[3], None,
        "post-loop acc must not retain stale [0, 0] or body range: {seen:?}"
    );

    let unsafe_list_read = r"
fn bad_after_loop(list<signed> xs, i32 k) → signed {
    mut i32 acc ← 0
    if xs.length() ≻ 0 {
        for range 0 ‥ k let idx {
            acc ← acc + 1
        }
        return xs.at(acc)
    }
    return 0
}
";
    assert_failable_list_at_requires_handler(unsafe_list_read);
}

#[test]
fn postfix_inc_and_mut_ref_call_invalidate_stale_range_facts() {
    let postfix = r"
fn inc_invalidates(list<signed> xs) → signed {
    mut i32 i ← 0
    if xs.length() ≻ 1 {
        i↑
        return xs.at(i)
    }
    return 0
}
";
    assert_failable_list_at_requires_handler(postfix);

    let postfix_reads = r"
fn inc_clears_range() → i32 {
    mut i32 i ← 0
    let i32 first ← i
    i↑
    return i
}
";
    let seen = reads_en(postfix_reads, "i");
    assert!(seen[0].is_some(), "initial seed present: {seen:?}");
    assert_eq!(seen[1], None, "postfix increment must clear fact: {seen:?}");

    let mut_call = r"
fn bump(mut i32 x) → void {
    x ← x + 1
}
fn call_invalidates(list<signed> xs) → signed {
    mut i32 i ← 0
    if xs.length() ≻ 1 {
        bump(mut i)
        return xs.at(i)
    }
    return 0
}
";
    assert_failable_list_at_requires_handler(mut_call);

    let mut_call_reads = r"
fn bump(mut i32 x) → void {
    x ← x + 1
}
fn call_clears_range() → i32 {
    mut i32 i ← 0
    let i32 first ← i
    bump(mut i)
    return i
}
";
    let seen = reads_en(mut_call_reads, "i");
    assert!(seen[0].is_some(), "initial seed present: {seen:?}");
    assert_eq!(
        seen.last().cloned().flatten(),
        None,
        "mut ref call must clear fact before post-call read: {seen:?}"
    );
}

#[test]
fn straight_line_self_update_tracks_exact_range_while_match_arm_invalidates() {
    let self_update = r"
fn step_twice() → i32 {
    mut i32 acc ← 0
    acc ← acc + 1
    acc ← acc + 2
    return acc
}
";
    let seen = reads_en(self_update, "acc");
    assert_eq!(seen.len(), 3, "{seen:?}");
    assert_eq!(
        seen[0],
        Some(IntRange {
            lo: Some(Endpoint::new(BoundKey::Const(0), false)),
            hi: Some(Endpoint::new(BoundKey::Const(0), false)),
            extra_hi: Vec::new(),
        })
    );
    assert_eq!(
        seen[1],
        Some(IntRange {
            lo: Some(Endpoint::new(BoundKey::Const(1), false)),
            hi: Some(Endpoint::new(BoundKey::Const(1), false)),
            extra_hi: Vec::new(),
        })
    );
    assert_eq!(
        seen[2],
        Some(IntRange {
            lo: Some(Endpoint::new(BoundKey::Const(3), false)),
            hi: Some(Endpoint::new(BoundKey::Const(3), false)),
            extra_hi: Vec::new(),
        })
    );

    let match_store = r"
fn match_invalidates(bool flag) → i32 {
    mut i32 n ← 0
    match flag {
        case true { n ← 5 }
        default {}
    }
    return n
}
";
    let seen = reads_en(match_store, "n");
    assert_eq!(seen, vec![None], "match arm store must clear n: {seen:?}");
}

#[test]
fn trap_and_call_default_invalidate_inner_assignment_ranges() {
    let trap_store = r#"
fn may_fail(bool flag) → i32 ⇥ string {
    if flag { throw "boom" }
    return 1
}
fn trap_clears(bool flag) → i32 {
    mut i32 n ← 0
    let _ captured ← trap {
        let i32 ok ← may_fail(flag)
        n ← 5
        ok
    }
    return n
}
"#;
    let seen = reads_en(trap_store, "n");
    assert_eq!(
        seen.last().cloned().flatten(),
        None,
        "trap block inner store may be skipped on error and must clear n: {seen:?}"
    );

    let call_default_store = r#"
fn may_fail(bool flag) → i32 ⇥ string {
    if flag { throw "boom" }
    return 1
}
fn call_default_clears(bool flag) → i32 {
    mut i32 n ← 0
    let i32 value ← may_fail(flag) ⊥ (n ← 5)
    return n + value
}
"#;
    let seen = reads_en(call_default_store, "n");
    assert_eq!(
        seen.last().cloned().flatten(),
        None,
        "call default inner store may be skipped on normal path and must clear n: {seen:?}"
    );
}
