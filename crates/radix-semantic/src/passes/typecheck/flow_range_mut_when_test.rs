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

fn collect_binary_expr_ranges(
    fixture: &AnalyzedFixture,
) -> Vec<(
    radix_hir::HirBinOp,
    Option<radix_types::numeric_range::ExactRange>,
)> {
    #[derive(Default)]
    struct BinIds(Vec<(radix_hir::HirId, radix_hir::HirBinOp)>);
    impl HirVisitor for BinIds {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Binary(op, ..) = expr.kind {
                self.0.push((expr.id, op));
            }
            walk_expr(self, expr);
        }
    }
    let mut ids = BinIds::default();
    ids.visit_program(fixture.hir.as_ref().expect("hir"));
    ids.0
        .into_iter()
        .map(|(id, op)| {
            (
                op,
                fixture.shape_obligations.exact_host_exprs.get(&id).cloned(),
            )
        })
        .collect()
}

#[test]
fn convert_store_local_preserves_source_width_bound_like_explicit_conversion() {
    let explicit = r"
fn f(signed base) pure → signed {
    let i32 n32 ← base ↦ i32 ⊥ 0
    let i32 m32 ← (n32 * 5 - 11) / 2
    let signed typed_v ← m32 ↦ signed
    return when typed_v % 2 ≡ 0 then typed_v + 13 else typed_v - 7
}
";
    let convert_store = r"
fn f(signed base) pure → signed {
    let i32 n32 ↤ base ⊥ 0
    let i32 m32 ← (n32 * 5 - 11) / 2
    let signed typed_v ↤ m32
    return when typed_v % 2 ≡ 0 then typed_v + 13 else typed_v - 7
}
";
    let explicit_reads = reads_en(explicit, "typed_v");
    let store_reads = reads_en(convert_store, "typed_v");
    let expected_i32 = Some(IntRange {
        lo: Some(Endpoint::new(BoundKey::Const(i128::from(i32::MIN)), false)),
        hi: Some(Endpoint::new(BoundKey::Const(i128::from(i32::MAX)), false)),
        extra_hi: Vec::new(),
    });
    assert_eq!(explicit_reads.len(), 3, "{explicit_reads:?}");
    assert_eq!(store_reads, explicit_reads);
    assert!(
        store_reads.iter().all(|read| *read == expected_i32),
        "expected i32 bounds on all typed_v reads, got: {store_reads:?}"
    );

    let explicit_fixture = analyze_en(explicit);
    let store_fixture = analyze_en(convert_store);
    assert!(
        explicit_fixture.is_ok(),
        "{:?}",
        explicit_fixture.diagnostics
    );
    assert!(store_fixture.is_ok(), "{:?}", store_fixture.diagnostics);
    assert_eq!(
        collect_binary_expr_ranges(&store_fixture),
        collect_binary_expr_ranges(&explicit_fixture),
        "convert-store and explicit conversion must preserve identical downstream expression bounds"
    );
}

#[test]
fn mutable_convert_init_and_convert_assign_preserve_bounds_and_loop_soundness() {
    let mut_assign_explicit = r"
fn assign_width(signed base) → signed {
    let i32 m32 ← base ↦ i32 ⊥ 0
    mut signed v ← 0
    v ← m32 ↦ signed
    return v
}
";
    let mut_assign_convert_store = r"
fn assign_width(signed base) → signed {
    let i32 m32 ↤ base ⊥ 0
    mut signed v ↤ m32
    v ↤ m32
    return v
}
";
    let mut_assign_param = r"
fn assign_param(i32 p) → signed {
    mut signed v_exp ← 0
    v_exp ← p ↦ signed
    mut signed v_str ↤ p
    v_str ↤ p
    return v_exp + v_str
}
";
    let explicit_reads = reads_en(mut_assign_explicit, "v");
    let store_reads = reads_en(mut_assign_convert_store, "v");
    let expected_i32 = Some(IntRange {
        lo: Some(Endpoint::new(BoundKey::Const(i128::from(i32::MIN)), false)),
        hi: Some(Endpoint::new(BoundKey::Const(i128::from(i32::MAX)), false)),
        extra_hi: Vec::new(),
    });
    assert_eq!(explicit_reads, vec![expected_i32.clone()]);
    assert_eq!(store_reads, vec![expected_i32]);
    assert_eq!(
        reads_en(mut_assign_param, "v_str"),
        reads_en(mut_assign_param, "v_exp")
    );

    let self_update = r"
fn step_convert() → signed {
    mut signed v ↤ 10
    v ↤ (v + 1) ⊥ v
    return v
}
";
    let seen = reads_en(self_update, "v");
    assert_eq!(
        seen,
        vec![
            Some(IntRange {
                lo: Some(Endpoint::new(BoundKey::Const(10), false)),
                hi: Some(Endpoint::new(BoundKey::Const(10), false)),
                extra_hi: Vec::new(),
            }),
            Some(IntRange {
                lo: Some(Endpoint::new(BoundKey::Const(10), false)),
                hi: Some(Endpoint::new(BoundKey::Const(10), false)),
                extra_hi: Vec::new(),
            }),
            Some(IntRange {
                lo: Some(Endpoint::new(BoundKey::Const(10), false)),
                hi: Some(Endpoint::new(BoundKey::Const(11), false)),
                extra_hi: Vec::new(),
            }),
        ]
    );

    let loop_convert = r"
fn loop_counter(i32 k) → signed {
    mut signed acc ↤ 0
    for range 0 ‥ k let idx {
        let signed prev ← acc
        acc ↤ (prev + 1) ⊥ 0
    }
    return acc
}
";
    let loop_reads = reads_en(loop_convert, "acc");
    assert_eq!(
        loop_reads,
        vec![None, None],
        "loop-mutated convert-assign binding must drop pre-loop and body facts: {loop_reads:?}"
    );
}

#[test]
fn convert_store_fallback_and_lossy_policies_do_not_over_claim() {
    let fallback_widens_source = r"
fn with_fallback(signed base, signed fallback_val) → signed {
    let i32 m32 ← base ↦ i32 ⊥ 0
    let signed v_explicit ← m32 ↦ signed ⊥ fallback_val
    let signed v_store ↤ m32 ⊥ fallback_val
    let signed v_const_exp ← m32 ↦ signed ⊥ 0
    let signed v_const_str ↤ m32 ⊥ 0
    return v_explicit + v_store + v_const_exp + v_const_str
}
";
    let explicit_reads = reads_en(fallback_widens_source, "v_explicit");
    let store_reads = reads_en(fallback_widens_source, "v_store");
    assert_eq!(store_reads, explicit_reads);
    assert_eq!(
        store_reads,
        vec![None],
        "fallback of wider type must clear i32 width bound: {store_reads:?}"
    );
    let expected_i32 = Some(IntRange {
        lo: Some(Endpoint::new(BoundKey::Const(i128::from(i32::MIN)), false)),
        hi: Some(Endpoint::new(BoundKey::Const(i128::from(i32::MAX)), false)),
        extra_hi: Vec::new(),
    });
    assert_eq!(
        reads_en(fallback_widens_source, "v_const_str"),
        vec![expected_i32.clone()]
    );
    assert_eq!(
        reads_en(fallback_widens_source, "v_const_exp"),
        vec![expected_i32]
    );

    let policy_targets = r"
fn lossy_targets(i32 m32, signed big) → i32 {
    let wrapping<i8> w ← big ↦ wrapping<i8>
    let wrapping<i8> ws ↤ big
    let saturating<i8> s ← big ↦ saturating<i8>
    let saturating<i8> ss ↤ big
    let i32 narrow_explicit ← m32 ↦ i32
    let i32 narrow_store ↤ m32
    return (w ↦ i32) + (ws ↦ i32) + (s ↦ i32) + (ss ↦ i32) + narrow_explicit + narrow_store
}
";
    assert_eq!(reads_en(policy_targets, "w"), vec![None]);
    assert_eq!(reads_en(policy_targets, "ws"), vec![None]);
    assert_eq!(reads_en(policy_targets, "s"), vec![None]);
    assert_eq!(reads_en(policy_targets, "ss"), vec![None]);
    assert_eq!(
        reads_en(policy_targets, "narrow_store"),
        reads_en(policy_targets, "narrow_explicit")
    );
}
