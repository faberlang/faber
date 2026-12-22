//! Regression tests for control-flow narrowing:
//! 1. Short-circuit `or` RHS narrowing under negated LHS facts.
//! 2. Short-circuit `and` RHS propagation of struct-field and equal-length facts
//!    (with invalidation when LHS mutates the relevant root or collection).
//! 3. `while`-exit negation after normal condition-based exit, and refusal to
//!    propagate when the loop can exit via `break`.

use super::flow_range::{BoundKey, IntRange};
use super::flow_range_probe::{clear_reads, reads_of};
use crate::locale::LocalePack;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("installed en pack should load")
}

fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    analyze_source_with_config(source, config)
}

fn assert_accepts_en(source: &str) {
    let result = analyze_en(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

fn assert_rejects_with_id_en(source: &str, expected: DiagnosticId) {
    let result = analyze_en(source);
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|err| err.is_error())
        .collect();
    assert!(
        errors.iter().any(|err| err.diagnostic_id == Some(expected)),
        "expected {expected:?}, got diagnostics: {:?}",
        result.diagnostics
    );
}

fn reads_en(source: &str, name: &str) -> Vec<Option<IntRange>> {
    clear_reads();
    let result = analyze_en(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    reads_of(name)
}

// ── 1. Short-circuit `or` RHS narrowing ───────────────────────────────────

#[test]
fn or_rhs_narrows_nullable_binding_from_null_check() {
    assert_accepts_en(
        "fn empty_or_null(string ∪ none s) → bool {\n\
             return s ≡ null or s.length() ≡ 0\n\
         }",
    );
}

#[test]
fn or_rhs_chained_bounds_proves_at_access() {
    assert_accepts_en(
        "fn out_of_bounds_or_zero(list<signed> xs, signed i) → bool {\n\
             return i ≺ 0 or i ≽ xs.length() or xs.at(i) ≡ 0\n\
         }",
    );
}

#[test]
fn or_rhs_narrows_union_member_from_negative_type_test() {
    assert_accepts_en(
        "fn not_int_or_positive(signed ∪ string x) → bool {\n\
             return x ⊭ signed or x + 1 ≻ 0\n\
         }",
    );
}

#[test]
fn or_rhs_narrows_field_paths_and_chained_nullable_box() {
    assert_accepts_en(
        "class Box {\n\
             let string ∪ none s\n\
         }\n\
         fn box_empty(Box b) → bool {\n\
             return b.s ≡ null or b.s.length() ≡ 0\n\
         }\n\
         fn opt_box_empty(Box ∪ none b) → bool {\n\
             return b ≡ null or b.s ≡ null or b.s.length() ≡ 0\n\
         }",
    );
}

#[test]
fn or_rhs_propagates_equal_length_fact_from_inequality() {
    assert_accepts_en(
        "fn mismatch_or_zero(list<signed> xs, list<signed> ys, signed i) → bool {\n\
             return xs.length() ≢ ys.length() or i ≺ 0 or i ≽ xs.length() or ys.at(i) ≡ 0\n\
         }",
    );
}

#[test]
fn or_rhs_rejects_when_lhs_negation_leaves_binding_null() {
    // When `s ≢ null` is false, `s` is narrowed to `none` on the RHS; `s.length()` rejects.
    assert_rejects_with_id_en(
        "fn bad(string ∪ none s) → bool {\n\
             return s ≢ null or s.length() ≡ 0\n\
         }",
        DiagnosticId::UnknownMethod,
    );
    // An unrelated LHS leaves `s` as `string ∪ none` on the RHS (`E0539`).
    assert_rejects_with_id_en(
        "fn bad_untested(bool flag, string ∪ none s) → bool {\n\
             return flag or s.length() ≡ 0\n\
         }",
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn or_rhs_rejects_nullable_field_when_lhs_tests_non_null() {
    assert_rejects_with_id_en(
        "class Box {\n\
             let string ∪ none s\n\
         }\n\
         fn bad(Box b) → bool {\n\
             return b.s ≢ null or b.s.length() ≡ 0\n\
         }",
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn or_rhs_rejects_unproven_at_when_lhs_polarity_is_inverted() {
    assert_rejects_with_id_en(
        "fn bad(list<signed> xs, signed i) → bool {\n\
             return i ≽ 0 or xs.at(i) ≡ 0\n\
         }",
        DiagnosticId::FailableCallRequiresHandler,
    );
}

#[test]
fn or_rhs_narrowing_does_not_leak_after_expression() {
    assert_rejects_with_id_en(
        "fn bad(string ∪ none s) → signed {\n\
             let bool ok ← s ≡ null or s.length() ≡ 0\n\
             if ok { return 0 }\n\
             return s.length()\n\
         }",
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

// ── 2. Short-circuit `and` field & equal-length facts ─────────────────────

#[test]
fn and_rhs_narrows_struct_field_and_chained_fields() {
    assert_accepts_en(
        "class Inner {\n\
             let string ∪ none s\n\
         }\n\
         class Outer {\n\
             let Inner ∪ none inner\n\
         }\n\
         fn has_text(Inner b) → bool {\n\
             return b.s ≢ null and b.s.length() ≻ 0\n\
         }\n\
         fn has_nested_text(Outer a) → bool {\n\
             return a.inner ≢ null and a.inner.s ≢ null and a.inner.s.length() ≻ 0\n\
         }\n\
         fn has_opt_box_text(Inner ∪ none b) → bool {\n\
             return b ≢ null and b.s ≢ null and b.s.length() ≻ 0\n\
         }",
    );
}

#[test]
fn and_rhs_propagates_equal_length_facts_for_at_proof() {
    assert_accepts_en(
        "fn same_len_zero(list<signed> xs, list<signed> ys, signed i) → bool {\n\
             return xs.length() ≡ ys.length() and i ≽ 0 and i ≺ xs.length() and ys.at(i) ≡ 0\n\
         }\n\
         fn reversed_order(list<signed> xs, list<signed> ys, signed i) → bool {\n\
             return i ≽ 0 and i ≺ xs.length() and xs.length() ≡ ys.length() and ys.at(i) ≡ 0\n\
         }\n\
         fn transitive_len(list<signed> xs, list<signed> ys, list<signed> zs, signed i) → bool {\n\
             return xs.length() ≡ ys.length() and ys.length() ≡ zs.length() and i ≽ 0 and i ≺ xs.length() and zs.at(i) ≡ 0\n\
         }",
    );
}

#[test]
fn and_rhs_propagates_mutable_list_equal_length_when_unmutated() {
    assert_accepts_en(
        "fn mut_same_len(mut list<signed> xs, mut list<signed> ys, signed i) → bool {\n\
             return xs.length() ≡ ys.length() and i ≽ 0 and i ≺ xs.length() and ys.at(i) ≡ 0\n\
         }",
    );
}

#[test]
fn and_rhs_invalidates_mutable_field_when_lhs_calls_mutator() {
    assert_rejects_with_id_en(
        "class Box {\n\
             mut string ∪ none s\n\
         }\n\
         fn clear_box(mut Box b) → bool {\n\
             b.s ← null\n\
             return true\n\
         }\n\
         fn bad(mut Box b) → bool {\n\
             return b.s ≢ null and clear_box(mut b) and b.s.length() ≻ 0\n\
         }",
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn and_rhs_invalidates_field_when_lhs_mutates_via_method_alias_or_root_rebind() {
    assert_rejects_with_id_en(
        "class Box {\n\
             mut string ∪ none s\n\
             fn clear() → bool {\n\
                 self.s ← null\n\
                 return true\n\
             }\n\
         }\n\
         fn bad_method(mut Box b) → bool {\n\
             return b.s ≢ null and b.clear() and b.s.length() ≻ 0\n\
         }",
        DiagnosticId::OptionalReceiverRequiresChain,
    );

    assert_rejects_with_id_en(
        "class Box {\n\
             mut string ∪ none s\n\
         }\n\
         fn clear_box(mut Box b) → bool {\n\
             b.s ← null\n\
             return true\n\
         }\n\
         fn bad_alias(mut Box alias) → bool {\n\
             let Box b ← alias\n\
             return b.s ≢ null and clear_box(mut alias) and b.s.length() ≻ 0\n\
         }",
        DiagnosticId::OptionalReceiverRequiresChain,
    );

    assert_rejects_with_id_en(
        "class Box {\n\
             let string ∪ none s\n\
         }\n\
         fn replace_box(mut Box b) → bool {\n\
             b ← Box { s ← null }\n\
             return true\n\
         }\n\
         fn bad_root_rebind(mut Box b) → bool {\n\
             return b.s ≢ null and replace_box(mut b) and b.s.length() ≻ 0\n\
         }",
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn and_rhs_invalidates_equal_length_when_lhs_mutates_either_list() {
    assert_rejects_with_id_en(
        "fn push_one(mut list<signed> xs) → bool {\n\
             xs.append(1)\n\
             return true\n\
         }\n\
         fn bad_xs(mut list<signed> xs, list<signed> ys, signed i) → bool {\n\
             return xs.length() ≡ ys.length() and push_one(mut xs) and i ≽ 0 and i ≺ xs.length() and ys.at(i) ≡ 0\n\
         }",
        DiagnosticId::FailableCallRequiresHandler,
    );

    assert_rejects_with_id_en(
        "fn push_one(mut list<signed> ys) → bool {\n\
             ys.append(1)\n\
             return true\n\
         }\n\
         fn bad_ys(list<signed> xs, mut list<signed> ys, signed i) → bool {\n\
             return xs.length() ≡ ys.length() and i ≽ 0 and i ≺ xs.length() and push_one(mut ys) and ys.at(i) ≡ 0\n\
         }",
        DiagnosticId::FailableCallRequiresHandler,
    );
}

#[test]
fn and_rhs_field_and_equal_length_facts_do_not_leak_after_expression() {
    assert_rejects_with_id_en(
        "class Box {\n\
             let string ∪ none s\n\
         }\n\
         fn bad(Box b) → signed {\n\
             let bool ok ← b.s ≢ null and b.s.length() ≻ 0\n\
             if ok { return 0 }\n\
             return b.s.length()\n\
         }",
        DiagnosticId::OptionalReceiverRequiresChain,
    );

    assert_rejects_with_id_en(
        "fn bad(list<signed> xs, list<signed> ys, signed i) → signed {\n\
             let bool ok ← xs.length() ≡ ys.length() and true\n\
             if ok and i ≽ 0 and i ≺ xs.length() {\n\
                 return ys.at(i)\n\
             }\n\
             return 0\n\
         }",
        DiagnosticId::FailableCallRequiresHandler,
    );
}

// ── 3. `while`-exit negation ──────────────────────────────────────────────

#[test]
fn while_exit_narrows_nullable_binding_after_normal_exit() {
    assert_accepts_en(
        "fn get_str() → string ∪ none { return \"ok\" }\n\
         fn wait_str() → signed {\n\
             mut string ∪ none s ← get_str()\n\
             while s ≡ null {\n\
                 s ← get_str()\n\
             }\n\
             return s.length()\n\
         }",
    );
}

#[test]
fn while_exit_narrows_disjunction_condition_after_normal_exit() {
    assert_accepts_en(
        "fn get_str() → string ∪ none { return \"ok\" }\n\
         fn wait_both() → signed {\n\
             mut string ∪ none a ← get_str()\n\
             mut string ∪ none b ← get_str()\n\
             while a ≡ null or b ≡ null {\n\
                 a ← get_str()\n\
                 b ← get_str()\n\
             }\n\
             return a.length() + b.length()\n\
         }",
    );
}

#[test]
fn while_exit_propagates_negated_range_bound_for_bounds_proof() {
    assert_accepts_en(
        "fn after_loop(list<signed> xs, mut signed i) → signed {\n\
             while i ≺ 10 {\n\
                 i ← i + 1\n\
             }\n\
             if i ≺ xs.length() {\n\
                 return xs.at(i)\n\
             }\n\
             return 0\n\
         }",
    );

    let seen = reads_en(
        "fn after_loop(signed n, mut signed i) → signed {\n\
             while i ≺ n {\n\
                 i ← i + 1\n\
             }\n\
             return i\n\
         }",
        "i",
    );
    let after = seen.last().cloned().flatten();
    assert!(
        matches!(
            after,
            Some(IntRange {
                lo: Some(super::flow_range::Endpoint {
                    key: BoundKey::Binding(_),
                    strict: false
                }),
                hi: None,
                ..
            })
        ),
        "expected `i ≽ n` after break-free `while i ≺ n`, got: {seen:?}"
    );
}

#[test]
fn while_exit_narrows_immutable_union_type_test_after_normal_exit() {
    assert_accepts_en(
        "fn ensure_int(signed ∪ string x) → signed {\n\
             while x ⊭ signed {\n\
                 return 0\n\
             }\n\
             return x + 1\n\
         }",
    );
}

#[test]
fn while_exit_inner_loop_or_do_break_does_not_suppress_outer_negation() {
    assert_accepts_en(
        "fn get_str() → string ∪ none { return \"ok\" }\n\
         fn inner_while_break(bool stop) → signed {\n\
             mut string ∪ none s ← get_str()\n\
             while s ≡ null {\n\
                 mut signed k ← 0\n\
                 while k ≺ 3 {\n\
                     if stop { break }\n\
                     k ← k + 1\n\
                 }\n\
                 s ← get_str()\n\
             }\n\
             return s.length()\n\
         }\n\
         fn inner_for_break(bool stop) → signed {\n\
             mut string ∪ none s ← get_str()\n\
             while s ≡ null {\n\
                 for range 0 ‥ 3 let k {\n\
                     if stop { break }\n\
                 }\n\
                 s ← get_str()\n\
             }\n\
             return s.length()\n\
         }\n\
         fn inner_do_break(bool stop) → signed {\n\
             mut string ∪ none s ← get_str()\n\
             while s ≡ null {\n\
                 do {\n\
                     if stop { break }\n\
                 }\n\
                 s ← get_str()\n\
             }\n\
             return s.length()\n\
         }",
    );
}

#[test]
fn while_exit_rejects_narrowing_when_body_can_break() {
    assert_rejects_with_id_en(
        "fn get_str() → string ∪ none { return \"ok\" }\n\
         fn bad(bool stop) → signed {\n\
             mut string ∪ none s ← get_str()\n\
             while s ≡ null {\n\
                 if stop { break }\n\
                 s ← get_str()\n\
             }\n\
             return s.length()\n\
         }",
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn while_exit_rejects_narrowing_when_catch_can_break_outer_while() {
    assert_rejects_with_id_en(
        "fn may_fail() → string ∪ none ⇥ string { return \"ok\" }\n\
         fn bad() → signed {\n\
             mut string ∪ none s ← null\n\
             while s ≡ null {\n\
                 do {\n\
                     s ← may_fail()\n\
                 } catch err {\n\
                     break\n\
                 }\n\
             }\n\
             return s.length()\n\
         }",
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn while_exit_rejects_range_fact_when_body_can_break() {
    assert_rejects_with_id_en(
        "fn bad(list<signed> xs, mut signed i, bool done) → signed {\n\
             while i ≺ 10 {\n\
                 if done { break }\n\
                 i ← i + 1\n\
             }\n\
             if i ≺ xs.length() {\n\
                 return xs.at(i)\n\
             }\n\
             return 0\n\
         }",
        DiagnosticId::FailableCallRequiresHandler,
    );
}

#[test]
fn while_exit_rejects_union_type_narrowing_when_body_can_break() {
    assert_rejects_with_id_en(
        "fn bad(signed ∪ string x, bool stop) → signed {\n\
             while x ⊭ signed {\n\
                 if stop { break }\n\
                 return 0\n\
             }\n\
             return x + 1\n\
         }",
        DiagnosticId::SemanticNumericOperandsRequired011,
    );
}

#[test]
fn while_exit_invalidates_fact_on_later_store_and_drops_preloop_fact_mutated_in_body() {
    assert_rejects_with_id_en(
        "fn get_str() → string ∪ none { return \"ok\" }\n\
         fn bad_later_store() → signed {\n\
             mut string ∪ none s ← get_str()\n\
             while s ≡ null {\n\
                 s ← get_str()\n\
             }\n\
             s ← null\n\
             return s.length()\n\
         }",
        DiagnosticId::OptionalReceiverRequiresChain,
    );

    assert_rejects_with_id_en(
        "fn get_str() → string ∪ none { return \"ok\" }\n\
         fn bad_mutated_preloop(bool flag) → signed {\n\
             mut string ∪ none s ← get_str()\n\
             if s ≢ null {\n\
                 while flag {\n\
                     s ← null\n\
                 }\n\
                 return s.length()\n\
             }\n\
             return 0\n\
         }",
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}
