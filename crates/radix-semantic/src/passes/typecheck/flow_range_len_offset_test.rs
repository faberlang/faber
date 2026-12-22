//! Length-expression lower-bound guards (`xs.length() ≻ c`, `xs.length() ≽ c`,
//! `xs.length() ≡ 0` early-return fallthrough, etc.) and constant-offset endpoint
//! guards (`i + c ≺ xs.length()`, `i ≺ xs.length() - c`, `i - c ≽ 0`, etc.)
//! in intraprocedural bounds narrowing.

use radix_diagnostics::DiagnosticId;
use radix_hir::DefId;
use radix_target::Target;

use super::flow_range::{BoundKey, Endpoint, IntRange, RangeFlow};
use crate::locale::LocalePack;
use crate::test_support::analyze_source_with_config;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("installed en pack should load")
}

fn analyze_in_en(source: &str) -> crate::test_support::AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    analyze_source_with_config(source, config)
}

fn accepted(source: &str) {
    let result = analyze_in_en(source);
    assert!(
        result.is_ok(),
        "expected source to be accepted, diagnostics: {:?}",
        result.diagnostics
    );
}

fn rejected_e1137(source: &str) {
    let result = analyze_in_en(source);
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|err| err.is_error())
        .collect();
    assert!(
        !errors.is_empty(),
        "expected E1137 (FailableCallRequiresHandler) but source was accepted"
    );
    assert!(
        errors
            .iter()
            .all(|err| err.diagnostic_id == Some(DiagnosticId::FailableCallRequiresHandler)),
        "expected only FailableCallRequiresHandler, diagnostics: {:?}",
        result.diagnostics
    );
}

fn final_call_needs_handler(source: &str, needle: &str) {
    let result = analyze_in_en(source);
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|err| err.is_error())
        .collect();
    assert_eq!(errors.len(), 1, "diagnostics: {:?}", result.diagnostics);
    assert_eq!(
        errors[0].diagnostic_id,
        Some(DiagnosticId::FailableCallRequiresHandler)
    );
    assert_eq!(
        usize::try_from(errors[0].span.start).expect("span offset fits"),
        source.rfind(needle).expect("needle present in source")
    );
}

// ── Positive: length-expression lower-bound guards ────────────────────────

#[test]
fn length_gt_zero_discharges_at_zero_slice_and_last() {
    accepted(
        "fn first(list<signed> xs) → signed {\n\
         if xs.length() ≻ 0 {\n\
             let list<signed> head ← xs.slice(0, 1)\n\
             return xs.at(0) + xs.at(xs.length() - 1) + head.length()\n\
         }\n\
         return 0\n\
         }",
    );
}

#[test]
fn length_gte_two_discharges_indices_zero_and_one() {
    accepted(
        "fn pair_sum(list<signed> xs) → signed {\n\
         if xs.length() ≽ 2 {\n\
             let list<signed> prefix ← xs.slice(0, 2)\n\
             return xs.at(0) + xs.at(1) + xs.at(xs.length() - 2) + prefix.length()\n\
         }\n\
         return 0\n\
         }",
    );
}

#[test]
fn symmetric_length_comparisons_discharge_constant_indices() {
    accepted(
        "fn sym_gt(list<signed> xs) → signed {\n\
         if 0 ≺ xs.length() {\n\
             return xs.at(0)\n\
         }\n\
         return 0\n\
         }",
    );
    accepted(
        "fn sym_gte(list<signed> xs) → signed {\n\
         if 2 ≼ xs.length() {\n\
             return xs.at(0) + xs.at(1)\n\
         }\n\
         return 0\n\
         }",
    );
}

#[test]
fn length_eq_positive_and_neq_zero_discharge_indices() {
    accepted(
        "fn exact_two(list<signed> xs) → signed {\n\
         if xs.length() ≡ 2 {\n\
             return xs.at(0) + xs.at(1)\n\
         }\n\
         return 0\n\
         }",
    );
    accepted(
        "fn non_empty(list<signed> xs) → signed {\n\
         if xs.length() ≢ 0 {\n\
             return xs.at(0)\n\
         }\n\
         return 0\n\
         }",
    );
}

#[test]
fn length_early_return_and_else_branches_narrow_fallthrough() {
    accepted(
        "fn guard_eq_zero(list<signed> xs) → signed {\n\
         if xs.length() ≡ 0 { return 0 }\n\
         return xs.at(0)\n\
         }",
    );
    accepted(
        "fn guard_lt_two(list<signed> xs) → signed {\n\
         if xs.length() ≺ 2 { return 0 }\n\
         return xs.at(0) + xs.at(1)\n\
         }",
    );
    accepted(
        "fn guard_lte_one(list<signed> xs) → signed {\n\
         if xs.length() ≼ 1 { return 0 }\n\
         return xs.at(1)\n\
         }",
    );
    accepted(
        "fn guard_else_and_not(list<signed> xs) → signed {\n\
         if xs.length() ≡ 0 {\n\
             return 0\n\
         } else {\n\
             return xs.at(0)\n\
         }\n\
         }\n\
         fn guard_negated(list<signed> xs) → signed {\n\
         if ¬(xs.length() ≡ 0) {\n\
             return xs.at(0)\n\
         }\n\
         return 0\n\
         }",
    );
}

#[test]
fn length_guard_narrows_short_circuit_and_rhs() {
    accepted(
        "fn is_forty_two(list<signed> xs) → bool {\n\
         if xs.length() ≻ 0 and xs.at(0) ≡ 42 {\n\
             return true\n\
         }\n\
         return false\n\
         }",
    );
}

#[test]
fn length_lower_bounds_join_conservatively_across_branches() {
    accepted(
        "fn pick_second(list<signed> xs, bool flag) → signed {\n\
         if flag {\n\
             if xs.length() ≺ 3 { return 0 }\n\
         } else {\n\
             if xs.length() ≺ 2 { return 0 }\n\
         }\n\
         return xs.at(1)\n\
         }",
    );
    rejected_e1137(
        "fn pick_third(list<signed> xs, bool flag) → signed {\n\
         if flag {\n\
             if xs.length() ≺ 3 { return 0 }\n\
         } else {\n\
             if xs.length() ≺ 2 { return 0 }\n\
         }\n\
         return xs.at(2)\n\
         }",
    );
}

#[test]
fn immutable_string_length_guard_survives_user_calls() {
    accepted(
        "fn echo(signed n) → signed { return n }\n\
         fn head_char(string s) → char {\n\
         if s.length() ≻ 0 {\n\
             let signed ? ← echo(1)\n\
             let string prefix ← s.slice(0, 1)\n\
             let signed ? ← prefix.length()\n\
             return s.at(0)\n\
         }\n\
         return 'x'\n\
         }",
    );
}

// ── Positive: constant-offset endpoint guards ─────────────────────────────

#[test]
fn offset_plus_c_lt_length_discharges_i_and_i_plus_one() {
    accepted(
        "fn adj_sum(list<signed> xs, signed i) → signed {\n\
         if i ≽ 0 and i + 1 ≺ xs.length() {\n\
             let list<signed> win ← xs.slice(i, i + 2)\n\
             return xs.at(i) + xs.at(i + 1) + win.length()\n\
         }\n\
         return 0\n\
         }",
    );
}

#[test]
fn index_lt_length_minus_c_discharges_i_and_i_plus_one() {
    accepted(
        "fn adj_minus(list<signed> xs, signed i) → signed {\n\
         if i ≽ 0 and i ≺ xs.length() - 1 {\n\
             return xs.at(i) + xs.at(i + 1)\n\
         }\n\
         return 0\n\
         }",
    );
    accepted(
        "fn symmetric_offsets(list<signed> xs, signed i) → signed {\n\
         if i ≽ 0 and xs.length() ≻ i + 1 {\n\
             return xs.at(i + 1)\n\
         }\n\
         if i ≽ 0 and xs.length() - 1 ≻ i {\n\
             return xs.at(i + 1)\n\
         }\n\
         return 0\n\
         }",
    );
}

#[test]
fn non_strict_offset_guards_discharge_tight_indices() {
    accepted(
        "fn lte_minus_one(list<signed> xs, signed i) → signed {\n\
         if i ≽ 0 and i ≼ xs.length() - 1 {\n\
             return xs.at(i)\n\
         }\n\
         return 0\n\
         }\n\
         fn plus_one_lte_len(list<signed> xs, signed i) → signed {\n\
         if i ≽ 0 and i + 1 ≼ xs.length() {\n\
             let list<signed> win ← xs.slice(i, i + 1)\n\
             return xs.at(i) + win.length()\n\
         }\n\
         return 0\n\
         }\n\
         fn lte_minus_two(list<signed> xs, signed i) → signed {\n\
         if i ≽ 0 and i ≼ xs.length() - 2 {\n\
             return xs.at(i + 1)\n\
         }\n\
         return 0\n\
         }",
    );
}

#[test]
fn lower_bound_offset_guards_discharge_shifted_indices() {
    accepted(
        "fn prev_elem(list<signed> xs, signed i) → signed {\n\
         if i - 1 ≽ 0 and i ≺ xs.length() {\n\
             return xs.at(i - 1) + xs.at(i)\n\
         }\n\
         return 0\n\
         }\n\
         fn minus_one_floor(list<signed> xs, signed i) → signed {\n\
         if i ≽ -1 and i + 1 ≺ xs.length() {\n\
             return xs.at(i + 1)\n\
         }\n\
         if i + 1 ≽ 0 and i + 1 ≺ xs.length() {\n\
             return xs.at(i + 1)\n\
         }\n\
         return 0\n\
         }",
    );
}

#[test]
fn offset_guards_through_captured_immutable_length_binding() {
    accepted(
        "fn via_let_len(list<signed> xs, signed i) → signed {\n\
         let signed n ← xs.length()\n\
         if i ≽ 0 and i + 1 ≺ n {\n\
             return xs.at(i + 1)\n\
         }\n\
         if i ≽ 0 and n - 1 ≻ i {\n\
             return xs.at(i + 1)\n\
         }\n\
         return 0\n\
         }",
    );
}

#[test]
fn while_loop_with_offset_guard_discharges_before_increment() {
    accepted(
        "fn walk_unsigned(list<signed> xs) → signed {\n\
         mut signed total ← 0\n\
         mut u64 i ← 0\n\
         while i + 1 ≺ xs.length() {\n\
             total ← total + xs.at(i + 1)\n\
             i ← i + 1\n\
         }\n\
         return total\n\
         }",
    );
    accepted(
        "fn walk_signed_guarded(list<signed> xs) → signed {\n\
         mut signed total ← 0\n\
         mut signed i ← 0\n\
         while i ≽ 0 and i + 1 ≺ xs.length() {\n\
             total ← total + xs.at(i) + xs.at(i + 1)\n\
             i ← i + 1\n\
         }\n\
         return total\n\
         }",
    );
}

#[test]
fn assert_length_and_offset_guards_discharge_following_reads() {
    accepted(
        "fn assert_len(list<signed> xs) → signed {\n\
         assert xs.length() ≻ 0\n\
         return xs.at(0)\n\
         }",
    );
    accepted(
        "fn assert_offset(list<signed> xs, signed i) → signed {\n\
         assert i ≽ 0 and i + 1 ≺ xs.length()\n\
         return xs.at(i) + xs.at(i + 1)\n\
         }",
    );
    accepted(
        "fn assert_minus_offset(list<signed> xs, signed i) → signed {\n\
         assert i ≽ 0 and i ≺ xs.length() - 1\n\
         return xs.at(i + 1)\n\
         }",
    );
}

#[test]
fn unsigned_index_discharges_offset_guard_without_explicit_nonneg() {
    accepted(
        "fn walk_u64_if(list<signed> xs, u64 i) → signed {\n\
         if i + 1 ≺ xs.length() {\n\
             return xs.at(i) + xs.at(i + 1)\n\
         }\n\
         return 0\n\
         }",
    );
}

// ── Negative (E1137): unproven lengths and offsets ────────────────────────

#[test]
fn length_gt_zero_does_not_prove_index_one_or_slice_two() {
    rejected_e1137(
        "fn bad_idx(list<signed> xs) → signed {\n\
         if xs.length() ≻ 0 {\n\
             return xs.at(1)\n\
         }\n\
         return 0\n\
         }",
    );
    rejected_e1137(
        "fn bad_slice(list<signed> xs) → signed {\n\
         if xs.length() ≻ 0 {\n\
             return xs.slice(0, 2).length()\n\
         }\n\
         return 0\n\
         }",
    );
    rejected_e1137(
        "fn bad_minus_two(list<signed> xs) → signed {\n\
         if xs.length() ≻ 0 {\n\
             return xs.at(xs.length() - 2)\n\
         }\n\
         return 0\n\
         }",
    );
}

#[test]
fn length_gte_zero_and_neq_nonzero_do_not_prove_index_zero() {
    rejected_e1137(
        "fn gte_zero(list<signed> xs) → signed {\n\
         if xs.length() ≽ 0 {\n\
             return xs.at(0)\n\
         }\n\
         return 0\n\
         }",
    );
    rejected_e1137(
        "fn gt_neg_one(list<signed> xs) → signed {\n\
         if xs.length() ≻ -1 {\n\
             return xs.at(0)\n\
         }\n\
         return 0\n\
         }",
    );
    rejected_e1137(
        "fn neq_two(list<signed> xs) → signed {\n\
         if xs.length() ≢ 2 {\n\
             return xs.at(0)\n\
         }\n\
         return 0\n\
         }",
    );
    rejected_e1137(
        "fn eq_two_else(list<signed> xs) → signed {\n\
         if xs.length() ≡ 2 {\n\
             return 0\n\
         } else {\n\
             return xs.at(0)\n\
         }\n\
         }",
    );
}

#[test]
fn offset_guard_without_lower_bound_keeps_e1137() {
    rejected_e1137(
        "fn missing_nonneg_plus(list<signed> xs, signed i) → signed {\n\
         if i + 1 ≺ xs.length() {\n\
             return xs.at(i + 1)\n\
         }\n\
         return 0\n\
         }",
    );
    rejected_e1137(
        "fn missing_nonneg_minus(list<signed> xs, signed i) → signed {\n\
         if i ≺ xs.length() - 1 {\n\
             return xs.at(i + 1)\n\
         }\n\
         return 0\n\
         }",
    );
    rejected_e1137(
        "fn floor_neg_one_does_not_prove_bare_i(list<signed> xs, signed i) → signed {\n\
         if i ≽ -1 and i + 1 ≺ xs.length() {\n\
             return xs.at(i)\n\
         }\n\
         return 0\n\
         }",
    );
}

#[test]
fn offset_guard_rejects_past_end_and_nonstrict_end() {
    rejected_e1137(
        "fn plus_two_unproven(list<signed> xs, signed i) → signed {\n\
         if i ≽ 0 and i + 1 ≺ xs.length() {\n\
             return xs.at(i + 2)\n\
         }\n\
         return 0\n\
         }",
    );
    rejected_e1137(
        "fn nonstrict_plus_one(list<signed> xs, signed i) → signed {\n\
         if i ≽ 0 and i + 1 ≼ xs.length() {\n\
             return xs.at(i + 1)\n\
         }\n\
         return 0\n\
         }",
    );
    rejected_e1137(
        "fn nonstrict_minus_one(list<signed> xs, signed i) → signed {\n\
         if i ≽ 0 and i ≼ xs.length() - 1 {\n\
             return xs.at(i + 1)\n\
         }\n\
         return 0\n\
         }",
    );
    rejected_e1137(
        "fn minus_one_lt_len_allows_i_eq_len(list<signed> xs, signed i) → signed {\n\
         if i ≽ 0 and i - 1 ≺ xs.length() {\n\
             return xs.at(i)\n\
         }\n\
         return 0\n\
         }",
    );
}

// ── Negative (E1137): invalidation on mutation and reassignment ───────────

#[test]
fn mutation_invalidates_length_lower_bound_proof() {
    final_call_needs_handler(
        "fn mutate_after_len(mut list<signed> xs) → signed {\n\
         if xs.length() ≻ 0 {\n\
             let signed first ← xs.at(0)\n\
             xs.append(first)\n\
             return xs.at(0)\n\
         }\n\
         return 0\n\
         }",
        "xs.at(0)",
    );
    final_call_needs_handler(
        "fn echo(signed n) → signed { return n }\n\
         fn call_after_len(list<signed> xs) → signed {\n\
         if xs.length() ≻ 0 {\n\
             let signed first ← xs.at(0)\n\
             let signed ? ← echo(first)\n\
             return xs.at(0)\n\
         }\n\
         return 0\n\
         }",
        "xs.at(0)",
    );
    final_call_needs_handler(
        "fn mutate_after_assert_len(mut list<signed> xs) → signed {\n\
         assert xs.length() ≻ 0\n\
         let signed first ← xs.at(0)\n\
         xs.append(first)\n\
         return xs.at(0)\n\
         }",
        "xs.at(0)",
    );
}

#[test]
fn mutation_invalidates_offset_endpoint_proof() {
    final_call_needs_handler(
        "fn mutate_after_offset(mut list<signed> xs, signed i) → signed {\n\
         if i ≽ 0 and i + 1 ≺ xs.length() {\n\
             let signed a ← xs.at(i + 1)\n\
             xs.append(a)\n\
             return xs.at(i + 1)\n\
         }\n\
         return 0\n\
         }",
        "xs.at(i + 1)",
    );
    final_call_needs_handler(
        "fn echo(signed n) → signed { return n }\n\
         fn call_after_offset(list<signed> xs, signed i) → signed {\n\
         if i ≽ 0 and i + 1 ≺ xs.length() {\n\
             let signed a ← xs.at(i + 1)\n\
             let signed ? ← echo(a)\n\
             return xs.at(i + 1)\n\
         }\n\
         return 0\n\
         }",
        "xs.at(i + 1)",
    );
}

#[test]
fn reassigning_index_invalidates_offset_proof() {
    final_call_needs_handler(
        "fn rebind_i(list<signed> xs, mut signed i) → signed {\n\
         if i ≽ 0 and i + 1 ≺ xs.length() {\n\
             let signed a ← xs.at(i + 1)\n\
             i ← i + 1\n\
             return a + xs.at(i + 1)\n\
         }\n\
         return 0\n\
         }",
        "xs.at(i + 1)",
    );
    final_call_needs_handler(
        "fn read_after_inc_in_while(list<signed> xs) → signed {\n\
         mut signed total ← 0\n\
         mut u64 i ← 0\n\
         while i + 1 ≺ xs.length() {\n\
             total ← total + xs.at(i + 1)\n\
             i ← i + 1\n\
             total ← total + xs.at(i + 1)\n\
         }\n\
         return total\n\
         }",
        "xs.at(i + 1)",
    );
}

#[test]
fn condition_rhs_call_kills_lhs_length_bound_and_inner_assert_does_not_escape() {
    rejected_e1137(
        "fn touch() → bool { return true }\n\
         fn rhs_kills_len(list<signed> xs) → signed {\n\
         if xs.length() ≻ 0 and touch() {\n\
             return xs.at(0)\n\
         }\n\
         return 0\n\
         }",
    );
    rejected_e1137(
        "fn scoped_assert(list<signed> xs, bool flag) → signed {\n\
         if flag {\n\
             assert xs.length() ≻ 0\n\
         }\n\
         return xs.at(0)\n\
         }",
    );
}

#[test]
fn wrapping_and_saturating_conversions_do_not_discharge_offset_access() {
    // Explicit wrapping in the guard (`(i + 1) ↦ wrapping<u8>`) can reduce
    // 256 to 0, so it must not prove `i + 1 ≺ xs.length()`.
    rejected_e1137(
        "fn wrap_in_guard(list<signed> xs, signed i) → signed {\n\
         if i ≽ 0 and ((i + 1) ↦ wrapping<u8>) ≺ xs.length() {\n\
             return xs.at(i + 1)\n\
         }\n\
         return 0\n\
         }",
    );
    // Explicit wrapping/saturating at the access site must not retain the
    // offset proof from `i + 1 ≺ xs.length()`.
    for target in ["wrapping<u8>", "saturating<u8>"] {
        rejected_e1137(&format!(
            "fn policy_at_access(list<signed> xs, signed i) → signed {{\n\
             if i ≽ 0 and i + 1 ≺ xs.length() {{\n\
                 return xs.at((i + 1) ↦ {target})\n\
             }}\n\
             return 0\n\
             }}"
        ));
    }
}

// ── Unit algebra proofs: LiveLength offset endpoints and length bounds ────

#[test]
fn live_length_offset_hull_obeys_lattice_laws_and_shift_overflow_fails_closed() {
    let source = DefId(42);
    let len = |offset| BoundKey::LiveLength {
        source,
        version: 0,
        offset,
    };
    let sides = [
        None,
        Some(Endpoint::new(len(-2), false)),
        Some(Endpoint::new(len(-1), true)),
        Some(Endpoint::new(len(-1), false)),
        Some(Endpoint::new(len(0), true)),
        Some(Endpoint::new(len(0), false)),
        Some(Endpoint::new(len(1), true)),
    ];
    let probes = [
        (len(-2), false),
        (len(-1), true),
        (len(-1), false),
        (len(0), true),
        (len(0), false),
        (len(1), true),
    ];

    for hi_a in &sides {
        let a = IntRange {
            lo: None,
            hi: hi_a.clone(),
            extra_hi: Vec::new(),
        };
        assert_eq!(a.hull(&a), (!a.is_unbounded()).then_some(a.clone()));
        for hi_b in &sides {
            let b = IntRange {
                lo: None,
                hi: hi_b.clone(),
                extra_hi: Vec::new(),
            };
            assert_eq!(a.hull(&b), b.hull(&a), "hull must commute");
            let Some(joined) = a.hull(&b) else { continue };
            for (key, strict) in &probes {
                if joined.proves_at_most(key, *strict) {
                    assert!(
                        a.proves_at_most(key, *strict) && b.proves_at_most(key, *strict),
                        "hull({a:?}, {b:?}) over-proves {key:?} strict={strict}"
                    );
                }
            }
        }
    }

    // Checked shift rejects i128 overflow rather than wrapping.
    assert_eq!(Endpoint::new(len(i128::MAX), true).shift(1), None);
    assert_eq!(Endpoint::new(len(i128::MIN), false).shift(-1), None);
    assert_eq!(
        Endpoint::new(len(-1), true).shift(1),
        Some(Endpoint::new(len(0), true))
    );

    // Stale version fails closed in proves_at_most even with a recorded min_length.
    let mut flow = RangeFlow::default();
    let stale_key = flow.live_length(source);
    flow.assume_min_length(source, 3);
    assert!(flow.proves_at_most(&IntRange::exact(BoundKey::Const(2)), &stale_key, true));
    assert!(!flow.proves_at_most(&IntRange::exact(BoundKey::Const(3)), &stale_key, true));
    flow.drop_subject(source);
    assert!(!flow.proves_at_most(&IntRange::exact(BoundKey::Const(0)), &stale_key, true));
    let fresh_key = flow.live_length(source);
    assert!(!flow.proves_at_most(&IntRange::exact(BoundKey::Const(0)), &fresh_key, true));
}
