//! Interval flow facts (prior work, slices 1-2): the fact value, branch
//! scoping, short-circuit composition, the normal-edge hull, symbolic bound
//! identity and the closed invalidation rule.
//!
//! Nothing in the checker produces interval facts yet. The source-level tests
//! drive the machinery through the test-only probe in `flow_range_probe.rs`
//! (producer `x <op> bound`, observer = the interval held at each read of a
//! binding). Fixtures use latin spellings because the unit-test harness
//! compiles bare source without the en-locale lex pack.

use super::flow_range::{AxisIdentity, BoundKey, IntRange, RangeFlow, axis_bound};
use super::flow_range_probe::{clear_reads, reads_of};
use crate::test_support;
use crate::{IndexExpr, IndexInferState, RuntimeExtentId, TypeTable};
use radix_hir::DefId;

fn c(value: i128) -> BoundKey {
    BoundKey::Const(value)
}

fn below(value: i128) -> IntRange {
    IntRange::from_hi(c(value), true)
}

fn at_least(value: i128) -> IntRange {
    IntRange::from_lo(c(value), false)
}

fn above(value: i128) -> IntRange {
    IntRange::from_lo(c(value), true)
}

/// `< value` as a guard on an integer produces it: the adjacent non-strict
/// integer.
fn lt(value: i128) -> IntRange {
    IntRange::from_hi(c(value - 1), false)
}

/// `[lo, hi)` as guards on an integer produce it.
fn band(lo: i128, hi: i128) -> IntRange {
    at_least(lo).meet(&lt(hi))
}

/// Check `source`, require it to be accepted, and return the interval held at
/// each read of `name`, in source order.
fn reads(source: &str, name: &str) -> Vec<Option<IntRange>> {
    clear_reads();
    let result = test_support::analyze_source_la(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    reads_of(name)
}

fn int_fn(body: &str) -> String {
    format!(
        "functio g(signatus a) → signatus {{ redde a }}\n\
         functio f(signatus x) → signatus {{\n    varia signatus n ← 0\n{body}\n    redde n\n}}"
    )
}

// ── slice 1: then/else scoping ────────────────────────────────────────────

#[test]
fn then_and_else_edges_carry_opposite_bounds() {
    let source = int_fn("    si x ≺ 10 { n ← x } secus { n ← x }\n    n ← x");
    assert_eq!(
        reads(&source, "x"),
        vec![None, Some(lt(10)), Some(at_least(10)), None],
        "the facts neither cross into the other edge nor escape the join"
    );
}

#[test]
fn a_fact_does_not_escape_a_branch_without_else() {
    let source = int_fn("    si x ≺ 10 { n ← x }\n    n ← x");
    assert_eq!(reads(&source, "x"), vec![None, Some(lt(10)), None]);
}

#[test]
fn a_diverging_edge_contributes_nothing_to_the_continuation() {
    let source = "functio f(signatus x) → signatus {\n    si x ≺ 10 { redde 0 }\n    redde x\n}";
    assert_eq!(reads(source, "x"), vec![None, Some(at_least(10))]);
}

// ── slice 1: short-circuit and / or / not ─────────────────────────────────

#[test]
fn and_holds_the_left_fact_while_the_right_conjunct_is_checked() {
    let source = int_fn("    si x ≽ 0 et x ≺ 10 { n ← x }\n    n ← x");
    assert_eq!(
        reads(&source, "x"),
        vec![None, Some(at_least(0)), Some(band(0, 10)), None],
        "right conjunct sees the left fact; the body sees both; neither escapes"
    );
}

#[test]
fn and_learns_nothing_on_the_else_edge() {
    let source = int_fn("    si x ≽ 0 et x ≺ 10 { n ← 1 } secus { n ← x }");
    assert_eq!(
        reads(&source, "x"),
        vec![None, Some(at_least(0)), None],
        "the falsity of a conjunction forces neither conjunct"
    );
}

#[test]
fn diverging_or_leaves_both_negations_for_the_rest_of_the_block() {
    let source =
        "functio f(signatus x) → signatus {\n    si x ≺ 0 aut x ≽ 10 { redde 0 }\n    redde x\n}";
    assert_eq!(
        reads(source, "x"),
        vec![None, Some(at_least(0)), Some(band(0, 10))],
        "`aut` narrows its own right operand with the negated left fact; the fallthrough has both"
    );
}

#[test]
fn not_swaps_the_edges() {
    let source = int_fn("    si ¬ (x ≺ 10) { n ← x } secus { n ← x }");
    assert_eq!(
        reads(&source, "x"),
        vec![None, Some(at_least(10)), Some(lt(10))]
    );
}

// ── slice 1: normal-edge joins ────────────────────────────────────────────

#[test]
fn joined_edges_keep_the_hull_of_each_side() {
    let source =
        int_fn("    si x ≽ 0 {\n        si x ≺ 5 { n ← 1 } secus { n ← 2 }\n        n ← x\n    }");
    assert_eq!(
        reads(&source, "x"),
        vec![None, Some(at_least(0)), Some(at_least(0))],
        "inner then-edge is [0,5), else-edge is [5,∞): lower min(0,5)=0, upper \
         is bounded on one edge only so it is dropped"
    );
}

#[test]
fn edges_that_agree_keep_the_fact_after_the_join() {
    let source =
        int_fn("    si x ≺ 10 {\n        si x ≽ 0 { n ← 1 } secus { n ← 2 }\n        n ← x\n    }");
    assert_eq!(
        reads(&source, "x"),
        vec![None, Some(lt(10)), Some(lt(10))],
        "inner edges are [0,10) and (-∞,0): the upper hull is the weaker `< 10`, \
         and the outer fact is on both edges"
    );
}

#[test]
fn a_rebind_inside_one_edge_drops_the_fact_at_the_join() {
    let source = "functio f(varia signatus x) → signatus {\n    varia signatus n ← 0\n    si x ≺ 10 {\n        si n ≺ 1 { x ← 3 } secus { n ← 1 }\n        n ← x\n    }\n    redde n\n}";
    let after_join = reads(source, "x").last().cloned().expect("a read");
    assert_eq!(after_join, None);
}

// ── slice 1: interval algebra ─────────────────────────────────────────────

#[test]
fn hull_takes_the_weaker_endpoint_and_drops_incomparable_sides() {
    // lower: weaker is the smaller value; equal values keep strictness only
    // when both are strict.
    assert_eq!(at_least(0).hull(&at_least(5)), Some(at_least(0)));
    assert_eq!(above(3).hull(&at_least(3)), Some(at_least(3)));
    assert_eq!(above(3).hull(&above(3)), Some(above(3)));
    // upper: weaker is the larger value.
    assert_eq!(below(4).hull(&below(9)), Some(below(9)));
    // a side bounded on one edge only is dropped; nothing left means no fact.
    assert_eq!(at_least(0).hull(&below(9)), None);
    let live = BoundKey::LiveLength {
        source: DefId(7),
        version: 0,
        offset: 0,
    };
    assert_eq!(
        IntRange::from_hi(live, true).hull(&below(9)),
        None,
        "a literal and a symbolic bound cannot be compared"
    );
}

#[test]
fn meet_keeps_the_stronger_endpoint() {
    assert_eq!(at_least(0).meet(&at_least(5)), at_least(5));
    assert_eq!(above(5).meet(&at_least(5)), above(5));
    assert_eq!(below(4).meet(&below(9)), below(4));
}

#[test]
fn interval_queries_follow_strictness() {
    let range = at_least(0).meet(&below(10));
    assert!(range.proves_at_least(&c(0), false));
    assert!(!range.proves_at_least(&c(0), true));
    assert!(range.proves_at_most(&c(10), true));
    assert!(range.proves_at_most(&c(11), true));
    assert!(!range.proves_at_most(&c(9), false));
}

// ── slice 2: stable bound identities ──────────────────────────────────────

fn axis(types: &mut TypeTable, infer: &mut IndexInferState, expr: IndexExpr) -> Option<BoundKey> {
    let id = types.intern_index(expr);
    axis_bound(types, infer, id)
}

#[test]
fn equal_axis_sources_give_equal_bounds_even_from_distinct_index_ids() {
    let mut types = TypeTable::new();
    let mut infer = IndexInferState::new();
    let width = radix_lexer::Symbol(1);
    let height = radix_lexer::Symbol(2);
    let first = axis(&mut types, &mut infer, IndexExpr::Param(width));
    let second = axis(&mut types, &mut infer, IndexExpr::Param(width));
    assert!(first.is_some());
    assert_eq!(first, second, "same size parameter, distinct arena ids");
    assert_ne!(
        first,
        axis(&mut types, &mut infer, IndexExpr::Param(height))
    );

    let origin =
        |binding| IndexExpr::Runtime(RuntimeExtentId::TensorBindingAxis { binding, axis: 0 });
    assert_eq!(
        axis(&mut types, &mut infer, origin(DefId(5))),
        axis(&mut types, &mut infer, origin(DefId(5)))
    );
    assert_ne!(
        axis(&mut types, &mut infer, origin(DefId(5))),
        axis(&mut types, &mut infer, origin(DefId(6))),
        "another tensor's axis is not this tensor's axis"
    );
    assert_ne!(
        axis(&mut types, &mut infer, origin(DefId(5))),
        axis(
            &mut types,
            &mut infer,
            IndexExpr::Runtime(RuntimeExtentId::TensorBindingAxis {
                binding: DefId(5),
                axis: 1
            })
        ),
        "another axis of the same tensor"
    );
}

#[test]
fn literal_and_affine_axes_fold_and_unresolved_holes_prove_nothing() {
    let mut types = TypeTable::new();
    let mut infer = IndexInferState::new();
    let seven = types.intern_index(IndexExpr::Literal(7));
    let shifted = axis(
        &mut types,
        &mut infer,
        IndexExpr::Affine {
            base: seven,
            offset: 1,
        },
    );
    assert_eq!(shifted, Some(c(8)));
    assert_eq!(axis(&mut types, &mut infer, IndexExpr::Literal(8)), shifted);

    let symbolic = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(1)));
    let plus_one = axis(
        &mut types,
        &mut infer,
        IndexExpr::Affine {
            base: symbolic,
            offset: 1,
        },
    );
    assert!(matches!(
        plus_one,
        Some(BoundKey::Axis(AxisIdentity::Affine { offset: 1, .. }))
    ));
    assert_ne!(
        plus_one,
        axis(
            &mut types,
            &mut infer,
            IndexExpr::Param(radix_lexer::Symbol(1))
        ),
        "N + 1 is not N"
    );

    let hole = infer.fresh_hole(&mut types);
    assert_eq!(axis_bound(&mut types, &mut infer, hole), None);
    assert_eq!(axis(&mut types, &mut infer, IndexExpr::Unspecified), None);

    let six = types.intern_index(IndexExpr::Literal(6));
    assert_eq!(
        axis(
            &mut types,
            &mut infer,
            IndexExpr::Divide {
                numerator: six,
                divisor: 0,
            },
        ),
        None,
        "a malformed zero divisor must not panic or establish an axis bound"
    );
}

#[test]
fn an_axis_bound_proves_an_access_against_the_same_extent_only() {
    let mut types = TypeTable::new();
    let mut infer = IndexInferState::new();
    let width = radix_lexer::Symbol(1);
    let bound = |types: &mut TypeTable, infer: &mut IndexInferState, name| {
        axis(types, infer, IndexExpr::Param(name)).expect("param axis")
    };
    let index_fact = IntRange::from_hi(bound(&mut types, &mut infer, width), true);
    assert!(index_fact.proves_at_most(&bound(&mut types, &mut infer, width), true));
    assert!(
        !index_fact.proves_at_most(&bound(&mut types, &mut infer, radix_lexer::Symbol(2)), true)
    );
}

#[test]
fn a_live_length_identity_is_tied_to_the_source_and_its_version() {
    let mut flow = RangeFlow::default();
    let s = DefId(100);
    let t = DefId(101);
    let first = flow.live_length(s);
    assert_eq!(first, flow.live_length(s));
    assert_ne!(first, flow.live_length(t), "another source");
    flow.drop_subject(s);
    assert_eq!(
        flow.live_length(s),
        first,
        "a store to a source that no fact is bounded by moves nothing"
    );
    let fact = IntRange::from_hi(first.clone(), true);
    flow.assume(DefId(1), &fact);
    flow.drop_subject(s);
    assert_ne!(
        flow.live_length(s),
        first,
        "the old length identity is gone"
    );
    assert!(flow.get(DefId(1)).is_none(), "the fact bounded by it died");
}

#[test]
fn a_stale_length_never_survives_a_kill_even_across_a_restore_join() {
    let mut flow = RangeFlow::default();
    let s = DefId(100);
    let x = DefId(1);
    flow.assume(x, &IntRange::from_hi(flow.live_length(s), true));
    let incoming = flow.snapshot();
    // One edge mutates `s` (kill), the other does not.
    flow.kill_mutable_sources(|_| true, |_| false);
    let mutated = flow.snapshot();
    flow.restore(&incoming);
    let untouched = flow.snapshot();
    let joined = flow.join(&incoming, &[&mutated, &untouched]);
    flow.restore(&joined);
    assert!(flow.get(x).is_none(), "the mutated edge has no fact");
    assert_ne!(
        flow.live_length(s),
        incoming_length(&incoming, s),
        "the versions differed across edges, so the join minted a fresh one"
    );
}

fn incoming_length(snapshot: &super::flow_range::RangeSnapshot, source: DefId) -> BoundKey {
    let mut flow = RangeFlow::default();
    flow.restore(snapshot);
    flow.live_length(source)
}

// ── slice 2: invalidation (closed rule) ───────────────────────────────────

const LIST: &str = "functio g(signatus a) → signatus { redde a }\n\
functio h(varia lista<signatus> l) → vacuum { l.appende(1) }\n\
functio eat(own lista<signatus> l) → vacuum { nota l.longitudo() }\n\
functio peek(lista<signatus> l) → vacuum { nota l.longitudo() }\n";

fn list_fn(body: &str) -> String {
    format!(
        "{LIST}functio f(varia lista<signatus> s, signatus x) → signatus {{\n    varia signatus n ← 0\n{body}\n    redde n\n}}"
    )
}

fn is_live_length_bound(range: &Option<IntRange>) -> bool {
    matches!(
        range,
        Some(IntRange {
            hi: Some(super::flow_range::Endpoint {
                key: BoundKey::LiveLength { .. },
                strict: true
            }),
            lo: None,
            ..
        })
    )
}

fn list_fn_with(params: &str, body: &str) -> String {
    format!(
        "{LIST}functio f({params}, signatus x) → signatus {{\n    varia signatus n ← 0\n{body}\n    redde n\n}}"
    )
}

/// `effect` runs between two reads of `x` inside `si x ≺ s.longitudo()`: the
/// first read must see the live-length bound, the second must see nothing.
fn assert_effect_kills_length_bound(params: &str, effect: &str) {
    let source = list_fn_with(
        params,
        &format!(
            "    si x ≺ s.longitudo() {{\n        n ← x\n        {effect}\n        n ← x\n    }}"
        ),
    );
    let seen = reads(&source, "x");
    assert_eq!(seen.len(), 3, "{seen:?}");
    assert!(
        is_live_length_bound(&seen[1]),
        "before the effect: {seen:?}"
    );
    assert_eq!(seen[2], None, "after `{effect}`: {seen:?}");
}

#[test]
fn a_mutable_lists_length_bound_is_usable_until_the_list_is_touched() {
    let source = list_fn("    si x ≺ s.longitudo() { n ← x }");
    let seen = reads(&source, "x");
    assert!(is_live_length_bound(&seen[1]), "{seen:?}");
}

#[test]
fn a_mutating_intrinsic_kills_the_length_bound() {
    assert_effect_kills_length_bound("varia lista<signatus> s", "s.appende(1)");
}

#[test]
fn a_projected_store_kills_the_length_bound() {
    assert_effect_kills_length_bound("varia lista<signatus> s", "s[0] ← 5");
}

#[test]
fn a_field_store_kills_the_length_bound() {
    // A store through a projection may reach any mutable source through an
    // alias, even one that shares nothing with the bound's list.
    let source = format!(
        "genus Cella {{\n    varia signatus k\n}}\n{LIST}functio f(varia lista<signatus> s, varia Cella p, signatus x) → signatus {{\n    varia signatus n ← 0\n    si x ≺ s.longitudo() {{\n        n ← x\n        p.k ← 5\n        n ← x\n    }}\n    redde n\n}}"
    );
    let seen = reads(&source, "x");
    assert!(is_live_length_bound(&seen[1]), "{seen:?}");
    assert_eq!(seen[2], None, "{seen:?}");
}

#[test]
fn a_mutref_call_kills_the_length_bound() {
    assert_effect_kills_length_bound("varia lista<signatus> s", "h(varia s)");
}

#[test]
fn a_move_call_kills_the_length_bound() {
    assert_effect_kills_length_bound("own lista<signatus> s", "eat(own s)");
}

#[test]
fn even_a_read_only_call_kills_in_version_one() {
    // Closed rule: there is no purity contract yet, so a call that takes the
    // list read-only still ends facts about it.
    assert_effect_kills_length_bound("varia lista<signatus> s", "peek(s)");
}

#[test]
fn an_unknown_indirect_call_kills_the_length_bound() {
    assert_effect_kills_length_bound(
        "varia lista<signatus> s, (signatus) → signatus unknown",
        "n ← unknown(1)",
    );
}

#[test]
fn a_write_through_a_mutable_alias_kills_the_length_bound() {
    // The bound names `s`; the write goes through the alias `r`.
    let source = list_fn(
        "    varia lista<signatus> r ← s\n    si x ≺ s.longitudo() {\n        n ← x\n        r.appende(1)\n        n ← x\n    }",
    );
    let seen = reads(&source, "x");
    assert!(is_live_length_bound(&seen[1]), "{seen:?}");
    assert_eq!(seen[2], None, "{seen:?}");
}

#[test]
fn a_closure_that_writes_a_captured_mut_kills_facts_when_it_is_called() {
    let source = "functio f(signatus x) → signatus {\n    varia signatus c ← 0\n    sit () → signatus bump ← functio () → signatus {\n        c ← c + 1\n        redde c\n    }\n    si c ≺ 10 {\n        bump()\n        redde c\n    }\n    redde 0\n}";
    let seen = reads(source, "c");
    let after_call = seen.iter().rev().nth(1).cloned().expect("reads of c");
    assert_eq!(
        after_call, None,
        "`c` is mutable and the closure call may have written it: {seen:?}"
    );
}

#[test]
fn a_call_kills_a_mutable_binding_fact_but_not_a_let_fact() {
    let source = "functio g(signatus a) → signatus { redde a }\nfunctio f(varia signatus m, signatus x) → signatus {\n    varia signatus n ← 0\n    si m ≺ 10 et x ≺ 10 {\n        n ← g(1)\n        n ← m + x\n    }\n    redde n\n}";
    let m = reads(source, "m");
    let x = reads(source, "x");
    assert_eq!(m.last().cloned().flatten(), None, "mutable subject: killed");
    assert_eq!(
        x.last().cloned().flatten(),
        Some(lt(10)),
        "an immutable parameter cannot be written by the call: its fact survives"
    );
}

#[test]
fn a_captured_immutable_endpoint_survives_calls() {
    let source = "functio g(signatus a) → signatus { redde a }\nfunctio f(varia lista<signatus> s, signatus x, signatus end) → signatus {\n    varia signatus n ← 0\n    si x ≺ end {\n        s.appende(1)\n        n ← g(1)\n        n ← x\n    }\n    redde n\n}";
    let seen = reads(source, "x");
    assert!(
        matches!(
            seen.last(),
            Some(Some(IntRange {
                hi: Some(super::flow_range::Endpoint {
                    key: BoundKey::Binding(_),
                    strict: true
                }),
                lo: None,
                ..
            }))
        ),
        "`x ≺ end` is about two immutable bindings: {seen:?}"
    );
}

#[test]
fn an_immutable_list_loses_its_length_bound_across_calls() {
    // Was `..._keeps_...`: that trusted an immutable list's length, but `sit
    // xs ← ys` and an unmarked parameter beside a `varia` one name the same
    // list a write can shrink.
    let source = "functio g(signatus a) → signatus { redde a }\nfunctio f(lista<signatus> s, signatus x) → signatus {\n    varia signatus n ← 0\n    si x ≺ s.longitudo() {\n        n ← g(1)\n        n ← x\n    }\n    redde n\n}";
    let seen = reads(source, "x");
    assert!(
        !is_live_length_bound(seen.last().expect("a read")),
        "{seen:?}"
    );
}

#[test]
fn an_immutable_text_keeps_its_length_bound_across_calls() {
    // A text value is never written in place: no other name changes its length.
    let source = "functio g(signatus a) → signatus { redde a }\nfunctio f(textus s, signatus x) → signatus {\n    varia signatus n ← 0\n    si x ≺ s.longitudo() {\n        n ← g(1)\n        n ← x\n    }\n    redde n\n}";
    let seen = reads(source, "x");
    assert!(
        is_live_length_bound(seen.last().expect("a read")),
        "{seen:?}"
    );
}

#[test]
fn a_rebound_binding_loses_its_fact_and_a_loop_that_calls_drops_entry_facts() {
    let source = "functio g(signatus a) → signatus { redde a }\nfunctio f(varia signatus m) → signatus {\n    varia signatus n ← 0\n    si m ≺ 10 {\n        itera ∞ donec n ≽ 3 {\n            n ← g(n)\n            n ← m\n        }\n    }\n    redde n\n}";
    let seen = reads(source, "m");
    assert_eq!(
        seen.last().cloned().flatten(),
        None,
        "the loop body calls: the pre-loop fact on mutable `m` does not enter it"
    );
}

#[test]
fn assert_membership_seeds_dominating_range_and_retracts_at_block_end() {
    let source = "functio f(signatus x, bivalens flag) → signatus {\n    varia signatus n ← 0\n    si flag {\n        adfirma x ∈ 1 … 4096\n        n ← x\n    }\n    n ← x\n    redde n\n}";
    let seen = reads(source, "x");
    let expected_range = at_least(1).meet(&IntRange::from_hi(c(4096), false));
    assert_eq!(
        seen,
        vec![None, Some(expected_range), None],
        "assert must dominate later reads in its block and not survive unconstrained else: {seen:?}"
    );
}

#[test]
fn require_and_assert_narrow_size_params_and_equal_list_lengths() {
    let proven_size_src = "@ nucleum\nfunctio f<magnitudo H>(tensor<f32, [4096]> tabula, tensor<f32, [H]> scale, varia tensor<f32, [H]> out) → vacuum {\n    adfirma H ∈ 1 … 4096\n    itera ex scale apud [h] filum lane sit s {\n        out[[h]] ← s + tabula[[h]]\n    }\n}";
    let size_ok = test_support::analyze_source_la(proven_size_src);
    assert!(
        size_ok
            .diagnostics
            .iter()
            .all(|diag| diag.diagnostic_id
                != Some(radix_diagnostics::DiagnosticId::UnprovenKernelIndex)),
        "`adfirma H ∈ 1 … 4096` must narrow `H` so kernel coordinate `h ∈ [0, H-1]` proves `tabula[[h]]` in `[4096]`: {:?}",
        size_ok.diagnostics
    );

    let unbounded_size_src = "@ nucleum\nfunctio f<magnitudo H>(tensor<f32, [4096]> tabula, tensor<f32, [H]> scale, varia tensor<f32, [H]> out) → vacuum {\n    itera ex scale apud [h] filum lane sit s {\n        out[[h]] ← s + tabula[[h]]\n    }\n}";
    let size_err = test_support::analyze_source_la(unbounded_size_src);
    assert!(
        size_err
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::UnprovenKernelIndex)),
        "without `adfirma H ∈ 1 … 4096`, `tabula[[h]]` must warn as unproven: {:?}",
        size_err.diagnostics
    );

    let eq_src = format!(
        "{LIST}functio f(lista<signatus> a, lista<signatus> b, signatus i) → signatus ⇥ textus {{\n    requirit a.longitudo() ≡ b.longitudo() iace \"len\"\n    si i ≽ 0 et i ≺ a.longitudo() {{\n        redde b[i]\n    }}\n    redde 0\n}}"
    );
    let result = test_support::analyze_source_la(&eq_src);
    assert!(
        result.is_ok(),
        "top-of-function require on lengths must unify `b.longitudo()` with `a.longitudo()`: {:?}",
        result.diagnostics
    );
}

#[test]
fn equal_counts_follow_branch_joins_and_undo() {
    use crate::tensor_type_directed::CountTerm;
    let term = |coefficient, factors| CountTerm {
        coefficient,
        factors,
    };
    let a = term(1, vec![radix_lexer::Symbol(1), radix_lexer::Symbol(2)]);
    let b = term(1, vec![radix_lexer::Symbol(3)]);
    let zero = term(0, vec![]);
    let other = term(2, vec![radix_lexer::Symbol(3)]);
    let mut flow = RangeFlow::default();
    let incoming = flow.snapshot();
    assert!(flow.assume_equal_counts(zero, b.clone()).is_none());
    let undo = flow.assume_equal_counts(a.clone(), b.clone()).unwrap();
    assert!(flow.proves_equal_counts(&b, &a));
    assert!(!flow.proves_equal_counts(&a, &other));
    assert!(flow.assume_equal_counts(b.clone(), a.clone()).is_none());
    let proved = flow.snapshot();
    let joined = flow.join(&incoming, &[&proved, &incoming]);
    flow.restore(&joined);
    assert!(!flow.proves_equal_counts(&a, &b));
    flow.restore(&incoming);
    flow.assume_equal_counts(b.clone(), a.clone()).unwrap();
    let reversed = flow.snapshot();
    let joined = flow.join(&incoming, &[&proved, &reversed]);
    flow.restore(&joined);
    assert!(flow.proves_equal_counts(&a, &b));
    flow.retract_equal_counts(&undo);
    assert!(!flow.proves_equal_counts(&a, &b));
}

#[test]
fn equal_counts_prove_transitive_scaled_and_shared_factor_equalities() {
    use crate::tensor_type_directed::CountTerm;
    let term = |coefficient, factors| CountTerm {
        coefficient,
        factors,
    };
    let s = radix_lexer::Symbol;
    let mut flow = RangeFlow::default();

    // Pure-literal distinct terms are never recorded as count facts.
    assert!(
        flow.assume_equal_counts(term(2, vec![]), term(3, vec![]))
            .is_none()
    );

    // Transitive + positive-integer scaling: `2 * H == M` and `3 * M == QD` => `6 * H == QD`.
    let link_a = flow
        .assume_equal_counts(term(2, vec![s(1)]), term(1, vec![s(2)]))
        .expect("record 2 * H == M");
    let link_b = flow
        .assume_equal_counts(term(3, vec![s(2)]), term(1, vec![s(3)]))
        .expect("record 3 * M == QD");
    assert!(flow.proves_equal_counts(&term(6, vec![s(1)]), &term(1, vec![s(3)])));
    assert!(flow.proves_equal_counts(&term(1, vec![s(3)]), &term(6, vec![s(1)])));
    assert!(flow.proves_equal_counts(&term(12, vec![s(1)]), &term(2, vec![s(3)])));
    assert!(flow.proves_equal_counts(&term(6, vec![s(1), s(9)]), &term(1, vec![s(3), s(9)])));
    assert!(!flow.proves_equal_counts(&term(5, vec![s(1)]), &term(1, vec![s(3)])));
    assert!(!flow.proves_equal_counts(&term(0, vec![]), &term(1, vec![s(3)])));

    // Retracting one edge drops the transitive proof while preserving the other edge.
    flow.retract_equal_counts(&link_b);
    assert!(!flow.proves_equal_counts(&term(6, vec![s(1)]), &term(1, vec![s(3)])));
    assert!(flow.proves_equal_counts(&term(2, vec![s(1)]), &term(1, vec![s(2)])));
    flow.retract_equal_counts(&link_a);

    // Positive literal factor cancellation is sound; symbolic factor cancellation is refused.
    flow.assume_equal_counts(term(2, vec![s(4), s(5)]), term(2, vec![s(6)]))
        .expect("record 2 * H * DH == 2 * QD");
    assert!(flow.proves_equal_counts(&term(1, vec![s(4), s(5)]), &term(1, vec![s(6)])));
    assert!(!flow.proves_equal_counts(&term(1, vec![s(4)]), &term(1, vec![s(6)])));

    flow.assume_equal_counts(term(1, vec![s(7), s(8)]), term(1, vec![s(7), s(10)]))
        .expect("record B * X == B * Y");
    assert!(!flow.proves_equal_counts(&term(1, vec![s(8)]), &term(1, vec![s(10)])));
}

#[test]
fn equal_counts_explore_alternate_ratios_to_same_factors() {
    use crate::tensor_type_directed::CountTerm;
    let term = |coefficient, factors| CountTerm {
        coefficient,
        factors,
    };
    // Symbols: H=1, M=2, QD=3.
    let s = radix_lexer::Symbol;
    let mut flow = RangeFlow::default();

    // Both `2*H == M` and `3*H == M` reach M; only the 3× path composes with
    // `3*M == QD` to prove `9*H == QD`. Visiting factors alone would keep the
    // first ratio and discard the second depending on edge iteration order.
    flow.assume_equal_counts(term(2, vec![s(1)]), term(1, vec![s(2)]))
        .expect("record 2 * H == M");
    flow.assume_equal_counts(term(3, vec![s(1)]), term(1, vec![s(2)]))
        .expect("record 3 * H == M");
    flow.assume_equal_counts(term(3, vec![s(2)]), term(1, vec![s(3)]))
        .expect("record 3 * M == QD");
    assert!(flow.proves_equal_counts(&term(9, vec![s(1)]), &term(1, vec![s(3)])));
    assert!(flow.proves_equal_counts(&term(1, vec![s(3)]), &term(9, vec![s(1)])));
    // The 2× path alone still proves `6*H == QD`.
    assert!(flow.proves_equal_counts(&term(6, vec![s(1)]), &term(1, vec![s(3)])));
    assert!(!flow.proves_equal_counts(&term(5, vec![s(1)]), &term(1, vec![s(3)])));
}

#[test]
fn equal_counts_preserve_recorded_shared_factor_under_extra_multiplier() {
    use crate::tensor_type_directed::CountTerm;
    let term = |coefficient, factors| CountTerm {
        coefficient,
        factors,
    };
    // Symbols: B=1, H=2, QD=3, C=4.
    let s = radix_lexer::Symbol;
    let mut flow = RangeFlow::default();

    // Recorded `B*H == B*QD` must prove `C*B*H == C*B*QD`. Stripping every
    // common query factor would cancel `B` too and leave the unprovable `H == QD`.
    flow.assume_equal_counts(term(1, vec![s(1), s(2)]), term(1, vec![s(1), s(3)]))
        .expect("record B * H == B * QD");
    assert!(flow.proves_equal_counts(
        &term(1, vec![s(1), s(2), s(4)]),
        &term(1, vec![s(1), s(3), s(4)]),
    ));
    assert!(flow.proves_equal_counts(
        &term(1, vec![s(1), s(3), s(4)]),
        &term(1, vec![s(1), s(2), s(4)]),
    ));
    // Still refuse cancelling the recorded shared factor on its own.
    assert!(!flow.proves_equal_counts(&term(1, vec![s(2)]), &term(1, vec![s(3)])));
}

#[test]
fn equal_counts_preserve_transitive_shared_factor_under_extra_multiplier() {
    use crate::tensor_type_directed::CountTerm;
    let term = |coefficient, factors| CountTerm {
        coefficient,
        factors,
    };
    // Symbols: B=1, H=2, QD=3, Z=4, C=5.
    let s = radix_lexer::Symbol;
    let mut flow = RangeFlow::default();

    // Neither recorded edge shares a factor, but the composite chain endpoints
    // `B*H` and `B*Z` share `B`. Preserving that intersection must prove
    // `C*B*H == C*B*Z`; stripping every common query factor leaves `H == Z`.
    flow.assume_equal_counts(term(1, vec![s(1), s(2)]), term(1, vec![s(3)]))
        .expect("record B * H == QD");
    flow.assume_equal_counts(term(1, vec![s(3)]), term(1, vec![s(1), s(4)]))
        .expect("record QD == B * Z");
    assert!(flow.proves_equal_counts(
        &term(1, vec![s(1), s(2), s(5)]),
        &term(1, vec![s(1), s(4), s(5)]),
    ));
    assert!(flow.proves_equal_counts(
        &term(1, vec![s(1), s(4), s(5)]),
        &term(1, vec![s(1), s(2), s(5)]),
    ));
    // Still refuse cancelling the transitive shared factor on its own.
    assert!(!flow.proves_equal_counts(&term(1, vec![s(2)]), &term(1, vec![s(4)])));
}

#[test]
fn for_until_seeds_negation_invalidates_before_guard_and_refuses_disallowed_heads() {
    // 1. `donec i ≽ xs.longitudo()` proves `i ∈ [0, xs.longitudo() - 1]` inside the body,
    //    so `xs[i]` passes without an out-of-bounds error.
    let range_proof_src = format!(
        "{LIST}functio f(lista<signatus> xs, signatus n) → signatus {{\n    varia signatus sum ← 0\n    itera ante n sit i donec i ≽ xs.longitudo() {{\n        sum ← sum + xs[i]\n    }}\n    redde sum\n}}"
    );
    let range_proof = test_support::analyze_source_la(&range_proof_src);
    assert!(
        range_proof.is_ok(),
        "`donec i ≽ xs.longitudo()` must prove `xs[i]` in bounds: {:?}",
        range_proof.diagnostics
    );

    // 2. `donec cur ≡ nulla` narrows `cur` to non-null in `si` and body.
    let null_narrow_src = "functio f(signatus ∪ nihil start) → signatus {\n    varia signatus ∪ nihil cur ← start\n    varia signatus total ← 0\n    itera ∞ donec cur ≡ nulla si cur ≻ 0 {\n        total ← total + cur\n        cur ← nulla\n    }\n    redde total\n}";
    let null_narrow = test_support::analyze_source_la(null_narrow_src);
    assert!(
        null_narrow.is_ok(),
        "`donec cur ≡ nihil` must narrow `cur` for `si` and body: {:?}",
        null_narrow.diagnostics
    );

    // 3. Loop-entry invalidation happens BEFORE checking `donec`: a pre-loop range fact on
    //    a mutated variable must not survive into the `donec` expression.
    let preloop_killed_src = "functio g(signatus a) → signatus { redde a }\nfunctio f(varia signatus m) → signatus {\n    varia signatus n ← 0\n    si m ≺ 10 {\n        itera ante 5 sit i donec m ≽ 100 {\n            n ← g(m)\n        }\n    }\n    redde n\n}";
    let seen = reads(preloop_killed_src, "m");
    // seen[0] is the `si m ≺ 10` check (None), seen[1] is inside `donec m ≽ 100` (must be None!),
    // seen[2] is inside body `g(m)` (Some(lt(100)) from ¬(m ≽ 100)).
    assert_eq!(
        seen.get(1).cloned().flatten(),
        None,
        "pre-loop fact on mutable `m` must be invalidated before checking `donec`: {seen:?}"
    );
    assert_eq!(
        seen.get(2).cloned().flatten(),
        Some(lt(100)),
        "body must see `m ≺ 100` from `¬(m ≽ 100)`: {seen:?}"
    );

    // 4. Semantic refusals: multi-head, thread (`filum`), non-bool `donec`.
    let multi_head = test_support::analyze_source_la(
        "functio f(lista<signatus> a, lista<signatus> b) → vacuum {\n    itera ex a, ex b sit x, y donec x ≡ 0 {\n        scribe x\n    }\n}",
    );
    assert!(
        multi_head.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ForLoopUntilMultiHeadRefused)),
        "multi-head `donec` must be refused: {:?}",
        multi_head.diagnostics
    );

    let thread_head = test_support::analyze_source_la(
        "@ nucleum\nfunctio f(tensor<f32, [8]> xs, varia tensor<f32, [8]> out) → vacuum {\n    itera ex xs apud [i] filum lane sit x donec x ≻ 0.0 {\n        out[[i]] ← x\n    }\n}",
    );
    assert!(
        thread_head
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ForLoopUntilThreadRefused)),
        "threaded `filum` `donec` must be refused: {:?}",
        thread_head.diagnostics
    );

    let non_bool = test_support::analyze_source_la(
        "functio f(lista<signatus> xs) → vacuum {\n    itera ex xs sit x donec x {\n        scribe x\n    }\n}",
    );
    assert!(
        non_bool
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ExpressionTypeMismatch)),
        "non-bool `donec` must be refused with expression_type_mismatch: {:?}",
        non_bool.diagnostics
    );
}

#[test]
fn for_while_seeds_direct_condition_invalidates_before_guard_and_refuses_disallowed_heads() {
    // 1. `dum i ≺ xs.longitudo()` proves `i ∈ [0, xs.longitudo() - 1]` inside the body,
    //    so `xs[i]` passes without an out-of-bounds error.
    let range_proof_src = format!(
        "{LIST}functio f(lista<signatus> xs, signatus n) → signatus {{\n    varia signatus sum ← 0\n    itera ante n sit i dum i ≺ xs.longitudo() {{\n        sum ← sum + xs[i]\n    }}\n    redde sum\n}}"
    );
    let range_proof = test_support::analyze_source_la(&range_proof_src);
    assert!(
        range_proof.is_ok(),
        "`dum i ≺ xs.longitudo()` must prove `xs[i]` in bounds: {:?}",
        range_proof.diagnostics
    );

    // 2. `dum cur ≢ nulla` narrows `cur` to non-null directly (no negation) in `si` and body.
    let null_narrow_src = "functio f(signatus ∪ nihil start) → signatus {\n    varia signatus ∪ nihil cur ← start\n    varia signatus total ← 0\n    itera ∞ dum cur ≢ nulla si cur ≻ 0 {\n        total ← total + cur\n        cur ← nulla\n    }\n    redde total\n}";
    let null_narrow = test_support::analyze_source_la(null_narrow_src);
    assert!(
        null_narrow.is_ok(),
        "`dum cur ≢ nulla` must narrow `cur` for `si` and body: {:?}",
        null_narrow.diagnostics
    );

    // 3. Loop-entry invalidation happens BEFORE checking `dum`: a pre-loop range fact on
    //    a mutated variable must not survive into the `dum` expression, while `dum m ≺ 100`
    //    seeds `m < 100` directly into the body.
    let preloop_killed_src = "functio g(signatus a) → signatus { redde a }\nfunctio f(varia signatus m) → signatus {\n    varia signatus n ← 0\n    si m ≺ 10 {\n        itera ante 5 sit i dum m ≺ 100 {\n            n ← g(m)\n        }\n    }\n    redde n\n}";
    let seen = reads(preloop_killed_src, "m");
    assert_eq!(
        seen.get(1).cloned().flatten(),
        None,
        "pre-loop fact on mutable `m` must be invalidated before checking `dum`: {seen:?}"
    );
    assert_eq!(
        seen.get(2).cloned().flatten(),
        Some(lt(100)),
        "body must see `m ≺ 100` directly from `dum m ≺ 100`: {seen:?}"
    );

    // 4. Semantic refusals: multi-head, thread (`filum`), non-bool `dum`.
    let multi_head = test_support::analyze_source_la(
        "functio f(lista<signatus> a, lista<signatus> b) → vacuum {\n    itera ex a, ex b sit x, y dum x ≢ 0 {\n        scribe x\n    }\n}",
    );
    assert!(
        multi_head.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ForLoopWhileMultiHeadRefused)),
        "multi-head `dum` must be refused: {:?}",
        multi_head.diagnostics
    );

    let thread_head = test_support::analyze_source_la(
        "@ nucleum\nfunctio f(tensor<f32, [8]> xs, varia tensor<f32, [8]> out) → vacuum {\n    itera ex xs apud [i] filum lane sit x dum x ≻ 0.0 {\n        out[[i]] ← x\n    }\n}",
    );
    assert!(
        thread_head
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ForLoopWhileThreadRefused)),
        "threaded `filum` `dum` must be refused: {:?}",
        thread_head.diagnostics
    );

    let non_bool = test_support::analyze_source_la(
        "functio f(lista<signatus> xs) → vacuum {\n    itera ex xs sit x dum x {\n        scribe x\n    }\n}",
    );
    assert!(
        non_bool
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ExpressionTypeMismatch)),
        "non-bool `dum` must be refused with expression_type_mismatch: {:?}",
        non_bool.diagnostics
    );
}
