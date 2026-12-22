//! Several symbolic ceilings on one index, and nested reads in a store target.
//!
//! `proofs` is one flag per `Index` expression in visit order.

use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind, HirId, HirModule};

use crate::test_support;

#[derive(Default)]
struct IndexIds(Vec<HirId>);

impl HirVisitor for IndexIds {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if matches!(expr.kind, HirExpressionKind::Index(..)) {
            self.0.push(expr.id);
        }
        walk_expr(self, expr);
    }
}

fn proofs(source: &str) -> Vec<bool> {
    let result = test_support::analyze_source_la(source);
    assert!(
        result.is_ok(),
        "diagnostics: {:?}",
        result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .collect::<Vec<_>>()
    );
    let hir: &HirModule = result.hir.as_ref().expect("hir");
    let mut ids = IndexIds::default();
    ids.visit_program(hir);
    ids.0
        .into_iter()
        .map(|id| result.shape_obligations.proven_indexes.contains(&id))
        .collect()
}

fn guarded(cond: &str, body: &str) -> String {
    format!(
        "functio f(lista<signatus> a, lista<signatus> b, lista<signatus> c, lista<signatus> d, lista<signatus> e, signatus i) → signatus {{\n    \
         varia signatus n ← 0\n    \
         si {cond} {{\n{body}\n    }}\n    \
         redde n\n}}"
    )
}

#[test]
fn both_length_ceilings_prove_either_conjunction_order() {
    let forward = guarded(
        "i ≽ 0 et i ≺ a.longitudo() et i ≺ b.longitudo()",
        "        n ← a[i] + b[i]",
    );
    assert_eq!(proofs(&forward), vec![true, true]);
    let reverse = guarded(
        "i ≽ 0 et i ≺ b.longitudo() et i ≺ a.longitudo()",
        "        n ← a[i] + b[i]",
    );
    assert_eq!(proofs(&reverse), vec![true, true]);
}

#[test]
fn a_fifth_incomparable_ceiling_is_dropped_not_invented() {
    let cond = "i ≽ 0 et i ≺ a.longitudo() et i ≺ b.longitudo() et i ≺ c.longitudo() et i ≺ d.longitudo() et i ≺ e.longitudo()";
    let body = "        n ← a[i] + b[i] + c[i] + d[i] + e[i]";
    assert_eq!(
        proofs(&guarded(cond, body)),
        vec![true, true, true, true, false]
    );
    let swapped = "i ≽ 0 et i ≺ e.longitudo() et i ≺ a.longitudo() et i ≺ b.longitudo() et i ≺ c.longitudo() et i ≺ d.longitudo()";
    assert_eq!(
        proofs(&guarded(swapped, body)),
        vec![true, true, true, false, true],
        "the last new ceiling is the one discarded"
    );
}

#[test]
fn a_join_does_not_keep_a_branch_ceiling() {
    let source = "\
functio f(bivalens flag, lista<signatus> xs, lista<signatus> ys, signatus i) → signatus {
    varia signatus n ← 0
    si flag {
        si i ≽ 0 et i ≺ xs.longitudo() et i ≺ ys.longitudo() {
            n ← xs[i] + ys[i]
        }
    } secus {
        n ← 0
    }
    n ← xs[i] + ys[i]
    redde n
}";
    assert_eq!(proofs(source), vec![true, true, false, false]);
}

#[test]
fn a_length_mutation_does_not_keep_stale_ceilings() {
    let source = "\
functio f(varia lista<signatus> xs, lista<signatus> ys, signatus i) → signatus {
    varia signatus n ← 0
    si i ≽ 0 et i ≺ xs.longitudo() et i ≺ ys.longitudo() {
        n ← xs[i] + ys[i]
        xs.appende(1)
        n ← xs[i] + ys[i]
    }
    redde n
}";
    assert_eq!(proofs(source), vec![true, true, false, false]);
}

#[test]
fn a_proven_inner_store_read_keeps_its_tag_and_an_unproven_one_does_not() {
    let source = "\
functio f(varia tensor<vector<f32, [4]>, [2]> src, signatus i, signatus pick) → vacuum {
    si i ≽ 0 et i ≺ 2 {
        src[i][pick] ← 1.0
    }
    src[pick][i] ← 1.0
}";
    // Visit order: src[i][pick], src[i], src[pick][i], src[pick].
    // The guarded row read is proven; the outer lane store and the unguarded row are not.
    assert_eq!(proofs(source), vec![false, true, false, false]);
}

#[test]
fn store_index_operand_reads_are_recovered_after_the_rhs() {
    let source = "\
functio f(varia lista<signatus> dst, lista<signatus> ids, signatus i) → vacuum {
    si i ≽ 0 et i ≺ ids.longitudo() {
        dst[ids[i]] ← 1
    }
    dst[ids[i]] ← 1
}";
    assert_eq!(proofs(source), vec![false, true, false, false]);
}

#[test]
fn nested_store_index_operand_reads_are_recovered() {
    let source = "\
functio f(varia lista<signatus> dst, lista<signatus> ids, lista<signatus> keys, signatus i) → vacuum {
    si i ≽ 0 et i ≺ keys.longitudo() {
        dst[ids[keys[i]]] ← 1
    }
}";
    assert_eq!(proofs(source), vec![false, false, true]);
}

#[test]
fn rhs_mutation_invalidates_store_index_operand_read() {
    let source = "\
functio contrahe(varia lista<signatus> xs) → signatus {
    xs.detrahe()
    redde 1
}
functio f(varia lista<signatus> dst, varia lista<signatus> ids, signatus i) → vacuum {
    si i ≽ 0 et i ≺ ids.longitudo() {
        sit signatus value ← ids[i]
        dst[ids[i]] ← contrahe(varia ids)
    }
}";
    assert_eq!(proofs(source), vec![true, false, false]);
}

#[test]
fn store_index_operand_inside_arithmetic_and_post_store_invalidation() {
    let source = "\
functio f(varia lista<signatus> dst, lista<signatus> ids, signatus i) → signatus {
    si i ≽ 0 et i ≺ ids.longitudo() {
        dst[ids[i] + 1] ← 1
        redde ids[i]
    }
    redde 0
}";
    assert_eq!(proofs(source), vec![false, true, false]);
}

#[test]
fn index_operand_effect_invalidates_an_earlier_read() {
    let source = "\
functio contrahe(varia lista<signatus> xs) → signatus {
    xs.detrahe()
    redde 1
}
functio f(varia lista<signatus> dst, varia lista<signatus> ids, signatus i) → vacuum {
    si i ≽ 0 et i ≺ ids.longitudo() {
        dst[ids[i] + contrahe(varia ids)] ← 1
    }
}";
    assert_eq!(proofs(source), vec![false, false]);
}

fn nested_guards(guards: &[&str]) -> String {
    let mut source = String::from(
        "functio f(lista<signatus> xs, signatus i, signatus a, signatus b, signatus c) → signatus {\n    \
         varia signatus n ← 0\n",
    );
    for (depth, guard) in guards.iter().enumerate() {
        let indent = "    ".repeat(depth + 1);
        source.push_str(&format!("{indent}si {guard} {{\n"));
    }
    let body_indent = "    ".repeat(guards.len() + 1);
    source.push_str(&format!("{body_indent}n ← xs[i]\n"));
    for depth in (0..guards.len()).rev() {
        let indent = "    ".repeat(depth + 1);
        source.push_str(&format!("{indent}}}\n"));
    }
    source.push_str("    redde n\n}");
    source
}

#[test]
fn shared_intermediate_ceiling_proves_strict_path_in_either_guard_order() {
    let inclusive_first = nested_guards(&[
        "i ≽ 0",
        "i ≼ a",
        "i ≺ b",
        "a ≼ c",
        "b ≼ c",
        "c ≼ xs.longitudo()",
    ]);
    assert_eq!(proofs(&inclusive_first), vec![true]);

    let strict_first = nested_guards(&[
        "i ≽ 0",
        "i ≺ b",
        "i ≼ a",
        "a ≼ c",
        "b ≼ c",
        "c ≼ xs.longitudo()",
    ]);
    assert_eq!(proofs(&strict_first), vec![true]);

    let strict_on_second_hop = nested_guards(&[
        "i ≽ 0",
        "i ≼ a",
        "i ≼ b",
        "a ≼ c",
        "b ≺ c",
        "c ≼ xs.longitudo()",
    ]);
    assert_eq!(proofs(&strict_on_second_hop), vec![true]);
}

#[test]
fn shared_intermediate_ceiling_rejects_all_inclusive_paths() {
    let both_inclusive = nested_guards(&[
        "i ≽ 0",
        "i ≼ a",
        "i ≼ b",
        "a ≼ c",
        "b ≼ c",
        "c ≼ xs.longitudo()",
    ]);
    assert_eq!(proofs(&both_inclusive), vec![false]);
}

#[test]
fn cyclic_intermediate_ceilings_terminate_and_fail_closed() {
    let inclusive_cycle = nested_guards(&[
        "i ≽ 0",
        "i ≼ a",
        "a ≼ c",
        "c ≼ b",
        "b ≼ a",
        "c ≼ xs.longitudo()",
    ]);
    assert_eq!(proofs(&inclusive_cycle), vec![false]);

    let contradictory_strict_cycle = nested_guards(&[
        "i ≽ 0",
        "i ≼ a",
        "a ≼ c",
        "c ≺ b",
        "b ≼ a",
        "c ≼ xs.longitudo()",
    ]);
    assert_eq!(proofs(&contradictory_strict_cycle), vec![false]);

    let unbounded_strict_cycle = nested_guards(&["i ≽ 0", "i ≺ a", "a ≼ c", "c ≼ b", "b ≼ a"]);
    assert_eq!(proofs(&unbounded_strict_cycle), vec![false]);

    let cycle_with_strict_second_path = nested_guards(&[
        "i ≽ 0",
        "i ≼ a",
        "i ≺ b",
        "a ≼ c",
        "c ≼ b",
        "b ≼ a",
        "c ≼ xs.longitudo()",
    ]);
    assert_eq!(proofs(&cycle_with_strict_second_path), vec![true]);
}
