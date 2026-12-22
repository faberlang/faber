//! Index proofs (prior work, slice 4): which accesses the checker records as
//! proven, and which keep their run-time bounds check.
//!
//! Each fixture is read through [`proofs`]: one flag per `Index` expression in
//! source order, true when the access id is in `proven_indexes`. Fixtures use
//! latin spellings (`itera ab`, `sit`, `varia`).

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

fn index_ids(hir: &HirModule) -> Vec<HirId> {
    let mut ids = IndexIds::default();
    ids.visit_program(hir);
    ids.0
}

/// One flag per `Index` expression, in visit order: proven or checked.
fn proofs(source: &str) -> Vec<bool> {
    let result = test_support::analyze_source_la(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    let hir = result.hir.as_ref().expect("hir");
    index_ids(hir)
        .into_iter()
        .map(|id| result.shape_obligations.proven_indexes.contains(&id))
        .collect()
}

/// `(proven, total)` over the `Index` expressions of `source`.
fn tally(source: &str) -> (usize, usize) {
    let seen = proofs(source);
    (seen.iter().filter(|proven| **proven).count(), seen.len())
}

fn list_fn(params: &str, body: &str) -> String {
    format!(
        "functio g(signatus a) → signatus {{ redde a }}\n\
         functio f({params}) → signatus {{\n    varia signatus n ← 0\n{body}\n    redde n\n}}"
    )
}

// ── lists ─────────────────────────────────────────────────────────────────

#[test]
fn a_loop_bounded_list_read_is_proven() {
    let source = list_fn(
        "lista<signatus> s",
        "    itera ab 0‥s.longitudo() sit i { n ← s[i] }",
    );
    assert_eq!(proofs(&source), vec![true]);
}

#[test]
fn a_kernel_generic_range_binder_proves_tensor_reads_at_the_matching_extent() {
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
    assert_eq!(proofs(source), vec![true, true]);
}

#[test]
fn positive_generic_stride_does_not_prove_symbolic_descending_indexes() {
    let source = r"
@ nucleum
functio k<magnitudo P, magnitudo Q>(tensor<f32, [P]> src, tensor<f32, [Q]> lim) → vacuum {
    itera ex src apud [i] filum lane sit e {
        itera ab P‥Q per P sit k { sit f32 value ← lim[[k]] }
    }
}
";
    assert_eq!(proofs(source), vec![false]);
}

#[test]
fn a_kernel_keeps_mismatched_or_mutated_generic_range_indexes_checked() {
    let different_extent = r"
@ nucleum
functio k<magnitudo N, magnitudo K>(tensor<f32, [N]> src) → vacuum {
    itera ab 0‥K sit i {
        sit f32 value ← src[i]
    }
}
";
    assert_eq!(proofs(different_extent), vec![false]);

    let one_past = r"
@ nucleum
functio k<magnitudo K>(tensor<f32, [K]> src) → vacuum {
    itera ab 0‥K sit i {
        sit f32 value ← src[i + 1]
    }
}
";
    assert_eq!(proofs(one_past), vec![false]);

    let mutated = r"
@ nucleum
functio k<magnitudo K>(tensor<f32, [K]> src) → vacuum {
    itera ab 0‥K varia i {
        i ← K
        sit f32 value ← src[i]
    }
}
";
    assert_eq!(proofs(mutated), vec![false]);

    let inclusive = r"
@ nucleum
functio k<magnitudo K>(tensor<f32, [K]> src) → vacuum {
    itera ab 0…K sit i {
        sit f32 value ← src[i]
    }
}
";
    assert_eq!(proofs(inclusive), vec![false]);
}

#[test]
fn tensor_index_proofs_follow_the_direction_of_extent_inclusion() {
    let smaller_iteration = r"
@ nucleum
functio k(tensor<f32, [4]> small, tensor<f32, [8]> big) → vacuum {
    itera ex small apud [i] filum lane sit v {
        sit f32 value ← big[i]
    }
}
";
    assert_eq!(proofs(smaller_iteration), vec![true]);

    let larger_iteration = r"
@ nucleum
functio k(tensor<f32, [4]> small, tensor<f32, [8]> big) → vacuum {
    itera ex big apud [i] filum lane sit v {
        sit f32 value ← small[i]
    }
}
";
    let result = test_support::analyze_source_la(larger_iteration);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(
        crate::catalog_semantic::semantic_spec(errors[0].kind).code,
        "SEM011"
    );
    assert_eq!(
        errors[0].diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::IndexRangeNotContained)
    );
}

#[test]
fn tensor_index_proof_uses_a_runtime_let_point_but_not_an_unknown_copy() {
    let fixed_point = r"
@ nucleum
functio k(tensor<f32, [8]> src) → vacuum {
    sit i32 i ← 2
    sit f32 value ← src[i]
}
";
    assert_eq!(proofs(fixed_point), vec![true]);

    let unknown_copy = r"
@ nucleum
functio k(tensor<f32, [8]> src, i32 j) → vacuum {
    sit i32 i ← j
    sit f32 value ← src[i]
}
";
    assert_eq!(proofs(unknown_copy), vec![false]);
}

#[test]
fn an_unbounded_list_read_keeps_its_check() {
    let source = list_fn("lista<signatus> s, signatus x", "    n ← s[x]");
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn an_upper_bound_chain_through_immutable_bindings_proves_a_list_read() {
    let source = list_fn(
        "lista<signatus> s, signatus limit, signatus x",
        "    sit signatus c ← x ⊔ 0\n    si c ≺ limit {\n        si limit ≺ s.longitudo() { n ← s[c] }\n    }",
    );
    assert_eq!(proofs(&source), vec![true]);
}

#[test]
fn a_non_strict_upper_bound_chain_keeps_the_list_check() {
    let source = list_fn(
        "lista<signatus> s, signatus limit, signatus x",
        "    sit signatus c ← x ⊔ 0\n    si c ≼ limit {\n        si limit ≼ s.longitudo() { n ← s[c] }\n    }",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn mutating_the_list_breaks_an_upper_bound_chain() {
    let source = list_fn(
        "varia lista<signatus> s, signatus limit, signatus x",
        "    sit signatus c ← x ⊔ 0\n    si c ≺ limit et limit ≺ s.longitudo() {\n        s.appende(1)\n        n ← s[c]\n    }",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn a_flat_stencil_without_a_length_relation_keeps_every_check() {
    let source = r"
functio sweep(signatus n, lista<f64> src, varia lista<f64> dst) → vacuum {
    itera ab 1‥n - 1 sit r {
        sit signatus row ← r * n
        itera ab 1‥n - 1 sit c {
            sit signatus at ← row + c
            sit f64 u ← src[at]
            sit f64 lap ← src[at - n] + src[at + n] + src[at - 1] + src[at + 1] - 4.0 * u
            dst[at] ← u
        }
    }
}
";
    assert_eq!(proofs(source), vec![false; 6]);
}

#[test]
fn a_guard_without_a_lower_bound_is_not_a_proof() {
    // `x ≺ len` bounds the top only: a negative `x` would still fault.
    let source = list_fn(
        "lista<signatus> s, signatus x",
        "    si x ≺ s.longitudo() { n ← s[x] }",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn a_clamped_and_guarded_index_is_proven_until_a_call() {
    let source = list_fn(
        "varia lista<signatus> s, signatus x",
        "    sit signatus c ← x ⊔ 0\n    si c ≺ s.longitudo() {\n        n ← s[c]\n        n ← g(1)\n        n ← s[c]\n    }",
    );
    assert_eq!(
        proofs(&source),
        vec![true, false],
        "the call may change the length, so the second read keeps its check"
    );
}

#[test]
fn a_pure_length_read_does_not_drop_the_proof() {
    let source = list_fn(
        "varia lista<signatus> s, signatus x",
        "    sit signatus c ← x ⊔ 0\n    si c ≺ s.longitudo() {\n        n ← s.longitudo()\n        n ← s[c]\n    }",
    );
    assert_eq!(proofs(&source), vec![true]);
}

#[test]
fn a_loop_body_that_can_write_the_list_proves_nothing() {
    // The next iteration runs after the append, and the bound was taken at entry.
    let source = list_fn(
        "varia lista<signatus> s",
        "    itera ab 0‥s.longitudo() sit i {\n        n ← s[i]\n        s.appende(1)\n    }",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn a_store_into_a_mutable_list_keeps_its_check() {
    // The v1 kill rule: a store through a projection kills the facts about
    // every mutable source before the target is typed, the list's live length
    // included, so the target has nothing to be proven by.
    let source = list_fn(
        "varia lista<signatus> s",
        "    itera ab 0‥s.longitudo() sit i { s[i] ← 1 }",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn a_store_is_proved_after_its_right_hand_side() {
    // The call on the right runs before the store and may change the length:
    // the target is proven against what survives it, so it is not proven.
    let source = list_fn(
        "varia lista<signatus> s, signatus x",
        "    sit signatus c ← x ⊔ 0\n    si c ≺ s.longitudo() {\n        s[c] ← g(c)\n    }",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn an_index_read_inside_a_store_target_proves_nothing() {
    // The inner `ys[k]` is evaluated at the store, after the right-hand side.
    let source = "functio g(signatus a) → signatus { redde a }\n\
         functio f(varia lista<signatus> xs, lista<signatus> ys) → signatus {\n    \
         itera ab 0‥ys.longitudo() sit k {\n        xs[ys[k]] ← g(k)\n    }\n    redde 0\n}";
    let seen = proofs(source);
    assert_eq!(seen.len(), 2);
    assert!(
        seen.iter().all(|proven| !proven),
        "neither the target nor the read inside it is proven: {seen:?}"
    );
}

#[test]
fn a_closure_body_does_not_inherit_facts_about_a_mutable_list() {
    let source = list_fn(
        "varia lista<signatus> s",
        "    itera ab 0‥s.longitudo() sit i {\n        sit _ f ← functio (signatus x) ∴ s[i] + x\n        n ← f(0)\n    }",
    );
    assert_eq!(
        proofs(&source),
        vec![false],
        "the closure may run after the list shrank"
    );
}

// ── aliased lists ─────────────────────────────────────────────────────────
//
// `sit xs ← ys` shares the list: a write through `ys` changes `xs.longitudo()`
// although `xs` itself is immutable. A fact bounded by a list's live length
// therefore dies at every call and store, whether the list binding is
// `varia` or not. Each fixture reads `xs[i]` after a write through another
// name and must keep its check.

#[test]
fn a_let_alias_of_a_mutable_list_keeps_its_check_across_a_write() {
    let source = list_fn(
        "varia lista<signatus> ys",
        "    sit lista<signatus> xs ← ys
    itera ab 0‥xs.longitudo() sit i {
        ys.detrahe()
        n ← xs[i]
    }",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn a_let_alias_of_a_mutable_list_keeps_its_check_across_a_call() {
    let source = list_fn(
        "varia lista<signatus> ys",
        "    sit lista<signatus> xs ← ys
    itera ab 0‥xs.longitudo() sit i {
        n ← g(i)
        n ← xs[i]
    }",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn a_shared_parameter_keeps_its_check_beside_a_mutable_one() {
    // `f(a, a)` binds both parameters to one list.
    let source = list_fn(
        "lista<signatus> xs, varia lista<signatus> ys",
        "    itera ab 0‥xs.longitudo() sit i {
        ys.detrahe()
        n ← xs[i]
    }",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn a_list_read_from_a_field_keeps_its_check_across_a_write() {
    let source = "genus Capsa { varia lista<signatus> res }
         functio f(varia Capsa b) → signatus {
    varia signatus n ← 0
             sit lista<signatus> xs ← b.res
             itera ab 0‥xs.longitudo() sit i {
        b.res.detrahe()
        n ← xs[i]
    }
    redde n
}";
    assert_eq!(proofs(source), vec![false]);
}

#[test]
fn a_list_read_from_another_collection_keeps_its_check_across_a_write() {
    let source = list_fn(
        "varia lista<signatus> ys",
        "    varia lista<lista<signatus>> outer ← vacua
    outer.appende(ys)
    sit lista<signatus> xs ← outer[0]
    itera ab 0‥xs.longitudo() sit i {
        ys.detrahe()
        n ← xs[i]
    }",
    );
    // `outer[0]` has no named list source and is not proven; neither is `xs[i]`.
    assert_eq!(proofs(&source), vec![false, false]);
}

#[test]
fn a_list_written_by_a_captured_closure_keeps_its_check() {
    let source = list_fn(
        "varia lista<signatus> ys",
        "    sit lista<signatus> xs ← ys
    sit _ shrink ← functio (signatus k) ∴ ys.appende(k)
    itera ab 0‥xs.longitudo() sit i {
        shrink(i)
        n ← xs[i]
    }",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn a_text_length_survives_a_call() {
    // A text value is never written in place, so no other name changes the
    // length of a `sit` or parameter text.
    let source = list_fn(
        "textus t",
        "    itera ab 0‥t.longitudo() sit i {
        n ← g(i)
        sit textus c ← t[i]
    }",
    );
    assert_eq!(proofs(&source), vec![true]);
}

// ── tensors (kernel bodies) ───────────────────────────────────────────────

const KERNEL: &str = "@ nucleum\nfunctio k<magnitudo N, magnitudo M>(tensor<f32, [N, M]> src, tensor<f32, [N, M]> other, tensor<f32, [M, N]> flipped, varia tensor<f32, [N, M]> dst, i32 shift, i32 free) → vacuum {\n    itera ex src apud [i, j] filum lane sit v {\n";

fn kernel(body: &str) -> String {
    format!("{KERNEL}{body}\n    }}\n}}")
}

#[test]
fn a_coordinate_access_of_its_own_tensor_is_proven() {
    let source = kernel("        dst[[i, j]] ← other[[i, j]]");
    assert_eq!(tally(&source), (2, 2));
}

#[test]
fn a_shifted_coordinate_is_not_proven() {
    // The c4-index-fault shape: `j + shift` has no fact, so the read keeps its
    // check although `i`, `j` and the store are proven.
    let source =
        kernel("        sit i32 column ← j\n        dst[[i, j]] ← other[[i, column + shift]]");
    assert_eq!(tally(&source), (1, 2));
}

#[test]
fn each_component_is_proven_against_its_own_axis() {
    // `flipped` is `[M, N]`: the coordinates of `src` name the other axes.
    let source = kernel("        dst[[i, j]] ← flipped[[i, j]]");
    assert_eq!(tally(&source), (1, 2));
}

#[test]
fn a_partial_proof_proves_nothing() {
    // `i` is proven on axis 0 but `free` is a parameter: the access is checked.
    let source = kernel("        dst[[i, j]] ← other[[i, free]]");
    assert_eq!(tally(&source), (1, 2));
}

#[test]
fn a_swapped_coordinate_pair_is_not_proven() {
    // Both components are in range of *an* axis, not their own.
    let source = kernel("        dst[[i, j]] ← other[[j, i]]");
    assert_eq!(tally(&source), (1, 2));
}

#[test]
fn a_literal_extent_proves_a_range_loop_coordinate() {
    let source = "@ nucleum\nfunctio k(tensor<f32, [4]> src, varia tensor<f32, [4]> dst) → vacuum {\n    itera ab 0‥4 sit i {\n        dst[i] ← src[i]\n    }\n}";
    assert_eq!(tally(source), (2, 2));
}

#[test]
fn a_range_loop_past_the_extent_is_not_proven() {
    let source = "@ nucleum\nfunctio k(tensor<f32, [4]> src, varia tensor<f32, [4]> dst) → vacuum {\n    itera ab 0‥5 sit i {\n        dst[i] ← src[i]\n    }\n}";
    assert_eq!(tally(source), (0, 2));
}

fn flattened_kernel(node_range: &str, component_range: &str, body: &str) -> String {
    format!(
        "@ nucleum\nfunctio k(tensor<f32, [12]> src) → vacuum {{\n    itera ab {node_range} sit node {{\n        itera ab {component_range} sit component {{\n{body}\n        }}\n    }}\n}}"
    )
}

#[test]
fn flattened_three_component_index_is_proven() {
    let source = flattened_kernel(
        "0‥4",
        "0‥3",
        "            sit f32 direct ← src[3 * node + component]\n            sit i32 index ← 3 * node + component\n            sit f32 indirect ← src[index]\n            sit f32 commuted ← src[component + node * 3]",
    );
    assert_eq!(proofs(&source), vec![true, true, true]);
}

#[test]
fn finite_device_multiplication_requires_a_width_fit() {
    for (max_node, expected) in [(1, true), (3, false)] {
        let source = format!(
            "@ nucleum\nfunctio k(tensor<f32, [512]> src, i8 node) → vacuum {{\n    si node ≽ 0 et node ≼ {max_node} {{\n        sit f32 value ← src[node * 100]\n    }}\n}}"
        );
        assert_eq!(proofs(&source), vec![expected], "node ≼ {max_node}");
    }
}

#[test]
fn unsafe_flattened_ranges_keep_their_checks() {
    for (nodes, components) in [
        ("-1‥4", "0‥3"),
        ("0‥4", "-1‥3"),
        ("0‥4", "0…3"),
        ("0…4", "0‥3"),
    ] {
        let source = flattened_kernel(
            nodes,
            components,
            "            sit i32 index ← 3 * node + component\n            sit f32 value ← src[index]",
        );
        assert_eq!(proofs(&source), vec![false], "{nodes}, {components}");
    }
}

#[test]
fn a_one_past_flattened_index_keeps_its_check() {
    let source = flattened_kernel(
        "0‥4",
        "0‥3",
        "            sit f32 value ← src[3 * node + component + 1]",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn flattened_index_mutation_does_not_reuse_initializer_facts() {
    let source = flattened_kernel(
        "0‥4",
        "0‥3",
        "            varia i32 index ← 3 * node + component\n            index ← 12\n            sit f32 value ← src[index]",
    );
    assert_eq!(proofs(&source), vec![false]);

    let mutated_binder = r"
@ nucleum
functio k(tensor<f32, [12]> src) → vacuum {
    itera ab 0‥4 varia node {
        node ← 4
        itera ab 0‥3 sit component {
            sit f32 value ← src[3 * node + component]
        }
    }
}
";
    assert_eq!(proofs(mutated_binder), vec![false]);
}

#[test]
fn a_flattened_proof_cannot_be_borrowed_by_another_axis() {
    let source = r"
@ nucleum
functio k(tensor<f32, [12, 3]> src) → vacuum {
    itera ab 0‥4 sit node {
        itera ab 0‥3 sit component {
            sit i32 index ← 3 * node + component
            sit f32 matching ← src[[index, component]]
            sit f32 swapped ← src[[component, index]]
        }
    }
}
";
    assert_eq!(proofs(source), vec![true, false]);
}

// ── effects between a guard and its use ───────────────────
//
// A length fact dies at every effect that can change the length. The guard's
// facts are rebuilt from syntax after the whole condition was checked, so an
// effect that runs after the fact was read, inside the same condition or in
// a loop around it, must take the fact with it.

const SHRINKER: &str = "functio contrahe(varia lista<signatus> zs) → bivalens {\n    zs.detrahe()\n    redde verum\n}\n";

fn with_shrinker(source: &str) -> String {
    format!("{SHRINKER}{source}")
}

#[test]
fn a_later_conjunct_that_mutates_the_list_kills_the_guard() {
    let source = with_shrinker(
        "functio f(varia lista<signatus> xs, signatus i) → signatus {
    si i ≽ 0 et i ≺ xs.longitudo() et contrahe(varia xs) {
        redde xs[i]
    }
    redde 0
}",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn a_mutating_call_in_the_condition_kills_a_guard_before_it() {
    let source = list_fn(
        "varia lista<signatus> xs, signatus i",
        "    si i ≽ 0 et i ≺ xs.longitudo() et g(1) ≡ 1 {\n        n ← xs[i]\n    }",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn a_mutating_intrinsic_in_a_later_conjunct_kills_the_guard() {
    let source = list_fn(
        "varia lista<signatus> xs, signatus i",
        "    si i ≽ 0 et i ≺ xs.longitudo() et xs.detrahe() ⊭ nihil {\n        n ← xs[i]\n    }",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn a_guard_after_the_last_effect_in_the_condition_still_proves() {
    // The call runs first; the length is read after it, so the fact is fresh.
    let source = with_shrinker(
        "functio f(varia lista<signatus> xs, signatus i) → signatus {
    si contrahe(varia xs) et i ≽ 0 et i ≺ xs.longitudo() {
        redde xs[i]
    }
    redde 0
}",
    );
    assert_eq!(proofs(&source), vec![true]);
}

#[test]
fn a_disjunct_that_mutates_after_the_guard_kills_it() {
    // `si not (A or B)` carries the else facts of both disjuncts.
    let source = with_shrinker(
        "functio f(varia lista<signatus> xs, signatus i) → signatus {
    si ¬ (i ≺ 0 aut i ≽ xs.longitudo() aut contrahe(varia xs)) {
        redde xs[i]
    }
    redde 0
}",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn pure_conjuncts_after_a_guard_keep_the_proof() {
    // Reading the length again, or comparing integers, is not an effect.
    let source = list_fn(
        "varia lista<signatus> xs, signatus i, signatus j",
        "    si i ≽ 0 et i ≺ xs.longitudo() et j ≽ 0 et xs.longitudo() ≻ 0 {\n        n ← xs[i]\n    }",
    );
    assert_eq!(proofs(&source), vec![true]);
}

#[test]
fn a_while_that_empties_the_list_kills_the_proof_made_before_it() {
    let source = list_fn(
        "varia lista<signatus> xs, signatus i",
        "    si i ≽ 0 et i ≺ xs.longitudo() {
        itera ∞ dum xs.longitudo() ≻ 0 {
            xs.detrahe()
        }
        n ← xs[i]
    }",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn a_while_that_calls_out_kills_the_proof_made_before_it() {
    let source = list_fn(
        "varia lista<signatus> xs, signatus i",
        "    si i ≽ 0 et i ≺ xs.longitudo() {
        itera ∞ dum n ≺ 3 {
            n ← g(n)
        }
        n ← xs[i]
    }",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn a_while_that_only_reads_keeps_the_proof_made_before_it() {
    let source = list_fn(
        "varia lista<signatus> xs, signatus i",
        "    si i ≽ 0 et i ≺ xs.longitudo() {
        itera ∞ dum n ≺ xs.longitudo() {
            n ← n + 1
        }
        n ← xs[i]
    }",
    );
    assert_eq!(proofs(&source), vec![true]);
}

#[test]
fn a_range_loop_that_empties_the_list_kills_the_proof_made_before_it() {
    let source = list_fn(
        "varia lista<signatus> xs, signatus i",
        "    si i ≽ 0 et i ≺ xs.longitudo() {
        itera ab 0‥3 sit k {
            xs.detrahe()
        }
        n ← xs[i]
    }",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn a_fact_proven_inside_a_loop_does_not_outlive_a_break() {
    // The loop is left through `rumpe` before the length guard is reached on
    // the other path, so the guard's fact is not true after the loop.
    let source = list_fn(
        "lista<signatus> xs, signatus i",
        "    si i ≽ 0 {
        itera ab 0‥3 sit k {
            si i ≽ xs.longitudo() { rumpe }
        }
        n ← xs[i]
    }",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn a_loop_binding_assigned_in_the_body_loses_its_proof_after_the_loop() {
    let source = list_fn(
        "lista<signatus> xs, signatus i",
        "    varia signatus j ← 0
    si j ≺ xs.longitudo() {
        itera ∞ dum n ≺ 3 {
            j ← j + 5
            n ← n + 1
        }
        n ← xs[j]
    }",
    );
    assert_eq!(proofs(&source), vec![false]);
}

#[test]
fn a_ranged_cell_index_ending_at_the_axis_extent_is_proven() {
    let parameter = r"
functio read(tensor<f32, [8]> table, exactus<i32, 0 ‥ 8> row) → f32 {
    redde table[row]
}
";
    assert_eq!(proofs(parameter), vec![true]);

    let local = r"
functio read(tensor<f32, [8]> table) → f32 {
    sit exactus<i32, 0 ‥ 8> row ← 3
    redde table[row]
}
";
    assert_eq!(proofs(local), vec![true]);

    let too_wide = r"
functio read(tensor<f32, [8]> table, exactus<i32, 0 ‥ 16> row) → f32 {
    redde table[row]
}
";
    let result = test_support::analyze_source_la(too_wide);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(
        crate::catalog_semantic::semantic_spec(errors[0].kind).code,
        "SEM011"
    );
    assert_eq!(
        errors[0].diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::IndexRangeNotContained)
    );
}

/// A witness-ended cell proves its own axis at any slot. The comparison is per
/// component and by axis identity, so a cell ended by `A` proves the second slot
/// of a `[16, A]` receiver, not only the first.
#[test]
fn a_witness_ranged_cell_index_ending_at_its_own_axis_in_a_later_slot_is_proven() {
    let own = r"
functio fetch<magnitudo A>(exactus<i32, 0 ‥ A> col, tensor<f32, [16, A]> table) → f32 {
    redde table[[1, col]]
}
";
    assert_eq!(proofs(own), vec![true]);
}

/// The same cell read against another axis's slot stays checked: the proof never
/// borrows a relation from a witness the receiver does not use there.
#[test]
fn a_witness_ranged_cell_index_ending_at_another_axis_in_a_later_slot_is_checked() {
    let other = r"
functio fetch<magnitudo B, magnitudo A>(exactus<i32, 0 ‥ A> col, tensor<f32, [16, B]> table) → f32 {
    redde table[[1, col]]
}
";
    assert_eq!(proofs(other), vec![false]);
}

/// A high end written as an affine term (`0 ‥ A - 1`) is a strict `< A - 1`, not
/// `< A`. Symbolic endpoints compare by identity, so the proof is not extended to
/// the wider axis; the access keeps its run-time check.
#[test]
fn an_affine_witness_high_end_does_not_widen_to_the_axis() {
    let affine_hi = r"
functio fetch<magnitudo A>(exactus<i32, 0 ‥ A - 1> row, tensor<f32, [A, 16]> table) → f32 {
    redde table[[row, 1]]
}
";
    assert_eq!(proofs(affine_hi), vec![false]);
}

#[test]
fn a_witness_ranged_cell_index_ending_at_its_own_axis_is_proven() {
    let source = r"
functio fetch<magnitudo A>(exactus<i32, 0 ‥ A> row, tensor<f32, [A, 16]> table) → f32 {
    redde table[[row, 1]]
}
";
    assert_eq!(proofs(source), vec![true]);
}

#[test]
fn a_witness_ranged_cell_index_ending_at_another_axis_is_checked() {
    let source = r"
functio fetch<magnitudo B, magnitudo A>(exactus<i32, 0 ‥ B> row, tensor<f32, [A, 16]> table) → f32 {
    redde table[[row, 1]]
}
";
    assert_eq!(proofs(source), vec![false]);
}

#[test]
fn host_apud_tensor_and_matrix_binders_are_ranged_and_prove_index_by_type() {
    let literal_tensor = r"
functio copy_sum(tensor<f32, [8]> src, tensor<f32, [8]> dst) → f32 {
    varia f32 total ← 0.0
    itera ex src apud [i] sit v {
        total ← total + v + dst[i]
    }
    redde total
}
";
    assert_eq!(proofs(literal_tensor), vec![true]);

    let witness_tensor = r"
functio copy_witness<magnitudo N>(tensor<f32, [N]> src, tensor<f32, [N]> dst) → f32 {
    varia f32 total ← 0.0
    itera ex src apud [i] sit v {
        total ← total + v + dst[i]
    }
    redde total
}
";
    assert_eq!(proofs(witness_tensor), vec![true]);

    let reduction_tensor = r"
functio dot<magnitudo N>(tensor<f32, [N]> a, tensor<f32, [N]> b) → f32 {
    redde reducta via summa ex a apud [i] sit v {
        redde v * b[i]
    }
}
";
    assert_eq!(proofs(reduction_tensor), vec![true]);

    // List `apud` binders stay `int` (not `trapping<int, 0 ‥ E>`).
    let list_source = r"
functio walk_list(lista<signatus> xs) → signatus {
    varia signatus total ← 0
    itera ex xs apud [i] sit v {
        total ← total + i + v
    }
    redde total
}
";
    let unit = crate::test_support::analyze_source_la(list_source);
    assert!(unit.result.is_ok(), "{:?}", unit.result.diagnostics);
    for ty in unit.result.types.types() {
        assert!(
            !matches!(
                ty,
                radix_types::Type::RangedInt { .. } | radix_types::Type::WitnessRangedInt { .. }
            ),
            "list apud must not intern a ranged signed type: {ty:?}"
        );
    }
}

#[test]
fn a_kernel_apud_binder_is_trapping_i32_ranged_and_allows_signed_offsets() {
    let source = r"
@ nucleum
@ publica
functio stencil(tensor<f32, [8]> src, varia tensor<f32, [8]> dst) → vacuum {
    itera ex src apud [i] filum lane sit x {
        si i ≻ 0 {
            dst[[i]] ← x + src[[i - 1]]
        } secus {
            dst[[i]] ← x
        }
    }
}
";
    let result = test_support::analyze_ok_la(source);
    let mut ids = IndexIds::default();
    ids.visit_program(result.hir.as_ref().expect("hir"));
    let proven: Vec<bool> = ids
        .0
        .into_iter()
        .map(|id| result.shape_obligations.proven_indexes.contains(&id))
        .collect();
    // `dst[[i]]` (twice) is proven by `i: trapping<i32, 0 ‥ 8>`; `src[[i - 1]]` keeps its check
    // unless `i > 0` flow-proves `i - 1 >= 0`. Either way `dst[[i]]` is proven and `i - 1` is valid.
    assert!(proven[0], "first dst[[i]] is proven: {proven:?}");
    assert!(proven[2], "second dst[[i]] is proven: {proven:?}");
}

#[test]
fn a_contained_ranged_kernel_index_is_in_proven_indexes() {
    let source = r"
@ nucleum
@ publica
functio read_ranged(tensor<f32, [8]> table, exactus<i32, 0 ‥ 8> idx, varia tensor<f32, [1]> out) → vacuum {
    out[[0]] ← table[[idx]]
}
";
    let result = test_support::analyze_ok_la(source);
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnprovenKernelIndex)),
        "contained ranged kernel index must not emit WARN033: {:?}",
        result.diagnostics
    );
    let mut ids = IndexIds::default();
    ids.visit_program(result.hir.as_ref().expect("hir"));
    let proven: Vec<bool> = ids
        .0
        .into_iter()
        .map(|id| result.shape_obligations.proven_indexes.contains(&id))
        .collect();
    assert_eq!(proven, vec![false, true]);
}

#[test]
fn pure_user_call_preserves_list_index_proof_in_straight_line_and_loop() {
    let source = r"
functio adde_unum(signatus x) purus → signatus { redde x + 1 }
functio f(varia lista<signatus> xs, signatus i) → signatus {
    varia signatus total ← 0
    si i ≽ 0 et i ≺ xs.longitudo() {
        sit signatus ? ← adde_unum(i)
        total ← total + xs[i]
    }
    itera ab 0‥xs.longitudo() sit j {
        sit signatus ? ← adde_unum(j)
        total ← total + xs[j]
    }
    redde total
}
";
    assert_eq!(proofs(source), vec![true, true]);
}

#[test]
fn impure_and_mut_pure_user_calls_still_drop_list_index_proof() {
    let impure = r"
functio impura(signatus x) → signatus { redde x + 1 }
functio f(lista<signatus> xs, signatus i) → signatus {
    si i ≽ 0 et i ≺ xs.longitudo() {
        sit signatus ? ← impura(i)
        redde xs[i]
    }
    redde 0
}
";
    assert_eq!(proofs(impure), vec![false]);

    let pure_mut = r"
functio cresce(varia lista<signatus> ys) purus → vacuum { ys.appende(1) }
functio f(varia lista<signatus> xs, signatus i) → signatus {
    si i ≽ 0 et i ≺ xs.longitudo() {
        cresce(varia xs)
        redde xs[i]
    }
    redde 0
}
";
    assert_eq!(proofs(pure_mut), vec![false]);
}
