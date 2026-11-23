//! The checker's index proofs reach MIR (need, slice 4): an access
//! whose every index component the checker proved in range lowers to a
//! `ProvenIndex` projection, and an access nothing proved lowers to `Index`.
//! No MIR stage derives a proof of its own. A witness-ended ranged cell carries
//! its checker proof but has no store lowering yet, so its unit still refuses
//! MIR lowering by name.

use crate::codegen::Target;
use crate::driver::{AnalyzedModule, Config, Session};
use crate::mir::{MirLoweringOptions, lower_analyzed_unit};
use crate::program::analyze_prepared_program_name;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind, HirId};
use radix_mir::visit::MirVisitor;
use radix_mir::{MirPlace, MirProjection};

fn analyze(source: &str) -> AnalyzedModule {
    analyze_prepared_program_name(
        &Session::new(Config::default().with_target(Target::HirTypeScript)),
        "index-proof.fab",
        &format!("+++\nlocale = \"en\"\n+++\n{source}"),
    )
    .unwrap_or_else(|errors| panic!("source must analyze: {errors:?}"))
}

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

/// One flag per `Index` expression, in source order: true when the checker
/// recorded that access in `proven_indexes`.
fn checker_proofs(source: &str) -> Vec<bool> {
    let unit = analyze(source);
    let mut ids = IndexIds::default();
    ids.visit_program(&unit.hir);
    ids.0
        .into_iter()
        .map(|id| unit.shape_obligations.proven_indexes.contains(&id))
        .collect()
}

#[derive(Default)]
struct Projections {
    checked: usize,
    proven: usize,
}

impl MirVisitor for Projections {
    fn visit_place(&mut self, place: &MirPlace) {
        for projection in &place.projections {
            match projection {
                MirProjection::Index(_) => self.checked += 1,
                MirProjection::ProvenIndex(_) => self.proven += 1,
                _ => {}
            }
        }
        radix_mir::visit::walk_place(self, place);
    }
}

/// `(checked, proven)` index projections in the lowered program of `source`.
fn index_projections(source: &str) -> (usize, usize) {
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering validates");
    let mut seen = Projections::default();
    for function in &lowered.validated.program().functions {
        seen.visit_function(function);
    }
    (seen.checked, seen.proven)
}

#[test]
fn a_loop_bounded_list_read_lowers_as_a_proven_projection() {
    let source = r#"
fn total(list<int> xs) → int {
    mut int sum ← 0
    for range 0‥xs.length() let i {
        sum ← sum + xs[i]
    }
    return sum
}

main {
    print total([1, 2, 3])
}
"#;
    assert_eq!(index_projections(source), (0, 1));
}

#[test]
fn an_unbounded_list_read_lowers_as_a_checked_projection() {
    let source = r#"
fn pick(list<int> xs, int at) → int {
    return xs[at]
}

main {
    print pick([1, 2, 3], 1)
}
"#;
    assert_eq!(index_projections(source), (1, 0));
}

#[test]
fn only_the_proven_access_of_two_is_proven() {
    let source = r#"
fn mixed(list<int> xs, int at) → int {
    mut int sum ← 0
    for range 0‥xs.length() let i {
        sum ← sum + xs[i]
    }
    return sum + xs[at]
}

main {
    print mixed([1, 2, 3], 1)
}
"#;
    assert_eq!(index_projections(source), (1, 1));
}

#[test]
fn a_witness_ranged_tensor_coordinate_is_proven_when_it_ends_at_the_axis() {
    let source = r#"
fn fetch<size A>(trapping<i32, 0 ‥ A> row, tensor<f32, [A, 16]> table) → f32 {
    return table[[row, 1]]
}

main {
    print 0
}
"#;
    assert_eq!(checker_proofs(source), vec![true]);
    // A witness-ended store has no lowering yet, so the proof cannot reach a
    // MIR projection; the gate must keep refusing it by name.
    let unit = analyze(source);
    let Err(errors) = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()) else {
        panic!("witness-ended ranges must not lower before their store lowering exists");
    };
    assert_eq!(errors[0].issue, "ranged_witness_store_not_built");
}

#[test]
fn a_witness_ranged_tensor_coordinate_ending_at_another_axis_is_unproven() {
    let source = r#"
fn fetch<size B, size A>(trapping<i32, 0 ‥ B> row, tensor<f32, [A, 16]> table) → f32 {
    return table[[row, 1]]
}

main {
    print 0
}
"#;
    assert_eq!(checker_proofs(source), vec![false]);
}

#[test]
fn a_call_after_the_proof_leaves_the_access_checked() {
    let source = r#"
fn grow(mut list<int> xs, int at) → int {
    let int c ← at ⤒ 0
    if c ≺ xs.length() {
        let int first ← xs[c]
        xs.append(first)
        return xs[c]
    }
    return 0
}

main {
    mut list<int> xs ← [1, 2, 3]
    print grow(mut xs, 1)
}
"#;
    assert_eq!(index_projections(source), (1, 1));
}
