//! The checker's index proofs reach MIR (need, slice 4): an access
//! whose every index component the checker proved in range lowers to a
//! `ProvenIndex` projection, and an access nothing proved lowers to `Index`.
//! No MIR stage derives a proof of its own. A witness-ended ranged cell carries
//! its checker proof into a `ProvenIndex` projection when its end is the indexed
//! axis; a mismatched witness stays a checked `Index`. A store into such a cell
//! carries its run-time ends as operands for the Cranelift runner.
//!
//! A host tensor coordinate read lowers through the `TensorGet` runtime call,
//! which carries no index proof, so a host `fetch` has no index place projection
//! whether or not the checker proved the access. `ProvenIndex` appears on the
//! place-projection paths only, which means device and host-kernel lowering; that
//! half is pinned in `radix-mir-lower`'s `place_test`. A witness-ended store
//! carries its ends as conversion operands; a call whose witness is bound only by
//! a sibling parameter still refuses lowering by name at monomorphization.
//!
//! A device kernel that walks the indexed axis carries the same proof end to end:
//! a row loop over that axis proves `table[[row, 1]]`, while a row bounded by a
//! different axis stays checked. Those two tests lower the concrete kernel and
//! inspect its place projections.

use crate::codegen::Target;
use crate::driver::{AnalyzedModule, Config, Session};
use crate::mir::{MirLoweringOptions, lower_analyzed_unit};
use crate::program::analyze_prepared_program_name;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind, HirId};
use radix_mir::visit::MirVisitor;
use radix_mir::{MirCollectionOp, MirIntrinsic, MirPlace, MirProjection, MirStatementKind};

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

/// Number of `TensorGet` runtime calls in the executable program and the
/// generic templates lowering retained.
fn tensor_gets(source: &str) -> usize {
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering validates");
    lowered
        .validated
        .program()
        .functions
        .iter()
        .chain(&lowered.generic_templates)
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .filter(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorGet)
            )
        })
        .count()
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
    // The proof stops at the checker on this route: the generic `fetch` body
    // remains a template, and a host tensor coordinate read lowers through
    // `TensorGet`, which carries no index projection. The projection half for
    // this very access is pinned in `radix-mir-lower`'s `place_test`.
    assert_eq!(index_projections(source), (0, 0));
    assert_eq!(tensor_gets(source), 1);
}

#[test]
fn a_host_call_to_a_witness_ranged_reader_still_declines_by_name() {
    // The only way to reach `fetch` from `main` is to pass a value into its
    // witness-ended parameter, which is a store. This call leaves the size
    // witness bound only through the sibling tensor parameter, so lowering
    // still refuses it by name before a host program carries the read.
    let source = r#"
fn fetch<size A>(trapping<i32, 0 ‥ A> row, tensor<f32, [A, 16]> table) → f32 {
    return table[[row, 1]]
}

main {
    let tensor<f32, [4, 16]> table ← empty
    print fetch(1, table)
}
"#;
    let unit = analyze(source);
    let errors = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .err()
        .expect("an unbound sibling witness must refuse lowering");
    assert!(
        errors.iter().any(|error| error.issue
            == "unsupported_mir_lowering_runtime_shape_relation_retains_an_unbound_generic_dimension_not_yet"),
        "expected the unbound-witness refusal, got {errors:?}"
    );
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
    assert_eq!(index_projections(source), (0, 0));
    assert_eq!(tensor_gets(source), 1);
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

#[test]
fn a_device_fetch_ending_at_the_indexed_axis_lowers_as_a_proven_projection() {
    let source = r#"
@ kernel
@ public
fn fetch<size A>(tensor<f32, [A, 16]> table, mut tensor<f32, [A, 16]> out) → void {
    for range 0 ‥ A let row {
        for range 0 ‥ 16 let col {
            out[[row, col]] ← table[[row, 1]]
        }
    }
}

main {
    let tensor<f32, [4, 16]> table ← empty
    mut tensor<f32, [4, 16]> out ← empty
    fetch(table, mut out)
    print out[[0, 0]]
}
"#;
    // Source order: the kernel's write, its read, then `main`'s host read.
    assert_eq!(checker_proofs(source), vec![true, true, false]);
    // The row loop ends at the tensor's row axis, so both the read and the write
    // carry the checker proof into the device place projections.
    assert_eq!(index_projections(source), (0, 2));
}

#[test]
fn a_device_fetch_ending_at_another_axis_lowers_as_a_checked_projection() {
    let source = r#"
@ kernel
@ public
fn fetch<size B, size A>(tensor<f32, [A, 16]> table, mut tensor<f32, [B, 16]> out) → void {
    for range 0 ‥ B let row {
        for range 0 ‥ 16 let col {
            out[[row, col]] ← table[[row, 1]]
        }
    }
}

main {
    let tensor<f32, [4, 16]> table ← empty
    mut tensor<f32, [8, 16]> out ← empty
    fetch(table, mut out)
    print out[[0, 0]]
}
"#;
    // Source order: the kernel's write, its read, then `main`'s host read.
    assert_eq!(checker_proofs(source), vec![true, false, false]);
    // The read ends at `B` while `table`'s row axis is `A`, so it stays a checked
    // `Index`; the write still ends at its own axis and stays proven.
    assert_eq!(index_projections(source), (1, 1));
}
