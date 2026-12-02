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
//! a sibling parameter defers that store to the call site, where every argument
//! operand is available.
//!
//! A device kernel that walks the indexed axis carries the same proof end to end:
//! a row loop over that axis proves `table[[row, 1]]`, while a row bounded by a
//! different axis stays checked. Those two tests lower the concrete kernel and
//! inspect its place projections.

use crate::codegen::Target;
use crate::driver::{AnalyzedModule, Config, Session};
use crate::mir::{MirLoweringOptions, lower_analyzed_unit};
use crate::program::analyze_prepared_program_name;
use crate::semantic::Primitive;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind, HirId};
use radix_mir::visit::MirVisitor;
use radix_mir::{
    MirBinOp, MirCollectionOp, MirIntrinsic, MirOperand, MirPlace, MirPlaceBase, MirProjection, MirShapeExpr,
    MirStatementKind, MirTempId, MirValueKind,
};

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
fn a_host_call_to_a_witness_ranged_reader_lowers_with_the_sibling_witness() {
    // The only way to reach `fetch` from `main` is to pass a value into its
    // witness-ended parameter, which is a store. Its size witness is bound only
    // through the sibling tensor parameter, so the argument store is lowered at
    // the call site once both operands exist.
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
    lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("a sibling-witnessed argument store lowers at the call site");
    // The host read still goes through `TensorGet`, so the projection counts do
    // not change: no checked or proven place projection.
    assert_eq!(index_projections(source), (0, 0));
}

#[test]
fn an_explicit_size_argument_lowers_the_argument_store_at_the_call_site() {
    // An explicit `size 4` argument binds the callee's `A` without inference, so
    // the caller resolves the store's high end from that static binding instead
    // of from the sibling tensor axis. The store is still deferred to the call
    // site, where the rewritten argument carries the checked `Convert`.
    let source = r#"
fn fetch<size A>(trapping<i32, 0 ‥ A> row, tensor<f32, [A, 16]> table) → f32 {
    return table[[row, 1]]
}

main {
    let tensor<f32, [4, 16]> table ← empty
    print fetch<size 4>(1, table)
}
"#;
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("an explicit size argument store lowers at the call site");
    let statements: Vec<_> = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .collect();
    let (call, store, destination) = statements
        .iter()
        .find_map(|statement| {
            let MirStatementKind::RuntimeCall { call, destination } = &statement.kind else {
                return None;
            };
            let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
                return None;
            };
            let store = conversion
                .store
                .as_ref()
                .filter(|site| site.kind == radix_hir::HirStoreKind::Argument)?;
            Some((call, store, destination))
        })
        .expect("the argument store Convert is emitted at the call site");
    assert_eq!(call.args.len(), 3, "the store Convert carries [value, lo, hi]");
    assert_eq!(
        call.args[1],
        radix_mir::MirOperand::Constant(radix_mir::MirConstant::Int(0)),
        "lo is the literal start"
    );
    // The explicit `size 4` argument binds the callee's `A` statically, so the
    // store's inclusive high end is the numerus `4 - 1`: the binding supplies the
    // base, not the sibling tensor axis. The affine term is peeled out of the
    // shape bridge: the non-negative base crosses as `TensorShapeSize` →
    // `Convert` → `numerus`, and the signed offset rides a numerus add, so an
    // end below zero reaches the store trap instead of failing in the bridge.
    let define = |temp: radix_mir::MirTempId| {
        statements
            .iter()
            .find_map(|statement| match &statement.kind {
                MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace { base: radix_mir::MirPlaceBase::Temp(candidate), .. }),
                    call,
                } if *candidate == temp => Some(call),
                _ => None,
            })
            .unwrap_or_else(|| panic!("temp {temp:?} is defined by a runtime call"))
    };
    let radix_mir::MirOperand::Temp(hi) = call.args[2] else {
        panic!("the high end is a run-time extent, got {:?}", call.args[2]);
    };
    let converted = statements
        .iter()
        .find_map(|statement| {
            let MirStatementKind::Assign { place, value } = &statement.kind else {
                return None;
            };
            let MirPlace { base: radix_mir::MirPlaceBase::Temp(candidate), .. } = place else {
                return None;
            };
            if *candidate != hi {
                return None;
            }
            let MirValueKind::Binary { op: MirBinOp::Add, lhs, rhs } = &value.kind else {
                panic!("the high end is a numerus add, got {:?}", value.kind);
            };
            let radix_mir::MirOperand::Temp(converted) = lhs else {
                panic!("the high end add reads a converted temp, got {lhs:?}");
            };
            assert_eq!(
                rhs,
                &radix_mir::MirOperand::Constant(radix_mir::MirConstant::Int(-1)),
                "the inclusive high end subtracts one"
            );
            Some(*converted)
        })
        .expect("the high end adds the peeled offset to a converted base");
    let hi_convert = define(converted);
    let MirIntrinsic::Convert(hi_conversion) = &hi_convert.intrinsic else {
        panic!("the converted base temp is a conversion, got {:?}", hi_convert.intrinsic);
    };
    assert!(hi_conversion.store.is_none(), "the high end carries no store site");
    assert_eq!(
        hi_conversion.target_ty.semantic_id(),
        unit.types.primitive(Primitive::Int),
        "the explicit-size high end converts to numerus"
    );
    let [radix_mir::MirOperand::Temp(extent)] = &hi_convert.args[..] else {
        panic!("the high-end conversion takes one extent, got {:?}", hi_convert.args);
    };
    assert_eq!(
        define(*extent).intrinsic,
        MirIntrinsic::TensorShapeSize(MirShapeExpr::Literal(4)),
        "the explicit size binding supplies the peeled base of the inclusive high end"
    );
    assert_eq!(
        store.slot.map(|slot| unit.interner.resolve(slot)),
        Some("row"),
        "the deferred store keeps the callee parameter's name"
    );
    let Some(MirPlace { base: radix_mir::MirPlaceBase::Temp(store_temp), .. }) = destination else {
        panic!("the store Convert writes a temp, got {destination:?}");
    };
    let store_position = statements
        .iter()
        .position(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace { base: radix_mir::MirPlaceBase::Temp(candidate), .. }),
                    ..
                } if *candidate == *store_temp
            )
        })
        .expect("the store Convert is a statement");
    let call_position = statements
        .iter()
        .position(|statement| match &statement.kind {
            MirStatementKind::Call { args, .. } => args.contains(&radix_mir::MirOperand::Temp(*store_temp)),
            MirStatementKind::RuntimeCall { call, .. } => call
                .args
                .contains(&radix_mir::MirOperand::Temp(*store_temp)),
            _ => false,
        })
        .expect("the rewritten argument reaches the callee call");
    assert!(
        store_position < call_position,
        "the store Convert is emitted before the call that consumes it"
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
    let int c ← at ⊔ 0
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

#[test]
fn a_contained_ranged_kernel_index_lowers_to_proven_index_with_no_guard() {
    let source = r#"
@ kernel
@ public
fn pick(tensor<f32, [8]> table, trapping<i32, 0 ‥ 8> idx, mut tensor<f32, [1]> out) → void {
    out[[0]] ← table[[idx]]
}

main {
    let tensor<f32, [8]> table ← empty
    let trapping<i32, 0 ‥ 8> idx ← 3
    mut tensor<f32, [1]> out ← empty
    pick(table, idx, mut out)
    print out[[0]]
}
"#;
    assert_eq!(checker_proofs(source), vec![false, true, false]);
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering validates");
    let mut seen = Projections::default();
    let mut unproven = 0usize;
    for function in &lowered.validated.program().functions {
        seen.visit_function(function);
        unproven += radix_mir::abi::unproven_indexes(function, lowered.validated.validation()).len();
    }
    // `out[[0]]` is an all-literal access (excluded from `proven_indexes`, proven statically by
    // `abi/lane_index.rs`); `table[[idx]]` is proven by `idx: trapping<i32, 0 ‥ 8>` and lowers
    // to `ProvenIndex`. Neither produces an unproven index guard.
    assert_eq!(
        (seen.checked, seen.proven),
        (1, 1),
        "out[[0]] stays literal Index and table[[idx]] lowers to ProvenIndex"
    );
    assert_eq!(unproven, 0, "contained ranged kernel index must require no runtime guard");
}

#[test]
fn kernel_ranged_coordinate_2d_index_and_cast_lower_and_validate() {
    let source = r"
@ public
kernel k<size R, size C>(tensor<f32, [R, C]> dom, mut tensor<f32, [R, C]> dst) → void {
    for from dom at [i, j] thread lane let e {
        let i32 ii ← i ↦ i32
        let f32 v ← dst[[i, j]]
        dst[[i, j]] ← v + (ii ↦ f32) + e
    }
}

main {
    let tensor<f32, [2, 3]> dom ← tf32[2, 3] {}
    mut tensor<f32, [2, 3]> dst ← tf32[2, 3] {}
    k(dom, mut dst)
}
";
    let unit = analyze(source);
    lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("kernel with ranged apud 2D indexing and i32 cast must lower and validate");
}

#[test]
fn host_ranged_coordinate_tensor_index_and_grouped_reduction_validate() {
    let source = r"
fn single_index(tf32[3] a, tf32[3] b, mut tf32[3] out) → f32 {
    mut f32 total ← 0.0
    for from a at [i] let x {
        total ← total + x + b[i]
        out[[i]] ← x * 2.0
    }
    return total
}

fn multi_index(tf32[2] rows, tf32[3] cols, mut tf32[2, 3] grid, mut tf32[2, 3] threaded) → void {
    for from rows at [i] let r {
        for from cols at [j] let c {
            grid[[i, j]] ← r + c
        }
    }
    for from rows at [i] thread lane let r {
        for from cols at [j] thread lane let c {
            threaded[[i, j]] ← r + c
        }
    }
}

fn grouped_keys(tf32[6] vals, tensor<int, [6]> keys, tf32[2, 2, 3] cube) → void {
    let tensor<int, [3]> a ← reduce via count from vals at [i] per keys[i] let s {
        return s ≻ 1.0
    }
    let tensor<int, [2, 2]> b ← reduce via count from cube at [i, j, k] per [i, j] let s {
        return s ≻ 1.0
    }
    print a
    print b
}

main {
    let list<f32> a_vals ← [1.0, 2.0, 3.0]
    let tf32[3] a ← a_vals ↦ tf32[3]
    let list<f32> b_vals ← [4.0, 5.0, 6.0]
    let tf32[3] b ← b_vals ↦ tf32[3]
    mut tf32[3] out ← tf32[3] {}
    let f32 s ← single_index(a, b, mut out)
    print s
    let list<f32> row_vals ← [1.0, 2.0]
    let tf32[2] rows ← row_vals ↦ tf32[2]
    let list<f32> col_vals ← [10.0, 20.0, 30.0]
    let tf32[3] cols ← col_vals ↦ tf32[3]
    mut tf32[2, 3] grid ← tf32[2, 3] {}
    mut tf32[2, 3] threaded ← tf32[2, 3] {}
    multi_index(rows, cols, mut grid, mut threaded)
    let list<f32> flat_vals ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let tf32[6] vals ← flat_vals ↦ tf32[6]
    let tensor<int, [6]> keys ← [0, 1, 2, 0, 1, 2] ↦ tensor<int, [6]>
    let list<f32> cube_vals ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    let tf32[2, 2, 3] cube ← cube_vals ↦ tf32[2, 2, 3]
    grouped_keys(vals, keys, cube)
}
";
    let unit = analyze(source);
    lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("host ranged apud coordinate tensor indices and grouped reduction keys must lower and validate");
}

/// The one `Argument`-site store `Convert` in the lowered program, with its destination temp.
fn argument_store_convert(lowered: &crate::mir::LoweredMirUnit) -> (radix_mir::MirRuntimeCall, MirTempId) {
    let statements: Vec<_> = lowered
        .validated
        .program()
        .functions
        .iter()
        .chain(&lowered.generic_templates)
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .collect();
    let (call, destination) = statements
        .iter()
        .find_map(|statement| {
            let MirStatementKind::RuntimeCall { call, destination } = &statement.kind else {
                return None;
            };
            let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
                return None;
            };
            let store = conversion
                .store
                .as_ref()
                .filter(|site| site.kind == radix_hir::HirStoreKind::Argument)?;
            let destination = match destination {
                Some(MirPlace { base: MirPlaceBase::Temp(temp), .. }) => Some(temp),
                _ => None,
            };
            Some((call, store, destination))
        })
        .map(|(call, _, destination)| (call.clone(), destination.expect("the store Convert writes a temp")))
        .expect("the argument store Convert is emitted at the call site");
    (call, *destination)
}

#[test]
fn a_generic_caller_binds_the_callee_witness_through_its_own_size_parameter() {
    let source = r#"
fn fetch<size A>(trapping<i32, 0 ‥ A> row, tensor<f32, [A]> table) → i32 {
    return row
}

fn use_table<size N>(tensor<f32, [N]> table) → i32 {
    return fetch(1, table)
}

main {
    let tensor<f32, [4]> table ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    print use_table(table)
}
"#;
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("a generic caller lowers the callee witness store through its own size parameter");
    let (call, _) = argument_store_convert(&lowered);
    assert_eq!(call.args.len(), 3, "the store Convert carries [value, lo, hi]");
    assert_eq!(
        call.args[1],
        MirOperand::Constant(radix_mir::MirConstant::Int(0)),
        "lo is the literal start"
    );
    // The high end is not a constant: it reads the caller's tensor formal axis 0, the same
    // witness the checker recorded for `use_table`'s own `N`, instead of refusing the callee's
    // rigid `Param(A)`.
    assert_eq!(
        call.args[0],
        MirOperand::Constant(radix_mir::MirConstant::Int(1)),
        "the value stays the raw source"
    );
    assert_ne!(
        call.args[2],
        MirOperand::Constant(radix_mir::MirConstant::Int(3)),
        "hi is a run-time extent, not a folded literal"
    );
}

#[test]
fn a_generic_caller_lowers_an_affine_witness_end_through_its_own_size_parameter() {
    // `saturating<u8, 1 ‥ A - 1>`: the high end is an affine callee generic. The substitution
    // rebuilds it over the caller's size parameter before the store, so `interior(9, table)`
    // with `N = 4` clamps to the inclusive `1 ‥ 3` range's top.
    let source = r#"
fn interior<size A>(saturating<u8, 1 ‥ A - 1> value, tensor<f32, [A]> table) → u8 {
    return value
}

fn use_table<size N>(tensor<f32, [N]> table) {
    print interior(9, table)
}

main {
    let tensor<f32, [4]> table ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    use_table(table)
}
"#;
    let unit = analyze(source);
    lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("an affine callee witness end lowers through the caller's own size parameter");
}

#[test]
fn a_generic_caller_lowers_an_empty_witness_end_through_its_own_size_parameter() {
    // `wrapping<u8, 1 ‥ A - 1>` with `A = 1` is empty; every store traps under all policies.
    // Lowering must still bind both ends through the caller's parameter rather than decline.
    let source = r#"
fn ring<size A>(wrapping<u8, 1 ‥ A - 1> value, tensor<f32, [A]> table) → u8 {
    return value
}

fn use_table<size N>(tensor<f32, [N]> table) → u8 {
    return ring(0, table)
}

main {
    let tensor<f32, [1]> table ← [1.0] ↦ tensor<f32, [1]>
    print use_table(table)
}
"#;
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("an empty witness-ended call argument still lowers its checked store");
    let (call, _) = argument_store_convert(&lowered);
    assert_eq!(call.args.len(), 3, "the empty range still stores with [value, lo, hi]");
}
