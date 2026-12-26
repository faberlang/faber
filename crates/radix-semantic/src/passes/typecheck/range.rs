//! Admission and scoped binder facts for Cartesian `IteraRange` products.
//!
//! `expr.rs` supplies the ordered ranges and name-only binders built by `lower::stmt`. Extents
//! were lowered outside the loop's binder scope; their `DefId`s still refer to outer bindings.
//! All IDs, interned names, resolver metadata, and range-flow facts must belong to the same
//! checker. Lowering selects the multi-source form; this module does not enforce a minimum
//! source count, reorder the lists, or turn the product into lockstep iteration.
//!
//! Each source is checked through `intervallum.rs` with direct steps permitted. Its bound type
//! becomes the corresponding binder type, with mutability inherited from the loop head.
//! `flow_range_produce.rs` seeds integer interval facts for the body. Ranges and binders must
//! have equal counts, and a binder spelling must not also name a path in any extent. These rules
//! diagnose ambiguous or malformed input; they do not prevent the recovery walk from installing
//! the paired prefix of bindings.
//!
//! Returns `vacuum` even after diagnostics. Non-range sources get a numeric recovery binder;
//! the body is still checked, binder range facts are released, and the temporary scope is popped.
//! Child checking can annotate HIR and extend type/inference tables; no file or process effects
//! occur here. Structural leftmost-outermost execution belongs to downstream HIR consumers,
//! not this checker. Single-source iteration and lockstep collection laws live in `expr.rs`
//! and `lockstep.rs`, respectively.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_lexer::Span;

/// Reject a one-range loop whose binder spelling also appears in its extent.
pub(super) fn check_range_extent_binder_shadowing(
    checker: &mut TypeChecker<'_>,
    range: &HirExpression,
    binder_name: Symbol,
) {
    let mut collector = ExtentReferenceCollector::default();
    collector.visit_expr(range);
    for def in collector.defs {
        let referenced = checker
            .binding_names
            .get(&def)
            .copied()
            .or_else(|| checker.resolver.get_symbol(def).map(|symbol| symbol.name));
        if referenced == Some(binder_name) {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ForLoopRangeExtentBinderShadowing,
                range.span,
            );
            break;
        }
    }
}

/// Check a range product, type its scoped binders and body, and return `vacuum`.
///
/// The caller supplies parallel source-ordered lists with analysis-local IDs. Each source is
/// checked before any product binder is installed, preserving outer extent references. A new
/// scope holds the paired binders while `check_loop_block` applies loop-entry range invalidation
/// and prevents body-only facts from escaping. Binder facts are seeded before that body check
/// and released before scope teardown.
///
/// # Diagnostics
///
/// Appends count, extent-name collision, and non-range-source errors, plus child diagnostics.
/// Count mismatch still checks every source and binds only the paired prefix; a non-range
/// source uses `numerus` as its recovery element type. The returned type is not an admission
/// certificate: diagnostics, HIR annotations, and inference changes persist after recovery.
pub(super) fn check_range_product_expr(
    checker: &mut TypeChecker<'_>,
    ranges: &mut [HirExpression],
    bindings: &[(DefId, Symbol)],
    mutable: bool,
    body: &mut HirBlock,
    span: Span,
) -> TypeId {
    // Report the count law before recovering with the paired prefix below. This is
    // Cartesian-product validation, not the lockstep family's length-equality check.
    if ranges.len() != bindings.len() {
        checker.errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::ForLoopRangeSourceBinderArityMismatch,
                SemanticErrorKind::TypeMismatch,
                span,
            )
            .with_arg("expected", ranges.len().to_string())
            .with_arg("actual", bindings.len().to_string()),
        );
    }

    // Shadowing law: ranges lowered outside the binder scope keep their outer
    // references, so a binder spelling that also occurs as a reference inside
    // any extent would name two different bindings. Compare spellings, not
    // DefIds — the extent reference and the binder are distinct defs by
    // construction.
    let binder_names: FxHashSet<Symbol> = bindings.iter().map(|(_, name)| *name).collect();
    if !binder_names.is_empty() {
        for range in ranges.iter() {
            let mut collector = ExtentReferenceCollector::default();
            collector.visit_expr(range);
            for def in collector.defs {
                let referenced = checker
                    .binding_names
                    .get(&def)
                    .copied()
                    .or_else(|| checker.resolver.get_symbol(def).map(|symbol| symbol.name));
                if referenced.is_some_and(|name| binder_names.contains(&name)) {
                    checker.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::ForLoopRangeExtentBinderShadowing,
                        range.span,
                    );
                    // One report per range: the first colliding reference
                    // proves the law broken, later ones add nothing.
                    break;
                }
            }
        }
    }

    // Every member must type as an interval. Reuse the single-range bound machinery,
    // including direct steps; a non-range member gets the product-specific diagnostic
    // rather than falling back to single-source or lockstep iteration. Each axis is a
    // direct walk entry: a literal nonpositive step is deferred to its `RangeStep` trap.
    let mut element_tys = Vec::with_capacity(bindings.len());
    for range in ranges.iter_mut() {
        let range_ty = checker.check_expr_as_direct_walk_source(range);
        if let Some(bound) = checker.intervallum_bound_type(range_ty) {
            element_tys.push(bound);
        } else {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ForLoopRangeMixedSource,
                range.span,
            );
            // Recovery placeholder: the binder still gets a numeric type so
            // the body reports its own errors instead of cascading this one.
            element_tys.push(checker.number_type());
        }
    }

    checker.push_scope();
    for ((def_id, _), element) in bindings.iter().zip(element_tys.iter()) {
        checker.insert_binding_with_scalar(*def_id, *element, false, mutable);
    }
    // Seeding hands each binder to the integer-interval flow facts, so the
    // body can narrow against the walked range; the release below forgets
    // those facts when the binder leaves scope.
    for ((def_id, name), range) in bindings.iter().zip(ranges.iter()) {
        checker.mark_loop_bounds_fact_sensitive(range);
        checker.seed_range_loop_binder(*def_id, *name, range);
        if has_computed_endpoint(range) {
            checker.loop_facts.computed_range_binders.insert(*def_id);
        }
    }
    checker.begin_loop_alias_exits(body);
    checker.check_loop_block(body);
    checker.end_loop_alias_exits(body);
    for (def_id, _) in bindings.iter() {
        checker.loop_facts.computed_range_binders.remove(def_id);
    }
    checker.release_range_binders(bindings.iter().map(|(def_id, _)| *def_id));
    checker.pop_scope();
    checker.vacuum_type()
}

/// Collect path references throughout an extent for the spelling-based shadowing check.
///
/// Uses the general HIR expression walker rather than interpreting only range endpoints, so
/// paths nested in calls, steps, or child blocks also participate. It does not resolve names.
#[derive(Default)]
struct ExtentReferenceCollector {
    /// Every `Path` definition found, in visit order; duplicates are
    /// harmless (the shadowing check only tests set membership).
    defs: Vec<DefId>,
}

impl HirVisitor for ExtentReferenceCollector {
    /// Retain this path's definition, then descend so nested extent references are not lost.
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Path(def) = &expr.kind {
            self.defs.push(*def);
        }
        walk_expr(self, expr);
    }
}

/// Whether a range derives its bound type from computed arithmetic.
pub(super) fn has_computed_endpoint(iter: &HirExpression) -> bool {
    match &iter.kind {
        HirExpressionKind::Range { start, end, .. } => [start, end].iter().any(|part| {
            matches!(
                part.kind,
                HirExpressionKind::Binary(..) | HirExpressionKind::Unary(..)
            )
        }),
        _ => false,
    }
}
