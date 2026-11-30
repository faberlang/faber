//! Validation-only probe for tensor `expande([...], axis n)` calls.
//!
//! Called by `expr` before ordinary method dispatch. It recognizes an exact
//! argument layout and locale-resolved intrinsic name, checks the receiver,
//! and requires a tensor with a directly stored tuple shape. The literal target
//! list must contain rank + 1 plain elements, and the axis must be a resolved
//! integer constant in `0..=rank`. This probe does not compare target extents
//! with receiver extents or implement the broadcast-back transformation.
//!
//! All IDs, symbols, constant bindings, and checker context must come from the
//! same analysis. Receiver checking can rewrite HIR, solve types, update side
//! tables, and diagnose errors. Its result is cached in `twin_probed_receiver`
//! so ordinary checking does not visit that receiver twice. Once recognition
//! reaches the receiver, even a declined probe can leave these effects behind.
//!
//! A local validation failure appends one named issue and returns `Refused`;
//! `expr` returns `error_type`, but this probe does not set the call's `ty`.
//! Both a declined probe and a validated call return `NotApplicable`. The call
//! itself remains unchanged, including its axis argument, and ordinary method
//! checking still owns acceptance. `Expanded` is reserved and never produced.
//! There is no file or process I/O; execution and broadcast lowering live later
//! in the pipeline, not in this probe.
#[allow(clippy::wildcard_imports)]
use super::*;

/// The `axis` argument is not a compile-time constant.
const ISSUE_EXPANDED_AXIS_NOT_CONSTANT: &str = "expanded_axis_not_constant";
/// The target list does not hold exactly rank + 1 extents.
const ISSUE_EXPANDED_AXIS_RANK_MISMATCH: &str = "expanded_axis_rank_mismatch";
/// The named axis lies outside `0..=rank`.
const ISSUE_EXPANDED_AXIS_OUT_OF_RANGE: &str = "expanded_axis_out_of_range";

/// Probe result used to decide whether ordinary expression dispatch continues.
///
/// This is not a typecheck-success result: receiver checking and later ordinary
/// method checking can report diagnostics independently of this outcome.
pub(super) enum ExpandedAxis {
    /// Either the shape/name was not recognized or local validation passed.
    /// Continue ordinary checking; the receiver may already have been checked.
    NotApplicable,
    /// One local axis/rank issue was reported. The caller returns its error
    /// sentinel without ordinary dispatch; the call is not annotated here.
    Refused,
    /// Reserved outcome for a broadcast rewrite; no current path constructs it.
    #[allow(dead_code)] // next: rewrite constructs this
    Expanded,
}

impl TypeChecker<'_> {
    /// Validate a recognized tensor expansion's target-list count and axis.
    ///
    /// Requires two positional, unspread arguments, only the second marked
    /// `axis`, and no type arguments or conversion route. Missing interner,
    /// other names, non-tensor receivers, non-tuple shapes, and non-plain
    /// array targets decline with `NotApplicable`, not a local diagnostic.
    ///
    /// Receiver checking happens before target/axis validation and its effects
    /// remain on all later exits. For a recognized target, validation reports
    /// only the first local failure: nonconstant axis, wrong target rank, then
    /// axis out of range. The constant query reads `const_int_values` without
    /// typechecking either argument. Passing leaves the axis argument intact
    /// and returns `NotApplicable`; it does not prove that ordinary intrinsic
    /// arity, marker, extent, or type checks will accept the call.
    pub(super) fn desugar_expanded_axis(&mut self, expr: &mut HirExpression) -> ExpandedAxis {
        let HirExpressionKind::MethodCall(receiver, name, type_args, args, conversion) =
            &mut expr.kind
        else {
            return ExpandedAxis::NotApplicable;
        };
        // The probe claims only the exact shape: two positional arguments,
        // the second axis-marked, with no type arguments, names, spreads, or
        // conversion. Anything else is an ordinary call.
        if !type_args.is_empty()
            || conversion.is_some()
            || args.len() != 2
            || args[1].marker != Some(radix_hir::HirArgMarker::Axis)
            || args[0].marker.is_some()
            || args[0].spread
            || args[0].name.is_some()
            || args[1].spread
            || args[1].name.is_some()
        {
            return ExpandedAxis::NotApplicable;
        }
        let Some(interner) = self.interner else {
            return ExpandedAxis::NotApplicable;
        };
        // Canonicalization is only for recognizing this probe. Leave the
        // authored method symbol for ordinary locale-aware call checking.
        let surface = interner.resolve(*name).to_owned();
        let canonical = self
            .config
            .locale_pack
            .and_then(|pack| {
                pack.intrinsic_canonical(radix_intrinsics::IntrinsicReceiver::Tensor, &surface)
            })
            .map_or(surface, str::to_owned);
        if radix_intrinsics::IntrinsicId::from_canonical_key(&canonical)
            != Some(radix_intrinsics::IntrinsicId::Expanded)
        {
            return ExpandedAxis::NotApplicable;
        }
        let receiver_ty = self.check_expr(receiver);
        // The receiver is checked exactly once, whether the probe declines or
        // the call is rewritten (see `twin_probed_receiver`).
        self.expr_handoff.twin_probed_receiver = Some((receiver.id, receiver_ty));
        let resolved = self.resolve_inferred_type(receiver_ty);
        let dispatch = self.types.peel_access_marker(resolved).1;
        let shape = match self.types.get(dispatch) {
            Type::Tensor(_, shape) => *shape,
            _ => return ExpandedAxis::NotApplicable,
        };
        let rank = match self.types.get_index(shape) {
            IndexExpr::Tuple(dims) => dims.len(),
            _ => return ExpandedAxis::NotApplicable,
        };
        // Only a plain element list counts as a target shape: a spread or a
        // hole element is not a literal extent list, so the probe declines.
        let target_rank = match &args[0].expr.kind {
            HirExpressionKind::Array(elements) => {
                let mut count = 0usize;
                for element in elements {
                    match element {
                        HirArrayElement::Expr(_) => count += 1,
                        HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => {
                            return ExpandedAxis::NotApplicable;
                        }
                    }
                }
                count
            }
            _ => return ExpandedAxis::NotApplicable,
        };
        // A nonconstant axis owns the first diagnostic even when the target
        // count is also wrong. Argument type/extent checks remain downstream.
        let Some(axis) =
            super::integer_range::const_int_value_resolved(&args[1].expr, &self.const_int_values)
        else {
            self.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_EXPANDED_AXIS_NOT_CONSTANT,
                args[1].span,
            );
            return ExpandedAxis::Refused;
        };
        if target_rank != rank + 1 {
            self.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_EXPANDED_AXIS_RANK_MISMATCH,
                args[0].span,
            );
            return ExpandedAxis::Refused;
        }
        if !(0..=rank as i128).contains(&axis) {
            self.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_EXPANDED_AXIS_OUT_OF_RANGE,
                args[1].span,
            );
            return ExpandedAxis::Refused;
        }
        // No axis removal or broadcast rewrite has happened. Ordinary method
        // checking must still validate the unchanged argument list and markers.
        ExpandedAxis::NotApplicable
    }
}
