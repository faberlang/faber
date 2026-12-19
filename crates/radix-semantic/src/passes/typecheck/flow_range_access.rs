//! Decide whether list/text intrinsic accesses need an enclosing error sink.
//!
//! `intrinsics` calls this query after checking a failable method's arguments, before the
//! expression checker applies any call invalidation. Inputs are the registry row, checked HIR
//! receiver/arguments, and current interval facts. Only `List`/`Text` `apud` and `sectio`
//! rows and `List` count-based `prima` (`take`), `ultima` (`take_last`), and `omissa` (`drop`)
//! rows with a named length source qualify. The predicates are `0 ≼ i < length` for an element,
//! `0 ≼ start ≼ end ≼ length` for a half-open window (including the empty end window), and
//! `0 ≼ k ≼ length` for count-based list methods.
//!
//! Returns a Boolean, not a stored proof or a diagnostic. Missing facts, wrong arity, unknown
//! sources, and unsupported methods return `false`, leaving ordinary failable-call checking
//! in charge. Even a proven call still enters that checking when a local error sink is present,
//! so an authored default or handler remains legal. These queries neither mutate HIR/facts nor
//! remove runtime checks; index-projection proof recording lives in `flow_range_index`.
//!
//! Window ordering uses literal endpoints, offsets of the same binding, or an upper bound
//! matching the end's exact key. There is no general relation graph between two bindings.
//! Store-wrapper peeling only exposes expression shape; range queries remain responsible for
//! conversion policy and value bounds. Offset accumulation uses unchecked `i128` arithmetic
//! and assumes representable offsets. IDs, symbols, and mutation versions must come from this
//! checker run. No I/O is performed.

use radix_hir::{HirBinOp, HirCallArg, HirConversionTarget, HirExpression, HirExpressionKind};
use radix_intrinsics::{IntrinsicReceiver, MethodIntrinsic};

use super::flow_range::{BoundKey, IntRange};
use super::flow_range_produce::{hi_const, lo_const};
use super::{DefId, ErrorSink, TypeChecker};

/// Peel widening and typed implicit-conversion wrappers introduced at store boundaries.
/// This is structural peeling: explicit conversions and other expression forms remain intact;
/// numeric conversion policies are not inspected here.
fn through_store(expr: &HirExpression) -> &HirExpression {
    match &expr.kind {
        HirExpressionKind::Widen { operand, .. } => through_store(operand),
        HirExpressionKind::Conversion {
            source,
            target: HirConversionTarget::Type(_),
            implicit: Some(_),
            ..
        } => through_store(source),
        _ => expr,
    }
}

/// Recognize a path plus nested literal additions/subtractions after store-wrapper peeling.
/// `None` means an unsupported shape, not an unknown binding value. The resulting offset is
/// used only to compare two reads of the same binding; it is not an interval on its own.
/// Offset accumulation uses checked `i128` arithmetic; overflow makes the shape unsupported.
/// This recognizes syntax only; callers must establish checked integer operands and evaluate
/// its result together with the independent range bounds, never as a standalone safety proof.
fn binding_offset(expr: &HirExpression) -> Option<(DefId, i128)> {
    let expr = through_store(expr);
    let literal = super::integer_range::const_int_value;
    match &expr.kind {
        HirExpressionKind::Path(def) => Some((*def, 0)),
        HirExpressionKind::Binary(HirBinOp::Add, lhs, rhs) => match (literal(rhs), literal(lhs)) {
            (Some(offset), _) => binding_offset(lhs)
                .and_then(|(def, base)| base.checked_add(offset).map(|sum| (def, sum))),
            (None, Some(offset)) => binding_offset(rhs)
                .and_then(|(def, base)| base.checked_add(offset).map(|sum| (def, sum))),
            (None, None) => None,
        },
        HirExpressionKind::Binary(HirBinOp::Sub, lhs, rhs) => {
            let offset = literal(rhs)?;
            binding_offset(lhs)
                .and_then(|(def, base)| base.checked_sub(offset).map(|diff| (def, diff)))
        }
        _ => None,
    }
}

impl TypeChecker<'_> {
    /// Whether a checked failable list/text element or window call satisfies all bounds.
    ///
    /// Supply its resolved intrinsic row and checked operands at the current evaluation point,
    /// after argument effects and before any call invalidation. `false` means no discharge,
    /// including provably out-of-range input; this query does not issue an out-of-range error.
    /// `true` relaxes the handler requirement only, and does not override an authored local sink.
    /// It does not certify other failures of the method or bypass ordinary argument typing.
    /// List/text offsets and lengths use the matched intrinsic's indexing convention, not a
    /// separate byte-size or tensor-axis measure.
    pub(super) fn list_text_access_proven(
        &self,
        entry: &MethodIntrinsic,
        receiver: &HirExpression,
        args: &[HirCallArg],
    ) -> bool {
        if !matches!(
            entry.receiver,
            IntrinsicReceiver::List | IntrinsicReceiver::String
        ) {
            return false;
        }
        let Some(source) = self.length_source(through_store(receiver)) else {
            return false;
        };
        let len = self.flow.range_flow.live_length(source);
        let zero = BoundKey::Const(0);
        match (
            radix_intrinsics::IntrinsicId::from_canonical_key(entry.faber_name),
            args,
        ) {
            (Some(radix_intrinsics::IntrinsicId::At), [index]) => {
                let index = self.range_of_expr(&index.expr);
                index.proves_at_least(&zero, false)
                    && (self.flow.range_flow.proves_at_most(&index, &len, true)
                        || self
                            .const_values
                            .const_text_lengths
                            .get(&source)
                            .is_some_and(|&len_val| {
                                self.range_proves_at_most(&index, &BoundKey::Const(len_val), true)
                            }))
            }
            (Some(radix_intrinsics::IntrinsicId::Slice), [start, end]) => {
                let (start_range, end_range) = (
                    self.range_of_expr(&start.expr),
                    self.range_of_expr(&end.expr),
                );
                start_range.proves_at_least(&zero, false)
                    && self.proves_at_most_live_length(&end_range, source, &len)
                    && self.window_ordered(&start.expr, &end.expr, &start_range, &end_range)
            }
            (
                Some(
                    radix_intrinsics::IntrinsicId::Take
                    | radix_intrinsics::IntrinsicId::TakeLast
                    | radix_intrinsics::IntrinsicId::Drop,
                ),
                [count],
            ) if entry.receiver == IntrinsicReceiver::List => {
                let count_range = self.range_of_expr(&count.expr);
                count_range.proves_at_least(&zero, false)
                    && self.proves_at_most_live_length(&count_range, source, &len)
            }
            _ => false,
        }
    }

    /// Whether `range` proves `value ≼ source.length()` either directly/transitively against
    /// `len` or against the current proven constant lower bound on `source`'s live length
    /// (which is always at least `0`, so `0 ≼ xs.length()` holds unconditionally).
    fn proves_at_most_live_length(&self, range: &IntRange, source: DefId, len: &BoundKey) -> bool {
        if self.range_proves_at_most(range, len, false) {
            return true;
        }
        let min_len = self.min_length_of(source);
        self.range_proves_at_most(range, &BoundKey::Const(min_len), false)
    }

    /// Whether `receiver.sectio(start, end)` is a text/ASCII slice whose `end`
    /// is a pure `.length()` call on the same unmodified named binding as `receiver`.
    pub(super) fn is_suffix_slice_call(
        &self,
        entry: &MethodIntrinsic,
        receiver: &HirExpression,
        args: &[HirCallArg],
    ) -> bool {
        if entry.receiver != IntrinsicReceiver::String
            || radix_intrinsics::IntrinsicId::from_canonical_key(entry.faber_name)
                != Some(radix_intrinsics::IntrinsicId::Slice)
        {
            return false;
        }
        let [start, end] = args else {
            return false;
        };
        let Some(recv_def) = self.length_source(Self::peel_store_wrappers(receiver)) else {
            return false;
        };
        let HirExpressionKind::MethodCall(len_recv, len_name, _, len_args, _) =
            &Self::peel_store_wrappers(&end.expr).kind
        else {
            return false;
        };
        if !self.is_pure_length_call(len_recv, *len_name, len_args) {
            return false;
        }
        if self.length_source(Self::peel_store_wrappers(len_recv)) != Some(recv_def) {
            return false;
        }
        let mutable = self
            .lookup_binding(recv_def)
            .is_some_and(|binding| binding.mutable);
        if mutable && super::control::expr_assigns_binding(&start.expr, recv_def) {
            return false;
        }
        true
    }

    /// Whether the current error context is a local default or handler, rather than a
    /// function error channel or no sink. Used to preserve local handling on a proven call.
    pub(super) fn has_local_error_sink(&self) -> bool {
        matches!(self.body.error_sink, Some(ErrorSink::Local(_)))
    }

    /// Test the limited ordering relations representable here for already-checked arguments.
    /// A strict upper bound also suffices for the final non-strict comparison.
    /// Together with the caller's nonnegative start and length-bounded end, this proves both
    /// remaining inequalities; a separate nonnegative-end test would add no requirement.
    fn window_ordered(
        &self,
        start: &HirExpression,
        end: &HirExpression,
        start_range: &IntRange,
        end_range: &IntRange,
    ) -> bool {
        // Disjoint absolute intervals prove order without needing binding identity. Ignoring
        // strictness here is conservative: a strict ceiling/floor still implies this inequality.
        if let (Some(start_hi), Some(end_lo)) = (hi_const(start_range), lo_const(end_range))
            && start_hi <= end_lo
        {
            return true;
        }
        // Interval joins may have lost a shared symbolic value; matching path-plus-offset
        // shapes can still establish order without introducing a general relational domain.
        if let (Some((a, from)), Some((b, to))) = (binding_offset(start), binding_offset(end))
            && a == b
            && from <= to
        {
            return true;
        }
        // Equality/ordering of keys includes the source's mutation version, so an old
        // list length cannot justify a window ending at a freshly read, potentially changed length.
        self.exact_bound(end).is_some_and(|exact| {
            self.flow
                .range_flow
                .proves_at_most(start_range, &exact, false)
        })
    }

    /// Identify a literal, immutable path, or named pure-length read after wrapper peeling.
    /// Returns `None` for other shapes; it does not search general interval facts for equality.
    /// A named length read includes its current mutation version. An immutable binding key
    /// instead names the captured value, which need not equal a later read of a live length.
    fn exact_bound(&self, expr: &HirExpression) -> Option<BoundKey> {
        let expr = through_store(expr);
        if let Some(value) = super::integer_range::const_int_value(expr) {
            return Some(BoundKey::Const(value));
        }
        match &expr.kind {
            HirExpressionKind::Path(def) => self
                .lookup_binding(*def)
                .is_some_and(|binding| !binding.mutable)
                .then_some(BoundKey::Binding(*def)),
            HirExpressionKind::MethodCall(receiver, name, _, args, _)
                if self.is_pure_length_call(receiver, *name, args) =>
            {
                let source = self.length_source(through_store(receiver))?;
                Some(self.flow.range_flow.live_length(source))
            }
            _ => None,
        }
    }
}
