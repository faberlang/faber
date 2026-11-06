//! Queue/stack Hadamard glyph checking and shared result-type construction.
//!
//! `ops.rs` owns ordinary queue/stack arithmetic, operand discovery, and capacity
//! combination; its `check_glyph_hadamard_fallback` calls this module for `⊙`/`⊘`.
//! Inputs are already-checked type IDs in the checker's arena and a diagnostic span.
//! Two operands must have the same collection kind and numeric primitive, width, and
//! overflow family. The capacity helper keeps the sole bound, a shared symbolic bound,
//! or the smaller of two literal bounds; unequal non-literal bounds are rejected.
//!
//! A successful result preserves the left element type and collection kind, with that
//! capacity (`None` means unbounded). Capacity is not a live-length proof. `None` from
//! the checker means neither operand is a queue or stack; once either is recognized,
//! an unsupported pair emits a glyph diagnostic and returns `Some(error_type)` rather
//! than falling through to scalar rules. Helpers may intern types/indices but neither
//! rewrite HIR nor perform I/O. Runtime pairing and target admission belong to later
//! HIR consumers or MIR lowering, not this type rule. List glyphs live in `lista_lift.rs`.

use super::{
    GLYPH_ELEMENT_TYPE_MISMATCH, GLYPH_OP_NUMERIC_ELEMENT_REQUIRED, GLYPH_OPERANDS_UNSUPPORTED,
    HirBinOp, QueueStackArithmeticKind, TypeChecker, TypeId,
};

/// `queue * queue` / `stack * stack` is not elementwise; the glyph says which
/// product is meant.
pub(super) const ISSUE_QUEUE_STACK_MULTIPLY_REQUIRES_GLYPH: &str =
    "queue_stack_multiply_requires_glyph";
/// `queue / queue` / `stack / stack` is not elementwise; the glyph names it.
pub(super) const ISSUE_QUEUE_STACK_DIVIDE_REQUIRES_GLYPH: &str =
    "queue_stack_divide_requires_glyph";

impl TypeChecker<'_> {
    /// Check `⊙`/`⊘` for two queues or two stacks, without scalar broadcast.
    ///
    /// Call only with `Hadamard`/`HadamardDiv`; `op` supplies the diagnostic spelling.
    /// Discovery follows the alias/inference rules in `ops.rs`. A result retains the
    /// collection kind and left element type after checking matching numeric primitive,
    /// width, and overflow family; this is shape agreement, not exact `TypeId` equality.
    /// Bounds use `queue_stack_min_capacity`: one bound wins over an unbounded peer,
    /// two literal bounds use their minimum, and equal symbolic bounds are retained.
    /// Different bounds that are not both literals cannot produce a result.
    ///
    /// `None` delegates only when neither operand is recognized. A single collection,
    /// mixed kinds, nonnumeric/mismatched elements, or uncombinable capacities append a
    /// glyph diagnostic at `span` and return `Some(error_type)`. No runtime length or
    /// element-value proof is established, and neither operand's HIR is modified.
    pub(super) fn check_queue_stack_hadamard(
        &mut self,
        op: HirBinOp,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let lhs = self.queue_stack_arithmetic_shape(lhs_ty);
        let rhs = self.queue_stack_arithmetic_shape(rhs_ty);
        if lhs.is_none() && rhs.is_none() {
            return None;
        }
        let (Some(left), Some(right)) = (lhs, rhs) else {
            self.glyph_invalid_operand(op, GLYPH_OPERANDS_UNSUPPORTED, span);
            return Some(self.error_type);
        };
        if left.kind != right.kind {
            self.glyph_invalid_operand(op, GLYPH_OPERANDS_UNSUPPORTED, span);
            return Some(self.error_type);
        }
        if !self.is_numeric_queue_stack_element(left.element)
            || !self.is_numeric_queue_stack_element(right.element)
        {
            self.glyph_invalid_operand(op, GLYPH_OP_NUMERIC_ELEMENT_REQUIRED, span);
            return Some(self.error_type);
        }
        if !self.numeric_shapes_match(left.element, right.element) {
            self.glyph_invalid_operand(op, GLYPH_ELEMENT_TYPE_MISMATCH, span);
            return Some(self.error_type);
        }
        // There is no symbolic-minimum index constructor on this path. Rejecting an
        // uncombinable pair avoids publishing a guessed result bound to later stores.
        let capacity = match self.queue_stack_min_capacity(left.capacity, right.capacity) {
            super::QueueStackCapacity::Conflict => {
                self.glyph_invalid_operand(op, GLYPH_OPERANDS_UNSUPPORTED, span);
                return Some(self.error_type);
            }
            super::QueueStackCapacity::Unbounded => None,
            super::QueueStackCapacity::Bounded(capacity) => Some(capacity),
        };
        Some(self.queue_stack_result(left.kind, left.element, capacity))
    }

    /// Intern a queue/stack result with the supplied element and optional bound.
    ///
    /// `None` means unbounded; `Some` is a capacity index in this checker's arena, not a
    /// live length. Callers must validate element admission and choose the combined bound
    /// first: this constructor neither checks those facts nor emits diagnostics.
    pub(super) fn queue_stack_result(
        &mut self,
        kind: QueueStackArithmeticKind,
        element: TypeId,
        capacity: Option<radix_types::IndexId>,
    ) -> TypeId {
        match (kind, capacity) {
            (QueueStackArithmeticKind::Queue, Some(capacity)) => {
                self.types.bounded_queue(element, capacity)
            }
            (QueueStackArithmeticKind::Queue, None) => self.types.queue(element),
            (QueueStackArithmeticKind::Stack, Some(capacity)) => {
                self.types.bounded_stack(element, capacity)
            }
            (QueueStackArithmeticKind::Stack, None) => self.types.stack(element),
        }
    }
}
