//! Queue/stack arithmetic (`+ - * /`), Hadamard (`⊙`/`⊘`), and capacity combination.
//!
//! `ops.rs` routes queue/stack `+ - * /` here before list/tensor lifting, and `glyphs.rs`
//! calls `check_queue_stack_hadamard` for `⊙`/`⊘`. Inputs are already-checked type IDs in
//! the checker's arena and a diagnostic span.
//!
//! Two operands must have the same collection kind and numeric primitive, width, and
//! overflow family; `*` and `/` between two containers are rejected in favor of `⊙`/`⊘`.
//! A scalar peer must match the element's numeric shape. The capacity helper keeps the sole
//! bound, a shared symbolic bound, or the smaller of two literal bounds; unequal non-literal
//! bounds are rejected.
//!
//! A successful result preserves the left element type and collection kind, with that
//! capacity (`None` means unbounded). Capacity is not a live-length proof. `None` from
//! the checkers means neither operand is a queue or stack; once either is recognized,
//! an unsupported pair emits a diagnostic and returns `Some(error_type)` rather than falling
//! through to scalar rules. Helpers may intern types/indices but neither rewrite HIR nor
//! perform I/O. List lifting lives in `list_lift.rs`.

use super::list_operator_spelling;
use crate::passes::typecheck::TypeChecker;
use crate::{Type, TypeId};
use radix_hir::HirBinOp;
use radix_lexer::Span;
use radix_types::{IndexExpr, IndexId};

/// Result of combining queue/stack bounds: conflict, unbounded, or a bound.
enum QueueStackCapacity {
    Conflict,
    Unbounded,
    Bounded(IndexId),
}

/// Container identity retained by positional arithmetic; queues and stacks never mix.
#[derive(Clone, Copy, PartialEq, Eq)]
enum QueueStackArithmeticKind {
    /// Queue carrier, bounded or unbounded.
    Queue,
    /// Stack carrier, bounded or unbounded.
    Stack,
}

impl QueueStackArithmeticKind {
    /// Stable container label used as a named diagnostic argument, not localized prose.
    fn spelling(self) -> &'static str {
        match self {
            Self::Queue => "queue",
            Self::Stack => "stack",
        }
    }
}

/// Queue/stack carrier facts needed before pairing or broadcasting operands.
#[derive(Clone, Copy)]
struct QueueStackArithmeticShape {
    /// Container kind to preserve in the result.
    kind: QueueStackArithmeticKind,
    /// Element type in the checker's shared type table, not necessarily numeric yet.
    element: TypeId,
    /// Maximum capacity in the shared index arena; `None` means unbounded.
    capacity: Option<IndexId>,
}

impl TypeChecker<'_> {
    /// Handle queue/stack `+ - * /` pairing or scalar broadcast.
    ///
    /// Callers must use an operator supported by `list_operator_spelling`. Two
    /// containers must have the same kind and numeric element shape; `*` and `/`
    /// between containers are rejected in favor of their product glyphs. A scalar
    /// peer must match the element's primitive, width, and overflow family. Paired
    /// capacities use the smaller known bound, while broadcast keeps the bound.
    ///
    /// `None` means neither operand is a queue or stack. `Some(error_type)` means
    /// this rule owns the pair but rejected it with a diagnostic; callers must not
    /// try scalar arithmetic after that result.
    pub(super) fn check_queue_stack_arithmetic_bin(
        &mut self,
        op: HirBinOp,
        lhs: TypeId,
        rhs: TypeId,
        span: Span,
    ) -> Option<TypeId> {
        let lhs_collection = self.queue_stack_arithmetic_shape(lhs);
        let rhs_collection = self.queue_stack_arithmetic_shape(rhs);
        match (lhs_collection, rhs_collection) {
            (Some(left), Some(right)) => Some(self.check_queue_stack_pair(op, left, right, span)),
            (Some(container), None) => {
                Some(self.check_queue_stack_scalar_broadcast(op, container, rhs, span))
            }
            (None, Some(container)) => {
                Some(self.check_queue_stack_scalar_broadcast(op, container, lhs, span))
            }
            (None, None) => None,
        }
    }

    fn check_queue_stack_pair(
        &mut self,
        op: HirBinOp,
        lhs: QueueStackArithmeticShape,
        rhs: QueueStackArithmeticShape,
        span: Span,
    ) -> TypeId {
        if lhs.kind != rhs.kind {
            return self.queue_stack_operator_law_error("queue/stack", op, span);
        }
        if let Some(issue) = queue_stack_pair_glyph_issue(op) {
            self.invalid_operand_types_with_args(
                issue,
                span,
                &[("collection", lhs.kind.spelling().to_owned())],
            );
            return self.error_type;
        }
        if !self.is_numeric_queue_stack_element(lhs.element)
            || !self.is_numeric_queue_stack_element(rhs.element)
            || !self.numeric_shapes_match(lhs.element, rhs.element)
        {
            return self.queue_stack_operator_law_error(lhs.kind.spelling(), op, span);
        }
        let capacity = match self.queue_stack_min_capacity(lhs.capacity, rhs.capacity) {
            QueueStackCapacity::Conflict => {
                return self.queue_stack_operator_law_error(lhs.kind.spelling(), op, span);
            }
            QueueStackCapacity::Unbounded => None,
            QueueStackCapacity::Bounded(capacity) => Some(capacity),
        };
        self.queue_stack_result(lhs.kind, lhs.element, capacity)
    }

    fn check_queue_stack_scalar_broadcast(
        &mut self,
        op: HirBinOp,
        container: QueueStackArithmeticShape,
        scalar: TypeId,
        span: Span,
    ) -> TypeId {
        if !self.is_numeric_queue_stack_element(container.element)
            || !self.is_numeric_scalar(scalar)
            || !self.numeric_shapes_match(container.element, scalar)
        {
            return self.queue_stack_operator_law_error(container.kind.spelling(), op, span);
        }
        self.queue_stack_result(container.kind, container.element, container.capacity)
    }

    fn queue_stack_operator_law_error(
        &mut self,
        collection: &str,
        op: HirBinOp,
        span: Span,
    ) -> TypeId {
        let operator = list_operator_spelling(op);
        self.invalid_operand_types_with_args(
            radix_diagnostics::DiagnosticId::NumericQueueStackOperatorLaw,
            span,
            &[
                ("collection", collection.to_owned()),
                ("operator", operator.to_owned()),
            ],
        );
        self.error_type
    }

    /// Check `⊙`/`⊘` for two queues or two stacks, without scalar broadcast.
    ///
    /// Call only with `Hadamard`/`HadamardDiv`; `op` supplies the diagnostic spelling.
    /// Discovery follows the alias/inference rules in this module. A result retains the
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
        span: Span,
    ) -> Option<TypeId> {
        let lhs = self.queue_stack_arithmetic_shape(lhs_ty);
        let rhs = self.queue_stack_arithmetic_shape(rhs_ty);
        if lhs.is_none() && rhs.is_none() {
            return None;
        }
        let (Some(left), Some(right)) = (lhs, rhs) else {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphOperandsUnsupported,
                span,
            );
            return Some(self.error_type);
        };
        if left.kind != right.kind {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphOperandsUnsupported,
                span,
            );
            return Some(self.error_type);
        }
        if !self.is_numeric_queue_stack_element(left.element)
            || !self.is_numeric_queue_stack_element(right.element)
        {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphOpNumericElementRequired,
                span,
            );
            return Some(self.error_type);
        }
        if !self.numeric_shapes_match(left.element, right.element) {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphElementTypeMismatch,
                span,
            );
            return Some(self.error_type);
        }
        // There is no symbolic-minimum index constructor on this path. Rejecting an
        // uncombinable pair avoids publishing a guessed result bound to later stores.
        let capacity = match self.queue_stack_min_capacity(left.capacity, right.capacity) {
            QueueStackCapacity::Conflict => {
                self.glyph_invalid_operand(
                    op,
                    radix_diagnostics::DiagnosticId::GlyphOperandsUnsupported,
                    span,
                );
                return Some(self.error_type);
            }
            QueueStackCapacity::Unbounded => None,
            QueueStackCapacity::Bounded(capacity) => Some(capacity),
        };
        Some(self.queue_stack_result(left.kind, left.element, capacity))
    }

    /// Extract queue/stack kind, element, and optional capacity through aliases.
    ///
    /// Resolves checker substitutions first. `None` means the outer type is neither
    /// kind; `capacity == None` in a returned shape means an unbounded container.
    fn queue_stack_arithmetic_shape(&mut self, ty: TypeId) -> Option<QueueStackArithmeticShape> {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(resolved).clone() {
            Type::Queue(element) => Some(QueueStackArithmeticShape {
                kind: QueueStackArithmeticKind::Queue,
                element,
                capacity: None,
            }),
            Type::BoundedQueue { element, capacity } => Some(QueueStackArithmeticShape {
                kind: QueueStackArithmeticKind::Queue,
                element,
                capacity: Some(capacity),
            }),
            Type::Stack(element) => Some(QueueStackArithmeticShape {
                kind: QueueStackArithmeticKind::Stack,
                element,
                capacity: None,
            }),
            Type::BoundedStack { element, capacity } => Some(QueueStackArithmeticShape {
                kind: QueueStackArithmeticKind::Stack,
                element,
                capacity: Some(capacity),
            }),
            Type::Alias(_, target) => self.queue_stack_arithmetic_shape(target),
            _ => None,
        }
    }

    /// Test for a numeric element without binding holes or resolving substitutions.
    fn is_numeric_queue_stack_element(&self, ty: TypeId) -> bool {
        self.numeric_shape(ty).is_some()
    }

    /// Derive the bound for positional pairing, interning a literal minimum if needed.
    /// Equal symbolic bounds are retained without requiring literal evaluation. These
    /// are type-level capacity ceilings, not current lengths: a shared result bound
    /// does not establish equal live lengths for the operands.
    fn queue_stack_min_capacity(
        &mut self,
        lhs: Option<IndexId>,
        rhs: Option<IndexId>,
    ) -> QueueStackCapacity {
        match (lhs, rhs) {
            (None, None) => QueueStackCapacity::Unbounded,
            (Some(capacity), None) | (None, Some(capacity)) => {
                QueueStackCapacity::Bounded(capacity)
            }
            (Some(lhs), Some(rhs)) if self.types.index_equals(lhs, rhs) => {
                QueueStackCapacity::Bounded(lhs)
            }
            (Some(lhs), Some(rhs)) => {
                let (IndexExpr::Literal(lhs), IndexExpr::Literal(rhs)) =
                    (self.types.get_index(lhs), self.types.get_index(rhs))
                else {
                    return QueueStackCapacity::Conflict;
                };
                QueueStackCapacity::Bounded(
                    self.types
                        .intern_index(IndexExpr::Literal((*lhs).min(*rhs))),
                )
            }
        }
    }

    /// Intern a queue/stack result with the supplied element and optional bound.
    ///
    /// `None` means unbounded; `Some` is a capacity index in this checker's arena, not a
    /// live length. Callers must validate element admission and choose the combined bound
    /// first: this constructor neither checks those facts nor emits diagnostics.
    fn queue_stack_result(
        &mut self,
        kind: QueueStackArithmeticKind,
        element: TypeId,
        capacity: Option<IndexId>,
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

fn queue_stack_pair_glyph_issue(op: HirBinOp) -> Option<radix_diagnostics::DiagnosticId> {
    match op {
        HirBinOp::Mul => Some(radix_diagnostics::DiagnosticId::QueueStackMultiplyRequiresGlyph),
        HirBinOp::Div => Some(radix_diagnostics::DiagnosticId::QueueStackDivideRequiresGlyph),
        _ => None,
    }
}
