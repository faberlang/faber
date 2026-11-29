//! Operator admission, result typing, and assignment checking for resolved HIR.
//!
//! `expr.rs` delegates unary, binary, membership, and assignment expressions here;
//! `stmt.rs` delegates postfix updates. This module chooses operator-specific operand
//! expectations, scalar results, and product-glyph contracts. The child modules handle
//! list and tensor/register lifting, queue/stack glyphs, and aggregate comparisons.
//! General inference lives in `infer.rs`, place validation in `access.rs`, store policy
//! in `store.rs`, integer range arithmetic in `integer_range.rs`, and conversion routing
//! in `convert.rs`. Admitting an operator here does not establish backend support.
//!
//! Inputs are mutable HIR operands plus optional expected types from the enclosing
//! expression. All `TypeId`s and `IndexId`s must belong to the checker's type and index
//! arenas; HIR/definition IDs, symbols, resolver entries, and binding facts must belong
//! to the same analysis. Arena references must be valid and alias/substitution chains
//! acyclic. Most helpers resolve substitutions before dispatch, but the numeric shape
//! classifiers require callers to do so; outer resolution does not solve nested holes.
//!
//! Results are table-local types, not a proof of successful analysis. Checking can
//! annotate or rewrite operand HIR, bind inference variables, intern types/indices,
//! constrain shapes, and invalidate flow facts. Assignment also updates namespace-alias
//! and shifted-view facts and may record a store index in `shape_obligations.proven_indexes`;
//! enum ordering records discriminants in `tensor_edge_policies.ordo_order`.
//! Membership rewrites its operator to distinguish range from collection containment.
//! The expression dispatcher records the enclosing node's type. `finalize.rs` later
//! normalizes visited HIR type slots and diagnoses inference that remains unresolved;
//! later semantic passes establish the other facts required by analyzed-HIR consumers.
//!
//! Invalid source accumulates structured diagnostics without aborting traversal or
//! rolling back mutations. Some paths return `error_type`; others retain a boolean or
//! destination type to limit cascades. Callers must inspect diagnostics rather than
//! treating a non-error type as acceptance. Unsupported glyph shapes are rejected, not
//! treated as scalar arithmetic. Binary dispatch assumes membership has been intercepted
//! by `check_membership` and panics if that internal ordering is violated. These routines
//! perform no filesystem I/O, launch no processes, and execute no program.

use super::store::StoreSite;
#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;

/// Whole-value aggregate equality, lifted register comparisons, and mask admission.
mod aggregate_compare;
/// List lifting and contextual element adoption for freshly computed aggregate results.
mod list_lift;
/// Queue/stack Hadamard admission and the shared result-container constructor.
mod queue_stack_lift;
/// Tensor/register lifting, shape-preserving scalar broadcasts, and mask selects.
mod tensor_lift;

/// Comparison issue for a non-`instans` peer when instant comparison has been selected.
const INSTANS_ORDERING_OPERANDS_REQUIRED: &str = "instans_ordering_operands_required";
/// Comparison issue for unequal types that cannot use numeric value equality.
const NUMERIC_VALUE_EQUALITY_OPERANDS_REQUIRED: &str = "numeric_value_equality_operands_required";
/// Conversion-assignment issue for an enum route that its HIR node cannot retain.
const ISSUE_CONVERSION_ASSIGN_ROUTE_UNSUPPORTED: &str = "conversio_assign_route_unsupported";
/// Conversion-assignment issue when the destination probe finds a monomorphic hole.
const ISSUE_CONVERSION_ASSIGN_INFERENCE_HOLE_DESTINATION: &str =
    "conversio_assign_inference_hole_destination";

/// Result of combining queue/stack bounds: conflict, unbounded, or a bound.
enum QueueStackCapacity {
    Conflict,
    Unbounded,
    Bounded(radix_types::IndexId),
}

impl TypeChecker<'_> {
    /// Test the checker error sentinel after following substitutions and aliases.
    fn is_error(&self, ty: TypeId) -> bool {
        self.resolve_inferred_type(ty) == self.error_type
    }

    /// Validate a comparison-style numeric pair and return its broad primitive category.
    ///
    /// Both IDs must belong to this checker. Unresolved monomorphic operands are
    /// constrained to `numerus`. Compatible numeric families return `fractus` if
    /// one operand is floating-point, otherwise `numerus`; explicit widths and
    /// decimal scales are not preserved in this result. This is an admission
    /// helper, not a lossless representation-selection algorithm for lowering.
    /// Scalar arithmetic uses `numeric_arithmetic_bin` instead. In particular, a
    /// hole beside a sized numeric peer still defaults to `numerus`, not that peer.
    /// `span` anchors admission diagnostics for the pair; no operand HIR is supplied.
    ///
    /// # Errors
    ///
    /// Existing error types propagate silently. Non-numeric operands, mixed overflow
    /// families, or unequal policy-float widths append an invalid-operand diagnostic
    /// and return `error_type`. Binding inference can also append diagnostics.
    pub fn numeric_bin(&mut self, lhs: TypeId, rhs: TypeId, span: radix_lexer::Span) -> TypeId {
        let lhs_resolved = self.resolve_inferred_type(lhs);
        let rhs_resolved = self.resolve_inferred_type(rhs);
        if lhs_resolved == self.error_type || rhs_resolved == self.error_type {
            return self.error_type;
        }
        if self.is_infer(lhs_resolved) || self.is_infer(rhs_resolved) {
            let number = self.number_type();
            if self.is_infer(lhs_resolved) {
                self.unify_assign_issue(lhs, number, span, NUMERIC_OPERANDS_REQUIRED);
            }
            if self.is_infer(rhs_resolved) {
                self.unify_assign_issue(rhs, number, span, NUMERIC_OPERANDS_REQUIRED);
            }
        }
        if !self.is_numeric(lhs) || !self.is_numeric(rhs) {
            self.invalid_operand_types(NUMERIC_OPERANDS_REQUIRED, span);
            return self.error_type;
        }

        let lhs_shape = self.numeric_shape(self.resolve_inferred_type(lhs));
        let rhs_shape = self.numeric_shape(self.resolve_inferred_type(rhs));
        if lhs_shape.zip(rhs_shape).is_some_and(|(lhs, rhs)| {
            lhs.family != rhs.family || (either_policy(lhs, rhs) && lhs.width != rhs.width)
        }) {
            let issue = family_mismatch_issue(lhs_shape, rhs_shape);
            self.invalid_operand_types(issue, span);
            return self.error_type;
        }

        if self.is_float(lhs) || self.is_float(rhs) {
            self.float_type()
        } else {
            self.number_type()
        }
    }

    /// Choose the scalar result of already-checked `+ - * / %` operands.
    ///
    /// Trapping-float origin agreement is checked before range arithmetic so a bare
    /// intermediate value cannot bypass its originating cell's family restriction.
    /// A float-origin join or integer range result takes precedence over the
    /// numeric-family fallback. `expected` is contextual guidance, not an assignment
    /// check; failures append diagnostics and normally yield `error_type`.
    fn scalar_arithmetic(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        expected: Option<TypeId>,
    ) -> TypeId {
        if !self.trapping_float_operands_agree(lhs, rhs, lhs.span) {
            return self.error_type;
        }
        if let Some(result) = self.trapping_float_join(lhs, rhs) {
            return result;
        }
        if let Some(result) = self.dimension_peer_type(lhs, rhs, lhs_ty, rhs_ty) {
            return result;
        }
        if let Some(result) =
            self.arithmetic_range_type(op, lhs, rhs, lhs_ty, rhs_ty, expected, lhs.span)
        {
            return result;
        }
        self.numeric_arithmetic_bin(lhs_ty, rhs_ty, lhs.span)
    }

    /// Whether `expr` reads a widthless dimension: an `apud` coordinate binder (`at [j]`)
    /// or a `size N` parameter used as a value.
    pub(super) fn is_dimension_read(&self, expr: &HirExpression) -> bool {
        let HirExpressionKind::Path(def_id) = expr.kind else {
            return false;
        };
        self.dimension_binders.contains(&def_id) || self.current_size_param_defs.contains(&def_id)
    }

    /// Whether `expr` is integer arithmetic over dimension reads and constants only, with at
    /// least one dimension read (`j - 1`, `N * 2 + j`).
    pub(super) fn is_dimension_expr(&self, expr: &HirExpression) -> bool {
        self.dimension_expr_parts(expr) == Some(true)
    }

    /// `Some(has_dimension)` when `expr` is built only from dimension reads, integer
    /// constants and integer arithmetic; `None` once any other leaf appears.
    fn dimension_expr_parts(&self, expr: &HirExpression) -> Option<bool> {
        if self.is_dimension_read(expr) {
            return Some(true);
        }
        if integer_range::is_const_int(expr) {
            return Some(false);
        }
        match &expr.kind {
            HirExpressionKind::Binary(
                HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod,
                lhs,
                rhs,
            ) => Some(self.dimension_expr_parts(lhs)? | self.dimension_expr_parts(rhs)?),
            HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => {
                self.dimension_expr_parts(inner)
            }
            _ => None,
        }
    }

    /// The typed integer peer a dimension expression adopts in arithmetic, when one applies.
    ///
    /// WHY (#2546, #2564): `j` and `N` (and arithmetic over them and constants) carry an
    /// exact interval `0 ‥ E`, not a source width. Beside a `signed I` / `unsigned U` value
    /// (host or kernel), a concrete fixed-width integer on host, or `u32`/`u64` in a kernel,
    /// the expression is exact integer math: `I`/`U` keeps its parameter (specialized to the
    /// 64-bit envelope), `u64` keeps `u64`, and narrower fixed-width peers compute in the
    /// 64-bit signed envelope (`int`) so intermediate arithmetic like `j - h` never traps
    /// before the destination store narrows and checks it (Ruling 51).
    fn dimension_peer_type(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> Option<TypeId> {
        let (peer, peer_ty) = if self.is_dimension_expr(lhs) && !self.is_dimension_expr(rhs) {
            (rhs, rhs_ty)
        } else if self.is_dimension_expr(rhs) && !self.is_dimension_expr(lhs) {
            (lhs, lhs_ty)
        } else {
            return None;
        };
        // An untyped constant beside a dimension expression (`j + 1`) is not a typed
        // peer; it stays on the ordinary range/carrier rules.
        if integer_range::is_const_int(peer) {
            return None;
        }
        let peer_ty = self.resolve_inferred_type(peer_ty);
        let shape = self.integer_shape(peer_ty)?;
        match (shape.family, shape.width) {
            (IntFamily::IntegerParam(..), _) => Some(self.types.peel_access_marker(peer_ty).1),
            (IntFamily::Plain, Some(NumericWidth::U64)) => {
                Some(self.types.peel_access_marker(peer_ty).1)
            }
            (IntFamily::Plain, Some(NumericWidth::U32)) => Some(self.number_type()),
            (IntFamily::Plain, Some(width))
                if width.int_bit_width().is_some() && !self.current_device_function =>
            {
                Some(self.number_type())
            }
            _ => None,
        }
    }

    /// Select a numeric arithmetic result when no expression-range rule applies.
    ///
    /// Resolve both table-local operands, bind one monomorphic hole to its numeric
    /// peer, or default two such holes to `numerus`. Host and device arithmetic
    /// forbid implicit integer/decimal/float crossings and permit lossless width
    /// widening for plain peers. A device body additionally refuses implicit
    /// widening into `f64` and the `u64`/signed pair that host typing refuses
    /// through the range path, which device typing skips. Otherwise primitive,
    /// width, and overflow family must agree; result selection preserves an
    /// explicit representation or returns the value type underlying a
    /// ranged/trapping cell.
    ///
    /// May bind inference and intern types; operand HIR is neither checked nor converted.
    ///
    /// # Errors
    ///
    /// Propagates existing error types; appends an operand or family diagnostic at
    /// `span` and returns `error_type` on incompatibility. Inference-binding failures
    /// use the assignment unifier's diagnostic and recovery behavior.
    pub(super) fn numeric_arithmetic_bin(
        &mut self,
        lhs: TypeId,
        rhs: TypeId,
        span: radix_lexer::Span,
    ) -> TypeId {
        let lhs_resolved = self.resolve_inferred_type(lhs);
        let rhs_resolved = self.resolve_inferred_type(rhs);
        if lhs_resolved == self.error_type || rhs_resolved == self.error_type {
            return self.error_type;
        }

        if self.is_infer(lhs_resolved) && self.is_infer(rhs_resolved) {
            let number = self.number_type();
            self.unify_assign_issue(lhs, number, span, NUMERIC_ARITHMETIC_OPERANDS_IDENTICAL);
            self.unify_assign_issue(rhs, number, span, NUMERIC_ARITHMETIC_OPERANDS_IDENTICAL);
            return number;
        }
        if self.is_infer(lhs_resolved) {
            if self.numeric_shape(rhs_resolved).is_some() {
                return self.unify_assign_issue(
                    lhs,
                    rhs_resolved,
                    span,
                    NUMERIC_ARITHMETIC_OPERANDS_IDENTICAL,
                );
            }
            self.invalid_operand_types(NUMERIC_ARITHMETIC_OPERANDS_IDENTICAL, span);
            return self.error_type;
        }
        if self.is_infer(rhs_resolved) {
            if self.numeric_shape(lhs_resolved).is_some() {
                return self.unify_assign_issue(
                    rhs,
                    lhs_resolved,
                    span,
                    NUMERIC_ARITHMETIC_OPERANDS_IDENTICAL,
                );
            }
            self.invalid_operand_types(NUMERIC_ARITHMETIC_OPERANDS_IDENTICAL, span);
            return self.error_type;
        }

        let Some(lhs_shape) = self.numeric_shape(lhs_resolved) else {
            self.invalid_operand_types(NUMERIC_OPERANDS_REQUIRED, span);
            return self.error_type;
        };
        let Some(rhs_shape) = self.numeric_shape(rhs_resolved) else {
            self.invalid_operand_types(NUMERIC_OPERANDS_REQUIRED, span);
            return self.error_type;
        };

        // A shared storage primitive does not authorize mixing integer, decimal,
        // and float values. A device body also refuses implicit widening into
        // `f64`: a kernel computes floats at their written width, so `f64` input
        // must be a written conversion, and keeps the `u64`/signed refusal that
        // host typing reaches through the range path.
        if lhs_shape.prim != rhs_shape.prim || lhs_shape.is_decimal() != rhs_shape.is_decimal() {
            let issue = if self.current_device_function && float_f64_shape(lhs_shape, rhs_shape) {
                KERNEL_FLOAT_WIDENING_REQUIRES_CONVERSION
            } else {
                integer_range::NUMERIC_FAMILY_CROSSING_REQUIRES_CONVERSION
            };
            self.invalid_operand_types(issue, span);
            return self.error_type;
        }
        if self.current_device_function
            && lhs_shape.family == IntFamily::Plain
            && rhs_shape.family == IntFamily::Plain
            && let (Some(lw), Some(rw)) = (lhs_shape.width, rhs_shape.width)
            && u64_signed_width_pair(lw, rw)
        {
            self.invalid_operand_types(
                integer_range::U64_SIGNED_ARITHMETIC_REQUIRES_CONVERSION,
                span,
            );
            return self.error_type;
        }
        if lhs_shape.family == IntFamily::Plain
            && rhs_shape.family == IntFamily::Plain
            && let (Some(lw), Some(rw)) = (lhs_shape.width, rhs_shape.width)
            && lw != rw
        {
            // Plain numeric peers may widen when the width lattice preserves their values.
            let widening = if NumericWidth::is_widening_assignable(lw, rw) {
                Some((rhs_resolved, rhs_shape))
            } else if NumericWidth::is_widening_assignable(rw, lw) {
                Some((lhs_resolved, lhs_shape))
            } else {
                None
            };
            if let Some((joined_ty, joined_shape)) = widening {
                if self.current_device_function {
                    // A kernel rounds floats at their written width, so joining
                    // a narrower float into `f64` must be a written conversion.
                    if lhs_shape.prim == Primitive::Fractus
                        && rhs_shape.prim == Primitive::Fractus
                        && joined_shape.width == Some(NumericWidth::F64)
                    {
                        self.invalid_operand_types(KERNEL_FLOAT_WIDENING_REQUIRES_CONVERSION, span);
                        return self.error_type;
                    }
                    // An unbounded join stays on the identical-width refusal:
                    // a kernel never silently computes in `inf`.
                    if joined_shape.width != Some(NumericWidth::Inf) {
                        return joined_ty;
                    }
                } else {
                    return joined_ty;
                }
            }
        }
        if lhs_shape.prim != rhs_shape.prim || lhs_shape.width != rhs_shape.width {
            // Prefer the policy-cell diagnostic when a width mismatch involves a float cell;
            // callers must not mistake that case for ordinary plain-float widening.
            let issue = if lhs_shape.prim == rhs_shape.prim && either_policy(lhs_shape, rhs_shape) {
                POLICY_FLOAT_FAMILY_MISMATCH
            } else {
                NUMERIC_ARITHMETIC_OPERANDS_IDENTICAL
            };
            self.invalid_operand_types(issue, span);
            return self.error_type;
        }
        if lhs_shape.family != rhs_shape.family {
            let issue = family_mismatch_issue(Some(lhs_shape), Some(rhs_shape));
            self.invalid_operand_types(issue, span);
            return self.error_type;
        }

        self.preferred_numeric_result_ty(lhs_resolved, rhs_resolved, lhs_shape)
    }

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
    fn check_queue_stack_arithmetic_bin(
        &mut self,
        op: HirBinOp,
        lhs: TypeId,
        rhs: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let lhs_collection = self.queue_stack_arithmetic_shape(lhs);
        let rhs_collection = self.queue_stack_arithmetic_shape(rhs);
        if lhs_collection.is_none() && rhs_collection.is_none() {
            return None;
        }

        let operator = list_operator_spelling(op);
        let law_error = |checker: &mut Self, collection: &str| {
            checker.invalid_operand_types_with_args(
                NUMERIC_QUEUE_STACK_OPERATOR_LAW,
                span,
                &[
                    ("collection", collection.to_owned()),
                    ("operator", operator.to_owned()),
                ],
            );
            checker.error_type
        };

        let (kind, element, capacity) = match (lhs_collection, rhs_collection) {
            (Some(lhs), Some(rhs)) => {
                if lhs.kind != rhs.kind {
                    return Some(law_error(self, "queue/stack"));
                }
                let glyph_issue = match op {
                    HirBinOp::Mul => {
                        Some(queue_stack_lift::ISSUE_QUEUE_STACK_MULTIPLY_REQUIRES_GLYPH)
                    }
                    HirBinOp::Div => {
                        Some(queue_stack_lift::ISSUE_QUEUE_STACK_DIVIDE_REQUIRES_GLYPH)
                    }
                    _ => None,
                };
                if let Some(issue) = glyph_issue {
                    self.invalid_operand_types_with_args(
                        issue,
                        span,
                        &[("collection", lhs.kind.spelling().to_owned())],
                    );
                    return Some(self.error_type);
                }
                if !self.is_numeric_queue_stack_element(lhs.element)
                    || !self.is_numeric_queue_stack_element(rhs.element)
                {
                    return Some(law_error(self, lhs.kind.spelling()));
                }
                if !self.numeric_shapes_match(lhs.element, rhs.element) {
                    return Some(law_error(self, lhs.kind.spelling()));
                }
                let capacity = match self.queue_stack_min_capacity(lhs.capacity, rhs.capacity) {
                    QueueStackCapacity::Conflict => {
                        return Some(law_error(self, lhs.kind.spelling()));
                    }
                    QueueStackCapacity::Unbounded => None,
                    QueueStackCapacity::Bounded(capacity) => Some(capacity),
                };
                (lhs.kind, lhs.element, capacity)
            }
            (Some(lhs), None) => {
                if !self.is_numeric_queue_stack_element(lhs.element) || !self.is_numeric_scalar(rhs)
                {
                    return Some(law_error(self, lhs.kind.spelling()));
                }
                if !self.numeric_shapes_match(lhs.element, rhs) {
                    return Some(law_error(self, lhs.kind.spelling()));
                }
                (lhs.kind, lhs.element, lhs.capacity)
            }
            (None, Some(rhs)) => {
                if !self.is_numeric_queue_stack_element(rhs.element) || !self.is_numeric_scalar(lhs)
                {
                    return Some(law_error(self, rhs.kind.spelling()));
                }
                if !self.numeric_shapes_match(lhs, rhs.element) {
                    return Some(law_error(self, rhs.kind.spelling()));
                }
                (rhs.kind, rhs.element, rhs.capacity)
            }
            (None, None) => return None,
        };

        Some(self.queue_stack_result(kind, element, capacity))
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
        lhs: Option<radix_types::IndexId>,
        rhs: Option<radix_types::IndexId>,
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
                let (radix_types::IndexExpr::Literal(lhs), radix_types::IndexExpr::Literal(rhs)) =
                    (self.types.get_index(lhs), self.types.get_index(rhs))
                else {
                    return QueueStackCapacity::Conflict;
                };
                QueueStackCapacity::Bounded(
                    self.types
                        .intern_index(radix_types::IndexExpr::Literal((*lhs).min(*rhs))),
                )
            }
        }
    }

    /// Recognize a resolved numeric scalar without inferring an unknown operand.
    fn is_numeric_scalar(&mut self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        !self.is_infer(resolved) && self.numeric_shape(resolved).is_some()
    }

    /// Compare primitive, width, and overflow policy, ignoring alias identity and ranges.
    ///
    /// Callers must resolve substitutions first; unrecognized numeric shapes return
    /// `false` rather than binding inference variables.
    fn numeric_shapes_match(&self, lhs: TypeId, rhs: TypeId) -> bool {
        let Some(lhs) = self.numeric_shape(lhs) else {
            return false;
        };
        let Some(rhs) = self.numeric_shape(rhs) else {
            return false;
        };
        lhs.prim == rhs.prim && lhs.width == rhs.width && lhs.family == rhs.family
    }

    /// Classify scalar representation and overflow family without inferring a type.
    ///
    /// Accepts table-local types, peels aliases and one access-marker layer, and treats
    /// bare `numerus`/`fractus` as `i64`/`f64`. Ranged integers contribute their width and
    /// policy, not their interval. Decimal widths retain the `Number` primitive.
    /// `None` means no recognized numeric carrier, including an unresolved inference
    /// variable. Callers must resolve substitutions before asking for its shape.
    pub(super) fn numeric_shape(&self, ty: TypeId) -> Option<NumericShape> {
        let (_, ty) = self.types.peel_access_marker(ty);
        match self.types.get(ty) {
            Type::Primitive(Primitive::Numerus) => Some(NumericShape {
                prim: Primitive::Numerus,
                width: Some(NumericWidth::I64),
                family: IntFamily::Plain,
            }),
            Type::Primitive(Primitive::Fractus) => Some(NumericShape {
                prim: Primitive::Fractus,
                width: Some(NumericWidth::F64),
                family: IntFamily::Plain,
            }),
            Type::SizedNumeric(prim @ (Primitive::Numerus | Primitive::Fractus), width) => {
                Some(NumericShape {
                    prim: *prim,
                    width: Some(*width),
                    family: IntFamily::Plain,
                })
            }
            Type::ModularWord(width) => Some(NumericShape {
                prim: Primitive::Numerus,
                width: Some(*width),
                family: IntFamily::Modular,
            }),
            Type::SaturatingWord(width) => Some(NumericShape {
                prim: Primitive::Numerus,
                width: Some(*width),
                family: IntFamily::Saturating,
            }),
            // A ranged cell is a value of its width in its policy's family:
            // reads compute as the width, and only a store applies the range.
            Type::RangedInt { policy, width, .. }
            | Type::WitnessRangedInt { policy, width, .. } => Some(NumericShape {
                prim: Primitive::Numerus,
                width: Some(*width),
                family: match policy {
                    radix_types::IntPolicy::Trapping => IntFamily::Plain,
                    radix_types::IntPolicy::Wrapping => IntFamily::Modular,
                    radix_types::IntPolicy::Saturating => IntFamily::Saturating,
                },
            }),
            Type::PolicyFloat(policy, width) | Type::RangedFloat { policy, width, .. } => {
                Some(NumericShape {
                    prim: Primitive::Fractus,
                    width: Some(*width),
                    family: IntFamily::Policy(*policy),
                })
            }
            Type::Param(sym) if self.is_float_param_symbol(*sym) => Some(NumericShape {
                prim: Primitive::Fractus,
                width: None,
                family: IntFamily::FloatParam(*sym),
            }),
            Type::Param(sym) => match self.numeric_param_family(*sym)? {
                radix_syntax::NumericParamKind::Signed => Some(NumericShape {
                    prim: Primitive::Numerus,
                    width: None,
                    family: IntFamily::IntegerParam(*sym, true),
                }),
                radix_syntax::NumericParamKind::Unsigned => Some(NumericShape {
                    prim: Primitive::Numerus,
                    width: None,
                    family: IntFamily::IntegerParam(*sym, false),
                }),
                // Raw bits, words, and pages are not numbers; `bits B` / `word W` / `page P` have no numeric shape.
                radix_syntax::NumericParamKind::Float
                | radix_syntax::NumericParamKind::Bits
                | radix_syntax::NumericParamKind::Word
                | radix_syntax::NumericParamKind::Page => None,
            },
            Type::Alias(_, target) => self.numeric_shape(*target),
            _ => None,
        }
    }

    /// Select a value representation after callers establish numeric compatibility.
    ///
    /// Prefer a directly represented trapping float's bare width, then an explicit
    /// sized/policy operand (left before right), then a ranged integer's base type.
    /// Otherwise use the primitive default described by `shape`. This does not
    /// validate the operands or reapply a destination cell's range.
    fn preferred_numeric_result_ty(
        &mut self,
        lhs: TypeId,
        rhs: TypeId,
        shape: NumericShape,
    ) -> TypeId {
        // Arithmetic yields a value, not a destination slot: keep the bare float width.
        // `trapping_float_origin` tracks its cell provenance for later store checks.
        if let Some(
            Type::PolicyFloat(radix_types::FloatPolicy::Trapping, width)
            | Type::RangedFloat {
                policy: radix_types::FloatPolicy::Trapping,
                width,
                ..
            },
        ) = [lhs, rhs]
            .into_iter()
            .map(|ty| self.types.get(ty).clone())
            .find(|ty| {
                matches!(
                    ty,
                    Type::PolicyFloat(radix_types::FloatPolicy::Trapping, _)
                        | Type::RangedFloat {
                            policy: radix_types::FloatPolicy::Trapping,
                            ..
                        }
                )
            })
        {
            return self.bare_float_type(width);
        }
        if self.types.ranged_float_parts(lhs).is_some() {
            return self.types.ranged_float_base(lhs);
        }
        if self.types.ranged_float_parts(rhs).is_some() {
            return self.types.ranged_float_base(rhs);
        }
        if matches!(
            self.types.get(lhs),
            Type::SizedNumeric(_, _)
                | Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::PolicyFloat(_, _)
        ) {
            return lhs;
        }
        if matches!(
            self.types.get(rhs),
            Type::SizedNumeric(_, _)
                | Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::PolicyFloat(_, _)
        ) {
            return rhs;
        }
        // A ranged cell computes as the plain form it refines.
        if self.types.ranged_int_parts(lhs).is_some()
            || self.types.witness_ranged_parts(lhs).is_some()
        {
            return self.types.ranged_int_base(lhs);
        }
        if self.types.ranged_int_parts(rhs).is_some()
            || self.types.witness_ranged_parts(rhs).is_some()
        {
            return self.types.ranged_int_base(rhs);
        }
        if matches!(
            shape.family,
            IntFamily::FloatParam(_) | IntFamily::IntegerParam(..)
        ) {
            return self.types.peel_access_marker(lhs).1;
        }
        match shape.prim {
            Primitive::Numerus => self.number_type(),
            Primitive::Fractus => self.float_type(),
            _ => self.error_type,
        }
    }

    /// Constrain scalar logical operands to `bivalens` and always return that type.
    ///
    /// Existing error operands suppress secondary diagnostics. Other non-boolean
    /// operands are diagnosed, but the boolean result is retained for recovery.
    fn bool_bin(&mut self, lhs: TypeId, rhs: TypeId, span: radix_lexer::Span) -> TypeId {
        let lhs_resolved = self.resolve_inferred_type(lhs);
        let rhs_resolved = self.resolve_inferred_type(rhs);
        if lhs_resolved == self.error_type || rhs_resolved == self.error_type {
            return self.bool_type();
        }

        let bivalens = self.bool_type();
        if self.is_infer(lhs_resolved) {
            self.unify_assign_issue(lhs, bivalens, span, BOOLEAN_OPERANDS_REQUIRED);
        }
        if self.is_infer(rhs_resolved) {
            self.unify_assign_issue(rhs, bivalens, span, BOOLEAN_OPERANDS_REQUIRED);
        }
        if !self.is_bool(lhs) || !self.is_bool(rhs) {
            self.invalid_operand_types(BOOLEAN_OPERANDS_REQUIRED, span);
        }
        self.bool_type()
    }

    /// Validate scalar numeric ordering and select its broad comparison category.
    ///
    /// Delegates family admission to `numeric_bin`. If that succeeds with an integer
    /// result and either original operand is decimal, return `d64` instead. A float
    /// peer keeps the `fractus` result. This helper neither rewrites operands nor
    /// establishes a lossless runtime conversion; callers discard the returned type
    /// and retain its diagnostics. Existing errors propagate as `error_type`.
    fn numeric_ordering_bin(
        &mut self,
        lhs: TypeId,
        rhs: TypeId,
        span: radix_lexer::Span,
    ) -> TypeId {
        let lhs_resolved = self.resolve_inferred_type(lhs);
        let rhs_resolved = self.resolve_inferred_type(rhs);
        let lhs_shape = self.numeric_shape(lhs_resolved);
        let rhs_shape = self.numeric_shape(rhs_resolved);
        let decimal_lhs = lhs_shape.is_some_and(NumericShape::is_decimal);
        let decimal_rhs = rhs_shape.is_some_and(NumericShape::is_decimal);

        // Ordering is not a store: numeric category crossings use comparison admission,
        // while incompatible overflow policies still fail in the shared helper.
        let joined = self.numeric_bin(lhs, rhs, span);
        if joined == self.error_type || joined == self.float_type() {
            return joined;
        }
        if decimal_lhs || decimal_rhs {
            return self
                .types
                .sized_numeric(Primitive::Numerus, NumericWidth::D64);
        }
        joined
    }

    /// Admit two `instans` operands without requiring identical precision markers.
    ///
    /// Monomorphic holes are constrained to bare `instans`. Existing errors propagate;
    /// other types are diagnosed and return `error_type`. On success the pre-binding,
    /// resolved right-hand type is returned, not a precision join. Current callers
    /// ignore that value and produce a boolean comparison result.
    fn instans_join(&mut self, lhs: TypeId, rhs: TypeId, span: radix_lexer::Span) -> TypeId {
        let lhs_resolved = self.resolve_inferred_type(lhs);
        let rhs_resolved = self.resolve_inferred_type(rhs);
        if lhs_resolved == self.error_type || rhs_resolved == self.error_type {
            return self.error_type;
        }
        if self.is_infer(lhs_resolved) || self.is_infer(rhs_resolved) {
            let bare = self.types.primitive(Primitive::Instans);
            if self.is_infer(lhs_resolved) {
                self.unify_assign_issue(lhs, bare, span, INSTANS_ORDERING_OPERANDS_REQUIRED);
            }
            if self.is_infer(rhs_resolved) {
                self.unify_assign_issue(rhs, bare, span, INSTANS_ORDERING_OPERANDS_REQUIRED);
            }
        }
        if !self.is_instans(lhs) || !self.is_instans(rhs) {
            self.invalid_operand_types(INSTANS_ORDERING_OPERANDS_REQUIRED, span);
            return self.error_type;
        }
        rhs_resolved
    }

    /// Recognize host comparisons of a modular/saturating integer value with a
    /// plain integer or integer constant, bypassing the same-family numeric join.
    ///
    /// The word side must not itself be an untyped constant. This predicate only
    /// classifies already-checked operands; it does not convert or store values.
    /// Device functions never take this exemption.
    fn word_value_comparison(
        &self,
        lhs: &HirExpression,
        lhs_ty: TypeId,
        rhs: &HirExpression,
        rhs_ty: TypeId,
    ) -> bool {
        if self.current_device_function {
            return false;
        }
        let word_or_plain = |expr: &HirExpression, ty: TypeId| {
            let shape = self.numeric_shape(self.resolve_inferred_type(ty))?;
            if shape.prim != Primitive::Numerus || shape.is_decimal() {
                return None;
            }
            Some((shape.family, super::integer_range::is_const_int(expr)))
        };
        let (Some((lf, lc)), Some((rf, rc))) =
            (word_or_plain(lhs, lhs_ty), word_or_plain(rhs, rhs_ty))
        else {
            return false;
        };
        let is_word = |f: IntFamily| f != IntFamily::Plain;
        let other_ok = |f: IntFamily, c: bool| f == IntFamily::Plain || c;
        (is_word(lf) && !lc && other_ok(rf, rc)) || (is_word(rf) && !rc && other_ok(lf, lc))
    }

    /// Recognize a policy-float operand beside a written numeric literal on the host.
    ///
    /// Value comparisons store nothing, so the literal may be compared without
    /// requiring a typed peer from the same policy family. This does not admit two
    /// arbitrary typed float families, and device functions never take this exemption.
    fn policy_float_constant_comparison(
        &self,
        lhs: &HirExpression,
        lhs_ty: TypeId,
        rhs: &HirExpression,
        rhs_ty: TypeId,
    ) -> bool {
        if self.current_device_function {
            return false;
        }
        let is_cell = |ty: TypeId| {
            self.numeric_shape(self.resolve_inferred_type(ty))
                .is_some_and(|shape| matches!(shape.family, IntFamily::Policy(_)))
        };
        (is_cell(lhs_ty) && is_numeric_literal(rhs)) || (is_cell(rhs_ty) && is_numeric_literal(lhs))
    }

    /// Validate the scalar value-equality type pair used by `≅`/`≇` and `≈`/`≉`.
    ///
    /// Existing errors and structurally equal types return without further checks;
    /// that equal-type case also admits non-numeric pairs. Callers checking fuzzy
    /// operators must separately reject non-numeric operands before using this helper.
    /// Unequal types must both be numeric and pass `numeric_bin`'s overflow-family
    /// checks. Width differences and integer/decimal/float crossings alone are not
    /// rejected here.
    ///
    /// `lhs` and `rhs` must belong to this checker; `span` anchors pair diagnostics.
    /// Returns no joined type and does not convert operands or specify a runtime
    /// tolerance: comparison execution belongs to lowering and its consumer.
    ///
    /// # Errors
    ///
    /// Appends operand/family diagnostics on rejection; unequal unresolved operands
    /// are not inferred from their peer. A return without a new diagnostic says only
    /// that this type-level gate passed, not that a particular glyph supports the pair.
    pub fn numeric_value_equality_types(
        &mut self,
        lhs: TypeId,
        rhs: TypeId,
        span: radix_lexer::Span,
    ) {
        let lhs_resolved = self.resolve_inferred_type(lhs);
        let rhs_resolved = self.resolve_inferred_type(rhs);
        if lhs_resolved == self.error_type || rhs_resolved == self.error_type {
            return;
        }

        if self.types.equals(lhs_resolved, rhs_resolved) {
            return;
        }
        if !self.is_numeric(lhs) || !self.is_numeric(rhs) {
            self.invalid_operand_types(NUMERIC_VALUE_EQUALITY_OPERANDS_REQUIRED, span);
            return;
        }
        // Unequal numeric types use comparison admission rather than exact-type binding.
        self.numeric_bin(lhs, rhs, span);
    }

    /// Require structural type equality, not widening assignability, for an exact pair.
    ///
    /// Both IDs must belong to this checker. A monomorphic inference variable on
    /// either side is bound using the exact-bind path, not the assignment path.
    /// This returns no success flag: callers inspect diagnostics.
    ///
    /// Operand-sensitive exceptions such as `nihil`, numeric constants, field reads,
    /// and value-side access markers belong to the expression-level caller. Without
    /// those exceptions, preserving annotations avoids silently widening `ascii`,
    /// sized numerics, or precision-tagged `instans` before comparison.
    ///
    /// # Errors
    ///
    /// Existing error types suppress a new mismatch. Otherwise structural inequality
    /// appends `TypeMismatch` with `equality_exact_types_required` at `span`; exact
    /// inference binding can also diagnose a conflicting or recursive constraint.
    pub fn exact_equality_types(&mut self, lhs: TypeId, rhs: TypeId, span: radix_lexer::Span) {
        let lhs_resolved = self.resolve_inferred_type(lhs);
        let rhs_resolved = self.resolve_inferred_type(rhs);
        if lhs_resolved == self.error_type || rhs_resolved == self.error_type {
            return;
        }

        if let Some(var) = self.infer_var_of(lhs_resolved) {
            self.bind_infer_exact_issue(var, rhs_resolved, span, EQUALITY_EXACT_TYPES_REQUIRED);
            return;
        }
        if let Some(var) = self.infer_var_of(rhs_resolved) {
            self.bind_infer_exact_issue(var, lhs_resolved, span, EQUALITY_EXACT_TYPES_REQUIRED);
            return;
        }

        if !self.types.equals(lhs_resolved, rhs_resolved) {
            self.error_issue(
                SemanticErrorKind::TypeMismatch,
                EQUALITY_EXACT_TYPES_REQUIRED,
                span,
            );
        }
    }

    /// Exact equality compares the carrier of a `ref` field read, not its
    /// access-discipline view. Direct `ref` values still retain their wrapper
    /// so equality does not generally erase the view contract.
    fn exact_equality_types_for_operands(
        &mut self,
        lhs_expr: &HirExpression,
        lhs: TypeId,
        rhs_expr: &HirExpression,
        rhs: TypeId,
        span: radix_lexer::Span,
    ) {
        let lhs = self.equality_field_read_carrier(lhs_expr, lhs);
        let rhs = self.equality_field_read_carrier(rhs_expr, rhs);
        let lhs = self.equality_value_marker_carrier(lhs);
        let rhs = self.equality_value_marker_carrier(rhs);
        let lhs = self.types.ranged_int_base_existing(lhs);
        let rhs = self.types.ranged_int_base_existing(rhs);
        let lhs = self.types.ranged_float_base_existing(lhs);
        let rhs = self.types.ranged_float_base_existing(rhs);
        self.exact_equality_types(lhs, rhs, span);
    }

    /// A binding's `copy` / `own` value-side marker records how the value was
    /// produced, not what it is: equality compares the carrier. `ref` and
    /// `mut` views keep their wrapper (the view contract).
    fn equality_value_marker_carrier(&mut self, ty: TypeId) -> TypeId {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.peel_access_marker(resolved) {
            (Some(crate::AccessMarker::Copy | crate::AccessMarker::Own), carrier) => carrier,
            _ => resolved,
        }
    }

    /// Peel a `ref` view only for field-read equality; direct reference values keep it.
    fn equality_field_read_carrier(&mut self, expr: &HirExpression, ty: TypeId) -> TypeId {
        if !matches!(expr.kind, HirExpressionKind::Field(_, _)) {
            return ty;
        }
        let resolved = self.resolve_inferred_type(ty);
        if self.types.is_ref_view(resolved) {
            self.types.peel_access_marker(resolved).1
        } else {
            resolved
        }
    }

    /// Validate same-width, same-policy integer operands after specialized bit rules.
    ///
    /// Two monomorphic holes default to `numerus`; a single hole takes its integer
    /// peer. Existing errors propagate. Non-integers, width mismatches, or family
    /// mismatches append diagnostics and return `error_type`. This classifier also
    /// includes decimal `Number` shapes; operator-specific filtering is elsewhere.
    fn integer_bin(&mut self, lhs: TypeId, rhs: TypeId, span: radix_lexer::Span) -> TypeId {
        let lhs_resolved = self.resolve_inferred_type(lhs);
        let rhs_resolved = self.resolve_inferred_type(rhs);
        if lhs_resolved == self.error_type || rhs_resolved == self.error_type {
            return self.error_type;
        }

        let number = self.number_type();
        if self.is_infer(lhs_resolved) && self.is_infer(rhs_resolved) {
            self.unify_assign_issue(lhs, number, span, INTEGER_OPERANDS_REQUIRED);
            self.unify_assign_issue(rhs, number, span, INTEGER_OPERANDS_REQUIRED);
            return number;
        }
        if self.is_infer(lhs_resolved) {
            if self.integer_shape(rhs_resolved).is_some() {
                return self.unify_assign_issue(lhs, rhs_resolved, span, INTEGER_OPERANDS_REQUIRED);
            }
            self.invalid_operand_types(INTEGER_OPERANDS_REQUIRED, span);
            return self.error_type;
        }
        if self.is_infer(rhs_resolved) {
            if self.integer_shape(lhs_resolved).is_some() {
                return self.unify_assign_issue(rhs, lhs_resolved, span, INTEGER_OPERANDS_REQUIRED);
            }
            self.invalid_operand_types(INTEGER_OPERANDS_REQUIRED, span);
            return self.error_type;
        }

        let Some(lhs_shape) = self.integer_shape(lhs_resolved) else {
            self.invalid_operand_types(INTEGER_OPERANDS_REQUIRED, span);
            return self.error_type;
        };
        let Some(rhs_shape) = self.integer_shape(rhs_resolved) else {
            self.invalid_operand_types(INTEGER_OPERANDS_REQUIRED, span);
            return self.error_type;
        };

        if lhs_shape.width != rhs_shape.width {
            self.invalid_operand_types(SAME_WIDTH_INTEGER_OPERANDS_REQUIRED, span);
            return self.error_type;
        }
        if lhs_shape.family != rhs_shape.family {
            let issue = family_mismatch_issue(Some(lhs_shape), Some(rhs_shape));
            self.invalid_operand_types(issue, span);
            return self.error_type;
        }

        self.preferred_numeric_result_ty(lhs_resolved, rhs_resolved, lhs_shape)
    }

    /// Return `numeric_shape` only for the `Number` primitive, including decimals.
    ///
    /// `None` means a float or an unrecognized carrier. Like `numeric_shape`, this
    /// requires callers to resolve inference first and does not bind unknowns.
    pub(super) fn integer_shape(&self, ty: TypeId) -> Option<NumericShape> {
        let shape = self.numeric_shape(ty)?;
        (shape.prim == Primitive::Numerus).then_some(shape)
    }

    /// Choose a shared type for control-flow and aggregate joins, not a store.
    ///
    /// Both IDs belong to this checker. Open union holes accumulate members through
    /// `unify_join` and stay open until finalization. Otherwise preserve an optional
    /// operand that accepts its peer, then prefer the right assignable destination
    /// before trying the left. Two tensors may unify shapes structurally even when
    /// their shape IDs differ. Host integer peers next try an interval hull; other
    /// numeric peers use `numeric_bin`, not the arithmetic result rule.
    ///
    /// May bind inference, constrain shapes, and intern a result. On the ordinary
    /// assignment fast paths, the right operand wins when both directions work;
    /// optional and union-hole rules take precedence. This is not a symmetric
    /// canonical-type query.
    ///
    /// # Errors
    ///
    /// Incompatible joins append a mismatch at `span` and return `error_type`;
    /// existing error/escape behavior in assignability can instead preserve an
    /// operand type, so diagnostics remain the authority for success.
    pub fn common_type(&mut self, a: TypeId, b: TypeId, span: radix_lexer::Span) -> TypeId {
        let left = self.resolve_inferred_type(a);
        let right = self.resolve_inferred_type(b);

        // Open union holes accumulate peers instead of binding to the first branch.
        // Preserve the hole so finalization can solve it after all contributions.
        if self.infer_union_var_of(left).is_some() || self.infer_union_var_of(right).is_some() {
            return self.unify_join(a, b, span, COMMON_TYPE_MISMATCH);
        }

        // Test optional lifting before general assignment direction, otherwise a
        // branch join could lose the absence admitted by one of its operands.
        if let Type::Option(_) = self.types.get(left)
            && self.types.is_assignable(right, left)
        {
            return left;
        }
        if let Type::Option(_) = self.types.get(right)
            && self.types.is_assignable(left, right)
        {
            return right;
        }

        if self.types.is_assignable(left, right) {
            return right;
        }
        if self.types.is_assignable(right, left) {
            return left;
        }
        // Two tensors whose shapes are equal but interned apart (each branch
        // of `c ✓ a.transpose() ✗ a.transpose()` carries its own derived
        // shape index) are not assignable by id; they join by the same
        // structural shape unification an annotated destination applies.
        if matches!(
            (self.types.get(left), self.types.get(right)),
            (Type::Tensor(..), Type::Tensor(..))
        ) {
            return self.unify_join(a, b, span, COMMON_TYPE_MISMATCH);
        }
        if !self.current_device_function
            && let Some(joined) = self.integer_hull_type(left, right, span)
        {
            // A branch join must hold either interval, rather than the arithmetic result range.
            return joined;
        }
        let left_base = self.types.ranged_int_base_existing(left);
        let right_base = self.types.ranged_int_base_existing(right);
        if (left_base != left || right_base != right) && self.types.equals(left_base, right_base) {
            return left_base;
        }
        if self.is_numeric(left) && self.is_numeric(right) {
            return self.numeric_bin(left, right, span);
        }
        self.error_issue(SemanticErrorKind::TypeMismatch, COMMON_TYPE_MISMATCH, span);
        self.error_type
    }

    /// Check the writable place and integer category for postfix `↑`/`↓`.
    ///
    /// Both directions use the same check; `_op` is intentionally unused. Invalidates
    /// the target's flow facts and annotates it through `check_lvalue`. This does not
    /// calculate an updated value or prove absence of runtime overflow, and has no
    /// return type because it checks a statement. Write-once local legality is left
    /// to definite assignment rather than established by this check.
    ///
    /// # Errors
    ///
    /// Non-integers and decimal widths append an operand diagnostic at `span`;
    /// lvalue errors may also be recorded. Diagnostics do not undo target annotations
    /// or restore invalidated facts.
    pub fn check_inc_dec(
        &mut self,
        _op: radix_hir::HirIncDecOp,
        target: &mut HirExpression,
        span: radix_lexer::Span,
    ) {
        self.invalidate_assignment_target(target);
        let target_ty = self.check_lvalue(target);
        if !self.is_integer(target_ty) {
            self.invalid_operand_types(POSTFIX_INC_DEC_NUMBER_OPERAND, span);
        }
        let (_, payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(target_ty));
        if matches!(
            self.types.get(payload),
            Type::SizedNumeric(Primitive::Numerus, width) if width.is_decimal()
        ) {
            self.invalid_operand_types(POSTFIX_INC_DEC_NUMBER_OPERAND, span);
        }
    }

    /// Check `target ← value` using the receiving place's type as store context.
    ///
    /// The resolved HIR operands and checker facts must describe the same analysis.
    /// Place validation belongs to `check_lvalue`; range and acquisition checks use
    /// `check_store_expr`. The ordinary path restores a saved bare-binding flow fact
    /// while checking the value, then records the store-index proof and invalidates
    /// the target again. Only binding type refinements are reinstated: invalidated range
    /// and field facts are not restored. A shader path accepts an `f32` three-vector
    /// into a bare-path four-vector target without normal carrier unification.
    ///
    /// Tracks unresolved shifted tensor views on bare bindings, clears stale view
    /// facts for other values, and rejects storing unresolved views into projections.
    /// A bare binding also gains or loses namespace-alias status according to whether
    /// its source is a direct namespace path. Own-view destinations check acquisition
    /// of the right-hand side. These metadata updates follow the ordinary store path;
    /// invalid-target, copy-refusal, and shader early returns do not perform them.
    /// This checks a store but does not execute one or enforce write-once local legality.
    ///
    /// # Errors
    ///
    /// Returns the destination type even after many store/type diagnostics, including
    /// lvalue diagnostics that retain a place type. A target typed as `error_type` or
    /// an unresolved projected edge view returns `error_type`. The value is still
    /// checked when the target has the error type or copy acquisition is refused.
    /// A failed check can leave inference and assignment metadata changed.
    pub fn check_assign(
        &mut self,
        target: &mut HirExpression,
        value: &mut HirExpression,
    ) -> TypeId {
        // The value is evaluated before the store takes effect, so a flow
        // fact on the target still holds for the value expression. Save it,
        // type the lvalue from the declared cell, re-arm the fact for the
        // value check, and drop it again once the store is checked.
        let saved_target_fact = match &target.kind {
            HirExpressionKind::Path(def_id) => {
                self.lookup_binding(*def_id).map(|info| (*def_id, info))
            }
            _ => None,
        };
        self.invalidate_assignment_target(target);
        let target_ty = self.check_lvalue(target);
        if target_ty == self.error_type {
            self.check_expr(value);
            return self.error_type;
        }
        if self.reject_copy_into_value(value) {
            self.check_expr(value);
            return target_ty;
        }
        let site = self.assignment_store_site(target);
        if let Some((def_id, info)) = saved_target_fact {
            self.reinstate_flow_fact(def_id, info);
        }
        let value_ty = self.check_store_expr(value, target_ty, site);
        self.reject_explicit_named_store(value, value_ty, Some(target_ty));
        // The store happens after its right-hand side: prove an indexed target
        // against the facts that survive it.
        self.record_store_index_proof(target);
        self.invalidate_assignment_target(target);
        let unresolved_edge_view = self
            .tensor_edge_policies
            .shifted_expressions
            .contains(&value.id);
        let edge_view_context = self
            .tensor_edge_policies
            .shifted_view_expressions
            .get(&value.id)
            .copied();
        if unresolved_edge_view {
            if let HirExpressionKind::Path(binding) = &target.kind {
                self.tensor_edge_policies.shifted_bindings.insert(*binding);
                if let Some(context) = edge_view_context {
                    self.tensor_edge_policies
                        .shifted_view_bindings
                        .insert(*binding, context);
                }
            } else {
                self.invalid_operand_types(
                    super::intrinsics::ISSUE_TENSOR_EDGE_VIEW_REQUIRES_RESOLUTION,
                    value.span,
                );
                return self.error_type;
            }
        } else if let HirExpressionKind::Path(binding) = &target.kind {
            self.tensor_edge_policies.shifted_bindings.remove(binding);
            self.tensor_edge_policies
                .shifted_view_bindings
                .remove(binding);
        }
        self.unify_carrier_assign(value_ty, target_ty, value.span, ASSIGNMENT_TYPE_MISMATCH);
        if let HirExpressionKind::Path(binding) = &target.kind
            && self.lookup_binding(*binding).is_some()
        {
            let namespace_alias = matches!(
                &value.kind,
                HirExpressionKind::Path(source) if self.is_namespace_binding(*source)
            );
            if namespace_alias {
                self.namespace_aliases.insert(*binding);
            } else {
                self.namespace_aliases.remove(binding);
            }
        }
        if self.types.is_own_view(target_ty) {
            self.check_own_bind_rhs(value);
        }
        target_ty
    }

    /// Build assignment diagnostic context from the receiving place.
    ///
    /// Bare bindings contribute their name and optional inferred-type source;
    /// fields contribute their field name. Missing metadata and other projections
    /// leave those details absent rather than inventing a source or display name.
    fn assignment_store_site(&self, target: &HirExpression) -> StoreSite {
        let site = StoreSite::new(radix_hir::HirStoreKind::Assignment);
        match &target.kind {
            HirExpressionKind::Path(def_id) => {
                let site = site.inferred_from(self.inferred_slot_sources.get(def_id).copied());
                match self.binding_names.get(def_id) {
                    Some(name) => site.named(*name),
                    None => site,
                }
            }
            HirExpressionKind::Field(_, name) => site.named(*name),
            _ => site,
        }
    }

    /// Check conversion-directed assignment (`target ↤ source`) against a place type.
    ///
    /// Validate the place and invalidate its flow facts before checking the source.
    /// The destination must have no hole detected by `destination_type_has_inference_hole`;
    /// it is not inferred from the source. Delegate conversion admission to `check_conversion`
    /// using that destination. `params` are conversion-policy symbols from this
    /// analysis's interner; an empty slice supplies no policy arguments. `recovery`
    /// is an inline conversion-failure fallback, or `None` when absent, and is passed
    /// through to the conversion checker. Unlike `check_assign`, this path neither
    /// reinstates a saved binding refinement for the source nor records a post-source
    /// store-index proof or updates shifted-view/namespace-alias binding metadata.
    ///
    /// # Errors
    ///
    /// Returns `error_type` for a target with the error type, a detected destination
    /// hole, or an otherwise successful enum (`Ordo`) conversion route, since assignment
    /// HIR cannot carry that route. Other lvalue/conversion diagnostics can accompany
    /// the returned destination type. Invalid-target/copy-refusal paths still check the
    /// source but do not visit recovery here. Registered conversion-function routes
    /// are not rejected by this local gate, but the local `route` is not retained on
    /// assignment HIR; a destination type alone does not certify a preserved route.
    pub fn check_conversion_assign(
        &mut self,
        target: &mut HirExpression,
        source: &mut HirExpression,
        recovery: Option<&mut HirExpression>,
        params: &[radix_lexer::Symbol],
        span: radix_lexer::Span,
    ) -> TypeId {
        self.invalidate_assignment_target(target);
        let target_ty = self.check_lvalue(target);
        if target_ty == self.error_type {
            self.check_expr(source);
            return self.error_type;
        }
        if self.reject_copy_into_value(source) {
            self.check_expr(source);
            return target_ty;
        }
        // The destination type must resolve before conversion checking: an
        // inference-hole destination (e.g. `sit xs ← []`) cannot name a
        // conversion target.
        let target_resolved = self.resolve_inferred_type(target_ty);
        if self.destination_type_has_inference_hole(target_resolved) {
            self.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_CONVERSION_ASSIGN_INFERENCE_HOLE_DESTINATION,
                target.span,
            );
            self.check_expr(source);
            return self.error_type;
        }
        let mut conversion_target = HirConversioTarget::Type(target_ty);
        let mut route = None;
        let result_ty = self.check_conversion(
            source,
            &mut conversion_target,
            params,
            recovery,
            &mut route,
            span,
        );
        // `↤` carries no conversion row to its backends yet: an `ordo` row
        // fails closed here instead of reaching emission unrouted. Write
        // `target ← source ↦ T` instead.
        // This route gate does not reject registered conversion functions.
        if matches!(route, Some(radix_hir::HirConversioRoute::Ordo { .. }))
            && result_ty != self.error_type
        {
            self.invalid_conversion(ISSUE_CONVERSION_ASSIGN_ROUTE_UNSUPPORTED, span);
            return self.error_type;
        }
        target_ty
    }

    /// Probe conversion destinations for unresolved monomorphic type variables.
    ///
    /// Walks the explicitly handled containers, references, aliases, tuples, unions,
    /// and applied type arguments with a visited set. It does not inspect size/index
    /// arguments, union inference holes, marker holes, or unlisted type variants;
    /// queue/stack elements and function signatures are among the unvisited edges.
    /// Thus `false` is this probe's result, not proof that every kind of inference
    /// state in an arbitrary type graph is resolved.
    fn destination_type_has_inference_hole(&self, ty: TypeId) -> bool {
        let mut seen = FxHashSet::default();
        self.destination_type_has_inference_hole_inner(ty, &mut seen)
    }

    /// Walk supported type edges once per resolved `TypeId` to avoid revisiting cycles.
    ///
    /// `seen` belongs to one destination probe. Revisiting an ID contributes no new
    /// hole; only an encountered `Type::Infer` returns `true` directly.
    fn destination_type_has_inference_hole_inner(
        &self,
        ty: TypeId,
        seen: &mut FxHashSet<TypeId>,
    ) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        if !seen.insert(resolved) {
            return false;
        }
        match self.types.get(resolved) {
            Type::Infer(_) => true,
            Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::Set(inner)
            | Type::Tensor(inner, _)
            | Type::Sparsa(inner, _)
            | Type::Matrix(inner, _)
            | Type::Vector(inner, _)
            | Type::Atomic(inner)
            | Type::Complex(inner)
            | Type::Intervallum(inner, _)
            | Type::Option(inner) => self.destination_type_has_inference_hole_inner(*inner, seen),
            Type::Map(key, value) | Type::Ledger(key, value) => {
                self.destination_type_has_inference_hole_inner(*key, seen)
                    || self.destination_type_has_inference_hole_inner(*value, seen)
            }
            Type::Ref(_, inner) | Type::Alias(_, inner) => {
                self.destination_type_has_inference_hole_inner(*inner, seen)
            }
            Type::Union(types) => types
                .iter()
                .any(|member| self.destination_type_has_inference_hole_inner(*member, seen)),
            Type::Tuple(types) => types
                .iter()
                .any(|member| self.destination_type_has_inference_hole_inner(*member, seen)),
            Type::Applied(base, args) => {
                self.destination_type_has_inference_hole_inner(*base, seen)
                    || args.iter().any(|arg| match arg {
                        radix_types::AppliedArg::Type(id) => {
                            self.destination_type_has_inference_hole_inner(*id, seen)
                        }
                        radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Via(_) => false,
                    })
            }
            _ => false,
        }
    }

    /// Check a unary expression's operand and return its result type.
    ///
    /// `expected == None` supplies no contextual hint. Negation and bit complement
    /// filter and propagate numeric expectations, while logical `Not` does not.
    /// Integer range, bit-word, list, and tensor/register rules run before the scalar
    /// fallback where applicable. The minimum signed-64 literal is checked by its
    /// full negated value rather than rejecting its positive magnitude.
    ///
    /// Annotates/rewrites the operand through expression checking and may bind inference.
    /// The caller records this result on the enclosing unary node; this helper does
    /// not turn contextual guidance into a store to `expected`.
    ///
    /// # Errors
    ///
    /// Appends operand diagnostics. Invalid scalar logical operands retain a boolean
    /// type; erroneous numeric operands usually yield `error_type`, but the scalar
    /// negation fallback can retain the operand type after diagnosing it. No arithmetic
    /// is executed here, and a returned type alone is not acceptance.
    pub fn check_unary(
        &mut self,
        op: radix_hir::HirUnOp,
        operand: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> TypeId {
        match op {
            radix_hir::HirUnOp::Neg => {
                // `-9223372036854775808` is an exact constant that fits `int`;
                // its magnitude alone does not, so the literal is read wide.
                if matches!(
                    operand.kind,
                    HirExpressionKind::Literal(HirLiteral::Int(magnitude)) if magnitude == 1 << 63
                ) && self.expected_float_slot_type(expected).is_none()
                {
                    self.check_const_operand(operand);
                    return self.number_type();
                }
                if let Some(result) = self.bits_negation(operand, None, expected) {
                    self.check_expr(operand);
                    return result;
                }
                let expected = self.unary_operand_expected(operand, expected);
                let expected = self.unary_float_cell_expected(operand, expected);
                let operand_ty = self.check_expr_with_expected(operand, expected);
                if self.is_error(operand_ty) {
                    return self.error_type;
                }
                if let Some(result) = self.bits_negation(operand, Some(operand_ty), None) {
                    return result;
                }
                if let Some(result) = self.words_negation(operand_ty, operand.span) {
                    return result;
                }
                if let Some(result) = self.pages_negation(operand_ty, operand.span) {
                    return result;
                }
                if let Some(result) = self.complex_negation(operand_ty, operand.span) {
                    return result;
                }
                if self.is_infer(self.resolve_inferred_type(operand_ty)) {
                    let number = self.number_type();
                    return self.unify_assign_issue(
                        operand_ty,
                        number,
                        operand.span,
                        NUMERIC_OPERAND_REQUIRED,
                    );
                }
                if let Some(result) = self.check_list_neg(operand, operand_ty) {
                    return result;
                }
                if let Some(result) = self.check_tensor_lift_neg(operand, operand_ty) {
                    return result;
                }
                if !self.is_numeric(operand_ty) {
                    self.invalid_operand_types(NUMERIC_OPERAND_REQUIRED, operand.span);
                }
                if self.is_unsigned_param_type(operand_ty) {
                    self.invalid_operand_types(UNSIGNED_PARAM_NEGATION_REFUSED, operand.span);
                    return self.error_type;
                }
                if let Some((_, width, ..)) = self.types.ranged_float_parts(operand_ty) {
                    return self.bare_float_type(width);
                }
                self.unary_range_type(op, operand, operand_ty)
                    .unwrap_or(operand_ty)
            }
            radix_hir::HirUnOp::Not => {
                let operand_ty = self.check_expr(operand);
                if self.is_error(operand_ty) {
                    return self.bool_type();
                }
                if let Some(result) = self.check_tensor_lift_not(operand, operand_ty) {
                    return result;
                }
                if let Some(result) = self.check_list_not(operand, operand_ty) {
                    return result;
                }
                if self.is_infer(self.resolve_inferred_type(operand_ty)) {
                    let bivalens = self.bool_type();
                    self.unify_assign_issue(
                        operand_ty,
                        bivalens,
                        operand.span,
                        BOOLEAN_OPERAND_REQUIRED,
                    );
                    return self.bool_type();
                }
                if !self.is_bool(operand_ty) {
                    self.invalid_operand_types(BOOLEAN_OPERAND_REQUIRED, operand.span);
                }
                self.bool_type()
            }
            radix_hir::HirUnOp::BitNot => {
                let expected = self.unary_operand_expected(operand, expected);
                let operand_ty = self.check_expr_with_expected(operand, expected);
                if self.is_error(operand_ty) {
                    return self.error_type;
                }
                let operand_resolved = self.resolve_inferred_type(operand_ty);
                if self.is_infer(operand_resolved) {
                    let number = self.number_type();
                    self.unify_assign_issue(
                        operand_ty,
                        number,
                        operand.span,
                        INTEGER_OPERAND_REQUIRED,
                    );
                    return self.number_type();
                }
                if self.bits_key_of(operand_resolved).is_some() {
                    // `¬` flips exactly N bits and keeps the `bN` (or `B`).
                    return self.numeric_expected_type(operand_resolved);
                }
                if self.words_key_of(operand_resolved).is_some() {
                    // `¬` flips all N 32-bit words and keeps `wN` (or `W`).
                    return self.numeric_expected_type(operand_resolved);
                }
                if self.pages_key_of(operand_resolved).is_some() {
                    // `¬` flips all 1024 * N 32-bit words and keeps `pN` (or `P`).
                    return self.numeric_expected_type(operand_resolved);
                }
                if self.integer_shape(operand_resolved).is_none() {
                    self.invalid_operand_types(INTEGER_OPERAND_REQUIRED, operand.span);
                    return self.error_type;
                }
                self.unary_range_type(op, operand, operand_resolved)
                    .unwrap_or(operand_resolved)
            }
        }
    }

    /// Check `+ - * / % ÷` operands with exact host integer constants where possible.
    ///
    /// A trapping-integer peer does not force an exact integer constant to its width.
    /// Float, word, bit-word, and inference peers may supply literal context instead.
    /// Device functions use the peer-shaped path. `expected` is an optional enclosing
    /// hint; this returns operand types and annotations, not a validated result pair.
    fn check_arithmetic_operands(
        &mut self,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> (TypeId, TypeId) {
        if self.current_device_function {
            return self.check_arithmetic_operands_legacy(lhs, rhs, expected);
        }
        match (
            integer_range::is_const_int(lhs),
            integer_range::is_const_int(rhs),
        ) {
            (true, true) if self.const_pair_is_legacy(expected) => {
                self.check_arithmetic_operands_legacy(lhs, rhs, expected)
            }
            (true, true) => (self.check_const_operand(lhs), self.check_const_operand(rhs)),
            (true, false) => {
                let rhs_ty = self.check_expr(rhs);
                if let Some(lhs_ty) = self.bits_peer_literal(lhs, rhs_ty) {
                    return (lhs_ty, rhs_ty);
                }
                let peer = self.arith_peer_type(rhs_ty);
                (self.check_const_beside(lhs, peer, expected), rhs_ty)
            }
            (false, true) => {
                let lhs_ty = self.check_expr(lhs);
                if let Some(rhs_ty) = self.bits_peer_literal(rhs, lhs_ty) {
                    return (lhs_ty, rhs_ty);
                }
                let peer = self.arith_peer_type(lhs_ty);
                (lhs_ty, self.check_const_beside(rhs, peer, expected))
            }
            (false, false) => self.check_arithmetic_operands_legacy(lhs, rhs, expected),
        }
    }

    /// Shape numeric literals from a typed peer or enclosing expectation.
    ///
    /// A lone non-literal is checked first so its type can guide the literal even
    /// when it is written on the right. Two literals use the left result to guide
    /// the right. This is typechecking order, not runtime evaluation order; two
    /// non-literals are checked left-to-right. Bit-word literal shaping takes
    /// precedence over generic numeric context.
    fn check_arithmetic_operands_legacy(
        &mut self,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> (TypeId, TypeId) {
        match (numeric_literal_family(lhs), numeric_literal_family(rhs)) {
            (Some(_), Some(_)) => {
                let lhs_ty = self
                    .check_expr_with_expected(lhs, self.literal_numeric_expected(lhs, expected));
                let rhs_expected = self
                    .literal_numeric_expected_from_peer(rhs, lhs_ty)
                    .or_else(|| self.literal_numeric_expected(rhs, expected));
                let rhs_ty = self.check_expr_with_expected(rhs, rhs_expected);
                (lhs_ty, rhs_ty)
            }
            (Some(_), None) => {
                let rhs_ty = self.check_expr(rhs);
                if let Some(lhs_ty) = self.bits_peer_literal(lhs, rhs_ty) {
                    return (lhs_ty, rhs_ty);
                }
                let peer = self.arith_peer_type(rhs_ty);
                let lhs_expected = self
                    .literal_numeric_expected_from_peer(lhs, peer)
                    .or_else(|| self.literal_numeric_expected(lhs, expected));
                let lhs_ty = self.check_expr_with_expected(lhs, lhs_expected);
                (lhs_ty, rhs_ty)
            }
            (None, Some(_)) => {
                let lhs_ty = self.check_expr(lhs);
                if let Some(rhs_ty) = self.bits_peer_literal(rhs, lhs_ty) {
                    return (lhs_ty, rhs_ty);
                }
                let peer = self.arith_peer_type(lhs_ty);
                let rhs_expected = self
                    .literal_numeric_expected_from_peer(rhs, peer)
                    .or_else(|| self.literal_numeric_expected(rhs, expected));
                let rhs_ty = self.check_expr_with_expected(rhs, rhs_expected);
                (lhs_ty, rhs_ty)
            }
            (None, None) => (self.check_expr(lhs), self.check_expr(rhs)),
        }
    }

    /// Check a comparison constant against a decimal peer's exact decimal context.
    ///
    /// `None` means device context, a non-constant expression, or a non-decimal peer;
    /// no expression check is performed in those cases. `Some` carries the checked
    /// type, including recovery types accompanied by diagnostics such as decimal
    /// literal overflow. May recheck an already annotated operand to apply context.
    pub(super) fn check_constant_beside_decimal(
        &mut self,
        expr: &mut HirExpression,
        peer: TypeId,
    ) -> Option<TypeId> {
        if self.current_device_function
            || !(is_numeric_literal(expr) || integer_range::is_const_int(expr))
        {
            return None;
        }
        let peer = self.resolve_inferred_type(peer);
        self.expected_decimal_slot_type(Some(peer))?;
        Some(self.check_expr_with_expected(expr, Some(peer)))
    }

    /// Check an untyped numeric literal beside a tensor, vector or matrix operand.
    ///
    /// The aggregate's element supplies the literal's expectation, subject to the same
    /// family rule as `literal_numeric_expected_from_peer`, so an integer literal never
    /// adopts a float element. The written value must also fit that element; otherwise
    /// `None` keeps the literal's ordinary typing and adds no diagnostic.
    ///
    /// Unlike `check_constant_beside_decimal`, this applies inside device functions: a
    /// relaxed lane kernel comparing a register against a written constant must type the
    /// constant at lane width rather than at the host default. `None` means no expression
    /// check was performed. May recheck an already annotated operand to apply context.
    pub(super) fn check_literal_beside_aggregate(
        &mut self,
        expr: &mut HirExpression,
        peer_ty: TypeId,
    ) -> Option<TypeId> {
        if !is_numeric_literal(expr) {
            return None;
        }
        let elem = self.scalar_peer_element(peer_ty)?;
        let hint = self.literal_numeric_expected_from_peer(expr, elem)?;
        if !self.literal_value_fits(expr, hint) {
            return None;
        }
        Some(self.check_expr_with_expected(expr, Some(elem)))
    }

    /// Recheck an untyped numeric literal or constant integer beside a numeric-parameter peer.
    ///
    /// Allows `x < 1.0`, `1.0 < x`, `x == 0`, `x ≅ 1.0`, and `x ≈ 1.0` where `x: F`
    /// (`float F`) to adopt `F` and validate the constant against `F`'s admitted widths.
    /// Beside `signed I` / `unsigned U` an integer constant adopts the parameter: a
    /// comparison is not a store, so its value is not capped at definition time.
    pub(super) fn check_literal_beside_numeric_param(
        &mut self,
        expr: &mut HirExpression,
        peer_ty: TypeId,
    ) -> Option<TypeId> {
        if !(is_numeric_literal(expr) || integer_range::is_const_int(expr)) {
            return None;
        }
        let peer_resolved = self.resolve_inferred_type(peer_ty);
        let integer_peer = self.is_integer_param_type(peer_resolved);
        if integer_peer && !integer_range::is_const_int(expr) {
            return None;
        }
        if !(integer_peer || self.is_float_param_type(peer_resolved)) {
            return None;
        }
        let hint = self.numeric_expected_type(peer_resolved);
        Some(self.check_expr_with_expected(expr, Some(hint)))
    }

    /// Whether a written numeric literal's value fits `hint`'s numeric width.
    ///
    /// A float width rejects a magnitude that would round to infinity in that width. An
    /// integer width requires the folded constant to lie in its inclusive range; a value
    /// that cannot be folded as `i128` is not shown to fit. Unbounded and decimal widths
    /// accept the value. `hint` must already carry numeric shape; it must be resolved.
    fn literal_value_fits(&self, expr: &HirExpression, hint: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(hint);
        let Some(shape) = self.numeric_shape(resolved) else {
            return false;
        };
        if matches!(shape.family, IntFamily::FloatParam(_)) {
            const BINARY_FLOATS: [NumericWidth; 4] = [
                NumericWidth::F16,
                NumericWidth::BF16,
                NumericWidth::F32,
                NumericWidth::F64,
            ];
            if let Some(value) = static_float_literal_value(expr) {
                return BINARY_FLOATS
                    .iter()
                    .all(|&w| !radix_types::numeric_width::float_overflows(w, value));
            }
            if let Some(value) = integer_range::const_int_value(expr) {
                return BINARY_FLOATS
                    .iter()
                    .all(|&w| radix_types::float_holds_integer(w, value));
            }
            return true;
        }
        let Some(width) = shape.width else {
            return false;
        };
        if width.is_float() {
            return static_float_literal_value(expr)
                .is_none_or(|value| !radix_types::numeric_width::float_overflows(width, value));
        }
        let Some((lo, hi)) = width.integer_range() else {
            return true;
        };
        integer_range::const_int_value(expr).is_some_and(|value| (lo..=hi).contains(&value))
    }

    /// Filter an enclosing type hint for a numeric literal's family.
    ///
    /// `None` means no expectation, not a numeric literal, or no compatible numeric
    /// shape. Accepted hints are stripped of aliases/access markers; written fractional
    /// digits may take decimal context even though their initial family is `Float`.
    /// This does not check literal range or bind inference.
    pub(super) fn literal_numeric_expected(
        &self,
        expr: &HirExpression,
        expected: Option<TypeId>,
    ) -> Option<TypeId> {
        let family = numeric_literal_family(expr)?;
        let expected = self.resolve_inferred_type(expected?);
        self.numeric_shape(expected)
            .filter(|shape| literal_joins_shape(expr, family, *shape))
            .map(|_| self.numeric_expected_type(expected))
    }

    /// Derive a compatible numeric literal hint from an already-checked peer.
    ///
    /// Uses the same family test and carrier stripping as `literal_numeric_expected`.
    /// `None` means the peer cannot supply context, not an operand error. This query
    /// does not bind inference, although resolving an existing substitution can
    /// compress the checker's substitution chain.
    pub(super) fn literal_numeric_expected_from_peer(
        &self,
        expr: &HirExpression,
        peer: TypeId,
    ) -> Option<TypeId> {
        let family = numeric_literal_family(expr)?;
        let peer = self.resolve_inferred_type(peer);
        self.numeric_shape(peer)
            .filter(|shape| literal_joins_shape(expr, family, *shape))
            .map(|_| self.numeric_expected_type(peer))
    }

    /// Remove one access marker and surrounding aliases for numeric literal context.
    ///
    /// The caller must resolve substitutions first and decide whether the result is
    /// numeric; this function returns other carriers unchanged and binds no holes.
    pub(super) fn numeric_expected_type(&self, ty: TypeId) -> TypeId {
        // Numeric shape discovery accepts access-marked places, but literal
        // slot inference (for example, `expected_decimal_slot_type`) needs the
        // value type beneath a `mut`/`ref` parameter marker. Treat a parameter
        // place like a local of the same declared numeric type.
        let (_, ty) = self.types.peel_access_marker(ty);
        match self.types.get(ty) {
            Type::Alias(_, target) => self.numeric_expected_type(*target),
            _ => ty,
        }
    }

    /// Check binary operands, select an operator result, and adopt a lifted element hint.
    ///
    /// All IDs and any expected type belong to this analysis. `expected == None`
    /// supplies no context; `Some` guides literal checking and final lifted-element
    /// adoption, not a blanket assignment check. Specialized bit, collection, tensor,
    /// and text paths precede scalar fallback. Operand checking may rewrite HIR and
    /// update inference, shape, and comparison facts; the caller records this result
    /// on the enclosing expression. Final element adoption can retag a computed list,
    /// tensor, vector, or matrix with a fitting expected numeric element while retaining
    /// its capacity/shape. It neither converts the operand nodes nor proves that the
    /// whole result is assignable to an arbitrary expected type.
    ///
    /// # Errors
    ///
    /// Appends diagnostics and returns a recovery type on invalid input. Comparisons
    /// and logical operations can return booleans despite errors, while lifted forms
    /// can return aggregate result types rather than scalar booleans. Ordering with
    /// an `ignotum` carrier preserves `ignotum`.
    ///
    /// # Panics
    ///
    /// Panics for membership operators: the expression dispatcher must send them
    /// to `check_membership` before this function.
    pub fn check_binary(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> TypeId {
        let result = self.check_binary_unadopted(op, lhs, rhs, expected);
        self.adopt_expected_lift_element(result, expected)
    }

    /// Dispatch a binary operator before applying the enclosing lifted-element hint.
    ///
    /// Specialized aggregate handlers return `None` only when they do not own the
    /// pair. A handled error must stop fallback, otherwise an unsupported aggregate
    /// operation could be silently accepted as scalar arithmetic. Operand expectations
    /// are chosen before result admission; they are not implicit stores.
    fn check_binary_unadopted(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> TypeId {
        match op {
            HirBinOp::Add => {
                let (lhs_ty, rhs_ty) = self.check_arithmetic_operands(lhs, rhs, expected);
                if let Some(result) = self.words_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.pages_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.complex_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.bits_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                let lhs_text = self.is_cord_text(lhs_ty);
                let rhs_text = self.is_cord_text(rhs_ty);
                if self.is_infer(self.resolve_inferred_type(lhs_ty)) && rhs_text {
                    let text = self.text_type();
                    self.unify_assign_issue(lhs_ty, text, lhs.span, STRING_OPERANDS_REQUIRED);
                }
                if self.is_infer(self.resolve_inferred_type(rhs_ty)) && lhs_text {
                    let text = self.text_type();
                    self.unify_assign_issue(rhs_ty, text, rhs.span, STRING_OPERANDS_REQUIRED);
                }
                if lhs_text || rhs_text {
                    if !lhs_text || !rhs_text {
                        self.invalid_operand_types(STRING_OPERANDS_REQUIRED, lhs.span);
                        return self.error_type;
                    }
                    self.text_type()
                } else if let Some(result) =
                    self.check_queue_stack_arithmetic_bin(HirBinOp::Add, lhs_ty, rhs_ty, lhs.span)
                {
                    result
                } else if let Some(result) =
                    self.check_list_arithmetic_bin(HirBinOp::Add, lhs, rhs, lhs_ty, rhs_ty)
                {
                    result
                } else if let Some(result) =
                    self.check_addita_plus(HirBinOp::Add, lhs_ty, rhs_ty, lhs.span)
                {
                    // Equal-shape aggregate addition must precede scalar lifting so
                    // it constrains both complete operand shapes.
                    result
                } else if let Some(result) =
                    self.check_tensor_lift_arith(HirBinOp::Add, lhs, rhs, lhs_ty, rhs_ty)
                {
                    result
                } else {
                    self.scalar_arithmetic(HirBinOp::Add, lhs, rhs, lhs_ty, rhs_ty, expected)
                }
            }
            HirBinOp::Sub => {
                let (lhs_ty, rhs_ty) = self.check_arithmetic_operands(lhs, rhs, expected);
                if let Some(result) = self.words_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.pages_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.complex_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.bits_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) =
                    self.check_queue_stack_arithmetic_bin(HirBinOp::Sub, lhs_ty, rhs_ty, lhs.span)
                {
                    result
                } else if let Some(result) =
                    self.check_list_arithmetic_bin(HirBinOp::Sub, lhs, rhs, lhs_ty, rhs_ty)
                {
                    result
                } else if let Some(result) =
                    self.check_addita_plus(HirBinOp::Sub, lhs_ty, rhs_ty, lhs.span)
                {
                    // Paired aggregates use the same equal-shape gate as addition;
                    // scalar broadcasting is considered only by the next handler.
                    result
                } else if let Some(result) =
                    self.check_tensor_lift_arith(HirBinOp::Sub, lhs, rhs, lhs_ty, rhs_ty)
                {
                    result
                } else {
                    self.scalar_arithmetic(HirBinOp::Sub, lhs, rhs, lhs_ty, rhs_ty, expected)
                }
            }
            HirBinOp::Mul | HirBinOp::Div => {
                let (lhs_ty, rhs_ty) = self.check_arithmetic_operands(lhs, rhs, expected);
                if let Some(result) = self.words_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.pages_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.complex_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.bits_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) =
                    self.check_queue_stack_arithmetic_bin(op, lhs_ty, rhs_ty, lhs.span)
                {
                    result
                } else if let Some(result) =
                    self.check_list_arithmetic_bin(op, lhs, rhs, lhs_ty, rhs_ty)
                {
                    result
                } else if let Some(result) =
                    self.check_tensor_lift_arith(op, lhs, rhs, lhs_ty, rhs_ty)
                {
                    result
                } else {
                    self.scalar_arithmetic(op, lhs, rhs, lhs_ty, rhs_ty, expected)
                }
            }
            HirBinOp::Mod => {
                let (lhs_ty, rhs_ty) = self.check_arithmetic_operands(lhs, rhs, expected);
                if let Some(result) = self.words_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.pages_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.complex_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.bits_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.check_list_arithmetic_bin(op, lhs, rhs, lhs_ty, rhs_ty) {
                    return result;
                }
                if let Some(result) = self.check_tensor_lift_arith(op, lhs, rhs, lhs_ty, rhs_ty) {
                    return result;
                }
                self.scalar_arithmetic(op, lhs, rhs, lhs_ty, rhs_ty, expected)
            }
            HirBinOp::TrueDiv => {
                let (lhs_ty, rhs_ty) = self.check_arithmetic_operands(lhs, rhs, expected);
                if self.is_integer_param_type(lhs_ty) || self.is_integer_param_type(rhs_ty) {
                    // WHY: integer `÷` yields `f32` for 8/16-bit and `f64` for 32/64-bit
                    // operands, so a width-generic body has no single result type.
                    self.invalid_operand_types(INTEGER_PARAM_TRUE_DIVISION_REFUSED, lhs.span);
                    return self.error_type;
                }
                if let Some(result) = self.words_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.pages_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.complex_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.bits_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.check_list_arithmetic_bin(op, lhs, rhs, lhs_ty, rhs_ty) {
                    return result;
                }
                if let Some(result) = self.check_tensor_lift_arith(op, lhs, rhs, lhs_ty, rhs_ty) {
                    return result;
                }
                if !self.trapping_float_operands_agree(lhs, rhs, lhs.span) {
                    return self.error_type;
                }
                if let Some(result) = self.trapping_float_join(lhs, rhs) {
                    return result;
                }
                self.true_division_type(lhs, rhs, lhs_ty, rhs_ty, lhs.span)
            }
            HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::FuzzyEq
            | HirBinOp::FuzzyNotEq => self.check_approximate_equality_binary(op, lhs, rhs),
            HirBinOp::Eq
            | HirBinOp::NotEq
            | HirBinOp::StrictEq
            | HirBinOp::StrictNotEq
            | HirBinOp::Is
            | HirBinOp::IsNot => self.check_equality_binary(op, lhs, rhs),
            HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq => {
                self.check_ordering_binary(op, lhs, rhs)
            }
            HirBinOp::InRange | HirBinOp::NotInRange | HirBinOp::Between | HirBinOp::NotBetween => {
                unreachable!("membership is resolved by check_membership before check_binary")
            }
            HirBinOp::Coalesce => self.check_coalesce(lhs, rhs),
            HirBinOp::And => {
                let lhs_ty = self.check_expr(lhs);
                // `et` short-circuits: the right conjunct is evaluated only
                // when the left holds, so it is checked under the left
                // conjunct's then-facts.
                let rhs_ty = self.check_conjunct_rhs_narrowed(&*lhs, rhs);
                if let Some(result) = self.check_tensor_lift_logic(lhs, lhs_ty, rhs_ty) {
                    return result;
                }
                if let Some(result) = self.check_list_logic(op, lhs, lhs_ty, rhs_ty) {
                    return result;
                }
                self.bool_bin(lhs_ty, rhs_ty, lhs.span)
            }
            HirBinOp::Or => {
                let lhs_ty = self.check_expr(lhs);
                let rhs_ty = self.check_expr(rhs);
                if let Some(result) = self.check_tensor_lift_logic(lhs, lhs_ty, rhs_ty) {
                    return result;
                }
                if let Some(result) = self.check_list_logic(op, lhs, lhs_ty, rhs_ty) {
                    return result;
                }
                self.bool_bin(lhs_ty, rhs_ty, lhs.span)
            }
            HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor
            | HirBinOp::Shl
            | HirBinOp::Shr => {
                let (lhs_ty, rhs_ty) = self.check_integer_operands(op, lhs, rhs, expected);
                if self.reject_negative_shift_count(op, rhs) {
                    return self.error_type;
                }
                if let Some(result) = self.words_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.pages_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.complex_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) = self.bits_binary(op, lhs_ty, rhs_ty, lhs.span) {
                    return result;
                }
                if let Some(result) =
                    self.bitwise_range_type(op, lhs, rhs, lhs_ty, rhs_ty, expected, lhs.span)
                {
                    result
                } else {
                    self.integer_bin(lhs_ty, rhs_ty, lhs.span)
                }
            }
            // Product glyphs have their own rank/element contracts. They must not
            // fall through to scalar arithmetic when a carrier or shape is unsupported;
            // each product checker owns its admitted symbolic-shape exceptions.
            HirBinOp::Dot => self.check_glyph_dot(op, lhs, rhs),
            HirBinOp::Cross => self.check_glyph_cross(op, lhs, rhs),
            HirBinOp::TensorProduct => self.check_glyph_tensor_product(op, lhs, rhs),
            HirBinOp::Hadamard | HirBinOp::HadamardDiv => self.check_glyph_hadamard(op, lhs, rhs),
        }
    }

    /// Check operands and admission for promoted-exact `≅`/`≇` or fuzzy `≈`/`≉`.
    ///
    /// Decimal constants receive peer context before aggregate and scalar checks.
    /// List/tensor results and supported aggregate fuzzy comparisons take precedence.
    /// Only promoted-exact forms accept cross-precision `instans` here. Fuzzy scalar
    /// forms must reject concrete non-numeric peers explicitly because the shared
    /// equality helper otherwise admits any structurally equal pair.
    ///
    /// A scalar result is `bivalens` even when admission emits diagnostics; delegated
    /// lifting can instead return an aggregate boolean type or `error_type`.
    fn check_approximate_equality_binary(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> TypeId {
        let lhs_ty = self.check_expr(lhs);
        let rhs_ty = match self.check_constant_beside_decimal(rhs, lhs_ty) {
            Some(ty) => ty,
            None => self.check_expr(rhs),
        };
        let lhs_ty = self
            .check_constant_beside_decimal(lhs, rhs_ty)
            .unwrap_or(lhs_ty);
        let rhs_ty = self
            .check_literal_beside_aggregate(rhs, lhs_ty)
            .unwrap_or(rhs_ty);
        let lhs_ty = self
            .check_literal_beside_aggregate(lhs, rhs_ty)
            .unwrap_or(lhs_ty);
        let rhs_ty = self
            .check_literal_beside_numeric_param(rhs, lhs_ty)
            .unwrap_or(rhs_ty);
        let lhs_ty = self
            .check_literal_beside_numeric_param(lhs, rhs_ty)
            .unwrap_or(lhs_ty);
        if let Some(result) = self.check_list_compare(op, lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        if let Some(result) = self.complex_binary(op, lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        if let Some(result) = self.check_tensor_lift_compare(op, lhs, rhs, lhs_ty, rhs_ty) {
            return result;
        }
        if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq)
            && let Some(result) = self.check_approx_aggregate(op, lhs_ty, rhs_ty, lhs.span)
        {
            return result;
        }
        if matches!(op, HirBinOp::ApproxEq | HirBinOp::ApproxNotEq)
            && self.is_instans(lhs_ty)
            && self.is_instans(rhs_ty)
        {
            self.instans_join(lhs_ty, rhs_ty, lhs.span);
            return self.bool_type();
        }
        if !self.word_value_comparison(lhs, lhs_ty, rhs, rhs_ty)
            && !self.policy_float_constant_comparison(lhs, lhs_ty, rhs, rhs_ty)
        {
            // The numeric requirement is the operator's admission law for the
            // fuzzy glyphs only, not a fallback for mixed types: `≈`/`≉` have
            // no MIR primitive (`mir_bin_op` returns None), so a same-typed
            // non-numeric pair (text, bivalens, enum, tuple) must be rejected
            // here rather than fall through to `numeric_value_equality_types`,
            // whose equal-type early return would admit it and defer the
            // failure to MIR validation. `≅`/`≇` lower to `Eq`/`NotEq` and keep
            // whole-value equality on same-typed non-numeric operands.
            let lhs_resolved = self.resolve_inferred_type(lhs_ty);
            let rhs_resolved = self.resolve_inferred_type(rhs_ty);
            let unresolved = self.is_infer(lhs_resolved) || self.is_infer(rhs_resolved);
            if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq)
                && lhs_resolved != self.error_type
                && rhs_resolved != self.error_type
                && !unresolved
                && (!self.is_numeric(lhs_ty) || !self.is_numeric(rhs_ty))
            {
                self.invalid_operand_types(NUMERIC_VALUE_EQUALITY_OPERANDS_REQUIRED, lhs.span);
            } else {
                self.numeric_value_equality_types(lhs_ty, rhs_ty, lhs.span);
            }
        }
        self.bool_type()
    }

    /// Check exact equality and identity operands with expression-sensitive exceptions.
    ///
    /// Bit-word and eligible tensor comparisons run first. Scalar `nihil`, numeric
    /// constant, policy-float literal, and supported word-pair exceptions bypass the
    /// exact-type gate; remaining pairs compare their adjusted field/value carriers.
    /// Returns `bivalens` after scalar diagnostics rather than poisoning the enclosing
    /// condition. Delegated aggregate handlers may return their own recovery type.
    fn check_equality_binary(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> TypeId {
        let (lhs_ty, rhs_ty) = self.check_littera_operands(lhs, rhs, false);
        if let Some(result) = self.words_binary(op, lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        if let Some(result) = self.pages_binary(op, lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        if let Some(result) = self.complex_binary(op, lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        if let Some(result) = self.bits_binary(op, lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        if !matches!(op, HirBinOp::Is | HirBinOp::IsNot)
            && let Some(result) = self.check_tensor_lift_compare(op, lhs, rhs, lhs_ty, rhs_ty)
        {
            return result;
        }
        // Equal unit types still have no values to compare. In particular, two
        // failable in-place word methods must not pass the exact-type gate.
        let lhs_is_vacuum = matches!(
            self.types.get(self.resolve_inferred_type(lhs_ty)),
            Type::Primitive(Primitive::Vacuum)
        );
        let rhs_is_vacuum = matches!(
            self.types.get(self.resolve_inferred_type(rhs_ty)),
            Type::Primitive(Primitive::Vacuum)
        );
        if (lhs_is_vacuum || rhs_is_vacuum)
            && lhs_ty != self.error_type
            && rhs_ty != self.error_type
        {
            self.error_issue(
                SemanticErrorKind::TypeMismatch,
                EQUALITY_EXACT_TYPES_REQUIRED,
                lhs.span,
            );
            return self.bool_type();
        }
        let lhs_is_nil = matches!(
            self.types.get(self.resolve_inferred_type(lhs_ty)),
            Type::Primitive(Primitive::Nihil)
        );
        let rhs_is_nil = matches!(
            self.types.get(self.resolve_inferred_type(rhs_ty)),
            Type::Primitive(Primitive::Nihil)
        );
        if !(lhs_is_nil
            || rhs_is_nil
            || self.equality_constant_exempt(lhs, lhs_ty, rhs, rhs_ty)
            || self.policy_float_constant_comparison(lhs, lhs_ty, rhs, rhs_ty)
            || self.word_pair(lhs, rhs))
        {
            self.exact_equality_types_for_operands(lhs, lhs_ty, rhs, rhs_ty, lhs.span);
        }
        self.bool_type()
    }

    /// Check ordering operands through collection, contract, text, and numeric rules.
    ///
    /// An outer `ignotum` carrier returns `ignotum` before specialized admission.
    /// Bit/list/tensor handlers may return their own result; contract ordering can
    /// rewrite operands, and enum ordering records discriminants by left operand ID.
    /// Scalar `instans`, text, word, and literal exemptions precede `numeric_ordering_bin`.
    /// The final scalar result is boolean even after diagnostics.
    fn check_ordering_binary(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> TypeId {
        let (lhs_ty, rhs_ty) = self.check_littera_operands(lhs, rhs, true);
        let lhs_carrier = self.peel_nominal_aliases(lhs_ty);
        let lhs_carrier = self.types.peel_access_marker(lhs_carrier).1;
        let lhs_carrier = self.peel_nominal_aliases(lhs_carrier);
        let rhs_carrier = self.peel_nominal_aliases(rhs_ty);
        let rhs_carrier = self.types.peel_access_marker(rhs_carrier).1;
        let rhs_carrier = self.peel_nominal_aliases(rhs_carrier);
        if matches!(
            self.types.get(lhs_carrier),
            Type::Primitive(Primitive::Ignotum)
        ) || matches!(
            self.types.get(rhs_carrier),
            Type::Primitive(Primitive::Ignotum)
        ) {
            return self.types.primitive(Primitive::Ignotum);
        }
        if let Some(result) = self.words_binary(op, lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        if let Some(result) = self.pages_binary(op, lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        if let Some(result) = self.complex_binary(op, lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        if let Some(result) = self.bits_binary(op, lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        if let Some(result) = self.check_list_compare(op, lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        if let Some(result) = self.complex_binary(op, lhs_ty, rhs_ty, lhs.span) {
            return result;
        }
        if let Some(result) = self.check_tensor_lift_compare(op, lhs, rhs, lhs_ty, rhs_ty) {
            return result;
        }
        if let Some(result) = self.check_contract_ordering(op, lhs, rhs, lhs_ty, rhs_ty) {
            // Contract and tuple ordering need their own operand adaptation before
            // scalar numeric admission can run.
            return result;
        }
        if let Some(result) = self.check_ordo_order_compare(lhs, lhs_ty, rhs_ty) {
            // Enum order uses declared discriminants rather than declaration positions.
            return result;
        }
        if self.is_instans(lhs_ty) && self.is_instans(rhs_ty) {
            self.instans_join(lhs_ty, rhs_ty, lhs.span);
        } else if (self.is_text(lhs_ty) || self.is_bounded_text(lhs_ty))
            && (self.is_text(rhs_ty) || self.is_bounded_text(rhs_ty))
            || (self.is_ascii(lhs_ty) || self.is_bounded_ascii(lhs_ty))
                && (self.is_ascii(rhs_ty) || self.is_bounded_ascii(rhs_ty))
        {
            // Bounded text keeps its carrier's ordering law; no numeric join is needed.
        } else if self.scalar_ordered_text_bin(lhs, rhs, lhs_ty, rhs_ty, lhs.span) {
            // Scalar Unicode ordering is distinct from lexicographic whole-text ordering.
        } else if self.word_pair(lhs, rhs) {
            // Both sides are values of one `saturating` word, computed
            // exactly: they compare by value.
        } else if self.word_value_comparison(lhs, lhs_ty, rhs, rhs_ty) {
            // This comparison does not store back into the word's overflow family.
        } else if self.policy_float_constant_comparison(lhs, lhs_ty, rhs, rhs_ty) {
            // A float cell beside a written constant: exact values.
        } else {
            self.numeric_ordering_bin(lhs_ty, rhs_ty, lhs.span);
        }
        self.bool_type()
    }

    /// Record integer discriminants for ordering two values of the same `ordo` enum.
    ///
    /// `None` leaves ordinary ordering admission in charge when definitions differ,
    /// metadata is absent, or a member is string-valued. Missing explicit values use
    /// the preceding value plus one with wrapping `i64` arithmetic, starting at zero.
    /// On success, records variant/value rows in `tensor_edge_policies.ordo_order`
    /// under the left operand's analysis-local `HirId` and returns `Some(bivalens)`.
    /// Lowering uses these rows rather than declaration positions. An empty metadata
    /// list records empty rows; this helper does not reject it.
    fn check_ordo_order_compare(
        &mut self,
        lhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> Option<TypeId> {
        let ordo = self.ordo_def(lhs_ty)?;
        if self.ordo_def(rhs_ty) != Some(ordo) {
            return None;
        }
        let facts = self.ordo_members.get(&ordo)?;
        let mut next = 0i64;
        let mut rows = Vec::with_capacity(facts.len());
        for fact in facts {
            let value = match &fact.value {
                Some(radix_hir::HirOrdoValue::Integer(value)) => *value,
                Some(radix_hir::HirOrdoValue::String(_)) => return None,
                None => next,
            };
            next = value.wrapping_add(1);
            rows.push((fact.variant, value));
        }
        self.tensor_edge_policies
            .ordo_order
            .comparisons
            .insert(lhs.id, rows);
        Some(self.bool_type())
    }

    /// Check `⋅` for vector inner products, matrix products, and tensor matmul.
    ///
    /// Equal-width vectors return their shared numeric element. Literal matrix
    /// products return `[lhs_rows, rhs_columns]`; matrix/vector and vector/matrix
    /// products return vectors of the surviving dimension. Matrix/matrix also admits
    /// two-axis symbolic shapes whose stored inner index expressions compare equal;
    /// it does not ask a solver to prove algebraic equivalence of different terms.
    ///
    /// Tensor pairs allocate a result shape hole and delegate rank, contraction,
    /// and batch rules to `tensor_index.rs`, including rank-two by rank-one promotion.
    /// That delegated checker may report errors while this helper still returns the
    /// fresh tensor type. Other local admission failures diagnose the glyph and
    /// return `error_type`. Elements normally require numeric structural equality;
    /// tensor matmul additionally accepts the directed BF16/F32 pair.
    fn check_glyph_dot(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> TypeId {
        let Some((lhs_resolved, rhs_resolved)) = self.glyph_operand_types(op, lhs, rhs) else {
            return self.error_type;
        };
        match (
            self.types.get(lhs_resolved).clone(),
            self.types.get(rhs_resolved).clone(),
        ) {
            (Type::Vector(lhs_elem, lhs_width), Type::Vector(rhs_elem, rhs_width)) => {
                let Some(elem) = self.glyph_numeric_element(op, lhs_elem, rhs_elem, lhs.span)
                else {
                    return self.error_type;
                };
                let Some((lhs_n, rhs_n)) =
                    self.glyph_vector_widths(op, lhs_width, rhs_width, lhs.span)
                else {
                    return self.error_type;
                };
                if lhs_n != rhs_n {
                    self.glyph_invalid_operand(op, GLYPH_INNER_DIM_MISMATCH, lhs.span);
                    return self.error_type;
                }
                elem
            }
            (Type::Tensor(lhs_elem, _), Type::Tensor(rhs_elem, _)) => {
                let Some(elem) =
                    self.glyph_matmul_numeric_element(op, lhs_elem, rhs_elem, lhs.span)
                else {
                    return self.error_type;
                };
                // The glyph wrapper shares matmul shape checks but also admits a
                // rank-two receiver with a rank-one RHS: promote [K] to [K, 1]
                // for contraction and expose [M] as the result. Batched shapes and
                // unsupported ranks remain the delegated checker's responsibility.
                let (result, result_shape) =
                    super::tensor_index::tensor_with_fresh_shape_hole(self, elem);
                super::tensor_index::constrain_glyph_matmul_result_shape(
                    self,
                    lhs_resolved,
                    rhs_resolved,
                    result_shape,
                    lhs.span,
                );
                result
            }
            (Type::Matrix(lhs_elem, lhs_shape), Type::Matrix(rhs_elem, rhs_shape)) => {
                let Some(elem) = self.glyph_numeric_element(op, lhs_elem, rhs_elem, lhs.span)
                else {
                    return self.error_type;
                };
                let (Some((lhs_m, lhs_k)), Some((rhs_k, rhs_p))) = (
                    crate::literal_matrix_shape(lhs_shape, self.types),
                    crate::literal_matrix_shape(rhs_shape, self.types),
                ) else {
                    // A symbolic matrix product need not know literal dimensions:
                    // equal inner index expressions suffice, and the outer terms
                    // can be carried unchanged into the result shape.
                    if let (Some((lhs_rows, lhs_k)), Some((rhs_k, rhs_cols))) = (
                        self.matrix_shape_dims(lhs_shape),
                        self.matrix_shape_dims(rhs_shape),
                    ) && self.types.get_index(lhs_k) == self.types.get_index(rhs_k)
                    {
                        let shape = self
                            .types
                            .intern_index(IndexExpr::Tuple(vec![lhs_rows, rhs_cols]));
                        return self.types.matrix_with_shape(elem, shape);
                    }
                    self.glyph_invalid_operand(op, GLYPH_INNER_DIM_MISMATCH, lhs.span);
                    return self.error_type;
                };
                if lhs_k != rhs_k {
                    self.glyph_invalid_operand(op, GLYPH_INNER_DIM_MISMATCH, lhs.span);
                    return self.error_type;
                }
                self.glyph_matrix_type(elem, lhs_m, rhs_p)
            }
            (Type::Matrix(lhs_elem, lhs_shape), Type::Vector(rhs_elem, rhs_width)) => {
                let Some(elem) = self.glyph_numeric_element(op, lhs_elem, rhs_elem, lhs.span)
                else {
                    return self.error_type;
                };
                let Some((lhs_m, lhs_k)) = crate::literal_matrix_shape(lhs_shape, self.types)
                else {
                    self.glyph_invalid_operand(op, GLYPH_STATIC_SHAPE_REQUIRED, lhs.span);
                    return self.error_type;
                };
                let Some(rhs_n) = crate::literal_vector_width(rhs_width, self.types) else {
                    self.glyph_invalid_operand(op, GLYPH_STATIC_SHAPE_REQUIRED, lhs.span);
                    return self.error_type;
                };
                if lhs_k != rhs_n {
                    self.glyph_invalid_operand(op, GLYPH_INNER_DIM_MISMATCH, lhs.span);
                    return self.error_type;
                }
                self.glyph_vector_type(elem, lhs_m)
            }
            (Type::Vector(lhs_elem, lhs_width), Type::Matrix(rhs_elem, rhs_shape)) => {
                let Some(elem) = self.glyph_numeric_element(op, lhs_elem, rhs_elem, lhs.span)
                else {
                    return self.error_type;
                };
                let Some(lhs_n) = crate::literal_vector_width(lhs_width, self.types) else {
                    self.glyph_invalid_operand(op, GLYPH_STATIC_SHAPE_REQUIRED, lhs.span);
                    return self.error_type;
                };
                let Some((rhs_k, rhs_p)) = crate::literal_matrix_shape(rhs_shape, self.types)
                else {
                    self.glyph_invalid_operand(op, GLYPH_STATIC_SHAPE_REQUIRED, lhs.span);
                    return self.error_type;
                };
                if lhs_n != rhs_k {
                    self.glyph_invalid_operand(op, GLYPH_INNER_DIM_MISMATCH, lhs.span);
                    return self.error_type;
                }
                self.glyph_vector_type(elem, rhs_p)
            }
            _ => {
                self.glyph_invalid_operand(op, GLYPH_OPERANDS_UNSUPPORTED, lhs.span);
                self.error_type
            }
        }
    }

    /// Check `×` for equal numeric element types and two concrete width-three vectors.
    ///
    /// Returns the resolved left vector type. Different widths, equal widths other
    /// than three, unsupported carriers, and element mismatches have distinct glyph
    /// diagnostics and return `error_type`. No tensor or symbolic-width fallback runs.
    fn check_glyph_cross(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> TypeId {
        let Some((lhs_resolved, rhs_resolved)) = self.glyph_operand_types(op, lhs, rhs) else {
            return self.error_type;
        };
        if let (Type::Vector(lhs_elem, lhs_width), Type::Vector(rhs_elem, rhs_width)) = (
            self.types.get(lhs_resolved).clone(),
            self.types.get(rhs_resolved).clone(),
        ) {
            let Some(_) = self.glyph_numeric_element(op, lhs_elem, rhs_elem, lhs.span) else {
                return self.error_type;
            };
            let Some((lhs_n, rhs_n)) = self.glyph_vector_widths(op, lhs_width, rhs_width, lhs.span)
            else {
                return self.error_type;
            };
            if lhs_n != rhs_n {
                self.glyph_invalid_operand(op, GLYPH_CROSS_WIDTH_MISMATCH, lhs.span);
                return self.error_type;
            }
            if lhs_n != 3 {
                self.glyph_invalid_operand(op, GLYPH_CROSS_WIDTH_THREE_REQUIRED, lhs.span);
                return self.error_type;
            }
            lhs_resolved
        } else {
            self.glyph_invalid_operand(op, GLYPH_OPERANDS_UNSUPPORTED, lhs.span);
            self.error_type
        }
    }

    /// Check vector `⊗` vector and construct a matrix with the two operand widths.
    ///
    /// Numeric elements must be structurally equal. Concrete widths use the literal
    /// matrix constructor; otherwise both index terms must be literal or parameter
    /// nodes for a symbolic shape. Unsupported widths or non-vector pairs append a
    /// glyph diagnostic and return `error_type`; matrix/tensor Kronecker products are
    /// not implemented by this rule.
    fn check_glyph_tensor_product(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> TypeId {
        let Some((lhs_resolved, rhs_resolved)) = self.glyph_operand_types(op, lhs, rhs) else {
            return self.error_type;
        };
        if let (Type::Vector(lhs_elem, lhs_width), Type::Vector(rhs_elem, rhs_width)) = (
            self.types.get(lhs_resolved).clone(),
            self.types.get(rhs_resolved).clone(),
        ) {
            let Some(elem) = self.glyph_numeric_element(op, lhs_elem, rhs_elem, lhs.span) else {
                return self.error_type;
            };
            let (lhs_lit, rhs_lit) = (
                crate::literal_vector_width(lhs_width, self.types),
                crate::literal_vector_width(rhs_width, self.types),
            );
            if let (Some(lhs_n), Some(rhs_m)) = (lhs_lit, rhs_lit) {
                return self.glyph_matrix_type(elem, lhs_n, rhs_m);
            }
            // An outer product contracts nothing, so literal/parameter width terms
            // can be carried directly into a symbolic two-axis result.
            if let Some(shape) = self.glyph_symbolic_outer_shape(lhs_width, rhs_width) {
                return self.types.matrix_with_shape(elem, shape);
            }
            self.glyph_invalid_operand(op, GLYPH_STATIC_SHAPE_REQUIRED, lhs.span);
            self.error_type
        } else {
            self.glyph_invalid_operand(op, GLYPH_OPERANDS_UNSUPPORTED, lhs.span);
            self.error_type
        }
    }

    /// Dispatch equal-shape aggregate `+`/`-` before scalar lifting, with the runtime
    /// trailing-suffix exception limited to device tensor `+` on the right operand.
    ///
    /// Resolves aliases/substitutions and peels access markers. Two tensors constrain
    /// their shapes, except for `+` with a runtime identity-equal strict trailing suffix on
    /// the right; two vectors or matrices require equal complete operand types.
    /// `None` means no matching carrier pair, leaving scalar/aggregate lifting to the
    /// caller. `Some(error_type)` means this path rejected its pair, with diagnostics.
    /// There is no implicit broadcasting outside the narrow run-time tensor-add suffix.
    fn check_addita_plus(
        &mut self,
        op: HirBinOp,
        lhs: TypeId,
        rhs: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let lhs_resolved = self.resolve_inferred_type(lhs);
        let rhs_resolved = self.resolve_inferred_type(rhs);
        // An access marker (`copy`, `own`, `ref`, `mut`) is a binding fact, not
        // part of the operand's carrier: peel it so a marked tensor adds like an
        // unmarked one.
        let lhs_resolved = self.types.peel_access_marker(lhs_resolved).1;
        let rhs_resolved = self.types.peel_access_marker(rhs_resolved).1;
        match (
            self.types.get(lhs_resolved).clone(),
            self.types.get(rhs_resolved).clone(),
        ) {
            (Type::Tensor(lhs_elem, lhs_shape), Type::Tensor(rhs_elem, rhs_shape)) => Some(
                self.check_tensor_addita_plus(op, lhs_shape, rhs_shape, lhs_elem, rhs_elem, span),
            ),
            (Type::Vector(lhs_elem, _), Type::Vector(rhs_elem, _)) => {
                Some(self.check_same_shape_addita_plus(
                    op,
                    lhs_resolved,
                    rhs_resolved,
                    lhs_elem,
                    rhs_elem,
                    TENSOR_ARITHMETIC_NUMERIC_ELEMENT_REQUIRED,
                    span,
                ))
            }
            (Type::Matrix(lhs_elem, _), Type::Matrix(rhs_elem, _)) => {
                Some(self.check_same_shape_addita_plus(
                    op,
                    lhs_resolved,
                    rhs_resolved,
                    lhs_elem,
                    rhs_elem,
                    MATRIX_ARITHMETIC_NUMERIC_ELEMENT_REQUIRED,
                    span,
                ))
            }
            _ => None,
        }
    }

    /// Compute a numeric tensor `+`/`-` element, then require equal shapes unless `+` has
    /// an identity-equal, unambiguous run-time suffix on the right.
    ///
    /// Element range arithmetic precedes shape equality so the result describes
    /// computed values, not a store back to the original element width. Returns a
    /// new tensor using the resolved left shape. Non-numeric elements, element-rule
    /// errors, or newly emitted shape diagnostics return `error_type`.
    fn check_tensor_addita_plus(
        &mut self,
        op: HirBinOp,
        lhs_shape: IndexId,
        rhs_shape: IndexId,
        lhs_elem: TypeId,
        rhs_elem: TypeId,
        span: radix_lexer::Span,
    ) -> TypeId {
        if !self.is_tensor_numeric_element(lhs_elem) || !self.is_tensor_numeric_element(rhs_elem) {
            self.invalid_operand_types(TENSOR_ARITHMETIC_NUMERIC_ELEMENT_REQUIRED, span);
            return self.error_type;
        }
        // Compute the element's value range without an implicit store to its old width:
        // two u8 elements can require u16 for addition or i16 for subtraction.
        let elem = self.lift_range_element(op, (lhs_elem, None), (rhs_elem, None), span);
        if self.is_error(elem) {
            return self.error_type;
        }
        // Runtime extent identities support the lane's strict trailing-suffix read. Keep this
        // narrow to addition: subtraction, literal rank extension, prefix shapes, and ambiguous
        // prefix/suffix shapes still require equal complete shapes.
        if self.current_device_function
            && op == HirBinOp::Add
            && self.runtime_identity_suffix(lhs_shape, rhs_shape)
        {
            let shape = self.resolve_index(lhs_shape);
            return self.types.intern(Type::Tensor(elem, shape));
        }
        // Attribute failure to this shape check, not to diagnostics from earlier operands.
        let before = self.errors.len();
        self.constrain_index_equal(lhs_shape, rhs_shape, span);
        if self.errors.len() != before {
            return self.error_type;
        }
        let shape = self.resolve_index(lhs_shape);
        self.types.intern(Type::Tensor(elem, shape))
    }

    /// Whether `rhs` is a strict, unambiguous trailing suffix of `lhs` by axis identity,
    /// with at least one runtime-capable axis. This is the semantic counterpart of the
    /// device elementwise lane's modulo-by-operand-extent read; it does not infer size-one or
    /// literal broadcasting.
    fn runtime_identity_suffix(&mut self, lhs_shape: IndexId, rhs_shape: IndexId) -> bool {
        let lhs_shape = self.canonicalize_index(lhs_shape);
        let rhs_shape = self.canonicalize_index(rhs_shape);
        let (IndexExpr::Tuple(lhs_axes), IndexExpr::Tuple(rhs_axes)) = (
            self.types.get_index(lhs_shape).clone(),
            self.types.get_index(rhs_shape).clone(),
        ) else {
            return false;
        };
        if rhs_axes.is_empty() || rhs_axes.len() >= lhs_axes.len() {
            return false;
        }
        let lhs_axes: Vec<_> = lhs_axes
            .into_iter()
            .map(|axis| {
                let axis = self.canonicalize_index(axis);
                self.types.get_index(axis).clone()
            })
            .collect();
        let rhs_axes: Vec<_> = rhs_axes
            .into_iter()
            .map(|axis| {
                let axis = self.canonicalize_index(axis);
                self.types.get_index(axis).clone()
            })
            .collect();
        let suffix = &lhs_axes[lhs_axes.len() - rhs_axes.len()..];
        if suffix != rhs_axes || lhs_axes.starts_with(&rhs_axes) {
            return false;
        }
        rhs_axes
            .iter()
            .any(|axis| matches!(axis, IndexExpr::Param(_) | IndexExpr::Runtime(_)))
    }

    /// Apply `+`/`-` range arithmetic to structurally equal vector/matrix operands.
    ///
    /// `non_numeric_issue` selects the caller's element diagnostic; otherwise unequal
    /// complete types use the argument-mismatch issue. An unchanged element reuses
    /// the left type. A changed element rebuilds the register with its original extent;
    /// if register extraction unexpectedly fails, the left type is retained. This
    /// helper returns `error_type` after element or operand admission errors.
    #[allow(clippy::too_many_arguments)]
    fn check_same_shape_addita_plus(
        &mut self,
        op: HirBinOp,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        lhs_elem: TypeId,
        rhs_elem: TypeId,
        non_numeric_issue: &'static str,
        span: radix_lexer::Span,
    ) -> TypeId {
        if !self.is_tensor_numeric_element(lhs_elem) || !self.is_tensor_numeric_element(rhs_elem) {
            self.invalid_operand_types(non_numeric_issue, span);
            return self.error_type;
        }
        if !self.types.equals(lhs_ty, rhs_ty) {
            self.invalid_operand_types(ARGUMENT_TYPE_MISMATCH, span);
            return self.error_type;
        }
        // A register operation computes values; only a later store applies the old width.
        let elem = self.lift_range_element(op, (lhs_elem, None), (rhs_elem, None), span);
        if self.is_error(elem) {
            return self.error_type;
        }
        if self.types.equals(elem, lhs_elem) {
            return lhs_ty;
        }
        let Some(register) = self.register_operand(lhs_ty) else {
            return lhs_ty;
        };
        self.register_result(&register, elem)
    }

    /// Check `⊙`/`⊘` with paired aggregate shapes, never scalar broadcasting.
    ///
    /// Vectors/matrices require equal numeric element types and equal concrete
    /// shapes, returning the left carrier. Tensors join compatible numeric elements
    /// and unify shape indices through a fresh result hole. Lists and queues/stacks
    /// delegate their element/capacity rules. Local rejections append diagnostics and
    /// return `error_type`; successful shape construction still requires the outer
    /// checker to inspect diagnostics from constraints.
    fn check_glyph_hadamard(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> TypeId {
        let Some((lhs_resolved, rhs_resolved)) = self.glyph_operand_types(op, lhs, rhs) else {
            return self.error_type;
        };
        match (
            self.types.get(lhs_resolved).clone(),
            self.types.get(rhs_resolved).clone(),
        ) {
            (Type::Vector(lhs_elem, lhs_width), Type::Vector(rhs_elem, rhs_width)) => {
                let Some(_) = self.glyph_numeric_element(op, lhs_elem, rhs_elem, lhs.span) else {
                    return self.error_type;
                };
                let Some((lhs_n, rhs_n)) =
                    self.glyph_vector_widths(op, lhs_width, rhs_width, lhs.span)
                else {
                    return self.error_type;
                };
                self.glyph_same_shape_result(op, lhs_resolved, lhs_n == rhs_n, lhs.span)
            }
            (Type::Matrix(lhs_elem, lhs_shape), Type::Matrix(rhs_elem, rhs_shape)) => {
                let Some(_) = self.glyph_numeric_element(op, lhs_elem, rhs_elem, lhs.span) else {
                    return self.error_type;
                };
                let Some((lhs_rows, lhs_cols)) = crate::literal_matrix_shape(lhs_shape, self.types)
                else {
                    self.glyph_invalid_operand(op, GLYPH_STATIC_SHAPE_REQUIRED, lhs.span);
                    return self.error_type;
                };
                let Some((rhs_rows, rhs_cols)) = crate::literal_matrix_shape(rhs_shape, self.types)
                else {
                    self.glyph_invalid_operand(op, GLYPH_STATIC_SHAPE_REQUIRED, lhs.span);
                    return self.error_type;
                };
                self.glyph_same_shape_result(
                    op,
                    lhs_resolved,
                    (lhs_rows, lhs_cols) == (rhs_rows, rhs_cols),
                    lhs.span,
                )
            }
            (Type::Tensor(lhs_elem, lhs_shape), Type::Tensor(rhs_elem, rhs_shape)) => {
                let Some(elem) = self.glyph_tensor_element(op, lhs_elem, rhs_elem, lhs.span) else {
                    return self.error_type;
                };
                // Symbolic tuple shapes and whole-shape params unify exactly;
                // only an explicit expanded view may repair a shape mismatch.
                let (result, result_shape) =
                    super::tensor_index::tensor_with_fresh_shape_hole(self, elem);
                let lhs_shape = self.resolve_index(lhs_shape);
                let rhs_shape = self.resolve_index(rhs_shape);
                let mut unifier = self.index_infer.unifier(self.types);
                if let Ok(merged) = unifier.unify(lhs_shape, rhs_shape) {
                    self.constrain_index_equal(result_shape, merged, lhs.span);
                    result
                } else {
                    self.glyph_invalid_operand(op, GLYPH_HADAMARD_SHAPES_MISMATCH, lhs.span);
                    self.error_type
                }
            }
            (
                Type::Array(..) | Type::BoundedArray { .. } | Type::RangedArray { .. },
                Type::Array(..) | Type::BoundedArray { .. } | Type::RangedArray { .. },
            ) => self
                .check_list_hadamard(op, lhs_resolved, rhs_resolved, lhs.span)
                .unwrap_or(self.error_type),
            _ => self.check_glyph_hadamard_fallback(op, lhs_resolved, rhs_resolved, lhs.span),
        }
    }

    /// `⊙`/`⊘` outside the vector/matrix/tensor arms: a queue/stack pair
    /// takes the elementwise result; everything else reports the aggregate
    /// scalar peer when one side is an aggregate and the other numeric, or
    /// the unsupported-operand diagnostic.
    fn check_glyph_hadamard_fallback(
        &mut self,
        op: HirBinOp,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        span: radix_lexer::Span,
    ) -> TypeId {
        if let Some(result) = self.check_queue_stack_hadamard(op, lhs_ty, rhs_ty, span) {
            return result;
        }
        let kinds = (
            self.glyph_aggregate_kind(lhs_ty),
            self.glyph_aggregate_kind(rhs_ty),
        );
        let scalar_peer = match kinds {
            (Some(kind), None) if self.is_numeric_scalar(rhs_ty) => Some(kind),
            (None, Some(kind)) if self.is_numeric_scalar(lhs_ty) => Some(kind),
            _ => None,
        };
        match scalar_peer {
            Some(kind) => self.invalid_operand_types_with_args(
                GLYPH_SCALAR_OPERAND,
                span,
                &[
                    ("op", op.glyph_spelling().unwrap_or("?").to_owned()),
                    ("kind", kind.to_owned()),
                ],
            ),
            None => self.glyph_invalid_operand(op, GLYPH_OPERANDS_UNSUPPORTED, span),
        }
        self.error_type
    }

    /// Check glyph operands and expose value carriers with access markers removed.
    ///
    /// Applied aliases expand through `value_carrier_type`. `None` means an operand
    /// already has an error type or a monomorphic hole remains; the latter appends an
    /// unsupported-operand diagnostic. Does not itself prove concrete ranks, shapes,
    /// or numeric elements, which each product rule checks separately.
    fn glyph_operand_types(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> Option<(TypeId, TypeId)> {
        let lhs_ty = self.check_expr(lhs);
        let rhs_ty = self.check_expr(rhs);
        if self.is_error(lhs_ty) || self.is_error(rhs_ty) {
            return None;
        }
        // Applied aliases describe the same value shape as their expanded carrier.
        // Acquisition markers also do not change a product's rank or element shape,
        // so remove them only after expanding the carrier.
        let lhs_resolved = self.value_carrier_type(lhs_ty);
        let rhs_resolved = self.value_carrier_type(rhs_ty);
        let (_, lhs_resolved) = self.types.peel_access_marker(lhs_resolved);
        let (_, rhs_resolved) = self.types.peel_access_marker(rhs_resolved);
        if self.is_infer(lhs_resolved) || self.is_infer(rhs_resolved) {
            self.glyph_invalid_operand(op, GLYPH_OPERANDS_UNSUPPORTED, lhs.span);
            return None;
        }
        Some((lhs_resolved, rhs_resolved))
    }

    /// Choose tensor matmul's numeric element, with a directed BF16/F32 exception.
    ///
    /// Both elements must be tensor-numeric. For `Dot` only, effective BF16 on the
    /// left and F32 on the right return the right element ID, without checking packed
    /// storage here. All other pairs use strict structural element equality.
    /// `None` means rejection with a numeric-element or element-mismatch diagnostic.
    fn glyph_matmul_numeric_element(
        &mut self,
        op: HirBinOp,
        lhs_elem: TypeId,
        rhs_elem: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !self.is_tensor_numeric_element(lhs_elem) || !self.is_tensor_numeric_element(rhs_elem) {
            self.glyph_invalid_operand(op, GLYPH_OP_NUMERIC_ELEMENT_REQUIRED, span);
            return None;
        }
        let mixed_bf16_f32 = op == HirBinOp::Dot
            && matches!(
                (
                    crate::numeric_width::effective_width(self.types, lhs_elem),
                    crate::numeric_width::effective_width(self.types, rhs_elem),
                ),
                (
                    Some(crate::numeric_width::NumericWidth::BF16),
                    Some(crate::numeric_width::NumericWidth::F32),
                )
            );
        if mixed_bf16_f32 {
            return Some(rhs_elem);
        }
        self.glyph_numeric_element(op, lhs_elem, rhs_elem, span)
    }

    /// Return the left element if both are tensor-numeric and structurally equal.
    ///
    /// `None` means a numeric-element or element-mismatch diagnostic was appended.
    /// This does not bind unknown elements or apply scalar widening.
    fn glyph_numeric_element(
        &mut self,
        op: HirBinOp,
        lhs_elem: TypeId,
        rhs_elem: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !self.is_tensor_numeric_element(lhs_elem) || !self.is_tensor_numeric_element(rhs_elem) {
            self.glyph_invalid_operand(op, GLYPH_OP_NUMERIC_ELEMENT_REQUIRED, span);
            return None;
        }
        if !self.types.equals(lhs_elem, rhs_elem) {
            self.glyph_invalid_operand(op, GLYPH_ELEMENT_TYPE_MISMATCH, span);
            return None;
        }
        Some(lhs_elem)
    }

    /// Choose tensor Hadamard elements while keeping vector/matrix rules strict.
    ///
    /// Tensor-numeric identical elements are reused. Other peers must share a numeric
    /// primitive and decimal/non-decimal category before `lift_join_element` chooses
    /// a value type. `None` means rejection with a local glyph diagnostic or an error
    /// from the lifted numeric join. Overflow-family checks remain with that join.
    fn glyph_tensor_element(
        &mut self,
        op: HirBinOp,
        lhs_elem: TypeId,
        rhs_elem: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !self.is_tensor_numeric_element(lhs_elem) || !self.is_tensor_numeric_element(rhs_elem) {
            self.glyph_invalid_operand(op, GLYPH_OP_NUMERIC_ELEMENT_REQUIRED, span);
            return None;
        }
        if self.types.equals(lhs_elem, rhs_elem) {
            return Some(lhs_elem);
        }
        let one_family = matches!(
            (self.numeric_shape(lhs_elem), self.numeric_shape(rhs_elem)),
            (Some(l), Some(r)) if l.prim == r.prim && l.is_decimal() == r.is_decimal()
        );
        if !one_family {
            self.glyph_invalid_operand(op, GLYPH_ELEMENT_TYPE_MISMATCH, span);
            return None;
        }
        let joined = self.lift_join_element((lhs_elem, None), (rhs_elem, None), span);
        (!self.is_error(joined)).then_some(joined)
    }

    /// Extract both vector widths as compile-time values representable by `u8`.
    ///
    /// Uses `literal_vector_width`, which can evaluate supported constant expressions.
    /// `None` appends a static-shape diagnostic if either extraction fails, including
    /// symbolic/runtime widths or values outside the representable range. Zero can
    /// pass this extraction; positive dimensions and target-supported lane counts are
    /// not established by this query.
    fn glyph_vector_widths(
        &mut self,
        op: HirBinOp,
        lhs: crate::IndexId,
        rhs: crate::IndexId,
        span: radix_lexer::Span,
    ) -> Option<(u8, u8)> {
        let (Some(lhs_n), Some(rhs_n)) = (
            crate::literal_vector_width(lhs, self.types),
            crate::literal_vector_width(rhs, self.types),
        ) else {
            self.glyph_invalid_operand(op, GLYPH_STATIC_SHAPE_REQUIRED, span);
            return None;
        };
        Some((lhs_n, rhs_n))
    }

    /// Reuse an operand type for equal Hadamard shapes or diagnose their mismatch.
    ///
    /// The caller supplies a previously checked shape comparison; `false` appends the
    /// glyph-specific shape issue and returns `error_type`.
    fn glyph_same_shape_result(
        &mut self,
        op: HirBinOp,
        operand: TypeId,
        identical: bool,
        span: radix_lexer::Span,
    ) -> TypeId {
        if identical {
            operand
        } else {
            self.glyph_invalid_operand(op, GLYPH_HADAMARD_SHAPES_MISMATCH, span);
            self.error_type
        }
    }

    /// Intern a vector result with a literal width in the checker's index arena.
    ///
    /// The caller has already established element admissibility and dimension rules.
    fn glyph_vector_type(&mut self, elem: TypeId, width: u8) -> TypeId {
        let width = self
            .types
            .intern_index(IndexExpr::Literal(u64::from(width)));
        self.types.vector_with_width(elem, width)
    }

    /// Build `[lhs_width, rhs_width]` for a symbolic outer product.
    ///
    /// Both indices must be direct literal or parameter nodes. `None` emits no
    /// diagnostic and leaves static-shape rejection to the caller; this path does not
    /// accept affine terms merely because other width helpers can evaluate them.
    fn glyph_symbolic_outer_shape(
        &mut self,
        lhs_width: crate::IndexId,
        rhs_width: crate::IndexId,
    ) -> Option<crate::IndexId> {
        let glyph_static =
            |expr: &IndexExpr| matches!(expr, IndexExpr::Literal(_) | IndexExpr::Param(_));
        if !glyph_static(self.types.get_index(lhs_width))
            || !glyph_static(self.types.get_index(rhs_width))
        {
            return None;
        }
        Some(
            self.types
                .intern_index(IndexExpr::Tuple(vec![lhs_width, rhs_width])),
        )
    }

    /// Extract two raw dimension IDs from an exactly two-element index tuple.
    ///
    /// `None` means another shape form or arity. No dimension evaluation, inference
    /// resolution, or literal/parameter restriction is performed here.
    fn matrix_shape_dims(
        &self,
        index_id: radix_types::IndexId,
    ) -> Option<(radix_types::IndexId, radix_types::IndexId)> {
        let IndexExpr::Tuple(dims) = self.types.get_index(index_id) else {
            return None;
        };
        let [rows, columns] = dims.as_slice() else {
            return None;
        };
        Some((*rows, *columns))
    }

    /// Intern a matrix result with literal rows/columns in the shared index arena.
    ///
    /// The caller has already checked element and contraction rules; this only
    /// constructs the result carrier and its two-axis tuple.
    fn glyph_matrix_type(&mut self, elem: TypeId, rows: u8, columns: u8) -> TypeId {
        let rows = self.types.intern_index(IndexExpr::Literal(u64::from(rows)));
        let columns = self
            .types
            .intern_index(IndexExpr::Literal(u64::from(columns)));
        let shape = self
            .types
            .intern_index(IndexExpr::Tuple(vec![rows, columns]));
        self.types.matrix_with_shape(elem, shape)
    }

    /// Append an invalid-operand issue with the glyph spelling as the `op` argument.
    ///
    /// Uses `?` for a non-glyph operator; callers normally pass a product glyph.
    fn glyph_invalid_operand(
        &mut self,
        op: HirBinOp,
        issue: &'static str,
        span: radix_lexer::Span,
    ) {
        self.invalid_operand_types_with_args(
            issue,
            span,
            &[("op", op.glyph_spelling().unwrap_or("?").to_owned())],
        );
    }

    /// Check bitwise/shift operands before bit-word and integer-range admission.
    ///
    /// Host integer constants remain exact where possible, while typed peers can
    /// shape literals. Bit-word peers shape non-shift literals to their bit width;
    /// a bit-word shift count instead remains an integer, not another bit word.
    /// Device functions use the ordinary literal/peer path. `expected` is optional
    /// context, and the returned pair can carry diagnostics or error types.
    fn check_integer_operands(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> (TypeId, TypeId) {
        // A shift count is an integer of any width, never a `bN`.
        let shift = matches!(op, HirBinOp::Shl | HirBinOp::Shr);
        if !self.current_device_function {
            match (
                integer_range::is_const_int(lhs),
                integer_range::is_const_int(rhs),
            ) {
                (true, true) if !self.const_pair_is_legacy(expected) => {
                    return (self.check_const_operand(lhs), self.check_const_operand(rhs));
                }
                (true, false) => {
                    let rhs_ty = self.check_expr(rhs);
                    if !shift && let Some(lhs_ty) = self.bits_peer_literal(lhs, rhs_ty) {
                        return (lhs_ty, rhs_ty);
                    }
                    return (self.check_const_beside(lhs, rhs_ty, expected), rhs_ty);
                }
                (false, true) => {
                    let lhs_ty = self.check_expr(lhs);
                    if self.bits_key_of(lhs_ty).is_some() {
                        if shift {
                            return (lhs_ty, self.check_expr(rhs));
                        }
                        if let Some(rhs_ty) = self.bits_peer_literal(rhs, lhs_ty) {
                            return (lhs_ty, rhs_ty);
                        }
                    }
                    return (lhs_ty, self.check_const_beside(rhs, lhs_ty, expected));
                }
                _ => {}
            }
        }
        if is_numeric_literal(lhs) && !is_numeric_literal(rhs) {
            let rhs_ty = self.check_expr(rhs);
            if !shift && let Some(lhs_ty) = self.bits_peer_literal(lhs, rhs_ty) {
                return (lhs_ty, rhs_ty);
            }
            let lhs_ty = if self
                .integer_shape(self.resolve_inferred_type(rhs_ty))
                .is_some()
            {
                self.check_expr_with_expected(lhs, Some(rhs_ty))
            } else {
                self.check_expr(lhs)
            };
            return (lhs_ty, rhs_ty);
        }

        let lhs_ty = self.check_expr(lhs);
        if !shift && let Some(rhs_ty) = self.bits_peer_literal(rhs, lhs_ty) {
            return (lhs_ty, rhs_ty);
        }
        let rhs_ty = if is_numeric_literal(rhs)
            && self
                .integer_shape(self.resolve_inferred_type(lhs_ty))
                .is_some()
        {
            self.check_expr_with_expected(rhs, Some(lhs_ty))
        } else {
            self.check_expr(rhs)
        };
        (lhs_ty, rhs_ty)
    }

    /// Check optional defaulting without confusing absence with call failure.
    ///
    /// A direct failable call with non-optional, non-`nihil` success is diagnosed
    /// before tensor or scalar defaulting; coalescing does not handle its alternate-exit channel.
    /// Tensor coalescing delegates to the lifting rules. For `Option<T>`, an optional
    /// fallback keeps `Option<T>`, `nihil` keeps it optional, and a concrete fallback
    /// checked against `T` produces `T`. A `nihil` left side takes the fallback type;
    /// other pairs use `common_type_with_consts`.
    ///
    /// Diagnostics can accompany a retained result type, including a fallback mismatch.
    /// The right side is checked for types even though runtime defaulting is conditional.
    fn check_coalesce(&mut self, lhs: &mut HirExpression, rhs: &mut HirExpression) -> TypeId {
        let failable_before = self.failable_calls_checked;
        let lhs_ty = self.check_expr(lhs);
        // `vel`/`coalesce` supplies a value for an absent (`T ∪ none`) operand.
        // A failable call whose success type is not optional fails through its
        // `⇥` channel, which the optional default never handles: `⊥` does.
        if self.failable_calls_checked > failable_before
            && matches!(
                lhs.kind,
                HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..)
            )
            && !matches!(
                self.types.get(self.resolve_inferred_type(lhs_ty)),
                Type::Option(_) | Type::Primitive(Primitive::Nihil)
            )
            && self.resolve_inferred_type(lhs_ty) != self.error_type
        {
            self.invalid_operand_types(ISSUE_COALESCE_ON_FAILABLE_CALL, lhs.span);
        }
        if let Some(result) = self.refuse_plain_tensor_coalesce(lhs_ty, lhs.span, rhs) {
            return result;
        }
        let lhs_kind = self.types.get(self.resolve_inferred_type(lhs_ty)).clone();
        match lhs_kind {
            Type::Option(inner) => {
                let rhs_ty = if is_numeric_literal(rhs) {
                    self.check_expr_with_expected(rhs, Some(inner))
                } else {
                    self.check_expr(rhs)
                };
                match self.types.get(self.resolve_inferred_type(rhs_ty)).clone() {
                    Type::Option(rhs_inner) => {
                        self.unify_assign_issue(
                            rhs_inner,
                            inner,
                            rhs.span,
                            COALESCE_FALLBACK_TYPE_MISMATCH,
                        );
                        self.types.option(inner)
                    }
                    Type::Primitive(Primitive::Nihil) => self.types.option(inner),
                    _ => {
                        self.unify_assign_issue(
                            rhs_ty,
                            inner,
                            rhs.span,
                            COALESCE_FALLBACK_TYPE_MISMATCH,
                        );
                        inner
                    }
                }
            }
            Type::Primitive(Primitive::Nihil) => self.check_expr(rhs),
            _ => {
                let rhs_ty = self.check_expr(rhs);
                self.common_type_with_consts(
                    (lhs_ty, None),
                    (rhs_ty, Self::const_join_range(rhs)),
                    lhs.span,
                )
            }
        }
    }
}

impl TypeChecker<'_> {
    /// Resolve `∈`/`∉` from the right operand's static carrier.
    ///
    /// The caller supplies a membership operator and mutable resolved-HIR operands.
    /// Both operands are checked first. An `intervallum` selects `InRange`/`NotInRange`
    /// and uses range admission; other carriers select `Between`/`NotBetween` and use
    /// `check_membership_rhs`. Negation is preserved even when rechecking a node whose
    /// operator was already resolved. This prevents lowering from having to guess
    /// whether membership means range or collection containment.
    /// Always returns `bivalens`, including after operand diagnostics. The four
    /// membership variants are the caller's precondition, not checked here: another
    /// operator would also be overwritten as non-negated membership.
    ///
    /// # Errors
    ///
    /// Range-bound or collection/key incompatibility is reported through diagnostics,
    /// not the result type. The operator remains rewritten even after a rejection.
    pub(super) fn check_membership(
        &mut self,
        op: &mut HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> TypeId {
        let negated = matches!(*op, HirBinOp::NotBetween | HirBinOp::NotInRange);
        let lhs_ty = self.check_expr(lhs);
        let rhs_ty = self.check_expr(rhs);
        if let Some(bound) = self.intervallum_bound_type(rhs_ty) {
            *op = if negated {
                HirBinOp::NotInRange
            } else {
                HirBinOp::InRange
            };
            self.check_range_membership_operand(lhs_ty, bound, lhs.span);
        } else {
            *op = if negated {
                HirBinOp::NotBetween
            } else {
                HirBinOp::Between
            };
            self.check_membership_rhs(lhs, rhs_ty, lhs.span, rhs.span);
        }
        self.bool_type()
    }

    /// Validate collection membership against a known element or key type.
    ///
    /// IDs and spans belong to this analysis. After resolving aliases/substitutions
    /// and peeling an access marker, lists (including bounded/ranged forms), sets,
    /// maps, and ledgers are admitted. Maps and ledgers test keys, not values. The
    /// left type is assignment-unified with that element/key and diagnosed at the
    /// left span on mismatch.
    ///
    /// Probe the right carrier or its immediate element/key before unification so a
    /// left operand cannot supply the missing type of an empty collection. Inference,
    /// union, and marker holes are diagnosed as unresolved; an outer error type also
    /// counts as unresolved, but an error element/key is left to earlier diagnostics.
    /// This probe is not a recursive search for holes in nested types.
    ///
    /// A checked integer member narrower than an integer element/key is retyped to the
    /// slot before unification (`widen_narrow_integer_member`), so the member HIR leaves
    /// this analysis at the collection's carrier.
    ///
    /// # Errors
    ///
    /// Text carriers (bounded or not) use `membership_over_text`; other unsupported
    /// carriers use `membership_requires_collection`. Unresolved probed types use
    /// `membership_operand_unresolved`. Right-side rejections append a `TypeMismatch`
    /// issue at `rhs_span` with the original right type as `found`; element/key
    /// unification diagnoses at `lhs_span`. No success flag is returned; apart from the
    /// narrowed-integer widening, no source expression is rewritten by this helper.
    pub(super) fn check_membership_rhs(
        &mut self,
        lhs: &mut HirExpression,
        rhs_ty: TypeId,
        lhs_span: radix_lexer::Span,
        rhs_span: radix_lexer::Span,
    ) {
        let lhs_ty = lhs.ty.unwrap_or(self.error_type);
        let (_, payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(rhs_ty));
        let payload = self.resolve_inferred_type(payload);
        let shape = self.types.get(payload).clone();
        let probed = match &shape {
            Type::Array(elem)
            | Type::Set(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. } => Some(*elem),
            Type::Map(key, _) | Type::Ledger(key, _) => Some(*key),
            _ => None,
        };
        let unresolved = match probed {
            // The unresolved probe must precede unification: the candidate element
            // must not infer the collection's missing element/key type from membership.
            Some(probed) => self.is_unresolved_membership_type(probed, false),
            None => self.is_unresolved_membership_type(payload, true),
        };
        if unresolved {
            self.reject_membership_operand(MEMBERSHIP_OPERAND_UNRESOLVED, rhs_ty, rhs_span);
            return;
        }
        match shape {
            Type::Array(elem)
            | Type::Set(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. } => {
                let lhs_ty = self.widen_narrow_integer_member(lhs, lhs_ty, elem);
                self.unify_assign_issue(lhs_ty, elem, lhs_span, MEMBERSHIP_OPERAND_TYPE_MISMATCH);
            }
            Type::Map(key, _) | Type::Ledger(key, _) => {
                let lhs_ty = self.widen_narrow_integer_member(lhs, lhs_ty, key);
                self.unify_assign_issue(lhs_ty, key, lhs_span, MEMBERSHIP_OPERAND_TYPE_MISMATCH);
            }
            Type::Primitive(Primitive::Textus | Primitive::Ascii)
            | Type::BoundedTextus { .. }
            | Type::BoundedAscii { .. } => {
                // Text containment uses a method, not collection membership.
                self.reject_membership_operand(MEMBERSHIP_OVER_TEXT, rhs_ty, rhs_span);
            }
            _ => self.reject_membership_operand(MEMBERSHIP_REQUIRES_COLLECTION, rhs_ty, rhs_span),
        }
    }

    /// Retype a narrowed integer member to the collection's integer element or key slot.
    ///
    /// The range rule types integer expressions such as `seed % 400009` at their smallest
    /// width, while a collection's membership call is built at the element carrier, so a
    /// plain same-family integer member narrower than an integer slot is retyped to the
    /// slot when the widening is lossless. Assignment already admits that pair, and the
    /// member HIR then carries the slot type, so lowering and every backend read the
    /// carrier the collection stores. Float and decimal slots, policy-family members,
    /// and non-lossless crossings keep the authored type and are diagnosed by the
    /// unification below. Sets the member's checked type to the slot and returns the
    /// type to unify: the slot when retyped, otherwise the supplied `lhs_ty`.
    fn widen_narrow_integer_member(
        &mut self,
        lhs: &mut HirExpression,
        lhs_ty: TypeId,
        slot: TypeId,
    ) -> TypeId {
        let member = self
            .types
            .peel_access_marker(self.resolve_inferred_type(lhs_ty))
            .1;
        let slot_resolved = self
            .types
            .peel_access_marker(self.resolve_inferred_type(slot))
            .1;
        let (Some(member_shape), Some(slot_shape)) = (
            self.numeric_shape(member),
            self.numeric_shape(slot_resolved),
        ) else {
            return lhs_ty;
        };
        let (Some(mw), Some(sw)) = (member_shape.width, slot_shape.width) else {
            return lhs_ty;
        };
        if member_shape.prim != Primitive::Numerus
            || slot_shape.prim != Primitive::Numerus
            || member_shape.family != slot_shape.family
            || mw == sw
            || !NumericWidth::is_widening_assignable(mw, sw)
        {
            return lhs_ty;
        }
        lhs.ty = Some(slot);
        slot
    }

    /// Report a rejected membership right operand with its type as `found`.
    fn reject_membership_operand(
        &mut self,
        issue: &'static str,
        rhs_ty: TypeId,
        span: radix_lexer::Span,
    ) {
        let found = self.format_type_for_diagnostic(rhs_ty);
        self.error_issue_with_args(
            SemanticErrorKind::TypeMismatch,
            issue,
            span,
            &[("found", found)],
        );
    }

    /// Whether a membership right operand (or its element or key type) is an
    /// unresolved inference state rather than a type. `error_counts` adds the
    /// error type, which only the right operand itself reports.
    fn is_unresolved_membership_type(&self, ty: TypeId, error_counts: bool) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(resolved) {
            Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. } => true,
            Type::Error => error_counts,
            _ => false,
        }
    }
}

/// Recognize written integer/floating literals, including repeated unary negation.
///
/// Does not evaluate constant expressions or treat an ascription, conversion, path,
/// or other wrapper as a literal. Used for contextual typing, not constant folding.
pub(super) fn is_numeric_literal(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(
            HirLiteral::Int(_)
            | HirLiteral::BigInt(_)
            | HirLiteral::Float(_)
            | HirLiteral::FloatText { .. },
        ) => true,
        // A negated literal (`-1.0`) is still a literal for propagation purposes.
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => is_numeric_literal(inner),
        _ => false,
    }
}

/// The value of a written float literal, folded through a leading minus.
///
/// `None` means the expression is not a syntactic float literal; infinite and NaN
/// literals reach the caller as values. Used only to decide whether a literal fits a
/// float element, not for general constant folding.
fn static_float_literal_value(expr: &HirExpression) -> Option<f64> {
    match &expr.kind {
        HirExpressionKind::Literal(
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. },
        ) => Some(*value),
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => match &inner.kind {
            HirExpressionKind::Literal(
                HirLiteral::Float(value) | HirLiteral::FloatText { value, .. },
            ) => Some(-*value),
            _ => None,
        },
        _ => None,
    }
}

// Scalar and lifted paths share these issue keys to report the same failed contract.
const NUMERIC_OPERANDS_REQUIRED: &str = "numeric_operands_required";
const TENSOR_MULTIPLY_REQUIRES_GLYPH: &str = "tensor_multiply_requires_glyph";
/// Diagnostic issue for scalar arithmetic peers that cannot share the required representation.
///
/// Shared by operand inference and arithmetic admission; the spelling is a catalog
/// key, not rendered prose. More specific family diagnostics can take precedence.
pub(super) const NUMERIC_ARITHMETIC_OPERANDS_IDENTICAL: &str =
    "numeric_arithmetic_operands_identical";
/// Diagnostic issue for a device body refusing implicit float widening into `f64`.
pub(super) const KERNEL_FLOAT_WIDENING_REQUIRES_CONVERSION: &str =
    "kernel_float_widening_requires_conversion";
/// Diagnostic issue for an incompatible modular-word peer when no higher-priority family applies.
pub(super) const MODULAR_WORD_FAMILY_MISMATCH: &str = "modular_word_family_mismatch";
/// Diagnostic issue selected for incompatible peers involving a saturating integer word.
pub(super) const SATURATING_WORD_FAMILY_MISMATCH: &str = "saturating_word_family_mismatch";
/// Diagnostic issue for incompatible policy-float widths, families, or value origins.
///
/// Policy-float involvement takes precedence over integer-family mismatch issues.
pub(super) const POLICY_FLOAT_FAMILY_MISMATCH: &str = "policy_float_family_mismatch";

/// Test whether either already-classified operand is a bare `f64` float value.
fn float_f64_shape(lhs: NumericShape, rhs: NumericShape) -> bool {
    [lhs, rhs]
        .iter()
        .any(|shape| shape.prim == Primitive::Fractus && shape.width == Some(NumericWidth::F64))
}

/// Test whether one plain width is `u64` while the other is a signed integer.
fn u64_signed_width_pair(lhs: NumericWidth, rhs: NumericWidth) -> bool {
    (lhs == NumericWidth::U64 && rhs.is_signed_int())
        || (rhs == NumericWidth::U64 && lhs.is_signed_int())
}

/// Test whether either already-classified operand is a policy-float cell.
fn either_policy(lhs: NumericShape, rhs: NumericShape) -> bool {
    [lhs, rhs]
        .iter()
        .any(|shape| matches!(shape.family, IntFamily::Policy(_)))
}

/// Choose a family-mismatch catalog key, preferring policy floats, then saturating words.
///
/// Missing shapes contribute no family. With no recognized priority family this
/// returns the modular issue, so callers must already have established a mismatch.
fn family_mismatch_issue(lhs: Option<NumericShape>, rhs: Option<NumericShape>) -> &'static str {
    if [lhs, rhs]
        .into_iter()
        .flatten()
        .any(|shape| matches!(shape.family, IntFamily::FloatParam(_)))
    {
        return NUMERIC_ARITHMETIC_OPERANDS_IDENTICAL;
    }
    if [lhs, rhs]
        .into_iter()
        .flatten()
        .any(|shape| matches!(shape.family, IntFamily::Policy(_)))
    {
        return POLICY_FLOAT_FAMILY_MISMATCH;
    }
    let saturating = [lhs, rhs]
        .into_iter()
        .flatten()
        .any(|shape| shape.family == IntFamily::Saturating);
    if saturating {
        SATURATING_WORD_FAMILY_MISMATCH
    } else {
        MODULAR_WORD_FAMILY_MISMATCH
    }
}
// Glyph admission issues carry `op` so diagnostics identify the rejected product
// independently of localized prose. Other constants below name scalar/store issues.
const GLYPH_OPERANDS_UNSUPPORTED: &str = "glyph_operands_unsupported";
/// `⊙`/`⊘` with an aggregate on one side and a scalar on the other.
const GLYPH_SCALAR_OPERAND: &str = "glyph_scalar_operand";
const GLYPH_STATIC_SHAPE_REQUIRED: &str = "glyph_static_shape_required";
const GLYPH_OP_NUMERIC_ELEMENT_REQUIRED: &str = "glyph_op_numeric_element_required";
const GLYPH_ELEMENT_TYPE_MISMATCH: &str = "glyph_element_type_mismatch";
const GLYPH_INNER_DIM_MISMATCH: &str = "glyph_inner_dim_mismatch";
const GLYPH_CROSS_WIDTH_MISMATCH: &str = "glyph_cross_width_mismatch";
const GLYPH_CROSS_WIDTH_THREE_REQUIRED: &str = "glyph_cross_width_three_required";
const GLYPH_HADAMARD_SHAPES_MISMATCH: &str = "glyph_hadamard_shapes_mismatch";
const EQUALITY_EXACT_TYPES_REQUIRED: &str = "equality_exact_types_required";
const COMMON_TYPE_MISMATCH: &str = "common_type_mismatch";
const ASSIGNMENT_TYPE_MISMATCH: &str = "assignment_type_mismatch";
const MEMBERSHIP_OPERAND_TYPE_MISMATCH: &str = "membership_operand_type_mismatch";
const MEMBERSHIP_REQUIRES_COLLECTION: &str = "membership_requires_collection";
const MEMBERSHIP_OPERAND_UNRESOLVED: &str = "membership_operand_unresolved";
const MEMBERSHIP_OVER_TEXT: &str = "membership_over_text";
const COALESCE_FALLBACK_TYPE_MISMATCH: &str = "coalesce_fallback_type_mismatch";
const ISSUE_COALESCE_ON_FAILABLE_CALL: &str = "coalesce_on_failable_call";
const BOOLEAN_OPERANDS_REQUIRED: &str = "boolean_operands_required";
const INTEGER_OPERANDS_REQUIRED: &str = "integer_operands_required";
const SAME_WIDTH_INTEGER_OPERANDS_REQUIRED: &str = "same_width_integer_operands_required";
const POSTFIX_INC_DEC_NUMBER_OPERAND: &str = "postfix_inc_dec_numerus_operand";
const NUMERIC_OPERAND_REQUIRED: &str = "numeric_operand_required";
/// Unary `-` on an `unsigned U` generic value: no instance has negative values.
const UNSIGNED_PARAM_NEGATION_REFUSED: &str = "unsigned_param_negation_refused";
/// `÷` on a `signed I` / `unsigned U` value: its float result width depends on the instance.
const INTEGER_PARAM_TRUE_DIVISION_REFUSED: &str = "integer_param_true_division_refused";
const BOOLEAN_OPERAND_REQUIRED: &str = "boolean_operand_required";
const INTEGER_OPERAND_REQUIRED: &str = "integer_operand_required";
const STRING_OPERANDS_REQUIRED: &str = "string_operands_required";
const NUMERIC_LIST_OPERATOR_LAW: &str = "numeric_lista_operator_law";
const NUMERIC_QUEUE_STACK_OPERATOR_LAW: &str = "numeric_queue_stack_operator_law";
const TENSOR_ARITHMETIC_NUMERIC_ELEMENT_REQUIRED: &str =
    "tensor_arithmetic_numeric_element_required";
const MATRIX_ARITHMETIC_NUMERIC_ELEMENT_REQUIRED: &str =
    "matrix_arithmetic_numeric_element_required";
const ARGUMENT_TYPE_MISMATCH: &str = "argument_type_mismatch";

/// Scalar numeric representation used by operator admission, not a value interval.
///
/// Produced by `numeric_shape` from a table-local type. Alias identity, access
/// posture, and ranged-cell bounds are deliberately absent; callers needing those
/// facts must retain the original type. Equal shapes need not be identical types.
#[derive(Clone, Copy)]
pub(super) struct NumericShape {
    /// Numeric primitive category; decimals use `Number` and floats use `Float`.
    pub(super) prim: Primitive,
    /// Concrete representation width, including signedness or decimal scale.
    /// `None` for `float`-constrained generic type parameters (`IntFamily::FloatParam`).
    pub(super) width: Option<NumericWidth>,
    /// Integer overflow family, explicit floating-point cell policy, or generic float param.
    pub(super) family: IntFamily,
}

impl NumericShape {
    /// Strip integer storage policy while retaining its primitive and width.
    /// Other numeric and generic families keep their operator semantics.
    #[allow(dead_code)]
    pub(super) fn without_integer_policy(mut self) -> Self {
        if self.prim == Primitive::Numerus
            && !self.is_decimal()
            && matches!(self.family, IntFamily::Modular | IntFamily::Saturating)
        {
            self.family = IntFamily::Plain;
        }
        self
    }

    /// Whether this shape represents a decimal-scaled numeric carrier.
    pub(super) fn is_decimal(self) -> bool {
        self.width.is_some_and(NumericWidth::is_decimal)
    }
}

/// Arithmetic-family discriminator for numeric carriers, including floating-point cells.
///
/// This groups operator-compatible representations; it does not itself apply a
/// store policy. Explicit float cells never classify as `Plain`, keeping integer
/// range rules and ordinary float widening from absorbing their cell semantics.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum IntFamily {
    /// Ordinary numerics, including bare floats, decimals, and trapping integer cells.
    Plain,
    /// Wrapping integer words or ranged integers with wrapping policy.
    Modular,
    /// Saturating integer words or ranged integers with saturating policy.
    Saturating,
    /// An explicit policy-float cell; the payload distinguishes its store policy.
    Policy(radix_types::FloatPolicy),
    /// A `float`-constrained generic type parameter; unifies only with itself.
    FloatParam(Symbol),
    /// A `signed I` / `unsigned U` generic type parameter; unifies only with itself.
    /// The payload records the parameter and whether it is signed.
    IntegerParam(Symbol, bool),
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
    capacity: Option<radix_types::IndexId>,
}

/// Return the operator label used by collection-law diagnostics.
///
/// # Panics
///
/// Panics unless `op` is collection arithmetic (`+ - * / % ÷ ⊙ ⊘`), ordering,
/// promoted-exact equality (`≅`/`≇`), or binary boolean logic. Callers must select
/// this helper only for those dispatch paths; fuzzy and exact equality are absent.
fn list_operator_spelling(op: HirBinOp) -> &'static str {
    match op {
        HirBinOp::Add => "+",
        HirBinOp::Sub => "-",
        HirBinOp::Mul => "*",
        HirBinOp::Div => "/",
        HirBinOp::Mod => "%",
        HirBinOp::TrueDiv => "÷",
        HirBinOp::Hadamard => "⊙",
        HirBinOp::HadamardDiv => "⊘",
        HirBinOp::Lt => "≺",
        HirBinOp::Gt => "≻",
        HirBinOp::LtEq => "≤",
        HirBinOp::GtEq => "≥",
        HirBinOp::ApproxEq => "≅",
        HirBinOp::ApproxNotEq => "≇",
        HirBinOp::And => "and",
        HirBinOp::Or => "or",
        _ => unreachable!("non-list operator"),
    }
}

/// Test whether a numeric literal's family may take a peer/slot shape.
///
/// Written fractional digits may join a decimal by exact value; an already
/// binary floating literal cannot use that exception. This does not check range.
fn literal_joins_shape(expr: &HirExpression, family: Primitive, shape: NumericShape) -> bool {
    shape.prim == family || (shape.is_decimal() && is_decimal_text_literal(expr))
}

/// A source-written fractional literal (`0.1`, `-2.5`): it carries its digits.
fn is_decimal_text_literal(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::FloatText { .. }) => true,
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => is_decimal_text_literal(inner),
        _ => false,
    }
}

/// Classify written numeric literals for peer/context propagation.
///
/// Integers and big integers yield `Number`; binary floats and digit-preserving
/// `FloatText` yield `Float`. Unary negation inherits its operand's family.
/// `None` means another expression shape, even a constant-valued expression;
/// decimal suitability is checked separately by `literal_joins_shape`.
pub(super) fn numeric_literal_family(expr: &HirExpression) -> Option<Primitive> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::BigInt(_)) => {
            Some(Primitive::Numerus)
        }
        HirExpressionKind::Literal(HirLiteral::Float(_) | HirLiteral::FloatText { .. }) => {
            Some(Primitive::Fractus)
        }
        // A negated literal (`-1.0`) inherits the inner literal's family so
        // that peer-type propagation in arithmetic recognizes it.
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => numeric_literal_family(inner),
        _ => None,
    }
}

#[cfg(test)]
#[path = "ops_integer_policy_shape_test.rs"]
mod integer_policy_shape_test;
