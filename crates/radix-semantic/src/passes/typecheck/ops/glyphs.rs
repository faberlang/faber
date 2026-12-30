//! Product glyphs (`⋅`, `×`, `⊗`, `⊙`, `⊘`) and equal-shape aggregate `+`/`-` admission.
//!
//! `ops.rs` routes product glyphs here directly so unsupported carriers or shapes never fall
//! through to scalar arithmetic, and calls `check_addita_plus` for paired tensor/register
//! `+`/`-` ahead of scalar broadcasting in `tensor_lift.rs`. List and queue/stack Hadamard
//! rules delegate to `list_lift.rs` and `queue_stack_lift.rs`.
//!
//! Inputs are resolved-HIR operands and table-local type/index IDs. Checking may intern
//! result shapes, constrain tensor shape indices, and append glyph-specific diagnostics with
//! `op` identifying the rejected glyph independently of locale prose.

use crate::passes::typecheck::{TypeChecker, tensor_index};
use crate::{IndexId, Type, TypeId};
use radix_hir::{HirBinOp, HirExpression};
use radix_lexer::Span;
use radix_types::IndexExpr;

impl TypeChecker<'_> {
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
    /// dense `⋅` contractions (vector/vector, matrix/matrix, matrix/vector,
    /// vector/matrix) and tensor matmul additionally accept an `f16` or `bf16`
    /// operand paired with `f32`, in either order.
    pub(super) fn check_glyph_dot(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> TypeId {
        let Some((lhs_resolved, rhs_resolved)) = self.glyph_operand_types(op, lhs, rhs) else {
            return self.error_type;
        };
        if let Some(result) =
            crate::passes::typecheck::intrinsics_scaled::check_scaled_dot(self, op, lhs, rhs)
        {
            return result;
        }
        if let Some(bottom) = self.eager_bottom(lhs_resolved, rhs_resolved) {
            return bottom;
        }
        let span = lhs.span;
        match (
            self.types.get(lhs_resolved).clone(),
            self.types.get(rhs_resolved).clone(),
        ) {
            (Type::Vector(lhs_elem, lhs_width), Type::Vector(rhs_elem, rhs_width)) => {
                self.check_dot_vector_vector(op, (lhs_elem, lhs_width), (rhs_elem, rhs_width), span)
            }
            (Type::Tensor(lhs_elem, _), Type::Tensor(rhs_elem, _)) => self.check_dot_tensor_tensor(
                op,
                (lhs_resolved, lhs_elem),
                (rhs_resolved, rhs_elem),
                span,
            ),
            (Type::Matrix(lhs_elem, lhs_shape), Type::Matrix(rhs_elem, rhs_shape)) => {
                self.check_dot_matrix_matrix(op, (lhs_elem, lhs_shape), (rhs_elem, rhs_shape), span)
            }
            (Type::Matrix(lhs_elem, lhs_shape), Type::Vector(rhs_elem, rhs_width)) => {
                self.check_dot_matrix_vector(op, (lhs_elem, lhs_shape), (rhs_elem, rhs_width), span)
            }
            (Type::Vector(lhs_elem, lhs_width), Type::Matrix(rhs_elem, rhs_shape)) => {
                self.check_dot_vector_matrix(op, (lhs_elem, lhs_width), (rhs_elem, rhs_shape), span)
            }
            _ => {
                self.glyph_invalid_operand(
                    op,
                    radix_diagnostics::DiagnosticId::GlyphOperandsUnsupported,
                    span,
                );
                self.error_type
            }
        }
    }

    fn check_dot_vector_vector(
        &mut self,
        op: HirBinOp,
        lhs: (TypeId, IndexId),
        rhs: (TypeId, IndexId),
        span: Span,
    ) -> TypeId {
        let Some(elem) = self.glyph_matmul_numeric_element(op, lhs.0, rhs.0, span) else {
            return self.error_type;
        };
        let Some((lhs_n, rhs_n)) = self.glyph_vector_widths(op, lhs.1, rhs.1, span) else {
            return self.error_type;
        };
        if lhs_n != rhs_n {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphInnerDimMismatch,
                span,
            );
            return self.error_type;
        }
        elem
    }

    fn check_dot_tensor_tensor(
        &mut self,
        op: HirBinOp,
        lhs: (TypeId, TypeId),
        rhs: (TypeId, TypeId),
        span: Span,
    ) -> TypeId {
        let Some(elem) = self.glyph_matmul_numeric_element(op, lhs.1, rhs.1, span) else {
            return self.error_type;
        };
        // The glyph wrapper shares matmul shape checks but also admits a
        // rank-two receiver with a rank-one RHS: promote [K] to [K, 1]
        // for contraction and expose [M] as the result. Batched shapes and
        // unsupported ranks remain the delegated checker's responsibility.
        let (result, result_shape) = tensor_index::tensor_with_fresh_shape_hole(self, elem);
        tensor_index::constrain_glyph_matmul_result_shape(self, lhs.0, rhs.0, result_shape, span);
        result
    }

    fn check_dot_matrix_matrix(
        &mut self,
        op: HirBinOp,
        lhs: (TypeId, IndexId),
        rhs: (TypeId, IndexId),
        span: Span,
    ) -> TypeId {
        let Some(elem) = self.glyph_matmul_numeric_element(op, lhs.0, rhs.0, span) else {
            return self.error_type;
        };
        let (Some((lhs_m, lhs_k)), Some((rhs_k, rhs_p))) = (
            crate::literal_matrix_shape(lhs.1, self.types),
            crate::literal_matrix_shape(rhs.1, self.types),
        ) else {
            // A symbolic matrix product need not know literal dimensions:
            // equal inner index expressions suffice, and the outer terms
            // can be carried unchanged into the result shape.
            if let (Some((lhs_rows, lhs_k)), Some((rhs_k, rhs_cols))) =
                (self.matrix_shape_dims(lhs.1), self.matrix_shape_dims(rhs.1))
                && self.types.get_index(lhs_k) == self.types.get_index(rhs_k)
            {
                let shape = self
                    .types
                    .intern_index(IndexExpr::Tuple(vec![lhs_rows, rhs_cols]));
                return self.types.matrix_with_shape(elem, shape);
            }
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphInnerDimMismatch,
                span,
            );
            return self.error_type;
        };
        if lhs_k != rhs_k {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphInnerDimMismatch,
                span,
            );
            return self.error_type;
        }
        self.glyph_matrix_type(elem, lhs_m, rhs_p)
    }

    fn check_dot_matrix_vector(
        &mut self,
        op: HirBinOp,
        lhs: (TypeId, IndexId),
        rhs: (TypeId, IndexId),
        span: Span,
    ) -> TypeId {
        let Some(elem) = self.glyph_matmul_numeric_element(op, lhs.0, rhs.0, span) else {
            return self.error_type;
        };
        let Some((lhs_m, lhs_k)) = crate::literal_matrix_shape(lhs.1, self.types) else {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphStaticShapeRequired,
                span,
            );
            return self.error_type;
        };
        let Some(rhs_n) = crate::literal_vector_width(rhs.1, self.types) else {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphStaticShapeRequired,
                span,
            );
            return self.error_type;
        };
        if lhs_k != rhs_n {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphInnerDimMismatch,
                span,
            );
            return self.error_type;
        }
        self.glyph_vector_type(elem, lhs_m)
    }

    fn check_dot_vector_matrix(
        &mut self,
        op: HirBinOp,
        lhs: (TypeId, IndexId),
        rhs: (TypeId, IndexId),
        span: Span,
    ) -> TypeId {
        let Some(elem) = self.glyph_matmul_numeric_element(op, lhs.0, rhs.0, span) else {
            return self.error_type;
        };
        let Some(lhs_n) = crate::literal_vector_width(lhs.1, self.types) else {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphStaticShapeRequired,
                span,
            );
            return self.error_type;
        };
        let Some((rhs_k, rhs_p)) = crate::literal_matrix_shape(rhs.1, self.types) else {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphStaticShapeRequired,
                span,
            );
            return self.error_type;
        };
        if lhs_n != rhs_k {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphInnerDimMismatch,
                span,
            );
            return self.error_type;
        }
        self.glyph_vector_type(elem, rhs_p)
    }

    /// Check `×` for equal numeric element types and two concrete width-three vectors.
    ///
    /// Returns the resolved left vector type. Different widths, equal widths other
    /// than three, unsupported carriers, and element mismatches have distinct glyph
    /// diagnostics and return `error_type`. No tensor or symbolic-width fallback runs.
    pub(super) fn check_glyph_cross(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> TypeId {
        let Some((lhs_resolved, rhs_resolved)) = self.glyph_operand_types(op, lhs, rhs) else {
            return self.error_type;
        };
        if let Some(bottom) = self.eager_bottom(lhs_resolved, rhs_resolved) {
            return bottom;
        }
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
                self.glyph_invalid_operand(
                    op,
                    radix_diagnostics::DiagnosticId::GlyphCrossWidthMismatch,
                    lhs.span,
                );
                return self.error_type;
            }
            if lhs_n != 3 {
                self.glyph_invalid_operand(
                    op,
                    radix_diagnostics::DiagnosticId::GlyphCrossWidthThreeRequired,
                    lhs.span,
                );
                return self.error_type;
            }
            lhs_resolved
        } else {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphOperandsUnsupported,
                lhs.span,
            );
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
    pub(super) fn check_glyph_tensor_product(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> TypeId {
        let Some((lhs_resolved, rhs_resolved)) = self.glyph_operand_types(op, lhs, rhs) else {
            return self.error_type;
        };
        if let Some(bottom) = self.eager_bottom(lhs_resolved, rhs_resolved) {
            return bottom;
        }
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
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphStaticShapeRequired,
                lhs.span,
            );
            self.error_type
        } else {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphOperandsUnsupported,
                lhs.span,
            );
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
    pub(super) fn check_addita_plus(
        &mut self,
        op: HirBinOp,
        lhs: TypeId,
        rhs: TypeId,
        span: Span,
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
            (Type::Tensor(lhs_elem, lhs_shape), Type::Tensor(rhs_elem, rhs_shape)) => {
                Some(self.check_tensor_addita_plus(
                    op,
                    (lhs_elem, lhs_shape),
                    (rhs_elem, rhs_shape),
                    span,
                ))
            }
            (Type::Vector(lhs_elem, _), Type::Vector(rhs_elem, _)) => {
                Some(self.check_same_shape_addita_plus(
                    op,
                    (lhs_resolved, lhs_elem),
                    (rhs_resolved, rhs_elem),
                    radix_diagnostics::DiagnosticId::TensorArithmeticNumericElementRequired,
                    span,
                ))
            }
            (Type::Matrix(lhs_elem, _), Type::Matrix(rhs_elem, _)) => {
                Some(self.check_same_shape_addita_plus(
                    op,
                    (lhs_resolved, lhs_elem),
                    (rhs_resolved, rhs_elem),
                    radix_diagnostics::DiagnosticId::MatrixArithmeticNumericElementRequired,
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
        lhs: (TypeId, IndexId),
        rhs: (TypeId, IndexId),
        span: Span,
    ) -> TypeId {
        let (lhs_elem, lhs_shape) = lhs;
        let (rhs_elem, rhs_shape) = rhs;
        if !self.is_tensor_numeric_element(lhs_elem) || !self.is_tensor_numeric_element(rhs_elem) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::TensorArithmeticNumericElementRequired,
                span,
            );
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
        if self.body.posture.is_device_function()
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
        let lhs_axes = self.canonical_axis_exprs(lhs_axes);
        let rhs_axes = self.canonical_axis_exprs(rhs_axes);
        let suffix = &lhs_axes[lhs_axes.len() - rhs_axes.len()..];
        if suffix != rhs_axes || lhs_axes.starts_with(&rhs_axes) {
            return false;
        }
        rhs_axes
            .iter()
            .any(|axis| matches!(axis, IndexExpr::Param(_) | IndexExpr::Runtime(_)))
    }

    fn canonical_axis_exprs(&mut self, axes: Vec<IndexId>) -> Vec<IndexExpr> {
        axes.into_iter()
            .map(|axis| {
                let axis = self.canonicalize_index(axis);
                self.types.get_index(axis).clone()
            })
            .collect()
    }

    /// Apply `+`/`-` range arithmetic to structurally equal vector/matrix operands.
    ///
    /// `non_numeric_issue` selects the caller's element diagnostic; otherwise unequal
    /// complete types use the argument-mismatch issue. An unchanged element reuses
    /// the left type. A changed element rebuilds the register with its original extent;
    /// if register extraction unexpectedly fails, the left type is retained. This
    /// helper returns `error_type` after element or operand admission errors.
    fn check_same_shape_addita_plus(
        &mut self,
        op: HirBinOp,
        lhs: (TypeId, TypeId),
        rhs: (TypeId, TypeId),
        non_numeric_issue: radix_diagnostics::DiagnosticId,
        span: Span,
    ) -> TypeId {
        let (lhs_ty, lhs_elem) = lhs;
        let (rhs_ty, rhs_elem) = rhs;
        if !self.is_tensor_numeric_element(lhs_elem) || !self.is_tensor_numeric_element(rhs_elem) {
            self.invalid_operand_types(non_numeric_issue, span);
            return self.error_type;
        }
        if !self.types.equals(lhs_ty, rhs_ty) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch011,
                span,
            );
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
    pub(super) fn check_glyph_hadamard(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> TypeId {
        let Some((lhs_resolved, rhs_resolved)) = self.glyph_operand_types(op, lhs, rhs) else {
            return self.error_type;
        };
        if let Some(bottom) = self.eager_bottom(lhs_resolved, rhs_resolved) {
            return bottom;
        }
        let span = lhs.span;
        match (
            self.types.get(lhs_resolved).clone(),
            self.types.get(rhs_resolved).clone(),
        ) {
            (Type::Vector(lhs_elem, lhs_width), Type::Vector(rhs_elem, rhs_width)) => self
                .check_hadamard_vector_vector(
                    op,
                    lhs_resolved,
                    (lhs_elem, lhs_width),
                    (rhs_elem, rhs_width),
                    span,
                ),
            (Type::Matrix(lhs_elem, lhs_shape), Type::Matrix(rhs_elem, rhs_shape)) => self
                .check_hadamard_matrix_matrix(
                    op,
                    lhs_resolved,
                    (lhs_elem, lhs_shape),
                    (rhs_elem, rhs_shape),
                    span,
                ),
            (Type::Tensor(lhs_elem, lhs_shape), Type::Tensor(rhs_elem, rhs_shape)) => self
                .check_hadamard_tensor_tensor(
                    op,
                    (lhs_elem, lhs_shape),
                    (rhs_elem, rhs_shape),
                    span,
                ),
            (
                Type::Array(..) | Type::BoundedArray { .. } | Type::RangedArray { .. },
                Type::Array(..) | Type::BoundedArray { .. } | Type::RangedArray { .. },
            ) => self
                .check_list_hadamard(op, lhs_resolved, rhs_resolved, span)
                .unwrap_or(self.error_type),
            _ => self.check_glyph_hadamard_fallback(op, lhs_resolved, rhs_resolved, span),
        }
    }

    fn check_hadamard_vector_vector(
        &mut self,
        op: HirBinOp,
        lhs_resolved: TypeId,
        lhs: (TypeId, IndexId),
        rhs: (TypeId, IndexId),
        span: Span,
    ) -> TypeId {
        let Some(_) = self.glyph_numeric_element(op, lhs.0, rhs.0, span) else {
            return self.error_type;
        };
        let Some((lhs_n, rhs_n)) = self.glyph_vector_widths(op, lhs.1, rhs.1, span) else {
            return self.error_type;
        };
        self.glyph_same_shape_result(op, lhs_resolved, lhs_n == rhs_n, span)
    }

    fn check_hadamard_matrix_matrix(
        &mut self,
        op: HirBinOp,
        lhs_resolved: TypeId,
        lhs: (TypeId, IndexId),
        rhs: (TypeId, IndexId),
        span: Span,
    ) -> TypeId {
        let Some(_) = self.glyph_numeric_element(op, lhs.0, rhs.0, span) else {
            return self.error_type;
        };
        let Some((lhs_rows, lhs_cols)) = crate::literal_matrix_shape(lhs.1, self.types) else {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphStaticShapeRequired,
                span,
            );
            return self.error_type;
        };
        let Some((rhs_rows, rhs_cols)) = crate::literal_matrix_shape(rhs.1, self.types) else {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphStaticShapeRequired,
                span,
            );
            return self.error_type;
        };
        self.glyph_same_shape_result(
            op,
            lhs_resolved,
            (lhs_rows, lhs_cols) == (rhs_rows, rhs_cols),
            span,
        )
    }

    fn check_hadamard_tensor_tensor(
        &mut self,
        op: HirBinOp,
        lhs: (TypeId, IndexId),
        rhs: (TypeId, IndexId),
        span: Span,
    ) -> TypeId {
        let Some(elem) = self.glyph_tensor_element(op, lhs.0, rhs.0, span) else {
            return self.error_type;
        };
        // Symbolic tuple shapes and whole-shape params unify exactly;
        // only an explicit expanded view may repair a shape mismatch.
        let (result, result_shape) = tensor_index::tensor_with_fresh_shape_hole(self, elem);
        let lhs_shape = self.resolve_index(lhs.1);
        let rhs_shape = self.resolve_index(rhs.1);
        let mut unifier = self.index_infer.unifier(self.types);
        if let Ok(merged) = unifier.unify(lhs_shape, rhs_shape) {
            self.constrain_index_equal(result_shape, merged, span);
            result
        } else {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphHadamardShapesMismatch,
                span,
            );
            self.error_type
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
        span: Span,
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
                radix_diagnostics::DiagnosticId::GlyphScalarOperand,
                span,
                &[
                    ("op", op.glyph_spelling().unwrap_or("?").to_owned()),
                    ("kind", kind.to_owned()),
                ],
            ),
            None => self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphOperandsUnsupported,
                span,
            ),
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
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphOperandsUnsupported,
                lhs.span,
            );
            return None;
        }
        Some((lhs_resolved, rhs_resolved))
    }

    /// Choose a dense `⋅` contraction or tensor matmul numeric element, with a mixed-precision exception.
    ///
    /// Both elements must be tensor-numeric. For `Dot` only, effective `f16` or
    /// `bf16` paired with F32, in either operand order, return the F32 element
    /// ID (the narrower operand is promoted on the fly and the product
    /// accumulates in F32), without checking packed storage here. All other
    /// pairs use strict structural element equality. `None` means rejection with
    /// a numeric-element or element-mismatch diagnostic.
    fn glyph_matmul_numeric_element(
        &mut self,
        op: HirBinOp,
        lhs_elem: TypeId,
        rhs_elem: TypeId,
        span: Span,
    ) -> Option<TypeId> {
        if !self.is_tensor_numeric_element(lhs_elem) || !self.is_tensor_numeric_element(rhs_elem) {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphOpNumericElementRequired,
                span,
            );
            return None;
        }
        use crate::numeric_width::NumericWidth;
        let width = |elem| crate::numeric_width::effective_width(self.types, elem);
        let (lhs_width, rhs_width) = (width(lhs_elem), width(rhs_elem));
        let narrow = |w| matches!(w, Some(NumericWidth::F16 | NumericWidth::BF16));
        // The mixed pair yields its f32 operand's element: the narrower operand
        // is promoted on the fly and the product accumulates in f32.
        if op == HirBinOp::Dot {
            if narrow(lhs_width) && rhs_width == Some(NumericWidth::F32) {
                return Some(rhs_elem);
            }
            if narrow(rhs_width) && lhs_width == Some(NumericWidth::F32) {
                return Some(lhs_elem);
            }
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
        span: Span,
    ) -> Option<TypeId> {
        if !self.is_tensor_numeric_element(lhs_elem) || !self.is_tensor_numeric_element(rhs_elem) {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphOpNumericElementRequired,
                span,
            );
            return None;
        }
        if !self.types.equals(lhs_elem, rhs_elem) {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphElementTypeMismatch,
                span,
            );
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
        span: Span,
    ) -> Option<TypeId> {
        if !self.is_tensor_numeric_element(lhs_elem) || !self.is_tensor_numeric_element(rhs_elem) {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphOpNumericElementRequired,
                span,
            );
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
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphElementTypeMismatch,
                span,
            );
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
        lhs: IndexId,
        rhs: IndexId,
        span: Span,
    ) -> Option<(u8, u8)> {
        let (Some(lhs_n), Some(rhs_n)) = (
            crate::literal_vector_width(lhs, self.types),
            crate::literal_vector_width(rhs, self.types),
        ) else {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphStaticShapeRequired,
                span,
            );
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
        span: Span,
    ) -> TypeId {
        if identical {
            operand
        } else {
            self.glyph_invalid_operand(
                op,
                radix_diagnostics::DiagnosticId::GlyphHadamardShapesMismatch,
                span,
            );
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
        lhs_width: IndexId,
        rhs_width: IndexId,
    ) -> Option<IndexId> {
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
    fn matrix_shape_dims(&self, index_id: IndexId) -> Option<(IndexId, IndexId)> {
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
    pub(super) fn glyph_invalid_operand(
        &mut self,
        op: HirBinOp,
        issue: radix_diagnostics::DiagnosticId,
        span: Span,
    ) {
        self.invalid_operand_types_with_args(
            issue,
            span,
            &[("op", op.glyph_spelling().unwrap_or("?").to_owned())],
        );
    }
}

#[cfg(test)]
#[path = "glyphs_test.rs"]
mod glyphs_test;
