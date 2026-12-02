//! Elementwise type rules for tensors and register vectors/matrices.
//!
//! `ops.rs` supplies checked operands and scalar arithmetic/range rules. This module
//! classifies aggregate carriers, relates their shapes, and constructs result types for
//! arithmetic, comparisons, logic, extrema, tensor coalescing, and mask selects. Register
//! comparison/logic and whole-value equality delegate to `aggregate_compare.rs`;
//! lists and queues/stacks have separate modules. Tensor/register pair `+`/`-` remains on
//! the `addita` path in `ops.rs`, and product glyphs are checked there too.
//!
//! Type/index IDs belong to this checker's arenas; HIR and symbols must come from the
//! same analysis. Carrier discovery expands applied aliases and peels access markers.
//! Pairing preserves source operand order: a scalar can broadcast, but two aggregates
//! need equal shapes, not implicit shape broadcasting. Numeric aggregate elements must
//! pass the non-decimal tensor element predicate. Integer arithmetic delegates to the
//! scalar range rule and other arithmetic to the shared join; `÷` uses true division.
//! Comparisons and logic retain the aggregate frame with boolean elements. `≈`/`≉` over
//! aggregates are rejected explicitly rather than assigning a tolerance here.
//!
//! Most operator helpers return `None` to delegate and `Some(error_type)` for a handled
//! rejection. Shape unification and scalar checks may mutate inference and append
//! diagnostics even when no successful result is returned; changes are not rolled back.
//! Extrema, coalescing, and select also check mutable argument/branch HIR. A select
//! requires two statement-free branches with tail expressions; its mask's kind/extent
//! determines the result frame. Coalescing is tensor-only and preserves nullability
//! when the fallback is nullable or `nihil`.
//!
//! These are semantic facts, not evaluated lanes, emitted loops, or backend capability
//! proofs. There is no file I/O or process execution. `index_infer.rs` owns shape solving;
//! `control.rs` dispatches selects and `intrinsics.rs` dispatches extrema. After semantic
//! finalization, HIR consumers or MIR lowering own target admission and execution shape.

use super::{
    HirBinOp, HirBlock, HirExpression, Primitive, SemanticErrorKind, Type, TypeChecker, TypeId,
    is_numeric_literal,
};
use crate::IndexId;
use crate::passes::typecheck::integer_range::const_int_value;
use radix_hir::HirCallArg;

/// Spelling used by fuzzy-comparison diagnostics.
/// `FuzzyNotEq` gives `≉`; every other value gives `≈`. Callers supply only the two
/// fuzzy operators; this helper does not validate that precondition.
pub(super) fn approx_glyph(op: HirBinOp) -> &'static str {
    if op == HirBinOp::FuzzyNotEq {
        "≉"
    } else {
        "≈"
    }
}

/// Structural dispatch category for one operand, not proof of numeric admission.
/// Type/index payloads belong to the checker's arenas.
pub(super) enum LiftSide {
    /// A `tensor` operand: its element type and shape.
    Tensor {
        /// The element type the scalar rule sees (already resolved).
        elem: TypeId,
        /// The shape index of the tensor.
        shape: IndexId,
    },
    /// A vector or matrix: excluded from tensor pairing and handled by register rules.
    Register,
    /// Any other type; the payload is the operand's own type as passed in,
    /// unresolved, so callers that need its value resolve it themselves.
    Scalar(TypeId),
}

/// Which register a lifted form operates on.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RegisterKind {
    /// A `vector<T, N>`: the extent is the width index.
    Vector,
    /// A `matrix<T, S>`: the extent is the shape index.
    Matrix,
}

/// A `vector` or `matrix` operand of a lifted form: the `extent` is the width
/// index of a vector or the shape index of a matrix.
pub(super) struct RegisterOperand {
    /// Vector or matrix; drives the result constructor and the diagnostics.
    pub(super) kind: RegisterKind,
    /// The resolved element type.
    pub(super) elem: TypeId,
    /// The width (vector) or shape (matrix) index.
    pub(super) extent: IndexId,
}

/// The operands of a lifted operator with their shared shape.
struct LiftPair {
    /// The left element type, or the left scalar's type when it broadcast.
    l_elem: TypeId,
    /// The right element type, or the right scalar's type when it broadcast.
    r_elem: TypeId,
    /// Whether the left operand was the aggregate side.
    l_tensor: bool,
    /// Whether the right operand was the aggregate side.
    r_tensor: bool,
    /// The shared shape index, taken from the tensor side.
    shape: IndexId,
}

/// Dispatch outcome before element admission, keeping delegation distinct from failure.
enum LiftPairing {
    /// No tensor/scalar pairing applies; the caller must try its other operator rules.
    NotLifted,
    /// Pairing failed with an existing error operand or a newly diagnosed shape conflict.
    Failed,
    /// The frame is paired; scalar and element admission are still the caller's work.
    Lifted(LiftPair),
}

impl TypeChecker<'_> {
    /// Classify one operand of a lifted form: a tensor (element and shape), a
    /// register, or anything else as a scalar carrying the operand's own
    /// type. Applied aliases are expanded and access markers peeled first, so
    /// a view of a tensor still lifts.
    pub(super) fn lift_side(&mut self, ty: TypeId) -> LiftSide {
        let resolved = self.value_carrier_type(ty);
        let (_, payload) = self.types.peel_access_marker(resolved);
        match self.types.get(payload).clone() {
            Type::Tensor(elem, shape) => LiftSide::Tensor {
                elem: self.resolve_inferred_type(elem),
                shape,
            },
            Type::Vector(..) | Type::Matrix(..) => LiftSide::Register,
            _ => LiftSide::Scalar(ty),
        }
    }

    /// Discover a vector/matrix value carrier, resolving its element substitutions.
    /// Expands supported applied aliases and peels access markers as `lift_side` does.
    /// `None` means another carrier, not failed element/shape validation; no diagnostic
    /// is emitted. Extent is returned without resolving index substitutions.
    pub(super) fn register_operand(&mut self, ty: TypeId) -> Option<RegisterOperand> {
        let resolved = self.value_carrier_type(ty);
        let (_, payload) = self.types.peel_access_marker(resolved);
        match self.types.get(payload).clone() {
            Type::Vector(elem, extent) => Some(RegisterOperand {
                kind: RegisterKind::Vector,
                elem: self.resolve_inferred_type(elem),
                extent,
            }),
            Type::Matrix(elem, extent) => Some(RegisterOperand {
                kind: RegisterKind::Matrix,
                elem: self.resolve_inferred_type(elem),
                extent,
            }),
            _ => None,
        }
    }

    /// Intern a register of `register`'s kind and extent holding `elem`.
    /// Callers supply valid same-analysis IDs and establish admission/shape agreement;
    /// this constructor does not validate them or preserve outer access/alias wrappers.
    pub(super) fn register_result(&mut self, register: &RegisterOperand, elem: TypeId) -> TypeId {
        match register.kind {
            RegisterKind::Vector => self.types.vector_with_width(elem, register.extent),
            RegisterKind::Matrix => self.types.matrix_with_shape(elem, register.extent),
        }
    }

    /// The type a literal beside a tensor or register takes as its peer: the
    /// numeric element, so `x * 0.5` on an `f32` tensor stays `f32`.
    pub(in crate::passes::typecheck) fn scalar_peer_type(&mut self, ty: TypeId) -> TypeId {
        let elem = match self.lift_side(ty) {
            LiftSide::Tensor { elem, .. } => Some(elem),
            _ => self.register_operand(ty).map(|register| register.elem),
        };
        match elem {
            Some(elem) if self.is_tensor_numeric_element(elem) => elem,
            _ => ty,
        }
    }

    /// `+ - * / % ÷` between a register and a scalar (either side), and `÷`
    /// between two registers of one kind and shape. The element is the
    /// scalar elementwise join of the register element and the scalar, as for
    /// a tensor (`÷` takes the scalar true-division width), and the result is
    /// a new register of the same shape. Two registers under `* / %` are the
    /// glyph diagnostics; every other pair keeps its own rule.
    fn check_register_lift_arith(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> Option<TypeId> {
        if !matches!(
            op,
            HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::Mul
                | HirBinOp::Div
                | HirBinOp::Mod
                | HirBinOp::TrueDiv
        ) {
            return None;
        }
        let span = lhs.span;
        let (left, right) = (self.register_operand(lhs_ty), self.register_operand(rhs_ty));
        let (register, scalar_ty, register_first) = match (left, right) {
            (Some(left), Some(right)) => {
                return self.check_register_pair(op, (&left, &right), (lhs, rhs), span);
            }
            (Some(register), None) => (register, rhs_ty, true),
            (None, Some(register)) => (register, lhs_ty, false),
            (None, None) => return None,
        };
        // Tensor/register peers require their own frame rules. The structural scalar
        // fallback below is still subject to numeric admission, so it cannot admit lists.
        if !matches!(self.lift_side(scalar_ty), LiftSide::Scalar(_)) {
            return None;
        }
        if self.is_error(scalar_ty) || !self.register_element_admitted(&register, span) {
            return Some(self.error_type);
        }
        let resolved = self.resolve_inferred_type(scalar_ty);
        if !self.is_infer(resolved) && self.numeric_shape(resolved).is_none() {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticNumericOperandsRequired011,
                span,
            );
            return Some(self.error_type);
        }
        let (l_elem, r_elem) = if register_first {
            (register.elem, scalar_ty)
        } else {
            (scalar_ty, register.elem)
        };
        // The integer element takes the scalar range rule per operator (an
        // intermediate widens; the width applies only at the store). Every
        // other shape keeps the scalar join of the operands.
        let elem = self.lift_arith_element(op, lhs, rhs, l_elem, r_elem, span);
        if self.is_error(elem) {
            return Some(self.error_type);
        }
        Some(self.register_result(&register, elem))
    }

    /// Two registers under an arithmetic operator: `÷` pairs them elementwise;
    /// `* / %` are the glyph diagnostics; `+ -` keep their `addita` rule. A
    /// vector beside a matrix keeps its own rule.
    fn check_register_pair(
        &mut self,
        op: HirBinOp,
        (left, right): (&RegisterOperand, &RegisterOperand),
        (lhs, rhs): (&HirExpression, &HirExpression),
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if left.kind != right.kind {
            return None;
        }
        let kind = match left.kind {
            RegisterKind::Vector => "vector",
            RegisterKind::Matrix => "matrix",
        };
        match op {
            HirBinOp::Mul => {
                let issue = match left.kind {
                    RegisterKind::Vector => {
                        radix_diagnostics::DiagnosticId::VectorMultiplyRequiresGlyph
                    }
                    RegisterKind::Matrix => {
                        radix_diagnostics::DiagnosticId::MatrixMultiplyRequiresGlyph
                    }
                };
                self.invalid_operand_types(issue, span);
                Some(self.error_type)
            }
            HirBinOp::Div | HirBinOp::Mod => {
                let issue = if op == HirBinOp::Div {
                    radix_diagnostics::DiagnosticId::ElementwiseDivisionRequiresGlyph
                } else {
                    radix_diagnostics::DiagnosticId::ElementwiseRemainderRequiresScalar
                };
                self.invalid_operand_types_with_args(issue, span, &[("kind", kind.to_owned())]);
                Some(self.error_type)
            }
            HirBinOp::TrueDiv => {
                if self.is_error(left.elem) || self.is_error(right.elem) {
                    return Some(self.error_type);
                }
                if !self.register_element_admitted(left, span)
                    || !self.register_element_admitted(right, span)
                {
                    return Some(self.error_type);
                }
                let before = self.errors.len();
                self.constrain_index_equal(left.extent, right.extent, span);
                if self.errors.len() != before {
                    return Some(self.error_type);
                }
                let elem = self.lift_arith_element(op, lhs, rhs, left.elem, right.elem, span);
                if self.is_error(elem) {
                    return Some(self.error_type);
                }
                Some(self.register_result(left, elem))
            }
            _ => None,
        }
    }

    /// A register element must be a numeric, non-decimal scalar (the matrix
    /// register keeps its own diagnostic for it).
    pub(super) fn register_element_admitted(
        &mut self,
        register: &RegisterOperand,
        span: radix_lexer::Span,
    ) -> bool {
        let issue = match register.kind {
            RegisterKind::Vector => {
                radix_diagnostics::DiagnosticId::TensorArithmeticNumericElementRequired
            }
            RegisterKind::Matrix => {
                radix_diagnostics::DiagnosticId::MatrixArithmeticNumericElementRequired
            }
        };
        self.lift_element_admitted_as(register.elem, span, issue)
    }

    /// Type unary `-` on a register without widening its element or changing its frame.
    /// `None` means no register; numeric/decimal admission failures yield
    /// `Some(error_type)`. A successful result exposes the operand's value carrier,
    /// rather than rebuilding a register from the resolved element.
    fn check_register_lift_neg(
        &mut self,
        operand: &HirExpression,
        operand_ty: TypeId,
    ) -> Option<TypeId> {
        let register = self.register_operand(operand_ty)?;
        if !self.register_element_admitted(&register, operand.span) {
            return Some(self.error_type);
        }
        Some(self.value_carrier_type(operand_ty))
    }

    /// Intern `tensor<elem, shape>` without numeric or shape validation.
    /// IDs must belong to this checker's arenas. Also used for boolean/nullable results,
    /// so arithmetic element admission is deliberately not a constructor precondition.
    pub(super) fn lift_result(&mut self, elem: TypeId, shape: IndexId) -> TypeId {
        self.types.tensor_with_shape(elem, shape)
    }

    /// Intern `tensor<bivalens, shape>` for a lifted comparison or logic result.
    /// Retains the supplied arena-local shape; this does not solve or validate it.
    pub(super) fn lift_bool_result(&mut self, shape: IndexId) -> TypeId {
        let bivalens = self.bool_type();
        self.lift_result(bivalens, shape)
    }

    /// Pair tensors with each other (if allowed) or with a structural scalar fallback.
    ///
    /// Paired tensors require strict shape unification and keep the left shape. A shape
    /// conflict returns `Failed` after its diagnostic; a scalar error returns `Failed`
    /// without another diagnostic. Other pairs, including a disallowed tensor pair,
    /// return `NotLifted`. Element admission remains separate, so boolean/nullable forms
    /// can reuse pairing and inference holes in a scalar are not prematurely rejected.
    /// Neither shape broadcasting nor a runtime shape obligation is introduced here.
    fn lift_pairing(
        &mut self,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        span: radix_lexer::Span,
        allow_tensor_pair: bool,
    ) -> LiftPairing {
        let (left, right) = (self.lift_side(lhs_ty), self.lift_side(rhs_ty));
        match (left, right) {
            (
                LiftSide::Tensor {
                    elem: l_elem,
                    shape: l_shape,
                },
                LiftSide::Tensor {
                    elem: r_elem,
                    shape: r_shape,
                },
            ) if allow_tensor_pair => {
                let before = self.errors.len();
                self.constrain_index_equal(l_shape, r_shape, span);
                if self.errors.len() != before {
                    return LiftPairing::Failed;
                }
                LiftPairing::Lifted(LiftPair {
                    l_elem,
                    r_elem,
                    l_tensor: true,
                    r_tensor: true,
                    shape: l_shape,
                })
            }
            (LiftSide::Tensor { elem, shape }, LiftSide::Scalar(scalar)) => {
                if self.is_error(scalar) {
                    return LiftPairing::Failed;
                }
                LiftPairing::Lifted(LiftPair {
                    l_elem: elem,
                    r_elem: scalar,
                    l_tensor: true,
                    r_tensor: false,
                    shape,
                })
            }
            (LiftSide::Scalar(scalar), LiftSide::Tensor { elem, shape }) => {
                if self.is_error(scalar) {
                    return LiftPairing::Failed;
                }
                LiftPairing::Lifted(LiftPair {
                    l_elem: scalar,
                    r_elem: elem,
                    l_tensor: false,
                    r_tensor: true,
                    shape,
                })
            }
            _ => LiftPairing::NotLifted,
        }
    }

    /// A tensor element must be a numeric, non-decimal scalar.
    fn lift_element_admitted(&mut self, elem: TypeId, span: radix_lexer::Span) -> bool {
        self.lift_element_admitted_as(
            elem,
            span,
            radix_diagnostics::DiagnosticId::TensorArithmeticNumericElementRequired,
        )
    }

    /// Apply `lift_element_admitted` with the caller's nonnumeric-element issue.
    /// Existing errors fail silently; nonnumeric and decimal elements append their
    /// respective diagnostics. Does not bind an unresolved element hole.
    fn lift_element_admitted_as(
        &mut self,
        elem: TypeId,
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
    ) -> bool {
        if self.is_error(elem) {
            return false;
        }
        if !self.is_tensor_numeric_element(elem) {
            self.invalid_operand_types(issue, span);
            return false;
        }
        if self
            .numeric_shape(elem)
            .is_some_and(super::NumericShape::is_decimal)
        {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::TensorLiftDecimalElementUnsupported,
                span,
            );
            return false;
        }
        true
    }

    /// Admit only the aggregate sides through the tensor element rule: a
    /// broadcast scalar is checked separately, so an untyped literal can
    /// still adopt the element type instead of being rejected here.
    fn lift_pair_elements_admitted(&mut self, pair: &LiftPair, span: radix_lexer::Span) -> bool {
        (!pair.l_tensor || self.lift_element_admitted(pair.l_elem, span))
            && (!pair.r_tensor || self.lift_element_admitted(pair.r_elem, span))
    }

    /// The scalar operand of a lifted numeric operator must be numeric (an
    /// untyped literal still being inferred counts).
    fn lift_scalar_numeric(
        &mut self,
        pair: &LiftPair,
        span: radix_lexer::Span,
        issue: radix_diagnostics::DiagnosticId,
    ) -> bool {
        let scalar = if pair.l_tensor {
            pair.r_elem
        } else {
            pair.l_elem
        };
        if pair.l_tensor && pair.r_tensor {
            return true;
        }
        let resolved = self.resolve_inferred_type(scalar);
        if self.is_infer(resolved) || self.numeric_shape(resolved).is_some() {
            return true;
        }
        self.invalid_operand_types(issue, span);
        false
    }

    /// Element type of a lifted `+ - * / % ÷`: the scalar range rule per
    /// operator for integers, `÷` with the scalar true-division width.
    fn lift_arith_element(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        l_elem: TypeId,
        r_elem: TypeId,
        span: radix_lexer::Span,
    ) -> TypeId {
        if op == HirBinOp::TrueDiv {
            return self.true_division_type(lhs, rhs, l_elem, r_elem, span);
        }
        self.lift_range_element(
            op,
            (l_elem, const_int_value(lhs)),
            (r_elem, const_int_value(rhs)),
            span,
        )
    }

    /// Element type of a lifted integer arithmetic pair under `op`: the
    /// scalar range rule for that operator, so an intermediate widens and the
    /// width applies only at the store. A word, float, decimal, `inf`,
    /// inference hole or device function keeps the scalar join fallback of
    /// `lift_join_element`. Inputs pair element types with optional scalar constant
    /// values (`None` for an aggregate's varying lanes); all IDs use this checker's arena.
    /// A failed scalar rule can append diagnostics and return `error_type`.
    pub(in crate::passes::typecheck) fn lift_range_element(
        &mut self,
        op: HirBinOp,
        l: (TypeId, Option<i128>),
        r: (TypeId, Option<i128>),
        span: radix_lexer::Span,
    ) -> TypeId {
        if let Some(elem) = self.integer_arith_element_type(op, l, r, span) {
            return elem;
        }
        self.lift_join_element(l, r, span)
    }

    /// Join two numeric element types, retaining optional integer-constant information.
    ///
    /// An equal-type, nonconstant pair preserves its exact type. Otherwise integer join
    /// gets first refusal, then ordinary numeric arithmetic handles other families and
    /// inference holes. `None` constants mean no single scalar value is known, as for
    /// aggregate elements. This may bind inference or report a scalar operand diagnostic;
    /// it does not compute an operator-specific range (use `lift_range_element` for that).
    pub(in crate::passes::typecheck) fn lift_join_element(
        &mut self,
        l: (TypeId, Option<i128>),
        r: (TypeId, Option<i128>),
        span: radix_lexer::Span,
    ) -> TypeId {
        if self.types.equals(l.0, r.0) && l.1.is_none() && r.1.is_none() {
            return l.0;
        }
        if let Some(joined) = self.integer_operand_join(l, r, span) {
            return joined;
        }
        self.numeric_arithmetic_bin(l.0, r.0, span)
    }

    /// Check arithmetic tensor/scalar or register/scalar lifting in source order.
    ///
    /// Call only for `+ - * / % ÷` after both expressions are checked; constant facts come
    /// from those expressions. `÷` additionally pairs same-kind, same-shape aggregates.
    /// `None` delegates scalar pairs, mixed frames, and tensor/register pair `+`/`-` to
    /// `ops.rs`. Aggregate pair `*`/`/`/`%` instead emits a glyph/scalar-required refusal
    /// and returns `Some(error_type)`. Admitted forms return a same-frame result whose
    /// element follows the scalar arithmetic rule; shape/element failures are handled
    /// errors, not permission to retry scalar arithmetic.
    pub(in crate::passes::typecheck) fn check_tensor_lift_arith(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> Option<TypeId> {
        let span = lhs.span;
        if let Some(result) = self.check_register_lift_arith(op, lhs, rhs, lhs_ty, rhs_ty) {
            return Some(result);
        }
        let pair = match self.lift_pairing(lhs_ty, rhs_ty, span, op == HirBinOp::TrueDiv) {
            LiftPairing::NotLifted => {
                let tensor_pair = matches!(self.lift_side(lhs_ty), LiftSide::Tensor { .. })
                    && matches!(self.lift_side(rhs_ty), LiftSide::Tensor { .. });
                if tensor_pair {
                    match op {
                        HirBinOp::Mul => {
                            self.invalid_operand_types(
                                radix_diagnostics::DiagnosticId::TensorMultiplyRequiresGlyph,
                                span,
                            );
                            return Some(self.error_type);
                        }
                        HirBinOp::Div | HirBinOp::Mod => {
                            let issue = if op == HirBinOp::Div {
                                radix_diagnostics::DiagnosticId::ElementwiseDivisionRequiresGlyph
                            } else {
                                radix_diagnostics::DiagnosticId::ElementwiseRemainderRequiresScalar
                            };
                            self.invalid_operand_types_with_args(
                                issue,
                                span,
                                &[("kind", "tensor".to_owned())],
                            );
                            return Some(self.error_type);
                        }
                        _ => {}
                    }
                }
                return None;
            }
            LiftPairing::Failed => return Some(self.error_type),
            LiftPairing::Lifted(pair) => pair,
        };
        if !self.lift_pair_elements_admitted(&pair, span)
            || !self.lift_scalar_numeric(
                &pair,
                span,
                radix_diagnostics::DiagnosticId::SemanticNumericOperandsRequired011,
            )
        {
            return Some(self.error_type);
        }
        let elem = self.lift_arith_element(op, lhs, rhs, pair.l_elem, pair.r_elem, span);
        if self.is_error(elem) {
            return Some(self.error_type);
        }
        Some(self.lift_result(elem, pair.shape))
    }

    /// Type unary `-` on a tensor, falling back to register negation for other carriers.
    /// Retains element and frame rather than widening the negated range. `None` means
    /// neither tensor nor register; numeric/decimal admission failure returns
    /// `Some(error_type)` with diagnostics (or propagates an existing error).
    pub(in crate::passes::typecheck) fn check_tensor_lift_neg(
        &mut self,
        operand: &HirExpression,
        operand_ty: TypeId,
    ) -> Option<TypeId> {
        let LiftSide::Tensor { elem, shape } = self.lift_side(operand_ty) else {
            return self.check_register_lift_neg(operand, operand_ty);
        };
        if !self.lift_element_admitted(elem, operand.span) {
            return Some(self.error_type);
        }
        Some(self.lift_result(elem, shape))
    }

    /// Type `non` on boolean tensors or registers, retaining kind and extent.
    /// `None` means neither carrier. Non-boolean elements are diagnosed and return
    /// `Some(error_type)`; this unary rule does not infer unknown elements as boolean.
    pub(in crate::passes::typecheck) fn check_tensor_lift_not(
        &mut self,
        operand: &HirExpression,
        operand_ty: TypeId,
    ) -> Option<TypeId> {
        let LiftSide::Tensor { elem, shape } = self.lift_side(operand_ty) else {
            return self.check_register_lift_not(operand, operand_ty);
        };
        if !self.is_bool(elem) {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticBooleanOperandRequired011,
                operand.span,
            );
            return Some(self.error_type);
        }
        Some(self.lift_bool_result(shape))
    }

    /// Type elementwise `et`/`aut` over boolean tensors/registers or a scalar broadcast.
    ///
    /// Operands are already checked; this does not introduce scalar short-circuit HIR.
    /// `None` delegates non-lifted pairs. Shape/boolean failures normally yield
    /// `Some(error_type)`; inference unification can leave diagnostics while a boolean
    /// result frame is retained. Tensor holes may bind to boolean here; register element
    /// checking in `aggregate_compare.rs` instead requires an already-boolean element.
    pub(in crate::passes::typecheck) fn check_tensor_lift_logic(
        &mut self,
        lhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> Option<TypeId> {
        let span = lhs.span;
        if let Some(result) = self.check_register_lift_logic(lhs, lhs_ty, rhs_ty) {
            return Some(result);
        }
        let pair = match self.lift_pairing(lhs_ty, rhs_ty, span, true) {
            LiftPairing::NotLifted => return None,
            LiftPairing::Failed => return Some(self.error_type),
            LiftPairing::Lifted(pair) => pair,
        };
        let bivalens = self.bool_type();
        for elem in [pair.l_elem, pair.r_elem] {
            let resolved = self.resolve_inferred_type(elem);
            if self.is_infer(resolved) {
                self.unify_assign_issue(
                    elem,
                    bivalens,
                    span,
                    radix_diagnostics::DiagnosticId::SemanticBooleanOperandsRequired,
                );
            } else if !self.is_bool(elem) {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::SemanticBooleanOperandsRequired011,
                    span,
                );
                return Some(self.error_type);
            }
        }
        Some(self.lift_bool_result(pair.shape))
    }

    /// Comparisons over aggregates. `≡ ≢` compare whole values on every type
    /// and give one `bivalens` (see `check_aggregate_equality`);
    /// `< > ≼ ≽ ≅ ≇` lift per element like `+`, over a tensor or a register
    /// `vector`/`matrix` against a scalar or a same-shape peer, giving a bool
    /// aggregate of the same kind and shape. The element rule is the scalar
    /// rule for the glyph (ordering and `≅ ≇` join by value). `≈ ≉` fail
    /// closed: the tolerance semantics for aggregates is not settled.
    ///
    /// Call only for equality or ordering variants after checking both expressions.
    /// Whole-value variants delegate directly to aggregate equality; they do not produce
    /// masks. `None` leaves unmatched carriers to `ops.rs`. Handled numeric comparisons
    /// bind/constrain elements and shapes, returning a boolean aggregate only when no
    /// new scalar-comparison diagnostic was emitted; otherwise they return `error_type`.
    /// Whole-value equality has its separate boolean-recovery policy.
    pub(in crate::passes::typecheck) fn check_tensor_lift_compare(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> Option<TypeId> {
        let span = lhs.span;
        if matches!(
            op,
            HirBinOp::Eq | HirBinOp::NotEq | HirBinOp::StrictEq | HirBinOp::StrictNotEq
        ) {
            return self.check_aggregate_equality(lhs, rhs, lhs_ty, rhs_ty);
        }
        // `≈ ≉` over a sparsa stays deferred.
        if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq)
            && (self.is_sparsa_operand(lhs_ty) || self.is_sparsa_operand(rhs_ty))
        {
            let kind = self.aggregate_kind_of_pair(lhs_ty, rhs_ty);
            self.invalid_operand_types_with_args(
                radix_diagnostics::DiagnosticId::TensorApproxComparisonDeferred,
                span,
                &[
                    ("op", approx_glyph(op).to_owned()),
                    ("kind", kind.to_owned()),
                ],
            );
            return Some(self.error_type);
        }
        if let Some(result) = self.check_register_lift_compare(op, lhs, rhs, lhs_ty, rhs_ty) {
            return Some(result);
        }
        let is_equality = matches!(
            op,
            HirBinOp::ApproxEq | HirBinOp::ApproxNotEq | HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq
        );
        let is_tensor_ty = |tc: &Self, ty: TypeId| {
            let resolved = tc.resolve_inferred_type(ty);
            let (_, payload) = tc.types.peel_access_marker(resolved);
            matches!(tc.types.get(payload), Type::Tensor(..))
        };
        if is_equality && (is_tensor_ty(self, lhs_ty) != is_tensor_ty(self, rhs_ty)) {
            return self.check_aggregate_equality(lhs, rhs, lhs_ty, rhs_ty);
        }
        let pair = match self.lift_pairing(lhs_ty, rhs_ty, span, true) {
            LiftPairing::NotLifted => return None,
            LiftPairing::Failed => return Some(self.error_type),
            LiftPairing::Lifted(pair) => pair,
        };
        if !self.lift_pair_elements_admitted(&pair, span) {
            return Some(self.error_type);
        }
        let before = self.errors.len();
        match op {
            HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq => {
                self.numeric_ordering_bin(pair.l_elem, pair.r_elem, span);
            }
            HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::FuzzyEq
            | HirBinOp::FuzzyNotEq => {
                self.numeric_value_equality_types(pair.l_elem, pair.r_elem, span);
            }
            _ => return None,
        }
        if self.errors.len() != before {
            return Some(self.error_type);
        }
        if is_equality {
            self.types.intern(Type::Option(pair.l_elem));
            self.types.intern(Type::Option(pair.r_elem));
            self.types.intern(Type::Array(pair.l_elem));
            self.types.intern(Type::Array(pair.r_elem));
            let int_ty = self.types.primitive(Primitive::Int);
            self.types.intern(Type::Option(int_ty));
            self.types.intern(Type::Array(int_ty));
            Some(self.bool_type())
        } else {
            Some(self.lift_bool_result(pair.shape))
        }
    }

    /// `a ⊔ b` / `a ⊓ b` with a register receiver: the lanewise extremum
    /// against a scalar of the element type or a register of the same kind
    /// and shape (a tensor peer is a mismatch).
    fn check_register_extremum(
        &mut self,
        register: &RegisterOperand,
        receiver_ty: TypeId,
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
    ) -> TypeId {
        let [arg] = args else {
            return self.error_type;
        };
        let hint = is_numeric_literal(&arg.expr).then_some(register.elem);
        let arg_ty = self.check_expr_with_expected(&mut arg.expr, hint);
        if self.is_error(arg_ty) || !self.register_element_admitted(register, span) {
            return self.error_type;
        }
        if let Some(other) = self.register_operand(arg_ty) {
            if other.kind != register.kind {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch011,
                    span,
                );
                return self.error_type;
            }
            let before = self.errors.len();
            self.constrain_index_equal(register.extent, other.extent, span);
            if self.errors.len() != before || !self.register_element_admitted(&other, span) {
                return self.error_type;
            }
            let joined = self.lift_join_element((register.elem, None), (other.elem, None), span);
            if self.is_error(joined) {
                return self.error_type;
            }
            return self.register_result(register, joined);
        }
        if let LiftSide::Scalar(_) = self.lift_side(arg_ty) {
            self.unify_assign_issue(
                arg_ty,
                register.elem,
                arg.expr.span,
                radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
            );
            receiver_ty
        } else {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch011,
                span,
            );
            self.error_type
        }
    }

    /// `a ⊔ b` / `a ⊓ b` with a tensor or register receiver: the elementwise
    /// extremum against a scalar of the element type or a same-shape peer.
    ///
    /// The intrinsic dispatcher supplies a checked receiver and exactly one unchecked
    /// argument. This checks the argument in place, giving numeric literals the receiver
    /// element as context. Peer aggregates join element types; scalar peers are checked
    /// as assignments to the receiver element. Wrong carrier/arity silently returns
    /// `error_type` because the dispatcher owns admission; shape/element mismatches emit
    /// diagnostics. A scalar assignment diagnostic can coexist with the receiver result
    /// type, so a non-error result alone is not proof that checking succeeded.
    pub(in crate::passes::typecheck) fn check_tensor_extremum(
        &mut self,
        receiver_ty: TypeId,
        args: &mut [HirCallArg],
        span: radix_lexer::Span,
    ) -> TypeId {
        if let Some(register) = self.register_operand(receiver_ty) {
            return self.check_register_extremum(&register, receiver_ty, args, span);
        }
        let LiftSide::Tensor { elem, shape } = self.lift_side(receiver_ty) else {
            return self.error_type;
        };
        let [arg] = args else {
            return self.error_type;
        };
        let hint = is_numeric_literal(&arg.expr).then_some(elem);
        let arg_ty = self.check_expr_with_expected(&mut arg.expr, hint);
        if self.is_error(arg_ty) || !self.lift_element_admitted(elem, span) {
            return self.error_type;
        }
        match self.lift_side(arg_ty) {
            LiftSide::Tensor {
                elem: other,
                shape: other_shape,
            } => {
                let before = self.errors.len();
                self.constrain_index_equal(shape, other_shape, span);
                if self.errors.len() != before || !self.lift_element_admitted(other, span) {
                    return self.error_type;
                }
                let joined = self.lift_join_element((elem, None), (other, None), span);
                if self.is_error(joined) {
                    return self.error_type;
                }
                self.lift_result(joined, shape)
            }
            LiftSide::Register => {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch011,
                    span,
                );
                self.error_type
            }
            LiftSide::Scalar(_) => {
                self.unify_assign_issue(
                    arg_ty,
                    elem,
                    arg.expr.span,
                    radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
                );
                receiver_ty
            }
        }
    }

    /// Check tensor `vel` whose left operand has nullable elements.
    ///
    /// The caller has checked only the left operand; this checks `rhs` in place, including
    /// when the left element is invalid. A numeric literal gets the nullable payload as
    /// context. Same-shape tensors or scalar fallbacks are accepted, not registers. A
    /// nullable or `nihil` fallback keeps an optional element; other fallbacks remove it.
    /// `None` means the left carrier is not a tensor, without checking `rhs`. Known shape
    /// and carrier failures return `Some(error_type)`; assignment diagnostics can instead
    /// accompany a constructed tensor result. The caller must still reject diagnostics.
    /// Refuse a plain `vel` whose left operand is a tensor: the tensor itself is never none.
    ///
    /// Returns `None` for any other left operand. The fallback is still checked so its own
    /// errors are reported.
    pub(in crate::passes::typecheck) fn refuse_plain_tensor_coalesce(
        &mut self,
        lhs_ty: TypeId,
        lhs_span: radix_lexer::Span,
        rhs: &mut HirExpression,
    ) -> Option<TypeId> {
        let LiftSide::Tensor { .. } = self.lift_side(lhs_ty) else {
            return None;
        };
        self.check_expr(rhs);
        self.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::TensorCoalesceRequiresEach,
            lhs_span,
        );
        Some(self.error_type)
    }

    /// Type `t vel singula v`: each none cell of the tensor `t` becomes the scalar `v`.
    ///
    /// The result has `t`'s shape and the cells' payload type. A left operand that is not a
    /// tensor, a tensor whose cells are never none, or a fallback that is not a single cell
    /// value is refused by name.
    pub(in crate::passes::typecheck) fn check_coalesce_each(
        &mut self,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> TypeId {
        let lhs_ty = self.check_expr(lhs);
        if !matches!(self.lift_side(lhs_ty), LiftSide::Tensor { .. }) {
            self.check_expr(rhs);
            if self.resolve_inferred_type(lhs_ty) != self.error_type {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::CoalesceEachRequiresTensor,
                    lhs.span,
                );
            }
            return self.error_type;
        }
        self.check_tensor_coalesce(lhs_ty, lhs.span, rhs, true)
            .unwrap_or(self.error_type)
    }

    pub(in crate::passes::typecheck) fn check_tensor_coalesce(
        &mut self,
        lhs_ty: TypeId,
        lhs_span: radix_lexer::Span,
        rhs: &mut HirExpression,
        scalar_fill_only: bool,
    ) -> Option<TypeId> {
        let LiftSide::Tensor { elem, shape } = self.lift_side(lhs_ty) else {
            return None;
        };
        let Type::Option(inner) = self.types.get(self.resolve_inferred_type(elem)).clone() else {
            // Still check the fallback so a bad left element does not hide independent
            // errors in the right expression; the row itself remains rejected.
            self.check_expr(rhs);
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::TensorCoalesceElementNullableRequired,
                lhs_span,
            );
            return Some(self.error_type);
        };
        let rhs_ty = if is_numeric_literal(rhs) {
            self.check_expr_with_expected(rhs, Some(inner))
        } else {
            self.check_expr(rhs)
        };
        let fallback_elem = match self.lift_side(rhs_ty) {
            // `vel singula v` fills each cell with one value of the cell's type.
            LiftSide::Tensor { .. } if scalar_fill_only => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::CoalesceFallbackTypeMismatch,
                    rhs.span,
                );
                return Some(self.error_type);
            }
            LiftSide::Tensor {
                elem: other,
                shape: other_shape,
            } => {
                let before = self.errors.len();
                self.constrain_index_equal(shape, other_shape, rhs.span);
                if self.errors.len() != before {
                    return Some(self.error_type);
                }
                other
            }
            LiftSide::Register => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::CoalesceFallbackTypeMismatch,
                    rhs.span,
                );
                return Some(self.error_type);
            }
            LiftSide::Scalar(scalar) => scalar,
        };
        let element = match self
            .types
            .get(self.resolve_inferred_type(fallback_elem))
            .clone()
        {
            Type::Option(rhs_inner) => {
                self.unify_assign_issue(
                    rhs_inner,
                    inner,
                    rhs.span,
                    radix_diagnostics::DiagnosticId::CoalesceFallbackTypeMismatch,
                );
                self.types.option(inner)
            }
            Type::Primitive(Primitive::None) => self.types.option(inner),
            _ => {
                self.unify_assign_issue(
                    fallback_elem,
                    inner,
                    rhs.span,
                    radix_diagnostics::DiagnosticId::CoalesceFallbackTypeMismatch,
                );
                inner
            }
        };
        Some(self.lift_result(element, shape))
    }

    /// Check the `✓ ✗` value conditional with a boolean aggregate mask.
    /// The mask is a bool tensor, vector or matrix; the result retains that frame while
    /// its element comes from the branch join. Each branch must be a scalar or an
    /// aggregate of the mask's kind and shape.
    /// `mask_ty` is the already-checked condition type; `expected` is the
    /// enclosing expression's hint, whose element steers branch literals.
    /// Only two plain blocks — a lone tail expression each — form a select;
    /// any other shape is reported as a mask misused as a truth-value
    /// condition. Branch elements join like the arms of a conditional, with
    /// integer constants joining by value.
    ///
    /// `else_block == None` is not a select and is diagnosed before either branch is
    /// checked here. An absent `expected` supplies no literal context; a present tensor
    /// or register hint contributes only its element, not a frame constraint. The caller
    /// must already have checked `cond` and excluded branch catch handlers. Returns a
    /// same-mask-frame type or `error_type` after branch, shape, or join failures; an
    /// unrecognized mask carrier returns `error_type` without a diagnostic.
    pub(in crate::passes::typecheck) fn check_tensor_select(
        &mut self,
        cond: &HirExpression,
        mask_ty: TypeId,
        then_block: &mut HirBlock,
        else_block: Option<&mut HirBlock>,
        expected: Option<TypeId>,
    ) -> TypeId {
        let (mask_elem, frame) = match self.lift_side(mask_ty) {
            LiftSide::Tensor { elem, shape } => (elem, SelectFrame::Tensor(shape)),
            _ => match self.register_operand(mask_ty) {
                Some(register) => (register.elem, SelectFrame::Register(register)),
                None => return self.error_type,
            },
        };
        let span = cond.span;
        // A select is an expression form: both branches must be a lone tail
        // expression for the elementwise reading. A block with statements or
        // a missing else makes the construct a conditional, and a bool
        // aggregate is not a truth value — report that instead.
        let plain_branch = |block: &HirBlock| block.statements.is_empty() && block.expr.is_some();
        let Some(else_block) =
            else_block.filter(|block| plain_branch(block) && plain_branch(then_block))
        else {
            self.report_mask_not_truth_value(mask_ty, span);
            return self.error_type;
        };
        if !self.is_bool(mask_elem) {
            self.invalid_operand_types(radix_diagnostics::DiagnosticId::ConditionMustBeBool, span);
            return self.error_type;
        }
        let hint = expected.and_then(|ty| match self.lift_side(ty) {
            LiftSide::Tensor { elem, .. } => Some(elem),
            _ => self.register_operand(ty).map(|register| register.elem),
        });
        let then_side = self.check_select_branch(then_block, hint, &frame, span);
        let else_side = self.check_select_branch(else_block, hint, &frame, span);
        let (Some((then_elem, then_const)), Some((else_elem, else_const))) = (then_side, else_side)
        else {
            return self.error_type;
        };
        let joined = if let Some(joined) =
            self.integer_operand_join((then_elem, then_const), (else_elem, else_const), span)
        {
            joined
        } else {
            self.common_type_with_consts(
                (then_elem, then_const.map(|value| (value, value))),
                (else_elem, else_const.map(|value| (value, value))),
                span,
            )
        };
        if self.is_error(joined) {
            return self.error_type;
        }
        match frame {
            SelectFrame::Tensor(shape) => self.lift_result(joined, shape),
            SelectFrame::Register(register) => self.register_result(&register, joined),
        }
    }

    /// Check one select branch (a lone tail expression) and return the element
    /// type it contributes with its integer-constant value, if any. An
    /// aggregate branch must be the mask's kind and shape; a register branch
    /// beside a tensor mask (or the reverse) is a mismatch.
    ///
    /// Requires a statement-free block with a tail expression, as enforced by the select
    /// caller. `hint == None` means no context; even a present hint is used only for a
    /// numeric-literal tail. `None` means the block check failed or its frame mismatched.
    /// An aggregate contributes no single constant (`Some((elem, None))`); a scalar tail
    /// can retain its exact integer value for the later branch join.
    fn check_select_branch(
        &mut self,
        block: &mut HirBlock,
        hint: Option<TypeId>,
        frame: &SelectFrame,
        span: radix_lexer::Span,
    ) -> Option<(TypeId, Option<i128>)> {
        let literal = block.expr.as_deref().is_some_and(is_numeric_literal);
        let ty = self.check_block(block, hint.filter(|_| literal));
        if self.is_error(ty) {
            return None;
        }
        let konst = block.expr.as_deref().and_then(const_int_value);
        if let (SelectFrame::Register(mask), Some(branch)) = (frame, self.register_operand(ty)) {
            if branch.kind != mask.kind {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::CommonTypeMismatchOperand,
                    span,
                );
                return None;
            }
            let before = self.errors.len();
            self.constrain_index_equal(mask.extent, branch.extent, span);
            return (self.errors.len() == before).then_some((branch.elem, None));
        }
        match self.lift_side(ty) {
            LiftSide::Tensor {
                elem,
                shape: branch_shape,
            } => {
                let SelectFrame::Tensor(shape) = frame else {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::CommonTypeMismatchOperand,
                        span,
                    );
                    return None;
                };
                let before = self.errors.len();
                self.constrain_index_equal(*shape, branch_shape, span);
                (self.errors.len() == before).then_some((elem, None))
            }
            LiftSide::Register => {
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::CommonTypeMismatchOperand,
                    span,
                );
                None
            }
            LiftSide::Scalar(scalar) => Some((scalar, konst)),
        }
    }
}

/// What a select mask ranges over: a tensor's shape, or a register's kind and
/// extent. The result takes the same frame as its mask.
enum SelectFrame {
    /// A tensor mask: the result is `tensor<T, shape>`.
    Tensor(IndexId),
    /// A register mask: the result keeps the register's kind and extent.
    Register(RegisterOperand),
}
