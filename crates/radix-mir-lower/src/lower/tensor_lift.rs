//! Tensor operator classification and eager `TensorLift` construction.
//!
//! Expression lowering in `lower.rs` consults these classifiers before scalar short-circuit paths;
//! expression-valued conditionals in `control.rs` use the mask-select path. Inputs must be analyzed
//! HIR with types in the builder's arena. The typechecker owns operator admission, element types,
//! shape compatibility, and the requirement that select branches are lone tail expressions.
//!
//! This file recognizes tensor operands through access markers and aliases, then emits a typed
//! runtime intrinsic. Lift operands are lowered in operator order; select lowers mask, then value,
//! then else value, without introducing a branch to skip either value. Neither path short-circuits.
//! Whole-value equality returns the analyzed scalar boolean type, not an elementwise mask;
//! approximate-equality HIR operators select the elementwise equality/not-equality lifts instead.
//! Tensor-pair arithmetic not selected here continues through the arithmetic/glyph routes in
//! `lower.rs`; register vectors and matrices have separate classifiers in `register_lift.rs`.
//! No element loop, scalar broadcast, or element conversion is expanded here. The intrinsic and
//! analyzed result type carry those obligations to the execution backend. MIR intrinsic validation
//! checks arity, operand well-formedness, and result category, not element compatibility or equal
//! shapes; it cannot replace the semantic checks required on entry.
//!
//! Classifier `None` means this route does not handle the operand/operator pair. Emission `None`
//! means missing type information, no usable child operand, or a diagnosed missing select value;
//! child absence stops further operand emission, and earlier MIR is not rolled back. A child may
//! intentionally diverge rather than diagnose, so `None` alone does not distinguish the two. These
//! helpers perform no I/O or tensor computation themselves. `radix-mir` owns intrinsic validation;
//! the selected execution backend may still refuse a well-formed intrinsic.

#[allow(clippy::wildcard_imports)]
// Shared builder operations and HIR/MIR vocabulary are defined by the parent lowering module.
use super::*;
use radix_mir::MirShapedCompare;

impl FunctionBuilder<'_> {
    /// Recognize a tensor through access markers and aliases, without checking its shape/element.
    ///
    /// An absent expression type returns false without a diagnostic; matrices and register vectors
    /// are not tensors for this classifier. Shared access-marker peeling resolves aliases and
    /// removes at most one wrapper. A positive result does not establish semantic admission.
    pub(super) fn is_tensor_operand(&self, expr: &HirExpression) -> bool {
        expr.ty.is_some_and(|ty| {
            let payload = self.types.peel_access_marker(ty).1;
            matches!(self.normalized_type(payload), Type::Tensor(..))
        })
    }

    /// Select a binary tensor lift without evaluating either operand or validating their types.
    ///
    /// At least one operand must classify as a tensor. Basic arithmetic here requires exactly one
    /// tensor; whole equality requires two. True division, comparisons, logic, and coalescing use
    /// their listed lift forms with either combination. `None` requests another lowering route, not
    /// a diagnostic: it includes scalar-only input, missing operand types that prevent recognition,
    /// and tensor arithmetic handled elsewhere. Strict and ordinary equality share a whole-value
    /// lift; approximate equality selects an elementwise lift. The caller must supply an analyzed
    /// valid pair; this classifier does not require a non-tensor peer to be scalar or reject a mixed
    /// aggregate.
    pub(super) fn tensor_lift_binary_op(
        &self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
    ) -> Option<MirLiftOp> {
        let (left, right) = (self.is_tensor_operand(lhs), self.is_tensor_operand(rhs));
        if !left && !right {
            return None;
        }
        // Basic tensor/tensor arithmetic continues to the shaped arithmetic and glyph routes in
        // `lower.rs`; selecting a scalar lift here would bypass their operator-specific handling.
        let against_scalar = left != right;
        Some(match op {
            HirBinOp::Add if against_scalar => MirLiftOp::Add,
            HirBinOp::Sub if against_scalar => MirLiftOp::Sub,
            HirBinOp::Mul if against_scalar => MirLiftOp::Mul,
            HirBinOp::Div if against_scalar => MirLiftOp::Div,
            HirBinOp::Mod if against_scalar => MirLiftOp::Mod,
            HirBinOp::TrueDiv => MirLiftOp::TrueDiv,
            // Whole equality returns one verdict. A scalar peer is not handled by this route;
            // semantic admission, rather than this classifier, establishes operand compatibility.
            HirBinOp::Eq | HirBinOp::StrictEq if !against_scalar => MirLiftOp::WholeEq,
            HirBinOp::NotEq | HirBinOp::StrictNotEq if !against_scalar => MirLiftOp::WholeNotEq,
            HirBinOp::ApproxEq if !against_scalar && self.tensor_same_non_decimal_elem(lhs, rhs) => MirLiftOp::WholeEq,
            HirBinOp::ApproxNotEq if !against_scalar && self.tensor_same_non_decimal_elem(lhs, rhs) => {
                MirLiftOp::WholeNotEq
            }
            HirBinOp::Lt => MirLiftOp::Lt,
            HirBinOp::Gt => MirLiftOp::Gt,
            HirBinOp::LtEq => MirLiftOp::LtEq,
            HirBinOp::GtEq => MirLiftOp::GtEq,
            HirBinOp::And => MirLiftOp::And,
            HirBinOp::Or => MirLiftOp::Or,
            HirBinOp::Coalesce => MirLiftOp::Coalesce,
            _ => return None,
        })
    }

    fn tensor_same_non_decimal_elem(&self, lhs: &HirExpression, rhs: &HirExpression) -> bool {
        let (Some(lty), Some(rty)) = (lhs.ty, rhs.ty) else {
            return false;
        };
        let (Type::Tensor(le, _), Type::Tensor(re, _)) = (self.normalized_type(lty), self.normalized_type(rty)) else {
            return false;
        };
        let (le, re) = (*le, *re);
        self.types.equals(le, re)
            && !matches!(self.normalized_type(le), Type::Primitive(Primitive::Decimal))
            && !matches!(
                self.normalized_type(le),
                Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
            )
    }

    /// Select negation or logical-not for a typed tensor operand without lowering it.
    ///
    /// `None` means a non-tensor/untyped operand or bitwise-not, which this route does not support.
    /// Element-type validity is an upstream obligation; no error is recorded by this classifier.
    pub(super) fn tensor_lift_unary_op(&self, op: HirUnOp, operand: &HirExpression) -> Option<MirLiftOp> {
        if !self.is_tensor_operand(operand) {
            return None;
        }
        match op {
            HirUnOp::Neg => Some(MirLiftOp::Neg),
            HirUnOp::Not => Some(MirLiftOp::Not),
            HirUnOp::BitNot => None,
        }
    }

    /// Eagerly lower operands in slice order and emit one intrinsic with `expr`'s analyzed type.
    ///
    /// The caller supplies the operator's correct arity and compatible operand/result types; this
    /// helper does not check them, and an empty slice is not rejected locally. Original lowered
    /// operands are passed unchanged, without extra snapshots or scalar-expansion MIR. The runtime
    /// call's result operand is returned without executing the tensor operation. Operand order
    /// must not be canonicalized by tensor/scalar position: subtraction, division, and comparisons
    /// distinguish a scalar on the left from a scalar on the right.
    ///
    /// # Errors
    /// Returns `None` if an operand produces no value or the result type is absent. Missing result
    /// types are diagnosed by `expr_ty`, but child divergence need not add an error. Preceding
    /// operand effects already represented in MIR are not rolled back.
    pub(super) fn lower_tensor_lift(
        &mut self,
        op: MirLiftOp,
        operands: &[&HirExpression],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        // Tensor logic/coalescing must not inherit the scalar route's conditional RHS evaluation.
        let mut args = Vec::with_capacity(operands.len());
        for operand in operands {
            args.push(self.lower_expr_value(operand)?);
        }
        let ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(MirIntrinsic::TensorLift(op), args, ty, expr.span))
    }

    /// Classify a conditional as tensor select when its condition is a tensor rather than a scalar.
    ///
    /// This does not prove that the element type is boolean or that branches match its shape;
    /// semantic checking owns those facts. An absent condition type returns false.
    pub(super) fn is_tensor_select(&self, cond: &HirExpression) -> bool {
        self.is_tensor_operand(cond)
    }

    /// Store an eager tensor select into the caller's destination.
    ///
    /// The caller supplies a checked boolean mask, compatible result type, and branches containing
    /// only tail expressions. Only those tails are lowered here: mask first, then the then-value,
    /// then the else-value, regardless of mask contents. Both branches may therefore have effects,
    /// even when every mask element selects the same branch.
    /// A scalar branch is passed directly for intrinsic broadcasting; this helper does not require
    /// two tensor branch values. Destination storage must accept `ty`; success emits the select call
    /// and assignment without constructing a conditional CFG of its own.
    ///
    /// # Errors
    /// Missing branch tails add an unsupported-lowering error before any of the three operands is
    /// lowered. A child returning no operand stops the operation; its diagnostics, if any, and
    /// already emitted MIR are retained. Branch statements are not visited or rejected here; the
    /// typechecker enforces their absence.
    pub(super) fn lower_tensor_select(
        &mut self,
        cond: &HirExpression,
        then_block: &HirBlock,
        else_block: &HirBlock,
        destination: MirPlace,
        ty: MirType,
        span: Span,
    ) -> Option<()> {
        let (Some(then_value), Some(else_value)) = (then_block.expr.as_deref(), else_block.expr.as_deref()) else {
            self.errors.push(MirError::unsupported(
                span,
                "tensor select branch without a value before MIR lowering",
            ));
            return None;
        };
        // Semantic select admission permits only tail-expression branches, so ordinary block
        // traversal (and its branch/resource scopes) would model the wrong evaluation structure.
        let mask = self.lower_expr_value(cond)?;
        let then_operand = self.lower_expr_value(then_value)?;
        let else_operand = self.lower_expr_value(else_value)?;
        let value = self.runtime_call_value(
            MirIntrinsic::TensorLift(MirLiftOp::Select),
            vec![mask, then_operand, else_operand],
            ty,
            span,
        );
        self.assign(destination, value, ty, span);
        Some(())
    }

    /// Lower an internal fused shaped-comparison reduction into one
    /// [`MirIntrinsic::ShapedCompare`] call without allocating a boolean mask.
    ///
    /// Evaluates `left` then `right` strictly once in source order and preserves
    /// the predicate, aggregate family, broadcast direction, element type, and shape.
    pub(super) fn lower_shaped_compare_expr(
        &mut self,
        compare: &radix_types::shaped_compare::ShapedCompare<Box<HirExpression>>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let elem_ty = MirType::semantic(compare.ty.element);
        let mut left = self.lower_expr_value(compare.operands.left())?;
        if compare.broadcast() == radix_types::shaped_compare::ShapedCompareBroadcast::ScalarShape
            && matches!(left, MirOperand::Constant(_))
        {
            left = self.assign_temp(MirValueKind::Operand(left), elem_ty, compare.operands.left().span);
        }
        let mut right = self.lower_expr_value(compare.operands.right())?;
        if compare.broadcast() == radix_types::shaped_compare::ShapedCompareBroadcast::ShapeScalar
            && matches!(right, MirOperand::Constant(_))
        {
            right = self.assign_temp(MirValueKind::Operand(right), elem_ty, compare.operands.right().span);
        }
        let ty = self.expr_ty(expr)?;
        let mir_compare = MirShapedCompare {
            op: compare.op,
            family: compare.ty.family,
            broadcast: compare.broadcast(),
            element: elem_ty,
            shape: compare.ty.shape,
        };
        Some(self.runtime_call_value(MirIntrinsic::ShapedCompare(mir_compare), vec![left, right], ty, expr.span))
    }
}

#[cfg(test)]
#[path = "shaped_compare_test.rs"]
mod shaped_compare_tests;
