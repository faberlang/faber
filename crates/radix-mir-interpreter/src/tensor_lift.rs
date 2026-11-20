//! Eager MIR tensor lifts, scalar broadcasting, and whole-tensor equality in the interpreter.
//!
//! `runtime.rs` dispatches `MirIntrinsic::TensorLift` here and reuses `lift_element` for
//! list/queue/stack lifts. Operator admission belongs to semantic analysis; eager expression
//! lowering lives in `radix-mir-lower/src/lower/tensor_lift.rs`. Scalar carriers and arithmetic
//! live in `value.rs` and `exact_int.rs`. This module combines those operations with logical tensor
//! traversal, not device dispatch or tensor-to-tensor axis expansion.
//!
//! Inputs are a lift operator, current-frame MIR operands, a declared result type, and a source
//! span. Type IDs and prepared width facts must belong to the runner's type table. Public execution
//! starts from validated MIR, but intrinsic validation checks arity, operand validity, and result
//! category, not element compatibility or runtime shape equality. All operands are read in argument
//! order before element computation; selection, coalescing, and logic do not skip operand reads.
//! For an elementwise lift, at least one operand must be a tensor and all tensors must have exactly
//! the same runtime shape and logical count. Non-tensors broadcast unchanged at each position.
//! Whole equality instead requires two tensors and returns one boolean; different shapes are
//! unequal, not an error.
//!
//! Results use the operands' runtime shape, not the result type's shape descriptor. A direct tensor
//! result type supplies the element ID for float rounding and `store.rs` policy enforcement before
//! `runtime::tensor_value_typed` constructs fresh contiguous backing. Empty logical tensors retain
//! their shape and skip element computation. Layout/count checks respect the runtime's
//! empty-backing convention; they are not a complete validation of every possible view.
//!
//! Failures return `RunnerError` at the supplied span or propagate a delegated error. Shape
//! mismatch has a distinct issue. No diagnostics are rendered; there is no direct file or process
//! access. Reads use `runtime.rs` for views, residency synchronization, and custom edge callbacks,
//! so they can have effects or fail. Fresh outer backing does not imply a deep copy: cloned nested
//! aggregates can retain shared storage, and `store.rs` can update shared matrix elements in place.
//! Neither those writes nor read/callback effects roll back on a later error. The dispatcher
//! receives either the completed value or the first error; partial result backing is not returned.

use super::exact_int::{exact_neg, float_floor_rem, int_value};
use super::value::{
    Value, compare_values, ieee_maximum, ieee_minimum, numeric_binop, round_float, values_equal,
};
use super::{Runner, RunnerError};
use radix_lexer::Span;
use radix_mir::{MirBinOp, MirLiftOp, MirOperand, MirType};
use radix_runtime_contract::trap::text as trap_text;
use radix_types::{NumericWidth, Type, TypeId};

/// Issue used only for differing elementwise operand shapes, not whole-tensor inequality.
const ISSUE_SHAPE_MISMATCH: &str = "runner_tensor_lift_shape_mismatch";
/// Scalar-compatible trap text when true division has two bounded integers and a zero divisor.
const DIVISION_FAILED: &str = trap_text::NUMERUS_DIVISION_FAILED;

impl<H: super::Host + ?Sized> Runner<'_, H> {
    /// Evaluate one lifted operator, broadcasting non-tensors over logical tensor positions.
    ///
    /// `args` must match `op.arity()` and refer to readable values in the current runner context.
    /// Arity is checked before reading any operand; subsequent reads run in slice order until the
    /// first failure. Semantic analysis must already have established operator/carrier
    /// compatibility: neither this method nor MIR intrinsic validation repeats typechecking.
    /// Operands retain shared tensor handles, not snapshots of all cells. For elementwise lifts,
    /// reads run in argument order within each position, followed by the result store; a callback
    /// or nested store can therefore affect later reads.
    ///
    /// Whole equality needs exactly two tensors and returns `Value::Bool` without consulting
    /// `return_ty`. Other operations require at least one tensor; all tensor operands must have
    /// identical runtime shapes and logical lengths. Even a rank-zero or one-element tensor must
    /// match exactly: only non-tensors broadcast. A zero logical count still checks operands and
    /// shape/count metadata but skips all per-element carrier, arithmetic, and store checks.
    ///
    /// `return_ty` must use this runner's type table. Only a direct `Type::Tensor` supplies an
    /// element type; aliases and other types take the untyped fallback in `lift_element`. The
    /// static result shape is not checked here. Success constructs a fresh contiguous tensor of the
    /// common runtime shape. Dense backing is used only when reads preserve carriers and finite
    /// float bits; NaN payloads need not be preserved. Cloned aggregate elements may still share
    /// interior storage with an operand.
    ///
    /// # Errors
    ///
    /// Returns runner errors for arity/type mismatch, differing tensor shapes, detected backing or
    /// layout failures, invalid extents/count overflow, scalar failures, or element-store traps.
    /// Operand reads, residency/edge callbacks, and result construction propagate their errors.
    /// Processing stops at the first error; no partial tensor is returned. Read/callback effects
    /// and in-place updates to shared nested aggregates are not undone.
    ///
    /// # Panics
    ///
    /// An out-of-range type ID or conflicting borrow of a tensor cell can panic.
    pub(crate) fn eval_tensor_lift(
        &mut self,
        op: MirLiftOp,
        args: &[MirOperand],
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if args.len() != op.arity() {
            return Err(RunnerError::internal(span, "tensor lift arity"));
        }
        let operands = args
            .iter()
            .map(|arg| self.eval_operand(arg, span))
            .collect::<Result<Vec<_>, _>>()?;
        // Equality across shapes is a legitimate false result, so handle it before the common shape
        // check that rejects differing shapes for elementwise operations.
        if matches!(op, MirLiftOp::WholeEq | MirLiftOp::WholeNotEq) {
            let same = self.tensors_whole_equal(&operands, span)?;
            return Ok(Value::Bool(same == (op == MirLiftOp::WholeEq)));
        }
        // Check shapes before counts so a shape disagreement keeps its distinct issue even when
        // an operand's backing would also fail validation.
        let shape = lift_shape(&operands, span)?;
        let count = lift_count(&operands, span)?;
        let element = self.lift_result_element(return_ty);
        let mut data = Vec::with_capacity(count);
        for index in 0..count {
            let mut picked = Vec::with_capacity(operands.len());
            // Read every arm before choosing a result: even an unselected tensor can have a
            // residency failure or custom edge effect. Logical reads also preserve view order;
            // indexing the backing directly would bypass both layout and edge resolution.
            for value in &operands {
                picked.push(match value {
                    Value::Tensor(cell) => {
                        self.tensor_read_at(cell, index, span)?.ok_or_else(|| {
                            RunnerError::internal(span, "tensor lift layout is invalid")
                        })?
                    }
                    other => other.clone(),
                });
            }
            data.push(self.lift_element(op, &picked, element, span)?);
        }
        super::runtime::tensor_value_typed(self.types, data, element, shape, span)
    }

    /// Compare exactly two whole tensors by runtime shape and scalar `values_equal` semantics.
    ///
    /// A shape difference returns `false` before count/backing checks. Equal shapes first pass
    /// `lift_count`, then compare pairs in logical row-major order, left read before right read.
    /// The first unequal pair ends traversal, so later layout/callback failures are not observed.
    /// This is an equality query, not a full integrity check. Equal-shaped empty tensors compare
    /// equal. There is no identity shortcut: a float NaN element makes a tensor unequal to itself.
    ///
    /// Non-tensors, detected backing/count failures, or missing logical cells return `RunnerError`;
    /// delegated read errors propagate. `Some(Value::Nil)` is an ordinary value to compare, unlike
    /// a missing cell. Callers must not retain a mutable borrow of either tensor cell.
    fn tensors_whole_equal(&mut self, operands: &[Value], span: Span) -> Result<bool, RunnerError> {
        let [Value::Tensor(left), Value::Tensor(right)] = operands else {
            return Err(RunnerError::internal(
                span,
                "tensor equality needs two tensor operands",
            ));
        };
        if left.borrow().shape != right.borrow().shape {
            return Ok(false);
        }
        let count = lift_count(operands, span)?;
        for index in 0..count {
            let l = self.tensor_read_at(left, index, span)?;
            let r = self.tensor_read_at(right, index, span)?;
            let (Some(l), Some(r)) = (l, r) else {
                return Err(RunnerError::internal(
                    span,
                    "tensor equality layout is invalid",
                ));
            };
            if !values_equal(&l, &r) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Extract a direct tensor result's semantic element ID from this runner's type table.
    ///
    /// `None` means any non-tensor type, including an alias or access wrapper not normalized by the
    /// producer; it does not mean unresolved element inference. The shape descriptor and MIR layout
    /// ID are ignored. An out-of-range semantic type ID panics through `TypeTable::get`.
    fn lift_result_element(&self, ty: MirType) -> Option<TypeId> {
        match self.types.get(ty.semantic_id()) {
            Type::Tensor(element, _) => Some(*element),
            _ => None,
        }
    }

    /// Apply a scalar operator to one picked element tuple, then enforce the destination policy.
    ///
    /// The tensor and list/queue/stack lift paths share this dispatch. The caller supplies at least
    /// `op.arity()` values in operator order; extra values are ignored. Values have already been
    /// read, so selection/coalescing choose a carrier without suppressing input effects. `Coalesce`
    /// treats only `Value::Nil` as absent. Boolean `And`/`Or` can skip the right carrier's
    /// `as_bool` check, but that does not undo the caller's eager read.
    ///
    /// `Add`, `Sub`, `Mul`, `Div`, and `Mod` use `numeric_binop`, not text concatenation or decimal
    /// arithmetic. Bounded results must fit `[-2^63, 2^64 - 1]` before destination-width
    /// checks; unbounded integer dispatch follows the scalar helper. Integer division floors and
    /// remainder follows the divisor's sign. Equality and ordered predicates use the shared scalar
    /// comparisons, including exact mixed integer/float comparison and IEEE NaN behavior.
    ///
    /// A supplied `element` must belong to this runner's type table and have well-founded aliases.
    /// Its effective numeric width controls arithmetic, defaulting to `I64` for a nonnumeric type.
    /// `None` also uses `I64` but skips final declared-float rounding and the implicit store. It is
    /// not a request to infer an element type from the values. Arithmetic rounding follows
    /// `round_float` (currently f32 rounding for f16/bf16 arithmetic); no additional narrow-format
    /// slot conversion is performed here.
    ///
    /// With `Some(element)`, even a selected existing value passes through declared-float rounding
    /// and `store_tensor_element` at an unnamed element site. This can trap, wrap, or saturate
    /// under the destination policy; it is not a general carrier conversion or compatibility check.
    /// Container policies recurse into nested values. In particular, a selected matrix can be
    /// updated in place through its shared handle; cloning the selected carrier does not isolate
    /// such updates or roll them back if a later element fails.
    ///
    /// # Errors
    ///
    /// Returns scalar arithmetic/type errors or implicit-store traps and propagates delegated store
    /// failures. Whole equality is refused here because shape/traversal require whole tensors.
    /// Decimal arithmetic is not dispatched here; true division and extrema accept only the bounded
    /// integer/float carriers described by their helpers.
    ///
    /// # Panics
    ///
    /// Too few values for an indexed operation, out-of-range element IDs, or conflicting aggregate
    /// borrows in equality/store helpers can panic.
    pub(crate) fn lift_element(
        &mut self,
        op: MirLiftOp,
        v: &[Value],
        element: Option<TypeId>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let width = element
            .and_then(|ty| self.prepared.width_facts.effective(self.types, ty))
            .unwrap_or(NumericWidth::I64);
        let computed = match op {
            MirLiftOp::Add => numeric_binop(
                v[0].clone(),
                v[1].clone(),
                MirBinOp::Add,
                |a, b| a + b,
                width,
                span,
            )?,
            MirLiftOp::Sub => numeric_binop(
                v[0].clone(),
                v[1].clone(),
                MirBinOp::Sub,
                |a, b| a - b,
                width,
                span,
            )?,
            MirLiftOp::Mul => numeric_binop(
                v[0].clone(),
                v[1].clone(),
                MirBinOp::Mul,
                |a, b| a * b,
                width,
                span,
            )?,
            MirLiftOp::Div => numeric_binop(
                v[0].clone(),
                v[1].clone(),
                MirBinOp::Div,
                |a, b| a / b,
                width,
                span,
            )?,
            // Float remainder must keep the divisor's sign, just as in scalar evaluation; Rust's
            // `%` would instead keep the dividend's sign.
            MirLiftOp::Mod => numeric_binop(
                v[0].clone(),
                v[1].clone(),
                MirBinOp::Mod,
                float_floor_rem,
                width,
                span,
            )?,
            MirLiftOp::TrueDiv => true_divide(&v[0], &v[1], width, span)?,
            MirLiftOp::Neg => negate(&v[0], width, span)?,
            MirLiftOp::Not => Value::Bool(!v[0].as_bool(span)?),
            MirLiftOp::Eq => Value::Bool(values_equal(&v[0], &v[1])),
            MirLiftOp::NotEq => Value::Bool(!values_equal(&v[0], &v[1])),
            MirLiftOp::Lt => compare_values(v[0].clone(), v[1].clone(), MirBinOp::Lt, span)?,
            MirLiftOp::Gt => compare_values(v[0].clone(), v[1].clone(), MirBinOp::Gt, span)?,
            MirLiftOp::LtEq => compare_values(v[0].clone(), v[1].clone(), MirBinOp::LtEq, span)?,
            MirLiftOp::GtEq => compare_values(v[0].clone(), v[1].clone(), MirBinOp::GtEq, span)?,
            MirLiftOp::And => Value::Bool(v[0].as_bool(span)? && v[1].as_bool(span)?),
            MirLiftOp::Or => Value::Bool(v[0].as_bool(span)? || v[1].as_bool(span)?),
            MirLiftOp::Coalesce => {
                if matches!(v[0], Value::Nil) {
                    v[1].clone()
                } else {
                    v[0].clone()
                }
            }
            MirLiftOp::Max => extremum(&v[0], &v[1], true, span)?,
            MirLiftOp::Min => extremum(&v[0], &v[1], false, span)?,
            MirLiftOp::Select => {
                if v[0].as_bool(span)? {
                    v[1].clone()
                } else {
                    v[2].clone()
                }
            }
            MirLiftOp::WholeEq | MirLiftOp::WholeNotEq => {
                return Err(RunnerError::internal(
                    span,
                    "whole-tensor equality is not an elementwise lift",
                ));
            }
        };
        let Some(element) = element else {
            return Ok(computed);
        };
        // Enforce the destination even for Select/Coalesce, which may simply clone an input.
        // Arithmetic overflow is decided by the scalar helpers before this slot policy runs.
        let computed = self.apply_declared_float_width(computed, element);
        self.store_tensor_element(element, computed, span)
    }
}

/// Clone the first tensor's runtime shape and require every later tensor to match it exactly.
///
/// Non-tensors are ignored, not treated as rank-zero tensors; there is no axis/extent broadcasting.
/// This compares metadata only: extent validity, logical counts, and backing are checked separately
/// by `lift_count` and logical reads. Returns the named shape-mismatch issue on disagreement and an
/// internal error for empty/scalar-only operands. Tensor cells must be free of mutable borrows.
fn lift_shape(operands: &[Value], span: Span) -> Result<Vec<i64>, RunnerError> {
    let mut shape: Option<Vec<i64>> = None;
    for operand in operands {
        let Value::Tensor(cell) = operand else {
            continue;
        };
        let borrowed = cell.borrow();
        match &shape {
            Some(seen) if *seen != borrowed.shape => {
                return Err(RunnerError::internal_with_issue(
                    span,
                    format!(
                        "tensor lift shapes {:?} and {:?} differ",
                        seen, borrowed.shape
                    ),
                    ISSUE_SHAPE_MISMATCH,
                ));
            }
            Some(_) => {}
            None => shape = Some(borrowed.shape.clone()),
        }
    }
    shape.ok_or_else(|| RunnerError::internal(span, "tensor lift has no tensor operand"))
}

/// Require a common logical count and reject each tensor's detected backing/layout mismatches.
///
/// This does not compare shapes: elementwise callers run `lift_shape` first, and whole equality
/// compares shapes itself. `logical_len` rejects invalid extents or `usize` product overflow but
/// preserves the empty-backing sentinel as zero elements, even with nonzero shape metadata. Rank
/// zero (`[]`) has one element with backing and zero without it.
///
/// `has_contiguous_backing_mismatch` checks recognized contiguous owners and affine view bounds;
/// it is not a full layout proof, particularly with lazy edge history. Remaining failures surface
/// during logical reads rather than by requiring every backing length to equal the logical count.
/// Non-tensors are ignored. Returns an internal error at `span` for no tensor operand, count
/// disagreement, or a detected layout/count problem; conflicting mutable cell borrows can panic.
fn lift_count(operands: &[Value], span: Span) -> Result<usize, RunnerError> {
    let mut count: Option<usize> = None;
    for operand in operands {
        let Value::Tensor(cell) = operand else {
            continue;
        };
        let tensor = cell.borrow();
        if tensor.has_contiguous_backing_mismatch() {
            return Err(RunnerError::internal(
                span,
                "tensor lift backing-length mismatch",
            ));
        }
        // A view's allocation may exceed its live window, and empty backing is a supported
        // zero-element sentinel. Comparing raw allocation lengths would reject valid operands.
        let len = tensor
            .logical_len()
            .ok_or_else(|| RunnerError::internal(span, "tensor lift shape overflow"))?;
        if count.is_some_and(|seen| seen != len) {
            return Err(RunnerError::internal(
                span,
                "tensor lift backing-length mismatch",
            ));
        }
        count = Some(len);
    }
    count.ok_or_else(|| RunnerError::internal(span, "tensor lift has no tensor operand"))
}

/// Read `Float`, bounded `Int`, or `UInt` as binary64, allowing large-integer precision loss.
///
/// This is not the general conversion path: `Dec`, `Magnus`, booleans, and all other carriers
/// return a numeric-operand mismatch at `span`. Floats, including NaN/infinities, pass unchanged.
#[allow(clippy::cast_precision_loss)] // integer to float widening is the intent
fn as_f64(value: &Value, span: Span) -> Result<f64, RunnerError> {
    match value {
        Value::Float(f) => Ok(*f),
        Value::Int(v) => Ok(*v as f64),
        Value::UInt(v) => Ok(*v as f64),
        _ => Err(RunnerError::internal(
            span,
            "tensor lift numeric operand mismatch",
        )),
    }
}

/// Compute true division through binary64, rounding only the quotient when `width` is floating.
///
/// Two bounded integer carriers with a zero divisor trap before widening, using the scalar division
/// issue. A float on either side instead uses IEEE division, including zeros, infinities, and NaNs.
/// Unlike `numeric_binop`, operands are not rounded to `width` before division. Nonfloating widths
/// leave the binary64 quotient unchanged; floating widths use `round_float`, not slot conversion.
/// Unsupported carriers return `as_f64`'s mismatch error. The caller applies destination store
/// policy.
fn true_divide(
    left: &Value,
    right: &Value,
    width: NumericWidth,
    span: Span,
) -> Result<Value, RunnerError> {
    // Inspect carriers before widening: an integer zero traps only for an integer pair, whereas
    // a float zero (or a float numerator over integer zero) follows IEEE division.
    let divisor_is_zero = int_value(right) == Some(0);
    if int_value(left).is_some() && divisor_is_zero {
        return Err(RunnerError::internal(span, DIVISION_FAILED));
    }
    let quotient = as_f64(left, span)? / as_f64(right, span)?;
    Ok(Value::Float(if width.is_float() {
        round_float(quotient, width)
    } else {
        quotient
    }))
}

/// Negate through exact integer dispatch first, otherwise flip a float's sign without rounding.
///
/// `exact_neg` includes unbounded integer handling and bounded overflow errors. Its `None` means
/// try the float carrier, not that negation failed. Other carriers return a numeric mismatch at
/// `span`. The caller performs any final float-width rounding and destination store enforcement.
fn negate(value: &Value, width: NumericWidth, span: Span) -> Result<Value, RunnerError> {
    if let Some(result) = exact_neg(value, width, span) {
        return result;
    }
    match value {
        Value::Float(f) => Ok(Value::Float(-f)),
        _ => Err(RunnerError::internal(
            span,
            "tensor lift numeric operand mismatch",
        )),
    }
}

/// Choose a maximum (`larger`) or minimum from a scalar pair without destination conversion.
///
/// Bounded integer pairs compare exactly through `i128`, keeping the original selected carrier and
/// preferring the left on ties. Otherwise `as_f64` admits only bounded integers/floats, possibly
/// losing integer precision; IEEE `maximum`/`minimum` propagate NaN and prefer +0/-0 respectively.
/// No operand-width rounding occurs here. Unsupported carriers return a mismatch at `span`; the
/// caller applies result rounding and store policy.
fn extremum(left: &Value, right: &Value, larger: bool, span: Span) -> Result<Value, RunnerError> {
    if let (Some(a), Some(b)) = (int_value(left), int_value(right)) {
        let pick_left = if larger { a >= b } else { a <= b };
        return Ok(if pick_left {
            left.clone()
        } else {
            right.clone()
        });
    }
    let (a, b) = (as_f64(left, span)?, as_f64(right, span)?);
    Ok(Value::Float(if larger {
        ieee_maximum(a, b)
    } else {
        ieee_minimum(a, b)
    }))
}
