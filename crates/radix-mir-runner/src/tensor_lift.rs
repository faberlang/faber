//! Elementwise MIR operator evaluation over tensor values with scalar broadcasting.
//!
//! `runtime.rs` dispatches tensor lifts here and reuses `lift_element` for vector operations.
//! Operands are evaluated in argument order before any element computation: logical operators and
//! selection do not short-circuit operand evaluation. At least one tensor is required for an
//! elementwise tensor lift; all tensor shapes and logical lengths must agree. Whole-tensor equality
//! instead returns one boolean and treats different shapes as unequal, not as a shape error.
//!
//! Element computation reuses scalar numeric/comparison helpers, then applies declared float width
//! and the result element's implicit-store policy from `store.rs`. The result is a newly
//! constructed typed tensor with the common shape, including empty tensors. Semantic element IDs
//! must belong to the runner's type table; shape metadata and reads are checked, not trusted as
//! backing indices.
//!
//! Arity, shape, layout, arithmetic and store failures return `RunnerError`; ordinary shape
//! mismatch has its own issue identity. Tensor reads use the runtime's lazy-view/residency path and
//! can fail or run callbacks. This module does no direct host I/O and does not write source
//! tensors.

use super::exact_int::{exact_neg, float_floor_rem, int_value};
use super::value::{
    Value, compare_values, ieee_maximum, ieee_minimum, numeric_binop, round_float,
    values_equal,
};
use super::{Runner, RunnerError};
use radix_lexer::Span;
use radix_mir::{MirBinOp, MirLiftOp, MirOperand, MirType};
use radix_types::{NumericWidth, Type, TypeId};

/// Named internal issue for tensor operands with different shapes in an elementwise lift.
const ISSUE_SHAPE_MISMATCH: &str = "runner_tensor_lift_shape_mismatch";
/// Scalar-compatible failure text for true division of integer carriers by integer zero.
const DIVISION_FAILED: &str = "numerus division failed";

impl<H: super::Host + ?Sized> Runner<'_, H> {
    /// Evaluate one lifted operator, broadcasting scalars over every logical tensor position.
    ///
    /// `args` must match `op.arity()`. Whole equality needs exactly two tensor operands; other
    /// operations require at least one tensor with all tensor operands agreeing in shape/count.
    /// `return_ty` supplies the result element type only when it is a direct tensor type. An empty
    /// tensor still checks operands and shape but computes no element results.
    ///
    /// # Errors
    ///
    /// Returns runner errors for arity/type mismatch, differing tensor shapes, invalid backing or
    /// logical-size overflow, missing logical elements, scalar operation failures or element-store
    /// traps. Operand evaluation and typed result-construction errors propagate unchanged.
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
        let shape = lift_shape(&operands, span)?;
        let count = lift_count(&operands, span)?;
        let element = self.lift_result_element(return_ty);
        let mut data = Vec::with_capacity(count);
        for index in 0..count {
            let mut picked = Vec::with_capacity(operands.len());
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

    /// `≡` over two whole tensors: the same shape and every element pair `≡`. A shape difference is
    /// `false`, never an error; NaN is not `≡` to anything, so a tensor holding one is not `≡` to
    /// itself. Reads stop at the first unequal pair; a read/layout failure before that point is an
    /// error, not inequality.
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

    /// Extract a direct tensor result's semantic element ID; `None` for any other type, including
    /// an alias that has not already been normalized by the producer.
    fn lift_result_element(&self, ty: MirType) -> Option<TypeId> {
        match self.types.get(ty.semantic_id()) {
            Type::Tensor(element, _) => Some(*element),
            _ => None,
        }
    }

    /// Apply a scalar operator to one picked element tuple, then enforce the destination policy.
    ///
    /// The caller must provide at least `op.arity()` values. Values are already evaluated, although
    /// selection/coalescing inspect only the chosen arm's carrier. `element == None` uses the
    /// numeric `i64` fallback and skips final width/store enforcement. A known element type must
    /// belong to this runner's table.
    ///
    /// # Errors
    ///
    /// Returns scalar arithmetic/type errors or implicit-store traps. Whole equality is refused
    /// here because shape and traversal belong to `tensors_whole_equal`, not to one element.
    ///
    /// # Panics
    ///
    /// Indexing can panic if the caller supplies fewer values than the selected operation needs.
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
        let computed = self.apply_declared_float_width(computed, element);
        self.store_tensor_element(element, computed, span)
    }
}

/// Require a common tensor shape, ignoring scalar operands rather than treating them as rank zero.
/// Returns a named shape-mismatch error on disagreement and an internal error if no tensor exists.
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

/// Require equal logical lengths and valid contiguous backing for every tensor operand.
/// Lazy/strided tensors are checked by logical reads later, not by equating backing length with
/// logical length. Returns an internal error for shape overflow, count disagreement or no tensor.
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

/// Widen `Float`, `Int` or `UInt` to binary64, accepting loss of large-integer mantissa precision.
/// Other carriers return a numeric-operand mismatch rather than a general conversion.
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

/// Compute `÷` through binary64 intermediates, then round the quotient at a known float width. Two
/// integer carriers with a zero divisor trap before widening. Float/mixed operands use IEEE
/// division (including zero/infinities/NaN); unsupported carriers fail through `as_f64`.
fn true_divide(
    left: &Value,
    right: &Value,
    width: NumericWidth,
    span: Span,
) -> Result<Value, RunnerError> {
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

/// Prefer exact integer negation; otherwise negate a float or reject a nonnumeric carrier.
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

/// `⤒`/`⤓` on one element pair: exact for integers, IEEE `maximum`/`minimum` for floats. Mixed
/// integer/float pairs widen through binary64; integer ties retain the left carrier. Unsupported
/// numeric carriers return an error rather than being coerced.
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
