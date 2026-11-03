//! Sequential CPU execution of the typed MIR scan collective used by device-form lowering.
//!
//! `radix-mir-lower/src/lower/scan_device.rs` packs the helper operands; `runtime.rs` dispatches
//! `MirIntrinsic::Scan` here with a source tensor, captures and constant helper-function IDs.
//! The term helper receives captures, row-major coordinates and the source element; each grouping
//! helper receives its captures and coordinates. IDs and element types must belong to the runner's
//! validated program and type table. Host-reference scan lowering in
//! `radix-mir-lower/src/lower/scan.rs` instead emits an ordinary ordered loop.
//!
//! One accumulator per observed grouping-key tuple produces a new typed tensor with the source
//! shape; declared key domains bound accepted keys, not a preallocated dense state table. Reverse
//! traversal changes prefix order, not output positions. Rank, shape-product, helper-layout and
//! key-domain checks reject malformed input with `RunnerError`; exclusive extrema are explicitly
//! unsupported because this implementation has no identity for them. Scalar combination is owned
//! by `filum_grid::combine`, not the general arithmetic/store-policy machinery. Helper execution
//! and tensor reads use the normal runner paths, so their failures and effects propagate without
//! rollback. This module performs no direct host I/O and does not implement a parallel algorithm.

use super::{Runner, RunnerError, Value};
use radix_lexer::Span;
use radix_mir::{MirConstant, MirFunctionId, MirOperand, MirReduceOp, MirScanOp, MirScanTotal};
use radix_types::{NumericWidth, Primitive, Type};
use std::collections::BTreeMap;

/// Captures evaluated once at scan entry, followed by a program-local helper function identity.
type Helper = (Vec<Value>, MirFunctionId);

impl<H: super::Host + ?Sized> Runner<'_, H> {
    /// Evaluate a scan in traversal order and place each prefix at its original logical position.
    ///
    /// `args` is the source followed by term captures/function, then one captures/function group
    /// per key axis. No trailing arguments are accepted. An absent group uses the empty key, giving
    /// one global accumulator. Captures are evaluated in operand order before traversal and cloned
    /// for each invocation, not deep-copied; shared carriers remain shared. A zero-length source
    /// still evaluates captures and checks operand layout, but invokes no helper functions.
    ///
    /// The source shape is captured once, but its elements are read as traversal advances, not
    /// snapshotted. Each source read precedes the term, which precedes key helpers in axis order,
    /// including for exclusive prefixes. A failing key can therefore follow observable term
    /// effects. The caller must provide a live runner frame for helper invocation.
    ///
    /// Sum/product start with a floating identity only for a direct `fractus<f32>` result element
    /// type, and otherwise with a signed-integer identity. Combination does not promote mixed
    /// carriers: `Value::UInt` terms and floating terms without that f32 identity fail on first
    /// combine. Extrema seed from their first term instead. These paths do not apply narrow integer
    /// store policies or decimal/bignum arithmetic.
    ///
    /// # Errors
    ///
    /// Returns unsupported for exclusive min/max, internal errors for inconsistent descriptors,
    /// unsupported accumulator carriers or checked arithmetic overflow, and propagates operand,
    /// helper, source-read and result-construction failures. Out-of-domain keys use the tensor
    /// invalid-index message. Floating sum/product combines round to binary32 only for the direct
    /// `fractus<f32>` result element type; extrema keep the selected operand unchanged.
    pub(crate) fn eval_scan(
        &mut self,
        op: &MirScanOp,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let invalid = || RunnerError::internal(span, "scan intrinsic contract");
        if op.total == MirScanTotal::Exclusive
            && matches!(op.op, MirReduceOp::Max | MirReduceOp::Min)
        {
            return Err(RunnerError::unsupported(
                span,
                "scan_exclusive_extremum_unsupported",
            ));
        }
        let Value::Tensor(source) = self.eval_operand(args.first().ok_or_else(invalid)?, span)?
        else {
            return Err(invalid());
        };
        let shape = source.borrow().shape.clone();
        if shape.len() != usize::from(op.rank) {
            return Err(invalid());
        }
        let extents = shape
            .iter()
            .map(|n| usize::try_from(*n).map_err(|_| invalid()))
            .collect::<Result<Vec<_>, _>>()?;
        let length = extents
            .iter()
            .try_fold(1usize, |n, e| n.checked_mul(*e))
            .ok_or_else(invalid)?;
        let mut offset = 1;
        let term = self.scan_helper(args, &mut offset, op.term_captures, span)?;
        let mut keys = Vec::new();
        if let Some(group) = &op.group {
            for axis in &group.axes {
                keys.push(self.scan_helper(args, &mut offset, axis.captures, span)?);
            }
        }
        if offset != args.len() {
            return Err(invalid());
        }
        let float = matches!(
            self.types.get(op.result_element_ty.semantic_id()),
            Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32)
        );
        let identity = scan_identity(op.op, float);
        // Group keys need not be adjacent in traversal order: retain independent prefix state for
        // each tuple rather than resetting when the next element has a different key.
        let mut states: BTreeMap<Vec<i128>, Value> = BTreeMap::new();
        let mut output = vec![Value::Nil; length];
        let mut key = Vec::with_capacity(keys.len());
        for position in 0..length {
            let linear = if op.reverse {
                length - position - 1
            } else {
                position
            };
            // A zero extent makes length zero, so no coordinate decomposition can divide by zero.
            // Decode the source's row-major position even in reverse traversal. The helpers see
            // original coordinates and results retain those positions rather than being reversed.
            let mut remainder = linear;
            let mut coordinates = vec![Value::Int(0); extents.len()];
            for axis in (0..extents.len()).rev() {
                coordinates[axis] =
                    Value::Int(i64::try_from(remainder % extents[axis]).map_err(|_| invalid())?);
                remainder /= extents[axis];
            }
            let element = self
                .tensor_read_at(&source, linear, span)?
                .ok_or_else(invalid)?;
            let mut arguments = term.0.clone();
            arguments.extend(coordinates.iter().cloned());
            arguments.push(element);
            let value = self.invoke_runtime_values(term.1, arguments, span)?;
            key.clear();
            if let Some(group) = &op.group {
                for (helper, axis) in keys.iter().zip(&group.axes) {
                    let mut arguments = helper.0.clone();
                    arguments.extend(coordinates.iter().cloned());
                    let index = match self.invoke_runtime_values(helper.1, arguments, span)? {
                        Value::Int(value) => i128::from(value),
                        Value::UInt(value) => i128::from(value),
                        _ => return Err(invalid()),
                    };
                    if index
                        .checked_sub(axis.min)
                        .and_then(|n| u64::try_from(n).ok())
                        .is_none_or(|n| n >= axis.extent)
                    {
                        return Err(RunnerError::internal(
                            span,
                            radix_runtime_contract::tensor::ERR_ACCIPE_INVALID_INDEX,
                        ));
                    }
                    key.push(index);
                }
            }
            // Extrema seed from the first term, while identity-bearing reductions can also produce
            // an exclusive prefix before incorporating the current term.
            let previous = states.get_mut(key.as_slice());
            let previous_value = previous.as_deref().cloned().or_else(|| identity.clone());
            if op.total == MirScanTotal::Exclusive {
                output[linear] = previous_value.clone().ok_or_else(invalid)?;
            }
            let next = match previous_value {
                Some(previous) => {
                    scan_combine(op.op, previous, value, float).ok_or_else(invalid)?
                }
                None => value,
            };
            if op.total == MirScanTotal::Inclusive {
                output[linear] = next.clone();
            }
            if let Some(state) = previous {
                *state = next;
            } else {
                states.insert(key.clone(), next);
            }
        }
        super::runtime::tensor_value_typed(
            self.types,
            output,
            Some(op.result_element_ty.semantic_id()),
            shape,
            span,
        )
    }

    /// Consume `count` evaluated captures and one constant function operand from `args`. Advances
    /// `offset` only on success; rejects a short slice, offset overflow or nonconstant ID. Earlier
    /// capture evaluations are not rolled back on failure. The validator owns helper signature and
    /// capture-type checks; invocation resolves the ID and checks argument count. Coordinate and
    /// element parameter compatibility must come from lowering, not this operand decoder.
    fn scan_helper(
        &mut self,
        args: &[MirOperand],
        offset: &mut usize,
        count: u32,
        span: Span,
    ) -> Result<Helper, RunnerError> {
        let end = offset
            .checked_add(count as usize)
            .ok_or_else(|| RunnerError::internal(span, "scan helper arity"))?;
        let operands = args
            .get(*offset..end)
            .ok_or_else(|| RunnerError::internal(span, "scan helper captures"))?;
        let mut captures = Vec::with_capacity(operands.len());
        for operand in operands {
            captures.push(self.eval_operand(operand, span)?);
        }
        let Some(MirOperand::Constant(MirConstant::Function(function))) = args.get(end) else {
            return Err(RunnerError::internal(span, "scan helper function"));
        };
        *offset = end + 1;
        Ok((captures, *function))
    }
}

/// Initial prefix for supported identity-bearing reductions; `None` for extrema and other
/// operators. `float` selects both the sum/product identity carrier and binary32 combination path,
/// not a general numeric-type classification. Count always starts with a signed integer; its
/// boolean term is converted to zero or one by `scan_combine`.
fn scan_identity(op: MirReduceOp, float: bool) -> Option<Value> {
    Some(match op {
        MirReduceOp::Sum if float => Value::Float(0.0),
        MirReduceOp::Sum | MirReduceOp::Count => Value::Int(0),
        MirReduceOp::Product if float => Value::Float(1.0),
        MirReduceOp::Product => Value::Int(1),
        MirReduceOp::All => Value::Bool(true),
        MirReduceOp::Any => Value::Bool(false),
        _ => return None,
    })
}

/// Combine one term, handling boolean predicates and checked count before numeric dispatch. `None`
/// means a carrier/operator mismatch or overflow, which the caller treats as a scan-contract
/// failure. Numeric sum/product/extrema reuse `filum_grid::combine`, including its float NaN rules.
fn scan_combine(op: MirReduceOp, previous: Value, next: Value, float: bool) -> Option<Value> {
    match (op, previous, next) {
        (MirReduceOp::Count, Value::Int(count), Value::Bool(term)) => {
            Some(Value::Int(count.checked_add(i64::from(term))?))
        }
        (MirReduceOp::All, Value::Bool(a), Value::Bool(b)) => Some(Value::Bool(a && b)),
        (MirReduceOp::Any, Value::Bool(a), Value::Bool(b)) => Some(Value::Bool(a || b)),
        (op, previous, next) => super::filum_grid::combine(op, previous, next, float),
    }
}
