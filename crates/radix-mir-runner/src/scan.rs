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
//! and tensor reads use the normal runner paths, so failures and effects propagate without rollback.
//! A two-pass blocked scan (local block scans, block-prefix fold, then offset application) uses the
//! same fixed 1,024-lane block width as float grid products. Float sums instead use one exact
//! accumulator per key and round each requested prefix once; other operators use the blocked order
//! and round binary32 at each combination. Reverse traversal preserves output positions. This module
//! performs no direct host I/O and does not implement a parallel algorithm.

use super::{Runner, RunnerError, Value};
use radix_lexer::Span;
use radix_mir::{MirConstant, MirFunctionId, MirOperand, MirReduceOp, MirScanOp, MirScanTotal};
use radix_types::{NumericWidth, Primitive, Type};
use std::collections::BTreeMap;

use super::filum_grid::FLOAT_GRID_REDUCE_BLOCK_SIZE;
use super::runtime::FloatSum;

/// Captures evaluated once at scan entry, followed by a program-local helper function identity.
type Helper = (Vec<Value>, MirFunctionId);

impl<H: super::Host + ?Sized> Runner<'_, H> {
    /// Evaluate a scan in the canonical two-pass blocked order and place each prefix at its
    /// original logical position. Terms and grouping keys are evaluated once in traversal order;
    /// each 1,024-term block is scanned locally, block totals are folded into exclusive offsets,
    /// then offsets are combined with each local result. The CPU device engine invokes this whole
    /// call in the chunk owning workgroup zero for every worker count.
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
    /// Float sums compute each inclusive or exclusive prefix exactly and round at the declared
    /// result width. Other operations use the canonical blocked order and scalar combiner; binary32
    /// combinations round at each step. Integer and other float carriers retain native precision.
    ///
    /// # Errors
    ///
    /// Returns unsupported for exclusive min/max, internal errors for inconsistent descriptors,
    /// unsupported accumulator carriers or checked arithmetic overflow, and propagates operand,
    /// helper, source-read and result-construction failures. Out-of-domain keys use the tensor
    /// invalid-index message. Float sums round only at requested prefixes; other binary32
    /// sum/product combinations round at each combine. Extrema seed from their first term.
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
        let result_type = self.types.get(op.result_element_ty.semantic_id());
        let float_width = match result_type {
            Type::Primitive(Primitive::Fractus) => Some(NumericWidth::F64),
            Type::SizedNumeric(Primitive::Fractus, width) | Type::PolicyFloat(_, width)
                if width.is_float() =>
            {
                Some(*width)
            }
            _ => None,
        };
        let identity = scan_identity(op.op, result_type);
        // Evaluate source terms and keys once in traversal order. Arithmetic is then performed in
        // fixed-size blocks, preserving the helper call order while making the scan's numeric order
        // independent of CPU worker partitioning.
        let mut terms = Vec::with_capacity(length);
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
            terms.push((linear, key.clone(), value));
        }
        let output = blocked_scan(
            op.op,
            op.total,
            terms,
            length,
            identity.as_ref(),
            float_width,
        )
        .ok_or_else(invalid)?;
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

/// Execute the canonical scan order on pre-evaluated terms in traversal order. Floating sums
/// compute each inclusive or exclusive prefix exactly, then round at the declared width; other
/// operators use the canonical blocked scan order and scalar combiner.
fn blocked_scan(
    op: MirReduceOp,
    total: MirScanTotal,
    terms: Vec<(usize, Vec<i128>, Value)>,
    length: usize,
    identity: Option<&Value>,
    float_width: Option<NumericWidth>,
) -> Option<Vec<Value>> {
    let mut output = vec![Value::Nil; length];
    if op == MirReduceOp::Sum
        && let Some(width) = float_width
    {
        let mut sums: BTreeMap<Vec<i128>, FloatSum> = BTreeMap::new();
        for (position, key, value) in terms {
            let sum = sums.entry(key).or_default();
            if total == MirScanTotal::Exclusive {
                output[position] =
                    Value::Float(super::value::round_float_at_slot(sum.total()?, width));
            }
            sum.add(&value)?;
            if total == MirScanTotal::Inclusive {
                output[position] =
                    Value::Float(super::value::round_float_at_slot(sum.total()?, width));
            }
        }
        return Some(output);
    }
    let round_f32 = float_width == Some(NumericWidth::F32);
    let mut block_totals = Vec::with_capacity(terms.len().div_ceil(FLOAT_GRID_REDUCE_BLOCK_SIZE));

    for block in terms.chunks(FLOAT_GRID_REDUCE_BLOCK_SIZE) {
        let mut states: BTreeMap<Vec<i128>, Value> = BTreeMap::new();
        for (position, key, value) in block {
            let previous = states
                .get(key.as_slice())
                .cloned()
                .or_else(|| identity.cloned());
            if total == MirScanTotal::Exclusive {
                output[*position] = previous.clone()?;
            }
            let next = match previous {
                Some(previous) => scan_combine(op, previous, value.clone(), round_f32)?,
                None => value.clone(),
            };
            if total == MirScanTotal::Inclusive {
                output[*position] = next.clone();
            }
            states.insert(key.clone(), next);
        }
        block_totals.push(states);
    }

    // At each block boundary, snapshot the exclusive prefix for keys present in this block, then
    // fold this block's totals into the running prefix. Binary32 operations round in scan_combine
    // at every prefix and offset addition, just as they do in each local block.
    let mut prefixes: BTreeMap<Vec<i128>, Value> = BTreeMap::new();
    let mut block_offsets = Vec::with_capacity(block_totals.len());
    for totals in &block_totals {
        let mut offsets = BTreeMap::new();
        for key in totals.keys() {
            if let Some(offset) = prefixes
                .get(key.as_slice())
                .cloned()
                .or_else(|| identity.cloned())
            {
                offsets.insert(key.clone(), offset);
            }
        }
        for (key, block_total) in totals {
            let next = match prefixes
                .get(key.as_slice())
                .cloned()
                .or_else(|| identity.cloned())
            {
                Some(previous) => scan_combine(op, previous, block_total.clone(), round_f32)?,
                None => block_total.clone(),
            };
            prefixes.insert(key.clone(), next);
        }
        block_offsets.push(offsets);
    }

    for (block_index, block) in terms.chunks(FLOAT_GRID_REDUCE_BLOCK_SIZE).enumerate() {
        let offsets = block_offsets.get(block_index)?;
        for (position, key, _) in block {
            if let Some(offset) = offsets.get(key.as_slice()) {
                output[*position] =
                    scan_combine(op, offset.clone(), output[*position].clone(), round_f32)?;
            }
        }
    }
    Some(output)
}

#[cfg(test)]
#[path = "scan_test.rs"]
mod tests;

/// Initial prefix for supported identity-bearing reductions; `None` for extrema and other
/// operators. Floating result types use float identities, unsigned numeric and word types use
/// `UInt`, and the remaining numeric carriers (including decimal D64) use `Int`. Binary32
/// rounding is selected separately by `scan_combine`; count always starts with a signed integer.
fn scan_identity(op: MirReduceOp, result_type: &Type) -> Option<Value> {
    let float = matches!(
        result_type,
        Type::Primitive(Primitive::Fractus)
            | Type::SizedNumeric(Primitive::Fractus, _)
            | Type::PolicyFloat(_, _)
    );
    let unsigned = matches!(
        result_type,
        Type::SizedNumeric(
            Primitive::Numerus,
            NumericWidth::U8 | NumericWidth::U16 | NumericWidth::U32 | NumericWidth::U64
        ) | Type::ModularWord(
            NumericWidth::U8 | NumericWidth::U16 | NumericWidth::U32 | NumericWidth::U64
        ) | Type::SaturatingWord(
            NumericWidth::U8 | NumericWidth::U16 | NumericWidth::U32 | NumericWidth::U64
        )
    );
    Some(match op {
        MirReduceOp::Sum if float => Value::Float(0.0),
        MirReduceOp::Sum if unsigned => Value::UInt(0),
        MirReduceOp::Sum | MirReduceOp::Count => Value::Int(0),
        MirReduceOp::Product if float => Value::Float(1.0),
        MirReduceOp::Product if unsigned => Value::UInt(1),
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
        (MirReduceOp::Count, Value::Int(count), Value::Int(partial)) => {
            Some(Value::Int(count.checked_add(partial)?))
        }
        (MirReduceOp::All, Value::Bool(a), Value::Bool(b)) => Some(Value::Bool(a && b)),
        (MirReduceOp::Any, Value::Bool(a), Value::Bool(b)) => Some(Value::Bool(a || b)),
        (op, previous, next) => super::filum_grid::combine(op, previous, next, float),
    }
}
