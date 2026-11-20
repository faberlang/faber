//! Sequential interpretation of whole-grid and nested `FilumReduce` runtime calls.
//!
//! `runtime.rs` dispatches grid-form MIR here with a source tensor, logical extents, optional
//! scalar empty-grid identity, and captured helper operands. Function IDs, coordinate metadata,
//! and result/term types must belong to the runner's validated program and type table. This code
//! consumes the device-form operation directly; it does not generate or launch device stages.
//!
//! Elements are read by logical linear index in row-major order. Scalar non-float reductions fold
//! left to right; float grid sums and products fold row-major terms in fixed blocks of 1,024, then
//! fold the block partials left to right. Nested float sums retain the host exact accumulator.
//! Kernel scans share the block width for all operators and fold block totals into exclusive offsets. Supplied extents define traversal coordinates and count; scalar execution does
//! not compare them with the source tensor's shape or require that the traversal consume every
//! source element.
//! Scalar forms implement sum/product and extrema, with arg forms returning the winner's linear
//! index. An identity supplies only the empty result, not the initial nonempty accumulator, but
//! its operand is evaluated even when unused. Grouped sum/count instead build a typed,
//! zero-initialized bucket tensor with literal shape. Helper functions execute through the runner;
//! tensor reads may synchronize device residency or invoke custom edge callbacks.
//!
//! Only a direct binary32 term type selects binary32 rounding for float grid sums and products.
//! Nested float sums retain the exact shared accumulator and round at their declared result width.
//! Extrema prefer a number to NaN and retain the previous value on ties. Lane width and inline
//! binder IDs do not schedule execution here. Flat inline term bodies and unsupported
//! carrier/operator combinations fail with
//! `RunnerError`; malformed arguments, grouped result-shape mismatch, overflow, and invalid group
//! keys also stop the run. There is no file or process I/O here beyond effects reached through
//! tensor access or invoked helper functions. `scan.rs` shares the scalar combine helper, while
//! lowering and validation own construction of the operand ABI.

use super::runtime::FloatSum;
use super::{Runner, RunnerError, Value};
use radix_lexer::Span;
use radix_mir::{
    MirBinOp, MirConstant, MirFilumForm, MirFilumReduceOp, MirLocalId, MirOperand, MirPlace,
    MirReduceOp,
};
use radix_runtime_contract::tensor::ERR_ACCIPE_INVALID_INDEX;
use radix_types::{NumericWidth, Primitive, Type, TypeId};

/// Canonical block size shared by float grid sums/products and all kernel scans.
pub(super) const FLOAT_GRID_REDUCE_BLOCK_SIZE: usize = 1_024;

impl<H: super::Host + ?Sized> Runner<'_, H> {
    /// Evaluate a grid- or nested-form reduction, delegating grouped metadata to bucket
    /// accumulation. Traversal and term evaluation are serial and row-major; float grid sums and
    /// products fold in fixed 1,024-element blocks before combining block partials left to right.
    /// Nested float sums retain their exact accumulator and round once at the term width.
    ///
    /// Scalar `args` are source tensor, one extent per coordinate axis, optional identity, then
    /// term captures and a function constant when `term_captures` is `Some`. `Some(0)` still needs
    /// a function constant; `None` with an empty term body means the source element itself. Helpers
    /// receive captures, row-major coordinates as `Int`s, then the element. `return_ty` is used
    /// to validate/build grouped results; scalar results are returned as folded runner carriers.
    ///
    /// Extents must be representable as `usize`, have a checked product, and describe accessible
    /// source elements. Validated MIR supplies a positive rank and the operand layout; this is not
    /// a complete malformed-MIR validator. Zero total elements skip tensor reads/helper invocations
    /// and require a scalar identity, but identity/capture operands are still evaluated first.
    /// For a nonempty arg reduction the result is a linear `Int` index, not a coordinate tuple;
    /// the first winner is retained on ties. Scalar results have no final `return_ty` conversion.
    ///
    /// # Errors
    ///
    /// Returns `RunnerError` for malformed operands/extents, inaccessible elements, missing empty
    /// identity, helper/tensor-access failures, inline term bodies, or unsupported combinations.
    /// Scalar decimal sums retain wide intermediates until a destination store checks the range;
    /// other integer combine overflow is reported through the unsupported-combination path.
    /// Helper effects and completed tensor reads are not rolled back on failure.
    pub(crate) fn eval_filum_grid_reduce(
        &mut self,
        op: &MirFilumReduceOp,
        args: &[MirOperand],
        return_ty: radix_mir::MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if op.group.is_some() {
            return self.eval_filum_grouped_reduce(op, args, return_ty, span);
        }
        let rank = op.coordinates.len();
        let term_operands = op.term_captures.map_or(0, |captures| captures as usize + 1);
        // The ABI has no identity tag: its presence is inferred from the total operand count.
        // Capture count alone cannot distinguish identity from a zero-capture function term.
        let has_identity = args.len() == 2 + rank + term_operands;
        let (Some(source), true) = (args.first(), args.len() >= 1 + rank + term_operands) else {
            return Err(RunnerError::internal(span, "filum grid reduce arity"));
        };
        let Value::Tensor(tensor) = self.eval_operand(source, span)? else {
            return Err(RunnerError::internal(
                span,
                "filum grid reduce source is not a tensor",
            ));
        };
        let mut extents = Vec::with_capacity(rank.max(1));
        if rank == 0 {
            if op.form != MirFilumForm::Nested || op.group.is_some() {
                return Err(RunnerError::internal(span, "flat filum reduce form"));
            }
            for extent in &tensor.borrow().shape {
                extents.push(
                    usize::try_from(*extent).map_err(|_| {
                        RunnerError::internal(span, "flat filum reduce source extent")
                    })?,
                );
            }
        } else {
            for operand in &args[1..=rank] {
                let extent = match self.eval_operand(operand, span)? {
                    Value::Int(value) => usize::try_from(value).ok(),
                    Value::UInt(value) => usize::try_from(value).ok(),
                    _ => None,
                }
                .ok_or_else(|| RunnerError::internal(span, "filum grid reduce extent"))?;
                extents.push(extent);
            }
        }
        let identity = if has_identity {
            Some(self.eval_operand(&args[1 + rank], span)?)
        } else {
            None
        };
        // Function terms use ordinary runner invocation; flat term bodies reuse the current frame
        // with their binder/result slots and scratch temporaries restored after each element.
        let inline_term = op.term_captures.is_none() && !op.term_body.is_empty();
        let term = match op.term_captures {
            Some(count) => {
                let start = 1 + rank + usize::from(has_identity);
                let mut captures = Vec::with_capacity(count as usize);
                for operand in &args[start..start + count as usize] {
                    captures.push(self.eval_operand(operand, span)?);
                }
                let Some(MirOperand::Constant(MirConstant::Function(function))) = args.last()
                else {
                    return Err(RunnerError::internal(
                        span,
                        "filum grid reduce function term has no function constant",
                    ));
                };
                Some((captures, *function))
            }
            None if op.term_body.is_empty() => None,
            None => None,
        };
        let round_f32 = matches!(
            self.types.get(op.term_ty.semantic_id()),
            Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32)
        );
        let float_sum_width = if op.form != MirFilumForm::Grid
            && op.op == MirReduceOp::Sum
            && matches!(
                self.types.get(op.term_ty.semantic_id()),
                Type::Primitive(Primitive::Fractus)
                    | Type::SizedNumeric(Primitive::Fractus, _)
                    | Type::PolicyFloat(_, _)
            ) {
            self.prepared
                .width_facts
                .effective(self.types, op.term_ty.semantic_id())
                .filter(|width| width.is_float())
        } else {
            None
        };
        let sum_d64 = op.op == MirReduceOp::Sum
            && self
                .prepared
                .width_facts
                .effective(self.types, op.term_ty.semantic_id())
                == Some(NumericWidth::D64);
        let float_grid_blocks = op.form == MirFilumForm::Grid
            && matches!(op.op, MirReduceOp::Sum | MirReduceOp::Product)
            && matches!(
                self.types.get(op.term_ty.semantic_id()),
                Type::Primitive(Primitive::Fractus) | Type::SizedNumeric(Primitive::Fractus, _)
            );
        let total = extents
            .iter()
            .try_fold(1_usize, |acc, extent| acc.checked_mul(*extent))
            .ok_or_else(|| RunnerError::internal(span, "filum grid reduce extent overflow"))?;
        let arg = match op.op {
            MirReduceOp::ArgMax => Some(MirReduceOp::Max),
            MirReduceOp::ArgMin => Some(MirReduceOp::Min),
            _ => None,
        };
        let mut coordinate = vec![0_usize; rank];
        let mut folded: Option<Value> = None;
        let mut float_block: Option<Value> = None;
        let mut float_block_partials: Vec<Value> = Vec::new();
        let mut exact_float_sum = float_sum_width.map(|_| FloatSum::default());
        let mut winner = 0_usize;
        // Any zero extent makes total zero, so no division or remainder uses a zero axis.
        // The supplied extents, rather than storage strides, define the helper's coordinates.
        for linear in 0..total {
            let mut rest = linear;
            for axis in (0..rank).rev() {
                coordinate[axis] = rest % extents[axis];
                rest /= extents[axis];
            }
            let element = self.tensor_read_at(&tensor, linear, span)?.ok_or_else(|| {
                RunnerError::internal(span, "filum grid reduce reads outside its source")
            })?;
            let value = match &term {
                None if inline_term => {
                    self.eval_filum_inline_term(op, &element, &coordinate, span)?
                }
                None => element,
                Some((captures, function)) => {
                    let mut arguments = captures.clone();
                    for axis in &coordinate {
                        let axis = i64::try_from(*axis).map_err(|_| {
                            RunnerError::internal(span, "filum grid reduce coordinate")
                        })?;
                        arguments.push(Value::Int(axis));
                    }
                    arguments.push(element);
                    self.invoke_runtime_values(*function, arguments, span)?
                }
            };
            let unsupported = || {
                RunnerError::unsupported(
                    span,
                    &format!("intrinsic FilumReduce(grid, {})", op.op.name()),
                )
            };
            if let Some(sum) = exact_float_sum.as_mut() {
                sum.add(&value).ok_or_else(|| {
                    RunnerError::internal(span, "filum float sum element type mismatch")
                })?;
                continue;
            }
            if float_grid_blocks {
                // Keep row-major term evaluation, but reset the scalar accumulator at each fixed
                // boundary. Each within-block operation rounds through f32 when requested.
                float_block = Some(match float_block.take() {
                    None => round_term(value, round_f32),
                    Some(previous) => {
                        combine(op.op, previous, value, round_f32).ok_or_else(unsupported)?
                    }
                });
                if (linear + 1) % FLOAT_GRID_REDUCE_BLOCK_SIZE == 0
                    && let Some(partial) = float_block.take()
                {
                    float_block_partials.push(partial);
                }
                continue;
            }
            folded = Some(match folded {
                None => round_term(value, round_f32),
                // A stored decimal's Int carrier is not an i64 accumulator: cancellation can
                // bring a wide partial back into range, so only the destination may narrow it.
                Some(previous) if sum_d64 => {
                    crate::decimal::binop(&previous, &value, MirBinOp::Add, span)?
                }
                Some(previous) => {
                    let combined =
                        combine(arg.unwrap_or(op.op), previous.clone(), value, round_f32)
                            .ok_or_else(unsupported)?;
                    // The arg form moves its index only when the extreme moves.
                    if arg.is_some() && !same_value(&previous, &combined) {
                        winner = linear;
                    }
                    combined
                }
            });
        }
        if let Some(sum) = exact_float_sum {
            let total = sum
                .total()
                .ok_or_else(|| RunnerError::internal(span, "filum float sum accumulator"))?;
            let width = float_sum_width.ok_or_else(|| {
                RunnerError::internal(span, "filum float sum lost its declared width")
            })?;
            folded = Some(Value::Float(super::value::round_float_at_slot(
                total, width,
            )));
        } else if float_grid_blocks {
            if let Some(partial) = float_block {
                float_block_partials.push(partial);
            }
            folded = fold_float_block_partials(op.op, float_block_partials, round_f32);
        }
        if arg.is_some() && folded.is_some() {
            let index = i64::try_from(winner)
                .map_err(|_| RunnerError::internal(span, "filum grid reduce index"))?;
            return Ok(Value::Int(index));
        }
        folded
            .or(identity)
            .ok_or_else(|| RunnerError::internal(span, "empty filum grid reduce has no identity"))
    }

    /// Evaluate a flat inline term body in the current frame, restoring its scratch slots afterward.
    ///
    /// The captured statements reuse the enclosing function's local and temporary IDs. Bind the
    /// element and coordinates for one iteration, execute the statements, read the result local,
    /// then restore all slots even when evaluation fails.
    fn eval_filum_inline_term(
        &mut self,
        op: &MirFilumReduceOp,
        element: &Value,
        coordinates: &[usize],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let Some(frame) = self.frames.last() else {
            return Err(RunnerError::internal(
                span,
                "filum inline term has no active frame",
            ));
        };
        let saved_locals = frame.locals.clone();
        let saved_temps = frame.temps.clone();
        let result = (|| {
            self.write_filum_local(op.term_binder, element.clone(), span)?;
            if coordinates.len() != op.coordinates.len() {
                return Err(RunnerError::internal(span, "filum inline coordinate arity"));
            }
            for (binding, coordinate) in op.coordinates.iter().zip(coordinates) {
                let coordinate = i64::try_from(*coordinate)
                    .map_err(|_| RunnerError::internal(span, "filum inline coordinate overflow"))?;
                self.write_filum_local(binding.local, Value::Int(coordinate), span)?;
            }
            for statement in &op.term_body {
                if matches!(
                    self.execute_statement_inner(statement, false, false, None)?,
                    super::StatementOutcome::FrameReturned
                ) {
                    return Err(RunnerError::unsupported(
                        statement.span,
                        "control transfer in inline FilumReduce term body",
                    ));
                }
            }
            self.eval_operand(&MirOperand::Place(MirPlace::local(op.term_result)), span)
        })();
        if let Some(frame) = self.frames.last_mut() {
            frame.locals = saved_locals;
            frame.temps = saved_temps;
        }
        result
    }

    /// Write one binder/result local in the active frame.
    fn write_filum_local(
        &mut self,
        local: MirLocalId,
        value: Value,
        span: Span,
    ) -> Result<(), RunnerError> {
        let frame = self
            .frames
            .last_mut()
            .ok_or_else(|| RunnerError::internal(span, "filum inline term has no active frame"))?;
        super::write_slot(&mut frame.locals, local.0 as usize, value, span, "local")
    }

    /// Fold sum/count into zero-initialized buckets, evaluating term then key helpers per element.
    ///
    /// Arguments end in one captures-plus-function group per key axis; these follow any term
    /// helper operands. Explicit identities are refused: each bucket already has its numeric zero.
    /// Key helpers receive captures and coordinates, but not the source element. `return_ty` must
    /// be a tensor whose literal shape and element ID exactly match the group metadata.
    ///
    /// Unsupported groups fail closed; wrong arity/type/shape, helper failures, inaccessible source
    /// elements, overflowing dimensions, and non-integer/out-of-range keys return `RunnerError`.
    /// Key failures use the fatal tensor-index trap rather than clamping or dropping a sample.
    /// Sum starts every bucket at zero (unlike the scalar first-term seed). Count requires a bool
    /// term and increments only on true; empty buckets remain zero. Max and min seed each bucket
    /// with its first term and fold the rest (a number beats NaN); an empty bucket takes the
    /// `coalesce` identity the node carries. Dimensions may be zero, giving
    /// an empty result for an empty traversal, but any visited key on a zero-sized axis fails.
    /// Captures are evaluated once before traversal; term/key invocation effects are not rolled
    /// back if a later helper, index check or bucket update fails.
    fn eval_filum_grouped_reduce(
        &mut self,
        op: &MirFilumReduceOp,
        args: &[MirOperand],
        return_ty: radix_mir::MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let group = op
            .group
            .as_ref()
            .ok_or_else(|| RunnerError::internal(span, "grouped filum metadata is missing"))?;
        let extremum = matches!(op.op, MirReduceOp::Max | MirReduceOp::Min);
        if !(matches!(op.op, MirReduceOp::Sum | MirReduceOp::Count) || extremum)
            || group.keys.is_empty()
            || group.keys.len() != group.dimensions.len()
        {
            return Err(RunnerError::unsupported(
                span,
                &format!("intrinsic FilumReduce(grid, grouped {})", op.op.name()),
            ));
        }
        let rank = op.coordinates.len();
        let term_operands = op.term_captures.map_or(0, |captures| captures as usize + 1);
        let group_operands = group
            .keys
            .iter()
            .try_fold(0_usize, |count, key| {
                count.checked_add(usize::try_from(key.captures).ok()?.checked_add(1)?)
            })
            .ok_or_else(|| RunnerError::internal(span, "filum grouped helper operand overflow"))?;
        let base = 1 + rank;
        // Locate key helpers from the tail: each key contributes its captures plus one function
        // constant. The remaining prefix must match the source/extents/optional-term ABI exactly.
        let group_start = args
            .len()
            .checked_sub(group_operands)
            .ok_or_else(|| RunnerError::internal(span, "filum grouped reduce arity"))?;
        let identity_operands = group_start
            .checked_sub(base + term_operands)
            .ok_or_else(|| RunnerError::internal(span, "filum grouped reduce helper arity"))?;
        if identity_operands > 1 {
            return Err(RunnerError::internal(
                span,
                "filum grouped reduce identity arity",
            ));
        }
        // A grouped max/min carries its `coalesce` value for empty buckets; sum and count start
        // every bucket at zero and carry none.
        if (identity_operands == 1) != extremum {
            return Err(RunnerError::internal(
                span,
                if extremum {
                    "grouped max/min carries no identity for empty buckets"
                } else {
                    "grouped sum/count carries an explicit identity"
                },
            ));
        }
        let Some(source) = args.first() else {
            return Err(RunnerError::internal(span, "filum grouped reduce source"));
        };
        let Value::Tensor(tensor) = self.eval_operand(source, span)? else {
            return Err(RunnerError::internal(
                span,
                "filum grouped source is not a tensor",
            ));
        };
        let mut extents = Vec::with_capacity(rank);
        for operand in &args[1..=rank] {
            let extent = match self.eval_operand(operand, span)? {
                Value::Int(value) => usize::try_from(value).ok(),
                Value::UInt(value) => usize::try_from(value).ok(),
                _ => None,
            }
            .ok_or_else(|| RunnerError::internal(span, "filum grouped source extent"))?;
            extents.push(extent);
        }

        let identity = if extremum {
            Some(self.eval_operand(&args[base], span)?)
        } else {
            None
        };
        let term_base = base + identity_operands;
        let term = match op.term_captures {
            Some(count) => {
                let count = usize::try_from(count)
                    .map_err(|_| RunnerError::internal(span, "filum term capture count"))?;
                let mut captures = Vec::with_capacity(count);
                for operand in &args[term_base..term_base + count] {
                    captures.push(self.eval_operand(operand, span)?);
                }
                let Some(MirOperand::Constant(MirConstant::Function(function))) =
                    args.get(term_base + count)
                else {
                    return Err(RunnerError::internal(
                        span,
                        "filum grouped term function constant is missing",
                    ));
                };
                Some((captures, *function))
            }
            None if op.term_body.is_empty() => None,
            None => {
                return Err(RunnerError::unsupported(
                    span,
                    "intrinsic FilumReduce(grid, flat term body)",
                ));
            }
        };

        let mut helpers = Vec::with_capacity(group.keys.len());
        let mut position = group_start;
        for key in &group.keys {
            let captures_count = usize::try_from(key.captures)
                .map_err(|_| RunnerError::internal(span, "filum group capture count"))?;
            let end = position
                .checked_add(captures_count)
                .ok_or_else(|| RunnerError::internal(span, "filum group capture range"))?;
            let mut captures = Vec::with_capacity(captures_count);
            for operand in &args[position..end] {
                captures.push(self.eval_operand(operand, span)?);
            }
            let Some(MirOperand::Constant(MirConstant::Function(function))) = args.get(end) else {
                return Err(RunnerError::internal(
                    span,
                    "filum group key function constant is missing",
                ));
            };
            helpers.push((captures, *function));
            position = end
                .checked_add(1)
                .ok_or_else(|| RunnerError::internal(span, "filum group helper position"))?;
        }
        if position != args.len() {
            return Err(RunnerError::internal(
                span,
                "filum grouped helper operands were not consumed",
            ));
        }

        // Validate the declared output before allocation so dimensions cannot silently reshape a
        // tensor whose semantic element/shape metadata describes a different set of buckets.
        let (result_element, result_shape) = match self.types.get(return_ty.semantic_id()) {
            Type::Tensor(element, shape) => {
                let return_shape = radix_types::i64s_from_literal_index(*shape, self.types)
                    .ok_or_else(|| {
                        RunnerError::internal(span, "filum grouped return shape is not literal")
                    })?;
                let group_shape = group
                    .dimensions
                    .iter()
                    .map(|extent| i64::try_from(*extent).ok())
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| RunnerError::internal(span, "filum group shape extent"))?;
                if group_shape != return_shape || *element != group.result_element_ty.semantic_id()
                {
                    return Err(RunnerError::internal(
                        span,
                        "filum grouped result type differs from its group shape",
                    ));
                }
                (*element, group_shape)
            }
            _ => {
                return Err(RunnerError::internal(
                    span,
                    "filum grouped result is not a tensor",
                ));
            }
        };
        let dimensions = group
            .dimensions
            .iter()
            .map(|extent| {
                usize::try_from(*extent)
                    .map_err(|_| RunnerError::internal(span, "filum group extent exceeds usize"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let bucket_count = dimensions
            .iter()
            .try_fold(1_usize, |count, extent| count.checked_mul(*extent))
            .ok_or_else(|| RunnerError::internal(span, "filum group bucket count overflow"))?;
        let result_float_width = if op.op == MirReduceOp::Sum
            && matches!(
                self.types.get(result_element),
                Type::Primitive(Primitive::Fractus)
                    | Type::SizedNumeric(Primitive::Fractus, _)
                    | Type::PolicyFloat(_, _)
            ) {
            self.prepared
                .width_facts
                .effective(self.types, result_element)
                .filter(|width| width.is_float())
        } else {
            None
        };
        let zero = reduction_zero(self.types, result_element, span)?;
        let mut buckets = vec![zero; bucket_count];
        // Max/min buckets take their first term, then fold; an unseen bucket is the identity.
        let mut seen = vec![false; bucket_count];
        let mut float_bucket_sums =
            result_float_width.map(|_| vec![FloatSum::default(); bucket_count]);
        let total = extents
            .iter()
            .try_fold(1_usize, |count, extent| count.checked_mul(*extent))
            .ok_or_else(|| RunnerError::internal(span, "filum grid reduce extent overflow"))?;
        let round_f32 = matches!(
            self.types.get(op.term_ty.semantic_id()),
            Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32)
        );
        let mut coordinate = vec![0_usize; rank];
        for linear in 0..total {
            let mut rest = linear;
            for axis in (0..rank).rev() {
                coordinate[axis] = rest % extents[axis];
                rest /= extents[axis];
            }
            let element = self.tensor_read_at(&tensor, linear, span)?.ok_or_else(|| {
                RunnerError::internal(span, "filum grid reduce reads outside its source")
            })?;
            let coordinates = coordinate
                .iter()
                .map(|coordinate| {
                    i64::try_from(*coordinate)
                        .map(Value::Int)
                        .map_err(|_| RunnerError::internal(span, "filum grid reduce coordinate"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let term_value = match &term {
                None => element,
                Some((captures, function)) => {
                    let mut arguments = captures.clone();
                    arguments.extend(coordinates.iter().cloned());
                    arguments.push(element);
                    self.invoke_runtime_values(*function, arguments, span)?
                }
            };
            // Evaluate keys even when a count term is false: invalid coordinates remain fatal.
            // Multiply-and-add flattens the key axes in the same row-major order as result shape.
            let mut bucket = 0_usize;
            for (axis, ((captures, function), extent)) in
                helpers.iter().zip(&dimensions).enumerate()
            {
                let mut arguments = captures.clone();
                arguments.extend(coordinates.iter().cloned());
                let key = self.invoke_runtime_values(*function, arguments, span)?;
                let index = match key {
                    Value::Int(value) => usize::try_from(value).ok(),
                    Value::UInt(value) => usize::try_from(value).ok(),
                    _ => None,
                }
                .filter(|index| *index < *extent)
                .ok_or_else(|| RunnerError::internal(span, ERR_ACCIPE_INVALID_INDEX))?;
                bucket = bucket
                    .checked_mul(*extent)
                    .and_then(|bucket| bucket.checked_add(index))
                    .ok_or_else(|| {
                        RunnerError::internal(span, "filum group bucket index overflow")
                    })?;
                if axis >= group.dimensions.len() {
                    return Err(RunnerError::internal(span, "filum group helper axis"));
                }
            }
            if let Some(sums) = float_bucket_sums.as_mut() {
                sums.get_mut(bucket)
                    .ok_or_else(|| {
                        RunnerError::internal(span, "filum group bucket outside result")
                    })?
                    .add(&term_value)
                    .ok_or_else(|| {
                        RunnerError::internal(span, "grouped float sum element type mismatch")
                    })?;
                continue;
            }
            let previous = buckets
                .get(bucket)
                .cloned()
                .ok_or_else(|| RunnerError::internal(span, "filum group bucket outside result"))?;
            let combined = match op.op {
                MirReduceOp::Sum => combine(MirReduceOp::Sum, previous, term_value, round_f32)
                    .ok_or_else(|| {
                        RunnerError::unsupported(span, "intrinsic FilumReduce(grid, sum)")
                    })?,
                MirReduceOp::Max | MirReduceOp::Min if !seen[bucket] => {
                    seen[bucket] = true;
                    round_term(term_value, round_f32)
                }
                MirReduceOp::Max | MirReduceOp::Min => {
                    combine(op.op, previous, term_value, round_f32).ok_or_else(|| {
                        RunnerError::unsupported(
                            span,
                            "intrinsic FilumReduce(grid, grouped max/min)",
                        )
                    })?
                }
                MirReduceOp::Count => match term_value {
                    Value::Bool(true) => count_one(&previous).ok_or_else(|| {
                        RunnerError::unsupported(span, "intrinsic FilumReduce(grid, count)")
                    })?,
                    Value::Bool(false) => previous,
                    _ => {
                        return Err(RunnerError::internal(
                            span,
                            "filum count term is not bivalens",
                        ));
                    }
                },
                _ => {
                    return Err(RunnerError::unsupported(
                        span,
                        "intrinsic FilumReduce(grid) supports sum, count, max and min",
                    ));
                }
            };
            buckets[bucket] = combined;
        }
        if let Some(identity) = identity {
            for (bucket, seen) in buckets.iter_mut().zip(&seen) {
                if !seen {
                    *bucket = identity.clone();
                }
            }
        }
        if let (Some(sums), Some(width)) = (float_bucket_sums, result_float_width) {
            buckets = sums
                .into_iter()
                .map(|sum| {
                    sum.total()
                        .map(|total| Value::Float(super::value::round_float_at_slot(total, width)))
                        .ok_or_else(|| {
                            RunnerError::internal(span, "filum grouped float sum accumulator")
                        })
                })
                .collect::<Result<Vec<_>, _>>()?;
        }
        crate::runtime::tensor_value_typed(
            self.types,
            buckets,
            Some(result_element),
            result_shape,
            span,
        )
    }
}

/// Choose the bucket zero from the declared numeric result type without alias expansion.
/// Unsigned widths use `UInt`; floats use `Float`; other admitted integer widths use `Int`.
/// Unsupported types return an internal error rather than guessing an accumulator carrier.
fn reduction_zero(
    types: &radix_types::TypeTable,
    element: TypeId,
    span: Span,
) -> Result<Value, RunnerError> {
    match types.get(element) {
        Type::Primitive(Primitive::Fractus) | Type::SizedNumeric(Primitive::Fractus, _) => {
            Ok(Value::Float(0.0))
        }
        Type::SizedNumeric(
            Primitive::Numerus,
            NumericWidth::U8 | NumericWidth::U16 | NumericWidth::U32 | NumericWidth::U64,
        ) => Ok(Value::UInt(0)),
        Type::Primitive(Primitive::Numerus) | Type::SizedNumeric(Primitive::Numerus, _) => {
            Ok(Value::Int(0))
        }
        _ => Err(RunnerError::internal(
            span,
            "grouped sum/count result element is not numeric",
        )),
    }
}

/// Increment a bounded integer bucket; `None` means overflow or an unsupported carrier.
/// This checks the runner carrier's range, not a narrower semantic destination width. The caller
/// must already have checked a boolean count term; this helper never tests the term itself.
fn count_one(value: &Value) -> Option<Value> {
    match value {
        Value::Int(value) => Some(Value::Int(value.checked_add(1)?)),
        Value::UInt(value) => Some(Value::UInt(value.checked_add(1)?)),
        _ => None,
    }
}

/// Detect a change of extreme for arg reductions. Float comparison is bitwise, distinguishing
/// signed zero and NaN payloads; only bounded integer and float carriers participate.
fn same_value(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Float(a), Value::Float(b)) => a.to_bits() == b.to_bits(),
        (Value::Int(a), Value::Int(b)) => a == b,
        (Value::UInt(a), Value::UInt(b)) => a == b,
        _ => false,
    }
}

/// Fold float product block partials from left to right. Products partition row-major lanes into
/// fixed 1,024-lane blocks, fold each block left to right, then fold these partials left to right.
fn fold_float_block_partials(
    op: MirReduceOp,
    partials: Vec<Value>,
    round_f32: bool,
) -> Option<Value> {
    let mut partials = partials.into_iter();
    let mut folded = round_term(partials.next()?, round_f32);
    for partial in partials {
        folded = combine(op, folded, partial, round_f32)?;
    }
    Some(folded)
}

/// Round float partials through binary32 when requested; leave other carriers unchanged.
/// Grid evaluation derives the flag from the term type; callers of `combine` supply their own
/// rounding posture (for example, scan execution uses its result element type).
fn round_term(value: Value, round_f32: bool) -> Value {
    match value {
        Value::Float(v) if round_f32 => {
            // Reduction results explicitly round through binary32 when requested.
            Value::Float(f64::from(crate::round_f64_to_f32(v)))
        }
        other => other,
    }
}

/// Combine two same-carrier scalars for sequential reduction and scan execution.
///
/// Supports sum/product and min/max on bounded integers or floats. `round_f32` rounds only float
/// sum/product results, not extrema operands. Extrema retain `previous` on ties, a number beats
/// NaN, and two NaNs retain the previous payload. `None` means unsupported operator/carriers or
/// integer carrier overflow; there is no narrow-width, decimal, or bignum fallback here. Arg
/// operators must be translated to their extrema by the caller, which separately tracks indices.
/// Float nonfinite results are retained; this helper does not apply a trapping-float policy.
pub(super) fn combine(
    op: MirReduceOp,
    previous: Value,
    next: Value,
    round_f32: bool,
) -> Option<Value> {
    Some(match (op, previous, next) {
        (MirReduceOp::Sum, Value::Float(a), Value::Float(b)) => {
            round_term(Value::Float(a + b), round_f32)
        }
        (MirReduceOp::Product, Value::Float(a), Value::Float(b)) => {
            round_term(Value::Float(a * b), round_f32)
        }
        (MirReduceOp::Sum, Value::Int(a), Value::Int(b)) => Value::Int(a.checked_add(b)?),
        (MirReduceOp::Product, Value::Int(a), Value::Int(b)) => Value::Int(a.checked_mul(b)?),
        (MirReduceOp::Sum, Value::UInt(a), Value::UInt(b)) => Value::UInt(a.checked_add(b)?),
        (MirReduceOp::Product, Value::UInt(a), Value::UInt(b)) => Value::UInt(a.checked_mul(b)?),
        (MirReduceOp::Max | MirReduceOp::Min, Value::Float(a), Value::Float(b)) => {
            let wins = if op == MirReduceOp::Max { b > a } else { b < a };
            Value::Float(if !b.is_nan() && (a.is_nan() || wins) {
                b
            } else {
                a
            })
        }
        (MirReduceOp::Max, Value::Int(a), Value::Int(b)) => Value::Int(a.max(b)),
        (MirReduceOp::Min, Value::Int(a), Value::Int(b)) => Value::Int(a.min(b)),
        (MirReduceOp::Max, Value::UInt(a), Value::UInt(b)) => Value::UInt(a.max(b)),
        (MirReduceOp::Min, Value::UInt(a), Value::UInt(b)) => Value::UInt(a.min(b)),
        _ => return None,
    })
}
