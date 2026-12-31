//! Native lane reductions: thread-local folds over one lane's rows, grouped
//! bucket reductions shared across the lane grid, and the term helpers a fold
//! calls. Every grouped bucket set is entered once through the typed
//! [`GroupedScope`] transition and released before every exit; a folded body
//! must end at its tensor copy, so bulk reads never see a torn launch
//! snapshot.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types;
use cranelift_codegen::ir::{InstBuilder, MemFlagsData, Value};
use radix_mir_core::{
    MirCollectionOp, MirConstant, MirFunction, MirIntrinsic, MirLocalId, MirOperand, MirPlace,
    MirPlaceBase, MirRuntimeCall, MirStatementKind, MirTempId, MirTerminatorKind, MirValueKind,
};
use radix_types::{Primitive, Type as SemanticType};

use super::{
    Carrier, GroupedInlineSlots, KernelLowerer, TensorBinding, TensorBindings, TermRef, carrier_of,
    cell_carrier, grouped_uses_inline_fold, operand_temp, owned_binding, rounds_f32,
    usize_from_u32_saturating,
};

impl KernelLowerer<'_, '_> {
    pub(super) fn lower_thread_reduce(
        &mut self,
        destination: Option<&MirPlace>,
        op: &radix_mir_core::MirFilumReduceOp,
        args: &[MirOperand],
    ) -> Result<(), String> {
        use radix_mir_core::MirReduceOp;
        if op.ordered {
            return Err(
                "ordered thread reduction is not supported by the native CPU kernel route"
                    .to_owned(),
            );
        }
        if op.form == radix_mir_core::MirFilumForm::Declared {
            return self.lower_declared_sum(destination, op, args);
        }
        if op.group.is_some() {
            return self.lower_grouped_reduce(destination, op, args);
        }
        let rank = op.coordinates.len();
        let term_operands = usize::from(op.term_captures.is_some())
            + op.term_captures.map_or(0, usize_from_u32_saturating);
        let has_identity = args.len() == 2 + rank + term_operands;
        let Some(source) = args.first() else {
            return Err("kernel reduce arity".to_owned());
        };
        // A grid reduce carries one extent operand per source axis before any
        // identity or term operands; a shorter call is a shape this lowering
        // does not model and declines rather than slices.
        if args.len() < 1 + rank {
            return Err("kernel reduce arity".to_owned());
        }
        let MirOperand::Place(source_place) = source else {
            return Err("kernel reduce source".to_owned());
        };
        let binding = self
            .tensor_binding_of(source_place)
            .map(owned_binding)
            .ok_or("kernel reduce source is not a tensor")?;

        // Extent operands first; the product is the fold's domain.
        let mut extents = Vec::with_capacity(rank);
        for operand in &args[1..=rank] {
            extents.push(self.eval_int_operand(operand)?);
        }
        let mut total = self.builder.ins().iconst(types::I64, 1);
        for extent in &extents {
            let zero64 = self.builder.ins().iconst(types::I64, 0);
            let negative = self
                .builder
                .ins()
                .icmp(IntCC::SignedLessThan, *extent, zero64);
            self.branch_if(negative, self.fatal_arithmetic);
            let (product, overflow) = self.builder.ins().umul_overflow(total, *extent);
            let zero8 = self.builder.ins().iconst(types::I8, 0);
            let failed = self.builder.ins().icmp(IntCC::NotEqual, overflow, zero8);
            self.branch_if(failed, self.fatal_arithmetic);
            total = product;
        }

        let round_f32 = rounds_f32(self.types, op.term_ty);
        let blocked_float_reduce = op.form == radix_mir_core::MirFilumForm::Grid
            && matches!(op.op, MirReduceOp::Sum | MirReduceOp::Product)
            && matches!(
                self.types.get(op.term_ty.semantic_id()),
                SemanticType::Primitive(Primitive::Float)
                    | SemanticType::SizedNumeric(Primitive::Float, _)
            );
        // Function-term form only: the interpreter refuses flat inline bodies.
        let Some(MirOperand::Constant(MirConstant::Function(term_id))) = args.last() else {
            return Err("kernel reduce term body".to_owned());
        };
        let Some(callee) = self.term_refs.get(term_id).cloned() else {
            return Err("kernel reduce term is not compiled".to_owned());
        };
        let captures: Vec<MirOperand> = match op.term_captures {
            Some(count) => {
                let start = 1 + rank + usize::from(has_identity);
                let count = usize_from_u32_saturating(count);
                let Some(slice) = args.get(start..start + count) else {
                    return Err("kernel reduce captures".to_owned());
                };
                slice.to_vec()
            }
            None => Vec::new(),
        };
        let carrier = match carrier_of(self.types, op.term_ty)? {
            Carrier::F32 => Carrier::Float,
            other => other,
        };
        let destination = destination.ok_or("kernel reduce without destination")?;

        // Identity value for the empty fold (evaluated even when unused, like
        // the interpreter); a reduce without identity on an empty domain is a
        // launch error, relayed as fatal arithmetic.
        let empty_block = self.builder.create_block();
        let first_block = self.builder.create_block();
        let merge_block = self.builder.create_block();
        let zero = self.builder.ins().iconst(types::I64, 0);
        let is_empty = self.builder.ins().icmp(IntCC::Equal, total, zero);
        self.builder
            .ins()
            .brif(is_empty, empty_block, &[], first_block, &[]);

        // Fold state as variables so the loop carries them.
        let acc_variable = self.builder.declare_var(types::F64);
        let acc_int_variable = self.builder.declare_var(types::I64);
        let index_variable = self.builder.declare_var(types::I64);
        let winner_variable = self.builder.declare_var(types::I64);
        let partial_variable = self.builder.declare_var(types::F64);
        let partial_count_variable = self.builder.declare_var(types::I64);
        let supported = matches!(
            op.op,
            MirReduceOp::Sum
                | MirReduceOp::Product
                | MirReduceOp::Max
                | MirReduceOp::Min
                | MirReduceOp::ArgMax
                | MirReduceOp::ArgMin
        );
        if !supported {
            return Err(format!("kernel reduce operator {:?}", op.op));
        }
        // An arg reduction folds the extremum and reports where it last moved; the fold is
        // rank-agnostic in its linear index and its recorded result is the rank-one index or
        // the rank-r winner's coordinate tuple.
        let arg = matches!(op.op, MirReduceOp::ArgMax | MirReduceOp::ArgMin);
        let fold_op = match op.op {
            MirReduceOp::ArgMax => MirReduceOp::Max,
            MirReduceOp::ArgMin => MirReduceOp::Min,
            other => other,
        };

        // The loop.
        let term = TermCall {
            callee,
            captures: captures.clone(),
            carrier,
        };

        let loop_head = self.builder.create_block();
        let loop_body = self.builder.create_block();
        let done_block = self.builder.create_block();

        self.builder.switch_to_block(first_block);
        let zero_index = self.builder.ins().iconst(types::I64, 0);
        let first = self.element_term_value(&binding, &extents, &term, zero_index)?;
        let first = match term.carrier {
            Carrier::Float if round_f32 => self.round_f32(first),
            _ => first,
        };
        match term.carrier {
            Carrier::Float => self.builder.def_var(acc_variable, first),
            _ => self.builder.def_var(acc_int_variable, first),
        }
        let partial_identity = if op.op == MirReduceOp::Product {
            self.builder.ins().f64const(1.0)
        } else {
            self.builder.ins().f64const(0.0)
        };
        self.builder.def_var(partial_variable, partial_identity);
        let zero_count = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(partial_count_variable, zero_count);
        self.builder.def_var(winner_variable, zero);
        let one = self.builder.ins().iconst(types::I64, 1);
        self.builder.def_var(index_variable, one);
        self.builder.ins().jump(loop_head, &[]);

        self.builder.switch_to_block(loop_head);
        let index = self.builder.use_var(index_variable);
        let more = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, index, total);
        self.builder
            .ins()
            .brif(more, loop_body, &[], done_block, &[]);

        self.builder.switch_to_block(loop_body);
        let index = self.builder.use_var(index_variable);
        let next = self.element_term_value(&binding, &extents, &term, index)?;
        let one = self.builder.ins().iconst(types::I64, 1);
        let next_index = self.builder.ins().iadd(index, one);
        if term.carrier == Carrier::Float {
            let previous = self.builder.use_var(acc_variable);
            if arg {
                // The index moves exactly when the extremum does: a tie keeps the earlier
                // element, and a number beats NaN.
                let takes = self.takes_next_float(previous, next, fold_op == MirReduceOp::Max);
                let winner = self.builder.use_var(winner_variable);
                let moved = self.builder.ins().select(takes, index, winner);
                self.builder.def_var(winner_variable, moved);
            }
            let combined = self.combine_float(fold_op, previous, next, round_f32)?;
            if blocked_float_reduce {
                let block_size = self.builder.ins().iconst(types::I64, 1_024);
                let remainder = self.builder.ins().urem(next_index, block_size);
                let zero = self.builder.ins().iconst(types::I64, 0);
                let boundary = self.builder.ins().icmp(IntCC::Equal, remainder, zero);
                let fold_in_block = self.builder.create_block();
                let finish_block = self.builder.create_block();
                let ordinary_block = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(boundary, fold_in_block, &[], ordinary_block, &[]);

                self.builder.switch_to_block(ordinary_block);
                self.builder.def_var(acc_variable, combined);
                self.builder.def_var(index_variable, next_index);
                self.builder.ins().jump(loop_head, &[]);

                self.builder.switch_to_block(fold_in_block);
                let partial_count = self.builder.use_var(partial_count_variable);
                let zero_count = self.builder.ins().iconst(types::I64, 0);
                let first_partial =
                    self.builder
                        .ins()
                        .icmp(IntCC::Equal, partial_count, zero_count);
                let first_partial_block = self.builder.create_block();
                let append_partial_block = self.builder.create_block();
                let partial_join_block = self.builder.create_block();
                self.builder.ins().brif(
                    first_partial,
                    first_partial_block,
                    &[],
                    append_partial_block,
                    &[],
                );

                self.builder.switch_to_block(first_partial_block);
                self.builder.def_var(partial_variable, combined);
                self.builder.ins().jump(partial_join_block, &[]);

                self.builder.switch_to_block(append_partial_block);
                let partial = self.builder.use_var(partial_variable);
                let folded = self.combine_float(fold_op, partial, combined, round_f32)?;
                self.builder.def_var(partial_variable, folded);
                self.builder.ins().jump(partial_join_block, &[]);

                self.builder.switch_to_block(partial_join_block);
                self.builder.seal_block(partial_join_block);
                let partial_count = self.builder.use_var(partial_count_variable);
                let one = self.builder.ins().iconst(types::I64, 1);
                let partial_count = self.builder.ins().iadd(partial_count, one);
                self.builder.def_var(partial_count_variable, partial_count);
                let more = self
                    .builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, next_index, total);
                let continue_block = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(more, continue_block, &[], finish_block, &[]);

                self.builder.switch_to_block(continue_block);
                let first_next = self.element_term_value(&binding, &extents, &term, next_index)?;
                let first_next = if round_f32 {
                    self.round_f32(first_next)
                } else {
                    first_next
                };
                self.builder.def_var(acc_variable, first_next);
                let one = self.builder.ins().iconst(types::I64, 1);
                let after_first = self.builder.ins().iadd(next_index, one);
                self.builder.def_var(index_variable, after_first);
                self.builder.ins().jump(loop_head, &[]);

                self.builder.switch_to_block(finish_block);
                let partial = self.builder.use_var(partial_variable);
                self.builder.def_var(acc_variable, partial);
                self.builder.def_var(index_variable, next_index);
                self.builder.ins().jump(loop_head, &[]);
            } else {
                self.builder.def_var(acc_variable, combined);
                self.builder.def_var(index_variable, next_index);
                self.builder.ins().jump(loop_head, &[]);
            }
        } else {
            let previous = self.builder.use_var(acc_int_variable);
            if arg {
                let takes = self.takes_next_int(previous, next, fold_op == MirReduceOp::Max);
                let winner = self.builder.use_var(winner_variable);
                let moved = self.builder.ins().select(takes, index, winner);
                self.builder.def_var(winner_variable, moved);
            }
            let combined = self.combine_int(fold_op, previous, next)?;
            self.builder.def_var(acc_int_variable, combined);
            self.builder.def_var(index_variable, next_index);
            self.builder.ins().jump(loop_head, &[]);
        }

        // Both the folded and the empty-domain paths rejoin at `merge_block`,
        // where the statements after the reduction continue.
        self.builder.switch_to_block(done_block);
        if arg {
            let winner = self.builder.use_var(winner_variable);
            if rank == 1 {
                self.store_slot(destination, winner, Carrier::Int)?;
            } else {
                // A rank-r arg result is its winner's r row-major coordinates. The tuple has
                // no scalar slot: keep its components beside the destination until the
                // forwarding assignment or the result store that reads them.
                if !destination.projections.is_empty() {
                    return Err(
                        "kernel arg coordinate tuple with a projected destination".to_owned()
                    );
                }
                let coordinates = self.linear_coordinates(&extents, winner);
                self.store_arg_coordinates(destination, coordinates)?;
            }
        } else {
            match term.carrier {
                Carrier::Float if blocked_float_reduce => {
                    let current = self.builder.use_var(acc_variable);
                    let partial = self.builder.use_var(partial_variable);
                    let combined = self.combine_float(fold_op, partial, current, round_f32)?;
                    let partial_count = self.builder.use_var(partial_count_variable);
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    let has_partial = self
                        .builder
                        .ins()
                        .icmp(IntCC::NotEqual, partial_count, zero);
                    let block_size = self.builder.ins().iconst(types::I64, 1_024);
                    let remainder = self.builder.ins().urem(total, block_size);
                    let incomplete = self.builder.ins().icmp(IntCC::NotEqual, remainder, zero);
                    let combine_partial = self.builder.ins().band(has_partial, incomplete);
                    let result = self
                        .builder
                        .ins()
                        .select(combine_partial, combined, current);
                    self.store_slot(destination, result, Carrier::Float)?;
                }
                Carrier::Float => {
                    let acc = self.builder.use_var(acc_variable);
                    self.store_slot(destination, acc, Carrier::Float)?;
                }
                _ => {
                    let acc = self.builder.use_var(acc_int_variable);
                    self.store_slot(destination, acc, Carrier::Int)?;
                }
            }
        }
        self.builder.ins().jump(merge_block, &[]);

        self.builder.switch_to_block(empty_block);
        if has_identity {
            let (identity, carrier) = self.eval_operand(&args[1 + rank])?;
            self.store_slot(destination, identity, carrier)?;
            self.builder.ins().jump(merge_block, &[]);
        } else {
            // The interpreter errors on an empty identity-less fold; relay
            // the same failure as the chunk's fatal arithmetic exit.
            self.faults_possible = true;
            self.builder.ins().jump(self.fatal_arithmetic, &[]);
        }
        self.builder.switch_to_block(merge_block);
        Ok(())
    }

    /// One element's term value at `linear`: load the cell, decompose the
    /// coordinates, call the compiled term helper, relay its fault word.
    pub(super) fn element_term_value(
        &mut self,
        binding: &TensorBinding,
        extents: &[Value],
        term: &TermCall,
        linear: Value,
    ) -> Result<Value, String> {
        let coordinates = self.linear_coordinates(extents, linear);
        let (element, element_carrier) = self.load_tensor_cell(binding, linear);
        let params = term.callee.params.clone();
        if params.len() != term.captures.len() + coordinates.len() + 1 {
            return Err("kernel reduce term arity".to_owned());
        }
        let mut call_args = self.capture_args(&term.captures, &params)?;
        call_args.extend(coordinates.iter().copied());
        let element_want = params[params.len() - 1].ok_or("kernel reduce term element carrier")?;
        call_args.push(self.coerce(element, element_carrier, element_want)?);
        let result = self.call_helper(&term.callee, call_args)?;
        Ok(result)
    }

    /// The row-major coordinates of a linear element ordinal, one value per axis.
    ///
    /// Last axis fastest, like the interpreter's walk. The fold only reaches an element when
    /// `linear < total` and `total` (the product of the extents) is nonzero, so every extent is
    /// positive and `linear` is non-negative: unsigned division is the floor division with no
    /// divisor guard, and a rank-1 coordinate is `linear` itself.
    pub(super) fn linear_coordinates(&mut self, extents: &[Value], linear: Value) -> Vec<Value> {
        let mut coordinates = Vec::with_capacity(extents.len());
        if let [_] = extents {
            coordinates.push(linear);
        } else {
            let mut rest = linear;
            for extent in extents.iter().rev() {
                coordinates.push(self.builder.ins().urem(rest, *extent));
                rest = self.builder.ins().udiv(rest, *extent);
            }
            coordinates.reverse();
        }
        coordinates
    }

    /// A grouped grid reduction (`reduce via … per …`): the interpreter's fold law
    /// (`filum_grid.rs`, `grouped.rs`). Each element's term (the element itself without a term
    /// helper) folds into the bucket its keys name; a key outside its axis is a fatal bounds
    /// fault, as in the interpreter. Buckets live in a helper state, since a float sum is exact;
    /// after the walk every bucket is stored, row-major, into the binding the result ends up in,
    /// an empty `max`/`min` bucket taking the reduction's `coalesce` identity.
    pub(super) fn lower_grouped_reduce(
        &mut self,
        destination: Option<&MirPlace>,
        op: &radix_mir_core::MirFilumReduceOp,
        args: &[MirOperand],
    ) -> Result<(), String> {
        use super::super::grouped::{OP_COUNT, OP_MAX, OP_MIN, OP_SUM};
        use radix_mir_core::MirReduceOp;
        let group = op.group.as_ref().ok_or("kernel grouped reduce metadata")?;
        let grouped = self
            .grouped
            .ok_or("kernel grouped reduce outside a chunk entry")?;
        let op_code = match op.op {
            MirReduceOp::Sum => OP_SUM,
            MirReduceOp::Count => OP_COUNT,
            MirReduceOp::Max => OP_MAX,
            MirReduceOp::Min => OP_MIN,
            other => return Err(format!("kernel grouped reduce operator {other:?}")),
        };
        let target = destination
            .filter(|place| place.projections.is_empty())
            .and_then(|place| match place.base {
                MirPlaceBase::Temp(temp) => {
                    self.tensor_bindings.bulk_target(temp).map(owned_binding)
                }
                MirPlaceBase::Local(_) => None,
            })
            .ok_or("kernel grouped reduce result is not stored into a tensor binding")?;
        let rank = op.coordinates.len();
        let term_operands = op
            .term_captures
            .map_or(0, |count| usize_from_u32_saturating(count) + 1);
        let group_operands = group
            .keys
            .iter()
            .map(|key| usize_from_u32_saturating(key.captures) + 1)
            .sum::<usize>();
        let identity_operands = args
            .len()
            .checked_sub(1 + rank + term_operands + group_operands)
            .filter(|count| *count <= 1)
            .ok_or("kernel grouped reduce arity")?;
        let Some(MirOperand::Place(source_place)) = args.first() else {
            return Err("kernel grouped reduce source".to_owned());
        };
        let source = self
            .tensor_binding_of(source_place)
            .map(owned_binding)
            .ok_or("kernel grouped reduce source is not a tensor")?;

        // The traversal domain: the product of the source extents.
        let mut extents = Vec::with_capacity(rank);
        for operand in &args[1..=rank] {
            extents.push(self.eval_int_operand(operand)?);
        }
        let mut total = self.builder.ins().iconst(types::I64, 1);
        for extent in &extents {
            let zero = self.builder.ins().iconst(types::I64, 0);
            let negative = self
                .builder
                .ins()
                .icmp(IntCC::SignedLessThan, *extent, zero);
            self.branch_if(negative, self.fatal_arithmetic);
            let (product, overflow) = self.builder.ins().umul_overflow(total, *extent);
            let zero8 = self.builder.ins().iconst(types::I8, 0);
            let failed = self.builder.ins().icmp(IntCC::NotEqual, overflow, zero8);
            self.branch_if(failed, self.fatal_arithmetic);
            total = product;
        }
        let identity = (identity_operands == 1).then(|| args[1 + rank].clone());

        // The term helper and the key helpers, read from the operand suffix.
        let carrier = match carrier_of(self.types, op.term_ty)? {
            Carrier::F32 => Carrier::Float,
            other => other,
        };
        let term = match op.term_captures {
            Some(count) => {
                let start = 1 + rank + identity_operands;
                let count = usize_from_u32_saturating(count);
                let captures = args
                    .get(start..start + count)
                    .ok_or("kernel grouped reduce captures")?
                    .to_vec();
                let Some(MirOperand::Constant(MirConstant::Function(id))) = args.get(start + count)
                else {
                    return Err("kernel grouped reduce term body".to_owned());
                };
                let callee = self
                    .term_refs
                    .get(id)
                    .cloned()
                    .ok_or("kernel grouped reduce term is not compiled")?;
                Some(TermCall {
                    callee,
                    captures,
                    carrier,
                })
            }
            None => None,
        };
        let mut keys = Vec::with_capacity(group.keys.len());
        let mut position = args.len() - group_operands;
        for key in &group.keys {
            let count = usize_from_u32_saturating(key.captures);
            let captures = args[position..position + count].to_vec();
            let Some(MirOperand::Constant(MirConstant::Function(id))) = args.get(position + count)
            else {
                return Err("kernel grouped reduce key helper".to_owned());
            };
            let callee = self
                .term_refs
                .get(id)
                .cloned()
                .ok_or("kernel grouped reduce key is not compiled")?;
            keys.push((callee, captures));
            position += count + 1;
        }
        let bucket_count = group
            .dimensions
            .iter()
            .try_fold(1_u64, |count, extent| count.checked_mul(*extent))
            .and_then(|count| i64::try_from(count).ok())
            .ok_or("kernel grouped reduce bucket count")?;
        let float = carrier.is_float();
        let counting = op.op == MirReduceOp::Count;
        if float && counting {
            return Err("kernel grouped count over a float term".to_owned());
        }

        // The bucket state.
        let op_value = self.builder.ins().iconst(types::I32, i64::from(op_code));
        let float_value = self.builder.ins().iconst(types::I32, i64::from(float));
        let buckets = self.builder.ins().iconst(types::I64, bucket_count);
        let call = self
            .builder
            .ins()
            .call(grouped.new, &[op_value, float_value, buckets]);
        let state = self.builder.inst_results(call)[0];
        self.grouped_scope = self.grouped_scope.enter()?;
        self.builder.def_var(self.grouped_state, state);
        let null = self.builder.ins().iconst(self.pointer, 0);
        let missing = self.builder.ins().icmp(IntCC::Equal, state, null);
        self.branch_if(missing, self.fatal_arithmetic);
        let inline_slots = if grouped_uses_inline_fold(op.op, float) {
            let slots_fn = grouped.slots.ok_or("kernel grouped slots helper")?;
            Some(self.load_grouped_inline_slots(slots_fn, state)?)
        } else {
            None
        };

        // The walk: one term into one bucket per element.
        let index_variable = self.builder.declare_var(types::I64);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(index_variable, zero);
        let walk_head = self.builder.create_block();
        let walk_body = self.builder.create_block();
        let walk_done = self.builder.create_block();
        self.builder.ins().jump(walk_head, &[]);
        self.builder.switch_to_block(walk_head);
        let index = self.builder.use_var(index_variable);
        let more = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, index, total);
        self.builder
            .ins()
            .brif(more, walk_body, &[], walk_done, &[]);
        self.builder.switch_to_block(walk_body);
        self.builder.seal_block(walk_body);
        let index = self.builder.use_var(index_variable);
        let value = if let Some(term) = &term {
            self.element_term_value(&source, &extents, term, index)?
        } else {
            let (element, element_carrier) = self.load_tensor_cell(&source, index);
            if element_carrier.is_float() {
                self.widen_to_f64(element, element_carrier)?
            } else {
                element
            }
        };
        let value = match (float, self.builder.func.dfg.value_type(value)) {
            (false, ty) if ty != types::I64 => self.builder.ins().uextend(types::I64, value),
            _ => value,
        };
        // Coordinates, last axis fastest; then the row-major bucket of the keys.
        let mut coordinates = Vec::with_capacity(rank);
        if let [_] = extents.as_slice() {
            coordinates.push(index);
        } else {
            let mut rest = index;
            for extent in extents.iter().rev() {
                coordinates.push(self.builder.ins().urem(rest, *extent));
                rest = self.builder.ins().udiv(rest, *extent);
            }
            coordinates.reverse();
        }
        let mut bucket = self.builder.ins().iconst(types::I64, 0);
        for ((callee, captures), dimension) in keys.iter().zip(&group.dimensions) {
            let params = callee.params.clone();
            if params.len() != captures.len() + coordinates.len() {
                return Err("kernel grouped reduce key arity".to_owned());
            }
            let mut call_args = self.capture_args(captures, &params)?;
            call_args.extend(coordinates.iter().copied());
            if callee.result != Carrier::Int {
                return Err("kernel grouped reduce key carrier".to_owned());
            }
            let key = self.call_helper(callee, call_args)?;
            let dimension = self.builder.ins().iconst(
                types::I64,
                i64::try_from(*dimension).map_err(|_| "kernel group extent")?,
            );
            // A negative key fails the unsigned compare, like the interpreter's index refusal.
            let outside =
                self.builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, key, dimension);
            self.branch_if(outside, self.fatal_bounds);
            let scaled = self.builder.ins().imul(bucket, dimension);
            bucket = self.builder.ins().iadd(scaled, key);
        }
        if let Some(slots) = inline_slots {
            self.emit_grouped_inline_fold(op.op, float, slots, bucket, value)?;
        } else {
            let state = self.builder.use_var(self.grouped_state);
            let add = if float {
                grouped.add_f64.ok_or("kernel grouped float add helper")?
            } else {
                grouped.add_i64.ok_or("kernel grouped signed add helper")?
            };
            let call = self.builder.ins().call(add, &[state, bucket, value]);
            let status = self.builder.inst_results(call)[0];
            let zero32 = self.builder.ins().iconst(types::I32, 0);
            let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero32);
            self.branch_if(failed, self.fatal_arithmetic);
        }
        let index = self.builder.use_var(index_variable);
        let one = self.builder.ins().iconst(types::I64, 1);
        let next = self.builder.ins().iadd(index, one);
        self.builder.def_var(index_variable, next);
        self.builder.ins().jump(walk_head, &[]);
        self.builder.seal_block(walk_head);
        self.builder.switch_to_block(walk_done);
        self.builder.seal_block(walk_done);

        // Store every bucket; an empty extremum bucket takes the identity.
        let cell_layout = cell_carrier(target.codec);
        let identity = if let Some(identity) = identity {
            let want = if float { Carrier::Float } else { Carrier::Int };
            Some(self.eval_operand_as(&identity, want)?)
        } else {
            None
        };
        let slot = self
            .builder
            .create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                8,
                3,
            ));
        let bucket_variable = self.builder.declare_var(types::I64);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(bucket_variable, zero);
        let store_head = self.builder.create_block();
        let store_body = self.builder.create_block();
        let store_done = self.builder.create_block();
        self.builder.ins().jump(store_head, &[]);
        self.builder.switch_to_block(store_head);
        let bucket = self.builder.use_var(bucket_variable);
        let last = self.builder.ins().iconst(types::I64, bucket_count);
        let more = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, bucket, last);
        self.builder
            .ins()
            .brif(more, store_body, &[], store_done, &[]);
        self.builder.switch_to_block(store_body);
        self.builder.seal_block(store_body);
        let bucket = self.builder.use_var(bucket_variable);
        let state = self.builder.use_var(self.grouped_state);
        let address = self.builder.ins().stack_addr(self.pointer, slot, 0);
        let read = if float {
            grouped.result_f64
        } else {
            grouped.result_i64
        };
        let call = self.builder.ins().call(read, &[state, bucket, address]);
        let status = self.builder.inst_results(call)[0];
        let invalid = self.builder.ins().iconst(types::I32, 2);
        let broken = self.builder.ins().icmp(IntCC::Equal, status, invalid);
        self.branch_if(broken, self.fatal_arithmetic);
        let loaded = self.builder.ins().load(
            if float { types::F64 } else { types::I64 },
            MemFlagsData::new(),
            address,
            0,
        );
        let value = if let Some(identity) = identity {
            let one = self.builder.ins().iconst(types::I32, 1);
            let empty = self.builder.ins().icmp(IntCC::Equal, status, one);
            self.builder.ins().select(empty, identity, loaded)
        } else {
            // Only an extremum leaves a bucket empty, and it always carries an identity.
            let one = self.builder.ins().iconst(types::I32, 1);
            let empty = self.builder.ins().icmp(IntCC::Equal, status, one);
            self.branch_if(empty, self.fatal_arithmetic);
            loaded
        };
        let value = self.coerce(
            value,
            if float { Carrier::Float } else { Carrier::Int },
            cell_layout,
        )?;
        self.store_tensor_cell(&target, bucket, value);
        let one = self.builder.ins().iconst(types::I64, 1);
        let next = self.builder.ins().iadd(bucket, one);
        self.builder.def_var(bucket_variable, next);
        self.builder.ins().jump(store_head, &[]);
        self.builder.seal_block(store_head);
        self.builder.switch_to_block(store_done);
        self.builder.seal_block(store_done);

        // Release the state; the exits release whatever is still live.
        let state = self.builder.use_var(self.grouped_state);
        self.builder.ins().call(grouped.free, &[state]);
        let null = self.builder.ins().iconst(self.pointer, 0);
        self.builder.def_var(self.grouped_state, null);
        self.grouped_scope = self.grouped_scope.release();
        Ok(())
    }

    /// Fetch raw bucket buffers once before an inline grouped fold loop; any nonzero status
    /// branches to `fatal_arithmetic` (which releases the live grouped state).
    pub(super) fn load_grouped_inline_slots(
        &mut self,
        slots_fn: cranelift_codegen::ir::FuncRef,
        state: Value,
    ) -> Result<GroupedInlineSlots, String> {
        let word = self.pointer.bytes();
        let align = u8::try_from(word.trailing_zeros()).map_err(|_| "pointer alignment")?;
        let stack_slot =
            self.builder
                .create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                    cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                    word * 3,
                    align,
                ));
        let word_i32 = i32::try_from(word).map_err(|_| "pointer width")?;
        let out_values = self.builder.ins().stack_addr(self.pointer, stack_slot, 0);
        let out_seen = self
            .builder
            .ins()
            .stack_addr(self.pointer, stack_slot, word_i32);
        let out_len = self
            .builder
            .ins()
            .stack_addr(self.pointer, stack_slot, word_i32 * 2);
        let call = self
            .builder
            .ins()
            .call(slots_fn, &[state, out_values, out_seen, out_len]);
        let status = self.builder.inst_results(call)[0];
        let zero32 = self.builder.ins().iconst(types::I32, 0);
        let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero32);
        self.branch_if(failed, self.fatal_arithmetic);
        let flags = MemFlagsData::new();
        let values_ptr = self.builder.ins().load(self.pointer, flags, out_values, 0);
        let seen_ptr = self.builder.ins().load(self.pointer, flags, out_seen, 0);
        let raw_len = self.builder.ins().load(self.pointer, flags, out_len, 0);
        let len = if self.pointer == types::I64 {
            raw_len
        } else {
            self.builder.ins().uextend(types::I64, raw_len)
        };
        Ok(GroupedInlineSlots {
            values_ptr,
            seen_ptr,
            len,
        })
    }

    /// Fold one term inline into a grouped bucket buffer exposed by `faber_grouped_slots`.
    ///
    /// Matches `grouped.rs` exactly: unsigned `bucket < len` bounds check, overflow-checked
    /// `IntSum`/`Count`, and `seen`-gated `IntExtremum`/`FloatExtremum` (keeping the earlier
    /// value on ties, with a number beating NaN).
    pub(super) fn emit_grouped_inline_fold(
        &mut self,
        op: radix_mir_core::MirReduceOp,
        float: bool,
        slots: GroupedInlineSlots,
        bucket: Value,
        value: Value,
    ) -> Result<(), String> {
        use radix_mir_core::MirReduceOp;
        let out_of_range =
            self.builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, bucket, slots.len);
        self.branch_if(out_of_range, self.fatal_arithmetic);

        let bucket_offset = if self.pointer == types::I64 {
            bucket
        } else {
            self.builder.ins().ireduce(self.pointer, bucket)
        };
        let value_offset = self.builder.ins().ishl_imm_u(bucket_offset, 3);
        let value_addr = self.builder.ins().iadd(slots.values_ptr, value_offset);
        let flags = MemFlagsData::new();

        match (op, float) {
            (MirReduceOp::Sum, false) => {
                let current = self.builder.ins().load(types::I64, flags, value_addr, 0);
                let (sum, overflow) = self.builder.ins().sadd_overflow(current, value);
                let zero8 = self.builder.ins().iconst(types::I8, 0);
                let failed = self.builder.ins().icmp(IntCC::NotEqual, overflow, zero8);
                self.branch_if(failed, self.fatal_arithmetic);
                self.builder.ins().store(flags, sum, value_addr, 0);
            }
            (MirReduceOp::Count, false) => {
                let zero64 = self.builder.ins().iconst(types::I64, 0);
                let nonzero = self.builder.ins().icmp(IntCC::NotEqual, value, zero64);
                let increment = self.builder.ins().uextend(types::I64, nonzero);
                let current = self.builder.ins().load(types::I64, flags, value_addr, 0);
                let (sum, overflow) = self.builder.ins().sadd_overflow(current, increment);
                let zero8 = self.builder.ins().iconst(types::I8, 0);
                let failed = self.builder.ins().icmp(IntCC::NotEqual, overflow, zero8);
                self.branch_if(failed, self.fatal_arithmetic);
                self.builder.ins().store(flags, sum, value_addr, 0);
            }
            (MirReduceOp::Max | MirReduceOp::Min, false) => {
                let take_greater = op == MirReduceOp::Max;
                let seen_addr = self.builder.ins().iadd(slots.seen_ptr, bucket_offset);
                let seen_byte = self.builder.ins().load(types::I8, flags, seen_addr, 0);
                let zero8 = self.builder.ins().iconst(types::I8, 0);
                let already_seen = self.builder.ins().icmp(IntCC::NotEqual, seen_byte, zero8);
                let current = self.builder.ins().load(types::I64, flags, value_addr, 0);
                let combined = if take_greater {
                    self.builder.ins().smax(current, value)
                } else {
                    self.builder.ins().smin(current, value)
                };
                let next = self.builder.ins().select(already_seen, combined, value);
                self.builder.ins().store(flags, next, value_addr, 0);
                let one8 = self.builder.ins().iconst(types::I8, 1);
                self.builder.ins().store(flags, one8, seen_addr, 0);
            }
            (MirReduceOp::Max | MirReduceOp::Min, true) => {
                let take_greater = op == MirReduceOp::Max;
                let seen_addr = self.builder.ins().iadd(slots.seen_ptr, bucket_offset);
                let seen_byte = self.builder.ins().load(types::I8, flags, seen_addr, 0);
                let zero8 = self.builder.ins().iconst(types::I8, 0);
                let already_seen = self.builder.ins().icmp(IntCC::NotEqual, seen_byte, zero8);
                let current = self.builder.ins().load(types::F64, flags, value_addr, 0);
                let combined = self.extremum_float(current, value, take_greater);
                let next = self.builder.ins().select(already_seen, combined, value);
                self.builder.ins().store(flags, next, value_addr, 0);
                let one8 = self.builder.ins().iconst(types::I8, 1);
                self.builder.ins().store(flags, one8, seen_addr, 0);
            }
            _ => return Err("kernel grouped inline fold operator".to_owned()),
        }
        Ok(())
    }

    /// The value arguments of a helper's captures: a captured tensor (`None` carrier) passes no
    /// value, since the helper reads it through the argument descriptors.
    pub(super) fn capture_args(
        &mut self,
        captures: &[MirOperand],
        params: &[Option<Carrier>],
    ) -> Result<Vec<Value>, String> {
        let mut values = Vec::with_capacity(params.len() + 1);
        for (capture, want) in captures.iter().zip(params) {
            if let Some(want) = want {
                values.push(self.eval_operand_as(capture, *want)?);
            }
        }
        Ok(values)
    }

    /// Call a compiled internal helper (a reduce term or a group key) with its carrier arguments,
    /// relaying a fault the helper reports under this chunk's lane. A float result is widened to
    /// f64.
    pub(super) fn call_helper(
        &mut self,
        callee: &TermRef,
        mut call_args: Vec<Value>,
    ) -> Result<Value, String> {
        // The fault-status word lives in a stack slot the helper writes on a
        // guard; zero it before every call and relay a nonzero word.
        let slot = self
            .builder
            .create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                12,
                4,
            ));
        let slot_addr = self.builder.ins().stack_addr(types::I64, slot, 0);
        let zero32 = self.builder.ins().iconst(types::I32, 0);
        self.builder
            .ins()
            .store(MemFlagsData::new(), zero32, slot_addr, 0);
        if callee.takes_args {
            call_args.push(self.args_ptr());
        }
        call_args.push(slot_addr);
        let result = self.builder.ins().call(callee.func, &call_args);
        let result = self.builder.inst_results(result)[0];
        let result = if callee.result.is_float() {
            self.widen_to_f64(result, callee.result)?
        } else {
            result
        };
        if callee.faults {
            let faulted = self
                .builder
                .ins()
                .load(types::I32, MemFlagsData::new(), slot_addr, 0);
            let zero = self.builder.ins().iconst(types::I32, 0);
            let failed = self.builder.ins().icmp(IntCC::NotEqual, faulted, zero);
            let relay = self.builder.create_block();
            let continue_block = self.builder.create_block();
            self.builder
                .ins()
                .brif(failed, relay, &[], continue_block, &[]);
            self.builder.switch_to_block(continue_block);
            self.builder.seal_block(continue_block);
            self.builder.switch_to_block(relay);
            // Relay the helper's kind and detail words under this chunk's
            // lane; the run_native_chunk wrapper turns them into delivery.
            let status = self.status_ptr();
            let flags = MemFlagsData::new();
            let lane = self.builder.use_var(self.lane);
            let lane32 = self.builder.ins().ireduce(types::I32, lane);
            self.builder.ins().store(flags, faulted, status, 0);
            self.builder.ins().store(flags, lane32, status, 4);
            let detail = self
                .builder
                .ins()
                .load(types::I32, MemFlagsData::new(), slot_addr, 8);
            self.builder.ins().store(flags, detail, status, 8);
            self.emit_grouped_release();
            self.builder.ins().return_(&[]);
            self.builder.seal_block(relay);
            // Emission continues on the path where the helper did not fault.
            self.builder.switch_to_block(continue_block);
        }
        Ok(result)
    }

    /// The float combine law of `filum_grid.rs`: sum/product round through
    /// binary32 when narrow; extrema keep the previous value on ties and a
    /// number beats NaN.
    pub(super) fn combine_float(
        &mut self,
        op: radix_mir_core::MirReduceOp,
        previous: Value,
        next: Value,
        round_f32: bool,
    ) -> Result<Value, String> {
        use radix_mir_core::MirReduceOp;
        Ok(match op {
            MirReduceOp::Sum => {
                let sum = self.builder.ins().fadd(previous, next);
                if round_f32 { self.round_f32(sum) } else { sum }
            }
            MirReduceOp::Product => {
                let product = self.builder.ins().fmul(previous, next);
                if round_f32 {
                    self.round_f32(product)
                } else {
                    product
                }
            }
            MirReduceOp::Max => self.extremum_float(previous, next, true),
            MirReduceOp::Min => self.extremum_float(previous, next, false),
            _ => return Err("kernel float reduce operator".to_owned()),
        })
    }

    /// Integer combine with the checked add/product posture.
    pub(super) fn combine_int(
        &mut self,
        op: radix_mir_core::MirReduceOp,
        previous: Value,
        next: Value,
    ) -> Result<Value, String> {
        use radix_mir_core::MirReduceOp;
        Ok(match op {
            MirReduceOp::Sum => {
                let (sum, overflow) = self.builder.ins().sadd_overflow(previous, next);
                let zero = self.builder.ins().iconst(types::I8, 0);
                let failed = self.builder.ins().icmp(IntCC::NotEqual, overflow, zero);
                self.branch_if(failed, self.fatal_arithmetic);
                sum
            }
            MirReduceOp::Product => {
                let (product, overflow) = self.builder.ins().smul_overflow(previous, next);
                let zero = self.builder.ins().iconst(types::I8, 0);
                let failed = self.builder.ins().icmp(IntCC::NotEqual, overflow, zero);
                self.branch_if(failed, self.fatal_arithmetic);
                product
            }
            MirReduceOp::Max => self.extremum_int(previous, next, true),
            MirReduceOp::Min => self.extremum_int(previous, next, false),
            _ => return Err("kernel integer reduce operator".to_owned()),
        })
    }
}

/// A compiled term helper a reduce calls.
pub(super) struct TermCall {
    /// The helper as imported into the chunk function.
    pub(super) callee: TermRef,
    /// Capture operands evaluated per element, in order.
    pub(super) captures: Vec<MirOperand>,
    /// Carrier the fold accumulates in: f64 for either float width (the
    /// narrow case rounds after each combine), else the term's own.
    pub(super) carrier: Carrier,
}

/// The bulk result sinks of one body: for each result temp whose only
/// consumer is a return or one forward into a tensor binding, the binding
/// the operation writes directly, so the forward moves nothing.
pub(super) fn bulk_result_targets(
    function: &MirFunction,
    bindings: &TensorBindings<MirLocalId, MirTempId, TensorBinding>,
) -> Vec<(MirTempId, TensorBinding)> {
    let mut targets = Vec::new();
    let bulk: Vec<MirTempId> = function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call:
                    MirRuntimeCall {
                        intrinsic: MirIntrinsic::ThreadReduce(op),
                        ..
                    },
            } if op.group.is_some() && destination.projections.is_empty() => {
                match destination.base {
                    MirPlaceBase::Temp(temp) => Some(temp),
                    MirPlaceBase::Local(_) => None,
                }
            }
            MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call:
                    MirRuntimeCall {
                        intrinsic:
                            MirIntrinsic::Collection(MirCollectionOp::TensorMatMul)
                            | MirIntrinsic::Scan(_),
                        ..
                    },
            } if destination.projections.is_empty() => match destination.base {
                MirPlaceBase::Temp(temp) => Some(temp),
                MirPlaceBase::Local(_) => None,
            },
            _ => None,
        })
        .collect();
    for temp in bulk {
        // More than one consumer needs a materialized tensor, not a single
        // copy-elided sink. Never skip a second forward and leave stale data.
        let mut sinks = Vec::new();
        for block in &function.blocks {
            if matches!(&block.terminator.kind, MirTerminatorKind::Return(Some(operand))
                if operand_temp(operand) == Some(temp))
            {
                sinks.push(bindings.output());
            }
            for statement in &block.statements {
                if let MirStatementKind::Assign { place, value } = &statement.kind
                    && matches!(&value.kind, MirValueKind::Operand(operand)
                        if operand_temp(operand) == Some(temp))
                {
                    let sink = if place.projections.is_empty() {
                        match place.base {
                            MirPlaceBase::Local(local) => bindings.parameter(local),
                            MirPlaceBase::Temp(_) => None,
                        }
                    } else {
                        None
                    };
                    sinks.push(sink);
                }
            }
        }
        if let [Some(binding)] = sinks.as_slice() {
            targets.push((temp, owned_binding(binding)));
        }
    }
    targets
}
