//! Host MIR emission for conservative prefix-pruned factored space extremum reductions.
//!
//! Precomputes directional row extrema once per invocation for present free-free factor pairs,
//! initializes an optional feasible incumbent before the prefix loop, computes conservative exact
//! directional bounds per prefix `0..split_depth`, bypasses the entire suffix loop via an explicit
//! CFG branch when a prefix is strictly worse than the current incumbent, and reuses the exact
//! factored fold on retained suffixes while preserving earliest declaration-order tie-breaking.

use super::super::ReductionExpr;
use super::candidate::{ExtremumDirection, SpaceExtremumCandidate, body_has_effects};
use super::host_fold::{
    HostFactoredFoldRequest, HostFactoredFoldResult, HostFactoredPartial, HostFoldDecline, HostRouteOptions,
    HostSpaceOptRouteMode, PreparedFoldPlan, ValidatedFoldInputs,
};
use super::host_prep::{HostPrepDecline, PreparedHostFactorTables, ScratchTypes, resolve_scratch_types};
use super::prefix_bounds::{
    PrefixBoundDecline, PrefixBoundPlan, plan_prefix_bounds, plan_prefix_bounds_for_guarded_row_sum,
};
use super::range_proof::{ExecutionTargetContract, FactorIntermediateRanges, IntegerRangeProof, ProvenIntWidth};
use super::safety::SpaceSafetyReport;
use crate::lower::FunctionBuilder;
use crate::lower::expr::HirExpressionLoweringVisitor;
use crate::lower::space::SpaceLoweringDescriptor;
use radix_hir::{HirBlock, HirExpression};
use radix_lexer::Span;
use radix_mir::{
    MirAggregateFields, MirAggregateKind, MirBinOp, MirBlockId, MirCollectionOp, MirConstant, MirIntrinsic, MirLocalId,
    MirOperand, MirPlace, MirTerminatorKind, MirType, MirValueKind,
};

/// Traversal order over prefixes `0..prefix_count` (`Reversed` is used in tie-order tests).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HostPrefixOrder {
    #[default]
    Forward,
    Reversed,
}

/// Optional feasible incumbent seeding mode executed before entering the prefix loop.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostBoundedSeedMode {
    None,
    FirstFeasibleInMir { max_probes: u64 },
    InjectedPosition { dense_position: u64 },
}

/// Independent `i64` diagnostic counters incremented inside emitted host bounded MIR.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HostBoundedCounters {
    pub prefixes_pruned: Option<MirLocalId>,
    pub prefixes_retained: Option<MirLocalId>,
    pub scored_members: Option<MirLocalId>,
    pub seed_probes: Option<MirLocalId>,
    pub pilot_prefixes_tested: Option<MirLocalId>,
    pub switched_to_dense: Option<MirLocalId>,
    pub refinements: Option<MirLocalId>,
}

/// Request describing a host prefix-pruned factored extremum fold over prepared factor tables.
#[allow(dead_code)]
pub(in crate::lower) struct HostBoundedFoldRequest<'a> {
    pub reduction: ReductionExpr<'a>,
    pub candidate: &'a SpaceExtremumCandidate,
    pub descriptor: &'a SpaceLoweringDescriptor,
    pub tables: &'a PreparedHostFactorTables,
    pub proof: &'a IntegerRangeProof,
    pub safety: &'a SpaceSafetyReport,
    pub guarded_full_ranges: Option<&'a FactorIntermediateRanges>,
    pub split_depth: usize,
    pub max_scratch_bytes: u64,
    pub prefix_order: HostPrefixOrder,
    pub seed_mode: HostBoundedSeedMode,
    pub pilot_prefixes: Option<u64>,
    pub counters: HostBoundedCounters,
}

/// Structured decline returned before emitting any MIR when bounded host folding cannot apply.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostBoundedDecline {
    InvalidSplitDepth { split_depth: usize, rank: usize },
    PrefixBoundDeclined(PrefixBoundDecline),
    ScratchBudgetExceeded { required_bytes: u64, budget_bytes: u64 },
    FoldDeclined(HostFoldDecline),
    CapacityOverflow,
    MissingScratchType(&'static str),
    TargetNotAuthorized,
    ProofMismatch,
}

impl From<PrefixBoundDecline> for HostBoundedDecline {
    fn from(value: PrefixBoundDecline) -> Self {
        Self::PrefixBoundDeclined(value)
    }
}

impl From<HostFoldDecline> for HostBoundedDecline {
    fn from(value: HostFoldDecline) -> Self {
        Self::FoldDeclined(value)
    }
}

impl From<HostPrepDecline> for HostBoundedDecline {
    fn from(value: HostPrepDecline) -> Self {
        match value {
            HostPrepDecline::MissingScratchType(msg) => Self::MissingScratchType(msg),
            HostPrepDecline::TargetNotAuthorized => Self::TargetNotAuthorized,
            other => Self::FoldDeclined(HostFoldDecline::from(other)),
        }
    }
}

/// Emitted MIR result operand, CFG block metadata, and byte accounting for bounded host folding.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct HostBoundedFoldResult {
    pub operand: MirOperand,
    pub row_extrema_entry_block: Option<MirBlockId>,
    pub row_extrema_blocks: Vec<MirBlockId>,
    pub seed_blocks: Vec<MirBlockId>,
    pub prune_branch_block: MirBlockId,
    pub prune_skip_block: MirBlockId,
    pub suffix_loop_blocks: Vec<MirBlockId>,
    pub total_scratch_bytes: u64,
    pub row_extrema_bytes: u64,
}

/// Internal options for the forced bounded-fold route harness.
#[allow(dead_code)]
pub(in crate::lower) struct HostBoundedRouteOptions<'a> {
    pub split_depth: usize,
    pub max_scratch_bytes: u64,
    pub prefix_order: HostPrefixOrder,
    pub seed_mode: HostBoundedSeedMode,
    pub pilot_prefixes: Option<u64>,
    pub counters: HostBoundedCounters,
    pub dynamic_row_extent_expr: Option<&'a HirExpression>,
    pub preflight_override: Option<IntegerRangeProof>,
}

/// Outcome selected by [`FunctionBuilder::emit_host_bounded_route`].
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum HostBoundedRouteOutcome {
    Bounded(HostBoundedFoldResult),
    FactoredFallback(HostFactoredFoldResult),
    DirectFallback(HostFactoredFoldResult),
}

/// Result returned by [`FunctionBuilder::emit_host_bounded_route`].
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct HostBoundedRouteResult {
    pub operand: MirOperand,
    pub outcome: HostBoundedRouteOutcome,
}

struct ValidatedBoundedPlan {
    entry_block: MirBlockId,
    validated: ValidatedFoldInputs,
    prefix_plan: PrefixBoundPlan,
    scratch: ScratchTypes,
    acc_width: ProvenIntWidth,
    capacity_u64: u64,
    capacity_i64: i64,
    prefix_count_i64: i64,
    suffix_size_i64: i64,
    pilot_k_i64: Option<i64>,
    prefix_strides_i64: Vec<i64>,
    pair_offsets: Vec<((usize, usize), i64)>,
    backing_words_i64: i64,
    row_extrema_bytes: u64,
    total_scratch_bytes: u64,
    is_empty_domain: bool,
}

impl FunctionBuilder<'_> {
    fn validate_host_bounded_request(
        &self,
        request: &HostBoundedFoldRequest<'_>,
    ) -> Result<ValidatedBoundedPlan, HostBoundedDecline> {
        let Some(entry_block) = self.storage.frontier.current() else {
            return Err(HostBoundedDecline::FoldDeclined(HostFoldDecline::UnsupportedOperator));
        };
        if !self.current_is_open() {
            return Err(HostBoundedDecline::FoldDeclined(HostFoldDecline::UnsupportedOperator));
        }

        let rank = request.descriptor.rank();
        if request.split_depth == 0 || request.split_depth >= rank {
            return Err(HostBoundedDecline::InvalidSplitDepth { split_depth: request.split_depth, rank });
        }
        if !request.proof.authorizes(ExecutionTargetContract::HostExact) {
            return Err(HostBoundedDecline::TargetNotAuthorized);
        }
        if request.tables.cell_width != request.proof.table_cell_width
            || request.tables.accumulator_width != request.proof.accumulator_width
            || request.tables.layout.extents != request.descriptor.extents()
        {
            return Err(HostBoundedDecline::ProofMismatch);
        }

        let prefix_plan = match request.guarded_full_ranges {
            Some(full_ranges) => plan_prefix_bounds_for_guarded_row_sum(
                request.descriptor,
                &request.tables.layout,
                request.proof,
                full_ranges,
                request.safety,
                request.split_depth,
                request.candidate.op.direction(),
            )?,
            None => plan_prefix_bounds(
                request.descriptor,
                &request.tables.layout,
                request.proof,
                request.safety,
                request.split_depth,
                request.candidate.op.direction(),
            )?,
        };

        let fold_req = HostFactoredFoldRequest {
            reduction: request.reduction,
            candidate: request.candidate,
            descriptor: request.descriptor,
            tables: request.tables,
            ordinal_range: None,
            visit_counter: request.counters.scored_members,
        };
        let validated = self.validate_fold_inputs(&fold_req)?;

        if let Some(identity) = request.reduction.identity {
            let empty_body = HirBlock::simple(Vec::new(), None, identity.span);
            if body_has_effects(&empty_body, Some(identity)) {
                return Err(HostBoundedDecline::FoldDeclined(HostFoldDecline::UnsupportedOperator));
            }
        }

        let capacity_u64 =
            u64::try_from(request.descriptor.capacity()).map_err(|_| HostBoundedDecline::CapacityOverflow)?;
        let capacity_i64 = i64::try_from(capacity_u64).map_err(|_| HostBoundedDecline::CapacityOverflow)?;
        if let HostBoundedSeedMode::InjectedPosition { dense_position } = request.seed_mode
            && dense_position >= capacity_u64
        {
            return Err(HostBoundedDecline::FoldDeclined(HostFoldDecline::OrdinalRangeInvalid {
                start: dense_position,
                end: dense_position.saturating_add(1),
                capacity: capacity_u64,
            }));
        }

        let extents = request.descriptor.extents();
        let mut prefix_count_u64 = 1u64;
        for &ext in &extents[..request.split_depth] {
            prefix_count_u64 = prefix_count_u64
                .checked_mul(ext)
                .ok_or(HostBoundedDecline::CapacityOverflow)?;
        }
        let prefix_count_i64 = i64::try_from(prefix_count_u64).map_err(|_| HostBoundedDecline::CapacityOverflow)?;

        let mut suffix_size_u64 = 1u64;
        for &ext in &extents[request.split_depth..] {
            suffix_size_u64 = suffix_size_u64
                .checked_mul(ext)
                .ok_or(HostBoundedDecline::CapacityOverflow)?;
        }
        let suffix_size_i64 = i64::try_from(suffix_size_u64).map_err(|_| HostBoundedDecline::CapacityOverflow)?;

        let is_empty_domain = request.descriptor.is_empty() || request.descriptor.is_constantly_false;
        let pilot_k_i64 = match request.pilot_prefixes {
            Some(pilot_k)
                if !is_empty_domain
                    && pilot_k > 0
                    && pilot_k < prefix_count_u64
                    && request.prefix_order == HostPrefixOrder::Forward =>
            {
                let k_i64 = i64::try_from(pilot_k).map_err(|_| HostBoundedDecline::CapacityOverflow)?;
                if k_i64.checked_mul(suffix_size_i64).is_none() {
                    return Err(HostBoundedDecline::CapacityOverflow);
                }
                Some(k_i64)
            }
            _ => None,
        };

        let mut prefix_strides_i64 = vec![1i64; request.split_depth];
        for p in (0..request.split_depth.saturating_sub(1)).rev() {
            prefix_strides_i64[p] = prefix_strides_i64[p + 1]
                .checked_mul(validated.extents_i64[p + 1])
                .ok_or(HostBoundedDecline::CapacityOverflow)?;
        }

        let acc_width = request.proof.accumulator_width;
        let scratch = resolve_scratch_types(self.types, acc_width, acc_width)?;

        let (pair_offsets, backing_words_i64, row_extrema_bytes) = if is_empty_domain
            || prefix_plan.present_free_free_pairs.is_empty()
        {
            (Vec::new(), 0i64, 0u64)
        } else {
            let mut offsets = Vec::with_capacity(prefix_plan.present_free_free_pairs.len());
            let mut cell_count = 0u64;
            for &(left, right) in &prefix_plan.present_free_free_pairs {
                let offset_i64 = i64::try_from(cell_count).map_err(|_| HostBoundedDecline::CapacityOverflow)?;
                offsets.push(((left, right), offset_i64));
                cell_count = cell_count
                    .checked_add(extents[left])
                    .ok_or(HostBoundedDecline::CapacityOverflow)?;
            }
            let words_per_cell = if acc_width == ProvenIntWidth::I128 { 2u64 } else { 1u64 };
            let backing_words = cell_count
                .checked_mul(words_per_cell)
                .ok_or(HostBoundedDecline::CapacityOverflow)?;
            let backing_words_i64 = i64::try_from(backing_words).map_err(|_| HostBoundedDecline::CapacityOverflow)?;
            let row_extrema_bytes = backing_words
                .checked_mul(8)
                .ok_or(HostBoundedDecline::CapacityOverflow)?;
            (offsets, backing_words_i64, row_extrema_bytes)
        };

        let total_scratch_bytes = request
            .tables
            .layout
            .padded_total_bytes
            .checked_add(row_extrema_bytes)
            .ok_or(HostBoundedDecline::CapacityOverflow)?;
        if total_scratch_bytes > request.max_scratch_bytes {
            return Err(HostBoundedDecline::ScratchBudgetExceeded {
                required_bytes: total_scratch_bytes,
                budget_bytes: request.max_scratch_bytes,
            });
        }

        Ok(ValidatedBoundedPlan {
            entry_block,
            validated,
            prefix_plan,
            scratch,
            acc_width,
            capacity_u64,
            capacity_i64,
            prefix_count_i64,
            suffix_size_i64,
            pilot_k_i64,
            prefix_strides_i64,
            pair_offsets,
            backing_words_i64,
            row_extrema_bytes,
            total_scratch_bytes,
            is_empty_domain,
        })
    }

    fn emit_inc_counter(&mut self, counter: Option<MirLocalId>, int_ty: MirType, span: Span) {
        if let Some(counter_local) = counter {
            let next = self.binary_temp(
                MirBinOp::Add,
                MirOperand::Place(MirPlace::local(counter_local)),
                MirOperand::Constant(MirConstant::Int(1)),
                int_ty,
                span,
            );
            self.assign(MirPlace::local(counter_local), next, int_ty, span);
        }
    }

    fn emit_bounded_for_range(
        &mut self,
        start_i64: i64,
        limit_i64: i64,
        scratch: ScratchTypes,
        span: Span,
        body: impl FnOnce(&mut Self, MirOperand) -> Result<(), HostBoundedDecline>,
    ) -> Result<(), HostBoundedDecline> {
        let cursor = self.declare_prep_local(scratch.int_ty, true, span);
        let head = self.fresh_block(span);
        let step = self.fresh_block(span);
        let done = self.fresh_block(span);

        self.assign(
            MirPlace::local(cursor),
            MirOperand::Constant(MirConstant::Int(start_i64)),
            scratch.int_ty,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(head), span);

        self.switch_to(head);
        let cur = MirOperand::Place(MirPlace::local(cursor));
        let cond = self.binary_temp(
            MirBinOp::Lt,
            cur.clone(),
            MirOperand::Constant(MirConstant::Int(limit_i64)),
            scratch.bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: cond, then_block: step, else_block: done },
            span,
        );

        self.switch_to(step);
        body(self, cur.clone())?;
        if self.current_is_open() {
            let next = self.binary_temp(
                MirBinOp::Add,
                cur,
                MirOperand::Constant(MirConstant::Int(1)),
                scratch.int_ty,
                span,
            );
            self.assign(MirPlace::local(cursor), next, scratch.int_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(head), span);
        }

        self.switch_to(done);
        Ok(())
    }

    fn emit_update_extremum_local(
        &mut self,
        best_local: MirLocalId,
        cand: MirOperand,
        direction: ExtremumDirection,
        acc_ty: MirType,
        bool_ty: MirType,
        span: Span,
    ) {
        // Direct comparison preserves i64::MIN / i128::MIN without negation.
        let cmp_op = match direction {
            ExtremumDirection::Min => MirBinOp::Lt,
            ExtremumDirection::Max => MirBinOp::Gt,
        };
        let better = self.binary_temp(
            cmp_op,
            cand.clone(),
            MirOperand::Place(MirPlace::local(best_local)),
            bool_ty,
            span,
        );
        let take_block = self.fresh_block(span);
        let join_block = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: better, then_block: take_block, else_block: join_block },
            span,
        );
        self.switch_to(take_block);
        self.assign(MirPlace::local(best_local), cand, acc_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(join_block), span);
        self.switch_to(join_block);
    }

    fn emit_read_row_extremum_cell(
        &mut self,
        row_extrema_local: MirLocalId,
        offset_i64: i64,
        x_op: MirOperand,
        acc_width: ProvenIntWidth,
        scratch: ScratchTypes,
        span: Span,
    ) -> Result<MirOperand, HostBoundedDecline> {
        let cell_idx = if offset_i64 == 0 {
            x_op
        } else {
            self.binary_temp(
                MirBinOp::Add,
                MirOperand::Constant(MirConstant::Int(offset_i64)),
                x_op,
                scratch.int_ty,
                span,
            )
        };
        let buffer = MirOperand::Place(MirPlace::local(row_extrema_local));
        if acc_width != ProvenIntWidth::I128 {
            let idx = self
                .scan_index_list(vec![cell_idx], span)
                .ok_or(HostBoundedDecline::MissingScratchType("host factor index array"))?;
            return Ok(self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![buffer, idx],
                scratch.int_ty,
                span,
            ));
        }

        let i128_id = scratch
            .i128_id
            .ok_or(HostBoundedDecline::MissingScratchType("i128 arithmetic carrier"))?;
        let cell_idx = if matches!(cell_idx, MirOperand::Value(_)) {
            self.assign_temp(MirValueKind::Operand(cell_idx), scratch.int_ty, span)
        } else {
            cell_idx
        };
        let word_base = self.binary_temp(
            MirBinOp::Mul,
            cell_idx,
            MirOperand::Constant(MirConstant::Int(2)),
            scratch.int_ty,
            span,
        );
        let word_hi = self.binary_temp(
            MirBinOp::Add,
            word_base.clone(),
            MirOperand::Constant(MirConstant::Int(1)),
            scratch.int_ty,
            span,
        );
        let idx_lo = self
            .scan_index_list(vec![word_base], span)
            .ok_or(HostBoundedDecline::MissingScratchType("host factor index array"))?;
        let lo = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorGet),
            vec![buffer.clone(), idx_lo],
            scratch.int_ty,
            span,
        );
        let idx_hi = self
            .scan_index_list(vec![word_hi], span)
            .ok_or(HostBoundedDecline::MissingScratchType("host factor index array"))?;
        let hi = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorGet),
            vec![buffer, idx_hi],
            scratch.int_ty,
            span,
        );
        Ok(self.emit_recombine_i64_pair(lo, hi, scratch.int_id, i128_id, span))
    }

    fn collect_blocks_from(&self, start_idx: usize) -> Result<Vec<MirBlockId>, HostBoundedDecline> {
        let end_idx = self.blocks.len();
        let mut out = Vec::with_capacity(end_idx.saturating_sub(start_idx));
        for idx in start_idx..end_idx {
            let block_u32 = u32::try_from(idx).map_err(|_| HostBoundedDecline::CapacityOverflow)?;
            out.push(MirBlockId(block_u32));
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_prepare_row_extrema(
        &mut self,
        tables: &PreparedHostFactorTables,
        plan: &ValidatedBoundedPlan,
        span: Span,
    ) -> Result<(Option<MirLocalId>, Option<MirBlockId>, Vec<MirBlockId>), HostBoundedDecline> {
        if plan.pair_offsets.is_empty() {
            return Ok((None, None, Vec::new()));
        }

        let start_idx = self.blocks.len();
        let entry = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(entry), span);
        self.switch_to(entry);

        let scratch = plan.scratch;
        let acc_ty = plan.validated.acc_ty;
        let direction = plan.prefix_plan.direction;

        let seed = self.construct_temp(
            MirAggregateKind::Tensor,
            MirAggregateFields::Ordered(Vec::new()),
            scratch.buffer_ty,
            span,
        );
        let shape_list = self
            .scan_index_list(vec![MirOperand::Constant(MirConstant::Int(plan.backing_words_i64))], span)
            .ok_or(HostBoundedDecline::MissingScratchType("host factor index array"))?;
        let created = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
            vec![seed, MirOperand::Constant(MirConstant::Int(0)), shape_list],
            scratch.buffer_ty,
            span,
        );
        let row_extrema_local = self.declare_prep_local(scratch.buffer_ty, true, span);
        self.assign(MirPlace::local(row_extrema_local), created, scratch.buffer_ty, span);

        for &((left_axis, right_axis), offset_i64) in &plan.pair_offsets {
            let ext_i = plan.validated.extents_i64[left_axis];
            let ext_j = plan.validated.extents_i64[right_axis];
            self.emit_bounded_for_range(0, ext_i, scratch, span, |builder, x| {
                let first = builder
                    .emit_read_pair_factor(
                        tables,
                        left_axis,
                        right_axis,
                        x.clone(),
                        MirOperand::Constant(MirConstant::Int(0)),
                        span,
                    )
                    .ok_or(HostBoundedDecline::MissingScratchType("host factor pair read"))?;
                let row_best = builder.declare_prep_local(acc_ty, true, span);
                builder.assign(MirPlace::local(row_best), first, acc_ty, span);

                if ext_j > 1 {
                    builder.emit_bounded_for_range(1, ext_j, scratch, span, |builder, y| {
                        let cand = builder
                            .emit_read_pair_factor(tables, left_axis, right_axis, x.clone(), y, span)
                            .ok_or(HostBoundedDecline::MissingScratchType("host factor pair read"))?;
                        builder.emit_update_extremum_local(row_best, cand, direction, acc_ty, scratch.bool_ty, span);
                        Ok(())
                    })?;
                }

                let cell_idx = if offset_i64 == 0 {
                    x
                } else {
                    builder.binary_temp(
                        MirBinOp::Add,
                        MirOperand::Constant(MirConstant::Int(offset_i64)),
                        x,
                        scratch.int_ty,
                        span,
                    )
                };
                builder.emit_write_factor_cell(
                    row_extrema_local,
                    cell_idx,
                    MirOperand::Place(MirPlace::local(row_best)),
                    plan.acc_width,
                    plan.acc_width,
                    scratch,
                    span,
                )?;
                Ok(())
            })?;
        }

        let row_extrema_blocks = self.collect_blocks_from(start_idx)?;
        let exit = self.fresh_block(span);
        self.terminate_open_current(MirTerminatorKind::Goto(exit), span);
        self.switch_to(exit);

        Ok((Some(row_extrema_local), Some(entry), row_extrema_blocks))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_seed_incumbent(
        &mut self,
        request: &HostBoundedFoldRequest<'_>,
        fold_req: &HostFactoredFoldRequest<'_>,
        plan: &ValidatedBoundedPlan,
        partial: &HostFactoredPartial,
        const_local: MirLocalId,
        span: Span,
    ) -> Result<Vec<MirBlockId>, HostBoundedDecline> {
        let start_idx = self.blocks.len();
        match request.seed_mode {
            HostBoundedSeedMode::None => Ok(Vec::new()),
            HostBoundedSeedMode::FirstFeasibleInMir { max_probes } => {
                let limit = plan.capacity_u64.min(max_probes);
                let limit_i64 = i64::try_from(limit).map_err(|_| HostBoundedDecline::CapacityOverflow)?;
                if limit_i64 == 0 {
                    return Ok(Vec::new());
                }

                let pos_local = self.declare_prep_local(plan.validated.int_ty, true, span);
                self.assign(
                    MirPlace::local(pos_local),
                    MirOperand::Constant(MirConstant::Int(0)),
                    plan.validated.int_ty,
                    span,
                );

                let cond = self.fresh_block(span);
                let probe = self.fresh_block(span);
                let inc = self.fresh_block(span);
                self.terminate_current(MirTerminatorKind::Goto(cond), span);

                // Collect loop blocks before `done` so `done` itself is outside `seed_blocks`.
                let mut seed_blocks = self.collect_blocks_from(start_idx)?;
                let done = self.fresh_block(span);

                self.switch_to(cond);
                let cur_pos = MirOperand::Place(MirPlace::local(pos_local));
                let live = self.binary_temp(
                    MirBinOp::Lt,
                    cur_pos.clone(),
                    MirOperand::Constant(MirConstant::Int(limit_i64)),
                    plan.validated.bool_ty,
                    span,
                );
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: live, then_block: probe, else_block: done },
                    span,
                );

                self.switch_to(probe);
                let before_guard_idx = self.blocks.len();
                let probe_res: Result<(), HostBoundedDecline> = self.with_bindings_snapshot(|builder| {
                    let positions = builder.emit_decode_positions(fold_req, &plan.validated, pos_local, span)?;
                    builder.emit_loop_membership_guard(fold_req, &plan.validated, &positions, inc, span)?;
                    builder.emit_inc_counter(request.counters.seed_probes, plan.validated.int_ty, span);
                    let score =
                        builder.emit_factored_score(request.tables, const_local, &positions, &plan.validated, span)?;
                    let coords: Vec<MirOperand> = positions
                        .iter()
                        .map(|&p| MirOperand::Place(MirPlace::local(p)))
                        .collect();
                    builder.emit_update_factored_partial(
                        partial,
                        score.clone(),
                        score,
                        &coords,
                        MirOperand::Place(MirPlace::local(pos_local)),
                        span,
                    );
                    builder.terminate_open_current(MirTerminatorKind::Goto(done), span);
                    Ok(())
                });
                probe_res?;
                seed_blocks.extend(self.collect_blocks_from(before_guard_idx)?);

                self.switch_to(inc);
                let next_pos = self.binary_temp(
                    MirBinOp::Add,
                    cur_pos,
                    MirOperand::Constant(MirConstant::Int(1)),
                    plan.validated.int_ty,
                    span,
                );
                self.assign(MirPlace::local(pos_local), next_pos, plan.validated.int_ty, span);
                self.terminate_current(MirTerminatorKind::Goto(cond), span);

                self.switch_to(done);
                Ok(seed_blocks)
            }
            HostBoundedSeedMode::InjectedPosition { dense_position } => {
                let pos_i64 = i64::try_from(dense_position).map_err(|_| HostBoundedDecline::CapacityOverflow)?;
                let pos_local = self.declare_prep_local(plan.validated.int_ty, false, span);
                self.assign(
                    MirPlace::local(pos_local),
                    MirOperand::Constant(MirConstant::Int(pos_i64)),
                    plan.validated.int_ty,
                    span,
                );

                let probe = self.fresh_block(span);
                self.terminate_current(MirTerminatorKind::Goto(probe), span);
                let mut seed_blocks = self.collect_blocks_from(start_idx)?;
                let done = self.fresh_block(span);

                self.switch_to(probe);
                let before_guard_idx = self.blocks.len();
                let probe_res: Result<(), HostBoundedDecline> = self.with_bindings_snapshot(|builder| {
                    let positions = builder.emit_decode_positions(fold_req, &plan.validated, pos_local, span)?;
                    builder.emit_loop_membership_guard(fold_req, &plan.validated, &positions, done, span)?;
                    builder.emit_inc_counter(request.counters.seed_probes, plan.validated.int_ty, span);
                    let score =
                        builder.emit_factored_score(request.tables, const_local, &positions, &plan.validated, span)?;
                    let coords: Vec<MirOperand> = positions
                        .iter()
                        .map(|&p| MirOperand::Place(MirPlace::local(p)))
                        .collect();
                    builder.emit_update_factored_partial(
                        partial,
                        score.clone(),
                        score,
                        &coords,
                        MirOperand::Constant(MirConstant::Int(pos_i64)),
                        span,
                    );
                    builder.terminate_open_current(MirTerminatorKind::Goto(done), span);
                    Ok(())
                });
                probe_res?;
                seed_blocks.extend(self.collect_blocks_from(before_guard_idx)?);

                self.switch_to(done);
                Ok(seed_blocks)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_axis_bound_contrib(
        &mut self,
        tables: &PreparedHostFactorTables,
        plan: &ValidatedBoundedPlan,
        row_extrema_local: Option<MirLocalId>,
        prefix_positions: &[MirLocalId],
        axis_i: usize,
        x_op: MirOperand,
        split_depth: usize,
        rank: usize,
        span: Span,
    ) -> Result<MirOperand, HostBoundedDecline> {
        let acc_ty = plan.validated.acc_ty;
        let mut contrib = if tables.layout.unary.contains_key(&axis_i) {
            self.emit_read_unary_factor(tables, axis_i, x_op.clone(), span)
                .ok_or(HostBoundedDecline::MissingScratchType("host factor unary read"))?
        } else {
            self.emit_convert(
                MirOperand::Constant(MirConstant::Int(0)),
                plan.scratch.int_id,
                plan.validated.acc_id,
                span,
            )
        };

        for (p, &prefix_pos_local) in prefix_positions.iter().enumerate().take(split_depth) {
            if tables.layout.pairs.contains_key(&(p, axis_i)) {
                let pair_val = self
                    .emit_read_pair_factor(
                        tables,
                        p,
                        axis_i,
                        MirOperand::Place(MirPlace::local(prefix_pos_local)),
                        x_op.clone(),
                        span,
                    )
                    .ok_or(HostBoundedDecline::MissingScratchType("host factor pair read"))?;
                contrib = self.binary_temp(MirBinOp::Add, contrib, pair_val, acc_ty, span);
            }
        }

        for j in (axis_i + 1)..rank {
            if let Some(&(_, offset_i64)) = plan
                .pair_offsets
                .iter()
                .find(|&&(pair, _)| pair == (axis_i, j))
                && let Some(row_ext_local) = row_extrema_local
            {
                let row_ext = self.emit_read_row_extremum_cell(
                    row_ext_local,
                    offset_i64,
                    x_op.clone(),
                    plan.acc_width,
                    plan.scratch,
                    span,
                )?;
                contrib = self.binary_temp(MirBinOp::Add, contrib, row_ext, acc_ty, span);
            }
        }

        Ok(contrib)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_prefix_bound_acc(
        &mut self,
        tables: &PreparedHostFactorTables,
        plan: &ValidatedBoundedPlan,
        row_extrema_local: Option<MirLocalId>,
        const_local: MirLocalId,
        prefix_positions: &[MirLocalId],
        split_depth: usize,
        rank: usize,
        span: Span,
    ) -> Result<MirLocalId, HostBoundedDecline> {
        let acc_ty = plan.validated.acc_ty;
        let bound_local = self.declare_prep_local(acc_ty, true, span);
        let mut fixed_acc = MirOperand::Place(MirPlace::local(const_local));

        for p in 0..split_depth {
            if tables.layout.unary.contains_key(&p) {
                let u_p = self
                    .emit_read_unary_factor(tables, p, MirOperand::Place(MirPlace::local(prefix_positions[p])), span)
                    .ok_or(HostBoundedDecline::MissingScratchType("host factor unary read"))?;
                fixed_acc = self.binary_temp(MirBinOp::Add, fixed_acc, u_p, acc_ty, span);
            }
            for q in (p + 1)..split_depth {
                if tables.layout.pairs.contains_key(&(p, q)) {
                    let v_pq = self
                        .emit_read_pair_factor(
                            tables,
                            p,
                            q,
                            MirOperand::Place(MirPlace::local(prefix_positions[p])),
                            MirOperand::Place(MirPlace::local(prefix_positions[q])),
                            span,
                        )
                        .ok_or(HostBoundedDecline::MissingScratchType("host factor pair read"))?;
                    fixed_acc = self.binary_temp(MirBinOp::Add, fixed_acc, v_pq, acc_ty, span);
                }
            }
        }
        self.assign(MirPlace::local(bound_local), fixed_acc, acc_ty, span);

        let direction = plan.prefix_plan.direction;
        for axis_i in split_depth..rank {
            let has_terms = tables.layout.unary.contains_key(&axis_i)
                || (0..split_depth).any(|p| tables.layout.pairs.contains_key(&(p, axis_i)))
                || ((axis_i + 1)..rank).any(|j| tables.layout.pairs.contains_key(&(axis_i, j)));
            if !has_terms {
                continue;
            }

            let ext_i = plan.validated.extents_i64[axis_i];
            let first_contrib = self.emit_axis_bound_contrib(
                tables,
                plan,
                row_extrema_local,
                prefix_positions,
                axis_i,
                MirOperand::Constant(MirConstant::Int(0)),
                split_depth,
                rank,
                span,
            )?;
            let axis_best = self.declare_prep_local(acc_ty, true, span);
            self.assign(MirPlace::local(axis_best), first_contrib, acc_ty, span);

            if ext_i > 1 {
                self.emit_bounded_for_range(1, ext_i, plan.scratch, span, |builder, x| {
                    let contrib = builder.emit_axis_bound_contrib(
                        tables,
                        plan,
                        row_extrema_local,
                        prefix_positions,
                        axis_i,
                        x,
                        split_depth,
                        rank,
                        span,
                    )?;
                    builder.emit_update_extremum_local(
                        axis_best,
                        contrib,
                        direction,
                        acc_ty,
                        plan.validated.bool_ty,
                        span,
                    );
                    Ok(())
                })?;
            }

            let next_bound = self.binary_temp(
                MirBinOp::Add,
                MirOperand::Place(MirPlace::local(bound_local)),
                MirOperand::Place(MirPlace::local(axis_best)),
                acc_ty,
                span,
            );
            self.assign(MirPlace::local(bound_local), next_bound, acc_ty, span);
        }

        Ok(bound_local)
    }

    fn with_host_bounded_transaction<T, E>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, Option<E>> {
        let mut staged = self.reduction_snapshot();
        staged.divergence_mark = None;
        let queues = self.context.tensor_edges.clone();
        staged.context.tensor_edges.pending_limes = Default::default();
        staged.context.tensor_edges.pending_sort_directions = Default::default();
        staged.context.tensor_edges.pending_tensor_policies = Default::default();
        let error_count = self.errors.len();

        let outcome = match f(&mut staged) {
            Ok(val) => {
                if staged.errors.len() == error_count && staged.current_is_open() {
                    Ok(val)
                } else {
                    Err(None)
                }
            }
            Err(err) => Err(Some(err)),
        };
        let val = outcome?;

        let staged_queues = staged.context.tensor_edges.clone();
        let (
            Ok(mut limes),
            Ok(mut sorts),
            Ok(mut policies),
            Ok(mut new_limes),
            Ok(mut new_sorts),
            Ok(mut new_policies),
        ) = (
            queues.pending_limes.lock(),
            queues.pending_sort_directions.lock(),
            queues.pending_tensor_policies.lock(),
            staged_queues.pending_limes.lock(),
            staged_queues.pending_sort_directions.lock(),
            staged_queues.pending_tensor_policies.lock(),
        )
        else {
            return Err(None);
        };
        limes.extend(new_limes.drain(..));
        sorts.extend(new_sorts.drain(..));
        policies.extend(new_policies.drain(..));
        staged.context.tensor_edges = queues.clone();
        *self = staged;
        Ok(val)
    }

    /// Emit host MIR for conservative prefix-pruned factored space extremum folding.
    ///
    /// Validates all preconditions, range proofs, safety, and combined scratch budgets before
    /// emitting any MIR. Stages MIR emission transactionally so any mid-emission failure rolls back
    /// all locals, blocks, temps, errors, and deferred tensor-edge queues cleanly. Precomputes
    /// free-free row extrema once per call, runs optional feasible incumbent seeding, evaluates
    /// conservative prefix bounds, bypasses strictly dominated suffix loops via an explicit CFG
    /// branch, and delegates final boundary materialization to
    /// [`FunctionBuilder::emit_finish_factored_partial`].
    ///
    /// # Errors
    /// Returns [`HostBoundedDecline`] without mutating the builder when static validation or
    /// transactional emission declines.
    #[allow(dead_code)]
    pub(in crate::lower) fn emit_host_bounded_fold(
        &mut self,
        request: HostBoundedFoldRequest<'_>,
    ) -> Result<HostBoundedFoldResult, HostBoundedDecline> {
        if request.guarded_full_ranges.is_some() || request.proof.preflight.is_some() {
            return Err(HostBoundedDecline::PrefixBoundDeclined(
                PrefixBoundDecline::DynamicPreflightNotSupported,
            ));
        }
        let plan = self.validate_host_bounded_request(&request)?;
        self.with_host_bounded_transaction(|staged| staged.emit_host_bounded_fold_staged(&request, &plan))
            .map_err(|maybe_err| {
                maybe_err.unwrap_or(HostBoundedDecline::FoldDeclined(HostFoldDecline::UnsupportedOperator))
            })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_ordinal_range_fold_loop(
        &mut self,
        request: &HostBoundedFoldRequest<'_>,
        fold_req: &HostFactoredFoldRequest<'_>,
        plan: &ValidatedBoundedPlan,
        partial: &HostFactoredPartial,
        const_local: MirLocalId,
        start_ord: MirOperand,
        end_ord: MirOperand,
        exit_block: MirBlockId,
        span: Span,
    ) -> Result<(), HostBoundedDecline> {
        let ord_local = self.declare_prep_local(plan.validated.int_ty, true, span);
        self.assign(MirPlace::local(ord_local), start_ord, plan.validated.int_ty, span);

        let loop_cond = self.fresh_block(span);
        let loop_decode = self.fresh_block(span);
        let loop_increment = self.fresh_block(span);

        self.terminate_current(MirTerminatorKind::Goto(loop_cond), span);
        self.switch_to(loop_cond);
        let live_ord = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(ord_local)),
            end_ord,
            plan.validated.bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: live_ord, then_block: loop_decode, else_block: exit_block },
            span,
        );

        self.switch_to(loop_decode);
        let body_res: Result<(), HostBoundedDecline> = self.with_bindings_snapshot(|builder| {
            let positions = builder.emit_decode_positions(fold_req, &plan.validated, ord_local, span)?;
            builder.emit_loop_membership_guard(fold_req, &plan.validated, &positions, loop_increment, span)?;
            builder.emit_inc_counter(request.counters.scored_members, plan.validated.int_ty, span);
            let score = builder.emit_factored_score(request.tables, const_local, &positions, &plan.validated, span)?;
            let coords: Vec<MirOperand> = positions
                .iter()
                .map(|&p| MirOperand::Place(MirPlace::local(p)))
                .collect();
            builder.emit_update_factored_partial(
                partial,
                score.clone(),
                score,
                &coords,
                MirOperand::Place(MirPlace::local(ord_local)),
                span,
            );
            builder.terminate_open_current(MirTerminatorKind::Goto(loop_increment), span);
            Ok(())
        });
        body_res?;

        self.switch_to(loop_increment);
        let next_ord = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(ord_local)),
            MirOperand::Constant(MirConstant::Int(1)),
            plan.validated.int_ty,
            span,
        );
        self.assign(MirPlace::local(ord_local), next_ord, plan.validated.int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(loop_cond), span);
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn emit_host_bounded_fold_staged(
        &mut self,
        request: &HostBoundedFoldRequest<'_>,
        plan: &ValidatedBoundedPlan,
    ) -> Result<HostBoundedFoldResult, HostBoundedDecline> {
        let span = request.reduction.expr.span;
        let fold_req = HostFactoredFoldRequest {
            reduction: request.reduction,
            candidate: request.candidate,
            descriptor: request.descriptor,
            tables: request.tables,
            ordinal_range: None,
            visit_counter: request.counters.scored_members,
        };

        let identity = match request.reduction.identity {
            Some(value) => {
                let lowered = self
                    .lower_expr_value(value)
                    .ok_or(HostBoundedDecline::FoldDeclined(HostFoldDecline::UnsupportedOperator))?;
                if !self.current_is_open() {
                    return Err(HostBoundedDecline::FoldDeclined(HostFoldDecline::UnsupportedOperator));
                }
                Some(lowered)
            }
            None => None,
        };

        let rank = request.descriptor.rank();
        let partial = self.init_empty_partial(
            plan.validated.op,
            plan.validated.hir_op,
            plan.validated.term_id,
            plan.validated.term_ty,
            plan.validated.accumulator_ty,
            rank,
            span,
        )?;

        if plan.is_empty_domain {
            let operand =
                self.emit_finish_factored_partial(&partial, request.reduction, request.descriptor, identity)?;
            return Ok(HostBoundedFoldResult {
                operand,
                row_extrema_entry_block: None,
                row_extrema_blocks: Vec::new(),
                seed_blocks: Vec::new(),
                prune_branch_block: plan.entry_block,
                prune_skip_block: plan.entry_block,
                suffix_loop_blocks: Vec::new(),
                total_scratch_bytes: plan.total_scratch_bytes,
                row_extrema_bytes: 0,
            });
        }

        // Hoist constant factor read once outside all loops.
        let const_val = self
            .emit_read_constant_factor(request.tables, span)
            .ok_or(HostBoundedDecline::MissingScratchType("host factor constant read"))?;
        let const_local = self.declare_prep_local(plan.validated.acc_ty, false, span);
        self.assign(MirPlace::local(const_local), const_val, plan.validated.acc_ty, span);

        // 1. Precompute row extrema once per invocation before the prefix loop.
        let (row_extrema_local, row_extrema_entry_block, row_extrema_blocks) =
            self.emit_prepare_row_extrema(request.tables, plan, span)?;

        // 2. Initialize feasible incumbent before the prefix loop.
        let seed_blocks = self.emit_seed_incumbent(request, &fold_req, plan, &partial, const_local, span)?;

        // 3. Disjoint prefix loop with conservative bound + strict bypass branch + optional pilot switch.
        let step_local = self.declare_prep_local(plan.validated.int_ty, true, span);
        self.assign(
            MirPlace::local(step_local),
            MirOperand::Constant(MirConstant::Int(0)),
            plan.validated.int_ty,
            span,
        );
        let internal_pruned_local = plan.pilot_k_i64.map(|_| {
            let local = self.declare_prep_local(plan.validated.int_ty, true, span);
            self.assign(
                MirPlace::local(local),
                MirOperand::Constant(MirConstant::Int(0)),
                plan.validated.int_ty,
                span,
            );
            local
        });

        let prefix_after = self.fresh_block(span);
        let prefix_cond = self.fresh_block(span);
        let prefix_body = self.fresh_block(span);
        let prefix_increment = self.fresh_block(span);

        self.terminate_current(MirTerminatorKind::Goto(prefix_cond), span);
        self.switch_to(prefix_cond);
        let live_prefix = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(step_local)),
            MirOperand::Constant(MirConstant::Int(plan.prefix_count_i64)),
            plan.validated.bool_ty,
            span,
        );
        self.terminate_current(
            MirTerminatorKind::Branch { condition: live_prefix, then_block: prefix_body, else_block: prefix_after },
            span,
        );

        self.switch_to(prefix_body);
        let prefix_ord_val = match request.prefix_order {
            HostPrefixOrder::Forward => MirOperand::Place(MirPlace::local(step_local)),
            HostPrefixOrder::Reversed => self.binary_temp(
                MirBinOp::Sub,
                MirOperand::Constant(MirConstant::Int(plan.prefix_count_i64 - 1)),
                MirOperand::Place(MirPlace::local(step_local)),
                plan.validated.int_ty,
                span,
            ),
        };
        let prefix_ord_local = self.declare_prep_local(plan.validated.int_ty, false, span);
        self.assign(MirPlace::local(prefix_ord_local), prefix_ord_val, plan.validated.int_ty, span);

        let mut prefix_positions = Vec::with_capacity(request.split_depth);
        for p in 0..request.split_depth {
            let stride = plan.prefix_strides_i64[p];
            let extent = plan.validated.extents_i64[p];
            let mut coord = MirOperand::Place(MirPlace::local(prefix_ord_local));
            if stride != 1 {
                coord = self.binary_temp(
                    MirBinOp::Div,
                    coord,
                    MirOperand::Constant(MirConstant::Int(stride)),
                    plan.validated.int_ty,
                    span,
                );
            }
            if p != 0 {
                coord = self.binary_temp(
                    MirBinOp::Mod,
                    coord,
                    MirOperand::Constant(MirConstant::Int(extent)),
                    plan.validated.int_ty,
                    span,
                );
            }
            let pos_local = self.declare_prep_local(plan.validated.int_ty, false, span);
            self.assign(MirPlace::local(pos_local), coord, plan.validated.int_ty, span);
            prefix_positions.push(pos_local);
        }

        let bound_local = self.emit_prefix_bound_acc(
            request.tables,
            plan,
            row_extrema_local,
            const_local,
            &prefix_positions,
            request.split_depth,
            rank,
            span,
        )?;

        // Guard score read & strict comparison with `bucket.seen` so absent incumbent never prunes.
        let should_prune_local = self.declare_prep_local(plan.validated.bool_ty, true, span);
        self.assign(
            MirPlace::local(should_prune_local),
            MirOperand::Constant(MirConstant::Bool(false)),
            plan.validated.bool_ty,
            span,
        );
        let cmp_block = self.fresh_block(span);
        let prune_branch_block = self.fresh_block(span);
        let prune_skip_block = self.fresh_block(span);
        let retain_block = self.fresh_block(span);

        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: MirOperand::Temp(partial.bucket.seen),
                then_block: cmp_block,
                else_block: prune_branch_block,
            },
            span,
        );

        self.switch_to(cmp_block);
        let incumbent_acc = self.emit_convert_score(
            MirOperand::Temp(partial.bucket.score),
            plan.validated.term_id,
            plan.validated.acc_id,
            span,
        );
        let strict_cmp_op = match plan.prefix_plan.direction {
            ExtremumDirection::Min => MirBinOp::Gt,
            ExtremumDirection::Max => MirBinOp::Lt,
        };
        let strict_worse = self.binary_temp(
            strict_cmp_op,
            MirOperand::Place(MirPlace::local(bound_local)),
            incumbent_acc,
            plan.validated.bool_ty,
            span,
        );
        self.assign(MirPlace::local(should_prune_local), strict_worse, plan.validated.bool_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(prune_branch_block), span);

        self.switch_to(prune_branch_block);
        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: MirOperand::Place(MirPlace::local(should_prune_local)),
                then_block: prune_skip_block,
                else_block: retain_block,
            },
            span,
        );

        self.switch_to(prune_skip_block);
        self.emit_inc_counter(internal_pruned_local, plan.validated.int_ty, span);
        self.emit_inc_counter(request.counters.prefixes_pruned, plan.validated.int_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(prefix_increment), span);

        self.switch_to(retain_block);
        self.emit_inc_counter(request.counters.prefixes_retained, plan.validated.int_ty, span);
        let suffix_start = self.binary_temp(
            MirBinOp::Mul,
            MirOperand::Place(MirPlace::local(prefix_ord_local)),
            MirOperand::Constant(MirConstant::Int(plan.suffix_size_i64)),
            plan.validated.int_ty,
            span,
        );
        let suffix_end = self.binary_temp(
            MirBinOp::Add,
            suffix_start.clone(),
            MirOperand::Constant(MirConstant::Int(plan.suffix_size_i64)),
            plan.validated.int_ty,
            span,
        );
        let suffix_start_idx = self.blocks.len();
        self.emit_ordinal_range_fold_loop(
            request,
            &fold_req,
            plan,
            &partial,
            const_local,
            suffix_start,
            suffix_end,
            prefix_increment,
            span,
        )?;
        let suffix_loop_blocks = self.collect_blocks_from(suffix_start_idx)?;

        self.switch_to(prefix_increment);
        let next_step = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(step_local)),
            MirOperand::Constant(MirConstant::Int(1)),
            plan.validated.int_ty,
            span,
        );
        self.assign(MirPlace::local(step_local), next_step.clone(), plan.validated.int_ty, span);
        if let (Some(pilot_k_i64), Some(internal_pruned)) = (plan.pilot_k_i64, internal_pruned_local) {
            let in_pilot = self.binary_temp(
                MirBinOp::LtEq,
                next_step.clone(),
                MirOperand::Constant(MirConstant::Int(pilot_k_i64)),
                plan.validated.bool_ty,
                span,
            );
            let pilot_count_block = self.fresh_block(span);
            let pilot_check_block = self.fresh_block(span);
            let dense_switch_block = self.fresh_block(span);

            self.terminate_current(
                MirTerminatorKind::Branch {
                    condition: in_pilot,
                    then_block: pilot_count_block,
                    else_block: prefix_cond,
                },
                span,
            );

            self.switch_to(pilot_count_block);
            self.emit_inc_counter(request.counters.pilot_prefixes_tested, plan.validated.int_ty, span);
            let at_pilot_end = self.binary_temp(
                MirBinOp::Eq,
                next_step,
                MirOperand::Constant(MirConstant::Int(pilot_k_i64)),
                plan.validated.bool_ty,
                span,
            );
            self.terminate_current(
                MirTerminatorKind::Branch {
                    condition: at_pilot_end,
                    then_block: pilot_check_block,
                    else_block: prefix_cond,
                },
                span,
            );

            self.switch_to(pilot_check_block);
            let zero_pruned = self.binary_temp(
                MirBinOp::Eq,
                MirOperand::Place(MirPlace::local(internal_pruned)),
                MirOperand::Constant(MirConstant::Int(0)),
                plan.validated.bool_ty,
                span,
            );
            self.terminate_current(
                MirTerminatorKind::Branch {
                    condition: zero_pruned,
                    then_block: dense_switch_block,
                    else_block: prefix_cond,
                },
                span,
            );

            self.switch_to(dense_switch_block);
            if let Some(switched_local) = request.counters.switched_to_dense {
                self.assign(
                    MirPlace::local(switched_local),
                    MirOperand::Constant(MirConstant::Int(1)),
                    plan.validated.int_ty,
                    span,
                );
            }
            let tail_start_i64 = pilot_k_i64
                .checked_mul(plan.suffix_size_i64)
                .ok_or(HostBoundedDecline::CapacityOverflow)?;
            self.emit_ordinal_range_fold_loop(
                request,
                &fold_req,
                plan,
                &partial,
                const_local,
                MirOperand::Constant(MirConstant::Int(tail_start_i64)),
                MirOperand::Constant(MirConstant::Int(plan.capacity_i64)),
                prefix_after,
                span,
            )?;
        } else {
            self.terminate_current(MirTerminatorKind::Goto(prefix_cond), span);
        }

        self.switch_to(prefix_after);
        let operand = self.emit_finish_factored_partial(&partial, request.reduction, request.descriptor, identity)?;

        Ok(HostBoundedFoldResult {
            operand,
            row_extrema_entry_block,
            row_extrema_blocks,
            seed_blocks,
            prune_branch_block,
            prune_skip_block,
            suffix_loop_blocks,
            total_scratch_bytes: plan.total_scratch_bytes,
            row_extrema_bytes: plan.row_extrema_bytes,
        })
    }

    pub(super) fn emit_host_bounded_branch(
        &mut self,
        request: HostBoundedFoldRequest<'_>,
    ) -> Result<HostBoundedFoldResult, HostBoundedDecline> {
        let span = request.reduction.expr.span;
        let result_ty_id = request
            .reduction
            .expr
            .ty
            .ok_or(HostBoundedDecline::FoldDeclined(HostFoldDecline::MissingResultType))?;
        let result_ty = MirType::semantic(result_ty_id);
        let bounded_plan = self.validate_host_bounded_request(&request)?;

        let dest = self.push_temp(result_ty, span);
        let then_block = self.fresh_block(span);
        let else_block = self.fresh_block(span);
        let join_block = self.fresh_block(span);

        self.terminate_current(
            MirTerminatorKind::Branch {
                condition: MirOperand::Place(MirPlace::local(request.tables.ready_local)),
                then_block,
                else_block,
            },
            span,
        );

        self.switch_to(then_block);
        let bounded_res = self.emit_host_bounded_fold_staged(&request, &bounded_plan)?;
        self.assign(MirPlace::temp(dest), bounded_res.operand.clone(), result_ty, span);
        self.terminate_open_current(MirTerminatorKind::Goto(join_block), span);

        self.switch_to(else_block);
        let direct_operand = self
            .lower_space_reduction(request.reduction)
            .ok_or(HostBoundedDecline::FoldDeclined(HostFoldDecline::UnsupportedOperator))?;
        self.assign(MirPlace::temp(dest), direct_operand, result_ty, span);
        self.terminate_open_current(MirTerminatorKind::Goto(join_block), span);

        self.switch_to(join_block);
        Ok(HostBoundedFoldResult { operand: MirOperand::Temp(dest), ..bounded_res })
    }

    /// Forced internal route harness for host prefix-pruned factored lowering.
    ///
    /// Mirrors [`FunctionBuilder::lower_space_extremum_with_route_mode`]: prepares factor tables,
    /// validates bounded pruning preconditions before emitting bounded MIR, branches on
    /// `tables.ready_local` at runtime, and falls back cleanly to dense factored folding or
    /// ordinary direct reduction whenever bounded pruning or table preparation declines.
    #[allow(dead_code)]
    pub(in crate::lower) fn emit_host_bounded_route(
        &mut self,
        reduction: ReductionExpr<'_>,
        options: HostBoundedRouteOptions<'_>,
    ) -> Option<HostBoundedRouteResult> {
        let fold_opts = HostRouteOptions {
            mode: HostSpaceOptRouteMode::Factored,
            max_scratch_bytes: options.max_scratch_bytes,
            dynamic_row_extent_expr: options.dynamic_row_extent_expr,
            visit_counter: options.counters.scored_members,
            preflight_override: options.preflight_override,
        };

        let Some((candidate, descriptor, plan)) = self.try_prepare_factored_plan(reduction, &fold_opts) else {
            let direct = self.lower_direct_route_result(reduction)?;
            return Some(HostBoundedRouteResult {
                operand: direct.operand.clone(),
                outcome: HostBoundedRouteOutcome::DirectFallback(direct),
            });
        };

        let span = reduction.expr.span;
        let proof = match &plan {
            PreparedFoldPlan::Scalar(_, proof) | PreparedFoldPlan::RowSum(_, proof) => proof,
        };

        if !self.can_emit_stream_fold_static(reduction, &candidate, &descriptor, proof) {
            let direct = self.lower_direct_route_result(reduction)?;
            return Some(HostBoundedRouteResult {
                operand: direct.operand.clone(),
                outcome: HostBoundedRouteOutcome::DirectFallback(direct),
            });
        }

        // Reconstruct safety report only to validate prefix bounds without altering `host_fold`.
        let mut safety_opt = None;
        if let Ok(deps) =
            self.analyze_space_extremum_dependencies(&candidate, reduction, super::deps::DependencyBudget::default())
        {
            let mut facts = super::safety::SafetyInputFacts::default();
            for (&def_id, binding) in &self.bindings {
                if self
                    .storage
                    .locals
                    .iter()
                    .any(|decl| decl.id == binding.local && decl.mutable)
                {
                    facts.mutable_defs.insert(def_id);
                }
            }
            if let Some(guard) = proof.preflight.as_ref() {
                let mut row_vars = Vec::new();
                super::host_fold::collect_inner_sum_row_vars(reduction.body, &mut row_vars);
                for row_var in row_vars {
                    facts.row_var_extents.insert(row_var, guard.row_extent);
                }
            }
            safety_opt = Some(self.analyze_space_extremum_safety(&candidate, reduction, &deps, &facts));
        }

        let make_prep_req = || {
            let source = match &plan {
                PreparedFoldPlan::Scalar(normalized, _) => super::host_prep::HostFactorSource::Scalar(normalized),
                PreparedFoldPlan::RowSum(row_plan, _) => super::host_prep::HostFactorSource::RowSum {
                    plan: row_plan,
                    dynamic_row_extent_expr: options.dynamic_row_extent_expr,
                },
            };
            super::host_prep::HostFactorPrepRequest {
                candidate: &candidate,
                descriptor: &descriptor,
                source,
                proof,
                max_scratch_bytes: options.max_scratch_bytes,
                span,
            }
        };

        if let Some(safety) = &safety_opt {
            let prep_req = make_prep_req();
            let bounded_attempt = self.with_host_bounded_transaction(|staged| {
                let tables = staged
                    .emit_prepare_host_factor_tables(&prep_req)
                    .map_err(|_| ())?;
                let bounded_res = staged
                    .emit_host_bounded_branch(HostBoundedFoldRequest {
                        reduction,
                        candidate: &candidate,
                        descriptor: &descriptor,
                        tables: &tables,
                        proof,
                        safety,
                        guarded_full_ranges: None,
                        split_depth: options.split_depth,
                        max_scratch_bytes: options.max_scratch_bytes,
                        prefix_order: options.prefix_order,
                        seed_mode: options.seed_mode,
                        pilot_prefixes: options.pilot_prefixes,
                        counters: options.counters,
                    })
                    .map_err(|_| ())?;
                Ok::<_, ()>(HostBoundedRouteResult {
                    operand: bounded_res.operand.clone(),
                    outcome: HostBoundedRouteOutcome::Bounded(bounded_res),
                })
            });
            if let Ok(result) = bounded_attempt {
                return Some(result);
            }
        }

        let prep_req = make_prep_req();
        let factored_attempt = self.with_host_bounded_transaction(|staged| {
            let tables = staged
                .emit_prepare_host_factor_tables(&prep_req)
                .map_err(|_| ())?;
            let factored = staged
                .emit_factored_branch(reduction, &candidate, &descriptor, &tables, options.counters.scored_members)
                .ok_or(())?;
            Ok::<_, ()>(HostBoundedRouteResult {
                operand: factored.operand.clone(),
                outcome: HostBoundedRouteOutcome::FactoredFallback(factored),
            })
        });
        if let Ok(result) = factored_attempt {
            return Some(result);
        }

        let direct = self
            .with_host_bounded_transaction(|staged| staged.lower_direct_route_result(reduction).ok_or(()))
            .ok()?;
        Some(HostBoundedRouteResult {
            operand: direct.operand.clone(),
            outcome: HostBoundedRouteOutcome::DirectFallback(direct),
        })
    }
}
