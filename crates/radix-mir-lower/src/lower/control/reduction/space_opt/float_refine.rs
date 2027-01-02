//! Phase 5.4 — Bounded-memory streaming direct-replay refinement for host floating-point
//! whole-space extrema (`Min`, `Max`, `ArgMin`, `ArgMax`).
//!
//! Connects Phase 5.2 [`FloatEnclosurePlan`] and Phase 5.3 [`FixedPointScreenPlan`] to bounded-space
//! host execution while preserving the exact original source winner and observable `binary64` score
//! (signed-zero bits, `NaN` replacement, all-`NaN` first-`NaN` retention, earliest tie-break).

use super::super::{ReductionBucketSetup, ReductionExpr};
use super::candidate::{
    ExtremumDirection, NanOrderingPolicy, SpaceExtremumCandidate, SpaceExtremumOp, TieBreakPolicy, body_has_effects,
};
use super::float_contract::{FloatContractionPolicy, FloatTargetKind, FloatWideningMode, SignedZeroRule};
use super::float_enclosure::{
    AdmittedFloatFamily, EnclosureOutcome, FloatEnclosurePlan, FloatPruneDecision, MAX_DYADIC_SCALE_EXP,
    MAX_SCORE_SCALE_EXP, decide_float_prefix_pruning,
};
use super::float_screen::{FixedPointScreenPlan, MAX_SCREEN_SCALE_EXP, MAX_SOURCE_ERROR_ULPS, ScreenedEvaluation};
use super::host_bounded::HostPrefixOrder;
use super::host_fold::{HostFactoredFoldResult, HostFactoredPartial};
use super::host_prep::{PreparedHostFactorTables, ScratchTypes, resolve_scratch_types};
use super::layout::FactorTableLayout;
use super::range_proof::ProvenIntWidth;
use super::safety::{ReuseLegality, SpaceSafetyReport};
use crate::lower::expr::HirExpressionLoweringVisitor;
use crate::lower::space::SpaceLoweringDescriptor;
use crate::lower::{BreakableContext, FilumCapture, FunctionBuilder, LocalBinding, MirLocalDecl, ReturnTarget};
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{HirBlock, HirExpression, HirExpressionKind, HirReductionOp, HirStatement, HirStatementKind};
use radix_lexer::Span;
use radix_mir::{
    MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlockId, MirCollectionOp, MirConstant,
    MirIntrinsic, MirLocalId, MirOperand, MirPlace, MirTerminatorKind, MirType, MirUnOp, MirValueKind,
};
use radix_types::{
    DecodedSpacePoint, DensePosition, NumericWidth, Primitive, SpaceAxisValue, SpaceDecodeError, SpaceRef, Type,
    TypeId, TypeTable,
};

const EXACT_BINARY64_INT_LIMIT: i128 = 1_i128 << 53;
type D = HostFloatRefineDecline;
type R<T> = Result<T, D>;

/// Screening plan attached to bounded-space floating-point direct-replay refinement.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub enum FloatRefinementMode<'a> {
    Unscreened(&'a FloatEnclosurePlan),
    FixedPointScreened(&'a FixedPointScreenPlan),
}

#[allow(dead_code)]
impl<'a> FloatRefinementMode<'a> {
    #[must_use]
    pub const fn direction(&self) -> ExtremumDirection {
        match self {
            Self::Unscreened(plan) => plan.direction(),
            Self::FixedPointScreened(plan) => plan.direction(),
        }
    }

    #[must_use]
    pub const fn split_depth(&self) -> usize {
        match self {
            Self::Unscreened(plan) => plan.split_depth(),
            Self::FixedPointScreened(plan) => plan.split_depth(),
        }
    }

    #[must_use]
    pub fn layout(&self) -> &'a FactorTableLayout {
        match self {
            Self::Unscreened(plan) => plan.layout(),
            Self::FixedPointScreened(plan) => plan.layout(),
        }
    }
}

/// Optional feasible incumbent seeding strategy executed before prefix screening.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatRefinementSeedMode {
    FirstFeasible { max_probes: u64 },
    InjectedPosition(u64),
    None,
}

/// Strictly separated evaluation, pruning, seed, and fallback counts for Phase 5.4.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FloatRefinementStats {
    pub prefixes_pruned: u64,
    pub prefixes_retained: u64,
    pub screened_points: u64,
    pub directly_replayed_points: u64,
    pub seed_replays: u64,
    pub fell_back_to_direct: bool,
}

/// Exact original winning point and observable `binary64` score from direct replay.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub struct FloatDirectWinner {
    pub score: f64,
    pub dense_position: DensePosition,
    pub axis_indices: Vec<u64>,
    pub coordinates: Vec<SpaceAxisValue>,
}

/// Outcome returned by [`run_host_float_refinement`].
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub struct FloatRefinementOutcome {
    pub winner: Option<FloatDirectWinner>,
    pub stats: FloatRefinementStats,
}

/// Error returned by [`run_host_float_refinement`].
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FloatRefinementError<E> {
    DirectEval(E),
    Decode(SpaceDecodeError),
    InvalidSeedPosition(u64),
}

/// Exact unmodified source float extremum comparator matching `combine_reduction_bucket` +
/// `FirstByDeclarationOrdinal`.
#[allow(dead_code)]
#[must_use]
pub fn direct_float_candidate_beats(
    direction: ExtremumDirection,
    current: Option<(f64, DensePosition)>,
    cand_score: f64,
    cand_pos: DensePosition,
) -> bool {
    let Some((cur_score, cur_pos)) = current else {
        return true;
    };
    if cur_score.is_nan() != cand_score.is_nan() {
        return cur_score.is_nan();
    }
    if cur_score.is_nan() {
        return cand_pos < cur_pos;
    }
    let better = if direction == ExtremumDirection::Min {
        cand_score < cur_score
    } else {
        cand_score > cur_score
    };
    better || (cand_score == cur_score && cand_pos < cur_pos)
}

fn offer_direct_winner(
    dir: ExtremumDirection,
    winner: &mut Option<FloatDirectWinner>,
    score: f64,
    pt: DecodedSpacePoint,
) {
    let cur = winner.as_ref().map(|w| (w.score, w.dense_position));
    if direct_float_candidate_beats(dir, cur, score, pt.dense_position) {
        *winner = Some(FloatDirectWinner {
            score,
            dense_position: pt.dense_position,
            axis_indices: pt.axis_indices,
            coordinates: pt.coordinates,
        });
    }
}

fn run_clean_direct_sweep<E, F>(
    desc: &SpaceLoweringDescriptor,
    dir: ExtremumDirection,
    cap: u128,
    seed_replays: u64,
    eval: &mut F,
) -> Result<FloatRefinementOutcome, FloatRefinementError<E>>
where
    F: FnMut(&DecodedSpacePoint) -> Result<f64, E>,
{
    let (mut winner, mut replayed) = (None, 0_u64);
    for ord in 0..cap {
        let pt = desc
            .decode_dense_position(DensePosition(ord))
            .map_err(FloatRefinementError::Decode)?;
        if !pt.is_member {
            continue;
        }
        replayed += 1;
        let score = eval(&pt).map_err(FloatRefinementError::DirectEval)?;
        offer_direct_winner(dir, &mut winner, score, pt);
    }
    Ok(FloatRefinementOutcome {
        winner,
        stats: FloatRefinementStats {
            directly_replayed_points: replayed,
            seed_replays,
            fell_back_to_direct: true,
            ..Default::default()
        },
    })
}

/// Pure `O(1)`-extra-memory streaming host direct-replay refinement driver.
///
/// # Errors
/// Returns [`FloatRefinementError`] on `direct_eval` error, space decode failure, or invalid /
/// non-member [`FloatRefinementSeedMode::InjectedPosition`].
#[allow(dead_code)]
pub fn run_host_float_refinement<E, F>(
    desc: &SpaceLoweringDescriptor,
    dir: ExtremumDirection,
    mode: FloatRefinementMode<'_>,
    prefix_order: HostPrefixOrder,
    seed_mode: FloatRefinementSeedMode,
    mut direct_eval: F,
) -> Result<FloatRefinementOutcome, FloatRefinementError<E>>
where
    F: FnMut(&DecodedSpacePoint) -> Result<f64, E>,
{
    if desc.is_empty() || desc.is_constantly_false {
        return Ok(FloatRefinementOutcome { winner: None, stats: FloatRefinementStats::default() });
    }
    if let FloatRefinementSeedMode::InjectedPosition(pos) = seed_mode
        && !desc
            .decode_dense_position(DensePosition(u128::from(pos)))
            .is_ok_and(|pt| pt.is_member)
    {
        return Err(FloatRefinementError::InvalidSeedPosition(pos));
    }
    let (cap, extents, sd) = (desc.capacity(), desc.extents(), mode.split_depth());
    let (Ok(cap_u64), true) = (
        u64::try_from(cap),
        mode.layout().extents == extents && mode.direction() == dir && sd <= desc.rank(),
    ) else {
        return run_clean_direct_sweep(desc, dir, cap, 0, &mut direct_eval);
    };
    let prod = |s: &[u64]| s.iter().try_fold(1_u64, |a, &e| a.checked_mul(e));
    let (Some(prefix_count), Some(suffix_size)) = (prod(&extents[..sd]), prod(&extents[sd..])) else {
        return run_clean_direct_sweep(desc, dir, cap, 0, &mut direct_eval);
    };
    let (mut stats, mut incumbent) = (FloatRefinementStats::default(), None);
    let seed_range = match seed_mode {
        FloatRefinementSeedMode::None => 0..0,
        FloatRefinementSeedMode::FirstFeasible { max_probes } => 0..cap_u64.min(max_probes),
        FloatRefinementSeedMode::InjectedPosition(pos) => pos..(pos + 1),
    };
    let decode = |o: u64| {
        desc.decode_dense_position(DensePosition(u128::from(o)))
            .map_err(FloatRefinementError::Decode)
    };
    for ord in seed_range {
        let pt = decode(ord)?;
        if pt.is_member {
            stats.seed_replays += 1;
            let score = direct_eval(&pt).map_err(FloatRefinementError::DirectEval)?;
            if !score.is_finite() {
                return run_clean_direct_sweep(desc, dir, cap, stats.seed_replays, &mut direct_eval);
            }
            offer_direct_winner(dir, &mut incumbent, score, pt);
            break;
        }
    }

    let mut prefix_indices = vec![0_u64; sd];
    for step in 0..prefix_count {
        let p_ord = if prefix_order == HostPrefixOrder::Forward {
            step
        } else {
            prefix_count - 1 - step
        };
        let mut rem = p_ord;
        for p in (0..sd).rev() {
            prefix_indices[p] = rem % extents[p];
            rem /= extents[p];
        }
        let inc = incumbent.as_ref().map(|w| w.score);
        let dec = match mode {
            FloatRefinementMode::Unscreened(p) => {
                decide_float_prefix_pruning(&p.enclose_prefix(&prefix_indices), inc, dir)
            }
            FloatRefinementMode::FixedPointScreened(p) => {
                p.decide_screened_prefix_pruning(&p.screen_prefix(&prefix_indices), inc)
            }
        };
        match dec {
            FloatPruneDecision::EmptySuffix => continue,
            FloatPruneDecision::UnknownKeep => {
                return run_clean_direct_sweep(desc, dir, cap, stats.seed_replays, &mut direct_eval);
            }
            FloatPruneDecision::EliminateStrict => {
                stats.prefixes_pruned += 1;
                continue;
            }
            FloatPruneDecision::Keep | FloatPruneDecision::Unseeded => stats.prefixes_retained += 1,
        }
        let start = p_ord * suffix_size;
        for ord in start..(start + suffix_size) {
            let pt = decode(ord)?;
            if !pt.is_member {
                continue;
            }
            let iv = match mode {
                FloatRefinementMode::Unscreened(p) => match p.enclose_point(&pt.axis_indices) {
                    EnclosureOutcome::Enclosed(iv) => iv,
                    _ => return run_clean_direct_sweep(desc, dir, cap, stats.seed_replays, &mut direct_eval),
                },
                FloatRefinementMode::FixedPointScreened(p) => match p.screen_point(&pt.axis_indices) {
                    ScreenedEvaluation::Bounded { interval, .. } => interval,
                    ScreenedEvaluation::Unknown(_) => {
                        return run_clean_direct_sweep(desc, dir, cap, stats.seed_replays, &mut direct_eval);
                    }
                },
            };
            stats.screened_points += 1;
            let worse = incumbent.as_ref().is_some_and(|w| {
                w.score.is_finite()
                    && if dir == ExtremumDirection::Min {
                        iv.lo > w.score
                    } else {
                        iv.hi < w.score
                    }
            });
            if worse {
                continue;
            }
            stats.directly_replayed_points += 1;
            let score = direct_eval(&pt).map_err(FloatRefinementError::DirectEval)?;
            if !score.is_finite() {
                return run_clean_direct_sweep(desc, dir, cap, stats.seed_replays, &mut direct_eval);
            }
            offer_direct_winner(dir, &mut incumbent, score, pt);
        }
    }
    Ok(FloatRefinementOutcome { winner: incumbent, stats })
}

// ============================================================================
// Host MIR Emission for Float Refinement Calling Original Objective Body
// ============================================================================

/// Optional `i64` diagnostic counters incremented inside emitted host float-refinement MIR.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FloatRefinementMirCounters {
    pub prefixes_pruned: Option<MirLocalId>,
    pub prefixes_retained: Option<MirLocalId>,
    pub screened_points: Option<MirLocalId>,
    pub directly_replayed_points: Option<MirLocalId>,
    pub seed_replays: Option<MirLocalId>,
}

/// Request describing a host bounded-memory floating-point refined reduction fold.
#[allow(dead_code)]
pub(in crate::lower) struct HostFloatRefinedFoldRequest<'a> {
    pub reduction: ReductionExpr<'a>,
    pub candidate: &'a SpaceExtremumCandidate,
    pub descriptor: &'a SpaceLoweringDescriptor,
    pub safety: &'a SpaceSafetyReport,
    pub mode: FloatRefinementMode<'a>,
    pub prefix_order: HostPrefixOrder,
    pub seed_mode: FloatRefinementSeedMode,
    pub counters: FloatRefinementMirCounters,
}

/// Request for the internal float-refinement route harness (refinement or direct fallback).
#[allow(dead_code)]
pub(in crate::lower) struct HostFloatRefinedRouteRequest<'a> {
    pub reduction: ReductionExpr<'a>,
    pub candidate: &'a SpaceExtremumCandidate,
    pub descriptor: &'a SpaceLoweringDescriptor,
    pub safety: &'a SpaceSafetyReport,
    pub mode: Option<FloatRefinementMode<'a>>,
    pub prefix_order: HostPrefixOrder,
    pub seed_mode: FloatRefinementSeedMode,
    pub counters: FloatRefinementMirCounters,
}

/// Structured decline returned before mutating the builder when refined host emission declines.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostFloatRefineDecline {
    UnsupportedOperator,
    InvalidSplitDepth { split_depth: usize, rank: usize },
    DirectionMismatch,
    LayoutMismatch,
    UnsupportedContract,
    MissingType(&'static str),
    MissingTermType,
    MissingResultType,
    CapacityOverflow,
    InvalidSeedPosition(u64),
    NarrowOrWideCarrierUnsupported,
    BodyLoweringFailed,
}

/// Emitted MIR result operand and CFG inspection handles for host float-refinement lowering.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct HostFloatRefineResult {
    pub operand: MirOperand,
    pub seed_blocks: Vec<MirBlockId>,
    pub prune_branch_block: MirBlockId,
    pub prune_skip_block: MirBlockId,
    pub replay_blocks: Vec<MirBlockId>,
    pub suffix_loop_blocks: Vec<MirBlockId>,
}

/// Outcome chosen by [`FunctionBuilder::emit_host_float_refined_route`].
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum HostFloatRefinedRouteOutcome {
    Refined(HostFloatRefineResult),
    DirectFallback(HostFactoredFoldResult),
}

/// Result returned by [`FunctionBuilder::emit_host_float_refined_route`].
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct HostFloatRefinedRouteResult {
    pub operand: MirOperand,
    pub outcome: HostFloatRefinedRouteOutcome,
}

struct Plan<'a> {
    op: SpaceExtremumOp,
    term_id: TypeId,
    term_ty: MirType,
    point_ty: MirType,
    int_ty: MirType,
    bool_ty: MirType,
    scratch: ScratchTypes,
    ext: Vec<i64>,
    strd: Vec<i64>,
    p_strd: Vec<i64>,
    cap_u64: u64,
    p_cnt: i64,
    s_size: i64,
    offs: Vec<((usize, usize), i64)>,
    r_cells: i64,
    layout: &'a FactorTableLayout,
    cells: &'a [i128],
    sd: usize,
    scale: u16,
    m_max: i64,
    pt_cfg: (u64, bool),
    pf_cfg: (u64, bool),
    empty: bool,
}

fn op_local(id: MirLocalId) -> MirOperand {
    MirOperand::Place(MirPlace::local(id))
}
const fn op_temp(id: radix_mir::MirTempId) -> MirOperand {
    MirOperand::Temp(id)
}
const fn op_int(v: i64) -> MirOperand {
    MirOperand::Constant(MirConstant::Int(v))
}
const fn op_bool(v: bool) -> MirOperand {
    MirOperand::Constant(MirConstant::Bool(v))
}
const fn op_f64(v: f64) -> MirOperand {
    MirOperand::Constant(MirConstant::Float(v))
}
fn cap_i64<T: TryInto<i64>>(v: T) -> R<i64> {
    v.try_into().map_err(|_| D::CapacityOverflow)
}

fn peel_ty(types: &TypeTable, mut ty: TypeId) -> TypeId {
    while let Type::Alias(_, inner) = types.get(types.peel_access_marker(ty).1) {
        ty = *inner;
    }
    types.peel_access_marker(ty).1
}

fn slice_prod(s: &[u64]) -> R<i64> {
    s.iter()
        .try_fold(1_u64, |a, &e| a.checked_mul(e))
        .ok_or(D::CapacityOverflow)
        .and_then(cap_i64)
}

fn extract_float_term_type(body: &HirBlock) -> Option<TypeId> {
    struct TermType(Option<TypeId>);
    impl HirVisitor for TermType {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if let HirStatementKind::Return(Some(v)) = &stmt.kind {
                self.0 = v.ty;
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, e: &HirExpression) {
            if !matches!(
                e.kind,
                HirExpressionKind::Closure(..)
                    | HirExpressionKind::Reduction { .. }
                    | HirExpressionKind::CarriedReduction { .. }
                    | HirExpressionKind::CarriedReduce { .. }
                    | HirExpressionKind::Scan { .. }
                    | HirExpressionKind::Sort { .. }
            ) {
                walk_expr(self, e);
            }
        }
    }
    let mut f = TermType(None);
    f.visit_block(body);
    f.0.or_else(|| body.expr.as_ref().and_then(|t| t.ty))
}

struct TableCtx {
    tables: PreparedHostFactorTables,
    const_loc: MirLocalId,
    row_ext: Option<MirLocalId>,
}

struct RefineEmit<'a, 'b> {
    b: &'a mut FunctionBuilder<'b>,
    p: &'a Plan<'a>,
    span: Span,
}

impl<'a, 'b> RefineEmit<'a, 'b> {
    fn bb(&mut self) -> MirBlockId {
        self.b.fresh_block(self.span)
    }
    fn sw(&mut self, bb: MirBlockId) {
        self.b.switch_to(bb);
    }
    fn add(&mut self, l: MirOperand, r: MirOperand) -> MirOperand {
        self.b
            .binary_temp(MirBinOp::Add, l, r, self.p.int_ty, self.span)
    }
    fn iop(&mut self, op: MirBinOp, l: MirOperand, r: MirOperand) -> MirOperand {
        self.b.binary_temp(op, l, r, self.p.int_ty, self.span)
    }
    fn fop(&mut self, op: MirBinOp, l: MirOperand, r: MirOperand) -> MirOperand {
        self.b.binary_temp(op, l, r, self.p.term_ty, self.span)
    }
    fn cmp(&mut self, op: MirBinOp, l: MirOperand, r: MirOperand) -> MirOperand {
        self.b.binary_temp(op, l, r, self.p.bool_ty, self.span)
    }
    fn br(&mut self, condition: MirOperand, then_block: MirBlockId, else_block: MirBlockId) {
        self.b
            .terminate_current(MirTerminatorKind::Branch { condition, then_block, else_block }, self.span);
    }
    fn goto(&mut self, bb: MirBlockId) {
        self.b
            .terminate_current(MirTerminatorKind::Goto(bb), self.span);
    }
    fn set(&mut self, loc: MirLocalId, v: MirOperand, ty: MirType) {
        self.b.assign(MirPlace::local(loc), v, ty, self.span);
    }
    fn decl(&mut self, ty: MirType, mutable: bool, init: MirOperand) -> MirLocalId {
        let loc = self.b.declare_prep_local(ty, mutable, self.span);
        self.set(loc, init, ty);
        loc
    }
    fn inc(&mut self, c: Option<MirLocalId>) {
        if let Some(loc) = c {
            let next = self.add(op_local(loc), op_int(1));
            self.set(loc, next, self.p.int_ty);
        }
    }
    fn step_loop(&mut self, cursor: MirLocalId, head: MirBlockId) {
        self.inc(Some(cursor));
        self.goto(head);
    }
    fn rd_u(&mut self, t: &PreparedHostFactorTables, ax: usize, i: MirOperand) -> R<MirOperand> {
        self.b
            .emit_read_unary_factor(t, ax, i, self.span)
            .ok_or(D::MissingType("host factor unary read"))
    }
    fn rd_p(
        &mut self,
        t: &PreparedHostFactorTables,
        lr: (usize, usize),
        xl: MirOperand,
        xr: MirOperand,
    ) -> R<MirOperand> {
        self.b
            .emit_read_pair_factor(t, lr.0, lr.1, xl, xr, self.span)
            .ok_or(D::MissingType("host factor pair read"))
    }
    fn idx1(&mut self, i: MirOperand) -> R<MirOperand> {
        self.b
            .scan_index_list(vec![i], self.span)
            .ok_or(D::MissingType("host factor index array"))
    }
    fn t_alloc(&mut self, len: i64) -> R<MirLocalId> {
        let seed = self.b.construct_temp(
            MirAggregateKind::Tensor,
            MirAggregateFields::Ordered(Vec::new()),
            self.p.scratch.buffer_ty,
            self.span,
        );
        let shape = self.idx1(op_int(len))?;
        let t = self.b.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
            vec![seed, op_int(0), shape],
            self.p.scratch.buffer_ty,
            self.span,
        );
        Ok(self.decl(self.p.scratch.buffer_ty, false, t))
    }
    fn t_rw(&mut self, buf: MirLocalId, idx: MirOperand, val: Option<MirOperand>) -> R<MirOperand> {
        let i = self.idx1(idx)?;
        let (op, args, ty) = match val {
            Some(v) => (MirCollectionOp::TensorSet, vec![op_local(buf), i, v], self.p.scratch.void_ty),
            None => (MirCollectionOp::TensorGet, vec![op_local(buf), i], self.p.int_ty),
        };
        Ok(self
            .b
            .runtime_call_value(MirIntrinsic::Collection(op), args, ty, self.span))
    }
    fn blocks_from(&self, start: usize) -> R<Vec<MirBlockId>> {
        (start..self.b.blocks.len())
            .map(|i| u32::try_from(i).map(MirBlockId))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| D::CapacityOverflow)
    }
    fn for_range(&mut self, start: i64, limit: i64, body: impl FnOnce(&mut Self, MirOperand) -> R<()>) -> R<()> {
        let cur = self.decl(self.p.int_ty, true, op_int(start));
        let (head, step, done) = (self.bb(), self.bb(), self.bb());
        self.goto(head);
        self.sw(head);
        let cond = self.cmp(MirBinOp::Lt, op_local(cur), op_int(limit));
        self.br(cond, step, done);
        self.sw(step);
        body(self, op_local(cur))?;
        if self.b.current_is_open() {
            self.step_loop(cur, head);
        }
        self.sw(done);
        Ok(())
    }
    fn update_int_ext(&mut self, best: MirLocalId, cand: MirOperand) {
        let cmp = if self.p.op.direction() == ExtremumDirection::Min {
            MirBinOp::Lt
        } else {
            MirBinOp::Gt
        };
        let better = self.cmp(cmp, cand.clone(), op_local(best));
        let (take, join) = (self.bb(), self.bb());
        self.br(better, take, join);
        self.sw(take);
        self.set(best, cand, self.p.int_ty);
        self.goto(join);
        self.sw(join);
    }
    fn decode_coords(
        &mut self,
        ord: MirLocalId,
        strides: &[i64],
        extents: &[i64],
        names: Option<&[(radix_hir::DefId, radix_lexer::Symbol)]>,
    ) -> Vec<MirLocalId> {
        let mut positions = Vec::with_capacity(strides.len());
        for (i, (&stride, &extent)) in strides.iter().zip(extents).enumerate() {
            let mut c = op_local(ord);
            if stride != 1 {
                c = self.iop(MirBinOp::Div, c, op_int(stride));
            }
            if i != 0 {
                c = self.iop(MirBinOp::Mod, c, op_int(extent));
            }
            let loc = self.b.next_local_id();
            self.b.storage.locals.push(MirLocalDecl {
                id: loc,
                name: names.and_then(|n| n.get(i).map(|(_, s)| *s)),
                ty: self.p.int_ty,
                mutable: false,
                span: self.span,
            });
            self.set(loc, c, self.p.int_ty);
            if let Some((id, _)) = names.and_then(|n| n.get(i)) {
                self.b
                    .bindings
                    .insert(*id, LocalBinding { local: loc, ty: self.p.int_ty });
            }
            positions.push(loc);
        }
        positions
    }
    fn prepare_table_ctx(&mut self) -> R<TableCtx> {
        let prep_entry = self
            .b
            .storage
            .frontier
            .current()
            .ok_or(D::UnsupportedOperator)?;
        let buf = self.t_alloc(cap_i64(self.p.layout.logical_cell_count)?)?;
        for (idx, &val) in self.p.cells.iter().enumerate() {
            if val != 0 {
                let v = i64::try_from(val).map_err(|_| D::NarrowOrWideCarrierUnsupported)?;
                self.t_rw(buf, op_int(cap_i64(idx)?), Some(op_int(v)))?;
            }
        }
        let c_idx = usize::try_from(self.p.layout.constant.offset_cells).map_err(|_| D::LayoutMismatch)?;
        let &c_raw = self.p.cells.get(c_idx).ok_or(D::LayoutMismatch)?;
        let c_val = i64::try_from(c_raw).map_err(|_| D::NarrowOrWideCarrierUnsupported)?;
        let ready = self.decl(self.p.bool_ty, false, op_bool(true));
        let prep_exit = self.b.storage.frontier.current().unwrap_or(prep_entry);
        let tables = PreparedHostFactorTables {
            layout: self.p.layout.clone(),
            cell_width: ProvenIntWidth::I64,
            accumulator_width: ProvenIntWidth::I64,
            buffer_local: buf,
            buffer_ty: self.p.scratch.buffer_ty,
            ready_local: ready,
            prep_entry_block: prep_entry,
            prep_exit_block: prep_exit,
        };
        let const_loc = self.decl(self.p.int_ty, false, op_int(c_val));
        let row_ext = if self.p.offs.is_empty() {
            None
        } else {
            let rbuf = self.t_alloc(self.p.r_cells)?;
            for &((l, r), off) in &self.p.offs {
                let (ei, ej) = (self.p.ext[l], self.p.ext[r]);
                self.for_range(0, ei, |e, x| {
                    let first = e.rd_p(&tables, (l, r), x.clone(), op_int(0))?;
                    let best = e.decl(e.p.int_ty, true, first);
                    if ej > 1 {
                        e.for_range(1, ej, |e, y| {
                            let cand = e.rd_p(&tables, (l, r), x.clone(), y)?;
                            e.update_int_ext(best, cand);
                            Ok(())
                        })?;
                    }
                    let cell = if off == 0 { x } else { e.add(op_int(off), x) };
                    e.t_rw(rbuf, cell, Some(op_local(best)))?;
                    Ok(())
                })?;
            }
            Some(rbuf)
        };
        Ok(TableCtx { tables, const_loc, row_ext })
    }
    fn sum_point_canonical(&mut self, t: &TableCtx, pos: &[MirLocalId]) -> R<MirOperand> {
        let mut acc = op_local(t.const_loc);
        for &ax in t.tables.layout.unary.keys() {
            let u = self.rd_u(&t.tables, ax, op_local(pos[ax]))?;
            acc = self.add(acc, u);
        }
        for &(l, r) in t.tables.layout.pairs.keys() {
            let pv = self.rd_p(&t.tables, (l, r), op_local(pos[l]), op_local(pos[r]))?;
            acc = self.add(acc, pv);
        }
        Ok(acc)
    }
    fn sum_fixed(&mut self, t: &TableCtx, pos: &[MirLocalId], limit: usize) -> R<MirOperand> {
        let mut acc = op_local(t.const_loc);
        for p in 0..limit {
            if t.tables.layout.unary.contains_key(&p) {
                let u = self.rd_u(&t.tables, p, op_local(pos[p]))?;
                acc = self.add(acc, u);
            }
            for q in (p + 1)..limit {
                if t.tables.layout.pairs.contains_key(&(p, q)) {
                    let pv = self.rd_p(&t.tables, (p, q), op_local(pos[p]), op_local(pos[q]))?;
                    acc = self.add(acc, pv);
                }
            }
        }
        Ok(acc)
    }
    fn axis_contrib(&mut self, t: &TableCtx, p_pos: &[MirLocalId], ax: usize, x: MirOperand) -> R<MirOperand> {
        let mut c = if t.tables.layout.unary.contains_key(&ax) {
            self.rd_u(&t.tables, ax, x.clone())?
        } else {
            op_int(0)
        };
        for (p, &pp) in p_pos.iter().enumerate().take(self.p.sd) {
            if t.tables.layout.pairs.contains_key(&(p, ax)) {
                let pv = self.rd_p(&t.tables, (p, ax), op_local(pp), x.clone())?;
                c = self.add(c, pv);
            }
        }
        if let Some(buf) = t.row_ext {
            for &(pair, off) in &self.p.offs {
                if pair.0 == ax {
                    let cell = if off == 0 {
                        x.clone()
                    } else {
                        self.add(op_int(off), x.clone())
                    };
                    let row = self.t_rw(buf, cell, None)?;
                    c = self.add(c, row);
                }
            }
        }
        Ok(c)
    }
    fn prefix_bound_q(&mut self, t: &TableCtx, prefix_pos: &[MirLocalId]) -> R<MirLocalId> {
        let (sd, rank) = (self.p.sd, self.p.ext.len());
        let fixed = self.sum_fixed(t, prefix_pos, sd)?;
        let bound = self.decl(self.p.int_ty, true, fixed);
        for i in sd..rank {
            let has = t.tables.layout.unary.contains_key(&i)
                || (0..sd).any(|p| t.tables.layout.pairs.contains_key(&(p, i)))
                || ((i + 1)..rank).any(|j| t.tables.layout.pairs.contains_key(&(i, j)));
            if !has {
                continue;
            }
            let first = self.axis_contrib(t, prefix_pos, i, op_int(0))?;
            let best = self.decl(self.p.int_ty, true, first);
            if self.p.ext[i] > 1 {
                self.for_range(1, self.p.ext[i], |e, x| {
                    let c = e.axis_contrib(t, prefix_pos, i, x)?;
                    e.update_int_ext(best, c);
                    Ok(())
                })?;
            }
            let next = self.add(op_local(bound), op_local(best));
            self.set(bound, next, self.p.int_ty);
        }
        if self.p.m_max != 0 {
            let s = self.add(op_local(bound), op_int(self.p.m_max));
            self.set(bound, s, self.p.int_ty);
        }
        Ok(bound)
    }
    fn strict_prune_q(&mut self, partial: &HostFactoredPartial, bound_q: MirOperand, is_pt: bool) -> MirLocalId {
        let (ulps, conv_widen) = if is_pt { self.p.pt_cfg } else { self.p.pf_cfg };
        let is_upper = self.p.op.direction() == ExtremumDirection::Max;
        let valid = if ulps > 0 {
            self.cmp(MirBinOp::NotEq, bound_q.clone(), op_int(0))
        } else {
            op_bool(true)
        };
        let base = self
            .b
            .emit_convert_score(bound_q, self.p.scratch.int_id, self.p.term_id, self.span);
        let scaled = if self.p.scale == 0 {
            base
        } else {
            self.fop(MirBinOp::Mul, base, op_f64(2.0_f64.powi(-i32::from(self.p.scale))))
        };
        let eff_ulps = ulps.saturating_add(u64::from(conv_widen));
        let bound = if eff_ulps == 0 {
            scaled
        } else {
            let eps = ((eff_ulps.saturating_add(2)) as f64) * 2.0_f64.powi(-52);
            let s_loc = self.decl(self.p.term_ty, false, scaled);
            let abs_loc = self.decl(self.p.term_ty, true, op_local(s_loc));
            let (neg_bb, join_bb) = (self.bb(), self.bb());
            let is_neg = self.cmp(MirBinOp::Lt, op_local(s_loc), op_f64(0.0));
            self.br(is_neg, neg_bb, join_bb);
            self.sw(neg_bb);
            let neg = self.b.assign_temp(
                MirValueKind::Unary { op: MirUnOp::Neg, operand: op_local(s_loc) },
                self.p.term_ty,
                self.span,
            );
            self.set(abs_loc, neg, self.p.term_ty);
            self.goto(join_bb);
            self.sw(join_bb);
            let delta = self.fop(MirBinOp::Mul, op_local(abs_loc), op_f64(eps));
            self.fop(if is_upper { MirBinOp::Add } else { MirBinOp::Sub }, op_local(s_loc), delta)
        };
        let prune = self.decl(self.p.bool_ty, true, op_bool(false));
        let (fin_bb, cmp_bb, done_bb) = (self.bb(), self.bb(), self.bb());
        let seen_ok = self.cmp(MirBinOp::And, op_temp(partial.bucket.seen), valid);
        self.br(seen_ok, fin_bb, done_bb);
        self.sw(fin_bb);
        let diff = self.fop(MirBinOp::Sub, op_temp(partial.bucket.score), op_temp(partial.bucket.score));
        let is_fin = self.cmp(MirBinOp::Eq, diff, op_f64(0.0));
        self.br(is_fin, cmp_bb, done_bb);
        self.sw(cmp_bb);
        let cmp = if is_upper { MirBinOp::Lt } else { MirBinOp::Gt };
        let worse = self.cmp(cmp, bound, op_temp(partial.bucket.score));
        self.set(prune, worse, self.p.bool_ty);
        self.goto(done_bb);
        self.sw(done_bb);
        prune
    }
    fn update_float_partial(
        &mut self,
        dst: &HostFactoredPartial,
        score: MirOperand,
        coords: &[MirLocalId],
        ord: MirOperand,
    ) {
        let cur = op_temp(dst.bucket.score);
        let cmp = if dst.op.direction() == ExtremumDirection::Max {
            MirBinOp::Gt
        } else {
            MirBinOp::Lt
        };
        let (absent, better) = (
            self.cmp(MirBinOp::Eq, op_temp(dst.bucket.seen), op_bool(false)),
            self.cmp(cmp, score.clone(), cur.clone()),
        );
        let (s_nan, c_nan, c_num) = (
            self.cmp(MirBinOp::NotEq, cur.clone(), cur.clone()),
            self.cmp(MirBinOp::NotEq, score.clone(), score.clone()),
            self.cmp(MirBinOp::Eq, score.clone(), score.clone()),
        );
        let (b, bt, sp) = (&mut *self.b, self.p.bool_ty, self.span);
        let bin = |b: &mut FunctionBuilder<'_>, op, l, r| b.binary_temp(op, l, r, bt, sp);
        let rep = bin(b, MirBinOp::And, s_nan.clone(), c_num);
        let bet_nan = bin(b, MirBinOp::Or, better, rep);
        let eq_sc = bin(b, MirBinOp::Eq, score.clone(), cur);
        let both_nan = bin(b, MirBinOp::And, s_nan, c_nan);
        let tie_m = bin(b, MirBinOp::Or, eq_sc, both_nan);
        let earlier = bin(b, MirBinOp::Lt, ord.clone(), op_local(dst.winner_ordinal));
        let tie_w = bin(b, MirBinOp::And, tie_m, earlier);
        let bet_or_tie = bin(b, MirBinOp::Or, bet_nan, tie_w);
        let take = bin(b, MirBinOp::Or, absent, bet_or_tie);
        let (sel, join) = (self.bb(), self.bb());
        self.br(take, sel, join);
        self.sw(sel);
        let (b, sp) = (&mut *self.b, self.span);
        b.assign(MirPlace::temp(dst.bucket.score), score.clone(), dst.term_ty, sp);
        b.assign(MirPlace::temp(dst.bucket.accumulator), score, dst.accumulator_ty, sp);
        for (&w, &p) in dst.bucket.coordinates.iter().zip(coords) {
            b.assign(MirPlace::temp(w), op_local(p), self.p.int_ty, sp);
        }
        b.assign(MirPlace::temp(dst.bucket.seen), op_bool(true), self.p.bool_ty, sp);
        self.set(dst.winner_ordinal, ord, self.p.int_ty);
        self.goto(join);
        self.sw(join);
    }
    fn decode_axes(&mut self, req: &HostFloatRefinedFoldRequest<'_>, pos: &[MirLocalId]) -> R<Vec<MirPlace>> {
        let mut axes = Vec::with_capacity(req.descriptor.rank());
        let mut locs = Vec::with_capacity(req.descriptor.rank());
        for (i, axis) in req.descriptor.spec.axes.iter().enumerate() {
            let v = self
                .b
                .lower_space_axis_nested_at(axis, op_local(pos[i]), self.p.ext[i], self.span)
                .ok_or(D::BodyLoweringFailed)?;
            let loc = self.decl(MirType::semantic(axis.ty), false, v);
            axes.push(MirPlace::local(loc));
            locs.push(loc);
        }
        let labels: Vec<_> = self
            .b
            .context
            .body_tables
            .reduction_labeled_coordinates
            .iter()
            .filter(|w| w.expr == req.reduction.expr.id && w.stmt_id.is_none())
            .map(|w| (w.label_local, w.label))
            .collect();
        for (local, label) in labels {
            let idx = req
                .descriptor
                .spec
                .axes
                .iter()
                .position(|a| a.name == label)
                .ok_or(D::UnsupportedOperator)?;
            self.b.bindings.insert(
                local,
                LocalBinding { local: locs[idx], ty: MirType::semantic(req.descriptor.spec.axes[idx].ty) },
            );
        }
        Ok(axes)
    }
    fn membership_guard(
        &mut self,
        req: &HostFloatRefinedFoldRequest<'_>,
        pos: &[MirLocalId],
        reject: MirBlockId,
    ) -> R<Option<Vec<MirPlace>>> {
        if !req.descriptor.requires_membership_guard() {
            return Ok(None);
        }
        let axes = self.decode_axes(req, pos)?;
        let member = self
            .b
            .lower_space_predicate_bool(&req.descriptor.spec.predicate, &req.descriptor.spec, &axes, self.span)
            .ok_or(D::BodyLoweringFailed)?;
        let admitted = self.bb();
        self.br(member, admitted, reject);
        self.sw(admitted);
        Ok(Some(axes))
    }
    fn replay_body(
        &mut self,
        req: &HostFloatRefinedFoldRequest<'_>,
        partial: &HostFactoredPartial,
        pos: &[MirLocalId],
        pre_axes: Option<&[MirPlace]>,
        ord: MirOperand,
    ) -> R<()> {
        let (Some(body), Some(binding)) = (req.reduction.body, req.reduction.binding) else {
            return Err(D::UnsupportedOperator);
        };
        let axes = match pre_axes {
            Some(a) => a.to_vec(),
            None => self.decode_axes(req, pos)?,
        };
        let fields = axes
            .into_iter()
            .map(|pl| MirAggregateItem::Operand(MirOperand::Place(pl)))
            .collect();
        let pt_val = self.b.construct_temp(
            MirAggregateKind::Point,
            MirAggregateFields::Ordered(fields),
            self.p.point_ty,
            self.span,
        );
        let pt_loc = self.decl(self.p.point_ty, true, pt_val);
        let raw = req
            .reduction
            .conversion
            .and_then(|(_, r)| r)
            .unwrap_or(binding);
        self.b
            .bindings
            .insert(raw.0, LocalBinding { local: pt_loc, ty: self.p.point_ty });
        if let Some((prelude, _)) = req.reduction.conversion {
            for stmt in prelude {
                self.b.visit_stmt(stmt);
                if !self.b.current_is_open() {
                    return Err(D::BodyLoweringFailed);
                }
            }
        }
        let term_loc = self.b.declare_prep_local(self.p.term_ty, true, self.span);
        let after = self.bb();
        let rdepth = self.b.scopes.resource_scopes.len();
        self.b.scopes.breakables.push(BreakableContext {
            lane_exit: None,
            perge_target: Some(after),
            rumpe_target: after,
            rumpe_used: false,
            resource_depth: rdepth,
            hir_id: None,
            target_id: None,
        });
        let (span, term_ty) = (self.span, self.p.term_ty);
        let ok = self.b.with_return_target(
            ReturnTarget::ThreadCapture(FilumCapture { term_result: term_loc, ty: term_ty }),
            |b| {
                for stmt in &body.statements {
                    b.visit_stmt(stmt);
                }
                if b.current_is_open() {
                    if let Some(tail) = &body.expr
                        && let Some(val) = b.lower_expr_value(tail)
                    {
                        b.assign(MirPlace::local(term_loc), val, term_ty, tail.span);
                        b.terminate_open_current(MirTerminatorKind::Goto(after), span);
                    } else {
                        return false;
                    }
                }
                true
            },
        );
        let popped = self.b.scopes.breakables.pop();
        if !ok || popped.is_none_or(|c| c.rumpe_used) {
            return Err(D::BodyLoweringFailed);
        }
        self.sw(after);
        self.update_float_partial(partial, op_local(term_loc), pos, ord);
        Ok(())
    }
    fn seed_incumbent(
        &mut self,
        req: &HostFloatRefinedFoldRequest<'_>,
        partial: &HostFactoredPartial,
    ) -> R<Vec<MirBlockId>> {
        let start = self.b.blocks.len();
        let (init_pos, limit_opt) = match req.seed_mode {
            FloatRefinementSeedMode::None => return Ok(Vec::new()),
            FloatRefinementSeedMode::FirstFeasible { max_probes } => {
                let lim = cap_i64(self.p.cap_u64.min(max_probes))?;
                if lim == 0 {
                    return Ok(Vec::new());
                }
                (0, Some(lim))
            }
            FloatRefinementSeedMode::InjectedPosition(dpos) => (cap_i64(dpos)?, None),
        };
        let pos_loc = self.decl(self.p.int_ty, limit_opt.is_some(), op_int(init_pos));
        let (probe, mut blocks, done) = (self.bb(), self.blocks_from(start)?, self.bb());
        let (loop_bb, reject, ord) = if let Some(lim) = limit_opt {
            let (cond, inc) = (self.bb(), self.bb());
            blocks.extend([cond, inc]);
            self.goto(cond);
            self.sw(cond);
            let live = self.cmp(MirBinOp::Lt, op_local(pos_loc), op_int(lim));
            self.br(live, probe, done);
            (Some((cond, inc)), inc, op_local(pos_loc))
        } else {
            self.goto(probe);
            (None, done, op_int(init_pos))
        };
        self.sw(probe);
        let b4 = self.b.blocks.len();
        let (p, span) = (self.p, self.span);
        self.b.with_bindings_snapshot(|b| {
            let mut e = RefineEmit { b, p, span };
            let pos = e.decode_coords(pos_loc, &p.strd, &p.ext, Some(req.reduction.coordinates));
            let pre_axes = e.membership_guard(req, &pos, reject)?;
            e.inc(req.counters.seed_replays);
            e.replay_body(req, partial, &pos, pre_axes.as_deref(), ord)?;
            e.b.terminate_open_current(MirTerminatorKind::Goto(done), span);
            Ok(())
        })?;
        blocks.extend(self.blocks_from(b4)?);
        if let Some((cond, inc)) = loop_bb {
            self.sw(inc);
            self.step_loop(pos_loc, cond);
        }
        self.sw(done);
        Ok(blocks)
    }
}

impl FunctionBuilder<'_> {
    fn validate_host_float_refine_request<'a>(&self, req: &HostFloatRefinedFoldRequest<'a>) -> R<Plan<'a>> {
        if !self.current_is_open() || self.is_device_lowering() || self.storage.frontier.current().is_none() {
            return Err(D::UnsupportedOperator);
        }
        let op = match req.reduction.op {
            HirReductionOp::Min => SpaceExtremumOp::Min,
            HirReductionOp::Max => SpaceExtremumOp::Max,
            HirReductionOp::ArgMin => SpaceExtremumOp::ArgMin,
            HirReductionOp::ArgMax => SpaceExtremumOp::ArgMax,
            _ => return Err(D::UnsupportedOperator),
        };
        if op != req.candidate.op
            || req.candidate.space_def_id != req.descriptor.space_def_id
            || req.candidate.expr_id != req.reduction.expr.id
            || !req.reduction.source.ty.is_some_and(|t| matches!(self.types.get(peel_ty(self.types, t)), Type::Space(id) if *id == req.descriptor.space_def_id))
            || (!req.reduction.coordinates.is_empty() && req.reduction.coordinates.len() != req.descriptor.rank())
            || req.reduction.group.is_some()
            || req.reduction.filter.is_some()
            || !req.reduction.lockstep.is_empty()
            || req.reduction.filum.is_some()
            || req.reduction.binding.is_none()
        {
            return Err(D::UnsupportedOperator);
        }
        let body = req.reduction.body.ok_or(D::UnsupportedOperator)?;
        if body_has_effects(body, None)
            || req.reduction.identity.is_some_and(|id_expr| {
                body_has_effects(&HirBlock::simple(Vec::new(), None, id_expr.span), Some(id_expr))
            })
        {
            return Err(D::UnsupportedOperator);
        }
        if req.safety.domain_empty && !req.descriptor.is_empty() {
            return Err(D::UnsupportedContract);
        }
        let result_id = req.reduction.expr.ty.ok_or(D::MissingResultType)?;
        let term_id = extract_float_term_type(body).ok_or(D::MissingTermType)?;
        let is_f64 = matches!(
            self.types.get(peel_ty(self.types, term_id)),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, NumericWidth::F64)
        );
        let same_ty = op.is_arg_extremum() || {
            let inner = self
                .types
                .nullable_inner(peel_ty(self.types, result_id))
                .unwrap_or(result_id);
            self.types
                .equals(peel_ty(self.types, inner), peel_ty(self.types, term_id))
        };
        if !is_f64 || !same_ty {
            return Err(D::NarrowOrWideCarrierUnsupported);
        }
        let point_id = self
            .types
            .find_equal(&Type::Point(SpaceRef::Named(req.descriptor.space_def_id)))
            .ok_or(D::MissingType("point type"))?;
        match (req.descriptor.requires_membership_guard(), &req.safety.legality) {
            (true, _) if req.safety.can_speculate_unconditionally() => {}
            (false, ReuseLegality::SpeculatableUnconditionally) => {}
            (false, ReuseLegality::GuardedByMaskOnly { guarded_exprs })
                if guarded_exprs.is_empty() && req.descriptor.is_empty() => {}
            _ => return Err(D::UnsupportedContract),
        }
        let scratch = resolve_scratch_types(self.types, ProvenIntWidth::I64, ProvenIntWidth::I64)
            .map_err(|_| D::MissingType("host scratch types"))?;
        if req.descriptor.rank() != req.descriptor.spec.axes.len() {
            return Err(D::CapacityOverflow);
        }
        let cap_u64 = u64::try_from(req.descriptor.capacity())
            .ok()
            .filter(|&c| i64::try_from(c).is_ok())
            .ok_or(D::CapacityOverflow)?;
        if let FloatRefinementSeedMode::InjectedPosition(pos) = req.seed_mode
            && pos >= cap_u64
        {
            return Err(D::InvalidSeedPosition(pos));
        }
        let extents = req.descriptor.extents();
        let ext = extents.iter().map(|&v| cap_i64(v)).collect::<R<Vec<_>>>()?;
        let strd = req
            .descriptor
            .dense_strides()
            .iter()
            .map(|&v| cap_i64(v))
            .collect::<R<Vec<_>>>()?;
        let layout = req.mode.layout();
        if layout.extents != extents {
            return Err(D::LayoutMismatch);
        }
        let dir = op.direction();
        if req.mode.direction() != dir {
            return Err(D::DirectionMismatch);
        }
        let (rank, sd) = (req.descriptor.rank(), req.mode.split_depth());
        if sd == 0 || sd >= rank {
            return Err(D::InvalidSplitDepth { split_depth: sd, rank });
        }
        let fam_ok = |l: &super::float_enclosure::FloatEnclosureProofLimits| match l.family {
            AdmittedFloatFamily::ExactIntegralBinary64 => l.input_scale_exp == 0 && l.score_scale_exp == 0,
            AdmittedFloatFamily::ExactScaledDyadicBinary64 { input_scale_exp, score_scale_exp } => {
                input_scale_exp == l.input_scale_exp && score_scale_exp == l.score_scale_exp
            }
        };
        let (lim, cells, scale, m_max, pt_ulps, pf_ulps, pt_abs, pf_abs) = match req.mode {
            FloatRefinementMode::Unscreened(p) => {
                let l = &p.limits;
                if !fam_ok(l)
                    || l.input_scale_exp > MAX_DYADIC_SCALE_EXP
                    || l.score_scale_exp > MAX_SCORE_SCALE_EXP
                    || l.max_factored_intermediate_abs < 0
                    || !(0..=EXACT_BINARY64_INT_LIMIT).contains(&l.max_direct_intermediate_abs)
                    || (l.max_factored_intermediate_abs > EXACT_BINARY64_INT_LIMIT && l.conversion_error_units == 0)
                {
                    return Err(D::UnsupportedContract);
                }
                if l.max_factored_intermediate_abs > i128::from(i64::MAX)
                    || p.cells().iter().any(|&v| i64::try_from(v).is_err())
                {
                    return Err(D::NarrowOrWideCarrierUnsupported);
                }
                let pt_u = l
                    .table_construction_error_units
                    .checked_add(l.summation_error_units)
                    .ok_or(D::UnsupportedContract)?;
                let pf_u = pt_u
                    .checked_add(l.bound_evaluation_error_units)
                    .ok_or(D::UnsupportedContract)?;
                (
                    l,
                    p.cells(),
                    l.score_scale_exp,
                    0,
                    pt_u,
                    pf_u,
                    l.max_factored_intermediate_abs,
                    l.max_factored_intermediate_abs,
                )
            }
            FloatRefinementMode::FixedPointScreened(p) => {
                if p.scale.scale_exp() > MAX_SCREEN_SCALE_EXP || p.point_source_error_ulps > MAX_SOURCE_ERROR_ULPS {
                    return Err(D::UnsupportedContract);
                }
                if !matches!(p.carrier_width, ProvenIntWidth::I32 | ProvenIntWidth::I64)
                    || p.screened_cells.iter().any(|&v| i64::try_from(v).is_err())
                {
                    return Err(D::NarrowOrWideCarrierUnsupported);
                }
                let m_i64 = cap_i64(p.contributing_terms_per_score)?;
                let m_max = if dir == ExtremumDirection::Max { m_i64 } else { 0 };
                let (pf, hull) = (
                    p.prefix_table.plan.range_summary.total_bound_range,
                    p.prefix_table.plan.range_summary.overall_intermediate_hull,
                );
                let (Some(pf_lo), Some(pf_hi)) = (
                    pf.lo
                        .checked_sub(i128::from(m_max))
                        .filter(|&v| i64::try_from(v).is_ok()),
                    pf.hi
                        .checked_add(i128::from(m_max))
                        .filter(|&v| i64::try_from(v).is_ok()),
                ) else {
                    return Err(D::NarrowOrWideCarrierUnsupported);
                };
                if !ProvenIntWidth::I64.fits(hull)
                    || !ProvenIntWidth::I64.fits(pf)
                    || hull
                        .hi
                        .checked_add(i128::from(m_max))
                        .is_none_or(|v| i64::try_from(v).is_err())
                {
                    return Err(D::NarrowOrWideCarrierUnsupported);
                }
                let pf_abs =
                    i128::try_from(pf_lo.unsigned_abs().max(pf_hi.unsigned_abs())).map_err(|_| D::CapacityOverflow)?;
                let pt_abs = i128::try_from(hull.lo.unsigned_abs().max(hull.hi.unsigned_abs()))
                    .ok()
                    .and_then(|v| v.checked_add(i128::from(m_max)))
                    .unwrap_or(pf_abs.max(EXACT_BINARY64_INT_LIMIT + 1));
                (
                    &p.source_limits,
                    &p.screened_cells[..],
                    p.scale.scale_exp(),
                    m_max,
                    p.point_source_error_ulps,
                    p.extra_source_error_ulps,
                    pt_abs,
                    pf_abs,
                )
            }
        };
        if u64::try_from(cells.len()).ok() != Some(layout.logical_cell_count) {
            return Err(D::LayoutMismatch);
        }
        let c = lim.policy.comparison;
        if !matches!(lim.policy.target, FloatTargetKind::HostClif)
            || lim.policy.is_device_callable
            || lim.policy.default_contraction != FloatContractionPolicy::ExplicitFmaOnly
            || matches!(lim.policy.widening, FloatWideningMode::PolicyFloatUnwidened(_))
            || c.direction != dir
            || c.tie_break != TieBreakPolicy::FirstByDeclarationOrdinal
            || c.nan_ordering != NanOrderingPolicy::ReplaceNanWithNumeric
            || c.signed_zero_rule != SignedZeroRule::PreserveFirstSeenSign
            || pf_ulps
                .checked_add(lim.conversion_error_units)
                .is_none_or(|t| t > MAX_SOURCE_ERROR_ULPS)
        {
            return Err(D::UnsupportedContract);
        }
        let (p_cnt, s_size) = (slice_prod(&extents[..sd])?, slice_prod(&extents[sd..])?);
        let p_strd: Vec<i64> = if s_size > 0 {
            strd[..sd].iter().map(|&s| s / s_size).collect()
        } else {
            vec![0; sd]
        };
        let empty = req.descriptor.is_empty() || req.descriptor.is_constantly_false;
        let (mut offs, mut row_u64) = (Vec::new(), 0_u64);
        if !empty {
            for &(l, r) in layout.pairs.keys().filter(|&&(l, _)| l >= sd) {
                offs.push(((l, r), cap_i64(row_u64)?));
                row_u64 = row_u64.checked_add(extents[l]).ok_or(D::CapacityOverflow)?;
            }
        }
        let r_cells = cap_i64(row_u64)?;
        cap_i64(layout.logical_cell_count)?;
        Ok(Plan {
            op,
            term_id,
            term_ty: MirType::semantic(term_id),
            point_ty: MirType::semantic(point_id),
            int_ty: scratch.int_ty,
            bool_ty: scratch.bool_ty,
            scratch,
            ext,
            strd,
            p_strd,
            cap_u64,
            p_cnt,
            s_size,
            offs,
            r_cells,
            layout,
            cells,
            sd,
            scale,
            m_max,
            pt_cfg: (pt_ulps, pt_abs > EXACT_BINARY64_INT_LIMIT),
            pf_cfg: (pf_ulps, pf_abs > EXACT_BINARY64_INT_LIMIT),
            empty,
        })
    }

    fn with_host_float_transaction<T, E>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, E>) -> Result<T, Option<E>> {
        fn drain<T>(dst: &std::sync::Mutex<Vec<T>>, src: &std::sync::Mutex<Vec<T>>) -> bool {
            let (Ok(mut d), Ok(mut s)) = (dst.lock(), src.lock()) else {
                return false;
            };
            d.extend(s.drain(..));
            true
        }
        let mut staged = self.reduction_snapshot();
        staged.divergence_mark = None;
        let queues = self.context.tensor_edges.clone();
        staged.context.tensor_edges.pending_limes = Default::default();
        staged.context.tensor_edges.pending_sort_directions = Default::default();
        staged.context.tensor_edges.pending_tensor_policies = Default::default();
        let err_cnt = self.errors.len();
        let val = match f(&mut staged) {
            Ok(v) if staged.errors.len() == err_cnt && staged.current_is_open() => Ok(v),
            Ok(_) => Err(None),
            Err(e) => Err(Some(e)),
        }?;
        let sq = staged.context.tensor_edges.clone();
        if !drain(&queues.pending_limes, &sq.pending_limes)
            || !drain(&queues.pending_sort_directions, &sq.pending_sort_directions)
            || !drain(&queues.pending_tensor_policies, &sq.pending_tensor_policies)
        {
            return Err(None);
        }
        staged.context.tensor_edges = queues;
        *self = staged;
        Ok(val)
    }

    fn emit_host_float_refined_fold_staged(
        &mut self,
        req: &HostFloatRefinedFoldRequest<'_>,
        p: &Plan<'_>,
    ) -> R<HostFloatRefineResult> {
        let span = req.reduction.expr.span;
        let identity = match req.reduction.identity {
            Some(v) => {
                let lowered = self.lower_expr_value(v).ok_or(D::UnsupportedOperator)?;
                if !self.current_is_open() {
                    return Err(D::UnsupportedOperator);
                }
                Some(lowered)
            }
            None => None,
        };
        let buckets = self.initialize_reduction_buckets(ReductionBucketSetup {
            op: req.reduction.op,
            count: 1,
            initial: MirConstant::Float(0.0),
            term: p.term_id,
            term_ty: p.term_ty,
            accumulator_ty: p.term_ty,
            boolean: p.bool_ty,
            integer: p.int_ty,
            grouped_arg: false,
            rank: req.descriptor.rank(),
            span,
        });
        let bucket = buckets.into_iter().next().ok_or(D::MissingTermType)?;
        let winner_ordinal = self.declare_prep_local(p.int_ty, true, span);
        self.assign(MirPlace::local(winner_ordinal), op_int(0), p.int_ty, span);
        let partial =
            HostFactoredPartial { op: p.op, bucket, winner_ordinal, term_ty: p.term_ty, accumulator_ty: p.term_ty };
        if p.empty {
            let entry = self
                .storage
                .frontier
                .current()
                .ok_or(D::UnsupportedOperator)?;
            let operand = self
                .emit_finish_factored_partial(&partial, req.reduction, req.descriptor, identity)
                .map_err(|_| D::BodyLoweringFailed)?;
            return Ok(HostFloatRefineResult {
                operand,
                seed_blocks: Vec::new(),
                prune_branch_block: entry,
                prune_skip_block: entry,
                replay_blocks: Vec::new(),
                suffix_loop_blocks: Vec::new(),
            });
        }
        self.emit_space_axis_uniqueness_checks(&req.descriptor.spec.axes, span)
            .ok_or(D::BodyLoweringFailed)?;

        let mut e = RefineEmit { b: self, p, span };
        let tctx = e.prepare_table_ctx()?;
        let seed_blocks = e.seed_incumbent(req, &partial)?;
        let step_loc = e.decl(p.int_ty, true, op_int(0));
        let (pf_after, pf_cond, pf_body, pf_inc) = (e.bb(), e.bb(), e.bb(), e.bb());
        e.goto(pf_cond);
        e.sw(pf_cond);
        let live_pf = e.cmp(MirBinOp::Lt, op_local(step_loc), op_int(p.p_cnt));
        e.br(live_pf, pf_body, pf_after);

        e.sw(pf_body);
        let p_ord_val = match req.prefix_order {
            HostPrefixOrder::Forward => op_local(step_loc),
            HostPrefixOrder::Reversed => e.iop(MirBinOp::Sub, op_int(p.p_cnt - 1), op_local(step_loc)),
        };
        let p_ord_loc = e.decl(p.int_ty, false, p_ord_val);
        let p_pos = e.decode_coords(p_ord_loc, &p.p_strd, &p.ext[..p.sd], None);
        let bound_q = e.prefix_bound_q(&tctx, &p_pos)?;
        let should_prune = e.strict_prune_q(&partial, op_local(bound_q), false);

        let (prune_branch_block, prune_skip_block, retain_bb) = (e.bb(), e.bb(), e.bb());
        e.goto(prune_branch_block);
        e.sw(prune_branch_block);
        e.br(op_local(should_prune), prune_skip_block, retain_bb);
        e.sw(prune_skip_block);
        e.inc(req.counters.prefixes_pruned);
        e.goto(pf_inc);

        e.sw(retain_bb);
        e.inc(req.counters.prefixes_retained);
        let suf_start = e.iop(MirBinOp::Mul, op_local(p_ord_loc), op_int(p.s_size));
        let suf_end = e.add(suf_start.clone(), op_int(p.s_size));
        let ord_loc = e.decl(p.int_ty, true, suf_start);
        let suf_start_idx = e.b.blocks.len();
        let (suf_cond, suf_dec, suf_inc) = (e.bb(), e.bb(), e.bb());
        e.goto(suf_cond);
        e.sw(suf_cond);
        let live_suf = e.cmp(MirBinOp::Lt, op_local(ord_loc), suf_end);
        e.br(live_suf, suf_dec, pf_inc);

        e.sw(suf_dec);
        let mut replay_blocks = Vec::new();
        e.b.with_bindings_snapshot(|b| {
            let mut se = RefineEmit { b, p, span };
            let positions = se.decode_coords(ord_loc, &p.strd, &p.ext, Some(req.reduction.coordinates));
            let pre_axes = se.membership_guard(req, &positions, suf_inc)?;
            se.inc(req.counters.screened_points);
            let mut pt_q = se.sum_point_canonical(&tctx, &positions)?;
            if p.m_max != 0 {
                pt_q = se.add(pt_q, op_int(p.m_max));
            }
            let skip = se.strict_prune_q(&partial, pt_q, true);
            let replay_entry = se.bb();
            se.br(op_local(skip), suf_inc, replay_entry);
            se.sw(replay_entry);
            replay_blocks.push(replay_entry);
            let r_start = se.b.blocks.len();
            se.inc(req.counters.directly_replayed_points);
            se.replay_body(req, &partial, &positions, pre_axes.as_deref(), op_local(ord_loc))?;
            se.b.terminate_open_current(MirTerminatorKind::Goto(suf_inc), span);
            replay_blocks.extend(se.blocks_from(r_start)?);
            Ok(())
        })?;

        e.sw(suf_inc);
        e.step_loop(ord_loc, suf_cond);
        let suffix_loop_blocks = e.blocks_from(suf_start_idx)?;
        e.sw(pf_inc);
        e.step_loop(step_loc, pf_cond);
        e.sw(pf_after);
        let operand = self
            .emit_finish_factored_partial(&partial, req.reduction, req.descriptor, identity)
            .map_err(|_| D::BodyLoweringFailed)?;
        Ok(HostFloatRefineResult {
            operand,
            seed_blocks,
            prune_branch_block,
            prune_skip_block,
            replay_blocks,
            suffix_loop_blocks,
        })
    }

    /// Emit bounded-memory host MIR for floating-point space extrema (`Min`, `Max`, `ArgMin`,
    /// `ArgMax`) using conservative prefix/point screening backed by tiny `O(sum extents + sum
    /// pairs)` factor tables and calling the original `reduction.body` on every ambiguous point.
    ///
    /// # Errors
    /// Returns [`HostFloatRefineDecline`] without mutating the builder when validation or
    /// transactional lowering declines.
    #[allow(dead_code)]
    pub(in crate::lower) fn emit_host_float_refined_fold(
        &mut self,
        request: HostFloatRefinedFoldRequest<'_>,
    ) -> R<HostFloatRefineResult> {
        let plan = self.validate_host_float_refine_request(&request)?;
        self.with_host_float_transaction(|staged| staged.emit_host_float_refined_fold_staged(&request, &plan))
            .map_err(|maybe_err| maybe_err.unwrap_or(D::BodyLoweringFailed))
    }

    /// Internal route harness selecting bounded-memory host float refinement when statically
    /// admitted, falling back transactionally to ordinary unmodified [`FunctionBuilder::lower_space_reduction`]
    /// on any decline (such as nonfinite inputs, `Unknown` bounds, or narrow-store contracts).
    #[allow(dead_code)]
    pub(in crate::lower) fn emit_host_float_refined_route(
        &mut self,
        request: HostFloatRefinedRouteRequest<'_>,
    ) -> Option<HostFloatRefinedRouteResult> {
        if let Some(mode) = request.mode
            && let Ok(refined) = self.emit_host_float_refined_fold(HostFloatRefinedFoldRequest {
                reduction: request.reduction,
                candidate: request.candidate,
                descriptor: request.descriptor,
                safety: request.safety,
                mode,
                prefix_order: request.prefix_order,
                seed_mode: request.seed_mode,
                counters: request.counters,
            })
        {
            return Some(HostFloatRefinedRouteResult {
                operand: refined.operand.clone(),
                outcome: HostFloatRefinedRouteOutcome::Refined(refined),
            });
        }
        let direct = self
            .with_host_float_transaction(|staged| {
                staged
                    .lower_direct_route_result(request.reduction)
                    .ok_or(())
            })
            .ok()?;
        Some(HostFloatRefinedRouteResult {
            operand: direct.operand.clone(),
            outcome: HostFloatRefinedRouteOutcome::DirectFallback(direct),
        })
    }
}
