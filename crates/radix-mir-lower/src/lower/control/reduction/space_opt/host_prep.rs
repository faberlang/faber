//! Host MIR generation for preparing exact quadratic factor tables once per call.
//!
//! Turns validated Phase 2 recipes ([`NormalizedQuadratic`] or [`RowFactorPlan`]), a checked
//! [`FactorTableLayout`], and a host-authorized [`IntegerRangeProof`] into an invocation-local
//! 1D `i64` tensor buffer allocated once per call via `MirCollectionOp::TensorCreate` and
//! populated before any downstream point loop. Declines statically with zero MIR emitted when
//! prerequisites fail, and guards dynamic row-extent, tensor-shape, and preflight checks before
//! allocation so failed runtime checks never allocate scratch backing or publish partial tables.

use super::candidate::SpaceExtremumCandidate;
use super::layout::{FactorLayoutConfig, FactorLayoutDecline, FactorLayoutRequest, FactorTableLayout};
use super::normalize::NormalizedQuadratic;
use super::range_proof::{DynamicInputBounds, ExecutionTargetContract, IntegerRangeProof, ProvenIntWidth};
use super::row_factors::{RowAtomSource, RowAxisIndexMode, RowExtentSpec, RowFactorPlan, RowTensorRead, RowWeightTerm};
use crate::lower::expr::HirExpressionLoweringVisitor;
use crate::lower::space::SpaceLoweringDescriptor;
use crate::lower::{FunctionBuilder, MirLocalDecl};
use handroll::FxHashMap;
use radix_hir::{DefId, HirBinOp, HirExpression, HirExpressionKind, HirId, HirLiteral, HirUnOp};
use radix_lexer::Span;
use radix_mir::{
    MirAggregateFields, MirAggregateKind, MirBinOp, MirBlockId, MirCollectionOp, MirConstant, MirConversion,
    MirConversionFlavor, MirIntrinsic, MirLocalId, MirOperand, MirOptionOp, MirOptionUnwrapMode, MirPlace,
    MirTerminatorKind, MirType, MirValueKind,
};
use radix_types::{
    IndexExpr, NumericWidth, Primitive, RuntimeExtentId, SpaceAxisDomain, SpaceAxisValue, Type, TypeId, TypeTable,
};
use std::collections::BTreeSet;

/// Pre-intern the semantic types required by host factor-table preparation MIR.
///
/// Called while `TypeTable` is still mutable (alongside `ordered_reduction::ensure_partial_types`
/// in `lower.rs` or in unit-test fixtures before constructing `FunctionBuilder`).
pub fn ensure_host_scratch_types(types: &mut TypeTable) {
    let int_ty = types.primitive(Primitive::Int);
    types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128));
    types.intern(Type::ModularWord(NumericWidth::I64));
    let array_int = types.array(int_ty);
    types.option(int_ty);
    let dyn_len = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarExpression { expression: 0 }));
    types.tensor_with_shape(int_ty, dyn_len);
    types.ensure_array(array_int);
}

/// Phase 2 factor source consumed by host factor-table preparation.
#[allow(dead_code)] // Consumed by Phase 3.2 folding and tests.
pub enum HostFactorSource<'a> {
    Scalar(&'a NormalizedQuadratic),
    RowSum {
        plan: &'a RowFactorPlan,
        /// HIR expression for `RowExtentSpec::Dynamic { source_expr_id }`, if dynamic.
        dynamic_row_extent_expr: Option<&'a HirExpression>,
    },
}

/// Request describing the candidate, domain, Phase 2 recipe, range proof, and scratch budget.
#[allow(dead_code)] // Consumed by Phase 3.2 folding and tests.
pub struct HostFactorPrepRequest<'a> {
    pub candidate: &'a SpaceExtremumCandidate,
    pub descriptor: &'a SpaceLoweringDescriptor,
    pub source: HostFactorSource<'a>,
    pub proof: &'a IntegerRangeProof,
    pub max_scratch_bytes: u64,
    pub span: Span,
}

/// Structured decline returned before emitting any MIR allocation or loop statements.
#[allow(dead_code)] // Consumed by Phase 3.2 folding and tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostPrepDecline {
    EmptyDomain,
    TargetNotAuthorized,
    LayoutDeclined(FactorLayoutDecline),
    MissingScratchType(&'static str),
    MissingCapturedTensor(DefId),
    MissingDynamicRowExtent(HirId),
    UnsupportedTensorRank { tensor_def_id: DefId, rank: usize },
    AxisExtentOverflow(usize),
    BufferLengthOverflow,
    UnsupportedAxisDecode(usize),
    UnsupportedWidth,
}

/// Invocation-local prepared host factor tables and their MIR readiness/buffer locals.
#[allow(dead_code)] // Consumed by Phase 3.2 folding and tests.
#[derive(Debug, Clone)]
pub struct PreparedHostFactorTables {
    pub layout: FactorTableLayout,
    pub cell_width: ProvenIntWidth,
    pub accumulator_width: ProvenIntWidth,
    /// Invocation-local 1D `i64` tensor holding factor cells (1 word/cell for I32/I64, 2 words `[lo, hi]`/cell for I128).
    pub buffer_local: MirLocalId,
    pub buffer_ty: MirType,
    /// `bool` local: `true` iff preflight/runtime checks succeeded and `buffer_local` is allocated and initialized.
    /// `false` iff a runtime check (dynamic row extent < 0 or > guard, undersized tensor shape, or dynamic preflight bound)
    /// declined before allocation.
    pub ready_local: MirLocalId,
    pub prep_entry_block: MirBlockId,
    pub prep_exit_block: MirBlockId,
}

#[derive(Clone, Copy)]
pub(super) struct ScratchTypes {
    pub(super) int_id: TypeId,
    pub(super) int_ty: MirType,
    pub(super) bool_ty: MirType,
    pub(super) void_ty: MirType,
    pub(super) int_array_ty: MirType,
    pub(super) opt_int_ty: MirType,
    pub(super) buffer_ty: MirType,
    pub(super) i128_id: Option<TypeId>,
    pub(super) mod_i64_id: Option<TypeId>,
}

impl ScratchTypes {
    pub(super) fn acc_id(self, width: ProvenIntWidth) -> Result<TypeId, HostPrepDecline> {
        match width {
            ProvenIntWidth::I32 | ProvenIntWidth::I64 => Ok(self.int_id),
            ProvenIntWidth::I128 => self.i128_id.ok_or(HostPrepDecline::UnsupportedWidth),
        }
    }

    pub(super) fn acc_ty(self, width: ProvenIntWidth) -> Result<MirType, HostPrepDecline> {
        self.acc_id(width).map(MirType::semantic)
    }
}

#[derive(Clone, Copy)]
struct CapturedTensorInfo {
    orig_local: MirLocalId,
    orig_ty: MirType,
    elem_id: TypeId,
    rank: usize,
}

#[derive(Clone, Copy)]
struct CapturedTensorSnapshot {
    local: MirLocalId,
    elem_id: TypeId,
    rank: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ReadAccessPattern {
    row_dim: usize,
    axis_slot: Option<(usize, usize, RowAxisIndexMode)>,
}

#[derive(Clone)]
struct ValidatedPlan<'a> {
    layout: FactorTableLayout,
    cell_width: ProvenIntWidth,
    accumulator_width: ProvenIntWidth,
    backing_words_i64: i64,
    scratch: ScratchTypes,
    captured: Vec<(DefId, CapturedTensorInfo)>,
    extents_i64: Vec<i64>,
    descriptor: &'a SpaceLoweringDescriptor,
    source: &'a HostFactorSource<'a>,
    proof: &'a IntegerRangeProof,
    span: Span,
}

fn find_host_scratch_tensor_type(types: &TypeTable, int_id: TypeId) -> Option<TypeId> {
    for index in 0..types.type_count() {
        let Ok(raw) = u32::try_from(index) else {
            continue;
        };
        let id = TypeId(raw);
        if let Type::Tensor(elem, shape) = types.get(id)
            && types.equals(*elem, int_id)
            && matches!(
                types.get_index(*shape),
                IndexExpr::Runtime(RuntimeExtentId::ScalarExpression { expression: 0 })
            )
        {
            return Some(id);
        }
    }
    None
}

pub(super) fn resolve_scratch_types(
    types: &TypeTable,
    cell_width: ProvenIntWidth,
    accumulator_width: ProvenIntWidth,
) -> Result<ScratchTypes, HostPrepDecline> {
    let int_id = types.primitive(Primitive::Int);
    let bool_id = types.primitive(Primitive::Bool);
    let void_id = types.primitive(Primitive::Void);
    let int_array_id = types
        .find_array(int_id)
        .ok_or(HostPrepDecline::MissingScratchType("host factor index array"))?;
    let opt_int_id = types
        .find_equal(&Type::Option(int_id))
        .ok_or(HostPrepDecline::MissingScratchType("host factor option int"))?;
    let buffer_id = find_host_scratch_tensor_type(types, int_id)
        .ok_or(HostPrepDecline::MissingScratchType("host factor scratch tensor"))?;

    let needs_i128 = cell_width == ProvenIntWidth::I128 || accumulator_width == ProvenIntWidth::I128;
    let i128_id = if needs_i128 {
        Some(
            types
                .find_sized_numeric(Primitive::Int, NumericWidth::SignedBits(128))
                .ok_or(HostPrepDecline::MissingScratchType("i128 arithmetic carrier"))?,
        )
    } else {
        None
    };

    let mod_i64_id = if cell_width == ProvenIntWidth::I128 {
        Some(
            types
                .find_interned(&Type::ModularWord(NumericWidth::I64))
                .ok_or(HostPrepDecline::MissingScratchType("modular i64 carrier"))?,
        )
    } else {
        None
    };

    Ok(ScratchTypes {
        int_id,
        int_ty: MirType::semantic(int_id),
        bool_ty: MirType::semantic(bool_id),
        void_ty: MirType::semantic(void_id),
        int_array_ty: MirType::semantic(int_array_id),
        opt_int_ty: MirType::semantic(opt_int_id),
        buffer_ty: MirType::semantic(buffer_id),
        i128_id,
        mod_i64_id,
    })
}

fn peel_aliases_and_access(types: &TypeTable, mut ty: TypeId) -> TypeId {
    loop {
        let (_, unaccess) = types.peel_access_marker(ty);
        if let Type::Alias(_, inner) = types.get(unaccess) {
            ty = *inner;
        } else {
            return unaccess;
        }
    }
}

/// Admit only signed integers `<= 64-bit` and unsigned integers `<= 32-bit` so every scalar
/// widens losslessly into signed `i64` with zero possibility of a runtime conversion trap.
fn is_admitted_host_int_type(types: &TypeTable, ty: TypeId) -> bool {
    let peeled = peel_aliases_and_access(types, ty);
    match types.get(peeled) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => true,
        Type::Primitive(Primitive::Unsigned) => false,
        Type::SizedNumeric(Primitive::Int, width) => {
            if width.is_signed_int() {
                width.int_bit_width().is_some_and(|bits| bits <= 64)
            } else if width.is_unsigned_int() {
                width.int_bit_width().is_some_and(|bits| bits <= 32)
            } else {
                false
            }
        }
        _ => false,
    }
}

fn static_tensor_rank(types: &TypeTable, shape: radix_types::IndexId) -> usize {
    match types.get_index(shape) {
        IndexExpr::Tuple(dims) => dims.len(),
        IndexExpr::Unspecified => 0,
        _ => 1,
    }
}

fn validate_axis_decode(
    types: &TypeTable,
    descriptor: &SpaceLoweringDescriptor,
    axis_index: usize,
    extent_i64: i64,
) -> Result<(), HostPrepDecline> {
    let Some(axis) = descriptor.spec.axes.get(axis_index) else {
        return Err(HostPrepDecline::UnsupportedAxisDecode(axis_index));
    };
    if !is_admitted_host_int_type(types, axis.ty) {
        return Err(HostPrepDecline::UnsupportedAxisDecode(axis_index));
    }
    match &axis.domain {
        SpaceAxisDomain::Values(values) => {
            if values.is_empty()
                || !values
                    .iter()
                    .all(|v| matches!(v, SpaceAxisValue::Int(n) if i64::try_from(*n).is_ok()))
            {
                return Err(HostPrepDecline::UnsupportedAxisDecode(axis_index));
            }
            Ok(())
        }
        SpaceAxisDomain::IntRange { start: SpaceAxisValue::Int(start), step, .. } => {
            let ext_m1 = i128::from(extent_i64.saturating_sub(1));
            let Some(offset) = i128::from(*step).checked_mul(ext_m1) else {
                return Err(HostPrepDecline::UnsupportedAxisDecode(axis_index));
            };
            let Some(last) = start.checked_add(offset) else {
                return Err(HostPrepDecline::UnsupportedAxisDecode(axis_index));
            };
            let fits_signed = i64::try_from(*start).is_ok()
                && i64::try_from(*step).is_ok()
                && i64::try_from(last).is_ok()
                && offset <= i128::from(i64::MAX);
            if fits_signed {
                Ok(())
            } else {
                Err(HostPrepDecline::UnsupportedAxisDecode(axis_index))
            }
        }
        _ => Err(HostPrepDecline::UnsupportedAxisDecode(axis_index)),
    }
}

fn check_coeff_fits_acc(value: i128, acc_width: ProvenIntWidth) -> Result<(), HostPrepDecline> {
    if acc_width != ProvenIntWidth::I128 && i64::try_from(value).is_err() {
        return Err(HostPrepDecline::UnsupportedWidth);
    }
    Ok(())
}

fn collect_read_tensors(plan: &RowFactorPlan, out: &mut Vec<DefId>) {
    let mut push_unique = |id: DefId| {
        if !out.contains(&id) {
            out.push(id);
        }
    };
    for &id in &plan.captured_tensors {
        push_unique(id);
    }
    for res in &plan.residuals {
        if let Some(RowWeightTerm::RowRead(read)) = &res.weight {
            push_unique(read.tensor_def_id);
        }
        for atom in &res.constant_atoms {
            if let RowAtomSource::RowOnlyRead(read) = &atom.source {
                push_unique(read.tensor_def_id);
            }
        }
        for atoms in res.axis_atoms.values() {
            for atom in atoms {
                if let RowAtomSource::AxisRead(read) = &atom.source {
                    push_unique(read.tensor_def_id);
                }
            }
        }
    }
}

fn collect_all_reads_for_tensor(plan: &RowFactorPlan, tensor_def_id: DefId) -> Vec<&RowTensorRead> {
    let mut reads = Vec::new();
    for res in &plan.residuals {
        if let Some(RowWeightTerm::RowRead(read)) = &res.weight
            && read.tensor_def_id == tensor_def_id
        {
            reads.push(read);
        }
        for atom in &res.constant_atoms {
            if let RowAtomSource::RowOnlyRead(read) = &atom.source
                && read.tensor_def_id == tensor_def_id
            {
                reads.push(read);
            }
        }
        for atoms in res.axis_atoms.values() {
            for atom in atoms {
                if let RowAtomSource::AxisRead(read) = &atom.source
                    && read.tensor_def_id == tensor_def_id
                {
                    reads.push(read);
                }
            }
        }
    }
    reads
}

fn distinct_read_patterns(reads: &[&RowTensorRead]) -> Vec<ReadAccessPattern> {
    let mut patterns = Vec::new();
    for read in reads {
        let pattern = ReadAccessPattern {
            row_dim: read.row_dim,
            axis_slot: read
                .axis_slot
                .map(|slot| (slot.dim, slot.axis_index, slot.mode)),
        };
        if !patterns.contains(&pattern) {
            patterns.push(pattern);
        }
    }
    patterns
}

fn validate_row_read(
    read: &RowTensorRead,
    info: CapturedTensorInfo,
    descriptor: &SpaceLoweringDescriptor,
    extents_i64: &[i64],
    types: &TypeTable,
) -> Result<(), HostPrepDecline> {
    if read.rank != info.rank || read.row_dim >= read.rank {
        return Err(HostPrepDecline::UnsupportedTensorRank { tensor_def_id: read.tensor_def_id, rank: read.rank });
    }
    match read.rank {
        1 => {
            if read.row_dim != 0 || read.axis_slot.is_some() {
                return Err(HostPrepDecline::UnsupportedTensorRank { tensor_def_id: read.tensor_def_id, rank: 1 });
            }
        }
        2 => {
            let Some(slot) = read.axis_slot else {
                return Err(HostPrepDecline::UnsupportedTensorRank { tensor_def_id: read.tensor_def_id, rank: 2 });
            };
            if slot.dim >= read.rank
                || slot.dim == read.row_dim
                || !((read.row_dim == 0 && slot.dim == 1) || (read.row_dim == 1 && slot.dim == 0))
            {
                return Err(HostPrepDecline::UnsupportedTensorRank { tensor_def_id: read.tensor_def_id, rank: 2 });
            }
            let Some(&ext_i64) = extents_i64.get(slot.axis_index) else {
                return Err(HostPrepDecline::UnsupportedAxisDecode(slot.axis_index));
            };
            if slot.mode == RowAxisIndexMode::AxisValue {
                validate_axis_decode(types, descriptor, slot.axis_index, ext_i64)?;
            }
        }
        other => {
            return Err(HostPrepDecline::UnsupportedTensorRank { tensor_def_id: read.tensor_def_id, rank: other });
        }
    }
    Ok(())
}

impl FunctionBuilder<'_> {
    /// Emit host MIR to allocate and fill exact quadratic factor tables once per invocation.
    ///
    /// Strictly validates all proofs, budgets, types, axis decodes, dynamic row extent expressions,
    /// structural plan indices, and captured tensor bindings before emitting any MIR statements,
    /// blocks, locals, or errors.
    ///
    /// # Errors
    /// Returns a structured [`HostPrepDecline`] without mutating the builder when preparation is
    /// statically declined.
    #[allow(dead_code)] // Consumed by Phase 3.2 folding and tests.
    pub(in crate::lower) fn emit_prepare_host_factor_tables(
        &mut self,
        request: &HostFactorPrepRequest<'_>,
    ) -> Result<PreparedHostFactorTables, HostPrepDecline> {
        self.emit_prepare_host_factor_tables_with_crossover(request, None)
    }

    pub(super) fn validate_host_prep_request_with_crossover(
        &self,
        request: &HostFactorPrepRequest<'_>,
        min_crossover_rows: Option<u64>,
    ) -> Result<(), HostPrepDecline> {
        self.validate_host_prep_request_inner(request, min_crossover_rows)
            .map(|_| ())
    }

    pub(super) fn emit_prepare_host_factor_tables_with_crossover(
        &mut self,
        request: &HostFactorPrepRequest<'_>,
        min_crossover_rows: Option<u64>,
    ) -> Result<PreparedHostFactorTables, HostPrepDecline> {
        let validated = self.validate_host_prep_request_inner(request, min_crossover_rows)?;
        let Some(prep_entry_block) = self.storage.frontier.current() else {
            return Err(HostPrepDecline::EmptyDomain);
        };
        if !self.current_is_open() {
            return Err(HostPrepDecline::EmptyDomain);
        }

        let span = validated.span;
        let scratch = validated.scratch;
        let ready_local = self.declare_prep_local(scratch.bool_ty, true, span);
        self.assign(
            MirPlace::local(ready_local),
            MirOperand::Constant(MirConstant::Bool(true)),
            scratch.bool_ty,
            span,
        );
        // Zero-initialized by CLIF frame setup; assigned via `TensorCreate` strictly inside `alloc_block`.
        let buffer_local = self.declare_prep_local(scratch.buffer_ty, true, span);
        let prep_exit_block = self.fresh_block(span);
        let alloc_block = self.fresh_block(span);

        let row_sum_state = if let HostFactorSource::RowSum { plan, dynamic_row_extent_expr } = validated.source {
            let snapshots = self.emit_snapshot_captured_tensors(&validated.captured, span);
            let row_count_local = self.emit_eval_row_extent(
                plan,
                *dynamic_row_extent_expr,
                validated.proof.preflight.as_ref(),
                min_crossover_rows,
                ready_local,
                prep_exit_block,
                scratch,
                span,
            )?;

            if self.current_is_open() {
                self.emit_row_runtime_checks(
                    plan,
                    validated.proof.preflight.as_ref(),
                    validated.descriptor,
                    &validated.extents_i64,
                    &snapshots,
                    row_count_local,
                    ready_local,
                    prep_exit_block,
                    scratch,
                    span,
                )?;
            }

            Some((plan, snapshots, row_count_local))
        } else {
            None
        };

        if self.current_is_open()
            && self
                .emit_space_axis_uniqueness_checks(&validated.descriptor.spec.axes, span)
                .is_none()
        {
            return Err(HostPrepDecline::UnsupportedAxisDecode(0));
        }

        if self.current_is_open() {
            self.terminate_current(MirTerminatorKind::Goto(alloc_block), span);
        }

        self.switch_to(alloc_block);
        let seed = self.construct_temp(
            MirAggregateKind::Tensor,
            MirAggregateFields::Ordered(Vec::new()),
            scratch.buffer_ty,
            span,
        );
        let shape_list = self
            .scan_index_list(vec![MirOperand::Constant(MirConstant::Int(validated.backing_words_i64))], span)
            .ok_or(HostPrepDecline::MissingScratchType("host factor index array"))?;
        let created = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
            vec![seed, MirOperand::Constant(MirConstant::Int(0)), shape_list],
            scratch.buffer_ty,
            span,
        );
        self.assign(MirPlace::local(buffer_local), created, scratch.buffer_ty, span);

        match validated.source {
            HostFactorSource::Scalar(normalized) => {
                self.emit_fill_scalar_tables(normalized, &validated, buffer_local, span)?;
            }
            HostFactorSource::RowSum { .. } => {
                if let Some((plan, snapshots, row_count_local)) = row_sum_state {
                    self.emit_fill_row_sum_tables(plan, &validated, &snapshots, row_count_local, buffer_local, span)?;
                }
            }
        }

        if self.current_is_open() {
            self.terminate_current(MirTerminatorKind::Goto(prep_exit_block), span);
        }
        self.switch_to(prep_exit_block);

        Ok(PreparedHostFactorTables {
            layout: validated.layout,
            cell_width: validated.cell_width,
            accumulator_width: validated.accumulator_width,
            buffer_local,
            buffer_ty: scratch.buffer_ty,
            ready_local,
            prep_entry_block,
            prep_exit_block,
        })
    }

    pub(super) fn validate_dynamic_row_extent_expr(
        &self,
        expr: &HirExpression,
        source_expr_id: HirId,
    ) -> Result<(), HostPrepDecline> {
        let Some(expr_ty) = expr.ty else {
            return Err(HostPrepDecline::MissingDynamicRowExtent(source_expr_id));
        };
        if !is_admitted_host_int_type(self.types, expr_ty) {
            return Err(HostPrepDecline::UnsupportedWidth);
        }
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                let Some(binding) = self.bindings.get(def_id) else {
                    return Err(HostPrepDecline::MissingDynamicRowExtent(source_expr_id));
                };
                if !is_admitted_host_int_type(self.types, binding.ty.semantic_id()) {
                    return Err(HostPrepDecline::UnsupportedWidth);
                }
                Ok(())
            }
            HirExpressionKind::Literal(HirLiteral::Int(v) | HirLiteral::IntText { value: v, .. }) => {
                if i64::try_from(*v).is_ok() {
                    Ok(())
                } else {
                    Err(HostPrepDecline::UnsupportedWidth)
                }
            }
            HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
                self.validate_dynamic_row_extent_expr(inner, source_expr_id)
            }
            HirExpressionKind::Binary(HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul, lhs, rhs) => {
                self.validate_dynamic_row_extent_expr(lhs, source_expr_id)?;
                self.validate_dynamic_row_extent_expr(rhs, source_expr_id)
            }
            HirExpressionKind::Widen { operand, .. }
            | HirExpressionKind::Ascribe { source: operand, .. }
            | HirExpressionKind::Marked { expr: operand, .. } => {
                self.validate_dynamic_row_extent_expr(operand, source_expr_id)
            }
            HirExpressionKind::Conversion { source, implicit: Some(_), .. } => {
                self.validate_dynamic_row_extent_expr(source, source_expr_id)
            }
            _ => Err(HostPrepDecline::MissingDynamicRowExtent(source_expr_id)),
        }
    }

    fn validate_axis_uniqueness_preconditions(
        &self,
        descriptor: &SpaceLoweringDescriptor,
    ) -> Result<(), HostPrepDecline> {
        for (axis_index, axis) in descriptor.spec.axes.iter().enumerate() {
            if !axis.requires_runtime_uniqueness_check {
                continue;
            }
            let SpaceAxisDomain::Values(values) = &axis.domain else {
                continue;
            };
            if values.len() < 2 {
                continue;
            }
            for val in values {
                match val {
                    SpaceAxisValue::Int(n) => {
                        if i64::try_from(*n).is_err() {
                            return Err(HostPrepDecline::UnsupportedAxisDecode(axis_index));
                        }
                    }
                    SpaceAxisValue::Bool(_) => {}
                    _ => return Err(HostPrepDecline::UnsupportedAxisDecode(axis_index)),
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn validate_host_prep_request_inner<'a>(
        &self,
        request: &'a HostFactorPrepRequest<'a>,
        min_crossover_rows: Option<u64>,
    ) -> Result<ValidatedPlan<'a>, HostPrepDecline> {
        if let Some(min_r) = min_crossover_rows {
            if i64::try_from(min_r).is_err() {
                return Err(HostPrepDecline::BufferLengthOverflow);
            }
            if let Some(guard) = &request.proof.preflight
                && min_r > guard.row_extent
            {
                return Err(HostPrepDecline::BufferLengthOverflow);
            }
        }
        if !request.proof.authorizes(ExecutionTargetContract::HostExact) {
            return Err(HostPrepDecline::TargetNotAuthorized);
        }
        if request.descriptor.is_empty() || request.descriptor.is_constantly_false {
            return Err(HostPrepDecline::EmptyDomain);
        }
        let cell_width = request.proof.table_cell_width;
        let accumulator_width = request.proof.accumulator_width;
        if cell_width > accumulator_width {
            return Err(HostPrepDecline::UnsupportedWidth);
        }

        let config = match cell_width {
            ProvenIntWidth::I32 | ProvenIntWidth::I64 => FactorLayoutConfig::host_i64(request.max_scratch_bytes),
            ProvenIntWidth::I128 => FactorLayoutConfig::host_i128(request.max_scratch_bytes),
        };

        let extents = request.descriptor.extents();
        let mut extents_i64 = Vec::with_capacity(extents.len());
        for (axis_index, &ext) in extents.iter().enumerate() {
            let ext_i64 = i64::try_from(ext).map_err(|_| HostPrepDecline::AxisExtentOverflow(axis_index))?;
            extents_i64.push(ext_i64);
        }

        self.validate_axis_uniqueness_preconditions(request.descriptor)?;

        let (present_unary_axes, present_pairs) = match &request.source {
            HostFactorSource::Scalar(normalized) => (normalized.present_unary_axes(), normalized.present_pairs()),
            HostFactorSource::RowSum { plan, .. } => (plan.present_unary_axes.clone(), plan.present_pairs.clone()),
        };

        let layout = FactorTableLayout::plan(&FactorLayoutRequest {
            extents: extents.to_vec(),
            present_unary_axes,
            present_pairs,
            config,
        })
        .map_err(HostPrepDecline::LayoutDeclined)?;

        let words_per_cell = if cell_width == ProvenIntWidth::I128 { 2u64 } else { 1u64 };
        let backing_words = layout
            .logical_cell_count
            .checked_mul(words_per_cell)
            .ok_or(HostPrepDecline::BufferLengthOverflow)?;
        let backing_words_i64 = i64::try_from(backing_words).map_err(|_| HostPrepDecline::BufferLengthOverflow)?;

        let scratch = resolve_scratch_types(self.types, cell_width, accumulator_width)?;
        let mut captured = Vec::new();

        match &request.source {
            HostFactorSource::Scalar(normalized) => {
                check_coeff_fits_acc(normalized.constant, accumulator_width)?;
                if cell_width != ProvenIntWidth::I128 && i64::try_from(normalized.constant).is_err() {
                    return Err(HostPrepDecline::UnsupportedWidth);
                }
                let mut axes_to_decode = BTreeSet::new();
                for (&axis_index, term) in &normalized.unary {
                    check_coeff_fits_acc(term.square_coeff, accumulator_width)?;
                    check_coeff_fits_acc(term.linear_coeff, accumulator_width)?;
                    axes_to_decode.insert(axis_index);
                }
                for (&(left, right), term) in &normalized.pairs {
                    check_coeff_fits_acc(term.coeff, accumulator_width)?;
                    axes_to_decode.insert(left);
                    axes_to_decode.insert(right);
                }
                for axis_index in axes_to_decode {
                    let Some(&ext_i64) = extents_i64.get(axis_index) else {
                        return Err(HostPrepDecline::UnsupportedAxisDecode(axis_index));
                    };
                    validate_axis_decode(self.types, request.descriptor, axis_index, ext_i64)?;
                }
            }
            HostFactorSource::RowSum { plan, dynamic_row_extent_expr } => {
                match plan.row_extent {
                    RowExtentSpec::Static(n) => {
                        if i64::try_from(n).is_err() {
                            return Err(HostPrepDecline::BufferLengthOverflow);
                        }
                        if let Some(guard) = &request.proof.preflight
                            && n > guard.row_extent
                        {
                            return Err(HostPrepDecline::BufferLengthOverflow);
                        }
                    }
                    RowExtentSpec::Dynamic { source_expr_id } => {
                        let Some(expr) = dynamic_row_extent_expr else {
                            return Err(HostPrepDecline::MissingDynamicRowExtent(source_expr_id));
                        };
                        self.validate_dynamic_row_extent_expr(expr, source_expr_id)?;
                    }
                }
                check_coeff_fits_acc(plan.constant_recipe.scalar_constant, accumulator_width)?;

                for &res_idx in &plan.constant_recipe.residual_indices {
                    if res_idx >= plan.residuals.len() {
                        return Err(HostPrepDecline::UnsupportedWidth);
                    }
                }
                for (&axis_index, recipe) in &plan.unary_recipes {
                    if axis_index >= request.descriptor.rank() {
                        return Err(HostPrepDecline::UnsupportedAxisDecode(axis_index));
                    }
                    for &res_idx in &recipe.residual_indices {
                        let Some(res) = plan.residuals.get(res_idx) else {
                            return Err(HostPrepDecline::UnsupportedAxisDecode(axis_index));
                        };
                        if !res.axis_atoms.contains_key(&axis_index) {
                            return Err(HostPrepDecline::UnsupportedAxisDecode(axis_index));
                        }
                    }
                }
                for (&(left, right), recipe) in &plan.pair_recipes {
                    if left >= right || right >= request.descriptor.rank() {
                        return Err(HostPrepDecline::UnsupportedAxisDecode(right));
                    }
                    for &res_idx in &recipe.residual_indices {
                        let Some(res) = plan.residuals.get(res_idx) else {
                            return Err(HostPrepDecline::UnsupportedAxisDecode(left));
                        };
                        if !res.axis_atoms.contains_key(&left) || !res.axis_atoms.contains_key(&right) {
                            return Err(HostPrepDecline::UnsupportedAxisDecode(left));
                        }
                    }
                }

                let mut tensor_ids = Vec::new();
                collect_read_tensors(plan, &mut tensor_ids);
                if let Some(guard) = &request.proof.preflight {
                    for input in &guard.input_guards {
                        if !tensor_ids.contains(&input.tensor_def_id) {
                            tensor_ids.push(input.tensor_def_id);
                        }
                    }
                }

                let mut info_map: FxHashMap<DefId, CapturedTensorInfo> = FxHashMap::default();
                for tensor_def_id in tensor_ids {
                    let Some(binding) = self.bindings.get(&tensor_def_id) else {
                        return Err(HostPrepDecline::MissingCapturedTensor(tensor_def_id));
                    };
                    let peeled = peel_aliases_and_access(self.types, binding.ty.semantic_id());
                    let Type::Tensor(elem, shape) = self.types.get(peeled) else {
                        return Err(HostPrepDecline::UnsupportedTensorRank { tensor_def_id, rank: 0 });
                    };
                    if !is_admitted_host_int_type(self.types, *elem) {
                        return Err(HostPrepDecline::UnsupportedWidth);
                    }
                    let rank = static_tensor_rank(self.types, *shape);
                    if !matches!(rank, 1 | 2) {
                        return Err(HostPrepDecline::UnsupportedTensorRank { tensor_def_id, rank });
                    }
                    let info =
                        CapturedTensorInfo { orig_local: binding.local, orig_ty: binding.ty, elem_id: *elem, rank };
                    info_map.insert(tensor_def_id, info);
                    captured.push((tensor_def_id, info));
                }

                for res in &plan.residuals {
                    if let Some(weight) = &res.weight {
                        match weight {
                            RowWeightTerm::Constant(c) => check_coeff_fits_acc(*c, accumulator_width)?,
                            RowWeightTerm::RowRead(read) => {
                                if read.rank != 1 {
                                    return Err(HostPrepDecline::UnsupportedTensorRank {
                                        tensor_def_id: read.tensor_def_id,
                                        rank: read.rank,
                                    });
                                }
                                let info = info_map
                                    .get(&read.tensor_def_id)
                                    .copied()
                                    .ok_or(HostPrepDecline::MissingCapturedTensor(read.tensor_def_id))?;
                                validate_row_read(read, info, request.descriptor, &extents_i64, self.types)?;
                            }
                        }
                    }
                    for atom in &res.constant_atoms {
                        check_coeff_fits_acc(atom.coeff, accumulator_width)?;
                        if let RowAtomSource::RowOnlyRead(read) = &atom.source {
                            if read.rank != 1 {
                                return Err(HostPrepDecline::UnsupportedTensorRank {
                                    tensor_def_id: read.tensor_def_id,
                                    rank: read.rank,
                                });
                            }
                            let info = info_map
                                .get(&read.tensor_def_id)
                                .copied()
                                .ok_or(HostPrepDecline::MissingCapturedTensor(read.tensor_def_id))?;
                            validate_row_read(read, info, request.descriptor, &extents_i64, self.types)?;
                        }
                    }
                    for atoms in res.axis_atoms.values() {
                        for atom in atoms {
                            check_coeff_fits_acc(atom.coeff, accumulator_width)?;
                            match &atom.source {
                                RowAtomSource::AxisRead(read) => {
                                    if read.rank != 2 {
                                        return Err(HostPrepDecline::UnsupportedTensorRank {
                                            tensor_def_id: read.tensor_def_id,
                                            rank: read.rank,
                                        });
                                    }
                                    let info = info_map
                                        .get(&read.tensor_def_id)
                                        .copied()
                                        .ok_or(HostPrepDecline::MissingCapturedTensor(read.tensor_def_id))?;
                                    validate_row_read(read, info, request.descriptor, &extents_i64, self.types)?;
                                }
                                RowAtomSource::AxisValue(ax_idx, _) => {
                                    let Some(&ext_i64) = extents_i64.get(*ax_idx) else {
                                        return Err(HostPrepDecline::UnsupportedAxisDecode(*ax_idx));
                                    };
                                    validate_axis_decode(self.types, request.descriptor, *ax_idx, ext_i64)?;
                                }
                                RowAtomSource::Constant | RowAtomSource::RowOnlyRead(_) => {}
                            }
                        }
                    }
                }
            }
        }

        Ok(ValidatedPlan {
            layout,
            cell_width,
            accumulator_width,
            backing_words_i64,
            scratch,
            captured,
            extents_i64,
            descriptor: request.descriptor,
            source: &request.source,
            proof: request.proof,
            span: request.span,
        })
    }

    pub(super) fn declare_prep_local(&mut self, ty: MirType, mutable: bool, span: Span) -> MirLocalId {
        let id = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id, name: None, ty, mutable, span });
        id
    }

    fn emit_snapshot_captured_tensors(
        &mut self,
        captured: &[(DefId, CapturedTensorInfo)],
        span: Span,
    ) -> FxHashMap<DefId, CapturedTensorSnapshot> {
        let mut snapshots = FxHashMap::default();
        for &(def_id, info) in captured {
            let snap_local = self.declare_prep_local(info.orig_ty, false, span);
            self.assign(
                MirPlace::local(snap_local),
                MirOperand::Place(MirPlace::local(info.orig_local)),
                info.orig_ty,
                span,
            );
            snapshots.insert(
                def_id,
                CapturedTensorSnapshot { local: snap_local, elem_id: info.elem_id, rank: info.rank },
            );
        }
        snapshots
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_eval_row_extent(
        &mut self,
        plan: &RowFactorPlan,
        dynamic_expr: Option<&HirExpression>,
        preflight: Option<&super::range_proof::DynamicPreflightGuard>,
        min_crossover_rows: Option<u64>,
        ready_local: MirLocalId,
        prep_exit_block: MirBlockId,
        scratch: ScratchTypes,
        span: Span,
    ) -> Result<MirLocalId, HostPrepDecline> {
        let row_count_local = self.declare_prep_local(scratch.int_ty, false, span);
        match plan.row_extent {
            RowExtentSpec::Static(n) => {
                let n_i64 = i64::try_from(n).map_err(|_| HostPrepDecline::BufferLengthOverflow)?;
                self.assign(
                    MirPlace::local(row_count_local),
                    MirOperand::Constant(MirConstant::Int(n_i64)),
                    scratch.int_ty,
                    span,
                );
            }
            RowExtentSpec::Dynamic { source_expr_id } => {
                let expr = dynamic_expr.ok_or(HostPrepDecline::MissingDynamicRowExtent(source_expr_id))?;
                let raw = self
                    .lower_expr_value(expr)
                    .ok_or(HostPrepDecline::MissingDynamicRowExtent(source_expr_id))?;
                if !self.current_is_open() {
                    return Err(HostPrepDecline::MissingDynamicRowExtent(source_expr_id));
                }
                let src_id = expr.ty.unwrap_or(scratch.int_id);
                let val = self.emit_widen_int_to(raw, src_id, scratch.int_id, span);
                self.assign(MirPlace::local(row_count_local), val, scratch.int_ty, span);

                // Check `row_count_local >= 0`.
                let nonneg = self.binary_temp(
                    MirBinOp::GtEq,
                    MirOperand::Place(MirPlace::local(row_count_local)),
                    MirOperand::Constant(MirConstant::Int(0)),
                    scratch.bool_ty,
                    span,
                );
                let ok_block = self.fresh_block(span);
                let fail_block = self.fresh_block(span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: nonneg, then_block: ok_block, else_block: fail_block },
                    span,
                );
                self.switch_to(fail_block);
                self.assign(
                    MirPlace::local(ready_local),
                    MirOperand::Constant(MirConstant::Bool(false)),
                    scratch.bool_ty,
                    span,
                );
                self.terminate_current(MirTerminatorKind::Goto(prep_exit_block), span);
                self.switch_to(ok_block);

                // Check `row_count_local >= min_crossover_rows` before preflight scans or `TensorCreate`.
                if let Some(min_r) = min_crossover_rows
                    && let Ok(min_r_i64) = i64::try_from(min_r)
                {
                    let meets_crossover = self.binary_temp(
                        MirBinOp::GtEq,
                        MirOperand::Place(MirPlace::local(row_count_local)),
                        MirOperand::Constant(MirConstant::Int(min_r_i64)),
                        scratch.bool_ty,
                        span,
                    );
                    let cross_ok_block = self.fresh_block(span);
                    let cross_fail_block = self.fresh_block(span);
                    self.terminate_current(
                        MirTerminatorKind::Branch {
                            condition: meets_crossover,
                            then_block: cross_ok_block,
                            else_block: cross_fail_block,
                        },
                        span,
                    );
                    self.switch_to(cross_fail_block);
                    self.assign(
                        MirPlace::local(ready_local),
                        MirOperand::Constant(MirConstant::Bool(false)),
                        scratch.bool_ty,
                        span,
                    );
                    self.terminate_current(MirTerminatorKind::Goto(prep_exit_block), span);
                    self.switch_to(cross_ok_block);
                }

                // Check `row_count_local <= guard.row_extent` when a dynamic preflight guard is active.
                if let Some(guard) = preflight
                    && let Ok(max_rows_i64) = i64::try_from(guard.row_extent)
                {
                    let within_rows = self.binary_temp(
                        MirBinOp::LtEq,
                        MirOperand::Place(MirPlace::local(row_count_local)),
                        MirOperand::Constant(MirConstant::Int(max_rows_i64)),
                        scratch.bool_ty,
                        span,
                    );
                    let row_ok_block = self.fresh_block(span);
                    let row_fail_block = self.fresh_block(span);
                    self.terminate_current(
                        MirTerminatorKind::Branch {
                            condition: within_rows,
                            then_block: row_ok_block,
                            else_block: row_fail_block,
                        },
                        span,
                    );
                    self.switch_to(row_fail_block);
                    self.assign(
                        MirPlace::local(ready_local),
                        MirOperand::Constant(MirConstant::Bool(false)),
                        scratch.bool_ty,
                        span,
                    );
                    self.terminate_current(MirTerminatorKind::Goto(prep_exit_block), span);
                    self.switch_to(row_ok_block);
                }
            }
        }
        Ok(row_count_local)
    }

    fn emit_query_tensor_shape_dims(
        &mut self,
        snap: CapturedTensorSnapshot,
        scratch: ScratchTypes,
        span: Span,
    ) -> Vec<MirOperand> {
        let shape_list = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorShape),
            vec![MirOperand::Place(MirPlace::local(snap.local))],
            scratch.int_array_ty,
            span,
        );
        let mut dims = Vec::with_capacity(snap.rank);
        for axis in 0..snap.rank {
            let axis_i64 = i64::try_from(axis).unwrap_or(0);
            let opt_dim = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Index),
                vec![shape_list.clone(), MirOperand::Constant(MirConstant::Int(axis_i64))],
                scratch.opt_int_ty,
                span,
            );
            let dim_val = self.assign_temp(
                MirValueKind::Option(MirOptionOp::Unwrap { value: opt_dim, mode: MirOptionUnwrapMode::Assume }),
                scratch.int_ty,
                span,
            );
            dims.push(dim_val);
        }
        dims
    }

    fn emit_branch_on_condition(&mut self, condition: MirOperand, fail_block: MirBlockId, span: Span) {
        let pass_block = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition, then_block: pass_block, else_block: fail_block },
            span,
        );
        self.switch_to(pass_block);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_check_read_pattern_extents(
        &mut self,
        pattern: ReadAccessPattern,
        dims: &[MirOperand],
        descriptor: &SpaceLoweringDescriptor,
        extents_i64: &[i64],
        row_count_local: MirLocalId,
        fail_block: MirBlockId,
        scratch: ScratchTypes,
        span: Span,
    ) -> Result<(), HostPrepDecline> {
        let row_limit = MirOperand::Place(MirPlace::local(row_count_local));
        let row_dim_ok =
            self.binary_temp(MirBinOp::GtEq, dims[pattern.row_dim].clone(), row_limit, scratch.bool_ty, span);
        self.emit_branch_on_condition(row_dim_ok, fail_block, span);

        if let Some((slot_dim, axis_index, mode)) = pattern.axis_slot {
            let ext_i64 = extents_i64[axis_index];
            match mode {
                RowAxisIndexMode::CoordinatePosition => {
                    let axis_dim_ok = self.binary_temp(
                        MirBinOp::GtEq,
                        dims[slot_dim].clone(),
                        MirOperand::Constant(MirConstant::Int(ext_i64)),
                        scratch.bool_ty,
                        span,
                    );
                    self.emit_branch_on_condition(axis_dim_ok, fail_block, span);
                }
                RowAxisIndexMode::AxisValue => {
                    let axis_spec = &descriptor.spec.axes[axis_index];
                    let dim_bound = dims[slot_dim].clone();
                    self.emit_for_loop(
                        MirOperand::Constant(MirConstant::Int(ext_i64)),
                        scratch,
                        span,
                        |builder, pos| {
                            let decoded = builder
                                .lower_space_axis_nested_at(axis_spec, pos, ext_i64, span)
                                .ok_or(HostPrepDecline::UnsupportedAxisDecode(axis_index))?;
                            let axis_coord = builder.emit_widen_int_to(decoded, axis_spec.ty, scratch.int_id, span);
                            let ge_zero = builder.binary_temp(
                                MirBinOp::GtEq,
                                axis_coord.clone(),
                                MirOperand::Constant(MirConstant::Int(0)),
                                scratch.bool_ty,
                                span,
                            );
                            let lt_dim =
                                builder.binary_temp(MirBinOp::Lt, axis_coord, dim_bound.clone(), scratch.bool_ty, span);
                            let in_bounds = builder.binary_temp(MirBinOp::And, ge_zero, lt_dim, scratch.bool_ty, span);
                            builder.emit_branch_on_condition(in_bounds, fail_block, span);
                            Ok(())
                        },
                    )?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_row_runtime_checks(
        &mut self,
        plan: &RowFactorPlan,
        preflight: Option<&super::range_proof::DynamicPreflightGuard>,
        descriptor: &SpaceLoweringDescriptor,
        extents_i64: &[i64],
        snapshots: &FxHashMap<DefId, CapturedTensorSnapshot>,
        row_count_local: MirLocalId,
        ready_local: MirLocalId,
        prep_exit_block: MirBlockId,
        scratch: ScratchTypes,
        span: Span,
    ) -> Result<(), HostPrepDecline> {
        if !self.current_is_open() {
            return Ok(());
        }

        // If `preflight` has any tensor with `provenance_safe_to_preflight == false`, decline immediately
        // before querying shapes or calling `TensorGet` / `TensorCreate`.
        if let Some(guard) = preflight
            && guard
                .input_guards
                .iter()
                .any(|g| !g.provenance_safe_to_preflight)
        {
            self.assign(
                MirPlace::local(ready_local),
                MirOperand::Constant(MirConstant::Bool(false)),
                scratch.bool_ty,
                span,
            );
            self.terminate_current(MirTerminatorKind::Goto(prep_exit_block), span);
            return Ok(());
        }

        // When `row_count_local == 0`, zero rows are read from any tensor; skip extent & preflight scans.
        let has_rows = self.binary_temp(
            MirBinOp::Gt,
            MirOperand::Place(MirPlace::local(row_count_local)),
            MirOperand::Constant(MirConstant::Int(0)),
            scratch.bool_ty,
            span,
        );
        let scan_block = self.fresh_block(span);
        let checks_done_block = self.fresh_block(span);
        let fail_block = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: has_rows, then_block: scan_block, else_block: checks_done_block },
            span,
        );

        self.switch_to(fail_block);
        self.assign(
            MirPlace::local(ready_local),
            MirOperand::Constant(MirConstant::Bool(false)),
            scratch.bool_ty,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(prep_exit_block), span);

        self.switch_to(scan_block);

        // Query TensorShape ONCE per captured tensor and validate all read-site extents BEFORE any TensorGet.
        let mut tensor_dims: FxHashMap<DefId, Vec<MirOperand>> = FxHashMap::default();
        let mut tensor_patterns: FxHashMap<DefId, Vec<ReadAccessPattern>> = FxHashMap::default();
        for (&def_id, &snap) in snapshots {
            let dims = self.emit_query_tensor_shape_dims(snap, scratch, span);
            let reads = collect_all_reads_for_tensor(plan, def_id);
            let patterns = distinct_read_patterns(&reads);
            for &pattern in &patterns {
                self.emit_check_read_pattern_extents(
                    pattern,
                    &dims,
                    descriptor,
                    extents_i64,
                    row_count_local,
                    fail_block,
                    scratch,
                    span,
                )?;
            }
            tensor_dims.insert(def_id, dims);
            tensor_patterns.insert(def_id, patterns);
        }

        // Preflight value-range scans across ALL distinct read patterns of each guarded tensor.
        if let Some(guard) = preflight {
            for input in &guard.input_guards {
                let Some(&snap) = snapshots.get(&input.tensor_def_id) else {
                    self.terminate_current(MirTerminatorKind::Goto(fail_block), span);
                    self.switch_to(checks_done_block);
                    return Ok(());
                };
                let patterns = tensor_patterns
                    .get(&input.tensor_def_id)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let dims = tensor_dims
                    .get(&input.tensor_def_id)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                self.emit_preflight_tensor_scan(
                    input,
                    snap,
                    patterns,
                    dims,
                    descriptor,
                    extents_i64,
                    row_count_local,
                    fail_block,
                    scratch,
                    span,
                )?;
            }
        }

        if self.current_is_open() {
            self.terminate_current(MirTerminatorKind::Goto(checks_done_block), span);
        }
        self.switch_to(checks_done_block);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_preflight_tensor_scan(
        &mut self,
        input: &DynamicInputBounds,
        snap: CapturedTensorSnapshot,
        patterns: &[ReadAccessPattern],
        dims: &[MirOperand],
        descriptor: &SpaceLoweringDescriptor,
        extents_i64: &[i64],
        row_count_local: MirLocalId,
        fail_block: MirBlockId,
        scratch: ScratchTypes,
        span: Span,
    ) -> Result<(), HostPrepDecline> {
        let row_limit = MirOperand::Place(MirPlace::local(row_count_local));
        if patterns.is_empty() {
            if snap.rank == 1 {
                if let Some(dim0) = dims.first() {
                    let dim_ok =
                        self.binary_temp(MirBinOp::GtEq, dim0.clone(), row_limit.clone(), scratch.bool_ty, span);
                    self.emit_branch_on_condition(dim_ok, fail_block, span);
                }
                self.emit_for_loop(row_limit, scratch, span, |builder, r| {
                    let val = builder
                        .emit_tensor_get_cell(snap, vec![r], span)
                        .ok_or(HostPrepDecline::MissingScratchType("host factor index array"))?;
                    builder.emit_bounds_branch(val, snap.elem_id, input, fail_block, scratch, span);
                    Ok(())
                })?;
                return Ok(());
            }
            if let (Some(dim0), Some(dim1)) = (dims.first(), dims.get(1)) {
                let dim_ok = self.binary_temp(MirBinOp::GtEq, dim0.clone(), row_limit.clone(), scratch.bool_ty, span);
                self.emit_branch_on_condition(dim_ok, fail_block, span);
                let axis_limit = dim1.clone();
                self.emit_for_loop(row_limit, scratch, span, |builder, r| {
                    builder.emit_for_loop(axis_limit, scratch, span, |builder, c| {
                        let val = builder
                            .emit_tensor_get_cell(snap, vec![r.clone(), c], span)
                            .ok_or(HostPrepDecline::MissingScratchType("host factor index array"))?;
                        builder.emit_bounds_branch(val, snap.elem_id, input, fail_block, scratch, span);
                        Ok(())
                    })
                })?;
            }
            return Ok(());
        }

        for &pattern in patterns {
            let Some((_, axis_index, mode)) = pattern.axis_slot else {
                self.emit_for_loop(row_limit.clone(), scratch, span, |builder, r| {
                    let val = builder
                        .emit_tensor_get_cell(snap, vec![r], span)
                        .ok_or(HostPrepDecline::MissingScratchType("host factor index array"))?;
                    builder.emit_bounds_branch(val, snap.elem_id, input, fail_block, scratch, span);
                    Ok(())
                })?;
                continue;
            };
            let ext_i64 = extents_i64[axis_index];
            let axis_limit = MirOperand::Constant(MirConstant::Int(ext_i64));
            let row_dim = pattern.row_dim;
            self.emit_for_loop(row_limit.clone(), scratch, span, |builder, r| {
                builder.emit_for_loop(axis_limit, scratch, span, |builder, pos| {
                    let axis_coord = match mode {
                        RowAxisIndexMode::AxisValue => {
                            let axis_spec = &descriptor.spec.axes[axis_index];
                            let decoded = builder
                                .lower_space_axis_nested_at(axis_spec, pos, ext_i64, span)
                                .ok_or(HostPrepDecline::UnsupportedAxisDecode(axis_index))?;
                            builder.emit_widen_int_to(decoded, axis_spec.ty, scratch.int_id, span)
                        }
                        RowAxisIndexMode::CoordinatePosition => pos,
                    };
                    let coords = if row_dim == 0 {
                        vec![r.clone(), axis_coord]
                    } else {
                        vec![axis_coord, r.clone()]
                    };
                    let val = builder
                        .emit_tensor_get_cell(snap, coords, span)
                        .ok_or(HostPrepDecline::MissingScratchType("host factor index array"))?;
                    builder.emit_bounds_branch(val, snap.elem_id, input, fail_block, scratch, span);
                    Ok(())
                })
            })?;
        }
        Ok(())
    }

    fn emit_bounds_branch(
        &mut self,
        val: MirOperand,
        elem_id: TypeId,
        input: &DynamicInputBounds,
        fail_block: MirBlockId,
        scratch: ScratchTypes,
        span: Span,
    ) {
        let lo = input.allowed_range.lo;
        let hi = input.allowed_range.hi;
        if lo > hi {
            self.terminate_current(MirTerminatorKind::Goto(fail_block), span);
            return;
        }
        let val_i64 = self.emit_widen_int_to(val, elem_id, scratch.int_id, span);
        if let (Ok(lo_i64), Ok(hi_i64)) = (i64::try_from(lo), i64::try_from(hi)) {
            let ge_lo = self.binary_temp(
                MirBinOp::GtEq,
                val_i64.clone(),
                MirOperand::Constant(MirConstant::Int(lo_i64)),
                scratch.bool_ty,
                span,
            );
            let le_hi = self.binary_temp(
                MirBinOp::LtEq,
                val_i64,
                MirOperand::Constant(MirConstant::Int(hi_i64)),
                scratch.bool_ty,
                span,
            );
            let ok = self.binary_temp(MirBinOp::And, ge_lo, le_hi, scratch.bool_ty, span);
            self.emit_branch_on_condition(ok, fail_block, span);
            return;
        }
        if hi < i128::from(i64::MIN) || lo > i128::from(i64::MAX) {
            self.terminate_current(MirTerminatorKind::Goto(fail_block), span);
            return;
        }
        if let Ok(lo_i64) = i64::try_from(lo) {
            let ge_lo = self.binary_temp(
                MirBinOp::GtEq,
                val_i64.clone(),
                MirOperand::Constant(MirConstant::Int(lo_i64)),
                scratch.bool_ty,
                span,
            );
            self.emit_branch_on_condition(ge_lo, fail_block, span);
        }
        if let Ok(hi_i64) = i64::try_from(hi) {
            let le_hi = self.binary_temp(
                MirBinOp::LtEq,
                val_i64,
                MirOperand::Constant(MirConstant::Int(hi_i64)),
                scratch.bool_ty,
                span,
            );
            self.emit_branch_on_condition(le_hi, fail_block, span);
        }
    }

    fn emit_fill_scalar_tables(
        &mut self,
        normalized: &NormalizedQuadratic,
        plan: &ValidatedPlan<'_>,
        buffer_local: MirLocalId,
        span: Span,
    ) -> Result<(), HostPrepDecline> {
        let scratch = plan.scratch;
        let acc_width = plan.accumulator_width;
        let acc_ty = scratch.acc_ty(acc_width)?;

        if normalized.constant != 0 {
            let const_op = self.emit_i128_const(normalized.constant, acc_width, scratch, span)?;
            let cell_idx = MirOperand::Constant(MirConstant::Int(
                i64::try_from(plan.layout.constant.offset_cells).map_err(|_| HostPrepDecline::BufferLengthOverflow)?,
            ));
            self.emit_write_factor_cell(buffer_local, cell_idx, const_op, plan.cell_width, acc_width, scratch, span)?;
        }

        for (&axis_index, term) in &normalized.unary {
            let Some(slice) = plan.layout.unary.get(&axis_index) else {
                continue;
            };
            let offset_i64 =
                i64::try_from(slice.slice.offset_cells).map_err(|_| HostPrepDecline::BufferLengthOverflow)?;
            let ext_i64 = plan.extents_i64[axis_index];
            let axis_spec = &plan.descriptor.spec.axes[axis_index];
            let sq_const = if term.square_coeff != 0 {
                Some(self.emit_i128_const(term.square_coeff, acc_width, scratch, span)?)
            } else {
                None
            };
            let lin_const = if term.linear_coeff != 0 {
                Some(self.emit_i128_const(term.linear_coeff, acc_width, scratch, span)?)
            } else {
                None
            };

            self.emit_for_loop(
                MirOperand::Constant(MirConstant::Int(ext_i64)),
                scratch,
                span,
                |builder, pos| {
                    let raw_x = builder
                        .lower_space_axis_nested_at(axis_spec, pos.clone(), ext_i64, span)
                        .ok_or(HostPrepDecline::UnsupportedAxisDecode(axis_index))?;
                    let acc_id = scratch.acc_id(acc_width)?;
                    let x = builder.emit_widen_int_to(raw_x, axis_spec.ty, acc_id, span);
                    let sq_part = sq_const.as_ref().map(|sq| {
                        let x2 = builder.binary_temp(MirBinOp::Mul, x.clone(), x.clone(), acc_ty, span);
                        builder.binary_temp(MirBinOp::Mul, sq.clone(), x2, acc_ty, span)
                    });
                    let lin_part = lin_const
                        .as_ref()
                        .map(|lin| builder.binary_temp(MirBinOp::Mul, lin.clone(), x, acc_ty, span));
                    let val = match (sq_part, lin_part) {
                        (Some(s), Some(l)) => builder.binary_temp(MirBinOp::Add, s, l, acc_ty, span),
                        (Some(s), None) => s,
                        (None, Some(l)) => l,
                        (None, None) => builder.emit_i128_const(0, acc_width, scratch, span)?,
                    };
                    let cell_idx = if offset_i64 == 0 {
                        pos
                    } else {
                        builder.binary_temp(
                            MirBinOp::Add,
                            MirOperand::Constant(MirConstant::Int(offset_i64)),
                            pos,
                            scratch.int_ty,
                            span,
                        )
                    };
                    builder.emit_write_factor_cell(
                        buffer_local,
                        cell_idx,
                        val,
                        plan.cell_width,
                        acc_width,
                        scratch,
                        span,
                    )
                },
            )?;
        }

        for (&(left, right), term) in &normalized.pairs {
            let Some(slice) = plan.layout.pairs.get(&(left, right)) else {
                continue;
            };
            let offset_i64 =
                i64::try_from(slice.slice.offset_cells).map_err(|_| HostPrepDecline::BufferLengthOverflow)?;
            let left_ext = plan.extents_i64[left];
            let right_ext = plan.extents_i64[right];
            let left_spec = &plan.descriptor.spec.axes[left];
            let right_spec = &plan.descriptor.spec.axes[right];
            let coeff_const = self.emit_i128_const(term.coeff, acc_width, scratch, span)?;

            self.emit_for_loop(
                MirOperand::Constant(MirConstant::Int(left_ext)),
                scratch,
                span,
                |builder, pl| {
                    let raw_xl = builder
                        .lower_space_axis_nested_at(left_spec, pl.clone(), left_ext, span)
                        .ok_or(HostPrepDecline::UnsupportedAxisDecode(left))?;
                    let acc_id = scratch.acc_id(acc_width)?;
                    let xl = builder.emit_widen_int_to(raw_xl, left_spec.ty, acc_id, span);
                    let row_base = builder.binary_temp(
                        MirBinOp::Mul,
                        pl,
                        MirOperand::Constant(MirConstant::Int(right_ext)),
                        scratch.int_ty,
                        span,
                    );
                    builder.emit_for_loop(
                        MirOperand::Constant(MirConstant::Int(right_ext)),
                        scratch,
                        span,
                        |builder, pr| {
                            let raw_xr = builder
                                .lower_space_axis_nested_at(right_spec, pr.clone(), right_ext, span)
                                .ok_or(HostPrepDecline::UnsupportedAxisDecode(right))?;
                            let xr = builder.emit_widen_int_to(raw_xr, right_spec.ty, acc_id, span);
                            // Match range_proof.rs & normalize.rs order: `prod = xl * xr`, then `coeff * prod`.
                            let prod = builder.binary_temp(MirBinOp::Mul, xl.clone(), xr, acc_ty, span);
                            let val = builder.binary_temp(MirBinOp::Mul, coeff_const.clone(), prod, acc_ty, span);
                            let local_idx =
                                builder.binary_temp(MirBinOp::Add, row_base.clone(), pr, scratch.int_ty, span);
                            let cell_idx = if offset_i64 == 0 {
                                local_idx
                            } else {
                                builder.binary_temp(
                                    MirBinOp::Add,
                                    MirOperand::Constant(MirConstant::Int(offset_i64)),
                                    local_idx,
                                    scratch.int_ty,
                                    span,
                                )
                            };
                            builder.emit_write_factor_cell(
                                buffer_local,
                                cell_idx,
                                val,
                                plan.cell_width,
                                acc_width,
                                scratch,
                                span,
                            )
                        },
                    )
                },
            )?;
        }

        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn emit_fill_row_sum_tables(
        &mut self,
        row_plan: &RowFactorPlan,
        plan: &ValidatedPlan<'_>,
        snapshots: &FxHashMap<DefId, CapturedTensorSnapshot>,
        row_count_local: MirLocalId,
        buffer_local: MirLocalId,
        span: Span,
    ) -> Result<(), HostPrepDecline> {
        let scratch = plan.scratch;
        let acc_width = plan.accumulator_width;
        let acc_ty = scratch.acc_ty(acc_width)?;
        let row_limit = MirOperand::Place(MirPlace::local(row_count_local));

        // 1. Constant cell `0`.
        let scalar_c = self.emit_i128_const(row_plan.constant_recipe.scalar_constant, acc_width, scratch, span)?;
        if row_plan.constant_recipe.residual_indices.is_empty() {
            if row_plan.constant_recipe.scalar_constant != 0 {
                let idx0 = MirOperand::Constant(MirConstant::Int(
                    i64::try_from(plan.layout.constant.offset_cells)
                        .map_err(|_| HostPrepDecline::BufferLengthOverflow)?,
                ));
                self.emit_write_factor_cell(buffer_local, idx0, scalar_c, plan.cell_width, acc_width, scratch, span)?;
            }
        } else {
            let acc_local = self.declare_prep_local(acc_ty, true, span);
            self.assign(MirPlace::local(acc_local), scalar_c, acc_ty, span);
            self.emit_for_loop(row_limit.clone(), scratch, span, |builder, r| {
                for &res_idx in &row_plan.constant_recipe.residual_indices {
                    let res = &row_plan.residuals[res_idx];
                    let w = builder.emit_eval_row_weight(
                        res.weight.as_ref(),
                        r.clone(),
                        snapshots,
                        acc_width,
                        scratch,
                        span,
                    )?;
                    let c = builder.emit_eval_constant_atoms(
                        &res.constant_atoms,
                        r.clone(),
                        snapshots,
                        acc_width,
                        scratch,
                        span,
                    )?;
                    let c_sq = builder.binary_temp(MirBinOp::Mul, c.clone(), c, acc_ty, span);
                    let contrib = match w {
                        Some(w_op) => builder.binary_temp(MirBinOp::Mul, w_op, c_sq, acc_ty, span),
                        None => c_sq,
                    };
                    let sum = builder.binary_temp(
                        MirBinOp::Add,
                        MirOperand::Place(MirPlace::local(acc_local)),
                        contrib,
                        acc_ty,
                        span,
                    );
                    builder.assign(MirPlace::local(acc_local), sum, acc_ty, span);
                }
                Ok(())
            })?;
            let idx0 = MirOperand::Constant(MirConstant::Int(
                i64::try_from(plan.layout.constant.offset_cells).map_err(|_| HostPrepDecline::BufferLengthOverflow)?,
            ));
            self.emit_write_factor_cell(
                buffer_local,
                idx0,
                MirOperand::Place(MirPlace::local(acc_local)),
                plan.cell_width,
                acc_width,
                scratch,
                span,
            )?;
        }

        // 2. Unary factor slices.
        for (&axis_index, recipe) in &row_plan.unary_recipes {
            let Some(slice) = plan.layout.unary.get(&axis_index) else {
                continue;
            };
            let offset_i64 =
                i64::try_from(slice.slice.offset_cells).map_err(|_| HostPrepDecline::BufferLengthOverflow)?;
            let ext_i64 = plan.extents_i64[axis_index];

            self.emit_for_loop(
                MirOperand::Constant(MirConstant::Int(ext_i64)),
                scratch,
                span,
                |builder, pos| {
                    let acc_local = builder.declare_prep_local(acc_ty, true, span);
                    let zero_acc = builder.emit_i128_const(0, acc_width, scratch, span)?;
                    builder.assign(MirPlace::local(acc_local), zero_acc, acc_ty, span);

                    builder.emit_for_loop(row_limit.clone(), scratch, span, |builder, r| {
                        for &res_idx in &recipe.residual_indices {
                            let res = &row_plan.residuals[res_idx];
                            let Some(atoms) = res.axis_atoms.get(&axis_index) else {
                                continue;
                            };
                            let w = builder.emit_eval_row_weight(
                                res.weight.as_ref(),
                                r.clone(),
                                snapshots,
                                acc_width,
                                scratch,
                                span,
                            )?;
                            let u = builder.emit_eval_axis_atoms(
                                atoms,
                                r.clone(),
                                pos.clone(),
                                plan.descriptor,
                                ext_i64,
                                snapshots,
                                acc_width,
                                scratch,
                                span,
                            )?;
                            let u_sq = builder.binary_temp(MirBinOp::Mul, u.clone(), u.clone(), acc_ty, span);
                            let inner = if res.constant_atoms.is_empty() {
                                u_sq
                            } else {
                                let c = builder.emit_eval_constant_atoms(
                                    &res.constant_atoms,
                                    r.clone(),
                                    snapshots,
                                    acc_width,
                                    scratch,
                                    span,
                                )?;
                                let two = builder.emit_i128_const(2, acc_width, scratch, span)?;
                                let two_c = builder.binary_temp(MirBinOp::Mul, two, c, acc_ty, span);
                                let two_c_u = builder.binary_temp(MirBinOp::Mul, two_c, u, acc_ty, span);
                                builder.binary_temp(MirBinOp::Add, u_sq, two_c_u, acc_ty, span)
                            };
                            let contrib = match w {
                                Some(w_op) => builder.binary_temp(MirBinOp::Mul, w_op, inner, acc_ty, span),
                                None => inner,
                            };
                            let sum = builder.binary_temp(
                                MirBinOp::Add,
                                MirOperand::Place(MirPlace::local(acc_local)),
                                contrib,
                                acc_ty,
                                span,
                            );
                            builder.assign(MirPlace::local(acc_local), sum, acc_ty, span);
                        }
                        Ok(())
                    })?;

                    let cell_idx = if offset_i64 == 0 {
                        pos
                    } else {
                        builder.binary_temp(
                            MirBinOp::Add,
                            MirOperand::Constant(MirConstant::Int(offset_i64)),
                            pos,
                            scratch.int_ty,
                            span,
                        )
                    };
                    builder.emit_write_factor_cell(
                        buffer_local,
                        cell_idx,
                        MirOperand::Place(MirPlace::local(acc_local)),
                        plan.cell_width,
                        acc_width,
                        scratch,
                        span,
                    )
                },
            )?;
        }

        // 3. Pairwise factor slices.
        for (&(left, right), recipe) in &row_plan.pair_recipes {
            let Some(slice) = plan.layout.pairs.get(&(left, right)) else {
                continue;
            };
            let offset_i64 =
                i64::try_from(slice.slice.offset_cells).map_err(|_| HostPrepDecline::BufferLengthOverflow)?;
            let left_ext = plan.extents_i64[left];
            let right_ext = plan.extents_i64[right];

            self.emit_for_loop(
                MirOperand::Constant(MirConstant::Int(left_ext)),
                scratch,
                span,
                |builder, pl| {
                    let row_base = builder.binary_temp(
                        MirBinOp::Mul,
                        pl.clone(),
                        MirOperand::Constant(MirConstant::Int(right_ext)),
                        scratch.int_ty,
                        span,
                    );
                    builder.emit_for_loop(
                        MirOperand::Constant(MirConstant::Int(right_ext)),
                        scratch,
                        span,
                        |builder, pr| {
                            let acc_local = builder.declare_prep_local(acc_ty, true, span);
                            let zero_acc = builder.emit_i128_const(0, acc_width, scratch, span)?;
                            builder.assign(MirPlace::local(acc_local), zero_acc, acc_ty, span);

                            builder.emit_for_loop(row_limit.clone(), scratch, span, |builder, r| {
                                for &res_idx in &recipe.residual_indices {
                                    let res = &row_plan.residuals[res_idx];
                                    let Some(left_atoms) = res.axis_atoms.get(&left) else {
                                        continue;
                                    };
                                    let Some(right_atoms) = res.axis_atoms.get(&right) else {
                                        continue;
                                    };
                                    let w = builder.emit_eval_row_weight(
                                        res.weight.as_ref(),
                                        r.clone(),
                                        snapshots,
                                        acc_width,
                                        scratch,
                                        span,
                                    )?;
                                    let ul = builder.emit_eval_axis_atoms(
                                        left_atoms,
                                        r.clone(),
                                        pl.clone(),
                                        plan.descriptor,
                                        left_ext,
                                        snapshots,
                                        acc_width,
                                        scratch,
                                        span,
                                    )?;
                                    let ur = builder.emit_eval_axis_atoms(
                                        right_atoms,
                                        r.clone(),
                                        pr.clone(),
                                        plan.descriptor,
                                        right_ext,
                                        snapshots,
                                        acc_width,
                                        scratch,
                                        span,
                                    )?;
                                    let prod = builder.binary_temp(MirBinOp::Mul, ul, ur, acc_ty, span);
                                    let two = builder.emit_i128_const(2, acc_width, scratch, span)?;
                                    let two_prod = builder.binary_temp(MirBinOp::Mul, two, prod, acc_ty, span);
                                    let contrib = match w {
                                        Some(w_op) => builder.binary_temp(MirBinOp::Mul, w_op, two_prod, acc_ty, span),
                                        None => two_prod,
                                    };
                                    let sum = builder.binary_temp(
                                        MirBinOp::Add,
                                        MirOperand::Place(MirPlace::local(acc_local)),
                                        contrib,
                                        acc_ty,
                                        span,
                                    );
                                    builder.assign(MirPlace::local(acc_local), sum, acc_ty, span);
                                }
                                Ok(())
                            })?;

                            let local_idx =
                                builder.binary_temp(MirBinOp::Add, row_base.clone(), pr, scratch.int_ty, span);
                            let cell_idx = if offset_i64 == 0 {
                                local_idx
                            } else {
                                builder.binary_temp(
                                    MirBinOp::Add,
                                    MirOperand::Constant(MirConstant::Int(offset_i64)),
                                    local_idx,
                                    scratch.int_ty,
                                    span,
                                )
                            };
                            builder.emit_write_factor_cell(
                                buffer_local,
                                cell_idx,
                                MirOperand::Place(MirPlace::local(acc_local)),
                                plan.cell_width,
                                acc_width,
                                scratch,
                                span,
                            )
                        },
                    )
                },
            )?;
        }

        Ok(())
    }

    fn emit_eval_row_weight(
        &mut self,
        weight: Option<&RowWeightTerm>,
        row_idx: MirOperand,
        snapshots: &FxHashMap<DefId, CapturedTensorSnapshot>,
        acc_width: ProvenIntWidth,
        scratch: ScratchTypes,
        span: Span,
    ) -> Result<Option<MirOperand>, HostPrepDecline> {
        match weight {
            None => Ok(None),
            Some(RowWeightTerm::Constant(c)) => {
                if *c == 1 {
                    Ok(None)
                } else {
                    Ok(Some(self.emit_i128_const(*c, acc_width, scratch, span)?))
                }
            }
            Some(RowWeightTerm::RowRead(read)) => {
                let &snap = snapshots
                    .get(&read.tensor_def_id)
                    .ok_or(HostPrepDecline::MissingCapturedTensor(read.tensor_def_id))?;
                let raw = self
                    .emit_tensor_get_cell(snap, vec![row_idx], span)
                    .ok_or(HostPrepDecline::MissingScratchType("host factor index array"))?;
                let acc_id = scratch.acc_id(acc_width)?;
                Ok(Some(self.emit_widen_int_to(raw, snap.elem_id, acc_id, span)))
            }
        }
    }

    fn emit_eval_constant_atoms(
        &mut self,
        atoms: &[super::row_factors::RowAffineAtom],
        row_idx: MirOperand,
        snapshots: &FxHashMap<DefId, CapturedTensorSnapshot>,
        acc_width: ProvenIntWidth,
        scratch: ScratchTypes,
        span: Span,
    ) -> Result<MirOperand, HostPrepDecline> {
        let acc_id = scratch.acc_id(acc_width)?;
        let acc_ty = MirType::semantic(acc_id);
        let mut total: Option<MirOperand> = None;
        for atom in atoms {
            if atom.coeff == 0 {
                continue;
            }
            let term = match &atom.source {
                RowAtomSource::Constant => self.emit_i128_const(atom.coeff, acc_width, scratch, span)?,
                RowAtomSource::RowOnlyRead(read) => {
                    let &snap = snapshots
                        .get(&read.tensor_def_id)
                        .ok_or(HostPrepDecline::MissingCapturedTensor(read.tensor_def_id))?;
                    let raw = self
                        .emit_tensor_get_cell(snap, vec![row_idx.clone()], span)
                        .ok_or(HostPrepDecline::MissingScratchType("host factor index array"))?;
                    let widened = self.emit_widen_int_to(raw, snap.elem_id, acc_id, span);
                    if atom.coeff == 1 {
                        widened
                    } else {
                        let c = self.emit_i128_const(atom.coeff, acc_width, scratch, span)?;
                        self.binary_temp(MirBinOp::Mul, c, widened, acc_ty, span)
                    }
                }
                RowAtomSource::AxisRead(_) | RowAtomSource::AxisValue(_, _) => {
                    return Err(HostPrepDecline::UnsupportedWidth);
                }
            };
            total = Some(match total {
                None => term,
                Some(prev) => self.binary_temp(MirBinOp::Add, prev, term, acc_ty, span),
            });
        }
        match total {
            Some(op) => Ok(op),
            None => self.emit_i128_const(0, acc_width, scratch, span),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_eval_axis_atoms(
        &mut self,
        atoms: &[super::row_factors::RowAffineAtom],
        row_idx: MirOperand,
        pos_idx: MirOperand,
        descriptor: &SpaceLoweringDescriptor,
        extent_i64: i64,
        snapshots: &FxHashMap<DefId, CapturedTensorSnapshot>,
        acc_width: ProvenIntWidth,
        scratch: ScratchTypes,
        span: Span,
    ) -> Result<MirOperand, HostPrepDecline> {
        let acc_id = scratch.acc_id(acc_width)?;
        let acc_ty = MirType::semantic(acc_id);
        let mut total: Option<MirOperand> = None;
        for atom in atoms {
            if atom.coeff == 0 {
                continue;
            }
            let base = match &atom.source {
                RowAtomSource::AxisRead(read) => {
                    let slot = read
                        .axis_slot
                        .ok_or(HostPrepDecline::UnsupportedTensorRank {
                            tensor_def_id: read.tensor_def_id,
                            rank: read.rank,
                        })?;
                    let &snap = snapshots
                        .get(&read.tensor_def_id)
                        .ok_or(HostPrepDecline::MissingCapturedTensor(read.tensor_def_id))?;
                    let axis_coord = match slot.mode {
                        RowAxisIndexMode::CoordinatePosition => pos_idx.clone(),
                        RowAxisIndexMode::AxisValue => {
                            let axis_spec = &descriptor.spec.axes[slot.axis_index];
                            let decoded = self
                                .lower_space_axis_nested_at(axis_spec, pos_idx.clone(), extent_i64, span)
                                .ok_or(HostPrepDecline::UnsupportedAxisDecode(slot.axis_index))?;
                            self.emit_widen_int_to(decoded, axis_spec.ty, scratch.int_id, span)
                        }
                    };
                    let coords = if read.row_dim == 0 {
                        vec![row_idx.clone(), axis_coord]
                    } else {
                        vec![axis_coord, row_idx.clone()]
                    };
                    let raw = self
                        .emit_tensor_get_cell(snap, coords, span)
                        .ok_or(HostPrepDecline::MissingScratchType("host factor index array"))?;
                    self.emit_widen_int_to(raw, snap.elem_id, acc_id, span)
                }
                RowAtomSource::AxisValue(ax_idx, _) => {
                    let axis_spec = &descriptor.spec.axes[*ax_idx];
                    let decoded = self
                        .lower_space_axis_nested_at(axis_spec, pos_idx.clone(), extent_i64, span)
                        .ok_or(HostPrepDecline::UnsupportedAxisDecode(*ax_idx))?;
                    self.emit_widen_int_to(decoded, axis_spec.ty, acc_id, span)
                }
                RowAtomSource::Constant | RowAtomSource::RowOnlyRead(_) => {
                    return Err(HostPrepDecline::UnsupportedWidth);
                }
            };
            let term = if atom.coeff == 1 {
                base
            } else {
                let c = self.emit_i128_const(atom.coeff, acc_width, scratch, span)?;
                self.binary_temp(MirBinOp::Mul, c, base, acc_ty, span)
            };
            total = Some(match total {
                None => term,
                Some(prev) => self.binary_temp(MirBinOp::Add, prev, term, acc_ty, span),
            });
        }
        match total {
            Some(op) => Ok(op),
            None => self.emit_i128_const(0, acc_width, scratch, span),
        }
    }

    fn emit_tensor_get_cell(
        &mut self,
        snap: CapturedTensorSnapshot,
        coords: Vec<MirOperand>,
        span: Span,
    ) -> Option<MirOperand> {
        let idx_list = self.scan_index_list(coords, span)?;
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorGet),
            vec![MirOperand::Place(MirPlace::local(snap.local)), idx_list],
            MirType::semantic(snap.elem_id),
            span,
        ))
    }

    fn emit_for_loop(
        &mut self,
        limit: MirOperand,
        scratch: ScratchTypes,
        span: Span,
        body: impl FnOnce(&mut Self, MirOperand) -> Result<(), HostPrepDecline>,
    ) -> Result<(), HostPrepDecline> {
        let cursor = self.declare_prep_local(scratch.int_ty, true, span);
        let head = self.fresh_block(span);
        let step = self.fresh_block(span);
        let done = self.fresh_block(span);

        self.assign(
            MirPlace::local(cursor),
            MirOperand::Constant(MirConstant::Int(0)),
            scratch.int_ty,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(head), span);

        self.switch_to(head);
        let cur = MirOperand::Place(MirPlace::local(cursor));
        let cond = self.binary_temp(MirBinOp::Lt, cur.clone(), limit, scratch.bool_ty, span);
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

    pub(super) fn emit_convert(
        &mut self,
        operand: MirOperand,
        src_id: TypeId,
        dst_id: TypeId,
        span: Span,
    ) -> MirOperand {
        if self.types.equals(src_id, dst_id) {
            return operand;
        }
        let dst_ty = MirType::semantic(dst_id);
        self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: MirType::semantic(src_id),
                target_ty: dst_ty,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![operand],
            dst_ty,
            span,
        )
    }

    fn emit_widen_int_to(&mut self, operand: MirOperand, src_id: TypeId, dst_id: TypeId, span: Span) -> MirOperand {
        self.emit_convert(operand, src_id, dst_id, span)
    }

    fn emit_i128_const(
        &mut self,
        value: i128,
        acc_width: ProvenIntWidth,
        scratch: ScratchTypes,
        span: Span,
    ) -> Result<MirOperand, HostPrepDecline> {
        if acc_width != ProvenIntWidth::I128 {
            let v = i64::try_from(value).map_err(|_| HostPrepDecline::UnsupportedWidth)?;
            return Ok(MirOperand::Constant(MirConstant::Int(v)));
        }
        let i128_id = scratch.i128_id.ok_or(HostPrepDecline::UnsupportedWidth)?;
        if let Ok(v) = i64::try_from(value) {
            return Ok(self.emit_convert(MirOperand::Constant(MirConstant::Int(v)), scratch.int_id, i128_id, span));
        }
        let lo = (value as u64).cast_signed();
        let hi = i64::try_from(value >> 64).map_err(|_| HostPrepDecline::UnsupportedWidth)?;
        Ok(self.emit_recombine_i64_pair(
            MirOperand::Constant(MirConstant::Int(lo)),
            MirOperand::Constant(MirConstant::Int(hi)),
            scratch.int_id,
            i128_id,
            span,
        ))
    }

    pub(super) fn emit_recombine_i64_pair(
        &mut self,
        lo: MirOperand,
        hi: MirOperand,
        int_id: TypeId,
        i128_id: TypeId,
        span: Span,
    ) -> MirOperand {
        let i128_ty = MirType::semantic(i128_id);
        let lo_wide = self.emit_convert(lo, int_id, i128_id, span);
        let one_wide = self.emit_convert(MirOperand::Constant(MirConstant::Int(1)), int_id, i128_id, span);
        let two_64 = self.binary_temp(
            MirBinOp::Shl,
            one_wide.clone(),
            MirOperand::Constant(MirConstant::Int(64)),
            i128_ty,
            span,
        );
        let mask_64 = self.binary_temp(MirBinOp::Sub, two_64, one_wide, i128_ty, span);
        let lo_masked = self.binary_temp(MirBinOp::BitAnd, lo_wide, mask_64, i128_ty, span);

        let hi_wide = self.emit_convert(hi, int_id, i128_id, span);
        let hi_shifted = self.binary_temp(
            MirBinOp::Shl,
            hi_wide,
            MirOperand::Constant(MirConstant::Int(64)),
            i128_ty,
            span,
        );
        self.binary_temp(MirBinOp::Add, lo_masked, hi_shifted, i128_ty, span)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_write_factor_cell(
        &mut self,
        buffer_local: MirLocalId,
        cell_index: MirOperand,
        value: MirOperand,
        cell_width: ProvenIntWidth,
        acc_width: ProvenIntWidth,
        scratch: ScratchTypes,
        span: Span,
    ) -> Result<(), HostPrepDecline> {
        let buffer = MirOperand::Place(MirPlace::local(buffer_local));
        if cell_width != ProvenIntWidth::I128 {
            let stored = match acc_width {
                ProvenIntWidth::I32 | ProvenIntWidth::I64 => value,
                ProvenIntWidth::I128 => {
                    let i128_id = scratch.i128_id.ok_or(HostPrepDecline::UnsupportedWidth)?;
                    self.emit_convert(value, i128_id, scratch.int_id, span)
                }
            };
            let idx = self
                .scan_index_list(vec![cell_index], span)
                .ok_or(HostPrepDecline::MissingScratchType("host factor index array"))?;
            self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                vec![buffer, idx, stored],
                scratch.void_ty,
                span,
            );
            return Ok(());
        }

        let i128_id = scratch.i128_id.ok_or(HostPrepDecline::UnsupportedWidth)?;
        let i128_ty = MirType::semantic(i128_id);
        let mod_i64_id = scratch
            .mod_i64_id
            .ok_or(HostPrepDecline::UnsupportedWidth)?;
        let wide_val = if acc_width == ProvenIntWidth::I128 {
            value
        } else {
            self.emit_convert(value, scratch.int_id, i128_id, span)
        };
        let wide_val = if matches!(wide_val, MirOperand::Value(_)) {
            self.assign_temp(MirValueKind::Operand(wide_val), i128_ty, span)
        } else {
            wide_val
        };
        let cell_index = if matches!(cell_index, MirOperand::Value(_)) {
            self.assign_temp(MirValueKind::Operand(cell_index), scratch.int_ty, span)
        } else {
            cell_index
        };

        let lo_mod = self.emit_convert(wide_val.clone(), i128_id, mod_i64_id, span);
        let lo_i64 = self.emit_convert(lo_mod, mod_i64_id, scratch.int_id, span);
        let shifted = self.binary_temp(
            MirBinOp::Shr,
            wide_val,
            MirOperand::Constant(MirConstant::Int(64)),
            i128_ty,
            span,
        );
        let hi_i64 = self.emit_convert(shifted, i128_id, scratch.int_id, span);

        let word_base = self.binary_temp(
            MirBinOp::Mul,
            cell_index,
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
            .ok_or(HostPrepDecline::MissingScratchType("host factor index array"))?;
        self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorSet),
            vec![buffer.clone(), idx_lo, lo_i64],
            scratch.void_ty,
            span,
        );
        let idx_hi = self
            .scan_index_list(vec![word_hi], span)
            .ok_or(HostPrepDecline::MissingScratchType("host factor index array"))?;
        self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorSet),
            vec![buffer, idx_hi, hi_i64],
            scratch.void_ty,
            span,
        );
        Ok(())
    }

    /// Emit read-only MIR loading logical cell `cell_index` from `tables.buffer_local`
    /// and widening to `tables.accumulator_width`. Never emits `TensorSet` or `TensorCreate`.
    #[allow(dead_code)] // Consumed by Phase 3.2 folding and tests.
    pub(in crate::lower) fn emit_read_factor_cell(
        &mut self,
        tables: &PreparedHostFactorTables,
        cell_index: MirOperand,
        span: Span,
    ) -> Option<MirOperand> {
        let int_id = self.types.primitive(Primitive::Int);
        let int_ty = MirType::semantic(int_id);
        let buffer = MirOperand::Place(MirPlace::local(tables.buffer_local));

        if tables.cell_width != ProvenIntWidth::I128 {
            let idx = self.scan_index_list(vec![cell_index], span)?;
            let raw = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![buffer, idx],
                int_ty,
                span,
            );
            if tables.accumulator_width == ProvenIntWidth::I128 {
                let i128_id = self
                    .types
                    .find_sized_numeric(Primitive::Int, NumericWidth::SignedBits(128))?;
                return Some(self.emit_convert(raw, int_id, i128_id, span));
            }
            return Some(raw);
        }

        let i128_id = self
            .types
            .find_sized_numeric(Primitive::Int, NumericWidth::SignedBits(128))?;
        let cell_index = if matches!(cell_index, MirOperand::Value(_)) {
            self.assign_temp(MirValueKind::Operand(cell_index), int_ty, span)
        } else {
            cell_index
        };
        let word_base = self.binary_temp(
            MirBinOp::Mul,
            cell_index,
            MirOperand::Constant(MirConstant::Int(2)),
            int_ty,
            span,
        );
        let word_hi = self.binary_temp(
            MirBinOp::Add,
            word_base.clone(),
            MirOperand::Constant(MirConstant::Int(1)),
            int_ty,
            span,
        );
        let idx_lo = self.scan_index_list(vec![word_base], span)?;
        let lo = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorGet),
            vec![buffer.clone(), idx_lo],
            int_ty,
            span,
        );
        let idx_hi = self.scan_index_list(vec![word_hi], span)?;
        let hi = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorGet),
            vec![buffer, idx_hi],
            int_ty,
            span,
        );
        Some(self.emit_recombine_i64_pair(lo, hi, int_id, i128_id, span))
    }

    /// Emit read-only MIR loading the prepared constant factor cell at `tables.accumulator_width`.
    #[allow(dead_code)] // Consumed by Phase 3.2 folding and tests.
    pub(in crate::lower) fn emit_read_constant_factor(
        &mut self,
        tables: &PreparedHostFactorTables,
        span: Span,
    ) -> Option<MirOperand> {
        let offset = i64::try_from(tables.layout.constant.offset_cells).ok()?;
        self.emit_read_factor_cell(tables, MirOperand::Constant(MirConstant::Int(offset)), span)
    }

    /// Emit read-only MIR loading the unary factor cell for `(axis_index, pos)` at `tables.accumulator_width`.
    #[allow(dead_code)] // Consumed by Phase 3.2 folding and tests.
    pub(in crate::lower) fn emit_read_unary_factor(
        &mut self,
        tables: &PreparedHostFactorTables,
        axis_index: usize,
        pos: MirOperand,
        span: Span,
    ) -> Option<MirOperand> {
        let int_id = self.types.primitive(Primitive::Int);
        let int_ty = MirType::semantic(int_id);
        let Some(slice) = tables.layout.unary.get(&axis_index) else {
            return self.emit_zero_at_width(tables.accumulator_width, span);
        };
        let offset = i64::try_from(slice.slice.offset_cells).ok()?;
        let cell_idx = if offset == 0 {
            pos
        } else {
            self.binary_temp(MirBinOp::Add, MirOperand::Constant(MirConstant::Int(offset)), pos, int_ty, span)
        };
        self.emit_read_factor_cell(tables, cell_idx, span)
    }

    /// Emit read-only MIR loading the canonical pair factor cell for `(left_axis, left_pos)` and
    /// `(right_axis, right_pos)` at `tables.accumulator_width`.
    #[allow(dead_code)] // Consumed by Phase 3.2 folding and tests.
    pub(in crate::lower) fn emit_read_pair_factor(
        &mut self,
        tables: &PreparedHostFactorTables,
        left_axis: usize,
        right_axis: usize,
        left_pos: MirOperand,
        right_pos: MirOperand,
        span: Span,
    ) -> Option<MirOperand> {
        if left_axis == right_axis {
            return None;
        }
        let (canon_l, pl, canon_r, pr) = if left_axis < right_axis {
            (left_axis, left_pos, right_axis, right_pos)
        } else {
            (right_axis, right_pos, left_axis, left_pos)
        };
        let Some(slice) = tables.layout.pairs.get(&(canon_l, canon_r)) else {
            return self.emit_zero_at_width(tables.accumulator_width, span);
        };
        let int_id = self.types.primitive(Primitive::Int);
        let int_ty = MirType::semantic(int_id);
        let offset = i64::try_from(slice.slice.offset_cells).ok()?;
        let right_ext = i64::try_from(slice.right_extent).ok()?;
        let row = self.binary_temp(
            MirBinOp::Mul,
            pl,
            MirOperand::Constant(MirConstant::Int(right_ext)),
            int_ty,
            span,
        );
        let local_idx = self.binary_temp(MirBinOp::Add, row, pr, int_ty, span);
        let cell_idx = if offset == 0 {
            local_idx
        } else {
            self.binary_temp(
                MirBinOp::Add,
                MirOperand::Constant(MirConstant::Int(offset)),
                local_idx,
                int_ty,
                span,
            )
        };
        self.emit_read_factor_cell(tables, cell_idx, span)
    }

    fn emit_zero_at_width(&mut self, width: ProvenIntWidth, span: Span) -> Option<MirOperand> {
        let int_id = self.types.primitive(Primitive::Int);
        if width != ProvenIntWidth::I128 {
            return Some(MirOperand::Constant(MirConstant::Int(0)));
        }
        let i128_id = self
            .types
            .find_sized_numeric(Primitive::Int, NumericWidth::SignedBits(128))?;
        Some(self.emit_convert(MirOperand::Constant(MirConstant::Int(0)), int_id, i128_id, span))
    }
}
