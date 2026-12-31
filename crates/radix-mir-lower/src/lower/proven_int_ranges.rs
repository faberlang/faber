//! Proven integer interval collection and fail-closed soundness filtering for MIR lowering.
//!
//! Converts in-memory `ExactRange` facts retained by semantic typechecking on
//! `ShapeObligationTable.{exact_host_exprs, exact_host_locals}` into `MirIntRange`
//! entries attached to `MirValidationContext::proven_int_ranges`.
//!
//! Soundness invariants (all fail-closed):
//! - Only immutable locals (`!local.mutable`) written at most once, never projected-written,
//!   and never passed as a `MutRef` (or to an unknown/indirect callee) are retained.
//! - Only single-definition `MirTempId`s (exactly one write across all blocks, no conflicting
//!   interval observations, never projected-written or passed as `MutRef`/unknown callee) are
//!   retained.
//! - Branch-refined `Path` reads whose interval is strictly tighter than the local's
//!   whole-function interval (or that read a mutable/unrecorded local tighter than its carrier
//!   width) materialize a fresh temp copy so branch-local bounds never leak outside their branch.

use super::{
    DefId, FunctionBuilder, FxHashMap, FxHashSet, HirExpression, MirCallee, MirCollectionOp, MirFunction,
    MirFunctionId, MirIntrinsic, MirLocalId, MirOperand, MirOptionChainLink, MirOptionOp, MirParamMode, MirPlace,
    MirPlaceBase, MirProgram, MirRuntimeCall, MirStatement, MirStatementKind, MirTempId, MirTerminatorKind, MirValue,
    MirValueKind, NumericWidth, Primitive, RuntimeSizeBinding, ShapeRelation, Type, TypeId, TypeTable,
};
use radix_mir::{MirAtomicOp, MirFunctionIntRanges, MirHostLaneCaptureMode, MirHostLaneLaunch, MirIntRange};
use radix_types::numeric_range::ExactRange;

/// Pre-analyzed shape obligations, proven-index facts, and exact host integer intervals
/// shared across all bodies in a module.
#[derive(Clone, Default)]
pub(in crate::lower) struct ShapeLoweringFacts {
    pub(in crate::lower) calls: FxHashMap<radix_hir::HirId, Vec<ShapeRelation>>,
    pub(in crate::lower) functions: FxHashMap<DefId, Vec<ShapeRelation>>,
    pub(in crate::lower) call_size_bindings: FxHashMap<radix_hir::HirId, Vec<RuntimeSizeBinding>>,
    pub(in crate::lower) stores: FxHashMap<radix_hir::HirId, Vec<ShapeRelation>>,
    /// Index accesses the checker proved in range: lowered as [`MirProjection::ProvenIndex`].
    /// Absent means checked.
    pub(in crate::lower) proven_indexes: FxHashSet<radix_hir::HirId>,
    /// `sectio`/`slice` calls the checker proved in range: lowered directly without a checked helper.
    pub(in crate::lower) proven_slices: FxHashSet<radix_hir::HirId>,
    /// `apud`/`at` calls the checker proved in range: lowered directly without a checked helper.
    pub(in crate::lower) proven_ats: FxHashSet<radix_hir::HirId>,
    /// Text `sectio`/`slice` calls whose end argument is `s.length()` on the same unmodified binding.
    pub(in crate::lower) suffix_slices: FxHashSet<radix_hir::HirId>,
    pub(in crate::lower) function_size_bindings: FxHashMap<DefId, Vec<RuntimeSizeBinding>>,
    /// In-memory exact host expression intervals retained by semantic typechecking.
    pub(in crate::lower) exact_host_exprs: FxHashMap<radix_hir::HirId, ExactRange>,
    /// In-memory exact host immutable-local intervals retained by semantic typechecking.
    pub(in crate::lower) exact_host_locals: FxHashMap<DefId, ExactRange>,
    /// Unresolved compatible point-store membership obligations (Ruling 4).
    pub(in crate::lower) point_membership_checks:
        FxHashMap<radix_hir::HirId, radix_hir::shape_obligations::PointStoreObligation>,
    /// Checked domain-to-layout translation facts for field index reads/writes (`#4441`).
    pub(in crate::lower) field_accesses: FxHashMap<radix_hir::HirId, radix_hir::shape_obligations::FieldAccessFact>,
    /// Verified lane-to-storage disjointness proofs for field accesses inside
    /// `thread lane` loops (`#4458`).
    pub(in crate::lower) field_lane_proofs: FxHashMap<radix_hir::HirId, radix_hir::shape_obligations::FieldLaneProof>,
}

impl ShapeLoweringFacts {
    pub(in crate::lower) fn from_obligations(obligations: &radix_semantic_core::ShapeObligationTable) -> Self {
        Self {
            calls: obligations.calls.clone(),
            functions: obligations.functions.clone(),
            call_size_bindings: obligations.call_size_bindings.clone(),
            stores: obligations.stores.clone(),
            proven_indexes: obligations.proven_indexes.clone(),
            proven_slices: obligations.proven_slices.clone(),
            proven_ats: obligations.proven_ats.clone(),
            suffix_slices: obligations.suffix_slices.clone(),
            function_size_bindings: obligations.function_size_bindings.clone(),
            exact_host_exprs: obligations.exact_host_exprs.clone(),
            exact_host_locals: obligations.exact_host_locals.clone(),
            point_membership_checks: obligations.point_membership_checks.clone(),
            field_accesses: obligations.field_accesses.clone(),
            field_lane_proofs: obligations.field_lane_proofs.clone(),
        }
    }
}

/// Convert a finite `ExactRange` fitting within `i128` to a `MirIntRange`.
#[must_use]
pub(in crate::lower) fn exact_range_to_mir(range: &ExactRange) -> Option<MirIntRange> {
    let min = range.lo.to_i128()?;
    let max = range.hi.to_i128()?;
    (min <= max).then_some(MirIntRange { min, max })
}

/// Per-function candidate proven integer ranges collected during HIR-to-MIR lowering.
#[derive(Clone, Default)]
pub(in crate::lower) struct ProvenIntRangeCandidates {
    temps: FxHashMap<MirTempId, MirIntRange>,
    locals: FxHashMap<MirLocalId, MirIntRange>,
    poisoned_temps: FxHashSet<MirTempId>,
}

impl ProvenIntRangeCandidates {
    pub(in crate::lower) fn record_temp(&mut self, temp: MirTempId, range: MirIntRange) {
        if self.poisoned_temps.contains(&temp) {
            return;
        }
        if let Some(existing) = self.temps.get(&temp) {
            if *existing != range {
                self.temps.remove(&temp);
                self.poisoned_temps.insert(temp);
            }
            return;
        }
        self.temps.insert(temp, range);
    }

    pub(in crate::lower) fn record_local(&mut self, local: MirLocalId, range: MirIntRange) {
        self.locals.insert(local, range);
    }

    pub(in crate::lower) fn local_range(&self, local: MirLocalId) -> Option<MirIntRange> {
        self.locals.get(&local).copied()
    }

    pub(in crate::lower) fn take(&mut self) -> MirFunctionIntRanges {
        MirFunctionIntRanges { temps: std::mem::take(&mut self.temps), locals: std::mem::take(&mut self.locals) }
    }
}

fn width_int_range(width: NumericWidth) -> Option<MirIntRange> {
    match width {
        NumericWidth::I8 => Some(MirIntRange { min: i128::from(i8::MIN), max: i128::from(i8::MAX) }),
        NumericWidth::I16 => Some(MirIntRange { min: i128::from(i16::MIN), max: i128::from(i16::MAX) }),
        NumericWidth::I32 => Some(MirIntRange { min: i128::from(i32::MIN), max: i128::from(i32::MAX) }),
        NumericWidth::I64 => Some(MirIntRange { min: i128::from(i64::MIN), max: i128::from(i64::MAX) }),
        NumericWidth::U8 => Some(MirIntRange { min: 0, max: i128::from(u8::MAX) }),
        NumericWidth::U16 => Some(MirIntRange { min: 0, max: i128::from(u16::MAX) }),
        NumericWidth::U32 => Some(MirIntRange { min: 0, max: i128::from(u32::MAX) }),
        NumericWidth::U64 => Some(MirIntRange { min: 0, max: i128::from(u64::MAX) }),
        NumericWidth::SignedBits(128) => Some(MirIntRange { min: i128::MIN, max: i128::MAX }),
        NumericWidth::SignedBits(w) if (2..128).contains(&w) => {
            let shift = u32::from(w) - 1;
            Some(MirIntRange { min: -1i128 << shift, max: (1i128 << shift) - 1 })
        }
        NumericWidth::UnsignedBits(w) if (1..128).contains(&w) => {
            Some(MirIntRange { min: 0, max: (1i128 << u32::from(w)) - 1 })
        }
        _ => None,
    }
}

fn carrier_int_range(types: &TypeTable, ty: TypeId) -> Option<MirIntRange> {
    match types.get(ty) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            Some(MirIntRange { min: i128::from(i64::MIN), max: i128::from(i64::MAX) })
        }
        Type::Primitive(Primitive::Unsigned) => Some(MirIntRange { min: 0, max: i128::from(u64::MAX) }),
        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => width_int_range(*width),
        _ => None,
    }
}

impl FunctionBuilder<'_> {
    /// Record an expression's proven finite `i128` interval on the single-def temp it returned.
    pub(in crate::lower) fn record_proven_expr_temp(&mut self, expr: &HirExpression, operand: &Option<MirOperand>) {
        if let Some(MirOperand::Temp(temp)) = operand
            && let Some(range) = self.context.shapes.exact_host_exprs.get(&expr.id)
            && let Some(mir_range) = exact_range_to_mir(range)
        {
            self.aux.proven_int_ranges.record_temp(*temp, mir_range);
        }
    }

    /// Record an immutable local's proven finite `i128` interval candidate.
    pub(in crate::lower) fn record_proven_local(&mut self, def_id: DefId, local: MirLocalId, mutable: bool) {
        if !mutable
            && let Some(range) = self.context.shapes.exact_host_locals.get(&def_id)
            && let Some(mir_range) = exact_range_to_mir(range)
        {
            self.aux.proven_int_ranges.record_local(local, mir_range);
        }
    }

    /// When a `Path` read carries a branch-refined interval strictly tighter than the local's
    /// whole-function interval (or reads a mutable/unrecorded local tighter than its carrier
    /// width), materialize a fresh temp copy so branch-local facts never leak outside the branch.
    pub(in crate::lower) fn maybe_materialize_refined_path(
        &mut self,
        place: MirPlace,
        expr: &HirExpression,
    ) -> MirOperand {
        if place.projections.is_empty()
            && let MirPlaceBase::Local(local_id) = place.base
            && let Some(raw_range) = self.context.shapes.exact_host_exprs.get(&expr.id)
            && let Some(expr_range) = exact_range_to_mir(raw_range)
            && self.current_is_open()
        {
            let is_mutable = self
                .storage
                .locals
                .iter()
                .find(|l| l.id == local_id)
                .is_some_and(|l| l.mutable);
            let local_range = if is_mutable {
                None
            } else {
                self.aux.proven_int_ranges.local_range(local_id)
            };
            let tighter = match local_range {
                Some(loc) => expr_range.min > loc.min || expr_range.max < loc.max,
                None => expr
                    .ty
                    .and_then(|ty| carrier_int_range(self.types, ty))
                    .is_some_and(|carrier| expr_range.min > carrier.min || expr_range.max < carrier.max),
            };
            if tighter && let Some(ty) = self.expr_ty(expr) {
                let temp = self.assign_new_temp(MirValueKind::Operand(MirOperand::Place(place)), ty, expr.span);
                self.aux.proven_int_ranges.record_temp(temp, expr_range);
                return MirOperand::Temp(temp);
            }
        }
        MirOperand::Place(place)
    }
}

#[derive(Clone, Copy)]
enum CollectionArgPosture {
    /// All arguments are read strictly by value.
    AllByValue,
    /// Argument 0 is mutated in place or borrowed; trailing arguments are passed by value.
    ReceiverMutOrBorrow,
}

fn collection_arg_posture(op: MirCollectionOp) -> CollectionArgPosture {
    match op {
        MirCollectionOp::Append
        | MirCollectionOp::AppendEncodedBytes { .. }
        | MirCollectionOp::Put
        | MirCollectionOp::Delete
        | MirCollectionOp::RemoveFirst
        | MirCollectionOp::RemoveLast
        | MirCollectionOp::ReverseInPlace
        | MirCollectionOp::HeapPush
        | MirCollectionOp::HeapPop
        | MirCollectionOp::TensorSet
        | MirCollectionOp::TensorFill
        | MirCollectionOp::TensorCopyInto
        | MirCollectionOp::TensorSliceView
        | MirCollectionOp::TensorSliceVectorStore
        | MirCollectionOp::SparseSet
        | MirCollectionOp::ByteView
        | MirCollectionOp::ByteViewChecked => CollectionArgPosture::ReceiverMutOrBorrow,
        MirCollectionOp::ArrayAdd
        | MirCollectionOp::ArraySub
        | MirCollectionOp::ArrayMul
        | MirCollectionOp::ArrayDiv
        | MirCollectionOp::ArrayMod
        | MirCollectionOp::ArrayTrueDiv
        | MirCollectionOp::ArrayNeg
        | MirCollectionOp::ArrayLt
        | MirCollectionOp::ArrayGt
        | MirCollectionOp::ArrayLtEq
        | MirCollectionOp::ArrayGtEq
        | MirCollectionOp::ArrayValueEq
        | MirCollectionOp::ArrayValueNotEq
        | MirCollectionOp::ArrayAnd
        | MirCollectionOp::ArrayOr
        | MirCollectionOp::ArrayNot
        | MirCollectionOp::AppendImmutable
        | MirCollectionOp::Index
        | MirCollectionOp::IsEmpty
        | MirCollectionOp::Length
        | MirCollectionOp::Contains
        | MirCollectionOp::First
        | MirCollectionOp::Last
        | MirCollectionOp::Reverse
        | MirCollectionOp::Sort
        | MirCollectionOp::SortByKeys
        | MirCollectionOp::Compare
        | MirCollectionOp::Union
        | MirCollectionOp::Intersection
        | MirCollectionOp::Difference
        | MirCollectionOp::SymmetricDifference
        | MirCollectionOp::IsSubset
        | MirCollectionOp::IsSuperset
        | MirCollectionOp::IsStrictSubset
        | MirCollectionOp::IsStrictSuperset
        | MirCollectionOp::Slice
        | MirCollectionOp::SliceFrom
        | MirCollectionOp::TextSliceBytes
        | MirCollectionOp::TextByteLen
        | MirCollectionOp::TensorSliceVectorLoad
        | MirCollectionOp::Take
        | MirCollectionOp::TakeLast
        | MirCollectionOp::DropFirst
        | MirCollectionOp::StartsWith
        | MirCollectionOp::EndsWith
        | MirCollectionOp::Uppercase
        | MirCollectionOp::Lowercase
        | MirCollectionOp::Trim
        | MirCollectionOp::Split
        | MirCollectionOp::Replace
        | MirCollectionOp::Find
        | MirCollectionOp::Join
        | MirCollectionOp::Absolute
        | MirCollectionOp::Signum
        | MirCollectionOp::Minimum
        | MirCollectionOp::Maximum
        | MirCollectionOp::Approximate
        | MirCollectionOp::Round
        | MirCollectionOp::Floor
        | MirCollectionOp::Ceiling
        | MirCollectionOp::Truncate
        | MirCollectionOp::ScalarMath(_)
        | MirCollectionOp::SinCos
        | MirCollectionOp::Atan2
        | MirCollectionOp::Hypot
        | MirCollectionOp::Ldexp
        | MirCollectionOp::Fma
        | MirCollectionOp::Sum
        | MirCollectionOp::ArgMax
        | MirCollectionOp::ArgMin
        | MirCollectionOp::Argsort
        | MirCollectionOp::TopK
        | MirCollectionOp::TensorSumAxis
        | MirCollectionOp::TensorShape
        | MirCollectionOp::TensorReshape
        | MirCollectionOp::TensorGet
        | MirCollectionOp::TensorCreate
        | MirCollectionOp::TensorFromFlat
        | MirCollectionOp::TensorFlatten
        | MirCollectionOp::TensorMaterialize
        | MirCollectionOp::TensorSlice
        | MirCollectionOp::TensorSliceNd
        | MirCollectionOp::TensorRank
        | MirCollectionOp::TensorNorm
        | MirCollectionOp::TensorAdd
        | MirCollectionOp::TensorSub
        | MirCollectionOp::TensorMul
        | MirCollectionOp::TensorMatMul
        | MirCollectionOp::TensorMean
        | MirCollectionOp::TensorMax
        | MirCollectionOp::TensorMin
        | MirCollectionOp::TensorLayerNorm
        | MirCollectionOp::TensorRmsNorm
        | MirCollectionOp::TensorRope
        | MirCollectionOp::TensorRopeHalf
        | MirCollectionOp::TensorGather
        | MirCollectionOp::TensorScatterAdd
        | MirCollectionOp::TensorCausalMaskedSoftmax
        | MirCollectionOp::TensorQuantizedMatMul
        | MirCollectionOp::TensorGroupedMatMul
        | MirCollectionOp::TensorBatchedAttention
        | MirCollectionOp::TensorSsmConv1d
        | MirCollectionOp::TensorSsmScan
        | MirCollectionOp::TensorDiv
        | MirCollectionOp::TensorNeg
        | MirCollectionOp::TensorMath(_)
        | MirCollectionOp::TensorMath2(_)
        | MirCollectionOp::TensorLdexp
        | MirCollectionOp::TensorFma
        | MirCollectionOp::TensorGelu
        | MirCollectionOp::TensorRelu
        | MirCollectionOp::TensorSoftmax
        | MirCollectionOp::TensorTranspose
        | MirCollectionOp::TensorCruxEntropia
        | MirCollectionOp::TensorCruxEntropiaInteger
        | MirCollectionOp::TensorCruxEntropiaIntegerVjp
        | MirCollectionOp::TensorLogSumExp
        | MirCollectionOp::TensorLogSumExpVjp
        | MirCollectionOp::TensorConcat
        | MirCollectionOp::TensorSliceAxis
        | MirCollectionOp::TensorExpand
        | MirCollectionOp::TensorShift
        | MirCollectionOp::TensorIndexedGather
        | MirCollectionOp::TensorIndexedScatter
        | MirCollectionOp::TensorTopk
        | MirCollectionOp::SparseNonzeroCount
        | MirCollectionOp::SparseDensify
        | MirCollectionOp::SparseGet
        | MirCollectionOp::IntervalIntersect
        | MirCollectionOp::IntervalUnion
        | MirCollectionOp::IntervalLength
        | MirCollectionOp::IntervalContains
        | MirCollectionOp::IntervalClamp
        | MirCollectionOp::IntervalMaterialize
        | MirCollectionOp::Keys
        | MirCollectionOp::Values
        | MirCollectionOp::RegexMatches
        | MirCollectionOp::RegexFind
        | MirCollectionOp::MatchText
        | MirCollectionOp::MatchStart
        | MirCollectionOp::MatchEnd
        | MirCollectionOp::MatchGroup
        | MirCollectionOp::MatchNamed
        | MirCollectionOp::RegexFindAll
        | MirCollectionOp::RegexSplit
        | MirCollectionOp::RegexReplace
        | MirCollectionOp::TextEscape
        | MirCollectionOp::RegexReplaceEach
        | MirCollectionOp::CordCursor
        | MirCollectionOp::HeapPeek
        | MirCollectionOp::HeapIsFull => CollectionArgPosture::AllByValue,
    }
}

#[derive(Default)]
struct WriteScan {
    local_writes: FxHashMap<MirLocalId, usize>,
    temp_writes: FxHashMap<MirTempId, usize>,
    poisoned_locals: FxHashSet<MirLocalId>,
    poisoned_temps: FxHashSet<MirTempId>,
}

impl WriteScan {
    fn record_write(&mut self, place: &MirPlace) {
        if !place.projections.is_empty() {
            self.poison_base(&place.base);
            return;
        }
        match place.base {
            MirPlaceBase::Local(id) => {
                *self.local_writes.entry(id).or_insert(0) += 1;
            }
            MirPlaceBase::Temp(id) => {
                *self.temp_writes.entry(id).or_insert(0) += 1;
            }
        }
    }

    fn poison_base(&mut self, base: &MirPlaceBase) {
        match base {
            MirPlaceBase::Local(id) => {
                self.poisoned_locals.insert(*id);
            }
            MirPlaceBase::Temp(id) => {
                self.poisoned_temps.insert(*id);
            }
        }
    }

    fn poison_operand(&mut self, operand: &MirOperand) {
        match operand {
            MirOperand::Place(place) => self.poison_base(&place.base),
            MirOperand::Temp(id) => {
                self.poisoned_temps.insert(*id);
            }
            MirOperand::Value(_) | MirOperand::Constant(_) => {}
        }
    }

    fn poison_all(&mut self, operands: &[MirOperand]) {
        for operand in operands {
            self.poison_operand(operand);
        }
    }

    fn scan_statement(
        &mut self,
        stmt: &MirStatement,
        fn_modes: &FxHashMap<MirFunctionId, Vec<MirParamMode>>,
        def_modes: &FxHashMap<DefId, Option<Vec<MirParamMode>>>,
    ) {
        match &stmt.kind {
            MirStatementKind::Assign { place, value } => {
                self.record_write(place);
                self.scan_value(value, fn_modes, def_modes);
            }
            MirStatementKind::Construct { destination, aggregate: _ } => {
                self.record_write(destination);
            }
            MirStatementKind::Call { destination, callee, args } => {
                if let Some(dest) = destination {
                    self.record_write(dest);
                }
                self.scan_call_args(callee, args, fn_modes, def_modes);
            }
            MirStatementKind::RuntimeCall { destination, call } => {
                if let Some(dest) = destination {
                    self.record_write(dest);
                }
                self.scan_runtime_call(call, fn_modes, def_modes);
            }
        }
    }

    fn scan_terminator(
        &mut self,
        kind: &MirTerminatorKind,
        fn_modes: &FxHashMap<MirFunctionId, Vec<MirParamMode>>,
        def_modes: &FxHashMap<DefId, Option<Vec<MirParamMode>>>,
    ) {
        match kind {
            MirTerminatorKind::Return(_)
            | MirTerminatorKind::ReturnError(_)
            | MirTerminatorKind::Goto(_)
            | MirTerminatorKind::Branch { .. }
            | MirTerminatorKind::Switch { .. }
            | MirTerminatorKind::Unreachable => {}
            MirTerminatorKind::TryCall { destination, callee, args, error_place, .. } => {
                if let Some(dest) = destination {
                    self.record_write(dest);
                }
                self.record_write(error_place);
                self.scan_call_args(callee, args, fn_modes, def_modes);
            }
        }
    }

    fn scan_value(
        &mut self,
        value: &MirValue,
        fn_modes: &FxHashMap<MirFunctionId, Vec<MirParamMode>>,
        def_modes: &FxHashMap<DefId, Option<Vec<MirParamMode>>>,
    ) {
        match &value.kind {
            MirValueKind::Operand(_)
            | MirValueKind::Closure(_)
            | MirValueKind::Unary { .. }
            | MirValueKind::Binary { .. }
            | MirValueKind::TensorExtent { .. } => {}
            MirValueKind::Option(op) => match op {
                MirOptionOp::None
                | MirOptionOp::Some(_)
                | MirOptionOp::IsNil(_)
                | MirOptionOp::IsNotNil(_)
                | MirOptionOp::Unwrap { .. }
                | MirOptionOp::Coalesce { .. } => {}
                MirOptionOp::Chain { base: _, link } => match link {
                    MirOptionChainLink::Field(_)
                    | MirOptionChainLink::VariantField { .. }
                    | MirOptionChainLink::Index(_) => {}
                    MirOptionChainLink::Call { callee, args } => {
                        self.scan_call_args(callee, args, fn_modes, def_modes);
                    }
                },
            },
        }
    }

    fn scan_call_args(
        &mut self,
        callee: &MirCallee,
        args: &[MirOperand],
        fn_modes: &FxHashMap<MirFunctionId, Vec<MirParamMode>>,
        def_modes: &FxHashMap<DefId, Option<Vec<MirParamMode>>>,
    ) {
        let modes = match callee {
            MirCallee::Function(id) => fn_modes.get(id).map(Vec::as_slice),
            MirCallee::Definition { source, .. } => def_modes.get(source).and_then(Option::as_deref),
            MirCallee::Closure(_) | MirCallee::Value(_) => None,
        };
        let Some(modes) = modes else {
            self.poison_all(args);
            return;
        };
        for (idx, arg) in args.iter().enumerate() {
            if matches!(modes.get(idx), None | Some(MirParamMode::MutRef)) {
                self.poison_operand(arg);
            }
        }
    }

    fn scan_runtime_call(
        &mut self,
        call: &MirRuntimeCall,
        fn_modes: &FxHashMap<MirFunctionId, Vec<MirParamMode>>,
        def_modes: &FxHashMap<DefId, Option<Vec<MirParamMode>>>,
    ) {
        match &call.intrinsic {
            // WHY: These intrinsics read their operands strictly by value and never mutate or
            // alias any passed place.
            MirIntrinsic::Assert
            | MirIntrinsic::FormatString { .. }
            | MirIntrinsic::FormatValue { .. }
            | MirIntrinsic::Convert(_)
            | MirIntrinsic::CharClassification(_)
            | MirIntrinsic::Panic
            | MirIntrinsic::Abort
            | MirIntrinsic::TypeCheck(_)
            | MirIntrinsic::TensorShapeCheck(_)
            | MirIntrinsic::TensorShapeSize(_)
            | MirIntrinsic::Duplicate
            | MirIntrinsic::TensorLift(_)
            | MirIntrinsic::Pow
            | MirIntrinsic::VectorOp(_)
            | MirIntrinsic::Complex(_)
            | MirIntrinsic::ShapedCompare(_)
            | MirIntrinsic::TensorPermute(_)
            | MirIntrinsic::ScaledContraction(_)
            | MirIntrinsic::RoutedContraction(_)
            | MirIntrinsic::WordBit(_) => {}
            MirIntrinsic::Collection(op) => self.scan_collection_args(*op, &call.args),
            MirIntrinsic::Atomic(op) => self.scan_atomic_args(*op, &call.args),
            MirIntrinsic::HostLaneLaunch(launch) => self.scan_host_lane_args(launch, &call.args),
            MirIntrinsic::ThreadReduce(reduce_op) => {
                // EDGE: `ThreadReduce` captures operands in `call.args` and embeds inline
                // per-element statements referencing enclosing locals/temps in `term_body`.
                self.poison_all(&call.args);
                for stmt in &reduce_op.term_body {
                    self.scan_statement(stmt, fn_modes, def_modes);
                }
            }
            // WHY: Fail closed for intrinsics that write/borrow passed places (`DeviceBlock::Enter`,
            // `TextBytesView`), dispatch to opaque external/channel/generator/gradient state, or
            // carry 0-arg markers where any unexpected argument must lose its retained bound.
            MirIntrinsic::DeviceBlock(_)
            | MirIntrinsic::Provider(_)
            | MirIntrinsic::ChannelOpen
            | MirIntrinsic::ChannelSetOpener
            | MirIntrinsic::Channel(_)
            | MirIntrinsic::ReadAll
            | MirIntrinsic::Suspend
            | MirIntrinsic::GpuBuiltin(_)
            | MirIntrinsic::CursorStream(_)
            | MirIntrinsic::Gradient(_)
            | MirIntrinsic::Scan(_)
            | MirIntrinsic::TensorEdgePolicy(_)
            | MirIntrinsic::EligibilityScope(_)
            | MirIntrinsic::TextBytesView => {
                self.poison_all(&call.args);
            }
        }
    }

    fn scan_collection_args(&mut self, op: MirCollectionOp, args: &[MirOperand]) {
        match collection_arg_posture(op) {
            CollectionArgPosture::AllByValue => {}
            CollectionArgPosture::ReceiverMutOrBorrow => {
                if let Some(receiver) = args.first() {
                    self.poison_operand(receiver);
                }
            }
        }
    }

    fn scan_atomic_args(&mut self, op: MirAtomicOp, args: &[MirOperand]) {
        let expected_arity = match op {
            MirAtomicOp::Load => 1,
            MirAtomicOp::Store | MirAtomicOp::Exchange => 2,
            MirAtomicOp::CompareExchange => 3,
        };
        // EDGE: Fail closed when arity disagrees with the atomic intrinsic contract.
        if args.len() != expected_arity {
            self.poison_all(args);
            return;
        }
        // WHY: Argument 0 names the atomic cell storage; remaining operands are scalar values.
        if let Some(cell) = args.first() {
            self.poison_operand(cell);
        }
    }

    fn scan_host_lane_args(&mut self, launch: &MirHostLaneLaunch, args: &[MirOperand]) {
        let Some((_, capture_args)) = args.split_first() else {
            return;
        };
        // EDGE: Fail closed when launch capture count does not match explicit arguments.
        if capture_args.len() != launch.captures.len() {
            self.poison_all(args);
            return;
        }
        for (arg, mode) in capture_args.iter().zip(&launch.captures) {
            match mode {
                MirHostLaneCaptureMode::Owned | MirHostLaneCaptureMode::Ref => {}
                MirHostLaneCaptureMode::MutRef => self.poison_operand(arg),
            }
        }
    }
}

fn filter_function_ranges(
    func: &MirFunction,
    mut ranges: MirFunctionIntRanges,
    fn_modes: &FxHashMap<MirFunctionId, Vec<MirParamMode>>,
    def_modes: &FxHashMap<DefId, Option<Vec<MirParamMode>>>,
) -> Option<MirFunctionIntRanges> {
    if ranges.temps.is_empty() && ranges.locals.is_empty() {
        return None;
    }
    let mut scan = WriteScan::default();
    for block in &func.blocks {
        for stmt in &block.statements {
            scan.scan_statement(stmt, fn_modes, def_modes);
        }
        scan.scan_terminator(&block.terminator.kind, fn_modes, def_modes);
    }

    let immutable_locals: FxHashSet<MirLocalId> = func
        .locals
        .iter()
        .filter(|local| !local.mutable)
        .map(|local| local.id)
        .collect();

    ranges.locals.retain(|local, range| {
        range.min <= range.max
            && immutable_locals.contains(local)
            && !scan.poisoned_locals.contains(local)
            && scan.local_writes.get(local).copied().unwrap_or(0) == 1
    });
    ranges.temps.retain(|temp, range| {
        range.min <= range.max
            && !scan.poisoned_temps.contains(temp)
            && scan.temp_writes.get(temp).copied().unwrap_or(0) == 1
    });

    (!ranges.temps.is_empty() || !ranges.locals.is_empty()).then_some(ranges)
}

/// Filter collected candidate intervals against the final MIR bodies to enforce the
/// immutable-local, single-definition-temp, and no-`MutRef`-aliasing invariants.
pub(in crate::lower) fn finalize_proven_int_ranges(
    program: &MirProgram,
    raw: FxHashMap<MirFunctionId, MirFunctionIntRanges>,
) -> FxHashMap<MirFunctionId, MirFunctionIntRanges> {
    if raw.is_empty() {
        return FxHashMap::default();
    }
    let mut fn_modes: FxHashMap<MirFunctionId, Vec<MirParamMode>> = FxHashMap::default();
    let mut def_modes: FxHashMap<DefId, Option<Vec<MirParamMode>>> = FxHashMap::default();
    let mut fn_by_id: FxHashMap<MirFunctionId, &MirFunction> = FxHashMap::default();
    for func in &program.functions {
        let modes: Vec<MirParamMode> = func.params.iter().map(|p| p.mode).collect();
        if let Some(source) = func.source {
            def_modes
                .entry(source)
                .and_modify(|slot| {
                    if slot.as_ref() != Some(&modes) {
                        *slot = None;
                    }
                })
                .or_insert_with(|| Some(modes.clone()));
        }
        fn_modes.insert(func.id, modes);
        fn_by_id.insert(func.id, func);
    }

    let mut out = FxHashMap::default();
    for (id, ranges) in raw {
        let Some(func) = fn_by_id.get(&id) else {
            continue;
        };
        if let Some(filtered) = filter_function_ranges(func, ranges, &fn_modes, &def_modes) {
            out.insert(id, filtered);
        }
    }
    out
}

#[cfg(test)]
#[path = "proven_int_ranges_test.rs"]
mod proven_int_ranges_test;
