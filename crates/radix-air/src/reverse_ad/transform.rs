use crate::{
    AirBinding, AirBlock, AirExpr, AirFieldKey, AirFunction, AirFunctionId, AirLiteral,
    AirOriginRole, AirParam, AirStructField, AirTensorOp, AirValueId,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::{Span, Symbol};
use radix_types::{
    BackwardCompanionAbi, Primitive, Type, TypeId, TypeTable,
    companion_abi::{GradientPlan, GradientSlot, differentiates, gradient_slot_for_projection},
    record_projection::{FieldPath, RecordProjection},
};

use super::replay::{build_literal_map, replay_forward};
use super::type_helpers::tensor_element_type;
use super::types::{CalleeCompanionInfo, EmittedCalleeSaves, ReverseAdError};
use super::validate_primal;
use super::vjp::{
    CalleeSavesPlan, FailedLaneThread, ReverseWalk, VjpEmitter, VjpEnv,
    walk_block_reverse_with_failed_lane,
};

// ── Transform entry point ───────────────────────────────────────────────

/// AT1-2 failable-boundary carrier: the AT1-1 failed-lane identity plus
/// the primal operands that carry it at runtime.
///
/// A failable primal is admitted to reverse AD only through this carrier,
/// so failed lanes stay masked (explicit zero gradient at the carrier seam)
/// and a failed value cannot enter a later operation as a normal success
/// operand. `lane_status` is the caller-built 0/1 lane-status operand (a
/// tensor param of the primal, standing 3F rule); `guarded_value` is the
/// value produced by the failable boundary inside the region, whose only
/// legal consumer is the lane-status gate `Mul(guarded, lane_status)`.
// Wired by the Tier 1 proof surface; the callgraph driver still admits
// success-only primals, so non-test builds have no caller yet.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone, Copy)]
pub struct ReverseAdFailedLaneCarrier {
    /// AT1-1 identity: the result slot and type recording failed-lane state.
    pub identity: crate::AirCompanionFailedLaneIdentity,
    /// Caller-built 0/1 lane-status operand (a tensor param of the primal).
    pub lane_status: AirValueId,
    /// Guarded success value produced by the failable boundary.
    pub guarded_value: AirValueId,
}

/// Selection accepted by [`transform_reverse_ad_selected`].
#[derive(Debug, Clone, Copy)]
pub enum ReverseAdSelection<'a> {
    /// Select ordinary tensor parameters by source definition.
    TensorSources(&'a FxHashSet<DefId>),
    /// Select the floating leaves carried by one record parameter.
    Record(&'a RecordProjection),
}

impl<'a> From<&'a FxHashSet<DefId>> for ReverseAdSelection<'a> {
    fn from(sources: &'a FxHashSet<DefId>) -> Self {
        Self::TensorSources(sources)
    }
}

impl<'a> From<&'a RecordProjection> for ReverseAdSelection<'a> {
    fn from(projection: &'a RecordProjection) -> Self {
        Self::Record(projection)
    }
}

/// Specification for a staged `forward_saved` + `backward(..., Saves, upstream)` pair.
#[derive(Debug, Clone, Copy)]
pub struct SavedCompanionSpec {
    /// Pre-declared `DefId` of the `forward_saved` companion.
    pub forward_saved_def_id: DefId,
    /// Name of the `forward_saved` companion.
    pub forward_saved_name: Symbol,
    /// Pre-declared nominal `DefId` of the opaque `Saves` struct.
    pub saves_def_id: DefId,
}

/// Generated `forward_saved` and `backward` AIR companions plus the nominal saves schema.
#[derive(Debug, Clone)]
pub struct SavedCompanionPair {
    /// `forward_saved(primals...) -> (Y, Saves)`
    pub forward_saved: AirFunction,
    /// `backward(primals..., Saves, upstream) -> (grads...)`
    pub backward: AirFunction,
    /// Nominal `DefId` of `Saves`.
    pub saves_def_id: DefId,
    /// Ordered fields `(name, type)` of `Saves`.
    pub saves_fields: Vec<(Symbol, TypeId)>,
}

/// Transform a primal `AirFunction` into a reverse-mode companion.
///
/// The companion takes (primal params + residual + upstream
/// cotangent) and returns a tuple of input gradients.
///
/// `callee_companions` maps callee `DefIds` to their already-generated
/// companion metadata. When non-empty, `AirExpr::Call` bindings in the
/// reverse walk emit backward sub-companion calls.  For intra-procedural
/// AD (no callees), pass an empty map.
///
/// # Errors
///
/// Returns [`ReverseAdError`] values for validation failures, unsupported
/// ops, missing type information, or generated AIR validation failures.
pub fn transform_reverse_ad(
    primal: &AirFunction,
    names: &mut crate::AirNameAllocator,
    types: &TypeTable,
    matmul_transpose_types: &FxHashMap<TypeId, TypeId>,
    companion_def_id: DefId,
    companion_name: Symbol,
    callee_companions: &FxHashMap<DefId, CalleeCompanionInfo>,
) -> Result<AirFunction, Vec<ReverseAdError>> {
    // No combine primals: a `cumulata` scan fails closed in the walk
    // (`reverse_ad_scan_combine_primal_absent`).
    transform_reverse_ad_with_combines(
        primal,
        names,
        types,
        matmul_transpose_types,
        companion_def_id,
        companion_name,
        callee_companions,
        &FxHashMap::default(),
    )
}

/// [`transform_reverse_ad`] with the primal AIR functions of `cumulata`
/// scan combines (ARC-5): the scan adjoint replays the combine body per
/// element, so the walk needs the combine primals keyed by `DefId`. The
/// bottom-up callgraph driver passes every in-program function.
/// # Errors
/// Returns `AdError` when a primal or combine body admits no reverse-AD image.
#[allow(clippy::too_many_arguments)]
pub fn transform_reverse_ad_with_combines(
    primal: &AirFunction,
    names: &mut crate::AirNameAllocator,
    types: &TypeTable,
    matmul_transpose_types: &FxHashMap<TypeId, TypeId>,
    companion_def_id: DefId,
    companion_name: Symbol,
    callee_companions: &FxHashMap<DefId, CalleeCompanionInfo>,
    combine_primals: &FxHashMap<DefId, &AirFunction>,
) -> Result<AirFunction, Vec<ReverseAdError>> {
    transform_reverse_ad_impl(
        primal,
        names,
        types,
        matmul_transpose_types,
        companion_def_id,
        companion_name,
        callee_companions,
        combine_primals,
        None,
        None,
        None,
    )
}

/// [`transform_reverse_ad_with_combines`] with one record parameter selected alongside every
/// tensor parameter.
///
/// The companion returns the shared positional tuple: each tensor parameter's gradient at its
/// declaration position and, at the selected record parameter's position, the record
/// `gradient_type` built by [`transform_reverse_ad_selected`]. Callers pass `None` for a primal
/// with no record parameter, which is exactly [`transform_reverse_ad_with_combines`].
///
/// # Errors
///
/// Returns the same [`ReverseAdError`] values as [`transform_reverse_ad_with_combines`], plus a
/// refusal when the selected record parameter is absent from the primal.
#[allow(clippy::too_many_arguments)]
pub fn transform_reverse_ad_with_combines_and_record(
    primal: &AirFunction,
    names: &mut crate::AirNameAllocator,
    types: &TypeTable,
    matmul_transpose_types: &FxHashMap<TypeId, TypeId>,
    companion_def_id: DefId,
    companion_name: Symbol,
    callee_companions: &FxHashMap<DefId, CalleeCompanionInfo>,
    combine_primals: &FxHashMap<DefId, &AirFunction>,
    record_projection: Option<&RecordProjection>,
) -> Result<AirFunction, Vec<ReverseAdError>> {
    transform_reverse_ad_impl(
        primal,
        names,
        types,
        matmul_transpose_types,
        companion_def_id,
        companion_name,
        callee_companions,
        combine_primals,
        None,
        None,
        record_projection,
    )
}

/// [`transform_reverse_ad_with_combines`] restricted to an explicit selection
/// of trainable inputs.
///
/// A tensor-source set preserves the existing tensor-only ABI. A
/// [`RecordProjection`] selects one record parameter and contributes its full
/// record-shaped gradient slot, with frozen leaves represented by `nihil` and
/// forwarded leaves copied from the primal. An absent source/root fails closed
/// with `reverse_ad_selected_param_absent`.
///
/// Primal admission is unchanged: `validate_primal` still sees the flag for
/// *all* tensor params, so a wider selection precondition never widens
/// admission.
///
/// # Errors
///
/// Returns [`ReverseAdError`] values for validation failures, unsupported ops,
/// missing type information, a selected source absent from the primal, or
/// generated AIR validation failures.
/// [`transform_reverse_ad_selected`] with the selection in companion tuple order.
///
/// `selected` lists tensor parameter sources in written `wrt` order: the gradient
/// tuple returns one slot per entry, in that order. Parameters outside the list
/// still propagate cotangents to selected ones but receive none of their own, and
/// forward bindings no live VJP reads are not replayed. `record_projection` keeps
/// the record-slot path of [`transform_reverse_ad_selected`] available beside it.
///
/// # Errors
///
/// Returns the [`ReverseAdError`] values of [`transform_reverse_ad_selected`].
#[allow(clippy::too_many_arguments)]
pub fn transform_reverse_ad_selected_ordered<'a>(
    primal: &AirFunction,
    names: &mut crate::AirNameAllocator,
    types: &TypeTable,
    matmul_transpose_types: &FxHashMap<TypeId, TypeId>,
    companion_def_id: DefId,
    companion_name: Symbol,
    callee_companions: &FxHashMap<DefId, CalleeCompanionInfo>,
    combine_primals: &FxHashMap<DefId, &AirFunction>,
    selected: &[DefId],
    record_projection: Option<&'a RecordProjection>,
) -> Result<AirFunction, Vec<ReverseAdError>> {
    transform_reverse_ad_impl(
        primal,
        names,
        types,
        matmul_transpose_types,
        companion_def_id,
        companion_name,
        callee_companions,
        combine_primals,
        None,
        Some(selected),
        record_projection,
    )
}

#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub fn transform_reverse_ad_selected<'a>(
    primal: &AirFunction,
    names: &mut crate::AirNameAllocator,
    types: &TypeTable,
    matmul_transpose_types: &FxHashMap<TypeId, TypeId>,
    companion_def_id: DefId,
    companion_name: Symbol,
    callee_companions: &FxHashMap<DefId, CalleeCompanionInfo>,
    combine_primals: &FxHashMap<DefId, &AirFunction>,
    selection: impl Into<ReverseAdSelection<'a>>,
) -> Result<AirFunction, Vec<ReverseAdError>> {
    let empty: &[DefId] = &[];
    let (selected_sources, record_projection) = match selection.into() {
        ReverseAdSelection::TensorSources(sources) => (sources, None),
        ReverseAdSelection::Record(projection) => (&FxHashSet::default(), Some(projection)),
    };
    // A source set carries no order: the companion returns its slots in primal
    // parameter order. A named source absent from the primal is kept so the
    // shared transform reports it instead of silently dropping it.
    let mut ordered: Vec<DefId> = primal
        .params
        .iter()
        .filter(|param| selected_sources.contains(&param.source))
        .map(|param| param.source)
        .collect();
    ordered.extend(
        selected_sources
            .iter()
            .copied()
            .filter(|source| !primal.params.iter().any(|param| param.source == *source)),
    );
    let selected_sources: &[DefId] = if record_projection.is_some() {
        empty
    } else {
        &ordered
    };
    transform_reverse_ad_impl(
        primal,
        names,
        types,
        matmul_transpose_types,
        companion_def_id,
        companion_name,
        callee_companions,
        combine_primals,
        None,
        Some(selected_sources),
        record_projection,
    )
}

/// [`transform_reverse_ad_failable`] restricted to an explicit selection
/// of trainable inputs, in companion tuple order (see
/// [`transform_reverse_ad_selected_ordered`]).
///
/// The selection does not touch the AT1-2 seam: a failed value still passes
/// only through the lane-status gate, and the guarded value's cotangent is
/// masked by the lane status before its producer's VJP runs, so a selected
/// gradient is exactly zero on every failed lane. Replay pruning then keeps
/// a guarded or gate binding only while a live binding reads it; the seam
/// itself is checked over the whole replay before anything is pruned.
///
/// # Errors
///
/// Returns the [`ReverseAdError`] values of [`transform_reverse_ad_failable`]
/// and [`transform_reverse_ad_selected_ordered`].
// Wired by the Tier 1 proof surface; the callgraph driver still admits
// success-only primals, so non-test builds have no caller yet.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub fn transform_reverse_ad_failable_selected_ordered(
    primal: &AirFunction,
    names: &mut crate::AirNameAllocator,
    types: &TypeTable,
    matmul_transpose_types: &FxHashMap<TypeId, TypeId>,
    companion_def_id: DefId,
    companion_name: Symbol,
    callee_companions: &FxHashMap<DefId, CalleeCompanionInfo>,
    combine_primals: &FxHashMap<DefId, &AirFunction>,
    failed_lane: &ReverseAdFailedLaneCarrier,
    selected: &[DefId],
) -> Result<AirFunction, Vec<ReverseAdError>> {
    transform_reverse_ad_impl(
        primal,
        names,
        types,
        matmul_transpose_types,
        companion_def_id,
        companion_name,
        callee_companions,
        combine_primals,
        Some(failed_lane),
        Some(selected),
        None,
    )
}

/// [`transform_reverse_ad_with_combines`] for a failable boundary (AT1-2):
/// the AT1-1 failed-lane identity is threaded through replay and the
/// reverse walk, so every failed lane receives an explicit zero gradient
/// at the carrier seam and a failed value used as a success operand is
/// rejected fail-closed before any VJP runs.
///
/// # Errors
///
/// Returns one [`ReverseAdError`] per rejected construct: an unsupported op,
/// a failed lane consumed as a success operand, or a boundary the failed-lane
/// replay cannot discharge.
// Wired by the Tier 1 proof surface; the callgraph driver still admits
// success-only primals, so non-test builds have no caller yet.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub fn transform_reverse_ad_failable(
    primal: &AirFunction,
    names: &mut crate::AirNameAllocator,
    types: &TypeTable,
    matmul_transpose_types: &FxHashMap<TypeId, TypeId>,
    companion_def_id: DefId,
    companion_name: Symbol,
    callee_companions: &FxHashMap<DefId, CalleeCompanionInfo>,
    combine_primals: &FxHashMap<DefId, &AirFunction>,
    failed_lane: &ReverseAdFailedLaneCarrier,
) -> Result<AirFunction, Vec<ReverseAdError>> {
    transform_reverse_ad_impl(
        primal,
        names,
        types,
        matmul_transpose_types,
        companion_def_id,
        companion_name,
        callee_companions,
        combine_primals,
        Some(failed_lane),
        None,
        None,
    )
}

/// Staged saved-intermediates variant of [`transform_reverse_ad_with_combines_and_record`].
///
/// Generates `forward_saved(primals...) -> (Y, Saves)` and
/// `backward(primals..., Saves, upstream) -> (grads...)` where `Saves` carries
/// only the minimal live forward intermediates read by the VJP walk.
///
/// # Errors
///
/// Returns [`ReverseAdError`] values for validation failures, missing types, or
/// unsupported ops.
#[allow(clippy::too_many_arguments)]
pub fn transform_reverse_ad_saved_with_combines_and_record(
    primal: &AirFunction,
    names: &mut crate::AirNameAllocator,
    types: &TypeTable,
    matmul_transpose_types: &FxHashMap<TypeId, TypeId>,
    companion_def_id: DefId,
    companion_name: Symbol,
    callee_companions: &FxHashMap<DefId, CalleeCompanionInfo>,
    combine_primals: &FxHashMap<DefId, &AirFunction>,
    record_projection: Option<&RecordProjection>,
    saved: SavedCompanionSpec,
    interner: &mut radix_lexer::Interner,
) -> Result<SavedCompanionPair, Vec<ReverseAdError>> {
    transform_reverse_ad_core(
        primal,
        names,
        types,
        matmul_transpose_types,
        companion_def_id,
        companion_name,
        callee_companions,
        combine_primals,
        None,
        None,
        record_projection,
        Some((saved, interner)),
    )
    .and_then(|(_, pair)| {
        pair.ok_or_else(|| {
            vec![ReverseAdError::ResultInvalid {
                message: "saved request produced no SavedCompanionPair".to_owned(),
                issue: "reverse_ad_saved_pair_absent",
                span: primal.span,
            }]
        })
    })
}

/// Staged saved-intermediates variant of [`transform_reverse_ad_selected_ordered`].
///
/// `forward_saved` saves only the minimal live intermediates required by the
/// `wrt`-pruned VJP.
///
/// # Errors
///
/// Returns [`ReverseAdError`] values for validation failures, missing types,
/// absent selected parameters, or unsupported ops.
#[allow(clippy::too_many_arguments)]
pub fn transform_reverse_ad_saved_selected_ordered<'a>(
    primal: &AirFunction,
    names: &mut crate::AirNameAllocator,
    types: &TypeTable,
    matmul_transpose_types: &FxHashMap<TypeId, TypeId>,
    companion_def_id: DefId,
    companion_name: Symbol,
    callee_companions: &FxHashMap<DefId, CalleeCompanionInfo>,
    combine_primals: &FxHashMap<DefId, &AirFunction>,
    selected: &[DefId],
    record_projection: Option<&'a RecordProjection>,
    saved: SavedCompanionSpec,
    interner: &mut radix_lexer::Interner,
) -> Result<SavedCompanionPair, Vec<ReverseAdError>> {
    transform_reverse_ad_core(
        primal,
        names,
        types,
        matmul_transpose_types,
        companion_def_id,
        companion_name,
        callee_companions,
        combine_primals,
        None,
        Some(selected),
        record_projection,
        Some((saved, interner)),
    )
    .and_then(|(_, pair)| {
        pair.ok_or_else(|| {
            vec![ReverseAdError::ResultInvalid {
                message: "saved request produced no SavedCompanionPair".to_owned(),
                issue: "reverse_ad_saved_pair_absent",
                span: primal.span,
            }]
        })
    })
}

/// Build a compiler-generated companion parameter (the residual bundle or
/// the upstream cotangent).
///
/// WHY: `name` is `None` — a generated identity token must never ride a
/// `Symbol` (ARCH2-2). Consumers treat unnamed params exactly as they treated
/// the former out-of-interner placeholder symbols.
fn companion_generated_param(value: AirValueId, source: DefId, ty: TypeId) -> AirParam {
    AirParam {
        value,
        source,
        name: None,
        ty,
        mode: radix_hir::HirParamMode::Owned,
        span: Span::default(),
    }
}

#[allow(clippy::too_many_arguments)]
fn transform_reverse_ad_impl(
    primal: &AirFunction,
    names: &mut crate::AirNameAllocator,
    types: &TypeTable,
    matmul_transpose_types: &FxHashMap<TypeId, TypeId>,
    companion_def_id: DefId,
    companion_name: Symbol,
    callee_companions: &FxHashMap<DefId, CalleeCompanionInfo>,
    combine_primals: &FxHashMap<DefId, &AirFunction>,
    failed_lane: Option<&ReverseAdFailedLaneCarrier>,
    selected_sources: Option<&[DefId]>,
    record_projection: Option<&RecordProjection>,
) -> Result<AirFunction, Vec<ReverseAdError>> {
    transform_reverse_ad_core(
        primal,
        names,
        types,
        matmul_transpose_types,
        companion_def_id,
        companion_name,
        callee_companions,
        combine_primals,
        failed_lane,
        selected_sources,
        record_projection,
        None,
    )
    .map(|(companion, _)| companion)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn transform_reverse_ad_core(
    primal: &AirFunction,
    names: &mut crate::AirNameAllocator,
    types: &TypeTable,
    matmul_transpose_types: &FxHashMap<TypeId, TypeId>,
    companion_def_id: DefId,
    companion_name: Symbol,
    callee_companions: &FxHashMap<DefId, CalleeCompanionInfo>,
    combine_primals: &FxHashMap<DefId, &AirFunction>,
    failed_lane: Option<&ReverseAdFailedLaneCarrier>,
    selected_sources: Option<&[DefId]>,
    record_projection: Option<&RecordProjection>,
    mut saved: Option<(SavedCompanionSpec, &mut radix_lexer::Interner)>,
) -> Result<(AirFunction, Option<SavedCompanionPair>), Vec<ReverseAdError>> {
    // Every tensor-typed param of the primal. This set drives primal admission
    // and stays independent of the caller's selection. The classification is
    // the shared companion-ABI predicate, the same one the semantic
    // companion-signature pass applies, so both phases lay the gradient
    // slots out identically.
    let tensor_inputs: Vec<&AirParam> = primal
        .params
        .iter()
        .filter(|p| differentiates(p.ty, types))
        .collect();

    // Collect selected inputs: all tensor params, or — when the caller names a
    // selection — those it names, in its order. That order is the companion's
    // gradient-tuple order. A named source that matches no tensor param of this
    // primal fails closed: dropping it would return a tuple the caller cannot
    // align with what it asked for.
    let selected_inputs: Vec<&AirParam> = match selected_sources {
        None => tensor_inputs.clone(),
        Some(sources) => {
            let mut inputs = Vec::with_capacity(sources.len());
            for source in sources {
                let Some(input) = tensor_inputs.iter().find(|p| p.source == *source) else {
                    return Err(vec![ReverseAdError::ResultInvalid {
                        message: format!(
                            "selected input def {} is not a tensor parameter of this primal",
                            source.0
                        ),
                        issue: "reverse_ad_selected_param_absent",
                        span: primal.span,
                    }]);
                };
                inputs.push(*input);
            }
            inputs
        }
    };

    let selected_record = if let Some(projection) = record_projection {
        let input = primal.params.iter().find(|param| {
            param.source == projection.root()
                && matches!(
                    types.get(peel_record_wrappers(param.ty, types)),
                    Type::Record(_)
                )
        });
        let Some(input) = input else {
            return Err(vec![ReverseAdError::ResultInvalid {
                message: format!(
                    "selected record parameter DefId({}) is absent from this primal",
                    projection.root().0
                ),
                issue: "reverse_ad_selected_param_absent",
                span: primal.span,
            }]);
        };
        let slot = gradient_slot_for_projection(input.ty, projection, types).map_err(|error| {
            vec![ReverseAdError::ResultInvalid {
                message: format!("record gradient slot could not be planned: {error:?}"),
                issue: "reverse_ad_record_projection_invalid",
                span: input.span,
            }]
        })?;
        match slot {
            Some(GradientSlot::Record { gradient, plan }) => Some((input, gradient, plan)),
            _ => {
                return Err(vec![ReverseAdError::TypeAbsent {
                    detail: "selected record gradient type is not interned in the AIR type table"
                        .to_owned(),
                    issue: "reverse_ad_missing_record_gradient_type",
                    span: input.span,
                }]);
            }
        }
    } else {
        None
    };

    // F2: Validate the primal AIR. Pass the companion map only when it is
    // non-empty so intra-procedural AD keeps the no-callee admission. The
    // has-tensor-inputs flag reads every tensor param, not the selection, so
    // primal admission does not follow the caller's request.
    validate_primal(
        primal,
        types,
        (!callee_companions.is_empty()).then_some(callee_companions),
        !tensor_inputs.is_empty(),
    )?;

    // ── Build companion signature ─────────────────────────────────
    // The one shared ABI description: the upstream type is read from it so
    // the generated companion and the semantic signature cannot drift. Only
    // this scalar is read here, so the list-laying constructor stays out and
    // its Vec allocations with it.
    let upstream_ty = BackwardCompanionAbi::upstream(primal.return_ty, types);

    // Allocate fresh value IDs for companion params.
    // Build a param_remap: primal param value → companion param value.
    let mut companion_params: Vec<AirParam> = Vec::new();
    let mut param_remap: FxHashMap<AirValueId, AirValueId> = FxHashMap::default();

    for input in &primal.params {
        let new_value = names.value();
        param_remap.insert(input.value, new_value);
        companion_params.push(AirParam {
            value: new_value,
            source: input.source,
            name: input.name,
            ty: input.ty,
            mode: radix_hir::HirParamMode::Owned,
            span: input.span,
        });
    }

    let saved_param_value = saved.as_ref().map(|_| names.value());
    let saves_ty = match saved.as_ref() {
        Some((spec, _)) => Some(types.find_struct(spec.saves_def_id).ok_or_else(|| {
            vec![ReverseAdError::TypeAbsent {
                detail: format!(
                    "no interned nominal struct type for saves DefId({})",
                    spec.saves_def_id.0
                ),
                issue: "reverse_ad_missing_saves_type",
                span: primal.span,
            }]
        })?),
        None => None,
    };
    if let (Some(saved_val), Some(saves_ty)) = (saved_param_value, saves_ty) {
        companion_params.push(companion_generated_param(
            saved_val,
            companion_def_id,
            saves_ty,
        ));
    }

    if saved_param_value.is_none() {
        companion_params.push(companion_generated_param(
            names.value(),
            companion_def_id,
            types.primitive(Primitive::None),
        ));
    }

    let upstream_value = names.value();
    companion_params.push(companion_generated_param(
        upstream_value,
        companion_def_id,
        upstream_ty,
    ));

    // F-088 / zero-tensor edge case: when the primal has no tensor-typed
    // params, produce a valid companion with all params (including
    // non-tensor), upstream, and an empty gradient tuple.
    // A primal with NO params at all is still rejected.
    if selected_inputs.is_empty() && selected_record.is_none() {
        if primal.params.is_empty() {
            return Err(vec![ReverseAdError::ResultInvalid {
                message: "no parameters for gradient computation".to_owned(),
                issue: "reverse_ad_no_tensor_params",
                span: primal.span,
            }]);
        }
        // The companion returns the empty gradient tuple (unit type); it
        // must already be interned — fail closed rather than emitting a
        // phantom type id that later type lookups would dereference out of
        // bounds.
        let empty_tuple_ty = types.find_tuple(&[]).ok_or_else(|| {
            vec![ReverseAdError::TypeAbsent {
                detail: "no interned unit (empty tuple) type for the empty gradient tuple"
                    .to_owned(),
                issue: "reverse_ad_missing_unit_type",
                span: primal.body.span,
            }]
        })?;
        let result_value = names.value();
        let companion_body = AirBlock::new(
            vec![AirBinding {
                value: result_value,
                expr: AirExpr::Tuple(Vec::new()),
                ty: empty_tuple_ty,
                span: primal.body.span,
                role: AirOriginRole::Primal,
            }],
            Some(result_value),
            primal.body.span,
        );

        let companion = AirFunction {
            id: AirFunctionId(0),
            source: companion_def_id,
            name: companion_name,
            params: companion_params,
            body: companion_body,
            return_ty: empty_tuple_ty,
            span: primal.span,
            role: AirOriginRole::Primal,
            device: primal.device,
        };

        // F9: Validate generated AIR.
        let companion_program = crate::AirProgram {
            functions: vec![companion.clone()],
        };
        crate::validate_program(&companion_program).map_err(|errors| {
            errors
                .into_iter()
                .map(|e| ReverseAdError::ResultInvalid {
                    message: e.message,
                    issue: e.issue,
                    span: e.span,
                })
                .collect::<Vec<_>>()
        })?;

        if let (Some((spec, _)), Some(saves_ty)) = (saved, saves_ty) {
            let forward_saved =
                build_forward_saved_function(primal, names, types, spec, saves_ty, &[], &[])?;
            return Ok((
                companion.clone(),
                Some(SavedCompanionPair {
                    forward_saved,
                    backward: companion,
                    saves_def_id: spec.saves_def_id,
                    saves_fields: Vec::new(),
                }),
            ));
        }

        return Ok((companion, None));
    }

    // ── F3: Forward replay (Stage B) ──────────────────────────────
    // Pre-build a literal lookup from the primal's top-level bindings so
    // that replay_forward can evaluate literal If/Match conditions at
    // transform time and select the correct branch result.
    let literal_map = build_literal_map(&primal.body);

    // Use the companion param values as the identity-mapped params for replay.
    // Pass the primal→companion param_remap so that replay_forward can map
    // primal AirValueIds in body bindings to companion-side AirValueIds.
    let (replayed_bindings, remap) =
        replay_forward(&primal.body, names, &param_remap, &literal_map)?;

    let primal_result = primal.body.result.ok_or_else(|| {
        vec![ReverseAdError::ResultInvalid {
            message: "primal AIR block has no result value".to_owned(),
            issue: "reverse_ad_no_result",
            span: primal.body.span,
        }]
    })?;
    let replayed_result = remap.get(&primal_result).copied().ok_or_else(|| {
        vec![ReverseAdError::ResultInvalid {
            message: format!("replay did not remap result value a{}", primal_result.0),
            issue: "reverse_ad_result_not_remapped",
            span: primal.body.span,
        }]
    })?;

    // ── Build companion body ──────────────────────────────────────
    // Build a type map from replayed value IDs to their TypeId.
    // This includes companion param types and replayed binding types.
    let mut replay_type_map: FxHashMap<AirValueId, TypeId> = FxHashMap::default();
    for input in &primal.params {
        let companion_val = param_remap[&input.value];
        replay_type_map.insert(companion_val, input.ty);
    }
    for rb in &replayed_bindings {
        replay_type_map.insert(rb.value, rb.ty);
    }

    // The companion body starts with the replayed primal bindings.
    let mut body_bindings: Vec<AirBinding> = replayed_bindings.clone();

    // ── AT1-2: thread the failed-lane carrier into the walk ───────
    // The AT1-1 identity must agree with the primal's actual operands:
    // the lane-status mask is caller-built at the boundary (a tensor
    // param), its type is the identity's lane type, and the guarded value
    // is defined by the primal body with the mask's shape. Any
    // disagreement is a named decline, never a silently unmasked walk.
    let failed_lane_thread = match failed_lane {
        None => None,
        Some(carrier) => {
            let lane_param = primal
                .params
                .iter()
                .find(|p| p.value == carrier.lane_status)
                .ok_or_else(|| {
                    vec![ReverseAdError::ExpressionUnsupported {
                        message: format!(
                            "failed-lane carrier operand a{} is not a parameter of the primal; the 0/1 lane-status mask must be caller-built at the boundary",
                            carrier.lane_status.0
                        ),
                        issue: "reverse_ad_failed_lane_operand_absent",
                        span: primal.body.span,
                    }]
                })?;
            if !types.equals(lane_param.ty, carrier.identity.lane_ty) {
                return Err(vec![ReverseAdError::ExpressionUnsupported {
                    message: format!(
                        "failed-lane identity records lane type id {} but boundary operand a{} has type id {}; the AT1-1 identity and the lane-status operand must agree",
                        carrier.identity.lane_ty.0, carrier.lane_status.0, lane_param.ty.0
                    ),
                    issue: "reverse_ad_failed_lane_type_mismatch",
                    span: lane_param.span,
                }]);
            }
            let lane_status = remap.get(&carrier.lane_status).copied().ok_or_else(|| {
                vec![ReverseAdError::ExpressionUnsupported {
                    message: format!(
                        "lane-status operand a{} was not replayed",
                        carrier.lane_status.0
                    ),
                    issue: "reverse_ad_failed_lane_operand_absent",
                    span: lane_param.span,
                }]
            })?;
            let guarded_value = remap.get(&carrier.guarded_value).copied().ok_or_else(|| {
                vec![ReverseAdError::ExpressionUnsupported {
                    message: format!(
                        "guarded value a{} is not defined by the primal body",
                        carrier.guarded_value.0
                    ),
                    issue: "reverse_ad_failed_value_absent",
                    span: primal.body.span,
                }]
            })?;
            let guarded_ty = replay_type_map
                .get(&guarded_value)
                .copied()
                .ok_or_else(|| {
                    vec![ReverseAdError::ExpressionUnsupported {
                        message: format!(
                            "no replay type recorded for guarded value a{}",
                            carrier.guarded_value.0
                        ),
                        issue: "reverse_ad_failed_value_absent",
                        span: primal.body.span,
                    }]
                })?;
            if !types.equals(guarded_ty, lane_param.ty) {
                return Err(vec![ReverseAdError::ExpressionUnsupported {
                    message: format!(
                        "guarded value a{} has type id {} but the lane-status operand has type id {}; the seam mask must be same-shape",
                        carrier.guarded_value.0, guarded_ty.0, lane_param.ty.0
                    ),
                    issue: "reverse_ad_failed_lane_shape_mismatch",
                    span: primal.body.span,
                }]);
            }
            Some(FailedLaneThread {
                identity: carrier.identity,
                lane_status,
                guarded_value,
            })
        }
    };

    let field_origins = match selected_record.as_ref() {
        Some((input, _, _)) => Some(record_field_origins(
            &replayed_bindings,
            replayed_result,
            param_remap[&input.value],
        )?),
        None => None,
    };
    let record_leaf_values: FxHashSet<AirValueId> =
        match (record_projection, field_origins.as_ref()) {
            (Some(projection), Some(origins)) => origins
                .iter()
                .filter(|(_, path)| {
                    projection
                        .schema_leaves()
                        .iter()
                        .any(|leaf| leaf.key.path == **path)
                })
                .map(|(&value, _)| value)
                .collect(),
            _ => FxHashSet::default(),
        };

    // A named tensor selection makes every unselected tensor param a dead leaf: no
    // VJP accumulates into it, so its gradient contribution is never computed. An
    // unselected weight still reaches selected gradients through the operands its
    // consumers read. A record projection is not a tensor selection: its companion
    // keeps the replay and tensor cotangents it always had.
    let named_selection = selected_sources.is_some() && selected_record.is_none();
    let dead_leaves: FxHashSet<AirValueId> = if named_selection {
        let mut leaves: FxHashSet<AirValueId> = primal
            .params
            .iter()
            .filter(|input| !selected_inputs.iter().any(|s| s.value == input.value))
            .map(|input| param_remap[&input.value])
            .collect();
        for binding in &replayed_bindings {
            if let AirExpr::Field { object, .. } = binding.expr
                && leaves.contains(&object)
            {
                leaves.insert(binding.value);
            }
        }
        leaves
    } else {
        FxHashSet::default()
    };

    // Pre-plan the `Saves` field of every call site that targets a staged
    // saved callee: the walk projects the callee bundle from this companion's
    // own `Saves` parameter under the planned symbol, and `forward_saved`
    // materializes the same field. Keyed by the replay binding index, which is
    // stable across the companion replay and the `forward_saved` replay;
    // value ids are not (the builder replays with a fresh allocator).
    let callee_saves_plan: CalleeSavesPlan = match saved.as_mut() {
        Some((_, interner)) => replayed_bindings
            .iter()
            .enumerate()
            .filter_map(|(index, binding)| {
                let AirExpr::Call { callee, .. } = &binding.expr else {
                    return None;
                };
                callee_companions
                    .get(callee)?
                    .saves
                    .as_ref()
                    .map(|_| (index, interner.intern(&format!("__save_callee_{index}"))))
            })
            .collect(),
        None => FxHashMap::default(),
    };

    // F4: Seed cotangent map — handled by the reverse walk.
    let mut cotangents: FxHashMap<AirValueId, AirValueId> = FxHashMap::default();
    // Invert primal→replayed so VJP origins point at the primal value space.
    let replay_to_primal: FxHashMap<AirValueId, AirValueId> = remap
        .iter()
        .map(|(&primal, &replayed)| (replayed, primal))
        .collect();
    // F5-6: Reverse VJP walk. Record field reads terminate in their path
    // accumulator; frozen leaves keep their primal values and drop only here.
    let mut walk = ReverseWalk {
        block_bindings: &replayed_bindings,
        replay_type_map: &replay_type_map,
        replay_to_primal: &replay_to_primal,
        upstream_ty,
        emitter: VjpEmitter::new(&mut body_bindings, &mut cotangents, names, types, primal.id),
        env: VjpEnv {
            types,
            matmul_transpose_types,
            callee_companions,
            combine_primals,
        },
        failed_lane: failed_lane_thread.as_ref(),
        record_leaf_values: Some(&record_leaf_values),
        dead_leaves: named_selection.then_some(&dead_leaves),
        saves_param: saved_param_value,
        callee_saves_plan: &callee_saves_plan,
        emitted_callee_saves: Vec::new(),
    };
    walk.emitter.dead_targets = named_selection.then_some(&dead_leaves);
    walk_block_reverse_with_failed_lane(&mut walk, replayed_result, upstream_value)?;

    // Nested saved callees the backward companion actually calls, in walk
    // order. Sorted by descending call index so the `forward_saved`
    // materialization can splice without shifting a later entry's index.
    let mut callee_saves_entries: Vec<EmittedCalleeSaves> =
        std::mem::take(&mut walk.emitted_callee_saves);
    callee_saves_entries
        .sort_by(|left, right| right.call_binding_index.cmp(&left.call_binding_index));

    // Post-walk VJP scaffolding (zero fills, record assembly, result tuple)
    // points at the primal result binding — parameters are not valid
    // `primal_bind` targets.
    let vjp_scaffold_role = AirOriginRole::Vjp {
        primal_fn: primal.id,
        primal_bind: primal_result,
    };

    let record_cotangents = match (record_projection, field_origins.as_ref()) {
        (Some(projection), Some(origins)) => accumulate_record_field_cotangents(
            projection,
            origins,
            &replayed_bindings,
            &cotangents,
            &replay_to_primal,
            primal.id,
            vjp_scaffold_role,
            &mut body_bindings,
            names,
        ),
        _ => FxHashMap::default(),
    };

    // F7: Generate typed zeros for disconnected selected tensor inputs.
    for input in &selected_inputs {
        let companion_input_val = param_remap[&input.value];
        cotangents.entry(companion_input_val).or_insert_with(|| {
            let zero_value = names.value();
            let zero_lit = names.value();
            let element_ty = tensor_element_type(input.ty, types);
            let zero = match types.get(types.peel_access_marker(element_ty).1) {
                Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
                | Type::SizedNumeric(Primitive::Int, _) => AirLiteral::Int(0),
                _ => AirLiteral::Float(0.0),
            };
            body_bindings.push(AirBinding {
                value: zero_lit,
                expr: AirExpr::Literal(zero),
                // A scalar literal binds as the element type; the Fill below
                // carries the tensor shape. A Float literal bound with the
                // tensor type reaches clif-jit as a Float value in a Tensor
                // slot and declines the program.
                ty: element_ty,
                span: input.span,
                role: vjp_scaffold_role,
            });
            body_bindings.push(AirBinding {
                value: zero_value,
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Fill,
                    args: vec![companion_input_val, zero_lit],
                },
                ty: input.ty,
                span: input.span,
                role: vjp_scaffold_role,
            });
            zero_value
        });
    }

    // F8: Assemble the selected record slot, then the shared positional tuple.
    let record_result = if let Some((input, gradient_ty, plan)) = selected_record.as_ref() {
        Some(build_record_gradient(
            input.ty,
            param_remap[&input.value],
            *gradient_ty,
            plan,
            &record_cotangents,
            &mut body_bindings,
            names,
            types,
            input.span,
            vjp_scaffold_role,
            &mut Vec::new(),
        )?)
    } else {
        None
    };
    // Slots follow primal parameter declaration order, the same order the shared
    // companion ABI plans them in: a selected tensor parameter contributes its own
    // type, the selected record parameter its planned `gradient_type`. Ordering by
    // kind instead would disagree with the semantic signature whenever the record
    // parameter is not declared last.
    let mut gradient_types: Vec<TypeId> = Vec::with_capacity(selected_inputs.len() + 1);
    let mut result_elems: Vec<AirValueId> = Vec::with_capacity(selected_inputs.len() + 1);
    // A named selection is already in tuple order; the default ABI walks declaration order.
    let slot_params: Vec<&AirParam> = if named_selection {
        selected_inputs.clone()
    } else {
        primal.params.iter().collect()
    };
    for param in &slot_params {
        if let Some(input) = selected_inputs
            .iter()
            .find(|input| input.value == param.value)
        {
            gradient_types.push(input.ty);
            let companion_val = param_remap[&input.value];
            result_elems.push(cotangents.get(&companion_val).copied().ok_or_else(|| {
                vec![ReverseAdError::ResultInvalid {
                    message: format!(
                        "no cotangent for selected input a{} after zero-fill",
                        input.value.0
                    ),
                    issue: "reverse_ad_missing_cotangent",
                    span: input.span,
                }]
            })?);
        } else if let Some((_, gradient_ty, _)) = selected_record
            .as_ref()
            .filter(|(input, _, _)| input.value == param.value)
        {
            gradient_types.push(*gradient_ty);
            result_elems.push(record_result.ok_or_else(|| {
                vec![ReverseAdError::ResultInvalid {
                    message: "selected record slot has no assembled gradient tuple element"
                        .to_owned(),
                    issue: "reverse_ad_missing_record_gradient_type",
                    span: param.span,
                }]
            })?);
        }
    }
    // The companion's return type is the tuple of gradient types. It must
    // already be interned (this walk only holds `&TypeTable`); fail closed
    // rather than emitting a phantom type id that later type lookups would
    // dereference out of bounds.
    let return_ty = types.find_tuple(&gradient_types).ok_or_else(|| {
        vec![ReverseAdError::TypeAbsent {
            detail: format!(
                "no interned tuple type for the gradient tuple of {} element(s)",
                gradient_types.len()
            ),
            issue: "reverse_ad_missing_gradient_tuple_type",
            span: primal.body.span,
        }]
    })?;

    let result_value = names.value();
    body_bindings.push(AirBinding {
        value: result_value,
        expr: AirExpr::Tuple(result_elems),
        ty: return_ty,
        span: primal.body.span,
        role: vjp_scaffold_role,
    });

    if let (Some((spec, interner)), Some(saved_param_val), Some(saves_ty)) =
        (saved, saved_param_value, saves_ty)
    {
        let pruned = prune_dead_replays(body_bindings, result_value);
        let replayed_value_set: FxHashSet<AirValueId> =
            replayed_bindings.iter().map(|b| b.value).collect();
        let vjp_only: Vec<AirBinding> = pruned
            .into_iter()
            .filter(|b| !replayed_value_set.contains(&b.value))
            .collect();
        let mut vjp_referenced: FxHashSet<AirValueId> = FxHashSet::default();
        let mut ops = Vec::new();
        for binding in &vjp_only {
            ops.clear();
            collect_expr_values(&binding.expr, &mut ops);
            vjp_referenced.extend(ops.drain(..));
        }

        let mut saved_items: Vec<(usize, AirValueId, TypeId, Symbol)> = Vec::new();
        let mut kept_constants: Vec<AirBinding> = Vec::new();
        for (idx, rb) in replayed_bindings.iter().enumerate() {
            if !vjp_referenced.contains(&rb.value) {
                continue;
            }
            if matches!(rb.expr, AirExpr::Literal(_) | AirExpr::ShapeSize { .. }) {
                kept_constants.push(rb.clone());
                continue;
            }
            let field_sym = interner.intern(&format!("__save_{}", saved_items.len()));
            saved_items.push((idx, rb.value, rb.ty, field_sym));
        }

        let mut backward_bindings =
            Vec::with_capacity(saved_items.len() + kept_constants.len() + vjp_only.len());
        for &(idx, val_id, val_ty, field_sym) in &saved_items {
            let role = match replay_to_primal.get(&val_id).copied() {
                Some(primal_bind) => AirOriginRole::Vjp {
                    primal_fn: primal.id,
                    primal_bind,
                },
                None => AirOriginRole::Primal,
            };
            backward_bindings.push(AirBinding {
                value: val_id,
                expr: AirExpr::Field {
                    object: saved_param_val,
                    field: AirFieldKey::Name(field_sym),
                },
                ty: val_ty,
                span: replayed_bindings[idx].span,
                role,
            });
        }
        backward_bindings.extend(kept_constants);
        backward_bindings.extend(vjp_only);

        let companion_body = AirBlock::new(backward_bindings, Some(result_value), primal.body.span);
        let companion = AirFunction {
            id: AirFunctionId(0),
            source: companion_def_id,
            name: companion_name,
            params: companion_params,
            body: companion_body,
            return_ty,
            span: primal.span,
            role: AirOriginRole::Primal,
            device: primal.device,
        };
        let companion_program = crate::AirProgram {
            functions: vec![companion.clone()],
        };
        crate::validate_program(&companion_program).map_err(|errors| {
            errors
                .into_iter()
                .map(|e| ReverseAdError::ValidationFailure {
                    message: e.message,
                    issue: e.issue,
                    span: e.span,
                })
                .collect::<Vec<_>>()
        })?;

        let saved_indices_and_names: Vec<(usize, Symbol)> = saved_items
            .iter()
            .map(|&(idx, _, _, sym)| (idx, sym))
            .collect();
        let saves_fields: Vec<(Symbol, TypeId)> = saved_items
            .iter()
            .map(|&(_, _, ty, sym)| (sym, ty))
            .chain(
                callee_saves_entries
                    .iter()
                    .map(|entry| (entry.field_sym, entry.saves_ty)),
            )
            .collect();
        let forward_saved = build_forward_saved_function(
            primal,
            names,
            types,
            spec,
            saves_ty,
            &saved_indices_and_names,
            &callee_saves_entries,
        )?;
        return Ok((
            companion.clone(),
            Some(SavedCompanionPair {
                forward_saved,
                backward: companion,
                saves_def_id: spec.saves_def_id,
                saves_fields,
            }),
        ));
    }

    // Under a named selection, replayed forward bindings that no live VJP reads are
    // dropped; the default companion keeps every replay.
    let body_bindings = if named_selection {
        prune_dead_replays(body_bindings, result_value)
    } else {
        body_bindings
    };

    let companion_body = AirBlock::new(body_bindings, Some(result_value), primal.body.span);

    let companion = AirFunction {
        id: AirFunctionId(0),
        source: companion_def_id,
        name: companion_name,
        params: companion_params,
        body: companion_body,
        return_ty,
        span: primal.span,
        role: AirOriginRole::Primal,
        device: primal.device,
    };

    // F9: Validate generated AIR.
    let companion_program = crate::AirProgram {
        functions: vec![companion.clone()],
    };
    crate::validate_program(&companion_program).map_err(|errors| {
        errors
            .into_iter()
            .map(|e| ReverseAdError::ValidationFailure {
                message: e.message,
                issue: e.issue,
                span: e.span,
            })
            .collect::<Vec<_>>()
    })?;

    Ok((companion, None))
}

#[allow(clippy::too_many_arguments)]
fn build_forward_saved_function(
    primal: &AirFunction,
    names: &mut crate::AirNameAllocator,
    types: &TypeTable,
    spec: SavedCompanionSpec,
    saves_ty: TypeId,
    saved_indices_and_names: &[(usize, Symbol)],
    callee_saves: &[EmittedCalleeSaves],
) -> Result<AirFunction, Vec<ReverseAdError>> {
    let mut forward_params = Vec::with_capacity(primal.params.len());
    let mut param_remap: FxHashMap<AirValueId, AirValueId> = FxHashMap::default();
    for input in &primal.params {
        let new_value = names.value();
        param_remap.insert(input.value, new_value);
        forward_params.push(AirParam {
            value: new_value,
            source: input.source,
            name: input.name,
            ty: input.ty,
            mode: radix_hir::HirParamMode::Owned,
            span: input.span,
        });
    }

    let literal_map = build_literal_map(&primal.body);
    let (mut fwd_bindings, fwd_remap) =
        replay_forward(&primal.body, names, &param_remap, &literal_map)?;
    let primal_result = primal.body.result.ok_or_else(|| {
        vec![ReverseAdError::ResultInvalid {
            message: "primal AIR block has no result value".to_owned(),
            issue: "reverse_ad_no_result",
            span: primal.body.span,
        }]
    })?;
    let fwd_result = fwd_remap.get(&primal_result).copied().ok_or_else(|| {
        vec![ReverseAdError::ResultInvalid {
            message: format!(
                "forward_saved replay did not remap result value a{}",
                primal_result.0
            ),
            issue: "reverse_ad_result_not_remapped",
            span: primal.body.span,
        }]
    })?;

    // Captured before the staged-callee rewrites: those splice bindings in
    // above them and shift raw indices, while these values keep their identity.
    let saved_field_values: Vec<(Symbol, AirValueId)> = saved_indices_and_names
        .iter()
        .map(|&(idx, name)| (name, fwd_bindings[idx].value))
        .collect();

    // Materialize each nested saved callee the backward companion reads. The
    // staged callee companion produces (Y, Saves) in one call: the Y field
    // takes the replayed call binding's place, and the callee bundle joins the
    // outer Saves struct under the pre-planned field symbol. Entries arrive
    // sorted by descending binding index, so splicing never shifts a later
    // index. The pair type is the callee companion's own return identity — the
    // same logical shape can carry several interned spellings, so the (Y,
    // Saves) tuple is never re-derived from the call binding's type.
    let mut callee_saves_fields: Vec<AirStructField> = Vec::with_capacity(callee_saves.len());
    for entry in callee_saves {
        let index = entry.call_binding_index;
        let (args, span, call_role) = match fwd_bindings.get(index) {
            Some(AirBinding {
                expr: AirExpr::Call { args, .. },
                span,
                role,
                ..
            }) => (args.clone(), *span, *role),
            other => {
                return Err(vec![ReverseAdError::TypeAbsent {
                    detail: format!(
                        "planned forward_saved materialization at replay binding {index} found {other:?} instead of a call binding"
                    ),
                    issue: "reverse_ad_callee_saves_binding_absent",
                    span: primal.body.span,
                }]);
            }
        };
        let (y_ty, saves_field_ty) = match types.get(entry.pair_ty) {
            Type::Tuple(elems) if elems.len() == 2 => (elems[0], elems[1]),
            other => {
                return Err(vec![ReverseAdError::TypeAbsent {
                    detail: format!(
                        "nested forward_saved companion pair type id {} is {other:?}, not a (Y, Saves) tuple",
                        entry.pair_ty.0
                    ),
                    issue: "reverse_ad_missing_forward_saved_tuple_type",
                    span,
                }]);
            }
        };
        let pair_value = names.value();
        let saves_value = names.value();
        let original_value = fwd_bindings[index].value;
        let staged = [
            AirBinding {
                value: pair_value,
                expr: AirExpr::Call {
                    callee: entry.forward_saved_def_id,
                    args,
                },
                ty: entry.pair_ty,
                span,
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: original_value,
                expr: AirExpr::Field {
                    object: pair_value,
                    field: AirFieldKey::Position(0),
                },
                ty: y_ty,
                span,
                // The projection keeps the replayed call's value id, so it
                // must keep that call's origin (the lane that produced it).
                // The fresh pair and Saves bindings stay Primal.
                role: call_role,
            },
            AirBinding {
                value: saves_value,
                expr: AirExpr::Field {
                    object: pair_value,
                    field: AirFieldKey::Position(1),
                },
                ty: saves_field_ty,
                span,
                role: AirOriginRole::Primal,
            },
        ];
        fwd_bindings.splice(index..=index, staged);
        callee_saves_fields.push(AirStructField {
            name: entry.field_sym,
            value: saves_value,
        });
    }

    let struct_fields: Vec<AirStructField> = saved_field_values
        .into_iter()
        .map(|(name, value)| AirStructField { name, value })
        .chain(callee_saves_fields)
        .collect();
    let saves_val = names.value();
    fwd_bindings.push(AirBinding {
        value: saves_val,
        expr: AirExpr::Struct {
            def_id: spec.saves_def_id,
            fields: struct_fields,
        },
        ty: saves_ty,
        span: primal.body.span,
        role: AirOriginRole::Primal,
    });

    let value_and_saves_ty = types
        .find_tuple(&[primal.return_ty, saves_ty])
        .ok_or_else(|| {
            vec![ReverseAdError::TypeAbsent {
                detail: "no interned (Y, Saves) tuple type for forward_saved companion".to_owned(),
                issue: "reverse_ad_missing_forward_saved_tuple_type",
                span: primal.body.span,
            }]
        })?;
    let ret_val = names.value();
    fwd_bindings.push(AirBinding {
        value: ret_val,
        expr: AirExpr::Tuple(vec![fwd_result, saves_val]),
        ty: value_and_saves_ty,
        span: primal.body.span,
        role: AirOriginRole::Primal,
    });

    let forward_saved = AirFunction {
        id: AirFunctionId(0),
        source: spec.forward_saved_def_id,
        name: spec.forward_saved_name,
        params: forward_params,
        body: AirBlock::new(fwd_bindings, Some(ret_val), primal.body.span),
        return_ty: value_and_saves_ty,
        span: primal.span,
        role: AirOriginRole::Primal,
        device: primal.device,
    };
    let program = crate::AirProgram {
        functions: vec![forward_saved.clone()],
    };
    crate::validate_program(&program).map_err(|errors| {
        errors
            .into_iter()
            .map(|e| ReverseAdError::ValidationFailure {
                message: e.message,
                issue: e.issue,
                span: e.span,
            })
            .collect::<Vec<_>>()
    })?;
    Ok(forward_saved)
}

/// Drop bindings no live binding reads, keeping the survivors in their original order.
///
/// Liveness starts at `result` and walks the bindings in reverse: a binding is live
/// when its value is read by a live binding. Order is never changed, so live sums
/// keep their accumulation order. A binding carrying a nested block keeps every
/// value that block defines: this pass reads direct operands only and must not
/// prune under a control-flow seam it cannot see into.
fn prune_dead_replays(bindings: Vec<AirBinding>, result: AirValueId) -> Vec<AirBinding> {
    let mut live: FxHashSet<AirValueId> = FxHashSet::default();
    live.insert(result);
    let mut operands: Vec<AirValueId> = Vec::new();
    for binding in bindings.iter().rev() {
        if !live.contains(&binding.value) {
            continue;
        }
        operands.clear();
        collect_expr_values(&binding.expr, &mut operands);
        for operand in operands.drain(..) {
            live.insert(operand);
        }
    }
    bindings
        .into_iter()
        .filter(|binding| live.contains(&binding.value))
        .collect()
}

/// Push every value a binding expression reads, including values defined by nested blocks.
fn collect_expr_values(expr: &AirExpr, out: &mut Vec<AirValueId>) {
    match expr {
        AirExpr::Copy(value) => out.push(*value),
        AirExpr::Literal(_) | AirExpr::Unit | AirExpr::ShapeSize { .. } => {}
        AirExpr::Unary { operand, .. } | AirExpr::Materialize { value: operand, .. } => {
            out.push(*operand);
        }
        AirExpr::Binary { lhs, rhs, .. } => out.extend([*lhs, *rhs]),
        AirExpr::Field { object, .. } => out.push(*object),
        AirExpr::Index { object, index } => out.extend([*object, *index]),
        AirExpr::Range { start, end, step } => {
            out.push(*start);
            out.push(*end);
            out.extend(*step);
        }
        AirExpr::Array(values) | AirExpr::Tuple(values) => out.extend(values.iter().copied()),
        AirExpr::Struct { fields, .. } | AirExpr::Record { fields } => {
            out.extend(fields.iter().map(|field| field.value));
        }
        AirExpr::Block(block) => collect_block_values(block, out),
        AirExpr::If {
            cond,
            then_block,
            else_block,
        } => {
            out.push(*cond);
            collect_block_values(then_block, out);
            if let Some(block) = else_block {
                collect_block_values(block, out);
            }
        }
        AirExpr::Match { scrutinees, arms } => {
            out.extend(scrutinees.iter().copied());
            for arm in arms {
                collect_block_values(&arm.body, out);
            }
        }
        AirExpr::Call { args, .. } => out.extend(args.iter().copied()),
        AirExpr::TensorOp { args, .. }
        | AirExpr::ScaledContraction { args, .. }
        | AirExpr::RoutedContraction { args, .. } => {
            out.extend(args.iter().copied());
        }
    }
}

/// Keep a nested block whole: push each value it defines and each value its bindings read.
fn collect_block_values(block: &AirBlock, out: &mut Vec<AirValueId>) {
    for binding in &block.bindings {
        out.push(binding.value);
        collect_expr_values(&binding.expr, out);
    }
    out.extend(block.result);
}

/// Refuse syntactically tied selected leaves in a record constructor passed to a parameter.
///
/// This checks AIR value identity through `Copy` bindings only; it does no alias analysis.
/// An opaque argument (such as a parameter or call result) is accepted. Called at the
/// selected record argument's call site in the reverse walk before emitting the callee VJP.
pub fn refuse_tied_record_argument(
    bindings: &[AirBinding],
    argument: AirValueId,
    projection: &RecordProjection,
) -> Result<(), Vec<ReverseAdError>> {
    let by_value: FxHashMap<AirValueId, &AirBinding> = bindings
        .iter()
        .map(|binding| (binding.value, binding))
        .collect();
    let selected: FxHashSet<FieldPath> = projection
        .leaves()
        .iter()
        .map(|leaf| leaf.key.path.clone())
        .collect();
    let mut selected_values = Vec::new();
    collect_record_argument_leaves(
        argument,
        &mut Vec::new(),
        &by_value,
        &selected,
        &mut FxHashSet::default(),
        &mut selected_values,
    );
    selected_values.sort_by(|(left_path, left_value, _), (right_path, right_value, _)| {
        left_path
            .iter()
            .map(|symbol| symbol.0)
            .cmp(right_path.iter().map(|symbol| symbol.0))
            .then_with(|| left_value.cmp(right_value))
    });

    let mut first_path_by_value: FxHashMap<AirValueId, FieldPath> = FxHashMap::default();
    for (path, value, span) in selected_values {
        if let Some(first_path) = first_path_by_value.get(&value) {
            if first_path != &path {
                return Err(vec![ReverseAdError::ExpressionUnsupported {
                    message: format!(
                        "selected record field paths {first_path:?} and {path:?} both resolve to AIR value {}",
                        value.0
                    ),
                    issue: "reverse_ad_record_tied_weight_unsettled",
                    span,
                }]);
            }
        } else {
            first_path_by_value.insert(value, path);
        }
    }
    Ok(())
}

fn collect_record_argument_leaves(
    value: AirValueId,
    path: &mut FieldPath,
    by_value: &FxHashMap<AirValueId, &AirBinding>,
    selected: &FxHashSet<FieldPath>,
    ancestors: &mut FxHashSet<AirValueId>,
    leaves: &mut Vec<(FieldPath, AirValueId, Span)>,
) {
    let root = peel_record_copy(value, by_value);
    let Some(binding) = by_value.get(&root).copied() else {
        return;
    };
    let fields = match &binding.expr {
        AirExpr::Record { fields } | AirExpr::Struct { fields, .. } => fields,
        _ => return,
    };
    if !ancestors.insert(root) {
        return;
    }
    for field in fields {
        path.push(field.name);
        if selected.contains(path) {
            leaves.push((
                path.clone(),
                peel_record_copy(field.value, by_value),
                binding.span,
            ));
        } else {
            collect_record_argument_leaves(
                field.value,
                path,
                by_value,
                selected,
                ancestors,
                leaves,
            );
        }
        path.pop();
    }
    ancestors.remove(&root);
}

fn peel_record_copy(
    mut value: AirValueId,
    by_value: &FxHashMap<AirValueId, &AirBinding>,
) -> AirValueId {
    let mut seen = FxHashSet::default();
    while seen.insert(value) {
        let Some(binding) = by_value.get(&value) else {
            break;
        };
        let AirExpr::Copy(source) = &binding.expr else {
            break;
        };
        value = *source;
    }
    value
}

fn record_field_origins(
    replayed: &[AirBinding],
    replayed_result: AirValueId,
    root_value: AirValueId,
) -> Result<FxHashMap<AirValueId, FieldPath>, Vec<ReverseAdError>> {
    let mut origins = FxHashMap::default();
    origins.insert(root_value, Vec::new());
    let mut root_aliases = FxHashSet::default();
    root_aliases.insert(root_value);
    for binding in replayed {
        match &binding.expr {
            AirExpr::Field {
                object,
                field: AirFieldKey::Name(label),
            } => {
                if let Some(parent) = origins.get(object) {
                    let mut path = parent.clone();
                    path.push(*label);
                    origins.insert(binding.value, path);
                }
            }
            AirExpr::Copy(source) => {
                if let Some(path) = origins.get(source).cloned() {
                    if path.is_empty() {
                        root_aliases.insert(binding.value);
                    }
                    origins.insert(binding.value, path);
                }
            }
            other => {
                if expr_uses_any_value(other, &root_aliases) {
                    return Err(vec![ReverseAdError::ExpressionUnsupported {
                        message: format!(
                            "record parameter root a{} cannot be used in a non-field expression",
                            root_value.0
                        ),
                        issue: "reverse_ad_record_root_use_unsupported",
                        span: binding.span,
                    }]);
                }
            }
        }
    }
    if root_aliases.contains(&replayed_result) {
        let span = replayed
            .last()
            .map_or_else(Span::default, |binding| binding.span);
        return Err(vec![ReverseAdError::ExpressionUnsupported {
            message: format!(
                "record parameter root a{} cannot be returned directly",
                root_value.0
            ),
            issue: "reverse_ad_record_root_use_unsupported",
            span,
        }]);
    }
    Ok(origins)
}

fn expr_uses_any_value(expr: &AirExpr, targets: &FxHashSet<AirValueId>) -> bool {
    let contains = |values: &[AirValueId]| values.iter().any(|value| targets.contains(value));
    match expr {
        AirExpr::Copy(value) => targets.contains(value),
        AirExpr::Unary { operand, .. } | AirExpr::Materialize { value: operand, .. } => {
            targets.contains(operand)
        }
        AirExpr::Binary { lhs, rhs, .. } => targets.contains(lhs) || targets.contains(rhs),
        AirExpr::Field { object, .. } => targets.contains(object),
        AirExpr::Index { object, index } => targets.contains(object) || targets.contains(index),
        AirExpr::Range { start, end, step } => {
            targets.contains(start)
                || targets.contains(end)
                || step.is_some_and(|value| targets.contains(&value))
        }
        AirExpr::Array(values)
        | AirExpr::Tuple(values)
        | AirExpr::ScaledContraction { args: values, .. }
        | AirExpr::RoutedContraction { args: values, .. }
        | AirExpr::TensorOp { args: values, .. }
        | AirExpr::Call { args: values, .. } => contains(values),
        AirExpr::Struct { fields, .. } | AirExpr::Record { fields } => {
            fields.iter().any(|field| targets.contains(&field.value))
        }
        AirExpr::If {
            cond,
            then_block,
            else_block,
        } => {
            targets.contains(cond)
                || block_uses_any_value(then_block, targets)
                || else_block
                    .as_ref()
                    .is_some_and(|block| block_uses_any_value(block, targets))
        }
        AirExpr::Match { scrutinees, arms } => {
            contains(scrutinees)
                || arms
                    .iter()
                    .any(|arm| block_uses_any_value(&arm.body, targets))
        }
        AirExpr::Block(block) => block_uses_any_value(block, targets),
        AirExpr::Literal(_) | AirExpr::Unit | AirExpr::ShapeSize { .. } => false,
    }
}

fn block_uses_any_value(block: &AirBlock, targets: &FxHashSet<AirValueId>) -> bool {
    block.result.is_some_and(|value| targets.contains(&value))
        || block
            .bindings
            .iter()
            .any(|binding| expr_uses_any_value(&binding.expr, targets))
}

#[cfg(test)]
#[path = "transform_test.rs"]
mod record_root_use_tests;

#[allow(clippy::too_many_arguments)]
fn accumulate_record_field_cotangents(
    projection: &RecordProjection,
    origins: &FxHashMap<AirValueId, FieldPath>,
    replayed: &[AirBinding],
    cotangents: &FxHashMap<AirValueId, AirValueId>,
    replay_to_primal: &FxHashMap<AirValueId, AirValueId>,
    primal_fn: AirFunctionId,
    scaffold_role: AirOriginRole,
    body: &mut Vec<AirBinding>,
    names: &mut crate::AirNameAllocator,
) -> FxHashMap<FieldPath, AirValueId> {
    let selected: FxHashSet<FieldPath> = projection
        .leaves()
        .iter()
        .map(|leaf| leaf.key.path.clone())
        .collect();
    let mut by_path = FxHashMap::default();
    for binding in replayed {
        if !matches!(binding.expr, AirExpr::Field { .. }) {
            continue;
        }
        let Some(path) = origins
            .get(&binding.value)
            .filter(|path| selected.contains(*path))
        else {
            continue;
        };
        let Some(&contribution) = cotangents.get(&binding.value) else {
            continue;
        };
        if let Some(&existing) = by_path.get(path) {
            let sum = names.value();
            let role = replay_to_primal.get(&binding.value).copied().map_or(
                scaffold_role,
                |primal_bind| AirOriginRole::Vjp {
                    primal_fn,
                    primal_bind,
                },
            );
            body.push(AirBinding {
                value: sum,
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Add,
                    args: vec![existing, contribution],
                },
                ty: binding.ty,
                span: binding.span,
                role,
            });
            by_path.insert(path.clone(), sum);
        } else {
            by_path.insert(path.clone(), contribution);
        }
    }
    by_path
}

fn peel_record_wrappers(mut ty: TypeId, types: &TypeTable) -> TypeId {
    let mut seen = FxHashSet::default();
    while seen.insert(ty) {
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            _ => break,
        }
    }
    ty
}

#[allow(clippy::too_many_arguments)]
fn build_record_gradient(
    source_ty: TypeId,
    source_value: AirValueId,
    gradient_ty: TypeId,
    plan: &GradientPlan,
    cotangents: &FxHashMap<FieldPath, AirValueId>,
    body: &mut Vec<AirBinding>,
    names: &mut crate::AirNameAllocator,
    types: &TypeTable,
    span: Span,
    role: AirOriginRole,
    path: &mut FieldPath,
) -> Result<AirValueId, Vec<ReverseAdError>> {
    let source_record_ty = peel_record_wrappers(source_ty, types);
    let Type::Record(source_fields) = types.get(source_record_ty) else {
        return Err(record_gradient_shape_error(source_ty, span));
    };
    let gradient_record_ty = peel_record_wrappers(gradient_ty, types);
    let Type::Record(gradient_fields) = types.get(gradient_record_ty) else {
        return Err(record_gradient_shape_error(gradient_ty, span));
    };

    let mut fields: Vec<_> = source_fields.iter().collect();
    fields.sort_by_key(|(label, _)| label.0);
    let mut result_fields = Vec::with_capacity(fields.len());
    for (label, source_field_ty) in fields {
        let Some(&gradient_field_ty) = gradient_fields.get(label) else {
            return Err(record_gradient_shape_error(gradient_ty, span));
        };
        path.push(*label);
        let value = match types.get(peel_record_wrappers(*source_field_ty, types)) {
            Type::Record(_) => {
                let child_source = names.value();
                body.push(AirBinding {
                    value: child_source,
                    expr: AirExpr::Field {
                        object: source_value,
                        field: AirFieldKey::Name(*label),
                    },
                    ty: *source_field_ty,
                    span,
                    role,
                });
                build_record_gradient(
                    *source_field_ty,
                    child_source,
                    gradient_field_ty,
                    plan,
                    cotangents,
                    body,
                    names,
                    types,
                    span,
                    role,
                    path,
                )?
            }
            _ => {
                let source_leaf = names.value();
                body.push(AirBinding {
                    value: source_leaf,
                    expr: AirExpr::Field {
                        object: source_value,
                        field: AirFieldKey::Name(*label),
                    },
                    ty: *source_field_ty,
                    span,
                    role,
                });
                if plan.selected.contains(path) {
                    if let Some(&gradient) = cotangents.get(path.as_slice()) {
                        gradient
                    } else {
                        let payload = peel_record_wrappers(*source_field_ty, types);
                        let Type::Tensor(element, _) = types.get(payload) else {
                            return Err(record_gradient_shape_error(*source_field_ty, span));
                        };
                        let zero = names.value();
                        body.push(AirBinding {
                            value: zero,
                            expr: AirExpr::Literal(AirLiteral::Float(0.0)),
                            ty: *element,
                            span,
                            role,
                        });
                        let fill = names.value();
                        body.push(AirBinding {
                            value: fill,
                            expr: AirExpr::TensorOp {
                                op: AirTensorOp::Fill,
                                args: vec![source_leaf, zero],
                            },
                            ty: gradient_field_ty,
                            span,
                            role,
                        });
                        fill
                    }
                } else if plan.frozen.contains(path) {
                    let none = names.value();
                    body.push(AirBinding {
                        value: none,
                        expr: AirExpr::Literal(AirLiteral::Nil),
                        ty: gradient_field_ty,
                        span,
                        role,
                    });
                    none
                } else if plan.forwarded.contains(path) {
                    source_leaf
                } else {
                    return Err(record_gradient_shape_error(*source_field_ty, span));
                }
            }
        };
        path.pop();
        result_fields.push(AirStructField {
            name: *label,
            value,
        });
    }
    let value = names.value();
    body.push(AirBinding {
        value,
        expr: AirExpr::Record {
            fields: result_fields,
        },
        ty: gradient_ty,
        span,
        role,
    });
    Ok(value)
}

fn record_gradient_shape_error(ty: TypeId, span: Span) -> Vec<ReverseAdError> {
    vec![ReverseAdError::TypeAbsent {
        detail: format!("record gradient schema does not match type id {}", ty.0),
        issue: "reverse_ad_record_gradient_shape_mismatch",
        span,
    }]
}
