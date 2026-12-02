//! Lane-relative dependency windows and identity grid-sum recognition for host partition planning.
//!
//! Reads a lowered function, its matching validation arenas and kernel signature, plus either the
//! tensor parameter defining the lane domain or the program containing reduction helpers. Returns
//! binding-keyed read summaries or the binding supplying an identity sum. Function/local IDs,
//! semantic types, and resource bindings must refer to the same MIR snapshot; these routines do
//! not validate the program or establish backend availability.
//!
//! Read windows require a guarded lane domain with literal extents and recognized lane writes on
//! every returning in-range path. Rank-one reads are `lane + constant`; higher-rank reads reduce
//! through the lowered row-major recombination to per-axis canonical-coordinate offsets with
//! constant strides. All visited read branches contribute offsets, without clipping the window
//! to source conditions. The separate sum recognizer accepts only an ungrouped i32 grid
//! sum whose inline term or uniquely resolved helper returns the input value through copies.
//! Unsupported shapes, unknown effects, or incomplete proofs return `None` for the whole result.
//!
//! These are dependency facts only. `lane_index.rs` remains the bounds authority and
//! `lane_index_write_map.rs` supplies candidate write slices; no summary removes an index guard.
//! Host consumers resolve actual shapes and plan transfers. No diagnostics, MIR mutation, file
//! access, process launch, or kernel execution occurs here.

use crate::abi::{
    MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole, lane_write_maps,
};
use crate::visit::MirVisitor;
use crate::{
    MirConstant, MirFilumForm, MirFilumReduceOp, MirFunction, MirKernelSignature, MirLocalId,
    MirOperand, MirPlace, MirPlaceBase, MirProgram, MirReduceOp, MirStatement, MirStatementKind,
    MirTerminatorKind, MirType, MirValidationContext, MirValueKind,
};

use super::{IndexPlaces, LaneIndexProof, Sym, operand_key};

/// One tensor-backed ABI resource's conservative access summary from [`lane_read_maps`].
///
/// Offsets are signed element coordinates relative to the global lane, not byte ranges. The
/// inclusive min/max envelope can include offsets that no read uses. Both endpoints are `None`
/// when no indexed read was found; that is distinct from an unknown footprint, which makes the
/// analysis return `None` instead of a partial set of maps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaneReadMap {
    /// Binding number in the supplied signature, not a parameter or resource-vector position.
    pub binding: u32,
    /// Lowest constant element offset from the global lane among visited indexed reads, or
    /// `None` when there are no such reads. Always present or absent together with `max_offset`.
    pub min_offset: Option<i64>,
    /// Highest constant element offset from the global lane among visited indexed reads, or
    /// `None` when there are no such reads. Bounds are inclusive and need not be symmetric.
    pub max_offset: Option<i64>,
    /// Access mode copied from the signature; this is declared permission, not inferred usage.
    pub access: MirKernelResourceAccess,
    /// Whether a recognized lane-coordinate store occurs before each reachable in-range return.
    /// Writable bindings require this flag for analysis to succeed; read-only bindings leave it
    /// false. This is a store-coverage fact, not a proof that the kernel terminates.
    pub writes_full_lane_domain: bool,
    /// Whether [`LaneIndexProof::guards`] requests a check for any visited read of this resource.
    /// False also covers resources with no reads. The footprint does not discharge any guard or
    /// prove the safety of projection suffixes checked separately by the emitter.
    pub bounds_guard_required: bool,
}

/// Analyze fixed read offsets for tensor-backed signature resources over one lane domain.
///
/// `source` must name the tensor parameter defining the lane domain; its extents must be literal.
/// `validation` and `signature` must describe `function`; a recognized lane entry guard is
/// required. Results follow increasing binding order, omitting resources without a source local,
/// such as fault records. `Some(empty)` means no tensor-backed resources were considered, not an
/// unknown analysis.
///
/// A rank-one read must be expressible as `lane + constant`, including nested constant additions
/// and the recognized `lane * 1` form. A higher-rank read must peel, through the lowered
/// row-major recombination, into per-axis coordinates that each equal the canonical axis
/// construction plus at most one constant, with the strides the addressed tensor's own literal
/// extents supply; a literal coordinate is an absolute position and refuses the whole result. Reads from all branches contribute to the inclusive min/max range, even if
/// source conditions exclude an edge. Every writable resource also needs recognized
/// lane-coordinate stores and a store on each returning in-range path. A store through a
/// read-only binding or a read through a write-only binding refuses the result.
///
/// `None` means an unsupported domain, unknown index/resource/effect, offset overflow, or missing
/// write coverage; no incomplete map is returned. This function performs no I/O and does not
/// replace the bounds guards returned by [`LaneIndexProof::guards`]. Actual call-time shapes and
/// resource aliasing remain the host's responsibility.
#[must_use]
pub fn lane_read_maps(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    signature: &MirKernelSignature,
    source: MirLocalId,
) -> Option<Vec<LaneReadMap>> {
    let proof = LaneIndexProof::new(function, validation)?;
    proof.lane?;
    let writes = lane_write_maps(function, validation, signature, source)?;
    let mut places = IndexPlaces::default();
    places.visit_function(function);
    let resources: Vec<_> = signature.resources_by_binding().collect();
    let aliases = super::ParameterAliases::new(function);

    // Any indexed tensor access that cannot be tied to a declared resource is
    // an unknown dependency, including accesses through compiler temps or flattened class fields.
    for (place, _) in &places.found {
        let addressed = proof.addressed_tensor_target(place);
        if addressed.is_none() && indexed_tensor_base(place, function, validation, &aliases) {
            return None;
        }
        if let Some((local, field, _)) = addressed
            && (field.is_some()
                || !resources.iter().any(|resource| {
                    resource.source_local == Some(local) && resource.source_field().is_none()
                }))
        {
            return None;
        }
    }

    let mut maps = Vec::new();
    for resource in resources {
        if resource.source_field().is_some() {
            return None;
        }
        let Some(local) = resource.source_local else {
            continue;
        };
        let tensor_dims = proof.tensor_dims(local)?;
        let mut offsets = Vec::new();
        let mut bounds_guard_required = false;
        let mut has_store = false;
        for (place, store) in &places.found {
            let Some((target, None, index)) = proof.addressed_tensor_target(place) else {
                continue;
            };
            if target != local {
                continue;
            }
            if *store {
                has_store = true;
                continue;
            }
            if resource.access == MirKernelResourceAccess::Write {
                return None;
            }
            let offset = read_offset(&proof, index, &tensor_dims)?;
            offsets.push(offset);
            bounds_guard_required |= !proof.guards(place, false).is_empty();
        }
        if resource.access == MirKernelResourceAccess::Read && has_store {
            return None;
        }
        // A read-write declaration needs coverage too: observed reads do not make an optional
        // store sufficient for the host to treat each returned lane as freshly written.
        let writes_full_lane_domain = writes.iter().any(|write| write.binding == resource.binding)
            && every_lane_path_writes(function, &proof, local);
        if resource.access != MirKernelResourceAccess::Read && !writes_full_lane_domain {
            return None;
        }
        if !known_effects_only(function, local, validation, &aliases) {
            return None;
        }
        let min_offset = offsets.iter().copied().min();
        let max_offset = offsets.iter().copied().max();
        maps.push(LaneReadMap {
            binding: resource.binding,
            min_offset,
            max_offset,
            access: resource.access,
            writes_full_lane_domain,
            bounds_guard_required,
        });
    }
    Some(maps)
}

/// Check that every reachable return from the in-range continuation follows a store to `local`.
///
/// `lane_write_maps` has already checked that every store through the resource is a recognized
/// lane-coordinate write. This CFG walk supplies coverage: one conditional store is not enough
/// when another path can return without writing. The canonical entry's out-of-range return is
/// excluded by starting at its false branch. A missing entry, wrong entry shape, or missing reached
/// target returns `false`; unreachable terminators impose no exit obligation. This does not prove
/// termination or require a store along an infinite path.
fn every_lane_path_writes(
    function: &MirFunction,
    proof: &LaneIndexProof<'_>,
    local: MirLocalId,
) -> bool {
    let Some(entry) = function.blocks.first() else {
        return false;
    };
    let MirTerminatorKind::Branch { else_block, .. } = &entry.terminator.kind else {
        return false;
    };
    let mut pending = std::collections::VecDeque::from([(*else_block, false)]);
    // The same block must be explored separately before and after a store. Merging those states
    // with an OR at a join would conceal a predecessor that returns without writing.
    let mut visited = std::collections::BTreeSet::new();
    while let Some((id, wrote)) = pending.pop_front() {
        if !visited.insert((id, wrote)) {
            continue;
        }
        let Some(block) = function.block_by_id(id) else {
            return false;
        };
        let wrote = wrote
            || block.statements.iter().any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Assign { place, .. }
                        if proof.addressed_tensor(place).is_some_and(|(target, _)| target == local)
                )
            });
        let mut enqueue = |target| pending.push_back((target, wrote));
        match &block.terminator.kind {
            MirTerminatorKind::Return(_)
            | MirTerminatorKind::ReturnThread
            | MirTerminatorKind::ReturnError(_) => {
                if !wrote {
                    return false;
                }
            }
            MirTerminatorKind::Goto(target) => enqueue(*target),
            MirTerminatorKind::Branch {
                then_block,
                else_block,
                ..
            } => {
                enqueue(*then_block);
                enqueue(*else_block);
            }
            MirTerminatorKind::Switch { cases, default, .. } => {
                for case in cases {
                    enqueue(case.target);
                }
                enqueue(*default);
            }
            MirTerminatorKind::TryCall {
                ok_block,
                error_block,
                ..
            } => {
                enqueue(*ok_block);
                enqueue(*error_block);
            }
            MirTerminatorKind::Unreachable => {}
        }
    }
    true
}

/// Recognize an identity i32 grid sum into one result cell and return its input binding.
///
/// `function`, `signature`, `program`, and `validation` must describe the same MIR snapshot;
/// `program` supplies any referenced term helper. The kernel must be synchronous, nongenerator,
/// and one block ending in `Return(None)`, with exactly one ungrouped rank-one grid `Sum`. Source,
/// term, and result elements must be signed i32. Exactly one read-only input storage binding must
/// match the source parameter, and exactly one write-only output storage resource must have one
/// element. The returned `Some(binding)` names the input, not the output or helper.
///
/// Extent arguments must trace through copies to the source tensor's corresponding `TensorExtent`.
/// The term must return its input unchanged through assignment-only copies, either inline or in a
/// uniquely identified helper with no captures. The only projected kernel assignment may copy the
/// reduction result, possibly through local copies, to output index zero. Other calls,
/// constructions, arithmetic assignments, conflicting copy/extent definitions, and unsupported
/// shapes refuse recognition. Structural copy chains are checked here; ordinary MIR use ordering
/// and valid type arenas remain producer obligations.
///
/// `None` is an unsupported or unproved reduction, not a diagnostic. No code is executed, and
/// success does not establish associativity or overflow behavior for a host's chosen sum strategy;
/// consumers must preserve the reduction's existing arithmetic semantics.
#[must_use]
pub fn lane_identity_sum(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    signature: &MirKernelSignature,
    program: &MirProgram,
) -> Option<u32> {
    if function.is_async || function.is_generator || function.blocks.len() != 1 {
        return None;
    }
    let block = function.blocks.first()?;
    if !matches!(block.terminator.kind, MirTerminatorKind::Return(None)) {
        return None;
    }
    let aliases = super::ParameterAliases::new(function);
    let reductions: Vec<_> = block
        .statements
        .iter()
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { destination, call }
                if matches!(&call.intrinsic, crate::MirIntrinsic::ThreadReduce(_)) =>
            {
                Some((destination.as_ref(), call))
            }
            _ => None,
        })
        .collect();
    let [(call_destination, call)] = reductions.as_slice() else {
        return None;
    };
    let call_destination = call_destination.as_ref().copied()?;
    let call = *call;
    let crate::MirIntrinsic::ThreadReduce(thread) = &call.intrinsic else {
        return None;
    };
    if thread.op != MirReduceOp::Sum
        || thread.form != MirFilumForm::Grid
        || thread.group.is_some()
        || thread.coordinates.len() != 1
        || !is_i32(thread.term_ty, validation)
        || !is_i32(call.return_ty, validation)
    {
        return None;
    }
    let Some(MirOperand::Place(source_place)) = call.args.first() else {
        return None;
    };
    if !source_place.projections.is_empty() {
        return None;
    }
    let MirPlaceBase::Local(source_local) = source_place.base else {
        return None;
    };
    let source_local = aliases.resolve(source_local);
    let input_resources: Vec<_> = signature
        .resources_by_binding()
        .filter(|resource| {
            resource.role == MirKernelResourceRole::Input
                && resource.access == MirKernelResourceAccess::Read
                && resource.kind == MirKernelResourceKind::StorageBuffer
                && resource
                    .source_local
                    .is_some_and(|local| aliases.resolve(local) == source_local)
        })
        .collect();
    // One matching input is required even if several resources exist: ambiguous source bindings
    // cannot identify the host buffer whose elements the reduction is meant to consume.
    let [input_resource] = input_resources.as_slice() else {
        return None;
    };
    let source_ty = function
        .params
        .iter()
        .find(|param| param.local == source_local)
        .map(|param| param.ty)?;
    if !is_i32(tensor_element(source_ty, validation)?, validation)
        || !is_i32(input_resource.element_ty, validation)
        || tensor_rank(source_ty, validation)? != 1
    {
        return None;
    }
    let output_resources: Vec<_> = signature
        .resources_by_binding()
        .filter(|resource| resource.role == MirKernelResourceRole::Output)
        .collect();
    let [output_resource] = output_resources.as_slice() else {
        return None;
    };
    if output_resource.kind != MirKernelResourceKind::StorageBuffer
        || output_resource.access != MirKernelResourceAccess::Write
        || output_resource.element_count != 1
        || !is_i32(output_resource.element_ty, validation)
    {
        return None;
    }
    let output_local = aliases.resolve(output_resource.source_local?);
    let output_ty = function
        .params
        .iter()
        .find(|param| aliases.resolve(param.local) == output_local)
        .map(|param| param.ty)?;
    if !is_i32(tensor_element(output_ty, validation)?, validation)
        || tensor_rank(output_ty, validation)? != 1
    {
        return None;
    }

    let extent_end = 1_usize.checked_add(thread.coordinates.len())?;
    let extent_operands = call.args.get(1..extent_end)?;
    // Inline bodies and zero-capture function operands encode the same identity in different MIR
    // forms. Exact argument counts prevent an unexamined capture or extra operand being accepted.
    let inline_identity = thread.term_captures.is_none()
        && call.args.len() == extent_end
        && identity_alias_body(
            &thread.term_body,
            super::BaseKey::Local(thread.term_result.0),
            super::BaseKey::Local(thread.term_binder.0),
            &[],
        );
    let helper_identity = thread.term_captures == Some(0)
        && call.args.len() == extent_end.checked_add(1)?
        && helper_identity_term(thread, call.args.last()?, program, validation);
    if !inline_identity && !helper_identity {
        return None;
    }

    let reduction_key = base_key(call_destination)?;
    let mut copies = std::collections::BTreeMap::new();
    let mut extent_definitions = std::collections::BTreeMap::new();
    for statement in &block.statements {
        match &statement.kind {
            MirStatementKind::RuntimeCall {
                destination,
                call: found,
            } if std::ptr::eq(found, call) => {
                if destination.as_ref().and_then(base_key) != Some(reduction_key) {
                    return None;
                }
            }
            MirStatementKind::RuntimeCall { .. }
            | MirStatementKind::Call { .. }
            | MirStatementKind::Construct { .. } => return None,
            MirStatementKind::Assign { place, value } => {
                // Projected assignments are checked as the single output-cell store in the later
                // pass; treating them as copy definitions here would lose their write effect.
                if !place.projections.is_empty() {
                    continue;
                }
                if let MirValueKind::TensorExtent { tensor, axis } = &value.kind {
                    let MirOperand::Place(tensor) = tensor else {
                        return None;
                    };
                    let MirPlaceBase::Local(local) = tensor.base else {
                        return None;
                    };
                    if !tensor.projections.is_empty() || aliases.resolve(local) != source_local {
                        return None;
                    }
                    let key = base_key(place)?;
                    if copies.contains_key(&key)
                        || extent_definitions
                            .insert(key, (source_local, *axis))
                            .is_some()
                    {
                        return None;
                    }
                    continue;
                }
                let MirValueKind::Operand(operand) = &value.kind else {
                    return None;
                };
                let MirPlaceBase::Local(destination) = place.base else {
                    return None;
                };
                if function
                    .params
                    .iter()
                    .any(|param| param.local == destination)
                {
                    return None;
                }
                let destination = base_key(place)?;
                let source = operand_key(operand)?;
                if extent_definitions.contains_key(&destination)
                    || copies.insert(destination, source).is_some()
                {
                    return None;
                }
            }
        }
    }
    // Require the source's actual extent expression, not just a coincidentally equal literal:
    // a partial or unrelated range is not the whole-input identity sum the host may summarize.
    if extent_definitions.len() != thread.coordinates.len()
        || !extent_operands.iter().enumerate().all(|(axis, operand)| {
            u32::try_from(axis).is_ok_and(|axis| {
                operand_is_extent_from(operand, source_local, axis, &copies, &extent_definitions)
            })
        })
    {
        return None;
    }
    let mut output_stores = 0_u8;
    for statement in &block.statements {
        let MirStatementKind::Assign { place, value } = &statement.kind else {
            continue;
        };
        if place.projections.is_empty() {
            continue;
        }
        if !is_result_store(
            place,
            &value.kind,
            output_local,
            &aliases,
            &copies,
            reduction_key,
        ) {
            return None;
        }
        output_stores = output_stores.checked_add(1)?;
    }
    if output_stores != 1 {
        return None;
    }
    Some(input_resource.binding)
}

/// Projection-free local/temp identity for reduction destinations and copy definitions.
///
/// A projected place is an effectful access, not an alias of its base, and returns `None`.
fn base_key(place: &MirPlace) -> Option<super::BaseKey> {
    place
        .projections
        .is_empty()
        .then(|| super::BaseKey::of(&place.base))
}

/// Check the only permitted projected assignment: `output[0] = reduction`, allowing local aliases
/// of the output and projection-free copy chains of the reduction value. The zero index must be a
/// direct signed/unsigned literal; a computed zero or any suffix projection is not recognized.
fn is_result_store(
    place: &MirPlace,
    value: &MirValueKind,
    output_local: MirLocalId,
    aliases: &super::ParameterAliases<'_>,
    copies: &std::collections::BTreeMap<super::BaseKey, super::BaseKey>,
    reduction: super::BaseKey,
) -> bool {
    let MirPlaceBase::Local(local) = place.base else {
        return false;
    };
    if aliases.resolve(local) != output_local {
        return false;
    }
    let [crate::MirProjection::Index(index) | crate::MirProjection::ProvenIndex(index)] =
        place.projections.as_slice()
    else {
        return false;
    };
    if !matches!(
        index,
        MirOperand::Constant(MirConstant::Int(0) | MirConstant::UInt(0))
    ) {
        return false;
    }
    let MirValueKind::Operand(operand) = value else {
        return false;
    };
    operand_key(operand).and_then(|key| resolve_copy(key, copies)) == Some(reduction)
}

/// Resolve a structural copy chain to its terminal storage key, returning `None` for a cycle.
///
/// An absent entry is the root value, not a missing definition error. The map-size budget bounds
/// traversal even for cyclic input without requiring recursive calls or a second visited set.
fn resolve_copy(
    mut key: super::BaseKey,
    copies: &std::collections::BTreeMap<super::BaseKey, super::BaseKey>,
) -> Option<super::BaseKey> {
    for _ in 0..=copies.len() {
        match copies.get(&key) {
            Some(source) => key = *source,
            None => return Some(key),
        }
    }
    None
}

/// Whether an operand reaches exactly `(source, axis)` through the recorded extent/copy tables.
///
/// The identity includes the parameter local and axis, not merely the numeric extent. Missing
/// definitions, projections, or a copy cycle fail rather than accepting an equivalent-looking size.
fn operand_is_extent_from(
    operand: &MirOperand,
    source: MirLocalId,
    axis: u32,
    copies: &std::collections::BTreeMap<super::BaseKey, super::BaseKey>,
    extents: &std::collections::BTreeMap<super::BaseKey, (MirLocalId, u32)>,
) -> bool {
    let Some(mut key) = operand_key(operand) else {
        return false;
    };
    for _ in 0..=copies.len() {
        if extents.get(&key) == Some(&(source, axis)) {
            return true;
        }
        match copies.get(&key) {
            Some(previous) => key = *previous,
            None => return false,
        }
    }
    false
}

/// Check an assignment-only term body whose result copies the element binder unchanged.
///
/// Every destination must be projection-free and written once; `protected` lists helper parameter
/// keys that must not be rebound. Inline bodies pass no protected keys. No computations, constants,
/// calls, or projected stores are accepted. This is a structural copy graph, not a use-order proof.
fn identity_alias_body(
    statements: &[MirStatement],
    result: super::BaseKey,
    parameter: super::BaseKey,
    protected: &[super::BaseKey],
) -> bool {
    let mut copies = std::collections::BTreeMap::new();
    for statement in statements {
        let MirStatementKind::Assign { place, value } = &statement.kind else {
            return false;
        };
        let Some(destination) = base_key(place) else {
            return false;
        };
        if protected.contains(&destination) {
            return false;
        }
        let MirValueKind::Operand(operand) = &value.kind else {
            return false;
        };
        let Some(source) = operand_key(operand) else {
            return false;
        };
        if copies.insert(destination, source).is_some() {
            return false;
        }
    }
    resolve_copy(result, &copies) == Some(parameter)
}

/// Resolve a zero-capture term function operand and verify an assignment-only identity helper.
///
/// The function ID must identify exactly one program function. Its single block returns a copy of
/// the i32 term parameter, its coordinate/binder locals match the reduction descriptor in order,
/// and none of its parameters is assigned. An inline term body cannot accompany this form.
fn helper_identity_term(
    thread: &MirFilumReduceOp,
    operand: &MirOperand,
    program: &MirProgram,
    validation: &MirValidationContext<'_>,
) -> bool {
    if !thread.term_body.is_empty() {
        return false;
    }
    let MirOperand::Constant(MirConstant::Function(helper_id)) = operand else {
        return false;
    };
    let mut helpers = program
        .functions
        .iter()
        .filter(|helper| helper.id == *helper_id);
    let Some(helper) = helpers.next() else {
        return false;
    };
    if helpers.next().is_some()
        || helper.is_async
        || helper.is_generator
        || helper.blocks.len() != 1
        || helper.params.len() != thread.coordinates.len() + 1
        || !is_i32(helper.return_ty, validation)
    {
        return false;
    }
    for (parameter, coordinate) in helper.params.iter().zip(&thread.coordinates) {
        if parameter.local != coordinate.local {
            return false;
        }
    }
    let Some(term_parameter) = helper.params.last() else {
        return false;
    };
    if term_parameter.local != thread.term_binder || !is_i32(term_parameter.ty, validation) {
        return false;
    }
    let block = &helper.blocks[0];
    let MirTerminatorKind::Return(Some(result)) = &block.terminator.kind else {
        return false;
    };
    let protected: Vec<_> = helper
        .params
        .iter()
        .map(|parameter| super::BaseKey::Local(parameter.local.0))
        .collect();
    let Some(result) = operand_key(result) else {
        return false;
    };
    identity_alias_body(
        &block.statements,
        result,
        super::BaseKey::Local(thread.term_binder.0),
        &protected,
    )
}

/// Peel an outer access marker and semantic aliases to a tensor's element type.
///
/// Non-tensors return `None`; semantic arena validity and alias acyclicity are upstream invariants.
/// The returned type has semantic identity only, with no physical layout attached.
fn tensor_element(ty: MirType, validation: &MirValidationContext<'_>) -> Option<MirType> {
    let (_, mut semantic) = validation.types.peel_access_marker(ty.semantic_id());
    loop {
        match validation.types.get(semantic) {
            radix_types::Type::Alias(_, target) => semantic = *target,
            radix_types::Type::Tensor(element, _) => return Some(MirType::semantic(*element)),
            _ => return None,
        }
    }
}

/// Recover tensor rank after outer access-marker and alias peeling.
///
/// Tuple shapes contribute their axis count; literal and supported symbolic scalar shapes are
/// rank one. Inferred/unspecified shapes and non-tensors return `None`, since rank is not known.
fn tensor_rank(ty: MirType, validation: &MirValidationContext<'_>) -> Option<usize> {
    let (_, mut semantic) = validation.types.peel_access_marker(ty.semantic_id());
    loop {
        match validation.types.get(semantic) {
            radix_types::Type::Alias(_, target) => semantic = *target,
            radix_types::Type::Tensor(_, shape) => {
                return Some(match validation.types.get_index(*shape) {
                    radix_types::IndexExpr::Tuple(axes) => axes.len(),
                    radix_types::IndexExpr::Literal(_)
                    | radix_types::IndexExpr::Param(_)
                    | radix_types::IndexExpr::Runtime(_)
                    | radix_types::IndexExpr::LengthRange { .. }
                    | radix_types::IndexExpr::Affine { .. }
                    | radix_types::IndexExpr::Scale { .. }
                    | radix_types::IndexExpr::Divide { .. }
                    | radix_types::IndexExpr::Add { .. }
                    | radix_types::IndexExpr::Subtract { .. } => 1,
                    radix_types::IndexExpr::Infer(_) | radix_types::IndexExpr::Unspecified => {
                        return None;
                    }
                });
            }
            _ => return None,
        }
    }
}

/// Match signed, explicitly sized i32 after outer access-marker and alias peeling.
///
/// This checks semantic element identity, not a coincidentally four-byte target layout.
fn is_i32(ty: MirType, validation: &MirValidationContext<'_>) -> bool {
    let (_, mut semantic) = validation.types.peel_access_marker(ty.semantic_id());
    loop {
        match validation.types.get(semantic) {
            radix_types::Type::Alias(_, target) => semantic = *target,
            radix_types::Type::SizedNumeric(
                radix_types::Primitive::Int,
                radix_types::NumericWidth::I32,
            ) => return true,
            _ => return false,
        }
    }
}

/// Extract the signed element offset from the recognized `lane + constant` expression subset.
///
/// Supports nested additions in either operand order and direct `lane * 1`; no general affine
/// normalization is attempted. Offset overflow and all other expressions return `None`.
fn lane_offset(sym: &Sym) -> Option<i64> {
    match sym {
        Sym::Lane => Some(0),
        Sym::Add(lhs, rhs) => match (lane_offset(lhs), rhs.as_ref()) {
            (Some(offset), Sym::Const(value)) => offset.checked_add(*value),
            _ => match (lhs.as_ref(), lane_offset(rhs)) {
                (Sym::Const(value), Some(offset)) => offset.checked_add(*value),
                _ => None,
            },
        },
        Sym::Mul(lhs, rhs) => match (lhs.as_ref(), rhs.as_ref()) {
            (Sym::Lane, Sym::Const(1)) | (Sym::Const(1), Sym::Lane) => Some(0),
            _ => None,
        },
        Sym::Const(_) | Sym::Dim(_) | Sym::Div(_, _) | Sym::Mod(_, _) | Sym::Opaque => None,
    }
}

/// Signed linearized element offset of one indexed read relative to the global lane.
///
/// Rank-one reads stay on the established `lane + constant` form. Higher-rank reads peel the
/// lowered row-major recombination tree with [`LaneIndexProof::coordinates`] — which already
/// checks each peeled stride against the addressed tensor's own extent — and extract each
/// axis's constant offset against the canonical axis coordinate, so the composite offset is
/// `lane + Σ axis_offset · stride` with literal strides. Nonliteral extents, literal
/// coordinates (absolute positions, not lane-relative), coordinates that are not the canonical
/// axis plus a constant, and offset overflow return `None`; no partial footprint is produced.
fn read_offset(proof: &LaneIndexProof<'_>, index: &MirOperand, dims: &[Sym]) -> Option<i64> {
    let flat = proof.eval_operand(index, 0);
    if flat == Sym::Lane {
        return Some(0);
    }
    if dims.len() == 1 {
        return lane_offset(&flat);
    }
    let axes = proof.coordinates(index, dims)?;
    let mut offset = 0i64;
    for (axis, (coordinate, _extent)) in axes.iter().enumerate() {
        let stride = stride_after(axis, dims)?;
        let contribution =
            axis_offset(&proof.eval_operand(coordinate, 0), axis, dims)?.checked_mul(stride)?;
        offset = offset.checked_add(contribution)?;
    }
    Some(offset)
}

/// The product of the extents after `axis`, which the recombination multiplies axis `axis` by.
///
/// Nonliteral extents return `None`: a symbolic stride cannot yield a constant offset envelope.
fn stride_after(axis: usize, dims: &[Sym]) -> Option<i64> {
    let mut stride = 1i64;
    for extent in &dims[axis + 1..] {
        match extent {
            Sym::Const(extent) => stride = stride.checked_mul(*extent)?,
            _ => return None,
        }
    }
    Some(stride)
}

/// The constant offset one peeled coordinate carries relative to its canonical axis coordinate.
///
/// The coordinate must be the canonical axis construction plus at most one constant summand.
/// A literal coordinate is an absolute position, not a lane-relative offset — `[[r, 0]]` reads
/// element `lane − c·stride`, which no constant envelope can cover — so it refuses. Everything
/// else, including generic extents under the canonical form, returns `None`.
fn axis_offset(sym: &Sym, axis: usize, dims: &[Sym]) -> Option<i64> {
    let (base, offset) = match sym {
        Sym::Const(_) => return None,
        Sym::Add(lhs, rhs) => match (lhs.as_ref(), rhs.as_ref()) {
            (Sym::Const(value), other) | (other, Sym::Const(value)) => (other, *value),
            _ => return None,
        },
        _ => (sym, 0i64),
    };
    if canonical_axis(axis, dims).as_ref() == Some(base) {
        Some(offset)
    } else {
        None
    }
}

/// The canonical coordinate of `axis`: the lane divided down by every later extent, then reduced
/// modulo this extent for axes after zero — the same construction the proof's axis recognition
/// accepts for a proven coordinate.
///
/// Any nonliteral extent returns `None`, mirroring the constant-offset requirement.
fn canonical_axis(axis: usize, dims: &[Sym]) -> Option<Sym> {
    if dims.iter().any(|extent| !matches!(extent, Sym::Const(_))) {
        return None;
    }
    let mut expected = Sym::Lane;
    for later in (axis + 1..dims.len()).rev() {
        expected = Sym::Div(Box::new(expected), Box::new(dims[later].clone()));
    }
    if axis > 0 {
        expected = Sym::Mod(Box::new(expected), Box::new(dims[axis].clone()));
    }
    Some(expected)
}

/// Whether an otherwise unclassified indexed place has a tensor-typed local or temporary base.
///
/// Local copies are resolved first. This fallback prevents tensor temporaries and unknown tensor
/// projection shapes from silently disappearing from the dependency map. Missing types return
/// `false`; the function does not inspect projections itself because the caller collected indexes.
fn indexed_tensor_base(
    place: &MirPlace,
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    aliases: &super::ParameterAliases<'_>,
) -> bool {
    match place.base {
        MirPlaceBase::Local(local) => {
            let local = aliases.resolve(local);
            function
                .params
                .iter()
                .find(|param| param.local == local)
                .map(|param| param.ty)
                .or_else(|| {
                    function
                        .locals
                        .iter()
                        .find(|binding| binding.id == local)
                        .map(|binding| binding.ty)
                })
                .is_some_and(|ty| is_tensor(ty, validation))
        }
        MirPlaceBase::Temp(temp) => function
            .temp_ty(temp)
            .is_some_and(|ty| is_tensor(ty, validation)),
    }
}

/// Match a tensor through semantic aliases only; access-marker peeling is not performed here.
///
/// Valid arena IDs and acyclic aliases are required, as in the parent index analysis.
fn is_tensor(mut ty: crate::MirType, validation: &MirValidationContext<'_>) -> bool {
    loop {
        match validation.types.get(ty.semantic_id()) {
            radix_types::Type::Tensor(..) => return true,
            radix_types::Type::Alias(_, target) => ty = crate::MirType::semantic(*target),
            _ => return false,
        }
    }
}

/// Screen effects involving one resource or any otherwise untracked tensor temporary.
///
/// A direct local copy may create an alias tracked by `ParameterAliases`; indexed assignment
/// stores have already been classified by the write-map proof. Whole-resource rebinding, unknown
/// projected writes, calls/constructors involving the resource, and escapes through callees or
/// terminators return `false`. This is a syntactic screen, not an interprocedural purity analysis:
/// calls using only unrelated scalar values are not rejected merely because they are calls.
fn known_effects_only(
    function: &MirFunction,
    target: MirLocalId,
    validation: &MirValidationContext<'_>,
    aliases: &super::ParameterAliases<'_>,
) -> bool {
    let touches = |place: &MirPlace| match place.base {
        MirPlaceBase::Local(local) => aliases.resolve(local) == target,
        MirPlaceBase::Temp(_) => false,
    };
    let tensor_temp = |operand: &MirOperand| match operand {
        MirOperand::Temp(temp) => function
            .temp_ty(*temp)
            .is_some_and(|ty| is_tensor(ty, validation)),
        _ => false,
    };
    for block in &function.blocks {
        for statement in &block.statements {
            let unknown = match &statement.kind {
                MirStatementKind::Assign { place, value } => {
                    if !touches(place) {
                        false
                    } else if place.projections.is_empty() {
                        is_unknown_local_rebind(place, value, target, aliases)
                    } else {
                        !place.projections.iter().any(|projection| {
                            matches!(
                                projection,
                                crate::MirProjection::Index(_)
                                    | crate::MirProjection::ProvenIndex(_)
                            )
                        })
                    }
                }
                MirStatementKind::Call {
                    destination,
                    callee,
                    args,
                } => {
                    destination.as_ref().is_some_and(touches)
                        || callee_touches_resource(callee, &touches, &tensor_temp)
                        || args.iter().any(|argument| {
                            operand_touches(argument, &touches) || tensor_temp(argument)
                        })
                }
                MirStatementKind::RuntimeCall { destination, call } => {
                    destination.as_ref().is_some_and(touches)
                        || call.args.iter().any(|argument| {
                            operand_touches(argument, &touches) || tensor_temp(argument)
                        })
                }
                MirStatementKind::Construct {
                    destination,
                    aggregate,
                } => {
                    touches(destination)
                        || aggregate.fields.operands().iter().any(|operand| {
                            operand_touches(operand, &touches) || tensor_temp(operand)
                        })
                }
            };
            if unknown {
                return false;
            }
        }
        if let MirTerminatorKind::TryCall {
            callee,
            args,
            destination,
            error_place,
            ..
        } = &block.terminator.kind
            && (destination.as_ref().is_some_and(touches)
                || touches(error_place)
                || callee_touches_resource(callee, &touches, &tensor_temp)
                || args
                    .iter()
                    .any(|argument| operand_touches(argument, &touches) || tensor_temp(argument)))
        {
            return false;
        }
        if terminator_touches_resource(&block.terminator.kind, &touches, &tensor_temp) {
            return false;
        }
    }
    true
}

/// Apply the resource predicate only to place operands; standalone temps are screened separately
/// by their tensor type, because they have no parameter alias identity here.
fn operand_touches(operand: &MirOperand, touches: &impl Fn(&MirPlace) -> bool) -> bool {
    matches!(operand, MirOperand::Place(place) if touches(place))
}

/// Detect a resource carried by an indirect callee value or closure environment.
///
/// Named/function-ID callees carry no such operand; their bodies are not inspected by this screen.
fn callee_touches_resource(
    callee: &crate::MirCallee,
    touches: &impl Fn(&MirPlace) -> bool,
    tensor_temp: &impl Fn(&MirOperand) -> bool,
) -> bool {
    match callee {
        crate::MirCallee::Closure(closure) => {
            operand_touches(&closure.environment, touches) || tensor_temp(&closure.environment)
        }
        crate::MirCallee::Value(value) => operand_touches(value, touches) || tensor_temp(value),
        crate::MirCallee::Function(_) | crate::MirCallee::Definition { .. } => false,
    }
}

/// Screen value-bearing exits and control conditions for resource escapes.
///
/// `TryCall` is handled separately with its arguments and destinations by `known_effects_only`;
/// unconditional control transfers carry no operands to classify here.
fn terminator_touches_resource(
    terminator: &MirTerminatorKind,
    touches: &impl Fn(&MirPlace) -> bool,
    tensor_temp: &impl Fn(&MirOperand) -> bool,
) -> bool {
    let touches_operand =
        |operand: &MirOperand| operand_touches(operand, touches) || tensor_temp(operand);
    match terminator {
        MirTerminatorKind::Return(Some(value))
        | MirTerminatorKind::ReturnError(value)
        | MirTerminatorKind::Branch {
            condition: value, ..
        }
        | MirTerminatorKind::Switch { value, .. } => touches_operand(value),
        MirTerminatorKind::Return(None)
        | MirTerminatorKind::ReturnThread
        | MirTerminatorKind::TryCall { .. }
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => false,
    }
}

/// Reject whole-local writes except an unprojected copy into a distinct recognized resource alias.
///
/// Writing the original parameter itself is always unknown, even if the RHS resembles a copy:
/// changing the resource binding cannot be summarized as lane-relative element reads or writes.
fn is_unknown_local_rebind(
    place: &MirPlace,
    value: &crate::MirValue,
    target: MirLocalId,
    aliases: &super::ParameterAliases<'_>,
) -> bool {
    let MirPlaceBase::Local(destination) = place.base else {
        return true;
    };
    if destination == target {
        return true;
    }
    !matches!(
        &value.kind,
        MirValueKind::Operand(MirOperand::Place(source))
            if source.projections.is_empty()
                && matches!(source.base, MirPlaceBase::Local(source_local)
                    if aliases.resolve(source_local) == target)
    )
}

#[cfg(test)]
#[path = "lane_index_read_map_test.rs"]
mod tests;
