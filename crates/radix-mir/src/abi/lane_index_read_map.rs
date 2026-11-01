//! Conservative one-dimensional read windows around a global lane.
//!
//! These are dependency facts only. Existing MIR index guards remain the
//! bounds authority, including accesses inside source branches.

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

/// One ABI resource's conservative lane-relative access facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaneReadMap {
    /// Storage-buffer binding assigned by the kernel signature.
    pub binding: u32,
    /// Lowest constant offset from the global lane among this resource's
    /// reads, or `None` when the body does not read it.
    pub min_offset: Option<i64>,
    /// Highest constant offset from the global lane among this resource's
    /// reads, or `None` when the body does not read it.
    pub max_offset: Option<i64>,
    /// Declared ABI access mode.
    pub access: MirKernelResourceAccess,
    /// Whether this binding has a statically proven, complete lane-domain
    /// write on every in-range lane path. A write resource without this proof
    /// makes the whole analysis unknown.
    pub writes_full_lane_domain: bool,
    /// Whether the existing index proof requires a runtime bounds guard for
    /// at least one read of this resource. The footprint never removes it.
    pub bounds_guard_required: bool,
}

/// Analyze fixed one-dimensional read offsets for every storage resource.
///
/// Every read branch contributes to the min/max range, even when a source
/// condition excludes a physical edge. Unknown indexing, helper effects, or
/// incomplete lane writes refuse the complete result. This proof does not
/// replace the bounds guards returned by [`LaneIndexProof::guards`].
#[must_use]
pub fn lane_read_maps(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    signature: &MirKernelSignature,
    source: MirLocalId,
) -> Option<Vec<LaneReadMap>> {
    let proof = LaneIndexProof::new(function, validation)?;
    proof.lane?;
    if proof.tensor_dims(source)?.len() != 1 {
        return None;
    }
    let writes = lane_write_maps(function, validation, signature, source)?;
    let mut places = IndexPlaces::default();
    places.visit_function(function);
    let resources: Vec<_> = signature.resources_by_binding().collect();
    let aliases = super::ParameterAliases::new(function);

    // Any indexed tensor access that cannot be tied to a declared resource is
    // an unknown dependency, including accesses through compiler temps.
    for (place, _) in &places.found {
        let addressed = proof.addressed_tensor(place);
        if addressed.is_none() && indexed_tensor_base(place, function, validation, &aliases) {
            return None;
        }
        if let Some((local, _)) = addressed
            && !resources
                .iter()
                .any(|resource| resource.source_local == Some(local))
        {
            return None;
        }
    }

    let mut maps = Vec::new();
    for resource in resources {
        let Some(local) = resource.source_local else {
            continue;
        };
        let tensor_dims = proof.tensor_dims(local)?;
        let mut offsets = Vec::new();
        let mut bounds_guard_required = false;
        let mut has_store = false;
        for (place, store) in &places.found {
            let Some((target, index)) = proof.addressed_tensor(place) else {
                continue;
            };
            if target != local {
                continue;
            }
            if tensor_dims.len() != 1 {
                return None;
            }
            if *store {
                has_store = true;
                continue;
            }
            if resource.access == MirKernelResourceAccess::Write {
                return None;
            }
            let offset = lane_offset(&proof.eval_operand(index, 0))?;
            offsets.push(offset);
            bounds_guard_required |= !proof.guards(place, false).is_empty();
        }
        if resource.access == MirKernelResourceAccess::Read && has_store {
            return None;
        }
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

/// Prove that every in-range lane path stores to `local` before it exits.
///
/// `lane_write_maps` has already checked that every store through the resource
/// is a recognized lane-coordinate write. This CFG walk supplies the missing
/// coverage fact: one conditional store is not enough when another path can
/// leave without writing. The entry's out-of-range return is excluded by
/// starting at its continuing branch.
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

/// Prove that a one-dimensional integer grid sum is exactly an unmodified
/// read of one input resource into a single result cell.
///
/// The result is the input resource binding. The proof accepts only an
/// ungrouped sum, an identity term (inline or a checked MIR helper), i32
/// source/result elements, and a kernel body without other effects. It does
/// not recognize source names or a particular simulation.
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
                if matches!(&call.intrinsic, crate::MirIntrinsic::FilumReduce(_)) =>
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
    let crate::MirIntrinsic::FilumReduce(filum) = &call.intrinsic else {
        return None;
    };
    if filum.op != MirReduceOp::Sum
        || filum.form != MirFilumForm::Grid
        || filum.group.is_some()
        || filum.coordinates.len() != 1
        || !is_i32(filum.term_ty, validation)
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

    let extent_end = 1_usize.checked_add(filum.coordinates.len())?;
    let extent_operands = call.args.get(1..extent_end)?;
    let inline_identity = filum.term_captures.is_none()
        && call.args.len() == extent_end
        && identity_alias_body(
            &filum.term_body,
            super::BaseKey::Local(filum.term_result.0),
            super::BaseKey::Local(filum.term_binder.0),
            &[],
        );
    let helper_identity = filum.term_captures == Some(0)
        && call.args.len() == extent_end.checked_add(1)?
        && helper_identity_term(filum, call.args.last()?, program, validation);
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
    if extent_definitions.len() != filum.coordinates.len()
        || !extent_operands.iter().enumerate().all(|(axis, operand)| {
            u32::try_from(axis).ok().is_some_and(|axis| {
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

fn base_key(place: &MirPlace) -> Option<super::BaseKey> {
    place
        .projections
        .is_empty()
        .then(|| super::BaseKey::of(&place.base))
}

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

fn helper_identity_term(
    filum: &MirFilumReduceOp,
    operand: &MirOperand,
    program: &MirProgram,
    validation: &MirValidationContext<'_>,
) -> bool {
    if !filum.term_body.is_empty() {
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
        || helper.params.len() != filum.coordinates.len() + 1
        || !is_i32(helper.return_ty, validation)
    {
        return false;
    }
    for (parameter, coordinate) in helper.params.iter().zip(&filum.coordinates) {
        if parameter.local != coordinate.local {
            return false;
        }
    }
    let Some(term_parameter) = helper.params.last() else {
        return false;
    };
    if term_parameter.local != filum.term_binder || !is_i32(term_parameter.ty, validation) {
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
        super::BaseKey::Local(filum.term_binder.0),
        &protected,
    )
}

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
                    | radix_types::IndexExpr::Affine { .. }
                    | radix_types::IndexExpr::Divide { .. } => 1,
                    radix_types::IndexExpr::Infer(_) | radix_types::IndexExpr::Unspecified => {
                        return None;
                    }
                });
            }
            _ => return None,
        }
    }
}

fn is_i32(ty: MirType, validation: &MirValidationContext<'_>) -> bool {
    let (_, mut semantic) = validation.types.peel_access_marker(ty.semantic_id());
    loop {
        match validation.types.get(semantic) {
            radix_types::Type::Alias(_, target) => semantic = *target,
            radix_types::Type::SizedNumeric(
                radix_types::Primitive::Numerus,
                radix_types::NumericWidth::I32,
            ) => return true,
            _ => return false,
        }
    }
}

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

fn is_tensor(mut ty: crate::MirType, validation: &MirValidationContext<'_>) -> bool {
    loop {
        match validation.types.get(ty.semantic_id()) {
            radix_types::Type::Tensor(..) => return true,
            radix_types::Type::Alias(_, target) => ty = crate::MirType::semantic(*target),
            _ => return false,
        }
    }
}

// A direct local copy may create an alias tracked by ParameterAliases.
// Calls, constructors, or unrecognized writes involving the resource are not
// summarized here and cannot be treated as a fixed lane footprint.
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

fn operand_touches(operand: &MirOperand, touches: &impl Fn(&MirPlace) -> bool) -> bool {
    matches!(operand, MirOperand::Place(place) if touches(place))
}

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
