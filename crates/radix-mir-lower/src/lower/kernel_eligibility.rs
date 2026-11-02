//! Bounded device variants for the scalar-f32 eligibility experiment.
//!
//! A semantic proof is necessary but insufficient: the already lowered body
//! must also fit this explicit MIR whitelist. This keeps host representation
//! and runtime machinery from becoming device code through a generic clone.
use super::*;
use radix_mir::device::{KernelTier, MirRefusedBackends};

mod host_roots;

pub(super) fn register_reference_candidates(
    unit: AnalyzedModuleApplicationView<'_>,
    types: &TypeTable,
    program: &MirProgram,
    metadata: &mut MirDeviceFunctionMetadataMap,
) -> Vec<KernelEligibilityRejection> {
    let proven = unit.kernel_eligibility.eligible_helpers();
    let requested = host_roots::requested(unit);
    let tensor_sources = tensor_sources(unit, types);
    let guarded = guarded_candidates(types, program, metadata, &proven, &tensor_sources);
    let mut rejections = guarded.rejections;
    let tensor_ids: FxHashSet<_> = program
        .functions
        .iter()
        .filter(|function| {
            function
                .source
                .is_some_and(|source| tensor_sources.contains(&source))
        })
        .map(|function| function.id)
        .collect();
    for function in &program.functions {
        if metadata.contains_key(&function.id) {
            continue;
        }
        if !guarded.candidates.contains(&function.id) && !tensor_ids.contains(&function.id) {
            continue;
        }
        if !function
            .source
            .is_some_and(|source| requested.contains(&source))
        {
            rejections.push(KernelEligibilityRejection {
                source: function.source,
                function: Some(function.id),
                span: function.span,
                reason: KernelEligibilityRejectionReason::NotRequested,
            });
            continue;
        }
        metadata.insert(
            function.id,
            MirDeviceFunctionMetadata {
                identity: MirSyntheticFunctionIdentity { parent: function.id, ordinal: 0 },
                role: MirDeviceRole::Kernel,
                shader_stage: MirKernelShaderStage::Compute,
                visibility: MirFunctionVisibility::Private,
                origin: MirFunctionOrigin::InferredKernelEntry,
                lane_domain_local: None,
                refused_backends: MirRefusedBackends::default(),
                tier: KernelTier::Default,
            },
        );
    }
    rejections
}

pub(super) fn materialize(
    unit: AnalyzedModuleApplicationView<'_>,
    types: &TypeTable,
    program: &mut MirProgram,
    metadata: &mut MirDeviceFunctionMetadataMap,
) -> Result<Vec<KernelEligibilityRejection>, Vec<MirError>> {
    let proven = unit.kernel_eligibility.eligible_helpers();
    let requested = host_roots::requested(unit);
    let tensor_sources = tensor_sources(unit, types);
    materialize_proven_with_roots(types, program, metadata, &proven, &requested, &tensor_sources)
}

#[cfg(test)]
fn materialize_proven(
    types: &TypeTable,
    program: &mut MirProgram,
    metadata: &mut MirDeviceFunctionMetadataMap,
    proven: &FxHashSet<DefId>,
) -> Result<Vec<KernelEligibilityRejection>, Vec<MirError>> {
    materialize_proven_with_roots(types, program, metadata, proven, &FxHashSet::default(), &FxHashSet::default())
}

fn materialize_proven_with_roots(
    types: &TypeTable,
    program: &mut MirProgram,
    metadata: &mut MirDeviceFunctionMetadataMap,
    proven: &FxHashSet<DefId>,
    host_roots: &FxHashSet<DefId>,
    tensor_sources: &FxHashSet<DefId>,
) -> Result<Vec<KernelEligibilityRejection>, Vec<MirError>> {
    let sources: FxHashMap<_, _> = program
        .functions
        .iter()
        .filter_map(|f| Some((f.source?, f.id)))
        .collect();
    let guarded = guarded_candidates(types, program, metadata, proven, tensor_sources);
    let candidates = &guarded.candidates;
    let mut rejections = guarded.rejections;
    let rejected_variants: Vec<_> = prepared_variants(metadata)
        .into_iter()
        .filter(|(parent, _)| !candidates.contains(parent))
        .collect();
    for (parent, _) in &rejected_variants {
        let parent_function = program.functions.iter().find(|f| f.id == *parent);
        let reason = rejections
            .iter()
            .find(|rejection| rejection.function == Some(*parent))
            .map_or(KernelEligibilityRejectionReason::NotProven, |rejection| {
                rejection.reason.clone()
            });
        rejections.push(KernelEligibilityRejection {
            source: parent_function.and_then(|function| function.source),
            function: Some(*parent),
            span: parent_function.map_or(Span::default(), |function| function.span),
            reason,
        });
    }
    let rejected: FxHashSet<_> = rejected_variants
        .into_iter()
        .map(|(_, variant)| variant)
        .collect();
    program
        .functions
        .retain(|function| !rejected.contains(&function.id));
    metadata.retain(|id, _| !rejected.contains(id));
    let roots: FxHashSet<_> = metadata.keys().copied().collect();
    let mut pending: Vec<_> = program
        .functions
        .iter()
        .filter(|f| roots.contains(&f.id))
        .flat_map(direct_callees)
        .filter_map(|callee| resolve(&callee, &sources))
        .collect();
    let host_entries: FxHashSet<_> = host_roots
        .iter()
        .filter_map(|source| sources.get(source).copied())
        .filter(|id| candidates.contains(id))
        .collect();
    pending.extend(host_entries.iter().copied());
    let mut demanded = FxHashSet::default();
    while let Some(id) = pending.pop() {
        if !candidates.contains(&id) || !demanded.insert(id) {
            continue;
        }
        if let Some(callees) = guarded.calls.get(&id) {
            pending.extend(
                callees
                    .iter()
                    .filter_map(|callee| resolve(callee, &sources)),
            );
        }
    }
    for function in program
        .functions
        .iter()
        .filter(|f| candidates.contains(&f.id) && !demanded.contains(&f.id))
    {
        rejections.push(KernelEligibilityRejection {
            source: function.source,
            function: Some(function.id),
            span: function.span,
            reason: KernelEligibilityRejectionReason::NotRequested,
        });
    }
    // Stable source order gives reproducible fresh ids without relying on a
    // hash map's iteration order.
    let originals: Vec<_> = program
        .functions
        .iter()
        .filter(|f| demanded.contains(&f.id))
        .cloned()
        .collect();
    let mut variants = prepared_variants(metadata);
    for mut function in originals {
        let parent = function.id;
        if variants.contains_key(&parent) {
            continue;
        }
        let id = MirProgram::allocate_function_id(&program.functions).map_err(|_| {
            vec![MirError::unsupported(
                function.span,
                "inferred kernel helper function-id exhaustion",
            )]
        })?;
        variants.insert(parent, id);
        function.id = id;
        function.source = None;
        function.shader_stage = Some(MirKernelShaderStage::Compute);
        metadata.insert(
            id,
            MirDeviceFunctionMetadata {
                identity: MirSyntheticFunctionIdentity { parent, ordinal: 0 },
                role: if host_entries.contains(&parent) {
                    MirDeviceRole::Kernel
                } else {
                    MirDeviceRole::Fragment
                },
                shader_stage: MirKernelShaderStage::Compute,
                visibility: MirFunctionVisibility::Private,
                origin: if host_entries.contains(&parent) {
                    MirFunctionOrigin::InferredKernelEntry
                } else {
                    MirFunctionOrigin::InferredKernelHelper
                },
                lane_domain_local: None,
                refused_backends: MirRefusedBackends::default(),
                tier: KernelTier::Default,
            },
        );
        program.functions.push(function);
    }
    let variant_ids: FxHashSet<_> = variants.values().copied().collect();
    for function in &mut program.functions {
        if roots.contains(&function.id) || variant_ids.contains(&function.id) {
            retarget(function, &sources, &variants);
        }
    }
    Ok(rejections)
}

#[derive(Default)]
struct GuardedCandidates {
    candidates: FxHashSet<MirFunctionId>,
    calls: FxHashMap<MirFunctionId, Vec<MirCallee>>,
    rejections: Vec<KernelEligibilityRejection>,
    #[cfg(test)]
    work: GuardedCandidateWork,
}

#[cfg(test)]
#[derive(Default, Debug)]
struct GuardedCandidateWork {
    candidate_bodies: usize,
    dependency_edges: usize,
}

fn guarded_candidates(
    types: &TypeTable,
    program: &MirProgram,
    metadata: &MirDeviceFunctionMetadataMap,
    proven: &FxHashSet<DefId>,
    tensor_sources: &FxHashSet<DefId>,
) -> GuardedCandidates {
    let sources: FxHashMap<_, _> = program
        .functions
        .iter()
        .filter_map(|f| Some((f.source?, f.id)))
        .collect();
    let prepared = prepared_variants(metadata);
    // Only original named non-device functions with the exact scalar body
    // shape qualify. Generic instances are source-less and cannot enter here.
    let mut candidates = FxHashSet::default();
    let mut rejections = Vec::new();
    let function_info: FxHashMap<_, _> = program
        .functions
        .iter()
        .map(|function| (function.id, (function.source, function.span)))
        .collect();
    for function in &program.functions {
        let Some(source) = function.source.filter(|source| proven.contains(source)) else {
            continue;
        };
        if metadata.contains_key(&function.id) {
            continue;
        }
        if scalar_body(types, function) || prepared.contains_key(&function.id) {
            candidates.insert(function.id);
        } else if !tensor_sources.contains(&source) {
            rejections.push(KernelEligibilityRejection {
                source: Some(source),
                function: Some(function.id),
                span: function.span,
                reason: KernelEligibilityRejectionReason::UnsupportedRepresentation,
            });
        }
    }

    // Extract every candidate body exactly once. Reverse edges make a failed
    // dependency invalidate only its callers, with no whole-program rescans.
    let mut reverse = FxHashMap::<MirFunctionId, Vec<(MirFunctionId, MirCallee)>>::default();
    let mut calls = FxHashMap::default();
    let mut rejected = FxHashSet::default();
    let mut pending = Vec::new();
    #[cfg(test)]
    let mut work = GuardedCandidateWork::default();
    for function in program
        .functions
        .iter()
        .filter(|f| candidates.contains(&f.id))
    {
        #[cfg(test)]
        {
            work.candidate_bodies += 1;
        }
        let callees = direct_callees(function);
        #[cfg(test)]
        {
            work.dependency_edges += callees.len();
        }
        for callee in &callees {
            match resolve(callee, &sources) {
                Some(id) if candidates.contains(&id) => {
                    reverse
                        .entry(id)
                        .or_default()
                        .push((function.id, callee.clone()));
                }
                _ => {
                    rejections.push(KernelEligibilityRejection {
                        source: function.source,
                        function: Some(function.id),
                        span: function.span,
                        reason: KernelEligibilityRejectionReason::Dependency(callee.clone()),
                    });
                    if rejected.insert(function.id) {
                        pending.push(function.id);
                    }
                }
            }
        }
        calls.insert(function.id, callees);
    }
    while let Some(callee_id) = pending.pop() {
        if let Some(callers) = reverse.get(&callee_id) {
            for (caller_id, edge) in callers {
                let (source, span) = function_info
                    .get(caller_id)
                    .copied()
                    .unwrap_or((None, Span::default()));
                rejections.push(KernelEligibilityRejection {
                    source,
                    function: Some(*caller_id),
                    span,
                    reason: KernelEligibilityRejectionReason::Dependency(edge.clone()),
                });
                if rejected.insert(*caller_id) {
                    pending.push(*caller_id);
                }
            }
        }
    }
    candidates.retain(|id| !rejected.contains(id));
    GuardedCandidates {
        candidates,
        calls,
        rejections,
        #[cfg(test)]
        work,
    }
}

fn prepared_variants(metadata: &MirDeviceFunctionMetadataMap) -> FxHashMap<MirFunctionId, MirFunctionId> {
    metadata
        .iter()
        .filter(|(_, row)| {
            matches!(
                row.origin,
                MirFunctionOrigin::InferredKernelHelper | MirFunctionOrigin::InferredKernelEntry
            )
        })
        .map(|(id, row)| (row.identity.parent, *id))
        .collect()
}

fn tensor_sources(unit: AnalyzedModuleApplicationView<'_>, types: &TypeTable) -> FxHashSet<DefId> {
    unit.hir
        .items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Function(function) = &item.kind else {
                return None;
            };
            (unit
                .kernel_eligibility
                .get(item.def_id)
                .is_some_and(radix_semantic::passes::kernel_eligibility::FunctionEligibility::is_eligible)
                && radix_semantic::passes::kernel_eligibility::fixed_tensor_signature(function, types))
            .then_some(item.def_id)
        })
        .collect()
}

fn demanded_closure(unit: AnalyzedModuleApplicationView<'_>, mut pending: Vec<DefId>) -> FxHashSet<DefId> {
    let mut demanded = FxHashSet::default();
    while let Some(source) = pending.pop() {
        if let Some(row) = unit.kernel_eligibility.get(source)
            && row.is_eligible()
            && demanded.insert(source)
        {
            pending.extend(row.dependencies.iter().copied());
        }
    }
    demanded
}

fn inferred_tensor_lowering_failure(
    required: bool,
    source: DefId,
    function: MirFunctionId,
    span: Span,
    errors: Vec<MirError>,
) -> Result<KernelEligibilityRejection, Vec<MirError>> {
    if required {
        Err(errors)
    } else {
        Ok(KernelEligibilityRejection {
            source: Some(source),
            function: Some(function),
            span,
            reason: KernelEligibilityRejectionReason::TensorLowering(errors),
        })
    }
}

fn inferred_tensor_allocation_failure(
    required: bool,
    source: DefId,
    function: MirFunctionId,
    span: Span,
) -> Result<KernelEligibilityRejection, Vec<MirError>> {
    if required {
        Err(vec![MirError::unsupported(
            span,
            "inferred tensor helper function-id exhaustion",
        )])
    } else {
        Ok(KernelEligibilityRejection {
            source: Some(source),
            function: Some(function),
            span,
            reason: KernelEligibilityRejectionReason::FunctionIdExhaustion,
        })
    }
}

fn inferred_tensor_missing_host_body(
    required: bool,
    source: DefId,
    span: Span,
) -> Result<KernelEligibilityRejection, Vec<MirError>> {
    if required {
        Err(vec![MirError::unsupported(
            span,
            "inferred tensor helper has no host MIR body",
        )])
    } else {
        Ok(KernelEligibilityRejection {
            source: Some(source),
            function: None,
            span,
            reason: KernelEligibilityRejectionReason::MissingHostBody,
        })
    }
}

fn inferred_tensor_missing_return_type(
    required: bool,
    source: DefId,
    function: MirFunctionId,
    span: Span,
) -> Result<KernelEligibilityRejection, Vec<MirError>> {
    if required {
        Err(vec![MirError::unsupported(span, "inferred tensor helper has no return type")])
    } else {
        Ok(KernelEligibilityRejection {
            source: Some(source),
            function: Some(function),
            span,
            reason: KernelEligibilityRejectionReason::MissingReturnType,
        })
    }
}

impl MirLowerer<'_> {
    /// Lower a separate typed device body; original typed HIR and host MIR
    /// remain authoritative and are never relabeled or retyped.
    pub(super) fn lower_inferred_tensor_variants(&mut self, body_ctx: &BodyLoweringContext<'_, '_>) {
        let sources: FxHashMap<_, _> = self
            .functions
            .iter()
            .filter_map(|function| Some((function.id, function.source?)))
            .collect();
        let direct: Vec<_> = self
            .functions
            .iter()
            .filter(|function| self.device_function_metadata.contains_key(&function.id))
            .flat_map(direct_callees)
            .filter_map(|callee| match callee {
                MirCallee::Function(id) => sources.get(&id).copied(),
                MirCallee::Definition { source, type_args } if type_args.is_empty() => Some(source),
                _ => None,
            })
            .collect();
        let required = demanded_closure(self.unit, direct);
        let host_entries = host_roots::requested(self.unit);
        let mut demanded = demanded_closure(self.unit, host_entries.iter().copied().collect());
        demanded.extend(required.iter().copied());
        let tensor_sources = tensor_sources(self.unit, self.types);
        for item in &self.unit.hir.items {
            if demanded.contains(&item.def_id) || !tensor_sources.contains(&item.def_id) {
                continue;
            }
            let HirItemKind::Function(original) = &item.kind else {
                continue;
            };
            if original.nucleum_role().is_some() {
                continue;
            }
            let parent = self
                .functions
                .iter()
                .find(|function| function.source == Some(item.def_id));
            self.kernel_eligibility_rejections
                .push(KernelEligibilityRejection {
                    source: Some(item.def_id),
                    function: parent.map(|function| function.id),
                    span: item.span,
                    reason: KernelEligibilityRejectionReason::NotRequested,
                });
        }
        for item in &self.unit.hir.items {
            if !demanded.contains(&item.def_id) || !tensor_sources.contains(&item.def_id) {
                continue;
            }
            let HirItemKind::Function(original) = &item.kind else {
                continue;
            };
            if original.nucleum_role().is_some() {
                continue;
            }
            let Some(parent) = self
                .functions
                .iter()
                .find(|function| function.source == Some(item.def_id))
                .map(|function| function.id)
            else {
                let failure =
                    inferred_tensor_missing_host_body(required.contains(&item.def_id), item.def_id, item.span);
                match failure {
                    Ok(rejection) => self.kernel_eligibility_rejections.push(rejection),
                    Err(errors) => self.errors.extend(errors),
                }
                continue;
            };
            let Ok(id) = MirProgram::allocate_function_id(&self.functions) else {
                let failure =
                    inferred_tensor_allocation_failure(required.contains(&item.def_id), item.def_id, parent, item.span);
                match failure {
                    Ok(rejection) => self.kernel_eligibility_rejections.push(rejection),
                    Err(errors) => self.errors.extend(errors),
                }
                continue;
            };
            let mut variant = original.as_ref().clone();
            variant.is_kernel = true;
            variant.nucleum_fragment = false;
            let parts = self.lower_callable_body(
                body_ctx,
                &CallableLoweringConfig {
                    error_ty: None,
                    parent_function_id: id,
                    device_role: Some(MirDeviceRole::Kernel),
                    target: CallableLoweringTarget::Function(&variant),
                    def_id: item.def_id,
                },
            );
            if !parts.errors.is_empty() {
                match inferred_tensor_lowering_failure(
                    required.contains(&item.def_id),
                    item.def_id,
                    parent,
                    item.span,
                    parts.errors,
                ) {
                    Ok(rejection) => self.kernel_eligibility_rejections.push(rejection),
                    Err(errors) => self.errors.extend(errors),
                }
                continue;
            }
            let Some(return_ty) = variant.ret_ty else {
                let failure = inferred_tensor_missing_return_type(
                    required.contains(&item.def_id),
                    item.def_id,
                    parent,
                    item.span,
                );
                match failure {
                    Ok(rejection) => self.kernel_eligibility_rejections.push(rejection),
                    Err(errors) => self.errors.extend(errors),
                }
                continue;
            };
            self.closure_environments.extend(parts.closure_environments);
            self.device_function_metadata
                .extend(parts.device_function_metadata);
            self.device_function_metadata.insert(
                id,
                MirDeviceFunctionMetadata {
                    identity: MirSyntheticFunctionIdentity { parent, ordinal: 0 },
                    role: MirDeviceRole::Kernel,
                    shader_stage: MirKernelShaderStage::Compute,
                    visibility: MirFunctionVisibility::Private,
                    origin: if host_entries.contains(&item.def_id) {
                        MirFunctionOrigin::InferredKernelEntry
                    } else {
                        MirFunctionOrigin::InferredKernelHelper
                    },
                    lane_domain_local: parts.lane_domain_local,
                    refused_backends: MirRefusedBackends::default(),
                    tier: KernelTier::Default,
                },
            );
            self.push_function_with_synthetics(
                MirFunction {
                    id,
                    source: None,
                    name: Some(variant.name),
                    params: parts.params,
                    locals: parts.locals,
                    temps: parts.temps,
                    blocks: parts.blocks,
                    return_ty: MirType::semantic(return_ty),
                    error_ty: None,
                    is_async: false,
                    is_generator: false,
                    shader_stage: Some(MirKernelShaderStage::Compute),
                    span: item.span,
                },
                parts.synthetics,
            );
        }
    }
}

fn resolve(callee: &MirCallee, sources: &FxHashMap<DefId, MirFunctionId>) -> Option<MirFunctionId> {
    match callee {
        MirCallee::Function(id) => Some(*id),
        MirCallee::Definition { source, type_args } if type_args.is_empty() => sources.get(source).copied(),
        _ => None,
    }
}

fn direct_callees(function: &MirFunction) -> Vec<MirCallee> {
    let mut callees = Vec::new();
    for block in &function.blocks {
        for statement in &block.statements {
            if let MirStatementKind::Call { callee, .. } = &statement.kind {
                callees.push(callee.clone());
            }
        }
        if let MirTerminatorKind::TryCall { callee, .. } = &block.terminator.kind {
            callees.push(callee.clone());
        }
    }
    callees
}

fn retarget(
    function: &mut MirFunction,
    sources: &FxHashMap<DefId, MirFunctionId>,
    variants: &FxHashMap<MirFunctionId, MirFunctionId>,
) {
    let rewrite = |callee: &mut MirCallee| {
        if let Some(id) = resolve(callee, sources).and_then(|id| variants.get(&id)) {
            *callee = MirCallee::Function(*id);
        }
    };
    for block in &mut function.blocks {
        for statement in &mut block.statements {
            if let MirStatementKind::Call { callee, .. } = &mut statement.kind {
                rewrite(callee);
            }
        }
        if let MirTerminatorKind::TryCall { callee, .. } = &mut block.terminator.kind {
            rewrite(callee);
        }
    }
}

fn scalar_body(types: &TypeTable, function: &MirFunction) -> bool {
    if function.is_async
        || function.shader_stage.is_some()
        || function.is_generator
        || function.error_ty.is_some()
        || !scalar_type(types, function.return_ty)
        || !function
            .params
            .iter()
            .all(|p| p.mode == MirParamMode::Owned && scalar_type(types, p.ty))
        || !function.locals.iter().all(|l| scalar_type(types, l.ty))
        || !function.temps.iter().all(|t| scalar_type(types, t.ty))
        || function.blocks.len() != 1
    {
        return false;
    }
    let block = &function.blocks[0];
    if !matches!(&block.terminator.kind, MirTerminatorKind::Return(Some(value)) if scalar_operand(value)) {
        return false;
    }
    block
        .statements
        .iter()
        .all(|statement| match &statement.kind {
            MirStatementKind::Assign { place, value } => {
                place.projections.is_empty() && scalar_type(types, value.ty) && scalar_value(&value.kind)
            }
            MirStatementKind::Call { destination: Some(place), callee, args } => {
                place.projections.is_empty() && direct_callee(callee) && args.iter().all(scalar_operand)
            }
            _ => false,
        })
}

fn direct_callee(callee: &MirCallee) -> bool {
    match callee {
        MirCallee::Function(_) => true,
        MirCallee::Definition { type_args, .. } => type_args.is_empty(),
        _ => false,
    }
}

fn scalar_type(types: &TypeTable, ty: MirType) -> bool {
    if ty.layout_id().is_some() {
        return false;
    }
    match types.get(ty.semantic_id()) {
        Type::Alias(_, inner) => scalar_type(types, MirType::semantic(*inner)),
        Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32) => true,
        _ => false,
    }
}

fn scalar_operand(operand: &MirOperand) -> bool {
    match operand {
        MirOperand::Place(place) => place.projections.is_empty(),
        MirOperand::Temp(_) | MirOperand::Value(_) | MirOperand::Constant(MirConstant::Float(_)) => true,
        MirOperand::Constant(_) => false,
    }
}

fn scalar_value(value: &MirValueKind) -> bool {
    match value {
        MirValueKind::Operand(value) => scalar_operand(value),
        MirValueKind::Unary { op: MirUnOp::Neg, operand } => scalar_operand(operand),
        MirValueKind::Binary { op: MirBinOp::Add | MirBinOp::Sub | MirBinOp::Mul | MirBinOp::Div, lhs, rhs } => {
            scalar_operand(lhs) && scalar_operand(rhs)
        }
        _ => false,
    }
}

#[cfg(test)]
#[path = "kernel_eligibility_test.rs"]
mod tests;
