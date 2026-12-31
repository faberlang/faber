//! Demand-driven inference of device variants from proven ordinary functions.
//!
//! Semantic eligibility in `radix_semantic_core::passes::kernel_eligibility` is an input, not permission
//! to clone arbitrary host MIR. This module adds a scalar-f32 MIR whitelist, closes direct-call
//! dependencies, and creates only variants demanded by existing device bodies or reachable calls
//! in authored eligible scopes. `host_roots` owns that HIR reachability scan; authored device
//! functions are lowered by `lower`, whose `apply_device_form_lowering` later checks and composes
//! device calls through `fragment_instantiation` and `fragment_composition`.
//!
//! The analyzed HIR, eligibility report, type arena, MIR program, and device metadata must describe
//! the same lowering run, with at most one named original per source definition. Source `DefId`s
//! identify those originals; program-local `MirFunctionId`s identify both originals and variants.
//! Inferred variants have no source definition; metadata's parent field retains the original's
//! identity. Tensor variants are lowered afresh from cloned typed HIR before monomorphization;
//! scalar clones and call retargeting happen after shape finalization. Original host bodies and
//! their calls are not rewritten.
//!
//! Host/reference mode only registers metadata for requested originals. Device mode appends
//! variants, removes prepared variants whose parents fail admission, and retargets device calls.
//! Ordinary refusals become attributable `KernelEligibilityRejection` rows, not rendered
//! diagnostics. Required tensor failures and scalar function-ID exhaustion stop lowering through
//! `MirError`s; optional tensor failures leave the host body available. Mutations are not
//! transactional. No files are read or written and no tools are launched here. Device composition
//! and MIR validation in `lower_analyzed_unit` must still succeed before a consumer receives
//! validated MIR.

use super::{
    AnalyzedModuleApplicationView, BodyLoweringContext, CallableLoweringConfig, CallableLoweringTarget, DefId,
    FxHashMap, FxHashSet, HirBlock, HirExpression, HirExpressionKind, HirItemKind, KernelEligibilityRejection,
    KernelEligibilityRejectionReason, MirBinOp, MirCallee, MirConstant, MirDeviceFunctionMetadata,
    MirDeviceFunctionMetadataMap, MirDeviceRole, MirError, MirFunction, MirFunctionId, MirFunctionOrigin,
    MirFunctionVisibility, MirKernelShaderStage, MirLowerer, MirOperand, MirParamMode, MirProgram, MirStatementKind,
    MirSyntheticFunctionIdentity, MirTerminatorKind, MirType, MirUnOp, MirValueKind, NumericWidth, Primitive, Span,
    Type, TypeTable,
};
#[cfg(test)]
use super::{
    MirBlock, MirBlockId, MirLayoutTable, MirLocalId, MirParam, MirPlace, MirStatement, MirTemp, MirTempId,
    MirTerminator, MirValue, MirValueId,
};
use radix_mir::device::{KernelTier, MirRefusedBackends};

mod host_roots;

/// Register requested host bodies as private inferred compute entries without changing MIR.
///
/// Called for host/reference lowering with inference enabled. Inputs must share source identities
/// and the type arena; existing metadata rows win. Scalar candidates require the MIR dependency
/// guard, while semantically proven fixed-tensor signatures use the reference body directly.
/// Newly registered rows use the original function as their parent, have no lane-domain local,
/// and do not assert that a device variant has been lowered or validated.
///
/// Returns representation, dependency, and unrequested-candidate refusals; an empty vector means
/// no refusals were recorded, not that any entry was registered. Only `metadata` is mutated.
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
                lane_domain_field: None,
                lane_region_mode: Default::default(),
                group_outer_axes: None,
                refused_backends: MirRefusedBackends::default(),
                width_refusal: None,
                tier: KernelTier::Default,
                prelaunch: None,
                symbol_suffix: None,
                hidden_size_start: None,
            },
        );
    }
    rejections
}

/// Materialize demanded device variants and rewrite calls within device bodies only.
///
/// Called after tensor-variant preparation and shape finalization with inference enabled in device
/// mode. `types`, `unit`, `program`, and `metadata` must share their identity namespaces; metadata
/// must contain any already prepared tensor variants. Host originals remain available unchanged.
/// Success returns non-fatal admission refusals, possibly empty, and leaves device composition and
/// validation to the caller. It does not prove backend support.
///
/// # Errors
/// Returns `MirError`s if a fresh scalar variant ID cannot be allocated. Earlier removals,
/// appends, and metadata edits are not rolled back on failure.
pub(super) fn materialize(
    unit: AnalyzedModuleApplicationView<'_>,
    types: &TypeTable,
    program: &mut MirProgram,
    generic_templates: &mut [MirFunction],
    metadata: &mut MirDeviceFunctionMetadataMap,
) -> Result<Vec<KernelEligibilityRejection>, Vec<MirError>> {
    let proven = unit.kernel_eligibility.eligible_helpers();
    let requested = host_roots::requested(unit);
    let tensor_sources = tensor_sources(unit, types);
    materialize_proven_with_roots(
        types,
        program,
        generic_templates,
        metadata,
        &proven,
        &requested,
        &tensor_sources,
    )
}

/// Exercise device-root demand without an analyzed HIR carrier or host-scope requests.
#[cfg(test)]
fn materialize_proven(
    types: &TypeTable,
    program: &mut MirProgram,
    metadata: &mut MirDeviceFunctionMetadataMap,
    proven: &FxHashSet<DefId>,
) -> Result<Vec<KernelEligibilityRejection>, Vec<MirError>> {
    materialize_proven_with_roots(
        types,
        program,
        &mut [],
        metadata,
        proven,
        &FxHashSet::default(),
        &FxHashSet::default(),
    )
}

/// Close MIR admission and demand separately, then prepare variants and retarget device calls.
///
/// `proven`, `host_roots`, and `tensor_sources` contain source definitions, not MIR IDs. An empty
/// host-root set permits demand only through existing metadata-bearing device functions. Prepared
/// variants are reused by parent identity; there must be at most one inferred variant per parent.
/// Rejection rows can describe both a failed parent and the removal of its prepared variant.
/// Function-ID exhaustion is fatal and can leave partial mutations in `program` and `metadata`.
fn materialize_proven_with_roots(
    types: &TypeTable,
    program: &mut MirProgram,
    generic_templates: &mut [MirFunction],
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
    // A tensor body may already have been lowered successfully even though a host-side direct
    // dependency fails the later MIR guard. Remove its variant and metadata together before
    // selecting device roots, so a rejected variant cannot seed further demand.
    let rejected_variants: Vec<_> = prepared_variants(metadata)
        .into_iter()
        .filter(|(parent, _)| !candidates.contains(parent))
        .collect();
    for (parent, _) in &rejected_variants {
        // The guard already attributes representation and dependency failures
        // to the original function. Removing its prepared variant must not
        // duplicate that report or discard any of its dependency edges.
        if rejections
            .iter()
            .any(|rejection| rejection.function == Some(*parent))
        {
            continue;
        }
        let parent_function = program.functions.iter().find(|f| f.id == *parent);
        rejections.push(KernelEligibilityRejection {
            source: parent_function.and_then(|function| function.source),
            function: Some(*parent),
            span: parent_function.map_or(Span::default(), |function| function.span),
            reason: KernelEligibilityRejectionReason::NotProven,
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
    // Admission alone must not duplicate every eligible host helper. Seed demand from calls in
    // surviving device bodies and from eligible host-scope entries, then follow guarded edges.
    let roots: FxHashSet<_> = metadata.keys().copied().collect();
    let mut pending: Vec<_> = program
        .functions
        .iter()
        .filter(|f| roots.contains(&f.id))
        .flat_map(direct_callees)
        .filter_map(|callee| resolve(&callee, &sources))
        .collect();
    // A generic device template is a device body as well: a consumer package
    // instantiates its body verbatim at a concrete call site, so helper calls
    // the template carries demand their variants now. Without this seed the
    // variant exists only for in-module concrete callers and a specialized
    // instance keeps calling the host original.
    pending.extend(
        generic_templates
            .iter()
            .filter(|template| roots.contains(&template.id))
            .flat_map(direct_callees)
            .filter_map(|callee| resolve(&callee, &sources)),
    );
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
    // Stable program-vector order gives reproducible fresh IDs without relying on a hash map's
    // iteration order or assuming that synthetic functions have source locations.
    let originals: Vec<_> = program
        .functions
        .iter()
        .filter(|f| demanded.contains(&f.id))
        .cloned()
        .collect();
    let mut variants = prepared_variants(metadata);
    // Variant IDs must clear the whole shared ID space, not only the program
    // vector: generic templates are not program functions but keep ids in the
    // same space and their device rows key those ids, so a variant reusing one
    // would overwrite a template's row.
    let mut next_id = MirProgram::allocate_function_id(&program.functions).map_err(|_| {
        vec![MirError::unsupported(
            Span::default(),
            "inferred kernel helper function-id exhaustion",
        )]
    })?;
    for id in generic_templates
        .iter()
        .map(|template| template.id)
        .chain(metadata.keys().copied())
        .chain(metadata.values().filter_map(|row| row.prelaunch))
    {
        if id.0 >= next_id.0 {
            next_id = MirFunctionId(id.0.checked_add(1).ok_or_else(|| {
                vec![MirError::unsupported(
                    Span::default(),
                    "inferred kernel helper function-id exhaustion",
                )]
            })?);
        }
    }
    for mut function in originals {
        let parent = function.id;
        if variants.contains_key(&parent) {
            continue;
        }
        let id = next_id;
        next_id = MirFunctionId(id.0.checked_add(1).ok_or_else(|| {
            vec![MirError::unsupported(
                function.span,
                "inferred kernel helper function-id exhaustion",
            )]
        })?);
        variants.insert(parent, id);
        function.id = id;
        // Keep source lookup unambiguous: the named definition still resolves to the host body.
        // Device callers reach this clone through the explicit parent-to-variant map instead.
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
                lane_domain_field: None,
                lane_region_mode: Default::default(),
                group_outer_axes: None,
                refused_backends: MirRefusedBackends::default(),
                width_refusal: None,
                tier: KernelTier::Default,
                prelaunch: None,
                symbol_suffix: None,
                hidden_size_start: None,
            },
        );
        program.functions.push(function);
    }
    // Both existing device roots and new variants must call the device versions, but ordinary
    // host functions must keep their original call graph for reference execution. A generic
    // device template joins the same rewrite so the consumer's specialized instance calls the
    // variant; templates without a device row keep their host call graph.
    let variant_ids: FxHashSet<_> = variants.values().copied().collect();
    for function in &mut program.functions {
        if roots.contains(&function.id) || variant_ids.contains(&function.id) {
            retarget(function, &sources, &variants);
        }
    }
    for template in generic_templates.iter_mut() {
        if roots.contains(&template.id) {
            retarget(template, &sources, &variants);
        }
    }
    Ok(rejections)
}

/// MIR admission results before demand pruning; not a whole-program validity certificate.
#[derive(Default)]
struct GuardedCandidates {
    /// Original function IDs whose representation and transitive direct callees were admitted.
    candidates: FxHashSet<MirFunctionId>,
    /// Calls extracted once per initial candidate, including bodies later rejected.
    calls: FxHashMap<MirFunctionId, Vec<MirCallee>>,
    /// Attributable failures; multiple dependency edges may produce rows for the same function.
    rejections: Vec<KernelEligibilityRejection>,
    /// Test-only operation counts for the graph traversal, not elapsed-time measurements.
    #[cfg(test)]
    work: GuardedCandidateWork,
}

/// Test instrumentation for the body-scan and reverse-edge closure work.
#[cfg(test)]
#[derive(Default, Debug)]
struct GuardedCandidateWork {
    /// Number of initially admitted bodies whose direct calls were extracted.
    candidate_bodies: usize,
    /// Number of direct call occurrences extracted, including duplicates and unresolved calls.
    dependency_edges: usize,
}

/// Admit proven originals by representation, then propagate failed dependencies to their callers.
///
/// Prepared inferred variants bypass the scalar-body whitelist because their device body was
/// lowered separately, but their original's calls still pass through the same dependency closure.
/// Unresolved, indirect, generic, or non-candidate targets refuse the caller transitively. This
/// computes closure only: semantic eligibility, not this worklist, is responsible for refusing
/// recursion. Inputs are borrowed without mutation; `calls` retains entries for rejected bodies.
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
    // Only original named non-device functions with semantic proof enter the graph. Scalar
    // bodies need the exact whitelist; prepared tensor variants supply a separate lowering path.
    // Source-less generic instances cannot inherit another definition's proof.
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

/// Index inferred device rows by original MIR function ID, excluding authored device functions.
///
/// Metadata must contain at most one inferred variant per parent. This helper trusts the map;
/// it neither checks that the functions exist nor distinguishes reference self-rows from clones.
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

/// Select top-level free functions with both semantic eligibility and a fixed-tensor signature.
///
/// A signature alone is insufficient: the matching eligibility row must be proven. This set
/// selects the separate tensor-body lowering path; it is not a MIR representation proof.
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
                .is_some_and(radix_semantic_core::passes::kernel_eligibility_report::FunctionEligibility::is_eligible)
                && radix_semantic_core::passes::kernel_eligibility_report::fixed_tensor_signature(function, types))
            .then_some(item.def_id)
        })
        .collect()
}

/// Follow semantic dependencies from source roots, stopping at missing or unproven rows.
///
/// Roots and results use the analyzed unit's `DefId` namespace. The visited set bounds cycles;
/// it does not itself prove acyclicity or recheck the semantic pass's body analysis.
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

/// Retain an optional tensor failure as a rejection, or return its errors unchanged if required.
///
/// `required` means reachable from an existing device body, not merely requested by a host scope.
/// Identity and span belong to the host original so reports remain attributable without a clone.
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

/// Apply the same required/optional policy to exhaustion of synthetic tensor function IDs.
///
/// A required variant returns a fatal unsupported-lowering error; an optional variant records
/// `FunctionIdExhaustion` without making successful host lowering fail.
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
    /// Lower demanded fixed-tensor device bodies from cloned typed HIR, preserving host originals.
    ///
    /// Called after items and entry are lowered, before monomorphization, only for device mode
    /// with inference enabled. `body_ctx` must carry this unit's collected callable/type maps.
    /// Existing device-body calls seed required demand; reachable eligible host scopes add optional
    /// demand. Both follow semantic eligibility dependencies. Authored device functions are
    /// skipped.
    ///
    /// Appends source-less compute variants, synthetics, closure environments, and device metadata;
    /// variants retain their host parent's MIR ID in metadata. Later `materialize` closes MIR
    /// dependencies and retargets device calls before composition.
    ///
    /// # Errors
    /// Optional failures are recorded in `kernel_eligibility_rejections`; required missing
    /// bodies/types, allocation failures, or body errors accumulate in `self.errors`. This method
    /// does not return a validation token or roll back lowering-owned state after failure.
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
            if original.is_kernel {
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
            if original.is_kernel {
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
            // A fresh HIR carrier selects the device recipe without changing the analyzed body
            // used for host lowering. Device metadata below records whether this is a host-scope
            // entry or a helper demanded transitively by another device function.
            let mut variant = original.as_ref().clone();
            variant.is_kernel = true;
            let parts = self.lower_callable_body(
                body_ctx,
                &CallableLoweringConfig {
                    error_ty: None,
                    declared_return_ty: super::return_storage_ty(
                        self.types,
                        variant
                            .ret_ty
                            .unwrap_or_else(|| self.types.primitive(Primitive::Void)),
                    ),
                    parent_function_id: id,
                    device_role: Some(MirDeviceRole::Kernel),
                    lane_role: super::lane_form::LaneFormRole::Call,
                    target: CallableLoweringTarget::Function(&variant),
                    def_id: item.def_id,
                    kernel_slice_aliases_admitted: false,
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
                    lane_domain_field: parts.lane_domain_field,
                    lane_region_mode: parts.lane_region_mode,
                    group_outer_axes: parts.group_outer_axes,
                    refused_backends: MirRefusedBackends::default(),
                    width_refusal: None,
                    tier: KernelTier::Default,
                    prelaunch: None,
                    symbol_suffix: None,
                    hidden_size_start: parts.hidden_size_start,
                },
            );
            self.carried_seeds
                .entry(item.def_id)
                .or_default()
                .insert(id, parts.carried_seeds);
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
                    is_arena: false,
                    shader_stage: Some(MirKernelShaderStage::Compute),
                    span: item.span,
                },
                parts.synthetics,
            );
        }
    }
}

/// Resolve concrete function IDs and non-generic source calls in this program's source index.
///
/// `None` means no supported target could be resolved, not that a call is harmless. Function-ID
/// callees are returned unchecked; callers must still test membership in the candidate set.
fn resolve(callee: &MirCallee, sources: &FxHashMap<DefId, MirFunctionId>) -> Option<MirFunctionId> {
    match callee {
        MirCallee::Function(id) => Some(*id),
        MirCallee::Definition { source, type_args } if type_args.is_empty() => sources.get(source).copied(),
        _ => None,
    }
}

/// Collect ordinary and failable call targets in block/statement order, preserving duplicates.
///
/// Runtime intrinsics and closure-value construction are not direct-call edges. The scalar
/// whitelist independently excludes those forms; this scan is also used on prepared device roots.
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

/// Rewrite resolvable ordinary and failable calls whose original has a prepared device variant.
///
/// The caller chooses device functions only. Unresolved targets and targets absent from `variants`
/// remain unchanged for later composition checks; call arguments and destinations are untouched.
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

/// Check the bounded, single-block f32 representation suitable for a scalar device clone.
///
/// Requires synchronous, non-generator host MIR without layouts, alternate exits, projections,
/// runtime operations, or control-flow joins. Parameters must be owned; assignments admit only
/// scalar arithmetic and calls must have a destination. This is a shape whitelist, not a type or
/// call-target validator: analyzed types, later dependency closure, and MIR validation supply
/// those separate obligations.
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

/// Recognize concrete or non-generic named call syntax without proving target admission.
fn direct_callee(callee: &MirCallee) -> bool {
    match callee {
        MirCallee::Function(_) => true,
        MirCallee::Definition { type_args, .. } => type_args.is_empty(),
        _ => false,
    }
}

/// Accept semantic f32 and its aliases, refusing any explicit physical layout on the input.
///
/// Type IDs and alias chains must be valid in `types`; this is not an arena-integrity check.
fn scalar_type(types: &TypeTable, ty: MirType) -> bool {
    if ty.layout_id().is_some() {
        return false;
    }
    match types.get(ty.semantic_id()) {
        Type::Alias(_, inner) => scalar_type(types, MirType::semantic(*inner)),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => true,
        _ => false,
    }
}

/// Admit whole places, temporaries, block-local values, and floating constants by shape only.
///
/// The enclosing body/type checks and MIR validator establish the referenced storage's type;
/// integer and other constant carriers are deliberately not part of this scalar subset.
fn scalar_operand(operand: &MirOperand) -> bool {
    match operand {
        MirOperand::Place(place) => place.projections.is_empty(),
        MirOperand::Temp(_) | MirOperand::Value(_) | MirOperand::Constant(MirConstant::Float(_)) => true,
        MirOperand::Constant(_) => false,
    }
}

/// Whitelist operand forwarding, negation, and the four basic binary arithmetic operations.
///
/// This deliberately excludes conversions, options, closures, and tensor/runtime machinery even
/// when the surrounding semantic function has an eligibility proof.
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
