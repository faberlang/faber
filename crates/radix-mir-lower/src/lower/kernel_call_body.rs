//! Second lowerings of launched whole-grid-reduction kernels for their device callers.
//!
//! One kernel definition has two uses with different lane forms. A host launch makes a returned
//! ungrouped `thread lane` reduction the grid itself, which is why `lower` selects that form for a
//! public, infallible kernel body. A device call runs the callee inside the caller's invocation,
//! where a whole-grid reduction has no grid to be; composing one grid into another kernel's lane
//! is the `nucleum_lane_fragment_clash` refusal.
//!
//! The form is therefore chosen per use rather than per definition. `lower` records each launched
//! body whose selected region is that returned reduction; this pass lowers such a body a second
//! time from the same analyzed HIR under [`LaneFormRole::Call`](super::lane_form::LaneFormRole),
//! appends it as a source-less private fragment-role compute variant, and retargets only the device
//! call sites to it. Host call sites keep the launched body, so a call from `main` remains a grid.
//!
//! The variant is identified by [`MirFunctionOrigin::KernelCallBody`] and its parent, never by a
//! name or a missing source. Private helpers are unaffected: they are only ever lowered as call
//! bodies, so they already take the sequential form.
//!
//! Failures from the second lowering are recorded in `self.errors` and no variant is appended.
//! They exist only when a device caller exists, so the failure is closed, and MIR validation and
//! composition still have to succeed before execution. Mutations are not transactional; nothing
//! here reads files or launches tools.

use super::{
    BodyLoweringContext, CallableLoweringConfig, CallableLoweringTarget, DefId, MirCallee, MirDeviceFunctionMetadata,
    MirDeviceRole, MirError, MirFunction, MirFunctionId, MirFunctionOrigin, MirFunctionVisibility,
    MirKernelShaderStage, MirLowerer, MirProgram, MirStatementKind, MirSyntheticFunctionIdentity, MirTerminatorKind,
    MirType, lane_form,
};
use radix_mir::device::MirRefusedBackends;

impl MirLowerer<'_> {
    /// Append a sequential call body for each launched grid-reduction kernel a device function calls.
    ///
    /// Called after every authored and inferred device body is lowered and before shape
    /// finalization, so the recorded parents include inferred bodies. `body_ctx` must carry this
    /// unit's collected callable/type maps.
    ///
    /// For each recorded parent with at least one device-role caller, the analyzed HIR is lowered
    /// again under the call role, the variant is appended with private compute metadata, and those
    /// device call sites are rewritten to the variant. Host callers are untouched.
    ///
    /// # Errors
    /// Body errors from a second lowering and function-ID exhaustion accumulate in `self.errors`;
    /// a parent that fails keeps its call sites, so a later clash or validation error is still
    /// reported rather than silently passing.
    pub(super) fn lower_kernel_call_bodies(&mut self, body_ctx: &BodyLoweringContext<'_, '_>) {
        let recorded = std::mem::take(&mut self.grid_reduction_launch_bodies);
        if recorded.is_empty() {
            return;
        }
        let roles = radix_mir::device_roles_from_hir(self.unit.hir);
        let device_functions: Vec<MirFunctionId> = self
            .functions
            .iter()
            .filter(|function| {
                function
                    .source
                    .is_some_and(|source| roles.contains_key(&source))
                    || self.device_function_metadata.contains_key(&function.id)
            })
            .map(|function| function.id)
            .collect();
        for (parent, def_id) in recorded {
            let callers: Vec<MirFunctionId> = device_functions
                .iter()
                .copied()
                .filter(|id| *id != parent)
                .filter(|id| {
                    self.functions
                        .iter()
                        .any(|function| function.id == *id && calls_source(function, def_id, parent))
                })
                .collect();
            if callers.is_empty() {
                continue;
            }
            let Some(span) = self
                .functions
                .iter()
                .find(|function| function.id == parent)
                .map(|function| function.span)
            else {
                continue;
            };
            let Some(original) = self
                .unit
                .hir
                .items
                .iter()
                .find(|item| item.def_id == def_id)
                .and_then(|item| match &item.kind {
                    radix_hir::HirItemKind::Function(function) => Some(function),
                    _ => None,
                })
            else {
                continue;
            };
            let variant_body = original.as_ref().clone();
            if !variant_body.type_params.is_empty() {
                // A generic kernel is a template here; a consumer package instantiates both uses
                // from it, so there is no concrete body to lower a second time in this unit.
                continue;
            }
            let Some(return_ty) = variant_body.ret_ty else {
                self.errors.push(MirError::unsupported(
                    span,
                    "a kernel with a launched grid reduction and device callers has no return type",
                ));
                continue;
            };
            let Ok(variant) = MirProgram::allocate_function_id(&self.functions) else {
                self.errors.push(MirError::unsupported(
                    span,
                    "a kernel with both a launched and a called grid reduction needs another function id",
                ));
                continue;
            };
            let parts = self.lower_callable_body(
                body_ctx,
                &CallableLoweringConfig {
                    error_ty: None,
                    declared_return_ty: super::return_storage_ty(self.types, return_ty),
                    parent_function_id: variant,
                    device_role: Some(MirDeviceRole::Fragment),
                    lane_role: lane_form::LaneFormRole::Call,
                    target: CallableLoweringTarget::Function(&variant_body),
                    def_id,
                    kernel_slice_aliases_admitted: variant_body.is_kernel,
                },
            );
            if !parts.errors.is_empty() {
                self.errors.extend(parts.errors);
                continue;
            }
            let (tier, symbol_suffix) = self
                .device_function_metadata
                .get(&parent)
                .map_or((radix_mir::device::KernelTier::Default, None), |row| {
                    (row.tier, row.symbol_suffix)
                });
            self.closure_environments.extend(parts.closure_environments);
            self.device_function_metadata
                .extend(parts.device_function_metadata);
            self.device_function_metadata.insert(
                variant,
                MirDeviceFunctionMetadata {
                    identity: MirSyntheticFunctionIdentity { parent, ordinal: 0 },
                    role: MirDeviceRole::Fragment,
                    shader_stage: MirKernelShaderStage::Compute,
                    visibility: MirFunctionVisibility::Private,
                    origin: MirFunctionOrigin::KernelCallBody,
                    lane_domain_local: parts.lane_domain_local,
                    lane_domain_field: parts.lane_domain_field,
                    lane_region_mode: parts.lane_region_mode,
                    group_outer_axes: parts.group_outer_axes,
                    refused_backends: MirRefusedBackends::default(),
                    width_refusal: None,
                    tier,
                    prelaunch: None,
                    symbol_suffix,
                    hidden_size_start: parts.hidden_size_start,
                },
            );
            self.carried_seeds
                .entry(def_id)
                .or_default()
                .insert(variant, parts.carried_seeds);
            self.push_function_with_synthetics(
                MirFunction {
                    id: variant,
                    source: None,
                    name: Some(variant_body.name),
                    params: parts.params,
                    locals: parts.locals,
                    temps: parts.temps,
                    blocks: parts.blocks,
                    return_ty: MirType::semantic(return_ty),
                    error_ty: None,
                    is_async: variant_body.is_async,
                    is_generator: variant_body.is_generator,
                    is_arena: false,
                    shader_stage: Some(MirKernelShaderStage::Compute),
                    span,
                },
                parts.synthetics,
            );
            for caller in callers {
                if let Some(function) = self
                    .functions
                    .iter_mut()
                    .find(|function| function.id == caller)
                {
                    retarget(function, def_id, parent, variant);
                }
            }
        }
    }
}

/// Whether `function` calls the source definition `def_id`, or the program function `parent`.
fn calls_source(function: &MirFunction, def_id: DefId, parent: MirFunctionId) -> bool {
    direct_callees(function).any(|callee| match callee {
        MirCallee::Function(id) => *id == parent,
        MirCallee::Definition { source, type_args } => *source == def_id && type_args.is_empty(),
        MirCallee::Closure(_) | MirCallee::Value(_) => false,
    })
}

/// Ordinary and failable call targets in block order.
fn direct_callees(function: &MirFunction) -> impl Iterator<Item = &MirCallee> {
    function.blocks.iter().flat_map(|block| {
        block
            .statements
            .iter()
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::Call { callee, .. } => Some(callee),
                _ => None,
            })
            .chain(match &block.terminator.kind {
                MirTerminatorKind::TryCall { callee, .. } => Some(callee),
                _ => None,
            })
    })
}

/// Rewrite calls naming `def_id` or `parent` to the call-body `variant`.
///
/// Arguments and destinations are untouched: the call body has the same signature as the launch
/// body except for the lane parameter a call never passes.
fn retarget(function: &mut MirFunction, def_id: DefId, parent: MirFunctionId, variant: MirFunctionId) {
    let rewrite = |callee: &mut MirCallee| {
        let matches = match callee {
            MirCallee::Function(id) => *id == parent,
            MirCallee::Definition { source, type_args } => *source == def_id && type_args.is_empty(),
            MirCallee::Closure(_) | MirCallee::Value(_) => false,
        };
        if matches {
            *callee = MirCallee::Function(variant);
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
