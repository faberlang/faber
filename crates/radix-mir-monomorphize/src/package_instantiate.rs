//! Specializes generic MIR calls after package identities and arenas have been merged.
//!
//! Unit lowering in `monomorphize` retains generic templates separately from executable functions.
//! This pass reconstructs existing instance keys from signatures, clones missing type/shape
//! instances, and rewrites matching `Definition` calls to function IDs. Shape arguments are part of
//! instance identity: a source `DefId` alone cannot distinguish two specializations of the same
//! template.
//!
//! Inputs must already share the merged program's definition, function, type/index, and symbol
//! namespaces. Ordered generic declarations, struct fields, tensor-policy facts, and device routes
//! accompany the templates; this file does not perform import resolution or arena remapping. It
//! indexes concrete signatures before rewriting calls, finalizes cloned types and shape constants,
//! resolves tensor-policy sites, and propagates device metadata before device-call composition in
//! `crate::fragment_composition`. Generic templates and original parameter-bearing synthetic
//! helpers are retained, not made executable merely by this pass; unrelated call signatures and
//! runtime shape obligations need separate checks.
//!
//! Results are instance records and, for device-aware entry points, imported-device registrations.
//! They are not a validation token: the caller in `radix-program/src/mir/lower.rs` rebuilds the
//! validation context and `ValidatedMir`. Empty templates bypass all work, including composition.
//! Binding, substitution, policy, and composition failures return `MirError` values; mutation of
//! the program, type table, and metadata is not rolled back on error. Fresh-ID and shape-product
//! arithmetic retain unchecked paths described on the main entry point. No files are read or
//! written and no tools or program bodies are executed; composition uses its active
//! thread-local/default budget.

use super::monomorphize::monomorphize_closures::{
    SyntheticRef, closure_env_contains_param, place_references_any_env,
    rewrite_function_closure_envs, rewrite_place_closure_envs, rewrite_synthetic_refs_in_function,
};
use super::{
    MirError, MirGenericParam, MirSortDirectionTemplate, MirTensorEdgePolicyMetadata,
    MirTensorEdgePolicyProvider, MirTensorEdgePolicySelector, MirTensorLimesTemplate,
    MirTensorPolicyHelperTemplate, MirTensorPolicyOp, MirTensorPolicyTemplate,
    monomorphize::MAX_MONOMORPHIZATIONS,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::device::MirDeviceFunctionMetadataMap;
use radix_mir::generic::{
    ExistingTypeIndex, MirPolicyBindings, MirShapeBindings,
    bind_generic_type_witness_with_policies, canonical_index, function_contains_shape_size,
    instantiate_generic_type_with_policies, substitute_shape_size_constants,
    substitute_tensor_from_flat_shape_size_constants,
};
use radix_mir::{
    MirBuiltinEdgePolicy, MirCallee, MirClosureEnvironment, MirClosureEnvironmentId, MirConstant,
    MirEdgePolicy, MirExternalFunctionIdentity, MirFunction, MirFunctionId, MirFunctionIndex,
    MirGenericBindings, MirIntrinsic, MirLocal, MirMonomorphization, MirMonomorphizationKey,
    MirOperand, MirParam, MirPlace, MirPlaceBase, MirProgram, MirProjection, MirStatementKind,
    MirTerminatorKind, MirType, MirValue, MirValueKind, type_contains_param,
};
use radix_semantic_core::file_interface::{
    FileExportKind, FileInterface, InterfaceDeviceContract, InterfaceDeviceRole,
    InterfaceDeviceVisibility,
};
use radix_semantic_core::{IndexExpr, IndexId, Primitive, Type, TypeId, TypeTable};
use radix_types::RuntimeExtentId;
use std::collections::HashMap;

/// Add source-less callers of eligible helpers (and nested closures capturing from an eligible
/// parent closure's environment) until the dependency graph reaches a fixed point.
#[doc(hidden)]
pub fn propagate_synthetic_helper_eligibility(
    helpers: &[&MirFunction],
    eligible: &mut FxHashSet<MirFunctionId>,
) {
    propagate_synthetic_helper_eligibility_with_envs(helpers, &[], eligible);
}

fn propagate_synthetic_helper_eligibility_with_envs(
    helpers: &[&MirFunction],
    closure_environments: &[MirClosureEnvironment],
    eligible: &mut FxHashSet<MirFunctionId>,
) {
    struct RefChecker<'a> {
        eligible: &'a FxHashSet<MirFunctionId>,
        found: bool,
    }
    impl radix_mir::visit::MirVisitor for RefChecker<'_> {
        fn visit_callee(&mut self, callee: &MirCallee) {
            match callee {
                MirCallee::Function(id) if self.eligible.contains(id) => self.found = true,
                MirCallee::Closure(closure) if self.eligible.contains(&closure.function) => {
                    self.found = true
                }
                _ => {}
            }
            if !self.found {
                radix_mir::visit::walk_callee(self, callee);
            }
        }

        fn visit_value(&mut self, value: &MirValue) {
            if let MirValueKind::Closure(closure) = &value.kind
                && self.eligible.contains(&closure.function)
            {
                self.found = true;
                return;
            }
            radix_mir::visit::walk_value(self, value);
        }

        fn visit_operand(&mut self, operand: &MirOperand) {
            if let MirOperand::Constant(MirConstant::Function(id)) = operand
                && self.eligible.contains(id)
            {
                self.found = true;
                return;
            }
            radix_mir::visit::walk_operand(self, operand);
        }
    }
    let owners_by_env: FxHashMap<MirClosureEnvironmentId, MirFunctionId> = closure_environments
        .iter()
        .map(|env| (env.id, env.function))
        .collect();
    let helper_ids: FxHashSet<MirFunctionId> = helpers.iter().map(|function| function.id).collect();
    loop {
        let mut changed = false;
        for function in helpers {
            let mut checker = RefChecker {
                eligible,
                found: false,
            };
            radix_mir::visit::walk_function(&mut checker, function);
            if checker.found && eligible.insert(function.id) {
                changed = true;
            }
        }
        for env in closure_environments {
            if !helper_ids.contains(&env.function) || eligible.contains(&env.function) {
                continue;
            }
            let captures_eligible_parent = env.captures.iter().any(|capture| {
                capture.source_place.projections.iter().any(|proj| {
                    matches!(
                        proj,
                        radix_mir::MirProjection::ClosureCapture { environment, .. }
                            if owners_by_env
                                .get(environment)
                                .is_some_and(|owner| eligible.contains(owner))
                    )
                })
            });
            if captures_eligible_parent && eligible.insert(env.function) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Shared diagnostic for shape constants still present after the final pass over new functions.
const UNRESOLVED_SHAPE_SIZE_SURVIVOR: &str =
    "unresolved shape-size constant survives monomorphization";
/// Stable issue for a signature-only device import: a role alone cannot supply a composable body.
const IMPORTED_DEVICE_BODY_MISSING: &str = "imported_device_body_missing";
/// Stable issue for an imported device key without resolvable bindings or a formal runtime witness.
/// Such a failure must not silently fall back to provider dispatch.
const IMPORTED_DEVICE_BINDINGS_UNRESOLVED: &str = "imported_device_bindings_unresolved";
/// Stable issue for contradictory consumer-local and imported roles on the same merged source.
/// Composition must use one role authority rather than silently overwriting either fact.
const CONSUMER_DEVICE_ROLE_CONFLICT: &str = "consumer_device_role_conflict";

/// Provider identity and device contract carried from an export interface into package linking.
///
/// The contract preserves role, visibility, and explicit body availability together. A route can
/// describe a missing body; its presence alone does not authorize instantiation. This carrier does
/// not load or validate a canonical body artifact. The matching retained MIR template must be
/// supplied separately: this route is admission metadata, not the body itself.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportedDeviceRoute {
    /// Provider product, ordered module-path segments, and exported function name, not a local ID.
    pub identity: MirExternalFunctionIdentity,
    /// Exported role, launch visibility, and body channel; `Missing` is retained for rejection at
    /// use.
    pub contract: InterfaceDeviceContract,
}

impl ImportedDeviceRoute {
    /// Collect routes for all function exports carrying a device contract in `interface`.
    ///
    /// `product` and `module_segments` identify the provider, not the importing module.
    /// Non-function and non-device exports are skipped; an empty result means no qualifying
    /// exports. Export-map iteration order is retained, with no sorting guarantee. Contracts are
    /// cloned unchanged, including a `Missing` body channel, so later use can fail closed rather
    /// than lose the role.
    #[must_use]
    pub fn from_interface(
        product: &str,
        module_segments: &[String],
        interface: &FileInterface,
    ) -> Vec<Self> {
        interface
            .exports
            .values()
            .filter_map(|export| {
                let FileExportKind::Function(callable) = &export.kind else {
                    return None;
                };
                let contract = callable.device.clone()?;
                Some(Self {
                    identity: MirExternalFunctionIdentity::new(
                        product.to_owned(),
                        module_segments.to_vec(),
                        export.name.clone(),
                    ),
                    contract,
                })
            })
            .collect()
    }

    /// Whether any function export has both a device contract and an alternate-exit type.
    ///
    /// Import lowering in `lower/context.rs` uses this to enable handled-block fault delivery,
    /// avoiding synchronization at every imported failable device call. The predicate does not
    /// inspect device role, visibility, or body availability; an empty interface returns `false`.
    #[must_use]
    pub fn interface_has_failable_kernel(interface: &FileInterface) -> bool {
        interface.exports.values().any(|export| {
            matches!(
                &export.kind,
                FileExportKind::Function(callable)
                    if callable.device.is_some() && callable.err.is_some()
            )
        })
    }

    /// Format the provider route for diagnostics, joining module segments with `::`.
    ///
    /// This is display text, not an escaping or identity codec. An empty module path still leaves
    /// both separators around its empty component.
    #[must_use]
    pub fn display_key(&self) -> String {
        format!(
            "{}::{}::{}",
            self.identity.product,
            self.identity.module_path.join("::"),
            self.identity.name
        )
    }
}

/// Imported device routes keyed by generic-template source in the merged `DefId` namespace.
///
/// The package linker joins import identities to remapped template sources before building this
/// index. An empty index means no imported device roles are supplied; consumer-local roles remain
/// separate inputs to composition. This map does not check body availability or role consistency.
#[derive(Debug, Clone, Default)]
pub struct ImportedDeviceIndex {
    by_source: FxHashMap<DefId, ImportedDeviceRoute>,
}

impl ImportedDeviceIndex {
    /// Collect routes whose keys already use the merged program's template-source namespace.
    ///
    /// For duplicate sources the last route wins; callers must establish that this is the intended
    /// route, since conflicting duplicates are not diagnosed here. Empty input builds an empty map.
    #[must_use]
    pub fn from_routes(routes: impl IntoIterator<Item = (DefId, ImportedDeviceRoute)>) -> Self {
        Self {
            by_source: routes.into_iter().collect(),
        }
    }

    /// Borrow the route for a merged template source, or `None` when it is not indexed.
    ///
    /// `Some` does not imply that the route has a composable body.
    #[must_use]
    pub fn get(&self, source: DefId) -> Option<&ImportedDeviceRoute> {
        self.by_source.get(&source)
    }

    /// Borrow all source/route pairs for composition, in unspecified hash-map order.
    pub fn iter(&self) -> impl Iterator<Item = (&DefId, &ImportedDeviceRoute)> {
        self.by_source.iter()
    }
}

/// Record of an imported device instance selected for a rewritten consumer call.
///
/// Registrations are deduplicated by specialization key within one pass and include reused
/// instances as well as newly cloned ones. The route is cloned unchanged, including a canonical
/// body channel. This is provenance, not a validation proof; composition may subsequently prune an
/// inlined helper from the program.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportedDeviceRegistration {
    /// Merged source plus ordered type and canonicalized shape arguments that identify the
    /// instance.
    pub key: MirMonomorphizationKey,
    /// Function ID selected before composition; an inlined helper need not survive pruning.
    pub function: MirFunctionId,
    /// Imported provider identity and contract used to admit this call's instance.
    pub route: ImportedDeviceRoute,
}

/// Borrowed, merged struct facts used to recover field-projected call-argument types.
///
/// All definitions, field/parameter symbols, and types must belong to the same merged namespaces as
/// the program and its arenas. Applied structs need their arguments substituted into the field
/// type: using the container type as a generic witness would bind the wrong specialization.
/// Returned type witnesses must be checked against the selected callee later; this metadata does
/// not certify field access legality, parameter arity, or whole-call assignability.
/// Missing metadata yields no field witness, not a guessed type.
pub struct PackageStructMetadata<'a> {
    /// Declared field types by struct definition and field symbol, before applied-argument binding.
    pub struct_fields: &'a HashMap<DefId, HashMap<radix_lexer::Symbol, MirType>>,
    /// Generic parameter names in declaration order, paired with an applied struct's type/size
    /// args. An absent entry leaves the declared field type unchanged; an empty list binds no
    /// arguments.
    pub struct_type_params: &'a HashMap<DefId, Vec<radix_lexer::Symbol>>,
    /// Checked nominal associated-size supplies in the merged definition namespace; `None` refuses conflicts.
    pub assoc_size_supplies: &'a HashMap<
        DefId,
        Option<Vec<radix_semantic_core::file_interface::InterfaceAssocSizeSupplyRow>>,
    >,
    /// Names of source scalar bindings used by runtime size witnesses; `None` refuses conflicts.
    pub size_binding_names: &'a HashMap<DefId, Option<Symbol>>,
}

/// Specialize matching generic `Definition` calls without supplying device or tensor-policy facts.
///
/// `program`, retained `templates`, ordered `generic_params`, and optional struct metadata must
/// already use `types` and `interner` in the merged namespaces. `None` for struct metadata disables
/// field-projection witnesses. Existing instances with recoverable keys are reused; missing keys
/// clone templates. The returned records include indexed existing instances, not just new clones,
/// and their order is not an API guarantee. Unmatched definition callees are left alone.
///
/// This wrapper supplies empty device inputs and discards registrations. See
/// [`instantiate_merged_generic_calls_with_tensor_edge_policy`] for mutation and validation duties.
/// Empty templates return an empty vector without processing the program.
///
/// # Errors
/// Returns collected [`MirError`] values for binding, substitution, finalization, or initial ID
/// allocation failures. No rollback is provided; failure does not leave a validated program.
///
/// # Panics
/// Inherits the arena-handle, fresh-ID, and shape-folding limitations of
/// [`instantiate_merged_generic_calls_with_tensor_edge_policy`].
pub fn instantiate_merged_generic_calls(
    program: &mut MirProgram,
    templates: &[MirFunction],
    generic_params: &[(DefId, Vec<MirGenericParam>)],
    types: &mut TypeTable,
    interner: &Interner,
    struct_metadata: Option<&PackageStructMetadata<'_>>,
) -> Result<Vec<MirMonomorphization>, Vec<MirError>> {
    instantiate_merged_generic_calls_with_devices(
        program,
        templates,
        generic_params,
        types,
        interner,
        struct_metadata,
        &ImportedDeviceIndex::from_routes([]),
        &HashMap::new(),
        &std::collections::HashSet::new(),
    )
    .map(|(monomorphizations, _)| monomorphizations)
}

/// Specialize package generic calls and compose device calls using an initially empty metadata map.
///
/// Uses the merged input contract of [`instantiate_merged_generic_calls`]. Imported routes and
/// consumer-local roles are keyed by merged source `DefId`; `consumer_launch_entries` identifies
/// local launchable sources that composition must retain. Imported public kernels join those
/// entries. The returned pair contains instance records and deduplicated imported registrations;
/// either can be empty. Only instances selected by rewritten calls are registered.
///
/// This wrapper cannot preserve pre-existing function metadata, including source-less device
/// closures. Use [`instantiate_merged_generic_calls_with_devices_and_metadata`] when such rows must
/// cross this boundary. Empty templates bypass composition even if roles were supplied.
///
/// # Errors
/// In addition to binding, substitution, finalization, and initial ID allocation errors, rejects
/// missing imported bodies, contradictory local/imported roles, and composition failures such as
/// cycles or exceeded expansion budgets. Mutations are not rolled back.
///
/// # Panics
/// Inherits the arena-handle, fresh-ID, shape-folding, and composition limitations of
/// [`instantiate_merged_generic_calls_with_tensor_edge_policy`].
#[allow(clippy::type_complexity)]
pub fn instantiate_merged_generic_calls_with_devices(
    program: &mut MirProgram,
    templates: &[MirFunction],
    generic_params: &[(DefId, Vec<MirGenericParam>)],
    types: &mut TypeTable,
    interner: &Interner,
    struct_metadata: Option<&PackageStructMetadata<'_>>,
    imported_devices: &ImportedDeviceIndex,
    consumer_roles: &HashMap<DefId, radix_mir::MirDeviceRole>,
    consumer_launch_entries: &std::collections::HashSet<DefId>,
) -> Result<(Vec<MirMonomorphization>, Vec<ImportedDeviceRegistration>), Vec<MirError>> {
    let mut device_function_metadata = MirDeviceFunctionMetadataMap::default();
    instantiate_merged_generic_calls_with_devices_and_metadata(
        program,
        templates,
        generic_params,
        types,
        interner,
        struct_metadata,
        &mut device_function_metadata,
        imported_devices,
        consumer_roles,
        consumer_launch_entries,
    )
}

/// Specialize and compose with caller-owned device metadata and no portable tensor-policy facts.
///
/// Uses the merged input and device-role contracts of
/// [`instantiate_merged_generic_calls_with_devices`]. Metadata keys must share the
/// program/templates' function-ID namespace. Template rows are copied to source-backed instances
/// that lack a row, and synthetic closure rows remain explicit inputs to composition. The map is
/// updated in place; it is not rebuilt from role bits.
///
/// This wrapper supplies empty tensor-policy metadata with resolution required; it cannot discover
/// omitted deferred-site facts. Package callers carrying limes metadata must instead use
/// [`instantiate_merged_generic_calls_with_tensor_edge_policy`]. The returned pair has the same
/// meaning as the device-aware wrapper; it is not validated MIR.
///
/// # Errors
/// Returns binding, substitution, shape, initial ID allocation, device-admission, role-conflict,
/// and composition errors of [`instantiate_merged_generic_calls_with_tensor_edge_policy`]. Mutated
/// state, including metadata, is not rolled back.
///
/// # Panics
/// Inherits the arena-handle, fresh-ID, shape-folding, and composition limitations of
/// [`instantiate_merged_generic_calls_with_tensor_edge_policy`].
#[allow(clippy::type_complexity)]
pub fn instantiate_merged_generic_calls_with_devices_and_metadata(
    program: &mut MirProgram,
    templates: &[MirFunction],
    generic_params: &[(DefId, Vec<MirGenericParam>)],
    types: &mut TypeTable,
    interner: &Interner,
    struct_metadata: Option<&PackageStructMetadata<'_>>,
    device_function_metadata: &mut MirDeviceFunctionMetadataMap,
    imported_devices: &ImportedDeviceIndex,
    consumer_roles: &HashMap<DefId, radix_mir::MirDeviceRole>,
    consumer_launch_entries: &std::collections::HashSet<DefId>,
) -> Result<(Vec<MirMonomorphization>, Vec<ImportedDeviceRegistration>), Vec<MirError>> {
    instantiate_merged_generic_calls_with_tensor_edge_policy(
        program,
        templates,
        generic_params,
        types,
        interner,
        struct_metadata,
        device_function_metadata,
        imported_devices,
        consumer_roles,
        consumer_launch_entries,
        &MirTensorEdgePolicyMetadata::default(),
        true,
    )
}

/// Specialize merged generic calls, resolve portable tensor policies, and compose device calls.
///
/// All MIR and side tables must already be remapped to one definition/function namespace, type and
/// index arena, and interner. Function IDs must be unique across executable functions and retained
/// templates; metadata keys must identify their intended functions in that same namespace. Each
/// source-backed template needs its ordered generic declaration. Template sources, generic
/// declaration sources, and deferred-site keys must be unique: collection into maps keeps the last
/// duplicate, without diagnosing a conflict. Templates with no source are not definition-call
/// targets. The pass does not diagnose every missing table entry or validate unrelated definition
/// calls. `struct_metadata == None` disables field witnesses. Device routes, local roles, launch
/// entries, and function metadata follow
/// [`instantiate_merged_generic_calls_with_devices_and_metadata`]. Type/index graphs and
/// parent-shape binding chains traversed by substitution must be acyclic; cycle freedom is not
/// verified here.
///
/// Tensor-policy metadata identifies template sites by source and destination temporary and
/// provides checked policy/element/rank matches. With `require_tensor_edge_resolution == false`, a
/// new instance lacking a provider or linked callback can be deferred without a diagnostic, leaving
/// its call as a definition callee. This does not suppress malformed-site or ambiguous-provider
/// errors. An already-concrete instance with a recoverable key cannot defer its recorded policy
/// sites. The final package pass supplies `true` so missing providers and callbacks are errors too;
/// the library-append path in `radix-program/src/mir/lower.rs` supplies `false` while more bodies
/// and policy facts can still arrive. Deferral is not transactional: helper clones and interned
/// types created before the missing policy was discovered can remain.
///
/// On success, newly keyed instances pass the signature/storage generic-parameter check, and all
/// newly appended bodies pass the shape-size survivor scan. Original parameter-bearing helpers can
/// remain in the program; success does not certify that every retained body is executable.
/// The first result vector includes reconstructable existing instances and newly created generic
/// instances; synthetic helpers are not separate monomorphization records. The second registers
/// imported instances selected by calls, once per key. Ordering is not guaranteed, and composition
/// may prune inlined functions after these records are made. Empty templates return two empty
/// vectors without touching the program or composing device calls.
///
/// Program bodies, `types`, and device metadata are mutated in place, with no rollback on error.
/// Successful return is not full MIR validation: the caller must rebuild its validation context and
/// obtain a fresh `ValidatedMir` before execution or emission. Newly instantiated types use
/// semantic identity without preserving old layout handles; rebuilding layouts belongs to that
/// caller.
///
/// # Errors
/// Returns [`MirError`] values for incompatible or unresolved witnesses, initial function-ID
/// allocation exhaustion, substitution failures, unresolved shape constants or deferred vector
/// operations, missing/ambiguous tensor policies or callbacks, missing imported bodies, device-role
/// conflicts, or device composition failures (including cycles and expansion limits). Some
/// failures stop at a phase boundary rather than collecting diagnostics from all later phases.
///
/// # Panics
/// Invalid arena or symbol handles can panic in their owning lookups. Initial function-ID
/// allocation is checked, but later clone increments are not: callers must leave enough `u32`
/// headroom, including synthetic helpers. Shape-size folding can overflow an unchecked `i64`
/// dimension product, and device composition has unchecked fresh-ID/count arithmetic. Such overflow
/// can panic when overflow checks are enabled; it is not consistently translated to `MirError`.
/// Synthetic-helper recursion has no cycle guard; generated helper graph acyclicity is not
/// verified.
#[allow(clippy::type_complexity)]
pub fn instantiate_merged_generic_calls_with_tensor_edge_policy(
    program: &mut MirProgram,
    templates: &[MirFunction],
    generic_params: &[(DefId, Vec<MirGenericParam>)],
    types: &mut TypeTable,
    interner: &Interner,
    struct_metadata: Option<&PackageStructMetadata<'_>>,
    device_function_metadata: &mut MirDeviceFunctionMetadataMap,
    imported_devices: &ImportedDeviceIndex,
    consumer_roles: &HashMap<DefId, radix_mir::MirDeviceRole>,
    consumer_launch_entries: &std::collections::HashSet<DefId>,
    tensor_edge_policy_metadata: &MirTensorEdgePolicyMetadata,
    require_tensor_edge_resolution: bool,
) -> Result<(Vec<MirMonomorphization>, Vec<ImportedDeviceRegistration>), Vec<MirError>> {
    instantiate_merged_generic_calls_with_existing_monomorphizations(
        program,
        templates,
        generic_params,
        types,
        interner,
        struct_metadata,
        device_function_metadata,
        imported_devices,
        consumer_roles,
        consumer_launch_entries,
        tensor_edge_policy_metadata,
        require_tensor_edge_resolution,
        &[],
    )
}

/// Variant of [`instantiate_merged_generic_calls_with_tensor_edge_policy`] that seeds known
/// concrete monomorphization records before signature-based key recovery.
///
/// Functions with uncarried `size` parameters cannot always reconstruct their full
/// [`MirMonomorphizationKey`] from parameter and return types alone. Supplying existing records
/// from earlier unit or incremental package passes keeps their shape bindings intact for nested
/// generic calls and deferred tensor-policy resolution.
///
/// # Errors
///
/// Inherits all error conditions from [`instantiate_merged_generic_calls_with_tensor_edge_policy`].
///
/// # Panics
///
/// Inherits all panic conditions from [`instantiate_merged_generic_calls_with_tensor_edge_policy`].
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn instantiate_merged_generic_calls_with_existing_monomorphizations(
    program: &mut MirProgram,
    templates: &[MirFunction],
    generic_params: &[(DefId, Vec<MirGenericParam>)],
    types: &mut TypeTable,
    interner: &Interner,
    struct_metadata: Option<&PackageStructMetadata<'_>>,
    device_function_metadata: &mut MirDeviceFunctionMetadataMap,
    imported_devices: &ImportedDeviceIndex,
    consumer_roles: &HashMap<DefId, radix_mir::MirDeviceRole>,
    consumer_launch_entries: &std::collections::HashSet<DefId>,
    tensor_edge_policy_metadata: &MirTensorEdgePolicyMetadata,
    require_tensor_edge_resolution: bool,
    existing_monomorphizations: &[MirMonomorphization],
) -> Result<(Vec<MirMonomorphization>, Vec<ImportedDeviceRegistration>), Vec<MirError>> {
    let mut closure_environments = Vec::new();
    instantiate_merged_generic_calls_with_closure_environments(
        program,
        templates,
        generic_params,
        types,
        interner,
        struct_metadata,
        device_function_metadata,
        imported_devices,
        consumer_roles,
        consumer_launch_entries,
        tensor_edge_policy_metadata,
        require_tensor_edge_resolution,
        existing_monomorphizations,
        &mut closure_environments,
    )
}

/// Variant of [`instantiate_merged_generic_calls_with_existing_monomorphizations`] that also
/// specializes and appends [`MirClosureEnvironment`] descriptors for closures inside
/// instantiated generic templates.
///
/// # Errors
///
/// Inherits all error conditions from [`instantiate_merged_generic_calls_with_tensor_edge_policy`].
///
/// # Panics
///
/// Inherits all panic conditions from [`instantiate_merged_generic_calls_with_tensor_edge_policy`].
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn instantiate_merged_generic_calls_with_closure_environments(
    program: &mut MirProgram,
    templates: &[MirFunction],
    generic_params: &[(DefId, Vec<MirGenericParam>)],
    types: &mut TypeTable,
    interner: &Interner,
    struct_metadata: Option<&PackageStructMetadata<'_>>,
    device_function_metadata: &mut MirDeviceFunctionMetadataMap,
    imported_devices: &ImportedDeviceIndex,
    consumer_roles: &HashMap<DefId, radix_mir::MirDeviceRole>,
    consumer_launch_entries: &std::collections::HashSet<DefId>,
    tensor_edge_policy_metadata: &MirTensorEdgePolicyMetadata,
    require_tensor_edge_resolution: bool,
    existing_monomorphizations: &[MirMonomorphization],
    closure_environments: &mut Vec<MirClosureEnvironment>,
) -> Result<(Vec<MirMonomorphization>, Vec<ImportedDeviceRegistration>), Vec<MirError>> {
    if templates.is_empty() {
        materialize_package_class_fields(types, struct_metadata)?;
        return Ok((Vec::new(), Vec::new()));
    }
    // Checked literal supplies may not otherwise occur in the merged index arena.
    if let Some(metadata) = struct_metadata {
        for rows in metadata.assoc_size_supplies.values().flatten() {
            for row in rows {
                if let radix_semantic_core::file_interface::InterfaceAssocSizeSupply::Literal(
                    value,
                ) = row.supply
                {
                    types.intern_index(IndexExpr::Literal(value));
                }
            }
        }
    }
    // Templates are not program functions, but they keep ids in the same id
    // space and their device rows are keyed by those ids. A minted instance
    // must not reuse one: it would inherit that template's row (a private
    // helper's visibility on a public kernel) and drop out of the device image.
    let exhausted = || {
        vec![MirError::validation(
            Span::new(0, 0),
            "package MIR function id space is exhausted",
        )]
    };
    let mut next_id =
        MirProgram::allocate_function_id(&program.functions).map_err(|_| exhausted())?;
    for id in templates
        .iter()
        .map(|template| template.id)
        .chain(device_function_metadata.keys().copied())
        .chain(
            device_function_metadata
                .values()
                .filter_map(|row| row.prelaunch),
        )
        .chain(
            closure_environments
                .iter()
                .map(|env| MirFunctionId(env.id.0)),
        )
    {
        if id.0 >= next_id.0 {
            next_id = MirFunctionId(id.0.checked_add(1).ok_or_else(exhausted)?);
        }
    }
    let prelaunch_ids: FxHashSet<MirFunctionId> = device_function_metadata
        .values()
        .filter_map(|row| row.prelaunch)
        .collect();
    let prelaunch_templates: FxHashMap<MirFunctionId, MirFunction> = program
        .functions
        .iter()
        .chain(templates.iter())
        .filter(|function| function.source.is_none() && prelaunch_ids.contains(&function.id))
        .map(|function| (function.id, function.clone()))
        .collect();
    let template_prelaunch_by_source: FxHashMap<DefId, MirFunctionId> = templates
        .iter()
        .filter_map(|template| {
            let source = template.source?;
            let prelaunch = device_function_metadata.get(&template.id)?.prelaunch?;
            Some((source, prelaunch))
        })
        .collect();
    // Include source-less callers of eligible helpers, including multi-hop forwarding chains.
    let helpers: Vec<&MirFunction> = program
        .functions
        .iter()
        .chain(templates.iter())
        .filter(|function| function.source.is_none())
        .collect();
    let mut eligible: FxHashSet<MirFunctionId> = tensor_edge_policy_metadata
        .generic_tensor_policy_helpers
        .iter()
        .map(|site| site.helper)
        .collect();
    eligible.extend(
        helpers
            .iter()
            .filter(|function| super::monomorphize::function_contains_param(&*types, function))
            .map(|function| function.id),
    );
    eligible.extend(
        closure_environments
            .iter()
            .filter(|env| closure_env_contains_param(&*types, env))
            .map(|env| env.function),
    );
    propagate_synthetic_helper_eligibility_with_envs(&helpers, closure_environments, &mut eligible);
    let closure_envs = PackageClosureEnvs::from_program(&helpers, closure_environments);
    let synthetic_templates: FxHashMap<MirFunctionId, MirFunction> = helpers
        .into_iter()
        .filter(|function| eligible.contains(&function.id))
        .map(|function| (function.id, function.clone()))
        .collect();
    let mut state = PackageInstantiate {
        types,
        type_index: ExistingTypeIndex::default(),
        interner,
        struct_metadata,
        templates: templates
            .iter()
            .filter_map(|template| template.source.map(|source| (source, template.clone())))
            .collect(),
        synthetic_templates,
        closure_envs,
        prelaunch_templates,
        template_prelaunch_by_source,
        instantiated_prelaunches: FxHashMap::default(),
        generic_params: generic_params.iter().cloned().collect(),
        tensor_limes_templates: tensor_edge_policy_metadata
            .generic_limes
            .iter()
            .copied()
            .map(|site| ((site.source, site.destination), site))
            .collect(),
        sort_direction_templates: tensor_edge_policy_metadata.generic_sorts.clone(),
        tensor_policy_templates: tensor_edge_policy_metadata.generic_tensor_policies.clone(),
        tensor_policy_helper_templates: tensor_edge_policy_metadata
            .generic_tensor_policy_helpers
            .clone(),
        tensor_edge_policy_providers: tensor_edge_policy_metadata.providers.clone(),
        function_ids_by_source: program
            .functions
            .iter()
            .filter_map(|function| function.source.map(|source| (source, function.id)))
            .collect(),
        require_tensor_edge_resolution,
        instance_index: FxHashMap::default(),
        new_instance_count: 0,
        monomorphizations: Vec::new(),
        next_id,
        errors: Vec::new(),
        created: Vec::new(),
        imported_devices: imported_devices.clone(),
        device_registrations: Vec::new(),
        registered_device_keys: FxHashSet::default(),
    };
    // Key recovery must precede policy resolution and call rewriting: existing callees should be
    // reused, and nested calls need the calling instance's shape key for symbolic forwarding.
    state.seed_existing_monomorphizations(&program.functions, existing_monomorphizations);
    state.index_existing_instances(&program.functions);
    if !state.errors.is_empty() {
        return Err(state.errors);
    }
    state.resolve_existing_tensor_limes(&mut program.functions);
    if !state.errors.is_empty() {
        return Err(state.errors);
    }
    state.rewrite_program(program);
    if !state.errors.is_empty() {
        return Err(state.errors);
    }
    // Drive final checks from created IDs, not just instance records: source-less helpers can
    // contain shape constants too, but have no monomorphization key.
    let created_ids: FxHashSet<MirFunctionId> =
        state.created.iter().map(|function| function.id).collect();
    program.functions.extend(std::mem::take(&mut state.created));
    closure_environments.extend(std::mem::take(&mut state.closure_envs.created));
    state.finalize_new_instances(program, &created_ids);
    super::empty_channel::canonicalize_specialized_errors(state.types, &mut program.functions);
    if !state.errors.is_empty() {
        return Err(state.errors);
    }
    // A generic device template's source row must follow every concrete
    // instance id. Without this copy, the fail-closed constructor would omit
    // an imported public kernel even though its route carried public
    // visibility. Synthetic closure rows remain keyed by their own lowered
    // function ids and are not inferred here. Every program function that
    // instantiates a template and still lacks a row receives it, not only
    // this pass's new instances: an instance created while a sibling unit
    // appends (the library's own rows not yet merged) is completed by the
    // later pass that sees the template's row.
    let template_metadata: FxHashMap<DefId, _> = templates
        .iter()
        .filter_map(|template| {
            let source = template.source?;
            let metadata = device_function_metadata.get(&template.id).copied()?;
            Some((source, metadata))
        })
        .collect();
    let pending_metadata_sources: Vec<(
        MirFunctionId,
        DefId,
        Span,
        radix_mir::device::MirDeviceFunctionMetadata,
    )> = program
        .functions
        .iter()
        .filter(|function| !device_function_metadata.contains_key(&function.id))
        .filter_map(|function| {
            let source = function.source?;
            let metadata = *template_metadata.get(&source)?;
            Some((function.id, source, function.span, metadata))
        })
        .collect();
    let mut extra_prelaunches = Vec::new();
    let mut created_metadata = Vec::new();
    for (function_id, source, span, mut metadata) in pending_metadata_sources {
        metadata.identity.parent = function_id;
        if metadata.prelaunch.is_some() {
            if let Some(prelaunch_id) = state.instantiated_prelaunches.get(&function_id).copied() {
                metadata.prelaunch = Some(prelaunch_id);
            } else if let Some(mono) = state
                .monomorphizations
                .iter()
                .chain(existing_monomorphizations.iter())
                .find(|mono| mono.function == function_id)
                .cloned()
                && let Some(prelaunch) =
                    state.instantiate_prelaunch_for_key(source, function_id, &mono.key, span)
            {
                metadata.prelaunch = Some(prelaunch.id);
                extra_prelaunches.push(prelaunch);
            } else {
                metadata.prelaunch = None;
            }
        }
        created_metadata.push((function_id, metadata));
    }
    if !state.errors.is_empty() {
        return Err(state.errors);
    }
    program.functions.extend(extra_prelaunches);
    device_function_metadata.extend(created_metadata);

    // Compose only after shapes finalize: inlining must see the concrete signatures and bodies.
    // Imported and consumer-local roles share one map so a local caller of an imported instance
    // participates in the same pass, even when there are no imported routes. Contradictory facts
    // are errors, not an invitation to choose one authority. An empty role union needs no work.
    let mut device_roles = consumer_roles
        .iter()
        .map(|(def, role)| (*def, *role))
        .collect::<FxHashMap<DefId, radix_mir::MirDeviceRole>>();
    for (source, route) in imported_devices.iter() {
        let role = mir_role(route.contract.role);
        if let Some(consumer) = device_roles.insert(*source, role)
            && consumer != role
        {
            return Err(vec![MirError {
                message: format!(
                    "consumer-local device role for def#{} conflicts with the imported route ({consumer:?} vs {role:?})",
                    source.0
                ),
                issue: CONSUMER_DEVICE_ROLE_CONFLICT.to_owned(),
                span: Span::default(),
                definition_span: None,
            }]);
        }
    }
    if !device_roles.is_empty() {
        let mut launch_entries = consumer_launch_entries
            .iter()
            .copied()
            .collect::<FxHashSet<DefId>>();
        launch_entries.extend(
            imported_devices
                .iter()
                .filter(|(_, route)| {
                    route.contract.visibility == InterfaceDeviceVisibility::Public
                        && mir_role(route.contract.role) == radix_mir::MirDeviceRole::Kernel
                })
                .map(|(source, _)| *source),
        );
        let composition_errors = crate::fragment_composition::compose_with_metadata_and_types(
            &mut program.functions,
            &state.monomorphizations,
            &device_roles,
            device_function_metadata,
            crate::fragment_composition::active_budget(),
            Some(interner),
            &launch_entries,
            &*state.types,
        );
        if !composition_errors.is_empty() {
            return Err(composition_errors
                .into_iter()
                .map(|error| MirError {
                    message: error.message(),
                    issue: error.issue.to_owned(),
                    span: error.span,
                    definition_span: error.definition_span,
                })
                .collect());
        }
    }
    materialize_package_class_fields(state.types, struct_metadata)?;
    Ok((state.monomorphizations, state.device_registrations))
}

fn materialize_package_class_fields(
    types: &mut TypeTable,
    metadata: Option<&PackageStructMetadata<'_>>,
) -> Result<(), Vec<MirError>> {
    if let Some(metadata) = metadata {
        let params = metadata
            .struct_type_params
            .iter()
            .map(|(k, v)| (*k, v.clone()))
            .collect();
        let fields = metadata
            .struct_fields
            .iter()
            .map(|(k, v)| (*k, v.iter().map(|(name, ty)| (*name, *ty)).collect()))
            .collect();
        radix_mir::class_param::materialize_applied_class_fields(types, &params, &fields).map_err(
            |error| {
                vec![MirError {
                    message: error.message(),
                    issue: error.issue().to_owned(),
                    span: Span::default(),
                    definition_span: None,
                }]
            },
        )?;
    }
    Ok(())
}

/// Map the interface's sole device role onto MIR.
fn mir_role(_role: InterfaceDeviceRole) -> radix_mir::MirDeviceRole {
    radix_mir::MirDeviceRole::Kernel
}

/// Closure environment lookup and staged output for [`PackageInstantiate`].
#[derive(Default)]
pub struct PackageClosureEnvs {
    templates_by_fn: FxHashMap<MirFunctionId, MirClosureEnvironment>,
    owners_by_id: FxHashMap<MirClosureEnvironmentId, MirFunctionId>,
    closure_bodies_by_fn: FxHashMap<MirFunctionId, MirFunction>,
    created: Vec<MirClosureEnvironment>,
}

impl PackageClosureEnvs {
    fn from_program(helpers: &[&MirFunction], envs: &[MirClosureEnvironment]) -> Self {
        let templates_by_fn: FxHashMap<MirFunctionId, MirClosureEnvironment> =
            envs.iter().map(|env| (env.function, env.clone())).collect();
        let owners_by_id: FxHashMap<MirClosureEnvironmentId, MirFunctionId> =
            envs.iter().map(|env| (env.id, env.function)).collect();
        let closure_bodies_by_fn: FxHashMap<MirFunctionId, MirFunction> = helpers
            .iter()
            .filter(|function| templates_by_fn.contains_key(&function.id))
            .map(|function| (function.id, (*function).clone()))
            .collect();
        Self {
            templates_by_fn,
            owners_by_id,
            closure_bodies_by_fn,
            created: Vec::new(),
        }
    }
}

/// Mutable workspace for one package specialization pass, not a validated-program carrier.
///
/// The entry points above initialize coherent merged arenas and indexes, then index existing
/// instances, rewrite calls through a worklist, append clones, and finalize before composition.
/// Direct users of the public fields must preserve those same namespace and index relationships;
/// in particular, type/index handles are arena-local and newly minted function IDs must not alias
/// retained templates or metadata. Public helpers append diagnostics and can leave partial edits.
pub struct PackageInstantiate<'a> {
    /// Merged semantic type/index arena; finalization and field substitution may intern new
    /// entries.
    pub types: &'a mut TypeTable,
    /// Candidate lookup shared by every substitution in this pass, so a lookup costs a hash probe
    /// rather than a scan of the whole arena. It follows `types` as the arena grows and may start
    /// as `ExistingTypeIndex::default()`; it must not be paired with a different table.
    pub type_index: ExistingTypeIndex,
    /// Interner owning every symbol in the templates, generic declarations, and metadata.
    pub interner: &'a Interner,
    /// Field-typing facts in the merged namespace; `None` disables field-projection witnesses.
    pub struct_metadata: Option<&'a PackageStructMetadata<'a>>,
    /// Retained source-backed generic bodies keyed by their merged source, not by function ID.
    pub templates: FxHashMap<DefId, MirFunction>,
    /// Source-less, parameter-bearing helper bodies keyed by original lowered function ID.
    /// Concrete parents clone these on demand rather than call a still-generic helper.
    pub synthetic_templates: FxHashMap<MirFunctionId, MirFunction>,
    /// Closure environment templates and newly specialized descriptors.
    pub closure_envs: PackageClosureEnvs,
    /// Prelaunch check templates keyed by their template function ID.
    pub prelaunch_templates: FxHashMap<MirFunctionId, MirFunction>,
    /// Source template `DefId` to its prelaunch template function ID.
    pub template_prelaunch_by_source: FxHashMap<DefId, MirFunctionId>,
    /// Specialized instance ID to its instantiated prelaunch check function ID.
    pub instantiated_prelaunches: FxHashMap<MirFunctionId, MirFunctionId>,
    /// Mixed type/shape declarations in source order for each merged generic source.
    pub generic_params: FxHashMap<DefId, Vec<MirGenericParam>>,
    /// Deferred limes sites keyed by template source and the template-local destination temp ID.
    pub tensor_limes_templates: FxHashMap<(DefId, radix_mir::MirTempId), MirTensorLimesTemplate>,
    /// Deferred list sort direction sites for generic templates.
    pub sort_direction_templates: Vec<MirSortDirectionTemplate>,
    /// Deferred tensor rope/softmax policy sites for generic templates.
    pub tensor_policy_templates: Vec<MirTensorPolicyTemplate>,
    /// Deferred tensor rope/softmax policy sites for source-less synthetic helpers.
    pub tensor_policy_helper_templates: Vec<MirTensorPolicyHelperTemplate>,
    /// Checked portable policy providers; an empty list supplies no candidates for limes
    /// resolution.
    pub tensor_edge_policy_providers: Vec<MirTensorEdgePolicyProvider>,
    /// Source-to-function lookup captured from the input program for custom policy callbacks.
    /// The last input function wins for a repeated source; new clones do not update this snapshot.
    /// This is not an instance index: a generic source can have several concrete functions.
    pub function_ids_by_source: FxHashMap<DefId, MirFunctionId>,
    /// Whether missing policy providers/callbacks are errors rather than deferrable new instances.
    /// Ambiguity and malformed sites remain errors regardless of this flag.
    pub require_tensor_edge_resolution: bool,
    /// Reusable instance IDs indexed by source plus ordered type and canonical shape arguments.
    /// Only instances whose bindings can be recovered enter this index.
    pub instance_index: FxHashMap<MirMonomorphizationKey, MirFunctionId>,
    /// Generic keys published by this pass, excluding seeded instances and helpers.
    pub new_instance_count: usize,
    /// Records for indexed existing and newly created generic instances, excluding synthetic
    /// helpers. Their functions can later be pruned by composition; this vector is not a liveness
    /// table.
    pub monomorphizations: Vec<MirMonomorphization>,
    /// Next candidate function ID, initially above program, template, and metadata keys.
    /// Direct callers must reserve sufficient `u32` headroom for all clones, including helpers;
    /// subsequent increments are unchecked even when the initial reservation succeeded.
    pub next_id: MirFunctionId,
    /// Accumulated lowering diagnostics; an empty vector is not proof of whole-program validity.
    pub errors: Vec<MirError>,
    /// Pending generic instances and specialized synthetic helpers, appended after call rewriting.
    /// Keeping these separate preserves the input program's function index during the worklist.
    pub created: Vec<MirFunction>,
    /// Imported routes keyed by merged template source, used for admission and registration.
    pub imported_devices: ImportedDeviceIndex,
    /// Imported instances selected for calls during this pass, with unchanged provider contracts.
    pub device_registrations: Vec<ImportedDeviceRegistration>,
    /// Keys already registered in `device_registrations`; both collections start empty together.
    /// Reusing a key suppresses later registrations even if the supplied function ID differs.
    pub registered_device_keys: FxHashSet<MirMonomorphizationKey>,
}

/// Function-local types plus assignment-value types seen while scanning call sites.
///
/// Each pending call owns a snapshot so later rewriting cannot change its witness environment.
/// Locals here come from `function.locals`, so parameter slots used as places must also be declared
/// there. Value entries accumulate in block-vector order rather than tracking CFG dominance; this
/// is a lightweight lookup, not a replacement for the validator's block-local value-order checks.
#[derive(Clone)]
struct FunctionTypeScope {
    locals: FxHashMap<radix_mir::MirLocalId, MirType>,
    temps: FxHashMap<radix_mir::MirTempId, MirType>,
    values: FxHashMap<radix_mir::MirValueId, MirType>,
}

impl FunctionTypeScope {
    /// Seed storage types from local/temp declarations; assignment values are added during
    /// scanning.
    fn from_function(function: &MirFunction) -> Self {
        Self {
            locals: function
                .locals
                .iter()
                .map(|local| (local.id, local.ty))
                .collect(),
            temps: function
                .temps
                .iter()
                .map(|temp| (temp.id, temp.ty))
                .collect(),
            values: FxHashMap::default(),
        }
    }
}

/// Owned call-site snapshot used after borrowing the caller has ended.
///
/// The block/statement positions are vector offsets, not MIR IDs. Bodies must not be reordered
/// between collection and rewrite; only the callee is patched. Destinations supply return/error
/// witnesses when the argument list alone cannot bind every generic parameter.
struct PendingCall {
    function: MirFunctionId,
    block_index: usize,
    /// `Some` identifies a statement call; `None` selects the block's `TryCall` terminator.
    statement_index: Option<usize>,
    destination: Option<MirPlace>,
    error_place: Option<MirPlace>,
    source: DefId,
    type_args: Vec<MirType>,
    args: Vec<MirOperand>,
    span: Span,
    scope: FunctionTypeScope,
    caller_params: Vec<MirParam>,
    caller_locals: Vec<MirLocal>,
}

/// Size-witness lookup result separates success from ownership of a failure diagnostic.
/// This prevents a failed explicit argument from reporting both lookup and kind-mismatch errors.
enum ExplicitShapeWitness {
    /// Existing index-arena witness, possibly forwarded from the calling instance.
    Found(radix_semantic_core::IndexId),
    /// Lookup already recorded the specific error; the caller must not add another one.
    MissingReported,
    /// No size marker was recognized; the caller supplies the kind-mismatch diagnostic.
    MissingUnreported,
}

impl PackageInstantiate<'_> {
    /// Seed known concrete instances before signature-based recovery so instances with uncarried
    /// `size` parameters keep their bindings across incremental package passes.
    fn seed_existing_monomorphizations(
        &mut self,
        functions: &[MirFunction],
        existing: &[MirMonomorphization],
    ) {
        if existing.is_empty() {
            return;
        }
        let functions_by_id: FxHashMap<MirFunctionId, &MirFunction> = functions
            .iter()
            .map(|function| (function.id, function))
            .collect();
        let mut seen_functions: FxHashSet<MirFunctionId> = self
            .monomorphizations
            .iter()
            .map(|mono| mono.function)
            .collect();
        for mono in existing {
            let Some(&function) = functions_by_id.get(&mono.function) else {
                continue;
            };
            if function.source != Some(mono.key.source) {
                continue;
            }
            if super::monomorphize::function_contains_param(self.types, function) {
                continue;
            }
            if !seen_functions.insert(mono.function) {
                continue;
            }
            let mut key = mono.key.clone();
            for shape in &mut key.shape_args {
                *shape = canonical_index(self.types, *shape);
            }
            self.instance_index
                .entry(key.clone())
                .or_insert(mono.function);
            self.monomorphizations.push(MirMonomorphization {
                key,
                function: mono.function,
            });
        }
    }

    /// Reconstruct reusable keys from non-generic source-backed functions with retained templates.
    /// Functions without recoverable keys are skipped, leaving final validity to the caller.
    fn index_existing_instances(&mut self, functions: &[MirFunction]) {
        let seeded: FxHashSet<MirFunctionId> = self
            .monomorphizations
            .iter()
            .map(|mono| mono.function)
            .collect();
        for function in functions {
            if seeded.contains(&function.id) {
                continue;
            }
            let Some(source) = function.source else {
                continue;
            };
            if !self.templates.contains_key(&source) {
                continue;
            }
            if super::monomorphize::function_contains_param(self.types, function) {
                continue;
            }
            let Some(key) = self.key_from_instance(function) else {
                continue;
            };
            self.instance_index
                .entry(key.clone())
                .or_insert(function.id);
            self.monomorphizations.push(MirMonomorphization {
                key,
                function: function.id,
            });
        }
    }

    /// Resolve deferred policies in already-concrete instances before collecting calls.
    /// Unlike a pending new clone, an unresolved existing body cannot simply be omitted, so even
    /// a provider deferral without a specific diagnostic becomes a validation error here.
    fn resolve_existing_tensor_limes(&mut self, functions: &mut [MirFunction]) {
        for function in functions {
            let Some(source) = function.source else {
                continue;
            };
            if !self
                .tensor_limes_templates
                .keys()
                .any(|(template, _)| *template == source)
                || super::monomorphize::function_contains_param(self.types, function)
            {
                continue;
            }
            let Some(key) = self
                .monomorphizations
                .iter()
                .find(|mono| mono.function == function.id)
                .map(|mono| mono.key.clone())
                .or_else(|| self.key_from_instance(function))
            else {
                continue;
            };
            let span = function.span;
            if !self.resolve_tensor_limes_for_instance(&key, function, span) {
                if self.errors.is_empty() {
                    self.errors.push(MirError::validation(
                        span,
                        "concrete MIR function contains a deferred tensor edge resolution policy before package linking completed",
                    ));
                }
                return;
            }
        }
    }

    /// Infer a reusable key from paired template/instance parameters, then the return-type witness.
    /// Parameter binding failures return `None`; the return binder's boolean result is ignored, so
    /// recovery is not a signature compatibility check. Arity and alternate-exit types are not
    /// checked. `None` also means missing template/declaration/bindings, without adding a
    /// diagnostic. Shape parameters must resolve without a parent instance and are structurally
    /// canonicalized.
    fn key_from_instance(&mut self, function: &MirFunction) -> Option<MirMonomorphizationKey> {
        let source = function.source?;
        let template = self.templates.get(&source)?.clone();
        let params = self.generic_params.get(&source)?.clone();
        let mut type_bindings = MirGenericBindings::default();
        let mut shape_bindings = MirShapeBindings::default();
        let mut policy_bindings = MirPolicyBindings::default();
        for (expected, actual) in template.params.iter().zip(function.params.iter()) {
            if !bind_generic_type_witness_with_policies(
                self.types,
                expected.ty,
                actual.ty,
                &mut type_bindings,
                &mut shape_bindings,
                &mut policy_bindings,
            ) {
                return None;
            }
        }
        // Return types can supply bindings absent from the paired parameters. The result of this
        // supplementary bind is ignored; the lookups below test completeness, not compatibility.
        // Revalidation must still establish that the recovered instance has a valid signature.
        bind_generic_type_witness_with_policies(
            self.types,
            template.return_ty,
            function.return_ty,
            &mut type_bindings,
            &mut shape_bindings,
            &mut policy_bindings,
        );
        let mut type_args = Vec::new();
        let mut shape_args = Vec::new();
        let mut policy_args = Vec::new();
        for param in &params {
            match param.kind {
                radix_syntax::GenericParamKind::Size => {
                    let bound = shape_bindings.get(&param.name).copied()?;
                    let concrete = super::monomorphize::resolve_parent_shape_binding(
                        self.types,
                        bound,
                        &MirShapeBindings::default(),
                    )?;
                    shape_args.push(canonical_index(self.types, concrete));
                }
                radix_syntax::GenericParamKind::Type => {
                    let bound = type_bindings.get(&param.name).copied()?;
                    type_args.push(bound);
                }
                radix_syntax::GenericParamKind::Policy => {
                    if let Some(&bound) = policy_bindings.get(&param.name) {
                        policy_args.push(bound);
                    }
                }
            }
        }
        Some(MirMonomorphizationKey {
            source,
            type_args,
            shape_args,
            policy_args,
        })
    }

    /// Visit each input or newly created function once if its signature/storage is parameter-free.
    /// New bodies stay outside `program.functions` until rewriting finishes, keeping its index
    /// valid. Keys are registered before new bodies reach the worklist, allowing recursive generic
    /// calls to reuse an instance rather than clone it again. Pending calls must keep their vector
    /// positions.
    fn rewrite_program(&mut self, program: &mut MirProgram) {
        // One index per scope: `program.functions` is frozen for the whole
        // loop; newly created instances ride `self.created` until the caller
        // appends them after this pass.
        let function_index = program.function_index();
        let mut worklist: Vec<MirFunctionId> = program
            .functions
            .iter()
            .map(|function| function.id)
            .collect();
        let mut seen = FxHashSet::default();
        while let Some(function_id) = worklist.pop() {
            if !seen.insert(function_id) {
                continue;
            }
            if !self.errors.is_empty() {
                return;
            }
            let calls = {
                let Some(function) = program
                    .indexed_function(&function_index, function_id)
                    .cloned()
                    .or_else(|| {
                        self.created
                            .iter()
                            .find(|function| function.id == function_id)
                            .cloned()
                    })
                else {
                    continue;
                };
                if super::monomorphize::function_contains_param(self.types, &function) {
                    continue;
                }
                self.collect_calls(&function)
            };
            for call in calls {
                if let Some((target, carriers)) = self.instantiate_call(&call) {
                    self.apply_rewrite(program, &function_index, &call, target, carriers);
                    if self.created.iter().any(|function| function.id == target) {
                        worklist.push(target);
                    }
                }
            }
        }
    }

    /// Snapshot ordinary and failable definition calls only when their source has a kept template.
    /// Assignment-value types are recorded before calls are captured; unrelated callees are
    /// ignored.
    fn collect_calls(&self, function: &MirFunction) -> Vec<PendingCall> {
        let mut calls = Vec::new();
        let mut scope = FunctionTypeScope::from_function(function);
        for (block_index, block) in function.blocks.iter().enumerate() {
            for (statement_index, statement) in block.statements.iter().enumerate() {
                if let MirStatementKind::Assign { value, .. } = &statement.kind {
                    scope.values.insert(value.id, value.ty);
                }
                if let MirStatementKind::Call {
                    destination,
                    callee: MirCallee::Definition { source, type_args },
                    args,
                } = &statement.kind
                    && self.templates.contains_key(source)
                {
                    calls.push(PendingCall {
                        function: function.id,
                        block_index,
                        statement_index: Some(statement_index),
                        destination: destination.clone(),
                        error_place: None,
                        source: *source,
                        type_args: type_args.clone(),
                        args: args.clone(),
                        span: statement.span,
                        scope: scope.clone(),
                        caller_params: function.params.clone(),
                        caller_locals: function.locals.clone(),
                    });
                }
            }
            if let MirTerminatorKind::TryCall {
                destination,
                callee: MirCallee::Definition { source, type_args },
                args,
                error_place,
                ..
            } = &block.terminator.kind
                && self.templates.contains_key(source)
            {
                calls.push(PendingCall {
                    function: function.id,
                    block_index,
                    statement_index: None,
                    destination: destination.clone(),
                    error_place: Some(error_place.clone()),
                    source: *source,
                    type_args: type_args.clone(),
                    args: args.clone(),
                    span: block.terminator.span,
                    scope: scope.clone(),
                    caller_params: function.params.clone(),
                    caller_locals: function.locals.clone(),
                });
            }
        }
        calls
    }

    /// Combine explicit arguments, concrete return/argument witnesses, and an error-place witness.
    /// Still-generic actual types cannot improve the binding and are ignored. `None` prevents the
    /// rewrite; it can mean missing declaration metadata, a diagnostic, or tensor-policy deferral.
    fn instantiate_call(&mut self, call: &PendingCall) -> Option<(MirFunctionId, Vec<MirOperand>)> {
        let template = self.templates.get(&call.source)?.clone();
        let params = self.generic_params.get(&call.source)?.clone();
        let parent_shapes = self.instance_shape_bindings(call.function);
        let parent_policies = self.instance_policy_bindings(call.function);
        let mut type_bindings = MirGenericBindings::default();
        let mut shape_bindings = MirShapeBindings::default();
        let mut policy_bindings = MirPolicyBindings::default();
        if !self.bind_explicit_type_args(
            &params,
            &call.type_args,
            &mut type_bindings,
            &mut shape_bindings,
            &mut policy_bindings,
            &parent_shapes,
            &parent_policies,
            &call.caller_params,
            &call.caller_locals,
            call.span,
        ) {
            return None;
        }
        // Some namespace-import calls lack concrete argument types while their ascribed destination
        // already supplies a tensor shape. Bind that concrete return witness first;
        // parameter-bearing argument types below cannot improve it and must not replace it with the
        // export's shape.
        if let Some(destination) = &call.destination
            && let Some(actual) = self.place_ty(destination, &call.scope, call.span)
            && !type_contains_param(self.types, actual.semantic_id())
            && !bind_generic_type_witness_with_policies(
                self.types,
                template.return_ty,
                actual,
                &mut type_bindings,
                &mut shape_bindings,
                &mut policy_bindings,
            )
        {
            self.errors
                .push(MirError::validation(call.span, "destination type mismatch"));
            return None;
        }
        for (index, arg) in call.args.iter().enumerate() {
            let Some(expected) = template.params.get(index) else {
                continue;
            };
            let Some(actual) = self.operand_ty(arg, &call.scope, call.span) else {
                continue;
            };
            if type_contains_param(self.types, actual.semantic_id()) {
                continue;
            }
            if !bind_generic_type_witness_with_policies(
                self.types,
                expected.ty,
                actual,
                &mut type_bindings,
                &mut shape_bindings,
                &mut policy_bindings,
            ) {
                let expected_ty = self.format_ty(expected.ty);
                let actual_ty = self.format_ty(actual);
                self.errors.push(MirError {
                    message: format!(
                        "invalid MIR: call argument type mismatch (arg {index}: expected {expected_ty}, got {actual_ty})"
                    ),
                    issue: "invalid_mir_call_argument_type_mismatch".to_owned(),
                    span: call.span,
                    definition_span: None,
                });
                return None;
            }
        }
        // The catch place is the only witness for an alternate-exit type
        // parameter that no argument or destination mentions (`⇥ E`).
        if let (Some(error_ty), Some(error_place)) = (template.error_ty, &call.error_place)
            && type_contains_param(self.types, error_ty.semantic_id())
            && let Some(actual) = self.place_ty(error_place, &call.scope, call.span)
            && !type_contains_param(self.types, actual.semantic_id())
            && !bind_generic_type_witness_with_policies(
                self.types,
                error_ty,
                actual,
                &mut type_bindings,
                &mut shape_bindings,
                &mut policy_bindings,
            )
        {
            self.errors.push(MirError::validation(
                call.span,
                "error destination type mismatch",
            ));
            return None;
        }
        let mut key = self.key_from_bindings_with_policies(
            call.source,
            &params,
            &type_bindings,
            &shape_bindings,
            &policy_bindings,
            &parent_shapes,
            call.span,
        )?;
        // Projected runtime witnesses retain their origin in the specialization key.
        for (position, (param, argument)) in params
            .iter()
            .filter(|param| param.kind == radix_syntax::GenericParamKind::Size)
            .zip(
                call.type_args
                    .iter()
                    .filter(|arg| self.explicit_arg_is_size(**arg)),
            )
            .enumerate()
        {
            if matches!(self.explicit_size_of(*argument), Some(radix_types::ExplicitSize::Name(name)) if radix_types::parse_assoc_size(name).is_some())
                && let Some(&bound) = shape_bindings.get(&param.name)
                && super::index_contains_runtime_extent(
                    self.types,
                    bound,
                    &mut FxHashSet::default(),
                )
            {
                key.shape_args[position] = canonical_index(self.types, bound);
            }
        }
        let mut carriers =
            self.shape_carrier_operands(call, &params, &template, &shape_bindings)?;
        let Some(plan) = self.projection_carrier_plan(&template, &key) else {
            self.errors.push(MirError::validation(
                call.span,
                "runtime associated size projection carrier layout failed",
            ));
            return None;
        };
        for (witness, _) in &plan.appended_carriers {
            carriers.push(self.projection_carrier_operand(call, *witness)?);
        }
        let target = self.ensure_instance(&template, &key, &type_bindings, call.span)?;
        Some((target, carriers))
    }

    /// Partition explicit arguments by the size and policy markers, preserving order within each
    /// parameter kind. An omitted kind is inferred later; a supplied kind must cover every
    /// parameter of that kind. Returns `false` after recording an arity, unresolved-witness, or
    /// kind-mismatch diagnostic.
    #[allow(clippy::too_many_arguments)]
    fn bind_explicit_type_args(
        &mut self,
        params: &[MirGenericParam],
        explicit: &[MirType],
        type_bindings: &mut MirGenericBindings,
        shape_bindings: &mut MirShapeBindings,
        policy_bindings: &mut MirPolicyBindings,
        parent_shapes: &MirShapeBindings,
        parent_policies: &MirPolicyBindings,
        caller_params: &[MirParam],
        caller_locals: &[MirLocal],
        span: Span,
    ) -> bool {
        if explicit.is_empty() {
            return true;
        }
        let type_params: Vec<_> = params
            .iter()
            .filter(|param| param.kind == radix_syntax::GenericParamKind::Type)
            .collect();
        let shape_params: Vec<_> = params
            .iter()
            .filter(|param| param.kind == radix_syntax::GenericParamKind::Size)
            .collect();
        let policy_params: Vec<_> = params
            .iter()
            .filter(|param| param.kind == radix_syntax::GenericParamKind::Policy)
            .collect();
        // Size and policy markers must not consume slots in the type-argument list.
        let mut type_args = Vec::new();
        let mut size_args = Vec::new();
        let mut policy_args = Vec::new();
        for &concrete in explicit {
            if self.explicit_arg_is_policy(concrete) {
                policy_args.push(concrete);
            } else if self.explicit_arg_is_size(concrete) {
                size_args.push(concrete);
            } else {
                type_args.push(concrete);
            }
        }
        for (param, concrete) in policy_params.iter().zip(policy_args.iter().copied()) {
            if let Some(word_sym) = self.explicit_policy_symbol(concrete, parent_policies) {
                policy_bindings.insert(param.name, word_sym);
            }
        }
        if !size_args.is_empty() {
            if size_args.len() != shape_params.len() {
                self.errors.push(MirError::validation(
                    span,
                    format!(
                        "generic call supplied {} size arguments for {} parameters",
                        size_args.len(),
                        shape_params.len()
                    ),
                ));
                return false;
            }
            for (param, concrete) in shape_params.iter().zip(size_args.iter().copied()) {
                let index = match self.explicit_shape_witness(
                    concrete,
                    parent_shapes,
                    param,
                    caller_params,
                    caller_locals,
                    span,
                ) {
                    ExplicitShapeWitness::Found(index) => index,
                    ExplicitShapeWitness::MissingReported => return false,
                    ExplicitShapeWitness::MissingUnreported => {
                        self.errors.push(MirError::validation(
                            span,
                            "generic call type argument does not match parameter kind",
                        ));
                        return false;
                    }
                };
                shape_bindings.insert(param.name, canonical_index(self.types, index));
            }
        }
        if type_args.is_empty() {
            return true;
        }
        if type_args.len() != type_params.len() {
            self.errors.push(MirError::validation(
                span,
                format!(
                    "generic call supplied {} type arguments for {} parameters",
                    type_args.len(),
                    type_params.len()
                ),
            ));
            return false;
        }
        for (param, concrete) in type_params.iter().zip(type_args.iter().copied()) {
            // A written inference hole (`id<_>(42)`) is an explicit omission, not a witness:
            // it occupies its slot for the arity check above, and the argument and destination
            // witnesses below solve it. Binding the unsolved hole here would conflict with
            // every later concrete witness for the same parameter.
            if matches!(
                self.types.get(concrete.semantic_id()),
                Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. }
            ) {
                continue;
            }
            type_bindings.insert(param.name, concrete);
        }
        true
    }

    /// Whether an explicit call argument is a `size` argument: the marker
    /// reaches MIR in the spelling of the lowered `Type::Param`
    /// (`radix_types::parse_explicit_size`).
    fn explicit_arg_is_size(&self, concrete: MirType) -> bool {
        self.explicit_size_of(concrete).is_some()
    }

    fn explicit_arg_is_policy(&self, concrete: MirType) -> bool {
        let Type::Param(sym) = self.types.get(concrete.semantic_id()) else {
            return false;
        };
        radix_types::parse_explicit_policy(self.interner.resolve(*sym)).is_some()
    }

    fn explicit_policy_symbol(
        &self,
        concrete: MirType,
        parent_policies: &MirPolicyBindings,
    ) -> Option<Symbol> {
        let Type::Param(sym) = self.types.get(concrete.semantic_id()) else {
            return None;
        };
        let marker = self.interner.resolve(*sym);
        let word = radix_types::parse_explicit_policy(marker)?;
        if marker.starts_with(radix_types::RESOLVED_POLICY_MARKER) {
            return self.interner.lookup(word);
        }
        if let Some(operand) = self.interner.lookup(word)
            && let Some(&bound) = parent_policies.get(&operand)
        {
            return Some(bound);
        }
        self.interner.lookup(word)
    }

    /// Decode a size marker carried as a lowered `Type::Param`; ordinary types yield `None`.
    fn explicit_size_of(&self, concrete: MirType) -> Option<radix_types::ExplicitSize<'_>> {
        let Type::Param(sym) = self.types.get(concrete.semantic_id()) else {
            return None;
        };
        radix_types::parse_explicit_size(self.interner.resolve(*sym))
    }

    /// Resolve an explicit size marker through existing literal/shape indices or parent bindings.
    /// No new literal index is interned here. The parent instance's binding is authoritative for
    /// symbolic forwarding; an absent marker leaves reporting to the caller, while a missing
    /// literal witness or parent binding records its own diagnostic.
    fn explicit_shape_witness(
        &mut self,
        concrete: MirType,
        parent_shapes: &MirShapeBindings,
        param: &MirGenericParam,
        caller_params: &[MirParam],
        caller_locals: &[MirLocal],
        span: Span,
    ) -> ExplicitShapeWitness {
        let unresolved = |this: &mut Self| {
            this.errors.push(MirError::validation(
                span,
                "generic call signature has unresolved type parameter",
            ));
            ExplicitShapeWitness::MissingReported
        };
        let Some(size) = self.explicit_size_of(concrete) else {
            return ExplicitShapeWitness::MissingUnreported;
        };
        let name = match size {
            radix_types::ExplicitSize::Natural(value) => {
                return match find_literal_index(self.types, value) {
                    Some(index) => ExplicitShapeWitness::Found(index),
                    None => unresolved(self),
                };
            }
            radix_types::ExplicitSize::Shape(dims) => {
                return match super::monomorphize::find_literal_shape_index(self.types, &dims) {
                    Some(index) => ExplicitShapeWitness::Found(index),
                    None => unresolved(self),
                };
            }
            radix_types::ExplicitSize::Name(name) => name.to_owned(),
        };
        // An encoded projection (`M.N`) is not an ordinary scalar name: only a parent
        // binding forwarded for that exact symbol is a witness. The caller's params and
        // locals never carry it, so absent evidence takes the projection refusal path.
        let is_projection = radix_types::parse_assoc_size(&name).is_some();
        if is_projection {
            if let Some(index) = self
                .interner
                .lookup(&name)
                .and_then(|symbol| parent_shapes.get(&symbol))
                .copied()
            {
                return ExplicitShapeWitness::Found(index);
            }
            self.errors.push(MirError::validation(
                span,
                "associated size projection has no checked witness",
            ));
            return ExplicitShapeWitness::MissingReported;
        }
        if let Some(symbol) = self.interner.lookup(&name) {
            if let Some(index) = parent_shapes.get(&symbol).copied() {
                return ExplicitShapeWitness::Found(index);
            }
            let caller_has_value = caller_params
                .iter()
                .any(|candidate| candidate.name == Some(symbol))
                || caller_locals
                    .iter()
                    .any(|candidate| candidate.name == Some(symbol));
            if caller_has_value && let Some(witness) = param.runtime_witness {
                return ExplicitShapeWitness::Found(witness);
            }
        }
        self.errors.push(MirError::validation(
            span,
            if param.runtime_witness.is_none() {
                "runtime generic shape has no stable formal carrier witness"
            } else {
                "generic call type argument does not match parameter kind"
            },
        ));
        ExplicitShapeWitness::MissingReported
    }

    /// Resolve the runtime values for hidden scalar shape formals. An explicit size argument
    /// supplies its own operand; an inferred whole-shape binding contributes the total element
    /// count its scalar formal stands for. Authored scalar parameters already travel in the
    /// source-level argument list and tensor-axis witnesses need no extra operand.
    fn shape_carrier_operands(
        &mut self,
        call: &PendingCall,
        params: &[MirGenericParam],
        template: &MirFunction,
        shape_bindings: &MirShapeBindings,
    ) -> Option<Vec<MirOperand>> {
        let size_args = call
            .type_args
            .iter()
            .copied()
            .filter(|argument| self.explicit_arg_is_size(*argument))
            .collect::<Vec<_>>();
        let shape_params = params
            .iter()
            .filter(|param| param.kind == radix_syntax::GenericParamKind::Size)
            .collect::<Vec<_>>();
        let mut carriers = Vec::new();
        for (index, param) in shape_params.into_iter().enumerate() {
            let Some(witness) = param.runtime_witness else {
                continue;
            };
            let IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter }) =
                self.types.get_index(witness)
            else {
                continue;
            };
            let parameter = *parameter;
            let position = usize::try_from(parameter).ok()?;
            let is_hidden_formal = template
                .params
                .get(position)
                .is_some_and(|formal| formal.name == Some(param.name));
            if !is_hidden_formal {
                continue;
            }
            let carrier = if let Some(argument) = size_args.get(index) {
                match self.explicit_size_of(*argument)? {
                    radix_types::ExplicitSize::Natural(value) => MirOperand::Constant(
                        radix_mir::MirConstant::Int(i64::try_from(value).ok()?),
                    ),
                    radix_types::ExplicitSize::Shape(dimensions) => {
                        MirOperand::Constant(radix_mir::MirConstant::Int(
                            i64::try_from(
                                dimensions
                                    .iter()
                                    .try_fold(1u64, |product, dim| product.checked_mul(*dim))?,
                            )
                            .ok()?,
                        ))
                    }
                    radix_types::ExplicitSize::Name(name) => {
                        let bound = shape_bindings.get(&param.name).copied()?;
                        // A forwarded name can already be concrete in the parent instance,
                        // so the caller need not have a runtime slot for that name.
                        if let Some(value) =
                            super::monomorphize::literal_size_product(self.types, bound)
                        {
                            MirOperand::Constant(radix_mir::MirConstant::Int(
                                i64::try_from(value).ok()?,
                            ))
                        } else if radix_types::parse_assoc_size(name).is_some() {
                            // The projection's carrier is its resolved witness, never a
                            // caller slot spelled like the projection.
                            self.projection_carrier_operand(call, bound)?
                        } else {
                            let symbol = self.interner.lookup(name)?;
                            let local = call
                                .caller_params
                                .iter()
                                .find(|candidate| candidate.name == Some(symbol))
                                .map(|candidate| candidate.local)
                                .or_else(|| {
                                    call.caller_locals
                                        .iter()
                                        .find(|candidate| candidate.name == Some(symbol))
                                        .map(|candidate| candidate.id)
                                })?;
                            MirOperand::Place(MirPlace::local(local))
                        }
                    }
                }
            } else {
                let Some(bound) = shape_bindings.get(&param.name).copied() else {
                    continue;
                };
                let Some(value) = super::monomorphize::literal_size_product(self.types, bound)
                else {
                    continue;
                };
                MirOperand::Constant(radix_mir::MirConstant::Int(i64::try_from(value).ok()?))
            };
            carriers.push((parameter, carrier));
        }
        carriers.sort_by_key(|(parameter, _)| *parameter);
        Some(carriers.into_iter().map(|(_, carrier)| carrier).collect())
    }

    /// Build an instance key from bindings in the merged type/index arena and interner.
    ///
    /// `params` must be the ordered declarations for `source`. Type and shape arguments are emitted
    /// into separate vectors, each in its declaration order; an empty declaration list gives empty
    /// argument vectors. Shape bindings resolve through `parent_shapes` and are canonicalized so
    /// structurally equal arena indices reuse one key.
    ///
    /// Runtime shapes naming caller-formal parameter axes retain that identity, as do runtime
    /// extents bound for a size the callee witnesses through a field axis of its own parameter
    /// (an aggregate-carried size): no formal-axis wildcard bridges those to a caller's runtime
    /// origin, so the instance keeps the caller's index to match its argument. Other runtime
    /// extents use the declaration's stable `runtime_witness`, rather than specializing by a
    /// local runtime value. This helper checks binding availability, not full type concreteness
    /// or MIR validity. It does not mutate arena contents or create an instance; type arguments
    /// retain the
    /// supplied `MirType` identity, while shape canonicalization is structural rather than
    /// algebraic. Traversed index graphs and parent binding chains must be acyclic.
    ///
    /// # Errors
    /// Returns `None` and appends a diagnostic at `span` if a required binding cannot resolve or a
    /// runtime shape lacks a formal witness. Indexed imports use the
    /// `imported_device_bindings_unresolved` issue; other sources use the `invalid_mir_*` issue
    /// derived from the message.
    ///
    /// # Panics
    /// Invalid index handles can panic in the type table's lookups.
    pub fn key_from_bindings(
        &mut self,
        source: DefId,
        params: &[MirGenericParam],
        type_bindings: &MirGenericBindings,
        shape_bindings: &MirShapeBindings,
        parent_shapes: &MirShapeBindings,
        span: Span,
    ) -> Option<MirMonomorphizationKey> {
        let empty_policies = MirPolicyBindings::default();
        self.key_from_bindings_with_policies(
            source,
            params,
            type_bindings,
            shape_bindings,
            &empty_policies,
            parent_shapes,
            span,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn key_from_bindings_with_policies(
        &mut self,
        source: DefId,
        params: &[MirGenericParam],
        type_bindings: &MirGenericBindings,
        shape_bindings: &MirShapeBindings,
        policy_bindings: &MirPolicyBindings,
        parent_shapes: &MirShapeBindings,
        span: Span,
    ) -> Option<MirMonomorphizationKey> {
        // Imported routes need a stable failure identity for admission errors, independent of
        // the diagnostic's prose. Local unresolved bindings carry the invalid-MIR identity the
        // unit monomorphizer gives the same failure, so neither reaches a package diagnostic
        // without a named issue.
        let imported = self.imported_devices.get(source).is_some();
        let binding_error = |message: &str| {
            if imported {
                MirError {
                    message: message.to_owned(),
                    issue: IMPORTED_DEVICE_BINDINGS_UNRESOLVED.to_owned(),
                    span,
                    definition_span: None,
                }
            } else {
                MirError::validation(span, message)
            }
        };
        let unresolved = |state: &mut Self| {
            state.errors.push(binding_error(
                "generic call signature has unresolved type parameter",
            ));
        };
        let mut type_args = Vec::new();
        let mut shape_args = Vec::new();
        let mut policy_args = Vec::new();
        for param in params {
            match param.kind {
                radix_syntax::GenericParamKind::Size => {
                    let Some(bound) = shape_bindings.get(&param.name).copied() else {
                        unresolved(self);
                        return None;
                    };
                    let contains_runtime = super::index_contains_runtime_extent(
                        self.types,
                        bound,
                        &mut FxHashSet::default(),
                    );
                    let concrete = if contains_runtime {
                        if runtime_extents_are_caller_formal_axes(
                            self.types,
                            bound,
                            &mut FxHashSet::default(),
                        ) {
                            // Forwarded shapes already name the calling instance's formal axes.
                            // Preserve them, as the unit monomorphizer does: replacing them with
                            // the callee's formal witness would give callers with different
                            // parameter slots instance signatures that mismatch their arguments.
                            Some(bound)
                        } else if param.runtime_witness.is_some_and(|witness| {
                            super::monomorphize::formal_witness_is_field_axis(self.types, witness)
                        }) {
                            // The size rides inside an aggregate argument (a size-generic class
                            // field's tensor axis), so no formal-axis wildcard bridges the caller's
                            // runtime origin to the callee's witness. Key by the caller's own
                            // index, matching the unit monomorphizer: the instance parameter then
                            // carries the same applied size as the argument it receives.
                            Some(bound)
                        } else {
                            param.runtime_witness
                        }
                    } else {
                        super::monomorphize::resolve_parent_shape_binding(
                            self.types,
                            bound,
                            parent_shapes,
                        )
                    };
                    let Some(concrete) = concrete else {
                        if contains_runtime {
                            self.errors.push(binding_error(
                                "runtime generic shape has no stable formal carrier witness",
                            ));
                            return None;
                        }
                        unresolved(self);
                        return None;
                    };
                    shape_args.push(canonical_index(self.types, concrete));
                }
                radix_syntax::GenericParamKind::Type => {
                    let Some(bound) = type_bindings.get(&param.name).copied() else {
                        unresolved(self);
                        return None;
                    };
                    type_args.push(bound);
                }
                radix_syntax::GenericParamKind::Policy => {
                    if let Some(&bound) = policy_bindings.get(&param.name) {
                        // Explicit forwarding already crossed the lexical boundary once.
                        policy_args.push(bound);
                    }
                }
            }
        }
        Some(MirMonomorphizationKey {
            source,
            type_args,
            shape_args,
            policy_args,
        })
    }

    fn instance_policy_bindings(&self, function: MirFunctionId) -> MirPolicyBindings {
        let Some(monomorphization) = self
            .monomorphizations
            .iter()
            .find(|monomorphization| monomorphization.function == function)
        else {
            return MirPolicyBindings::default();
        };
        self.policy_bindings_from_key(&monomorphization.key)
    }

    fn policy_bindings_from_key(&self, key: &MirMonomorphizationKey) -> MirPolicyBindings {
        let mut policy_bindings = MirPolicyBindings::default();
        let Some(params) = self.generic_params.get(&key.source) else {
            return policy_bindings;
        };
        let mut policy_args = key.policy_args.iter();
        for param in params {
            if param.kind == radix_syntax::GenericParamKind::Policy
                && let Some(&policy) = policy_args.next()
            {
                policy_bindings.insert(param.name, policy);
            }
        }
        policy_bindings
    }

    /// Recover the caller's shape environment from its recorded key and ordered declarations.
    /// A non-instance or a source without declarations has an empty forwarding environment.
    fn instance_shape_bindings(&self, function: MirFunctionId) -> MirShapeBindings {
        let Some(monomorphization) = self
            .monomorphizations
            .iter()
            .find(|monomorphization| monomorphization.function == function)
        else {
            return MirShapeBindings::default();
        };
        let Some(params) = self.generic_params.get(&monomorphization.key.source) else {
            return MirShapeBindings::default();
        };
        let mut bindings: MirShapeBindings = params
            .iter()
            .filter(|param| param.kind == radix_syntax::GenericParamKind::Size)
            .zip(monomorphization.key.shape_args.iter().copied())
            .map(|(param, shape)| (param.name, shape))
            .collect();
        if let Some(template) = self.templates.get(&monomorphization.key.source) {
            bindings.extend(self.checked_projection_bindings(template, &monomorphization.key));
        }
        bindings
    }

    /// Resolve only projections backed by checked nominal supply rows.
    fn checked_projection_bindings(
        &self,
        template: &MirFunction,
        key: &MirMonomorphizationKey,
    ) -> MirShapeBindings {
        let mut result = MirShapeBindings::default();
        let Some(metadata) = self.struct_metadata else {
            return result;
        };
        let Some(params) = self.generic_params.get(&key.source) else {
            return result;
        };
        let types_by_name: MirGenericBindings = params
            .iter()
            .filter(|p| p.kind == radix_syntax::GenericParamKind::Type)
            .zip(key.type_args.iter().copied())
            .map(|(p, ty)| (p.name, ty))
            .collect();
        for symbol in super::projection_carrier::collect_template_projection_symbols(
            template,
            self.types,
            self.interner,
        ) {
            let Some((base, member)) = radix_types::parse_assoc_size(self.interner.resolve(symbol))
            else {
                continue;
            };
            let Some(ty) = self
                .interner
                .lookup(base)
                .and_then(|name| types_by_name.get(&name))
            else {
                continue;
            };
            let (_, ty) = self.types.peel_access_marker(ty.semantic_id());
            let (owner, args) = match self.types.get(ty) {
                Type::Struct(owner) => (*owner, &[][..]),
                Type::Applied(base, args) => match self.types.get(*base) {
                    Type::Struct(owner) => (*owner, args.as_slice()),
                    _ => continue,
                },
                _ => continue,
            };
            let Some(row) = metadata
                .assoc_size_supplies
                .get(&owner)
                .and_then(|rows| rows.as_ref())
                .and_then(|rows| rows.iter().find(|row| row.name == member))
            else {
                continue;
            };
            let index = match &row.supply {
                radix_semantic_core::file_interface::InterfaceAssocSizeSupply::Literal(value) => {
                    find_literal_index(self.types, *value)
                }
                radix_semantic_core::file_interface::InterfaceAssocSizeSupply::ParamRef(name) => {
                    metadata
                        .struct_type_params
                        .get(&owner)
                        .and_then(|params| {
                            params
                                .iter()
                                .position(|symbol| self.interner.resolve(*symbol) == name)
                        })
                        .and_then(|position| args.get(position))
                        .and_then(|arg| match arg {
                            radix_types::AppliedArg::Size(index) => Some(*index),
                            _ => None,
                        })
                }
            };
            if let Some(index) = index {
                result.insert(symbol, index);
            }
        }
        result
    }

    /// Derive the same hidden projection formals at call rewriting and clone staging.
    fn projection_carrier_plan(
        &self,
        template: &MirFunction,
        key: &MirMonomorphizationKey,
    ) -> Option<super::projection_carrier::ProjectionCarrierPlan> {
        let bindings = self.checked_projection_bindings(template, key);
        let mut plan = super::projection_carrier::ProjectionCarrierPlan::default();
        if let Some(params) = self.generic_params.get(&key.source) {
            for (param, &shape) in params
                .iter()
                .filter(|p| p.kind == radix_syntax::GenericParamKind::Size)
                .zip(&key.shape_args)
            {
                if let Some(witness) = param.runtime_witness
                    && let IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter }) =
                        self.types.get_index(witness)
                    && (*parameter as usize) < template.params.len()
                {
                    plan.witness_params.push((shape, *parameter));
                }
            }
        }
        for symbol in super::projection_carrier::collect_template_projection_shape_sizes(
            template,
            self.types,
            self.interner,
        ) {
            let Some(&witness) = bindings.get(&symbol) else {
                continue;
            };
            if !super::index_contains_runtime_extent(self.types, witness, &mut FxHashSet::default())
            {
                continue;
            }
            let formal = if let Some(&(_, formal)) = plan
                .witness_params
                .iter()
                .find(|(candidate, _)| self.types.index_equals(*candidate, witness))
            {
                formal
            } else {
                let formal = u32::try_from(
                    template
                        .params
                        .len()
                        .checked_add(plan.appended_carriers.len())?,
                )
                .ok()?;
                plan.appended_carriers.push((witness, formal));
                plan.witness_params.push((witness, formal));
                formal
            };
            plan.symbol_params.push((symbol, formal));
        }
        Some(plan)
    }

    fn projection_carrier_operand(
        &mut self,
        call: &PendingCall,
        witness: IndexId,
    ) -> Option<MirOperand> {
        if let Some(mono) = self
            .monomorphizations
            .iter()
            .find(|mono| mono.function == call.function)
            && let Some(template) = self.templates.get(&mono.key.source)
            && let Some(plan) = self.projection_carrier_plan(template, &mono.key)
            && let Some(&(_, formal)) = plan
                .witness_params
                .iter()
                .find(|(candidate, _)| self.types.index_equals(*candidate, witness))
            && let Some(param) = call.caller_params.get(formal as usize)
        {
            return Some(MirOperand::Place(MirPlace::local(param.local)));
        }
        let local = match self.types.get_index(witness) {
            IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter }) => {
                call.caller_params.get(*parameter as usize).map(|p| p.local)
            }
            IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(binding)) => self
                .struct_metadata
                .and_then(|metadata| metadata.size_binding_names.get(binding))
                .copied()
                .flatten()
                .and_then(|name| {
                    call.caller_params
                        .iter()
                        .find(|p| p.name == Some(name))
                        .map(|p| p.local)
                        .or_else(|| {
                            call.caller_locals
                                .iter()
                                .find(|p| p.name == Some(name))
                                .map(|p| p.id)
                        })
                }),
            _ => None,
        };
        if let Some(local) = local {
            return Some(MirOperand::Place(MirPlace::local(local)));
        }
        self.errors.push(MirError::validation(
            call.span,
            "runtime associated size projection has no executable carrier",
        ));
        None
    }

    /// Pair declared shape parameters with key arguments, in shape-declaration order. Missing
    /// declarations return an empty map; missing arguments are left unbound for later checks.
    fn shape_bindings_from_key(&self, key: &MirMonomorphizationKey) -> MirShapeBindings {
        let mut shape_bindings = MirShapeBindings::default();
        let Some(params) = self.generic_params.get(&key.source) else {
            return shape_bindings;
        };
        let mut shape_args = key.shape_args.iter();
        for param in params {
            if param.kind == radix_syntax::GenericParamKind::Size
                && let Some(concrete) = shape_args.next().copied()
            {
                shape_bindings.insert(param.name, concrete);
            }
        }
        shape_bindings
    }

    /// Admit an imported body before reusing or cloning an instance, then register selected
    /// imports. New clones undergo type substitution, helper specialization, policy resolution, and
    /// shape finalization before entering the key index. `None` leaves the call's callee unchanged;
    /// policy deferral can do so without a diagnostic. Consumed IDs, interned types, and
    /// already-created helpers are not rolled back, even if the parent clone never enters the
    /// index.
    fn ensure_instance(
        &mut self,
        template: &MirFunction,
        key: &MirMonomorphizationKey,
        type_bindings: &MirGenericBindings,
        span: Span,
    ) -> Option<MirFunctionId> {
        // Check body availability even for a reusable instance: an indexed function ID must not
        // bypass the import contract. A role fact alone cannot authorize device composition.
        if let Some(route) = self.imported_devices.get(key.source)
            && !route.contract.is_composable()
        {
            self.errors.push(MirError {
                    message: format!(
                        "signature-only device import `{}` cannot be instantiated: no source body and no canonical body artifact",
                        route.display_key()
                    ),
                    issue: IMPORTED_DEVICE_BODY_MISSING.to_owned(),
                    span,
                    definition_span: None,
                });
            return None;
        }
        if let Some(existing) = self.instance_index.get(key).copied() {
            self.register_device_instance(key, existing);
            return Some(existing);
        }
        if self.new_instance_count >= MAX_MONOMORPHIZATIONS {
            self.errors.push(MirError::validation(
                span,
                format!("generic monomorphization limit exceeded ({MAX_MONOMORPHIZATIONS})"),
            ));
            return None;
        }
        let bindings = self.checked_projection_bindings(template, key);
        for symbol in super::projection_carrier::collect_template_projection_shape_sizes(
            template,
            self.types,
            self.interner,
        ) {
            if !bindings.contains_key(&symbol) {
                self.errors.push(MirError::validation(
                    span,
                    "associated size projection has no checked witness",
                ));
                return None;
            }
        }
        let id = self.next_id;
        self.next_id = MirFunctionId(self.next_id.0 + 1);
        let mut instance = template.clone();
        instance.id = id;
        let Some(plan) = self.projection_carrier_plan(template, key) else {
            self.errors.push(MirError::validation(
                span,
                "runtime associated size projection carrier layout failed",
            ));
            return None;
        };
        if !plan.appended_carriers.is_empty() {
            let Some(mut next_local) = instance
                .locals
                .iter()
                .map(|local| local.id.0)
                .max()
                .map_or(Some(0), |id| id.checked_add(1))
            else {
                self.errors.push(MirError::validation(
                    span,
                    "runtime associated size projection carrier layout failed",
                ));
                return None;
            };
            let carrier_ty = MirType::semantic(self.types.primitive(Primitive::Int));
            for (_, formal) in &plan.appended_carriers {
                if *formal as usize != instance.params.len() {
                    self.errors.push(MirError::validation(
                        span,
                        "runtime associated size projection carrier layout failed",
                    ));
                    return None;
                }
                let local = radix_mir::MirLocalId(next_local);
                let Some(following) = next_local.checked_add(1) else {
                    self.errors.push(MirError::validation(
                        span,
                        "runtime associated size projection carrier layout failed",
                    ));
                    return None;
                };
                next_local = following;
                instance.locals.push(MirLocal {
                    id: local,
                    name: None,
                    ty: carrier_ty,
                    mutable: false,
                    span: instance.span,
                });
                instance.params.push(MirParam {
                    local,
                    name: None,
                    ty: carrier_ty,
                    mode: radix_mir::MirParamMode::Owned,
                    span: instance.span,
                });
            }
        }
        super::projection_carrier::rewrite_projection_shape_check_operands(
            self.types,
            &mut instance,
            &plan.symbol_params,
        );
        let policy_bindings = self.policy_bindings_from_key(key);
        if !self.substitute_function_with_policies(
            &mut instance,
            type_bindings,
            &policy_bindings,
            span,
        ) {
            return None;
        }
        if !self.specialize_synthetic_callees(&mut instance, type_bindings, &policy_bindings, span)
        {
            return None;
        }
        if !self.resolve_tensor_limes_for_instance(key, &mut instance, span) {
            return None;
        }
        if !self.resolve_sort_directions_for_instance(key, &mut instance, span) {
            return None;
        }
        if !self.resolve_tensor_policies_for_instance(key, &mut instance, span) {
            return None;
        }
        let mut shape_bindings = self.shape_bindings_from_key(key);
        shape_bindings.extend(self.checked_projection_bindings(template, key));
        if !finalize_function(
            self.types,
            &mut instance,
            self.interner,
            FinalizeBindings {
                types: type_bindings,
                shapes: &shape_bindings,
                policies: &policy_bindings,
                index: &self.type_index,
            },
            &mut self.errors,
        ) {
            return None;
        }
        if super::monomorphize::function_contains_param(self.types, &instance) {
            self.errors.push(MirError::validation(
                instance.span,
                format!(
                    "function f{} contains unresolved generic type parameter",
                    instance.id.0
                ),
            ));
            return None;
        }
        // Publish the key before rewrite_program visits this body's definition calls. Recursive
        // generic calls can then select this instance without recursively cloning the same key.
        self.instance_index.insert(key.clone(), id);
        self.new_instance_count += 1;
        self.monomorphizations.push(MirMonomorphization {
            key: key.clone(),
            function: id,
        });
        self.created.push(instance);
        if let Some(prelaunch) = self.instantiate_prelaunch_with_bindings(
            key.source,
            id,
            key,
            type_bindings,
            &shape_bindings,
            span,
        ) {
            self.created.push(prelaunch);
        }
        self.register_device_instance(key, id);
        Some(id)
    }

    fn instantiate_prelaunch_for_key(
        &mut self,
        source: DefId,
        instance_id: MirFunctionId,
        key: &MirMonomorphizationKey,
        span: Span,
    ) -> Option<MirFunction> {
        let params = self.generic_params.get(&source)?;
        let mut type_bindings = MirGenericBindings::default();
        let mut type_args = key.type_args.iter();
        for param in params {
            if param.kind == radix_syntax::GenericParamKind::Type {
                type_bindings.insert(param.name, *type_args.next()?);
            }
        }
        let shape_bindings = self.shape_bindings_from_key(key);
        self.instantiate_prelaunch_with_bindings(
            source,
            instance_id,
            key,
            &type_bindings,
            &shape_bindings,
            span,
        )
    }

    fn instantiate_prelaunch_with_bindings(
        &mut self,
        source: DefId,
        instance_id: MirFunctionId,
        _key: &MirMonomorphizationKey,
        type_bindings: &MirGenericBindings,
        shape_bindings: &MirShapeBindings,
        span: Span,
    ) -> Option<MirFunction> {
        let prelaunch_tpl_id = self.template_prelaunch_by_source.get(&source).copied()?;
        let mut prelaunch = self.prelaunch_templates.get(&prelaunch_tpl_id)?.clone();
        let prelaunch_id = self.next_id;
        self.next_id = MirFunctionId(self.next_id.0 + 1);
        prelaunch.id = prelaunch_id;
        let policy_bindings = self.policy_bindings_from_key(_key);
        if !self.substitute_function(&mut prelaunch, type_bindings, span) {
            return None;
        }
        if !self.specialize_synthetic_callees(&mut prelaunch, type_bindings, &policy_bindings, span)
        {
            return None;
        }
        if !finalize_function(
            self.types,
            &mut prelaunch,
            self.interner,
            FinalizeBindings {
                types: type_bindings,
                shapes: shape_bindings,
                policies: &policy_bindings,
                index: &self.type_index,
            },
            &mut self.errors,
        ) {
            return None;
        }
        if super::monomorphize::function_contains_param(self.types, &prelaunch) {
            self.errors.push(MirError::validation(
                prelaunch.span,
                format!(
                    "function f{} contains unresolved generic type parameter",
                    prelaunch.id.0
                ),
            ));
            return None;
        }
        self.instantiated_prelaunches
            .insert(instance_id, prelaunch_id);
        Some(prelaunch)
    }

    /// Specialize direct calls to parameter-bearing synthetic helpers (`source == None`).
    /// Ordinary substitution leaves function-ID callees untouched, which could leave a concrete
    /// parent calling a helper whose conversion still names a type parameter. A per-instance map
    /// reuses clones and breaks cycles while recursively specializing their callees.
    /// Original generic helpers remain in the program.
    fn specialize_synthetic_callees(
        &mut self,
        function: &mut MirFunction,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        let mut specialized: FxHashMap<MirFunctionId, MirFunctionId> = FxHashMap::default();
        let mut specialized_envs: FxHashMap<MirClosureEnvironmentId, MirClosureEnvironmentId> =
            FxHashMap::default();
        let empty_remaps: FxHashMap<MirClosureEnvironmentId, MirClosureEnvironmentId> =
            FxHashMap::default();
        self.specialize_synthetic_callees_inner(
            function,
            bindings,
            policy_bindings,
            span,
            &empty_remaps,
            &mut specialized,
            &mut specialized_envs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn specialize_synthetic_callees_inner(
        &mut self,
        function: &mut MirFunction,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
        parent_env_remaps: &FxHashMap<MirClosureEnvironmentId, MirClosureEnvironmentId>,
        specialized: &mut FxHashMap<MirFunctionId, MirFunctionId>,
        specialized_envs: &mut FxHashMap<MirClosureEnvironmentId, MirClosureEnvironmentId>,
    ) -> bool {
        rewrite_synthetic_refs_in_function(function, |site| match site {
            SyntheticRef::Function(id) => {
                let Some(next) = self.specialize_synthetic_function_id(
                    *id,
                    bindings,
                    policy_bindings,
                    span,
                    parent_env_remaps,
                    specialized,
                    specialized_envs,
                ) else {
                    return false;
                };
                *id = next;
                true
            }
            SyntheticRef::Closure {
                function: id,
                environment_id,
            } => {
                let Some(next) = self.specialize_synthetic_function_id(
                    *id,
                    bindings,
                    policy_bindings,
                    span,
                    parent_env_remaps,
                    specialized,
                    specialized_envs,
                ) else {
                    return false;
                };
                *id = next;
                if let Some(&next_env) = specialized_envs.get(environment_id) {
                    *environment_id = next_env;
                }
                true
            }
            SyntheticRef::ClosureEnv(env_id) => {
                let Some(&owner) = self.closure_envs.owners_by_id.get(env_id) else {
                    return true;
                };
                if self
                    .specialize_synthetic_function_id(
                        owner,
                        bindings,
                        policy_bindings,
                        span,
                        parent_env_remaps,
                        specialized,
                        specialized_envs,
                    )
                    .is_none()
                {
                    return false;
                }
                if let Some(&next_env) = specialized_envs.get(env_id) {
                    *env_id = next_env;
                }
                true
            }
        })
    }

    #[cfg(test)]
    fn specialize_synthetic_callee(
        &mut self,
        callee: &mut MirCallee,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
        specialized: &mut FxHashMap<MirFunctionId, MirFunctionId>,
    ) -> bool {
        let MirCallee::Function(helper) = callee else {
            return true;
        };
        let mut specialized_envs = FxHashMap::default();
        let empty_remaps = FxHashMap::default();
        let Some(next) = self.specialize_synthetic_function_id(
            *helper,
            bindings,
            policy_bindings,
            span,
            &empty_remaps,
            specialized,
            &mut specialized_envs,
        ) else {
            return false;
        };
        *callee = MirCallee::Function(next);
        true
    }

    /// Redirect one synthetic helper or closure reference, cloning and finalizing the helper
    /// (and its [`MirClosureEnvironment`], if any) when not yet cached.
    #[allow(clippy::too_many_arguments)]
    fn specialize_synthetic_function_id(
        &mut self,
        helper: MirFunctionId,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
        parent_env_remaps: &FxHashMap<MirClosureEnvironmentId, MirClosureEnvironmentId>,
        specialized: &mut FxHashMap<MirFunctionId, MirFunctionId>,
        specialized_envs: &mut FxHashMap<MirClosureEnvironmentId, MirClosureEnvironmentId>,
    ) -> Option<MirFunctionId> {
        if let Some(&id) = specialized.get(&helper) {
            return Some(id);
        }
        let old_env = self.closure_envs.templates_by_fn.get(&helper).cloned();
        let env_references_parent = old_env.as_ref().is_some_and(|env| {
            env.captures
                .iter()
                .any(|capture| place_references_any_env(&capture.source_place, parent_env_remaps))
        });
        let candidate = match self.synthetic_templates.get(&helper) {
            Some(candidate) => candidate,
            None if env_references_parent => {
                match self.closure_envs.closure_bodies_by_fn.get(&helper) {
                    Some(candidate) => candidate,
                    None => return Some(helper),
                }
            }
            None => return Some(helper),
        };
        let mut clone = candidate.clone();
        let id = self.next_id;
        self.next_id = MirFunctionId(self.next_id.0 + 1);
        clone.id = id;
        specialized.insert(helper, id);
        let mut child_env_remaps = parent_env_remaps.clone();
        let shape_bindings = MirShapeBindings::default();
        if let Some(mut new_env) = old_env {
            let old_env_id = new_env.id;
            let new_env_id = MirClosureEnvironmentId(id.0);
            new_env.id = new_env_id;
            new_env.function = id;
            let Ok(val_ty) = instantiate_generic_type_with_policies(
                self.types,
                new_env.value_ty,
                bindings,
                &shape_bindings,
                policy_bindings,
                span,
                &self.type_index,
            ) else {
                self.errors.push(MirError::validation(
                    span,
                    "failed to specialize closure environment value type",
                ));
                return None;
            };
            new_env.value_ty = val_ty;
            for capture in &mut new_env.captures {
                let Ok(cap_ty) = instantiate_generic_type_with_policies(
                    self.types,
                    capture.ty,
                    bindings,
                    &shape_bindings,
                    policy_bindings,
                    span,
                    &self.type_index,
                ) else {
                    self.errors.push(MirError::validation(
                        span,
                        "failed to specialize closure environment capture type",
                    ));
                    return None;
                };
                capture.ty = cap_ty;
                rewrite_place_closure_envs(&mut capture.source_place, parent_env_remaps);
            }
            child_env_remaps.insert(old_env_id, new_env_id);
            specialized_envs.insert(old_env_id, new_env_id);
            self.closure_envs.created.push(new_env);
        }
        rewrite_function_closure_envs(&mut clone, &child_env_remaps);
        if !self.substitute_function_with_policies(&mut clone, bindings, policy_bindings, span) {
            return None;
        }
        if !self.specialize_synthetic_callees_inner(
            &mut clone,
            bindings,
            policy_bindings,
            span,
            &child_env_remaps,
            specialized,
            specialized_envs,
        ) {
            return None;
        }
        if !self.resolve_helper_tensor_policies(helper, policy_bindings, &mut clone, span) {
            return None;
        }
        if !finalize_function(
            self.types,
            &mut clone,
            self.interner,
            FinalizeBindings {
                types: bindings,
                shapes: &shape_bindings,
                policies: policy_bindings,
                index: &self.type_index,
            },
            &mut self.errors,
        ) {
            return None;
        }
        self.created.push(clone);
        Some(id)
    }

    /// Replace each recorded limes site's policy with one uniquely matching portable provider.
    /// Rank must survive substitution; custom callbacks must already have linked function IDs.
    /// `false` means diagnostic failure or, when allowed, a missing-provider/callback deferral.
    /// Earlier sites may already have been rewritten when a later site fails.
    fn resolve_tensor_limes_for_instance(
        &mut self,
        key: &MirMonomorphizationKey,
        function: &mut MirFunction,
        span: Span,
    ) -> bool {
        let sites = self
            .tensor_limes_templates
            .iter()
            .filter(|((source, _), _)| *source == key.source)
            .map(|(_, site)| *site)
            .collect::<Vec<_>>();
        for site in sites {
            let Some(actual_policy) = key.policy_args.get(site.policy_type_argument).copied()
            else {
                self.errors.push(MirError::validation(
                    span,
                    "generic tensor edge resolution policy argument is missing from its specialization key",
                ));
                return false;
            };
            let Some((element, rank)) = function
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .find_map(|statement| match &statement.kind {
                    MirStatementKind::RuntimeCall {
                        destination: Some(place),
                        call,
                    } if place.base == MirPlaceBase::Temp(site.destination)
                        && place.projections.is_empty()
                        && matches!(&call.intrinsic, MirIntrinsic::TensorEdgePolicy(_)) =>
                    {
                        tensor_type_element_and_rank(self.types, call.return_ty.semantic_id())
                    }
                    _ => None,
                })
            else {
                self.errors.push(MirError::validation(
                    span,
                    "generic tensor edge resolution template call is missing after specialization",
                ));
                return false;
            };
            if rank != site.rank {
                self.errors.push(MirError::validation(
                    span,
                    "generic tensor edge resolution tensor rank changed during specialization",
                ));
                return false;
            }
            let candidates = self
                .tensor_edge_policy_providers
                .iter()
                .filter(|provider| {
                    provider.rank == site.rank
                        && tensor_edge_provider_matches(
                            self.types,
                            self.interner,
                            actual_policy,
                            element,
                            provider,
                        )
                })
                .cloned()
                .collect::<Vec<_>>();
            let [provider] = candidates.as_slice() else {
                if !self.require_tensor_edge_resolution && candidates.is_empty() {
                    return false;
                }
                self.errors.push(MirError::validation(
                    span,
                    "generic tensor edge resolution specialization has no unique checked portable policy provider",
                ));
                return false;
            };
            let dispatch = match &provider.selector {
                MirTensorEdgePolicySelector::Builtin(policy) => MirEdgePolicy::Builtin(*policy),
                MirTensorEdgePolicySelector::Custom {
                    policy_def,
                    remap,
                    transform,
                } => {
                    let Some(remap) = self.function_ids_by_source.get(remap).copied() else {
                        if !self.require_tensor_edge_resolution {
                            return false;
                        }
                        self.errors.push(MirError::validation(
                            span,
                            "generic tensor edge resolution remap callback is not linked into the package",
                        ));
                        return false;
                    };
                    let transform = match transform {
                        Some(definition) => {
                            match self.function_ids_by_source.get(definition).copied() {
                                Some(function) => Some(function),
                                None if !self.require_tensor_edge_resolution => return false,
                                None => {
                                    self.errors.push(MirError::validation(
                                    span,
                                    "generic tensor edge resolution transform callback is not linked into the package",
                                ));
                                    return false;
                                }
                            }
                        }
                        None => None,
                    };
                    MirEdgePolicy::Custom {
                        policy_def: *policy_def,
                        remap,
                        transform,
                    }
                }
            };
            let Some(statement) = function
                .blocks
                .iter_mut()
                .flat_map(|block| &mut block.statements)
                .find(|statement| {
                    matches!(
                        &statement.kind,
                        MirStatementKind::RuntimeCall {
                            destination: Some(place),
                            call,
                        } if place.base == MirPlaceBase::Temp(site.destination)
                            && place.projections.is_empty()
                            && matches!(&call.intrinsic, MirIntrinsic::TensorEdgePolicy(_))
                    )
                })
            else {
                self.errors.push(MirError::validation(
                    span,
                    "generic tensor edge resolution template call changed during specialization",
                ));
                return false;
            };
            if let MirStatementKind::RuntimeCall { call, .. } = &mut statement.kind {
                call.intrinsic = MirIntrinsic::TensorEdgePolicy(dispatch);
            }
        }
        true
    }

    fn resolve_sort_directions_for_instance(
        &mut self,
        key: &MirMonomorphizationKey,
        function: &mut MirFunction,
        span: Span,
    ) -> bool {
        let sites: Vec<MirSortDirectionTemplate> = self
            .sort_direction_templates
            .iter()
            .filter(|site| site.source == key.source)
            .cloned()
            .collect();
        for site in sites {
            let Some(&policy_sym) = key.policy_args.get(site.policy_argument) else {
                self.errors.push(MirError::validation(
                    span,
                    "generic list sort direction policy argument is missing from its specialization key",
                ));
                return false;
            };
            let word = self.interner.resolve(policy_sym);
            let canonical_word =
                super::runtime::canonicalize_deferred_policy_word(word, &site.policy_map);
            let Some(descending) = super::runtime::sort_direction_descending(canonical_word) else {
                self.errors.push(MirError::not_yet(
                    span,
                    format!("unknown list sort direction policy `{word}`"),
                ));
                return false;
            };
            if let Err(error) = super::tensor_edge::apply_deferred_sort_direction(
                function,
                site.destination,
                descending,
                span,
            ) {
                self.errors.push(error);
                return false;
            }
        }
        true
    }

    fn resolve_tensor_policies_for_instance(
        &mut self,
        key: &MirMonomorphizationKey,
        function: &mut MirFunction,
        span: Span,
    ) -> bool {
        let sites: Vec<MirTensorPolicyTemplate> = self
            .tensor_policy_templates
            .iter()
            .filter(|site| site.source == key.source)
            .cloned()
            .collect();
        for site in sites {
            let Some(&policy_sym) = key.policy_args.get(site.policy_argument) else {
                self.errors.push(MirError::validation(
                    span,
                    "generic tensor policy argument is missing from its specialization key",
                ));
                return false;
            };
            let word = self.interner.resolve(policy_sym);
            let canonical_word =
                super::runtime::canonicalize_deferred_policy_word(word, &site.policy_map);
            if let Err(error) = super::tensor_edge::specialize_deferred_tensor_policy(
                function,
                site.destination,
                site.op,
                canonical_word,
                span,
            ) {
                self.errors.push(error);
                return false;
            }
        }
        true
    }

    /// Resolve deferred tensor policy sites recorded in a source-less synthetic helper using the
    /// enclosing instance's policy bindings. The helper keeps its own placeholder until this call;
    /// a missing binding or an unknown policy word fails closed.
    fn resolve_helper_tensor_policies(
        &mut self,
        helper: MirFunctionId,
        policy_bindings: &MirPolicyBindings,
        function: &mut MirFunction,
        span: Span,
    ) -> bool {
        let sites: Vec<MirTensorPolicyHelperTemplate> = self
            .tensor_policy_helper_templates
            .iter()
            .filter(|site| site.helper == helper)
            .cloned()
            .collect();
        for site in sites {
            let Some(&policy_sym) = policy_bindings.get(&site.policy_param) else {
                let parameter = self.interner.resolve(site.policy_param);
                let kind = match site.op {
                    MirTensorPolicyOp::RopeLayout => "rope layout",
                    MirTensorPolicyOp::SoftmaxMask => "softmax mask",
                    MirTensorPolicyOp::AttentionMask => "attention mask",
                    MirTensorPolicyOp::Scatter => "scatter",
                };
                self.errors.push(MirError::not_yet(
                    span,
                    format!("forwarded {kind} policy `{parameter}` is not specialized yet"),
                ));
                return false;
            };
            let word = self.interner.resolve(policy_sym);
            let canonical_word =
                super::runtime::canonicalize_deferred_policy_word(word, &site.policy_map);
            if let Err(error) = super::tensor_edge::specialize_deferred_tensor_policy(
                function,
                site.destination,
                site.op,
                canonical_word,
                span,
            ) {
                self.errors.push(error);
                return false;
            }
        }
        true
    }

    /// Record an admitted imported instance once per key; local templates require no registration.
    /// Existing instances selected by new calls follow the same path as newly created ones.
    fn register_device_instance(&mut self, key: &MirMonomorphizationKey, function: MirFunctionId) {
        let Some(route) = self.imported_devices.get(key.source).cloned() else {
            return;
        };
        if !self.registered_device_keys.insert(key.clone()) {
            return;
        }
        self.device_registrations.push(ImportedDeviceRegistration {
            key: key.clone(),
            function,
            route,
        });
    }

    /// Substitute available generic types in a function without performing shape finalization.
    ///
    /// `function` and symbol-keyed `bindings` must use this workspace's merged arenas. Updates
    /// signature/storage/value types, runtime return and conversion payload types, aggregate types,
    /// and definition-callee type arguments. Direct function-ID callees are not specialized here.
    /// Marked size arguments remain symbolic for the later call rewrite's parent-shape lookup.
    ///
    /// Byte-index metadata is ensured before substitution. A well-formed instantiation absent
    /// from the arena is left unchanged for shape-aware finalization to intern, so `true` does not
    /// establish that all generic parameters are gone. Neither validation nor constant folding
    /// occurs. Traversed structural types must be acyclic. Reconstructed types have semantic
    /// identity only; substitution does not preserve a prior layout handle or allocate new layouts.
    ///
    /// # Errors
    /// Returns `false` and appends the generic substitution diagnostic at `span` for a failure
    /// other than missing interned metadata. Prior changes to `function` are not rolled back.
    ///
    /// # Panics
    /// Invalid type or symbol handles can panic in the type table or interner lookups.
    pub fn substitute_function(
        &mut self,
        function: &mut MirFunction,
        bindings: &MirGenericBindings,
        span: Span,
    ) -> bool {
        self.substitute_function_with_policies(
            function,
            bindings,
            &MirPolicyBindings::default(),
            span,
        )
    }

    fn substitute_function_with_policies(
        &mut self,
        function: &mut MirFunction,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        super::bounded_byte_instantiation::ensure_byte_index_type(self.types);
        if let Err(error) = super::bounded_byte_instantiation::preserve_index_results(
            self.types, function, bindings,
        ) {
            self.errors.push(error);
            return false;
        }
        for param in &mut function.params {
            param.ty = match self.substitute_ty(param.ty, bindings, policy_bindings, span) {
                Some(ty) => ty,
                None => return false,
            };
        }
        for local in &mut function.locals {
            local.ty = match self.substitute_ty(local.ty, bindings, policy_bindings, span) {
                Some(ty) => ty,
                None => return false,
            };
        }
        for temp in &mut function.temps {
            temp.ty = match self.substitute_ty(temp.ty, bindings, policy_bindings, span) {
                Some(ty) => ty,
                None => return false,
            };
        }
        function.return_ty =
            match self.substitute_ty(function.return_ty, bindings, policy_bindings, span) {
                Some(ty) => ty,
                None => return false,
            };
        if let Some(error_ty) = function.error_ty {
            function.error_ty = match self.substitute_ty(error_ty, bindings, policy_bindings, span)
            {
                Some(ty) => Some(ty),
                None => return false,
            };
        }
        for block in &mut function.blocks {
            for statement in &mut block.statements {
                match &mut statement.kind {
                    MirStatementKind::Assign { value, .. } => {
                        value.ty =
                            match self.substitute_ty(value.ty, bindings, policy_bindings, span) {
                                Some(ty) => ty,
                                None => return false,
                            };
                    }
                    MirStatementKind::RuntimeCall { call, .. } => {
                        call.return_ty = match self.substitute_ty(
                            call.return_ty,
                            bindings,
                            policy_bindings,
                            span,
                        ) {
                            Some(ty) => ty,
                            None => return false,
                        };
                        // Conversions carry their own source/target payload
                        // types; leaving them pre-substitution fails the
                        // validator against the substituted operand (same
                        // rule as the unit monomorphizer).
                        if let radix_mir::MirIntrinsic::RoutedContraction(contract) =
                            &mut call.intrinsic
                        {
                            if !super::routed_contract_types(contract, |ty| {
                                self.substitute_ty(
                                    MirType::semantic(ty),
                                    bindings,
                                    policy_bindings,
                                    span,
                                )
                                .map(MirType::semantic_id)
                            }) {
                                return false;
                            }
                        }
                        if let radix_mir::MirIntrinsic::ScaledContraction(contract) =
                            &mut call.intrinsic
                        {
                            if !super::scaled_contract_types(contract, |ty| {
                                self.substitute_ty(
                                    MirType::semantic(ty),
                                    bindings,
                                    policy_bindings,
                                    span,
                                )
                                .map(MirType::semantic_id)
                            }) {
                                return false;
                            }
                        }
                        if let radix_mir::MirIntrinsic::Convert(conversion) = &mut call.intrinsic {
                            conversion.source_ty = match self.substitute_ty(
                                conversion.source_ty,
                                bindings,
                                policy_bindings,
                                span,
                            ) {
                                Some(ty) => ty,
                                None => return false,
                            };
                            conversion.target_ty = match self.substitute_ty(
                                conversion.target_ty,
                                bindings,
                                policy_bindings,
                                span,
                            ) {
                                Some(ty) => ty,
                                None => return false,
                            };
                        }
                    }
                    MirStatementKind::Construct { aggregate, .. } => {
                        aggregate.ty =
                            match self.substitute_ty(aggregate.ty, bindings, policy_bindings, span)
                            {
                                Some(ty) => ty,
                                None => return false,
                            };
                    }
                    MirStatementKind::Call { callee, .. } => {
                        if !self.substitute_callee(callee, bindings, policy_bindings, span) {
                            return false;
                        }
                    }
                }
            }
            if let MirTerminatorKind::TryCall { callee, .. } = &mut block.terminator.kind
                && !self.substitute_callee(callee, bindings, policy_bindings, span)
            {
                return false;
            }
        }
        true
    }

    /// Substitute only definition-callee type arguments; direct function IDs have no payload types.
    fn substitute_callee(
        &mut self,
        callee: &mut MirCallee,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> bool {
        let MirCallee::Definition { type_args, .. } = callee else {
            return true;
        };
        for type_arg in type_args {
            // The call rewrite resolves marked sizes/policies through the calling instance's maps.
            // Treating the marker as a type parameter here would reject valid symbolic forwarding.
            if self.explicit_arg_is_size(*type_arg) || self.explicit_arg_is_policy(*type_arg) {
                continue;
            }
            *type_arg = match self.substitute_ty(*type_arg, bindings, policy_bindings, span) {
                Some(ty) => ty,
                None => return false,
            };
        }
        true
    }

    /// Read-only type substitution; missing interned metadata defers to shape-aware finalization.
    /// Other generic errors append a diagnostic and return `None`.
    fn substitute_ty(
        &mut self,
        ty: MirType,
        bindings: &MirGenericBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> Option<MirType> {
        if !type_contains_param(self.types, ty.semantic_id()) {
            return Some(ty);
        }
        match radix_mir::instantiate_existing_generic_type_with_policies(
            self.types,
            ty,
            bindings,
            &MirShapeBindings::default(),
            policy_bindings,
            span,
            &self.type_index,
        ) {
            Ok(ty) => Some(ty),
            // The concrete instantiation is well formed but not interned yet:
            // its shape (magnitudo) argument binds from the call-site witness,
            // which this read-only pass does not carry. Leave the param-bearing
            // type in place so `finalize_function` interns it with the key's
            // shape bindings and re-substitutes this site (same deferral as the
            // unit monomorphizer's `substitute_ty`).
            Err(error) if error.is_missing_metadata() => Some(ty),
            Err(error) => {
                self.errors
                    .push(MirError::validation(error.span, error.message));
                None
            }
        }
    }

    /// Patch either an input function through the frozen index or a not-yet-appended clone.
    /// Rewriting only callees preserves the vector offsets saved in every pending call.
    fn apply_rewrite(
        &mut self,
        program: &mut MirProgram,
        function_index: &MirFunctionIndex,
        call: &PendingCall,
        target: MirFunctionId,
        carriers: Vec<MirOperand>,
    ) {
        if let Some(function) = program.indexed_function_mut(function_index, call.function) {
            rewrite_call_callee(function, call, target, carriers);
            return;
        }
        if let Some(function) = self
            .created
            .iter_mut()
            .find(|function| function.id == call.function)
        {
            rewrite_call_callee(function, call, target, carriers);
        }
    }

    /// Recover a witness type when this scan understands the operand; absence is not a guessed
    /// type. Missing temp/value entries silently yield `None`; place lookup can add a diagnostic.
    fn operand_ty(
        &mut self,
        operand: &MirOperand,
        scope: &FunctionTypeScope,
        span: Span,
    ) -> Option<MirType> {
        match operand {
            MirOperand::Place(place) => self.place_ty(place, scope, span),
            MirOperand::Temp(id) => scope.temps.get(id).copied(),
            MirOperand::Value(id) => scope.values.get(id).copied(),
            MirOperand::Constant(constant) => self.constant_ty(constant),
        }
    }

    /// Follow a storage declaration and supported projections to its witness type.
    /// An undefined base is diagnosed; unsupported or unresolvable projections return `None`.
    fn place_ty(
        &mut self,
        place: &MirPlace,
        scope: &FunctionTypeScope,
        span: Span,
    ) -> Option<MirType> {
        let mut ty = match place.base {
            MirPlaceBase::Local(id) => scope.locals.get(&id).copied(),
            MirPlaceBase::Temp(id) => scope.temps.get(&id).copied(),
        }
        .or_else(|| {
            self.errors.push(MirError::validation(
                span,
                "undefined place in generic call",
            ));
            None
        })?;
        for projection in &place.projections {
            ty = self.projection_ty(ty, projection, span)?;
        }
        Some(ty)
    }

    /// Field projections resolve through merged struct metadata (an applied
    /// nominal substitutes its size args into the field type). Index
    /// projections resolve through the shared MIR element-type helpers, and
    /// shared-cell projections preserve the base type. Other projection kinds
    /// carry no recoverable type in this pass; the caller skips witness binding
    /// from them.
    fn projection_ty(
        &mut self,
        base_ty: MirType,
        projection: &MirProjection,
        span: Span,
    ) -> Option<MirType> {
        match projection {
            MirProjection::Field(field) => self.field_projection_ty(base_ty, *field, span),
            MirProjection::Index(operand) | MirProjection::ProvenIndex(operand) => {
                if let Ok(Some((_, ty))) =
                    radix_mir::ty::tuple_index_projection(operand, base_ty, self.types)
                {
                    return Some(ty);
                }
                radix_mir::ty::index_projection_result_ty(base_ty, self.types).ok()
            }
            MirProjection::SharedCell => Some(base_ty),
            _ => None,
        }
    }

    /// Use declared struct fields, peeling aliases and substituting applied type/size arguments.
    /// Missing/non-struct metadata yields no witness; failed applied substitution adds an error.
    fn field_projection_ty(
        &mut self,
        base_ty: MirType,
        field: radix_lexer::Symbol,
        span: Span,
    ) -> Option<MirType> {
        let metadata = self.struct_metadata?;
        match self.types.get(base_ty.semantic_id()) {
            Type::Struct(def_id) => metadata
                .struct_fields
                .get(def_id)
                .and_then(|fields| fields.get(&field))
                .copied(),
            Type::Applied(base, args) => {
                let Type::Struct(def_id) = self.types.get(*base) else {
                    return None;
                };
                let field_ty = metadata
                    .struct_fields
                    .get(def_id)
                    .and_then(|fields| fields.get(&field))
                    .copied()?;
                let Some(params) = metadata.struct_type_params.get(def_id) else {
                    return Some(field_ty);
                };
                let mut type_bindings = MirGenericBindings::default();
                let mut shape_bindings = MirShapeBindings::default();
                let mut policy_bindings = MirPolicyBindings::default();
                for (param, arg) in params.iter().zip(args.iter()) {
                    match arg {
                        radix_types::AppliedArg::Type(witness) => {
                            type_bindings.insert(*param, MirType::semantic(*witness));
                        }
                        radix_types::AppliedArg::Size(index) => {
                            shape_bindings.insert(*param, *index);
                        }
                        radix_types::AppliedArg::Policy(
                            radix_types::GenericPolicyArg::Policy(sym)
                            | radix_types::GenericPolicyArg::Param(sym),
                        ) => {
                            policy_bindings.insert(*param, *sym);
                        }
                        radix_types::AppliedArg::Policy(radix_types::GenericPolicyArg::Infer(
                            _,
                        )) => {}
                    }
                }
                instantiate_generic_type_with_policies(
                    self.types,
                    field_ty,
                    &type_bindings,
                    &shape_bindings,
                    &policy_bindings,
                    span,
                    &self.type_index,
                )
                .map_err(|error| {
                    self.errors
                        .push(MirError::validation(error.span, error.message));
                })
                .ok()
            }
            Type::Alias(_, target) | Type::Ref(_, target) => {
                self.field_projection_ty(MirType::semantic(*target), field, span)
            }
            _ => None,
        }
    }

    /// Map literal operands to witness types without interning new numeric types.
    /// Unsigned/unbounded integers prefer their existing sized types, falling back to `numerus`;
    /// shape-size placeholders use the floating type, and function constants provide no witness.
    fn constant_ty(&self, constant: &radix_mir::MirConstant) -> Option<MirType> {
        use radix_mir::MirConstant;
        let primitive = match constant {
            MirConstant::Int(_) => Primitive::Int,
            // An unsigned constant is the sized `u64`, as the lowerer and the
            // single-unit monomorphizer type it; plain `numerus` is `i64`.
            MirConstant::UInt(_) => {
                return Some(MirType::semantic(
                    self.types
                        .find_sized_numeric(Primitive::Int, radix_semantic_core::NumericWidth::U64)
                        .unwrap_or_else(|| self.types.primitive(Primitive::Int)),
                ));
            }
            // An exact bignum constant is the unbounded integer.
            MirConstant::Magnus(_) => {
                return Some(MirType::semantic(
                    self.types
                        .find_sized_numeric(Primitive::Int, radix_semantic_core::NumericWidth::Inf)
                        .unwrap_or_else(|| self.types.primitive(Primitive::Int)),
                ));
            }
            MirConstant::Rational { .. } => {
                return self
                    .types
                    .find_interned(&radix_types::Type::Rational)
                    .map(MirType::semantic);
            }
            MirConstant::Decimal { bits, scale, .. } => {
                let width = radix_semantic_core::NumericWidth::decimal_bits(*bits, *scale)?;
                return self
                    .types
                    .find_sized_numeric(Primitive::Int, width)
                    .or_else(|| {
                        (width == radix_semantic_core::NumericWidth::D64)
                            .then(|| {
                                self.types.find_interned(&radix_types::Type::Primitive(
                                    Primitive::Decimal,
                                ))
                            })
                            .flatten()
                    })
                    .map(MirType::semantic);
            }
            MirConstant::Float(_) | MirConstant::ShapeSize { .. } => Primitive::Float,
            MirConstant::Bool(_) => Primitive::Bool,
            MirConstant::Unit => Primitive::Void,
            MirConstant::String(_) => Primitive::String,
            MirConstant::Ascii(_) => Primitive::Ascii,
            MirConstant::Nil => Primitive::None,
            MirConstant::Bytes(_) => Primitive::Bytes,
            MirConstant::Regex { .. } => Primitive::Regex,
            MirConstant::Function(_) => return None,
        };
        Some(MirType::semantic(self.types.primitive(primitive)))
    }

    /// Render a mismatch type using the merged interner, with numeric placeholders for nominal
    /// defs.
    fn format_ty(&self, ty: MirType) -> String {
        radix_semantic_core::format_faber_type(
            ty.semantic_id(),
            self.types,
            self.interner,
            &|def_id| format!("def{}", def_id.0),
        )
    }

    /// Re-finalize new keyed instances after call rewriting, then check every new body's constants.
    /// The second pass reconstructs shapes from the recorded key but uses an empty type map: type
    /// parameters must already have been substituted, not rebound during this final check.
    /// The survivor scan also covers synthetic helpers, which have no monomorphization record.
    fn finalize_new_instances(
        &mut self,
        program: &mut MirProgram,
        new_ids: &FxHashSet<MirFunctionId>,
    ) {
        let function_index = program.function_index();
        let to_finalize: Vec<(MirFunctionId, MirMonomorphizationKey)> = self
            .monomorphizations
            .iter()
            .filter(|monomorphization| new_ids.contains(&monomorphization.function))
            .map(|monomorphization| (monomorphization.function, monomorphization.key.clone()))
            .collect();
        for (function_id, key) in to_finalize {
            let shape_bindings = self.shape_bindings_from_key(&key);
            let policy_bindings = self.policy_bindings_from_key(&key);
            let Some(function) = program.indexed_function_mut(&function_index, function_id) else {
                continue;
            };
            let type_bindings = MirGenericBindings::default();
            if !finalize_function(
                self.types,
                function,
                self.interner,
                FinalizeBindings {
                    types: &type_bindings,
                    shapes: &shape_bindings,
                    policies: &policy_bindings,
                    index: &self.type_index,
                },
                &mut self.errors,
            ) {
                continue;
            }
            if super::monomorphize::function_contains_param(self.types, function) {
                self.errors.push(MirError::validation(
                    function.span,
                    format!(
                        "function f{} contains unresolved generic type parameter",
                        function.id.0
                    ),
                ));
            }
        }
        for function in &mut program.functions {
            if new_ids.contains(&function.id) && function_contains_shape_size(function) {
                self.errors.push(MirError::validation(
                    function.span,
                    UNRESOLVED_SHAPE_SIZE_SURVIVOR,
                ));
            }
        }
    }
}

/// Recover a tensor's element and structural rank, rejecting alias cycles and unresolved rank.
/// A tuple index gives its length; a scalar literal, parameter, runtime, affine, or division index
/// has rank one. This checks representation rank, not whether every dimension is statically known.
fn tensor_type_element_and_rank(types: &TypeTable, mut ty: TypeId) -> Option<(TypeId, usize)> {
    let mut seen = FxHashSet::default();
    while let Type::Alias(_, inner) = types.get(ty) {
        if !seen.insert(ty) {
            return None;
        }
        ty = *inner;
    }
    let Type::Tensor(element, shape) = types.get(ty) else {
        return None;
    };
    let rank = match types.get_index(*shape) {
        IndexExpr::Tuple(dimensions) => dimensions.len(),
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. } => 1,
        IndexExpr::Infer(_) | IndexExpr::Unspecified => return None,
    };
    Some((*element, rank))
}

/// Whether all runtime terms name formal parameter axes, including axes reached through fields.
///
/// Caller-formal axes retain their identity in nested specialization keys; local binding extents
/// instead require a stable declaration witness. Non-runtime leaves impose no restriction, so this
/// is not a test for concreteness or the presence of a runtime term. `seen` prevents revisiting
/// shared or cyclic index nodes; the caller separately checks that a runtime extent is present.
fn runtime_extents_are_caller_formal_axes(
    types: &TypeTable,
    index: IndexId,
    seen: &mut FxHashSet<IndexId>,
) -> bool {
    if !seen.insert(index) {
        return true;
    }
    match types.get_index(index) {
        IndexExpr::Runtime(
            RuntimeExtentId::FunctionParameterAxis { .. }
            | RuntimeExtentId::FunctionParameterElementAxis { .. }
            | RuntimeExtentId::FunctionParameterFieldAxis { .. },
        )
        | IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => true,
        IndexExpr::Runtime(_) => false,
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            runtime_extents_are_caller_formal_axes(types, *base, seen)
        }
        IndexExpr::Divide { numerator, .. } => {
            runtime_extents_are_caller_formal_axes(types, *numerator, seen)
        }
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            runtime_extents_are_caller_formal_axes(types, *lhs, seen)
                && runtime_extents_are_caller_formal_axes(types, *rhs, seen)
        }
        IndexExpr::Tuple(dimensions) => dimensions
            .iter()
            .all(|dimension| runtime_extents_are_caller_formal_axes(types, *dimension, seen)),
    }
}

/// Compare policy identity for a candidate whose rank has already been checked by the caller.
/// Builtins match only their policy tag; custom providers require exact portable identities for
/// both policy and element types. Alias cycles or absent portable identities cannot match.
fn tensor_edge_provider_matches(
    types: &TypeTable,
    interner: &Interner,
    actual_policy: Symbol,
    element_type: TypeId,
    provider: &MirTensorEdgePolicyProvider,
) -> bool {
    let word = interner.resolve(actual_policy);
    match &provider.selector {
        MirTensorEdgePolicySelector::Builtin(policy) => {
            let builtin = radix_types::BuiltinTensorEdgePolicy::from_latin(word);
            match policy {
                MirBuiltinEdgePolicy::Clamp => {
                    builtin == Some(radix_types::BuiltinTensorEdgePolicy::Clamp) || word == "clamp"
                }
                MirBuiltinEdgePolicy::Wrap => {
                    builtin == Some(radix_types::BuiltinTensorEdgePolicy::Wrap) || word == "wrap"
                }
                MirBuiltinEdgePolicy::Reflect => {
                    builtin == Some(radix_types::BuiltinTensorEdgePolicy::Reflect)
                        || word == "reflect"
                }
            }
        }
        MirTensorEdgePolicySelector::Custom { .. } => {
            provider.policy_name == Some(actual_policy)
                && super::portable_tensor_edge_type_identity(types, interner, element_type).as_ref()
                    == provider.element_type.as_ref()
        }
    }
}

/// Replace the callee at a saved vector position, preserving arguments, destinations, and CFG
/// edges. Stale positions or mismatched statement/terminator kinds are silently ignored, so callers
/// must keep body structure unchanged between collection and rewriting.
fn rewrite_call_callee(
    function: &mut MirFunction,
    call: &PendingCall,
    target: MirFunctionId,
    carriers: Vec<MirOperand>,
) {
    let Some(block) = function.blocks.get_mut(call.block_index) else {
        return;
    };
    if let Some(statement_index) = call.statement_index {
        if let Some(statement) = block.statements.get_mut(statement_index)
            && let MirStatementKind::Call { callee, args, .. } = &mut statement.kind
        {
            *callee = MirCallee::Function(target);
            args.extend(carriers);
        }
        return;
    }
    if let MirTerminatorKind::TryCall { callee, args, .. } = &mut block.terminator.kind {
        *callee = MirCallee::Function(target);
        args.extend(carriers);
    }
}

/// Repair mean-adjacent `ShapeSize` indices after types have been merged and finalized.
///
/// A shape constant carries an `IndexId` directly, outside ordinary type-ID remapping. For the
/// adjacent `TensorMean`/shape-constant pattern, the mean's tensor input type supplies the
/// authoritative shape. Adjacency and equal spans restrict the repair to the producer pattern;
/// unsupported operand forms leave the constant untouched for the later survivor check.
fn repair_mean_shape_size_constants(types: &TypeTable, function: &mut MirFunction) {
    let snapshot = function.clone();
    for block in &mut function.blocks {
        for index in 1..block.statements.len() {
            let Some(mean_shape) = (|| {
                let MirStatementKind::RuntimeCall { call, .. } = &block.statements[index - 1].kind
                else {
                    return None;
                };
                if !matches!(
                    call.intrinsic,
                    radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorMean)
                ) {
                    return None;
                }
                tensor_shape_for_operand(types, &snapshot, call.args.first()?)
            })() else {
                continue;
            };
            if block.statements[index].span != block.statements[index - 1].span {
                continue;
            }
            let MirStatementKind::Assign { value, .. } = &mut block.statements[index].kind else {
                continue;
            };
            let radix_mir::MirValueKind::Operand(MirOperand::Constant(
                radix_mir::MirConstant::ShapeSize { shape, .. },
            )) = &mut value.kind
            else {
                continue;
            };
            *shape = mean_shape;
        }
    }
}

/// Read a tensor shape from an unprojected place or temp, including a parameter's local slot.
/// Values, constants, projected places, non-tensors, and alias cycles yield no shape witness.
fn tensor_shape_for_operand(
    types: &TypeTable,
    function: &MirFunction,
    operand: &MirOperand,
) -> Option<radix_semantic_core::IndexId> {
    let ty = match operand {
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            MirPlaceBase::Local(id) => function
                .params
                .iter()
                .find(|param| param.local == id)
                .map(|param| param.ty)
                .or_else(|| {
                    function
                        .locals
                        .iter()
                        .find(|local| local.id == id)
                        .map(|local| local.ty)
                }),
            MirPlaceBase::Temp(id) => function
                .temps
                .iter()
                .find(|temp| temp.id == id)
                .map(|temp| temp.ty),
        },
        MirOperand::Temp(id) => function
            .temps
            .iter()
            .find(|temp| temp.id == *id)
            .map(|temp| temp.ty),
        MirOperand::Value(_) | MirOperand::Constant(_) | MirOperand::Place(_) => None,
    }?;
    let mut current = ty.semantic_id();
    let mut seen = FxHashSet::default();
    loop {
        if !seen.insert(current) {
            return None;
        }
        match types.get(current) {
            Type::Tensor(_, shape) => return Some(*shape),
            Type::Alias(_, target) => current = *target,
            _ => return None,
        }
    }
}

/// The substitution environment for finalizing one function: type and size bindings, plus the
/// candidate lookup shared by the whole pass so each type costs a hash probe, not an arena scan.
#[derive(Clone, Copy)]
struct FinalizeBindings<'a> {
    types: &'a MirGenericBindings,
    shapes: &'a MirShapeBindings,
    policies: &'a MirPolicyBindings,
    index: &'a ExistingTypeIndex,
}

/// Intern shape/type substitutions throughout a cloned body, then fold shape-dependent operations.
///
/// Repairs constants only after their source tensor types are finalized, and folds static shape
/// checks before expanding deferred vector operations, whose expansion may split blocks or add
/// storage. Call-site snapshots must therefore be collected after this initial finalization, not
/// carried across it. A type/callee error returns `false` with partial edits retained. `true` only
/// means the substitution walk completed: expansion may append errors, and unresolved constants
/// are left for `finalize_new_instances` to reject.
fn finalize_function(
    types: &mut TypeTable,
    function: &mut MirFunction,
    interner: &Interner,
    bindings: FinalizeBindings<'_>,
    errors: &mut Vec<MirError>,
) -> bool {
    let span = function.span;
    for param in &mut function.params {
        param.ty = match finalize_ty(types, param.ty, bindings, span, errors) {
            Some(ty) => ty,
            None => return false,
        };
    }
    for local in &mut function.locals {
        local.ty = match finalize_ty(types, local.ty, bindings, span, errors) {
            Some(ty) => ty,
            None => return false,
        };
    }
    for temp in &mut function.temps {
        temp.ty = match finalize_ty(types, temp.ty, bindings, span, errors) {
            Some(ty) => ty,
            None => return false,
        };
    }
    function.return_ty = match finalize_ty(types, function.return_ty, bindings, span, errors) {
        Some(ty) => ty,
        None => return false,
    };
    if let Some(error_ty) = function.error_ty {
        function.error_ty = match finalize_ty(types, error_ty, bindings, span, errors) {
            Some(ty) => Some(ty),
            None => return false,
        };
    }
    for block in &mut function.blocks {
        for statement in &mut block.statements {
            match &mut statement.kind {
                MirStatementKind::Assign { value, .. } => {
                    value.ty = match finalize_ty(types, value.ty, bindings, span, errors) {
                        Some(ty) => ty,
                        None => return false,
                    };
                }
                MirStatementKind::RuntimeCall { call, .. } => {
                    call.return_ty =
                        match finalize_ty(types, call.return_ty, bindings, span, errors) {
                            Some(ty) => ty,
                            None => return false,
                        };
                    // Conversions carry their own source/target payload
                    // types; finalize them with the same shape bindings as
                    // the operands (unit `finalize_statement_shapes` parity).
                    if let radix_mir::MirIntrinsic::RoutedContraction(contract) =
                        &mut call.intrinsic
                    {
                        if !super::routed_contract_types(contract, |ty| {
                            finalize_ty(types, MirType::semantic(ty), bindings, span, errors)
                                .map(MirType::semantic_id)
                        }) {
                            return false;
                        }
                        if !super::routed_contract_extents(contract, types) {
                            errors.push(MirError::validation(
                                span,
                                "invalid or unresolved routed contraction extent",
                            ));
                            return false;
                        }
                    }
                    if let radix_mir::MirIntrinsic::ScaledContraction(contract) =
                        &mut call.intrinsic
                    {
                        if !super::scaled_contract_types(contract, |ty| {
                            finalize_ty(types, MirType::semantic(ty), bindings, span, errors)
                                .map(MirType::semantic_id)
                        }) {
                            return false;
                        }
                    }
                    if let radix_mir::MirIntrinsic::Convert(conversion) = &mut call.intrinsic {
                        conversion.source_ty = match finalize_ty(
                            types,
                            conversion.source_ty,
                            bindings,
                            span,
                            errors,
                        ) {
                            Some(ty) => ty,
                            None => return false,
                        };
                        conversion.target_ty = match finalize_ty(
                            types,
                            conversion.target_ty,
                            bindings,
                            span,
                            errors,
                        ) {
                            Some(ty) => ty,
                            None => return false,
                        };
                    } else if let radix_mir::MirIntrinsic::ThreadReduce(filum) = &mut call.intrinsic
                    {
                        let Some(term_ty) =
                            finalize_ty(types, filum.term_ty, bindings, span, errors)
                        else {
                            return false;
                        };
                        filum.term_ty = term_ty;
                        if let Some(group) = &mut filum.group {
                            for key in &mut group.keys {
                                let Some(key_ty) =
                                    finalize_ty(types, key.key_ty, bindings, span, errors)
                                else {
                                    return false;
                                };
                                key.key_ty = key_ty;
                            }
                            if !super::control::finalize_filum_group_dimensions(
                                types,
                                call.return_ty,
                                group,
                                statement.span,
                                errors,
                            ) {
                                return false;
                            }
                        }
                    }
                }
                MirStatementKind::Construct { aggregate, .. } => {
                    aggregate.ty = match finalize_ty(types, aggregate.ty, bindings, span, errors) {
                        Some(ty) => ty,
                        None => return false,
                    };
                }
                MirStatementKind::Call { callee, .. } => {
                    if !finalize_callee(types, callee, interner, bindings, span, errors) {
                        return false;
                    }
                }
            }
        }
        if let MirTerminatorKind::TryCall { callee, .. } = &mut block.terminator.kind
            && !finalize_callee(types, callee, interner, bindings, span, errors)
        {
            return false;
        }
    }
    // Type remapping gives producer tensor shapes authority over embedded source-local indices.
    // Repair those indices before folding; unresolved terms deliberately survive to the common
    // post-finalization diagnostic rather than each folding helper reporting its own failure.
    repair_mean_shape_size_constants(types, function);
    let _ = substitute_tensor_from_flat_shape_size_constants(types, function, bindings.shapes);
    let _ = substitute_shape_size_constants(types, function, bindings.shapes);
    super::monomorphize::fold_static_shape_checks(types, function);
    super::checked_runtime::finalize_byte_view_helper_size(types, function, errors);
    super::expand_deferred_vector_ops(types, function, errors);
    true
}

/// Finalize definition-callee type arguments, leaving direct function IDs and marked sizes alone.
/// Size markers still belong to the caller's forwarding environment, not the type-parameter map.
fn finalize_callee(
    types: &mut TypeTable,
    callee: &mut MirCallee,
    interner: &Interner,
    bindings: FinalizeBindings<'_>,
    span: Span,
    errors: &mut Vec<MirError>,
) -> bool {
    let MirCallee::Definition { type_args, .. } = callee else {
        return true;
    };
    for type_arg in type_args {
        // Preserve size/policy markers so finalizing them as ordinary type parameters
        // does not reject valid forwarding.
        if let Type::Param(sym) = types.get(type_arg.semantic_id()) {
            let spelled = interner.resolve(*sym);
            if radix_types::parse_explicit_size(spelled).is_some()
                || radix_types::parse_explicit_policy(spelled).is_some()
            {
                continue;
            }
        }
        *type_arg = match finalize_ty(types, *type_arg, bindings, span, errors) {
            Some(ty) => ty,
            None => return false,
        };
    }
    true
}

/// Intern a type with both type and shape substitutions, translating generic errors to MIR errors.
/// `None` records failure at the supplied span; successful substitution can grow the merged arena.
fn finalize_ty(
    types: &mut TypeTable,
    ty: MirType,
    bindings: FinalizeBindings<'_>,
    span: Span,
    errors: &mut Vec<MirError>,
) -> Option<MirType> {
    match instantiate_generic_type_with_policies(
        types,
        ty,
        bindings.types,
        bindings.shapes,
        bindings.policies,
        span,
        bindings.index,
    ) {
        Ok(ty) => Some(ty),
        Err(error) => {
            errors.push(MirError::validation(error.span, error.message));
            None
        }
    }
}

/// Find the first existing literal witness by arena order; `None` does not intern a missing
/// literal.
fn find_literal_index(types: &TypeTable, value: u64) -> Option<radix_semantic_core::IndexId> {
    (0..types.index_count()).find_map(|index| {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "IndexId is a u32 arena index by design"
        )]
        let id = radix_semantic_core::IndexId(index as u32);
        matches!(types.get_index(id), IndexExpr::Literal(found) if *found == value).then_some(id)
    })
}

#[cfg(test)]
#[path = "package_runaway_test.rs"]
mod runaway_tests;
