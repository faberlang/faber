//! Snapshot one coherent analyzed module into the FHIR wire model.
//!
//! This adapter copies HIR, its type/symbol/resolver arenas, presentation, and carried analysis
//! facts into an owned `HirArtifact`. It reconciles authored witnesses against finalized HIR and
//! fills missing size arguments on named forms. Schema, byte codecs, and integrity validation
//! belong to `radix_hir_fhir`; reconstruction is the inverse adapter in `crate::hir::artifact`.
//!
//! All IDs retain their analysis-local namespaces: the accompanying snapshots must travel with
//! the tree. Source identity strings are caller assertions, not recomputed hashes or checked
//! paths. Snapshotting preserves optional/empty facts rather than inferring missing analysis.
//! Some hash-backed tables are sorted explicitly below; no global byte-canonicalization promise
//! is made, and the live analysis stamp is retained for the package assembler to normalize.
//!
//! Construction has no error return and does not certify artifact validity. Invalid visited type
//! IDs can panic. Carried providers are locked recursively while copied, recovering poisoned
//! guards without repairing their contents; callers must supply an acyclic provider view and
//! avoid holding those locks. Only a presentation clone is normalized. No diagnostics are emitted,
//! files accessed, processes launched, or source analysis rerun; encoding and persistence belong
//! to callers such as `crate::hir::package`.

use crate::driver::AnalyzedModule;
use crate::hir::presentation_witness::normalize_presentation_witnesses;
use radix_hir_fhir::{
    CaptureFactWire, CaptureModeWire, CliCommandWire, CliDefaultWire, CliExitWire, CliModeWire, CliOperandWire,
    CliOptionWire, CliProgramWire, CliTypeWire, DisplayTokensWire, FunctionFactTableWire, FunctionFactWire,
    FunctionProvenanceTableWire, FunctionProvenanceWire, GpuBuiltinWire, HirArtifact, KernelExtentConditionWire,
    KernelNumericPolicyWire, KernelPrimitiveWire, KernelRangeExprWire, KernelRequirementFailureWire,
    KernelRequirementWire, KernelRequirementsWire, KernelTargetRequirementWire, KernelTargetWire,
    KernelTrappingStoreWire, KernelValueRangeWire, KernelWidthRequirementWire, LastUseWire, OrdoOrderComparisonWire,
    RadixBackwardWire, RadixLaneEntryWire, RadixLaneWire, RegionRelationshipWire, ResolvedTensorEdgePolicyWire,
    ResolvedUseKeyWire, ResolvedUseKindWire, ResolvedUseWire, ReturnedBorrowWire, SCHEMA_VERSION, SourceIdentity,
    TensorEdgePolicyCallWire, TensorEdgePolicyFunctionRequirementsWire, TensorEdgePolicyProviderImplWire,
    TensorEdgePolicyRequirementWire, TensorEdgePolicyTableWire, TensorShiftContextWire, WordRouteWire,
};
use std::collections::{BTreeMap, BTreeSet};

#[cfg(test)]
#[path = "serialize_test.rs"]
mod serialize_test;

// ── Entry point ───────────────────────────────────────────────────────────

/// Build an owned [`HirArtifact`] snapshot without reanalyzing or encoding the module.
///
/// `unit` must come from a successful analysis with matching HIR, presentation, arenas, and side
/// tables. `content_hash` should be the hex SHA-256 of the original source bytes; `relative_path`
/// should be canonical and project-root-relative. Both strings are copied verbatim, without
/// reading source, computing a digest, or validating the path.
///
/// The artifact carries the current schema/shape identity and the module's live analysis stamp.
/// Presentation is reconciled on a clone; the original module is unchanged. Optional CLI/entry
/// facts remain absent when absent in the input. Diagnostics and driver-only state such as
/// annotation contracts and qualified identities are not serialized by this adapter. Completion
/// does not prove that the resulting record passes the format crate's integrity checks.
///
/// Provider carriage is copied under mutex guards, including nested providers and retained failure
/// markers. Do not hold those guards or supply cycles: recursive copying is not a reentrant-lock
/// or cycle-detection mechanism. Shared providers are copied per edge, not encoded by handle
/// identity, and different provider snapshots are not taken under one graph-wide lock.
///
/// # Panics
///
/// Panics if a type ID followed during witness or named-size reconciliation is outside the
/// module's arena.
pub fn from_analyzed(unit: &AnalyzedModule, content_hash: &str, relative_path: &str) -> HirArtifact {
    from_analyzed_inner(unit, content_hash, relative_path, None)
}

/// Build an owned [`HirArtifact`] snapshot while omitting specified top-level
/// local provider `CarriedProviderUnit::Unit` entries before locking or
/// recursing into nested provider snapshots.
///
/// EDGE: Omission applies strictly to top-level keys of `unit.provider_units`.
/// Retained providers keep their complete `nested` graphs (even when a nested
/// raw import spelling matches an omitted top-level key), and
/// `CarriedProviderUnit::Failed` entries are never omitted.
///
/// # Panics
///
/// Panics if a type ID followed during witness or named-size reconciliation is outside the
/// module's arena.
pub fn from_analyzed_with_omitted_providers(
    unit: &AnalyzedModule,
    content_hash: &str,
    relative_path: &str,
    omitted_providers: &BTreeSet<String>,
) -> HirArtifact {
    from_analyzed_inner(unit, content_hash, relative_path, Some(omitted_providers))
}

fn from_analyzed_inner(
    unit: &AnalyzedModule,
    content_hash: &str,
    relative_path: &str,
    omitted_providers: Option<&BTreeSet<String>>,
) -> HirArtifact {
    let provider_units = provider_units_wire_filtered(&unit.provider_units, omitted_providers);
    from_analyzed_with_provider_map(unit, content_hash, relative_path, provider_units)
}

fn from_analyzed_with_provider_map(
    unit: &AnalyzedModule,
    content_hash: &str,
    relative_path: &str,
    provider_units: BTreeMap<String, radix_hir_fhir::ProviderCarriageEntryWire>,
) -> HirArtifact {
    // HIR finalization can change type witnesses without rewriting presentation. Reconcile first,
    // then restore named size arguments against those final witnesses, so the validator and the
    // source re-emitter see the same types without losing the authored child forms.
    let mut presentation = unit.presentation.clone();
    normalize_presentation_witnesses(&unit.hir, &mut presentation, &unit.types);
    record_named_size_args(&mut presentation, &unit.types);

    HirArtifact {
        schema_version: SCHEMA_VERSION,
        portable_policy: unit.portable_policy.clone(),
        shape_hash: radix_hir_fhir::wire_shape_hash(),
        source_identity: SourceIdentity {
            content_hash: content_hash.to_string(),
            relative_path: relative_path.to_string(),
        },
        hir: unit.hir.clone(),
        presentation,
        cli_program: unit.cli_program.as_ref().map(cli_program_wire),
        types: unit.types.snapshot_with_resolved_policies(),
        authored_wide_int: authored_wide_int_wire(&unit.types),
        resolved_generic_calls: unit.types.resolved_generic_calls.clone(),
        conversion_policy_verdicts: radix_hir_fhir::conversion_policy_verdicts(&unit.hir, &unit.types),
        radix_lanes: radix_lanes_wire(&unit.radix_lanes),
        interner: unit.interner.to_string_table(),
        resolver: super::resolver_snapshot::resolver_to_snapshot(&unit.resolver),
        libraries: unit.libraries.clone(),
        function_facts: function_fact_table_to_wire(&unit.function_facts),
        callable_discipline: callable_discipline_wire(unit),
        resolved_uses: unit
            .resolved_uses
            .to_snapshot()
            .into_iter()
            .map(|u| resolved_use_to_wire(&u))
            .collect(),
        analysis_stamp: unit.analysis_stamp.get(),
        gpu_builtins: unit
            .gpu_builtins
            .iter()
            .map(|(def_id, builtin)| (*def_id, gpu_builtin_to_wire(*builtin)))
            .collect(),
        capability_provenance: provenance_table_to_wire(&unit.provenance),
        provider_units,
        local_constant_facts: local_constant_facts_wire(&unit.local_constant_facts),
        shape_obligations: shape_obligations_wire(&unit.shape_obligations),
        contract_roles: contract_roles_wire(&unit.types),
        kernel_requirements: kernel_requirements_wire(&unit.kernel_requirements),
        kernel_eligibility: kernel_eligibility_wire(&unit.kernel_eligibility),
        tensor_edge_policies: tensor_edge_policies_wire(&unit.tensor_edge_policies),
        display_tokens: DisplayTokensWire {
            true_: unit.display_tokens.true_.clone(),
            false_: unit.display_tokens.false_.clone(),
            none: unit.display_tokens.none.clone(),
            tuple: unit.display_tokens.tuple.clone(),
        },
        // The conversation builtin is compiler-owned: record its definition so
        // the artifact validator can pair an authored `sermo<O, R>` with the
        // bare carrier witness analysis finalizes it to.
        conversation_constructor: unit.resolver.builtin_sermo_def_id(),
        discard_binding_exprs: unit.discard_binding_exprs.clone(),
        deprecations: unit.deprecations.clone(),
    }
}

struct Sha256Flavor(handroll::Sha256);

impl Sha256Flavor {
    fn new(domain: &[u8]) -> Self {
        let mut hasher = handroll::Sha256::new();
        hasher.update(domain);
        Self(hasher)
    }
}

impl postcard::ser_flavors::Flavor for Sha256Flavor {
    type Output = String;

    #[inline]
    fn try_extend(&mut self, data: &[u8]) -> postcard::Result<()> {
        self.0.update(data);
        Ok(())
    }

    #[inline]
    fn try_push(&mut self, data: u8) -> postcard::Result<()> {
        self.0.update(&[data]);
        Ok(())
    }

    fn finalize(self) -> postcard::Result<Self::Output> {
        Ok(self.0.finalize_hex())
    }
}

const OWN_MODULE_WIRE_DIGEST_DOMAIN_V1: &[u8] = b"faber.ir-cache.own-module-wire.v1\0";
const PROVIDER_UNIT_WIRE_DIGEST_DOMAIN_V1: &[u8] = b"faber.ir-cache.provider-unit-wire.v1\0";
const PROVIDER_CLOSURE_WIRE_DIGEST_DOMAIN_V1: &[u8] = b"faber.ir-cache.provider-closure-wire.v1\0";

/// Compute a deterministic SHA-256 hex digest over a module's own serialized
/// [`HirArtifact`] fields with `analysis_stamp` zeroed and `provider_units`
/// empty.
///
/// Streams directly through `postcard` into `handroll::Sha256` without
/// formatting S-expression text or cloning carried provider graphs.
///
/// # Errors
///
/// Returns an error string if postcard serialization fails.
pub fn own_module_wire_digest(
    unit: &AnalyzedModule,
    content_hash: &str,
    relative_path: &str,
) -> Result<String, String> {
    let mut artifact = from_analyzed_with_provider_map(unit, content_hash, relative_path, BTreeMap::new());
    artifact.analysis_stamp = 0;
    postcard::serialize_with_flavor(&artifact, Sha256Flavor::new(OWN_MODULE_WIRE_DIGEST_DOMAIN_V1))
        .map_err(|error| error.to_string())
}

/// Compute the exact same SHA-256 hex digest as [`own_module_wire_digest`] directly from an
/// already-built pre-widening [`HirArtifact`] without cloning the module or its provider units.
///
/// Temporarily clears `analysis_stamp`, `source_identity.content_hash`, and `provider_units` while
/// streaming through `postcard` into `handroll::Sha256`, then restores all three fields verbatim.
///
/// # Errors
///
/// Returns an error string if postcard serialization fails.
pub fn own_module_wire_digest_from_artifact(artifact: &mut HirArtifact) -> Result<String, String> {
    let saved_stamp = artifact.analysis_stamp;
    let saved_content_hash = std::mem::take(&mut artifact.source_identity.content_hash);
    let saved_providers = std::mem::take(&mut artifact.provider_units);
    artifact.analysis_stamp = 0;
    let result = postcard::serialize_with_flavor(artifact, Sha256Flavor::new(OWN_MODULE_WIRE_DIGEST_DOMAIN_V1))
        .map_err(|error| error.to_string());
    artifact.analysis_stamp = saved_stamp;
    artifact.source_identity.content_hash = saved_content_hash;
    artifact.provider_units = saved_providers;
    result
}

/// Compute the exact same SHA-256 hex digest as [`provider_closure_wire_digest`] directly from an
/// already-filtered wire provider map (`HirArtifact::provider_units`) without cloning or relocking
/// carried provider arenas.
///
/// # Errors
///
/// Returns an error string if postcard serialization of any retained provider unit fails.
pub fn provider_closure_wire_digest_from_wire(
    units: &mut BTreeMap<String, radix_hir_fhir::ProviderCarriageEntryWire>,
) -> Result<String, String> {
    let mut hasher = handroll::Sha256::new();
    hasher.update(PROVIDER_CLOSURE_WIRE_DIGEST_DOMAIN_V1);
    for (import_path, entry) in units.iter_mut() {
        match entry {
            radix_hir_fhir::ProviderCarriageEntryWire::Failed { message } => {
                hasher.update(&[0]);
                hasher.update(&(import_path.len() as u64).to_be_bytes());
                hasher.update(import_path.as_bytes());
                hasher.update(&(message.len() as u64).to_be_bytes());
                hasher.update(message.as_bytes());
            }
            radix_hir_fhir::ProviderCarriageEntryWire::Unit(unit) => {
                let mut saved_nested = std::mem::take(&mut unit.nested);
                let nested_digest = provider_closure_wire_digest_from_wire(&mut saved_nested)?;
                let flavor = Sha256Flavor::new(PROVIDER_UNIT_WIRE_DIGEST_DOMAIN_V1);
                let own_res = postcard::serialize_with_flavor(&**unit, flavor).map_err(|error| error.to_string());
                unit.nested = saved_nested;
                let own_digest = own_res?;
                let mut combined = handroll::Sha256::new();
                combined.update(PROVIDER_UNIT_WIRE_DIGEST_DOMAIN_V1);
                combined.update(&(own_digest.len() as u64).to_be_bytes());
                combined.update(own_digest.as_bytes());
                combined.update(&(nested_digest.len() as u64).to_be_bytes());
                combined.update(nested_digest.as_bytes());
                let unit_digest = combined.finalize_hex();
                hasher.update(&[1]);
                hasher.update(&(import_path.len() as u64).to_be_bytes());
                hasher.update(import_path.as_bytes());
                hasher.update(&(unit_digest.len() as u64).to_be_bytes());
                hasher.update(unit_digest.as_bytes());
            }
        }
    }
    Ok(hasher.finalize_hex())
}

/// Compute a deterministic SHA-256 hex digest over the exact retained provider
/// payload closure that would be serialized for `view` under
/// `omitted_top_level`.
///
/// `omitted_top_level` applies strictly to top-level `CarriedProviderUnit::Unit`
/// entries; nested graphs of retained providers are always hashed in full, and
/// `CarriedProviderUnit::Failed` entries are never omitted. `memo` caches
/// per-provider-unit digests keyed by `Arc::as_ptr` within a single analysis
/// pass so shared providers (such as an external library imported by many
/// modules) are converted and hashed at most once.
///
/// # Errors
///
/// Returns an error string if postcard serialization of any retained provider
/// unit fails.
pub fn provider_closure_wire_digest(
    view: &crate::driver::ProviderUnitView,
    omitted_top_level: Option<&BTreeSet<String>>,
    memo: &mut BTreeMap<usize, String>,
) -> Result<String, String> {
    let mut hasher = handroll::Sha256::new();
    hasher.update(PROVIDER_CLOSURE_WIRE_DIGEST_DOMAIN_V1);
    for (import_path, carried) in &view.units {
        match carried {
            crate::driver::CarriedProviderUnit::Failed { message } => {
                hasher.update(&[0]);
                hasher.update(&(import_path.len() as u64).to_be_bytes());
                hasher.update(import_path.as_bytes());
                hasher.update(&(message.len() as u64).to_be_bytes());
                hasher.update(message.as_bytes());
            }
            crate::driver::CarriedProviderUnit::Unit(unit) => {
                if omitted_top_level.is_some_and(|omitted| omitted.contains(import_path)) {
                    continue;
                }
                let unit_digest = single_provider_unit_closure_digest(unit, memo)?;
                hasher.update(&[1]);
                hasher.update(&(import_path.len() as u64).to_be_bytes());
                hasher.update(import_path.as_bytes());
                hasher.update(&(unit_digest.len() as u64).to_be_bytes());
                hasher.update(unit_digest.as_bytes());
            }
        }
    }
    Ok(hasher.finalize_hex())
}

fn single_provider_unit_closure_digest(
    shared: &std::sync::Arc<std::sync::Mutex<crate::driver::ProviderUnit>>,
    memo: &mut BTreeMap<usize, String>,
) -> Result<String, String> {
    let key = std::sync::Arc::as_ptr(shared) as usize;
    if let Some(existing) = memo.get(&key) {
        return Ok(existing.clone());
    }
    let (wire_without_nested, nested_view) = {
        let provider = shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (
            provider_unit_to_wire_with_nested(&provider, BTreeMap::new()),
            provider.nested.clone(),
        )
    };
    let nested_digest = provider_closure_wire_digest(&nested_view, None, memo)?;
    let flavor = Sha256Flavor::new(PROVIDER_UNIT_WIRE_DIGEST_DOMAIN_V1);
    let own_digest =
        postcard::serialize_with_flavor(&wire_without_nested, flavor).map_err(|error| error.to_string())?;
    let mut combined = handroll::Sha256::new();
    combined.update(PROVIDER_UNIT_WIRE_DIGEST_DOMAIN_V1);
    combined.update(&(own_digest.len() as u64).to_be_bytes());
    combined.update(own_digest.as_bytes());
    combined.update(&(nested_digest.len() as u64).to_be_bytes());
    combined.update(nested_digest.as_bytes());
    let digest = combined.finalize_hex();
    memo.insert(key, digest.clone());
    Ok(digest)
}

/// The arena alone cannot distinguish inferred wide widths from widths written in source.
fn authored_wide_int_wire(types: &radix_types::TypeTable) -> Option<radix_hir_fhir::AuthoredWideIntWire> {
    types
        .first_wide_int()
        .map(|_| radix_hir_fhir::AuthoredWideIntWire { first: types.first_authored_wide_int() })
}

/// Use original analysis results for the callable identities that survive into the snapshot.
fn callable_discipline_wire(unit: &AnalyzedModule) -> Vec<radix_hir_fhir::CallableDisciplineWire> {
    use crate::semantic::passes::callable_discipline::CallableKey;
    use radix_hir_fhir::{CallableDisciplineKeyWire as Key, CallableDisciplineWire};

    Key::in_module(&unit.hir)
        .into_iter()
        .filter_map(|key| {
            let live_key = match key {
                Key::Function(id) => CallableKey::Function(id),
                Key::Method(owner, name) => CallableKey::Method(owner, name),
                Key::InterfaceMethod(owner, name) => CallableKey::InterfaceMethod(owner, name),
                Key::Closure(id) => CallableKey::Closure(id),
            };
            let fact = unit.callable_discipline.get(&live_key)?;
            Some(CallableDisciplineWire {
                key,
                authored_pure: fact.authored.is_pure,
                authored_static: fact.authored.is_static,
                settled_pure: fact.settled.is_pure,
                settled_static: fact.settled.is_static,
            })
        })
        .collect()
}

/// Record the size arguments a size-generic genus application binds
/// (`Box<3>`) in the authored form.
///
/// Lowering captures an authored child form for every *type* argument but not
/// for the magnitude argument a `size` parameter binds, so a `Named` form
/// whose witness is `Type::Applied(_, args)` can reach the artifact missing
/// its size children. The validator pairs each authored `Size` with its
/// witness argument and the Faber re-emitter renders the authored argument
/// list, so re-align the authored list with the witness before serializing.
/// The witness index is authoritative — lowering already resolved the authored
/// figura, exactly as `normalize_size_arg` does for tensor shape arguments.
fn record_named_size_args(presentation: &mut radix_hir::HirPresentation, types: &radix_types::TypeTable) {
    for authored in &mut presentation.authored_types {
        record_named_size_args_in_form(&mut authored.form, types);
    }
}

/// Align one form and every authored type child beneath it, so a size-generic
/// application nested under another form (the `Box<3>` of `Box<3> ∪ none`)
/// carries its size child like a root one does.
fn record_named_size_args_in_form(form: &mut radix_hir::HirTypeForm, types: &radix_types::TypeTable) {
    if matches!(form.head, radix_hir::HirTypeFormHead::Named { .. })
        && let radix_types::Type::Applied(_, applied) = types.get(form.ty)
    {
        let applied = applied.clone();
        align_named_form_args(form, &applied, types);
    }
    for arg in &mut form.args {
        if let radix_hir::HirTypeFormArg::Type(child) = arg {
            record_named_size_args_in_form(child, types);
        }
    }
}

/// Insert the witness's size arguments into a `Named` form's authored argument
/// list in declaration order, retaining explicit children and omitted policy defaults.
/// Inference placeholders use the settled witness, just like shape arguments.
/// Excess children are retained for wire validation.
fn align_named_form_args(
    form: &mut radix_hir::HirTypeForm,
    applied: &[radix_types::AppliedArg],
    types: &radix_types::TypeTable,
) {
    use radix_hir::HirTypeFormArg;
    use radix_types::{AppliedArg, GenericPolicyArg, IndexExpr};

    let mut authored = std::mem::take(&mut form.args).into_iter().peekable();
    let mut rebuilt = Vec::with_capacity(applied.len());
    for expected in applied {
        match expected {
            AppliedArg::Type(_) => {
                if matches!(authored.peek(), Some(HirTypeFormArg::Type(_)))
                    && let Some(arg) = authored.next()
                {
                    rebuilt.push(arg);
                }
            }
            AppliedArg::Size(index) => {
                if let Some(HirTypeFormArg::Size(written)) = authored.peek() {
                    let witness = if matches!(types.get_index(*written), IndexExpr::Infer(_)) {
                        *index
                    } else {
                        *written
                    };
                    authored.next();
                    rebuilt.push(HirTypeFormArg::Size(witness));
                } else {
                    rebuilt.push(HirTypeFormArg::Size(*index));
                }
            }
            AppliedArg::Policy(settled) => {
                if let Some(HirTypeFormArg::Policy(written)) = authored.peek() {
                    let witness = if matches!(written, GenericPolicyArg::Infer(_)) {
                        *settled
                    } else {
                        *written
                    };
                    authored.next();
                    rebuilt.push(HirTypeFormArg::Policy(witness));
                }
            }
        }
    }
    rebuilt.extend(authored);
    form.args = rebuilt;
}

/// Preserve builtin, resolved-provider, and deferred policy decisions without resolving them again.
fn resolved_tensor_edge_policy_wire(policy: radix_hir::ResolvedTensorEdgePolicy) -> ResolvedTensorEdgePolicyWire {
    match policy {
        radix_hir::ResolvedTensorEdgePolicy::Builtin(policy) => ResolvedTensorEdgePolicyWire::Builtin(policy),
        radix_hir::ResolvedTensorEdgePolicy::Custom { policy_def, remap, transform } => {
            ResolvedTensorEdgePolicyWire::Custom { policy_def, remap, transform }
        }
        radix_hir::ResolvedTensorEdgePolicy::Deferred { policy_type } => {
            ResolvedTensorEdgePolicyWire::Deferred { policy_type }
        }
    }
}

/// Carry the original shape index and shift-expression identity in their existing namespaces.
fn tensor_shift_context_wire(context: radix_hir::TensorShiftContext) -> TensorShiftContextWire {
    TensorShiftContextWire { source_shape: context.source_shape, shift_expression: context.shift_expression }
}

/// Convert policy lookups to ordered wire rows without rediscovering requirements or providers.
/// Hash-backed keys and unordered requirement catalogs are sorted for repeatable row order;
/// ordering-comparison rows retain their producer order. Empty collections remain empty.
fn tensor_edge_policies_wire(table: &radix_hir::TensorEdgePolicyTable) -> TensorEdgePolicyTableWire {
    let mut calls: Vec<_> = table
        .calls
        .iter()
        .map(|(call, policy)| TensorEdgePolicyCallWire {
            call: *call,
            policy: resolved_tensor_edge_policy_wire(*policy),
        })
        .collect();
    calls.sort_by_key(|row| row.call.0);

    let mut shifted_expressions: Vec<_> = table.shifted_expressions.iter().copied().collect();
    shifted_expressions.sort_by_key(|id| id.0);
    let mut shifted_view_expressions: Vec<_> = table
        .shifted_view_expressions
        .iter()
        .map(|(id, context)| (*id, tensor_shift_context_wire(*context)))
        .collect();
    shifted_view_expressions.sort_by_key(|(id, _)| id.0);
    let mut shifted_bindings: Vec<_> = table.shifted_bindings.iter().copied().collect();
    shifted_bindings.sort_by_key(|id| id.0);
    let mut shifted_view_bindings: Vec<_> = table
        .shifted_view_bindings
        .iter()
        .map(|(id, context)| (*id, tensor_shift_context_wire(*context)))
        .collect();
    shifted_view_bindings.sort_by_key(|(id, _)| id.0);
    let mut limes_contexts: Vec<_> = table
        .limes_contexts
        .iter()
        .map(|(id, context)| (*id, tensor_shift_context_wire(*context)))
        .collect();
    limes_contexts.sort_by_key(|(id, _)| id.0);
    let mut function_requirements: Vec<_> = table
        .function_requirements
        .iter()
        .map(|(function, requirements)| {
            let mut requirements: Vec<_> = requirements
                .iter()
                .map(|requirement| TensorEdgePolicyRequirementWire {
                    policy_type: requirement.policy_type,
                    element_type: requirement.element_type,
                    rank: requirement.rank,
                })
                .collect();
            requirements.sort_by_key(|row| (row.policy_type.0, row.element_type.0, row.rank));
            TensorEdgePolicyFunctionRequirementsWire { function: *function, requirements }
        })
        .collect();
    function_requirements.sort_by_key(|row| row.function.0);
    let mut provider_impls: Vec<_> = table
        .provider_impls
        .iter()
        .map(|provider| TensorEdgePolicyProviderImplWire {
            policy_type: provider.policy_type,
            element_type: provider.element_type,
            rank: provider.rank,
            policy: resolved_tensor_edge_policy_wire(provider.policy),
        })
        .collect();
    provider_impls.sort_by_key(|row| (row.policy_type.0, row.element_type.0, row.rank));
    let mut ordo_order: Vec<_> = table
        .ordo_order
        .comparisons
        .iter()
        .map(|(lhs, rows)| OrdoOrderComparisonWire { lhs: *lhs, rows: rows.clone() })
        .collect();
    ordo_order.sort_by_key(|row| row.lhs.0);
    let mut word_routes: Vec<_> = table
        .word_routes
        .iter()
        .map(|(site, route)| WordRouteWire { site: *site, route: *route })
        .collect();
    word_routes.sort_by_key(|row| row.site.0);

    let mut word_routes: Vec<_> = table
        .word_routes
        .iter()
        .map(|(site, route)| WordRouteWire { site: *site, route: *route })
        .collect();
    word_routes.sort_by_key(|row| row.site.0);

    let mut word_routes: Vec<_> = table
        .word_routes
        .iter()
        .map(|(site, route)| WordRouteWire { site: *site, route: *route })
        .collect();
    word_routes.sort_by_key(|row| row.site.0);

    TensorEdgePolicyTableWire {
        calls,
        shifted_expressions,
        shifted_view_expressions,
        shifted_bindings,
        shifted_view_bindings,
        limes_contexts,
        function_requirements,
        provider_impls,
        ordo_order,
        word_routes,
    }
}

/// Copy kernel admission reports, width policies, range conditions, stores, and failure facts.
/// Kernel/report order is retained. Targets and width primitives without a wire mapping are
/// omitted by `filter_map`, not rejected or approximated; no target qualification is rerun here.
fn kernel_requirements_wire(
    requirements: &crate::semantic::passes::kernel_requirements::KernelRequirementsReport,
) -> KernelRequirementsWire {
    use crate::semantic::passes::kernel_requirements as live;

    KernelRequirementsWire {
        kernels: requirements
            .kernels
            .iter()
            .map(|kernel| KernelRequirementWire {
                def_id: kernel.def_id,
                name: kernel.name.clone(),
                carried_intermediates: kernel.carried_intermediates.clone(),
                target_reports: kernel
                    .target_reports
                    .iter()
                    .filter_map(|report| Some((kernel_target_wire(report.target)?, report)))
                    .map(|(target, report)| KernelTargetRequirementWire {
                        target,
                        admitted: report.admitted,
                        recursive: report.recursive,
                        callees: report.callees.clone(),
                        widths: report
                            .widths
                            .iter()
                            .filter_map(|width| Some((kernel_primitive_wire(width.primitive)?, width)))
                            .map(|(primitive, width)| KernelWidthRequirementWire {
                                span: width.span,
                                primitive,
                                width: width.width,
                                policy: match width.policy {
                                    live::KernelNumericPolicy::Exact => KernelNumericPolicyWire::Exact,
                                    live::KernelNumericPolicy::Wrapping => KernelNumericPolicyWire::Wrapping,
                                    live::KernelNumericPolicy::Saturating => KernelNumericPolicyWire::Saturating,
                                    live::KernelNumericPolicy::SaturatingRanged => {
                                        KernelNumericPolicyWire::SaturatingRanged
                                    }
                                    live::KernelNumericPolicy::PolicyFloat => KernelNumericPolicyWire::PolicyFloat,
                                },
                            })
                            .collect(),
                        extent_conditions: report
                            .extent_conditions
                            .iter()
                            .map(|condition| KernelExtentConditionWire {
                                span: condition.span,
                                range: kernel_value_range_wire(&condition.range),
                                minimum: condition.minimum,
                                maximum: condition.maximum,
                            })
                            .collect(),
                        trapping_stores: report
                            .trapping_stores
                            .iter()
                            .map(|store| KernelTrappingStoreWire { span: store.span, width: store.width })
                            .collect(),
                        failures: report
                            .failures
                            .iter()
                            .map(kernel_requirement_failure_wire)
                            .collect(),
                    })
                    .collect(),
            })
            .collect(),
    }
}

/// Wire encoding of a kernel report target; `None` omits targets outside the device wire enum.
/// This mapping describes stored reports, not compiled-in backend availability.
fn kernel_target_wire(target: crate::codegen::Target) -> Option<KernelTargetWire> {
    match target {
        crate::codegen::Target::MirAmd => Some(KernelTargetWire::MirAmd),
        crate::codegen::Target::MirMetal => Some(KernelTargetWire::MirMetal),
        _ => None,
    }
}

/// Encode the numeric primitives supported by width reports; `None` omits any other primitive.
fn kernel_primitive_wire(primitive: crate::semantic::Primitive) -> Option<KernelPrimitiveWire> {
    match primitive {
        crate::semantic::Primitive::Int => Some(KernelPrimitiveWire::Numerus),
        crate::semantic::Primitive::Float => Some(KernelPrimitiveWire::Fractus),
        _ => None,
    }
}

/// Preserve symbolic lower and upper bounds rather than evaluating them against a new shape arena.
fn kernel_value_range_wire(
    range: &crate::semantic::passes::kernel_requirements::KernelValueRange,
) -> KernelValueRangeWire {
    KernelValueRangeWire {
        minimum: kernel_range_expr_wire(&range.minimum),
        maximum: kernel_range_expr_wire(&range.maximum),
    }
}

/// Rebuild the range-expression tree, retaining shape/parameter IDs and arithmetic structure.
/// Constants are copied as recorded; serialization neither folds expressions nor checks overflow.
fn kernel_range_expr_wire(
    expression: &crate::semantic::passes::kernel_requirements::KernelRangeExpr,
) -> KernelRangeExprWire {
    use crate::semantic::passes::kernel_requirements::KernelRangeExpr as Live;
    match expression {
        Live::Constant(value) => KernelRangeExprWire::Constant(*value),
        Live::Shape(index) => KernelRangeExprWire::Shape(*index),
        Live::Add(lhs, rhs) => {
            KernelRangeExprWire::Add(Box::new(kernel_range_expr_wire(lhs)), Box::new(kernel_range_expr_wire(rhs)))
        }
        Live::Subtract(lhs, rhs) => {
            KernelRangeExprWire::Subtract(Box::new(kernel_range_expr_wire(lhs)), Box::new(kernel_range_expr_wire(rhs)))
        }
        Live::Multiply(lhs, rhs) => {
            KernelRangeExprWire::Multiply(Box::new(kernel_range_expr_wire(lhs)), Box::new(kernel_range_expr_wire(rhs)))
        }
        Live::FloorDivide(lhs, rhs) => KernelRangeExprWire::FloorDivide(
            Box::new(kernel_range_expr_wire(lhs)),
            Box::new(kernel_range_expr_wire(rhs)),
        ),
        Live::Minimum(lhs, rhs) => {
            KernelRangeExprWire::Minimum(Box::new(kernel_range_expr_wire(lhs)), Box::new(kernel_range_expr_wire(rhs)))
        }
        Live::Maximum(lhs, rhs) => {
            KernelRangeExprWire::Maximum(Box::new(kernel_range_expr_wire(lhs)), Box::new(kernel_range_expr_wire(rhs)))
        }
        Live::Parameter(def_id) => KernelRangeExprWire::Parameter(*def_id),
    }
}

/// Keep structured refusal categories, spans, and dependency identities, not localized messages.
fn kernel_requirement_failure_wire(
    failure: &crate::semantic::passes::kernel_requirements::KernelRequirementFailure,
) -> KernelRequirementFailureWire {
    use crate::semantic::passes::kernel_requirements::KernelRequirementFailure as Live;
    match failure {
        Live::RecursiveCall => KernelRequirementFailureWire::RecursiveCall,
        Live::CalleeNotAdmitted { callee } => KernelRequirementFailureWire::CalleeNotAdmitted { callee: *callee },
        Live::UnsupportedIntegerWidth { span, width } => {
            KernelRequirementFailureWire::UnsupportedIntegerWidth { span: *span, width: *width }
        }
        Live::UnsupportedFloatWidth { span, width } => {
            KernelRequirementFailureWire::UnsupportedFloatWidth { span: *span, width: *width }
        }
        Live::IntermediateOutOfRange { span, range } => {
            KernelRequirementFailureWire::IntermediateOutOfRange { span: *span, range: kernel_value_range_wire(range) }
        }
        Live::StoreOutOfRange { span, range } => {
            KernelRequirementFailureWire::StoreOutOfRange { span: *span, range: kernel_value_range_wire(range) }
        }
        Live::UnsupportedIntegerRange { span } => KernelRequirementFailureWire::UnsupportedIntegerRange { span: *span },
        Live::DivideByZeroPossible { span } => KernelRequirementFailureWire::DivideByZeroPossible { span: *span },
        Live::NegativeShiftCountPossible { span } => {
            KernelRequirementFailureWire::NegativeShiftCountPossible { span: *span }
        }
        Live::TensorEdgePolicyDeferred { span } => {
            KernelRequirementFailureWire::TensorEdgePolicyDeferred { span: *span }
        }
        Live::CheckedStoreLoweringUnsupported { span, width } => {
            KernelRequirementFailureWire::CheckedStoreLoweringUnsupported { span: *span, width: *width }
        }
        Live::SaturatingLoweringDeferred { span, width } => {
            KernelRequirementFailureWire::SaturatingLoweringDeferred { span: *span, width: *width }
        }
    }
}

/// Snapshot discovered contract roles and sort binding sets by definition ID.
/// Missing role options stay absent: the serializer does not rediscover contracts from names.
fn contract_roles_wire(types: &radix_types::TypeTable) -> radix_hir_fhir::ContractRolesWire {
    let sorted = |set: &handroll::FxHashSet<crate::hir::DefId>| {
        let mut defs: Vec<_> = set.iter().copied().collect();
        defs.sort_by_key(|def_id| def_id.0);
        defs
    };
    radix_hir_fhir::ContractRolesWire {
        ordering: types.ordering_contract,
        ordering_bindings: sorted(&types.ordering_contract_bindings),
        closing: types.closing_contract,
        sinking: types.sinking_contract,
        sinking_bindings: sorted(&types.sinking_contract_bindings),
    }
}

/// Serialize runtime shape relations and size bindings while retaining their boundary categories.
/// Top-level lookup rows and proven-index IDs sort by key; relations and binding vectors preserve
/// analysis order. An empty table carries no obligations or proofs, not inferred shape equality.
fn shape_obligations_wire(
    obligations: &crate::semantic::ShapeObligationTable,
) -> radix_hir_fhir::ShapeObligationTableWire {
    use radix_hir_fhir::{
        CallSizeBindingsWire, FunctionSizeBindingsWire, RuntimeSizeBindingWire, ShapeCallObligationsWire,
        ShapeFunctionObligationsWire, ShapeObligationTableWire, ShapeRelationBoundaryWire, ShapeRelationWire,
        ShapeStoreObligationsWire,
    };

    let map_relations = |relations: &[crate::semantic::ShapeRelation]| {
        relations
            .iter()
            .map(|relation| ShapeRelationWire {
                left: relation.left,
                right: relation.right,
                span: relation.span,
                boundary: match relation.boundary {
                    crate::semantic::ShapeRelationBoundary::Call => ShapeRelationBoundaryWire::Call,
                    crate::semantic::ShapeRelationBoundary::FunctionEntry => ShapeRelationBoundaryWire::FunctionEntry,
                    crate::semantic::ShapeRelationBoundary::FunctionReturn => ShapeRelationBoundaryWire::FunctionReturn,
                    crate::semantic::ShapeRelationBoundary::Store => ShapeRelationBoundaryWire::Store,
                },
            })
            .collect()
    };
    let mut calls: Vec<_> = obligations
        .calls
        .iter()
        .map(|(call, relations)| ShapeCallObligationsWire { call: *call, relations: map_relations(relations) })
        .collect();
    calls.sort_by_key(|entry| entry.call.0);
    let mut functions: Vec<_> = obligations
        .functions
        .iter()
        .map(|(function, relations)| ShapeFunctionObligationsWire {
            function: *function,
            relations: map_relations(relations),
        })
        .collect();
    functions.sort_by_key(|entry| entry.function.0);
    let mut stores: Vec<_> = obligations
        .stores
        .iter()
        .map(|(initializer, relations)| ShapeStoreObligationsWire {
            initializer: *initializer,
            relations: map_relations(relations),
        })
        .collect();
    stores.sort_by_key(|entry| entry.initializer.0);
    let mut call_size_bindings: Vec<_> = obligations
        .call_size_bindings
        .iter()
        .map(|(call, bindings)| CallSizeBindingsWire {
            call: *call,
            bindings: bindings
                .iter()
                .map(|binding| RuntimeSizeBindingWire {
                    parameter: binding.parameter,
                    witness: binding.witness,
                    span: binding.span,
                })
                .collect(),
        })
        .collect();
    call_size_bindings.sort_by_key(|entry| entry.call.0);
    let mut function_size_bindings: Vec<_> = obligations
        .function_size_bindings
        .iter()
        .map(|(function, bindings)| FunctionSizeBindingsWire {
            function: *function,
            bindings: bindings
                .iter()
                .map(|binding| RuntimeSizeBindingWire {
                    parameter: binding.parameter,
                    witness: binding.witness,
                    span: binding.span,
                })
                .collect(),
        })
        .collect();
    function_size_bindings.sort_by_key(|entry| entry.function.0);
    let mut proven_indexes: Vec<_> = obligations.proven_indexes.iter().copied().collect();
    proven_indexes.sort_by_key(|access| access.0);
    let mut proven_slices: Vec<_> = obligations.proven_slices.iter().copied().collect();
    proven_slices.sort_by_key(|access| access.0);
    let mut proven_ats: Vec<_> = obligations.proven_ats.iter().copied().collect();
    proven_ats.sort_by_key(|access| access.0);
    let mut suffix_slices: Vec<_> = obligations.suffix_slices.iter().copied().collect();
    suffix_slices.sort_by_key(|access| access.0);
    ShapeObligationTableWire {
        calls,
        call_size_bindings,
        functions,
        stores,
        function_size_bindings,
        proven_indexes,
        proven_slices,
        proven_ats,
        suffix_slices,
    }
}

// ── Provider snapshots retain nested import carriage ──────────────────────

/// Snapshot lane requests and backward identities in definition order.
fn radix_lanes_wire(lanes: &crate::semantic::RadixLaneMetadata) -> Vec<RadixLaneEntryWire> {
    lanes
        .snapshot()
        .into_iter()
        .map(|(def_id, lane, backward)| RadixLaneEntryWire {
            def_id,
            lane: match lane {
                crate::semantic::RadixLane::Air => RadixLaneWire::Air,
                crate::semantic::RadixLane::Mir => RadixLaneWire::Mir,
                crate::semantic::RadixLane::HirDirect => RadixLaneWire::HirDirect,
            },
            backward: backward.map(|backward| RadixBackwardWire {
                companion_name: backward.companion_name,
                companion_def_id: backward.companion_def_id,
                selected_params: backward.selected_params,
                forward_saved: backward
                    .forward_saved
                    .map(|saved| radix_hir_fhir::RadixForwardSavedWire {
                        companion_name: saved.companion_name,
                        companion_def_id: saved.companion_def_id,
                        saves_def_id: saved.saves_def_id,
                        saves_type: saved.saves_type,
                    }),
            }),
        })
        .collect()
}

/// Copy provider carriage by import-path spelling, recursively retaining nested views.
///
/// The `BTreeMap` preserves path-key order. Failure messages remain explicit failure markers, not
/// missing entries or signature-only providers. Provider diagnostics are omitted; successful
/// carriage is expected to contain no errors, and warnings are not persisted as wire facts.
/// Each unit's own arenas and shape/policy tables stay together rather than being remapped into
/// the importer's namespace. Locks are held through nested copying, so callers must avoid cycles
/// and existing guards. A poisoned lock yields its contents rather than a serialization error.
fn provider_units_wire(
    view: &crate::driver::ProviderUnitView,
) -> BTreeMap<String, radix_hir_fhir::ProviderCarriageEntryWire> {
    provider_units_wire_filtered(view, None)
}

fn provider_units_wire_filtered(
    view: &crate::driver::ProviderUnitView,
    omitted_top_level: Option<&BTreeSet<String>>,
) -> BTreeMap<String, radix_hir_fhir::ProviderCarriageEntryWire> {
    view.units
        .iter()
        .filter_map(|(import_path, carried)| {
            let entry = match carried {
                crate::driver::CarriedProviderUnit::Failed { message } => {
                    radix_hir_fhir::ProviderCarriageEntryWire::Failed { message: message.clone() }
                }
                crate::driver::CarriedProviderUnit::Unit(unit) => {
                    if omitted_top_level.is_some_and(|omitted| omitted.contains(import_path)) {
                        return None;
                    }
                    let provider = unit
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    // EDGE: Omission applies strictly to the importer's top-level carried
                    // entries; retained providers keep their full nested graph even when a
                    // nested raw spelling matches an omitted top-level key.
                    let nested = provider_units_wire(&provider.nested);
                    radix_hir_fhir::ProviderCarriageEntryWire::Unit(Box::new(provider_unit_to_wire_with_nested(
                        &provider, nested,
                    )))
                }
            };
            Some((import_path.clone(), entry))
        })
        .collect()
}

fn provider_unit_to_wire_with_nested(
    provider: &crate::driver::ProviderUnit,
    nested: BTreeMap<String, radix_hir_fhir::ProviderCarriageEntryWire>,
) -> radix_hir_fhir::ProviderUnitWire {
    radix_hir_fhir::ProviderUnitWire {
        hir: provider.hir.clone(),
        types: provider.types.snapshot_with_resolved_policies(),
        authored_wide_int: authored_wide_int_wire(&provider.types),
        resolved_generic_calls: provider.types.resolved_generic_calls.clone(),
        conversion_policy_verdicts: radix_hir_fhir::conversion_policy_verdicts(&provider.hir, &provider.types),
        interner: provider.interner.to_string_table(),
        resolver: super::resolver_snapshot::resolver_to_snapshot(&provider.resolver),
        conversation_constructor: provider.resolver.builtin_sermo_def_id(),
        tensor_edge_policies: tensor_edge_policies_wire(&provider.tensor_edge_policies),
        shape_obligations: shape_obligations_wire(&provider.shape_obligations),
        radix_lanes: radix_lanes_wire(&provider.radix_lanes),
        kernel_eligibility: kernel_eligibility_wire(&provider.kernel_eligibility),
        nested,
        local_constant_facts: local_constant_facts_wire(&provider.local_constant_facts),
    }
}

// ── Capability provenance wire conversions ────────────────────────────────

/// Preserve a non-borrow return or a borrow originating from a parameter or another definition.
fn returned_borrow_to_wire(p: crate::semantic::ReturnedBorrowProvenance) -> ReturnedBorrowWire {
    match p {
        crate::semantic::ReturnedBorrowProvenance::None => ReturnedBorrowWire::None,
        crate::semantic::ReturnedBorrowProvenance::Parameter(def_id) => ReturnedBorrowWire::Parameter(def_id),
        crate::semantic::ReturnedBorrowProvenance::Parameters(def_ids) => ReturnedBorrowWire::Parameters(def_ids),
        crate::semantic::ReturnedBorrowProvenance::Definition(def_id) => ReturnedBorrowWire::Definition(def_id),
        crate::semantic::ReturnedBorrowProvenance::Receiver(def_id) => ReturnedBorrowWire::Receiver(def_id),
        crate::semantic::ReturnedBorrowProvenance::ReceiverAndParameters { receiver, parameters } => {
            ReturnedBorrowWire::ReceiverAndParameters { receiver, parameters }
        }
    }
}

/// Copy returned-borrow, region-relation, and last-use facts in the table's iteration order.
/// Embedded definitions and use-site IDs still refer to the same analyzed module.
fn provenance_table_to_wire(table: &crate::semantic::FunctionProvenanceTable) -> FunctionProvenanceTableWire {
    FunctionProvenanceTableWire {
        functions: table
            .iter()
            .map(|row| FunctionProvenanceWire {
                function: row.function,
                returned_borrow: returned_borrow_to_wire(row.returned_borrow.clone()),
                required_regions: row
                    .required_regions
                    .iter()
                    .map(|rel| RegionRelationshipWire { from: rel.from, to: rel.to })
                    .collect(),
                last_uses: row
                    .last_uses
                    .iter()
                    .map(|fact| LastUseWire { borrower: fact.borrower, site: fact.site })
                    .collect(),
            })
            .collect(),
    }
}

// ── Wire-conversion helpers ───────────────────────────────────────────────

/// Carry the captured definition and its already-computed strongest access demand.
fn capture_fact_to_wire(fact: &crate::semantic::CaptureFact) -> CaptureFactWire {
    CaptureFactWire {
        def_id: fact.def_id,
        mode: match fact.mode {
            crate::semantic::CaptureMode::Read => CaptureModeWire::Read,
            crate::semantic::CaptureMode::Mutate => CaptureModeWire::Mutate,
            crate::semantic::CaptureMode::Consume => CaptureModeWire::Consume,
        },
    }
}

/// Copy one effect/capture row without recomputing transitive failure or closure capture demands.
/// Sort map/set-derived rows by definition; absent error types stay absent.
fn function_fact_to_wire(fact: &crate::semantic::FunctionFact) -> FunctionFactWire {
    let mut call_edges: Vec<_> = fact.call_edges.iter().copied().collect();
    call_edges.sort_unstable_by_key(|id| id.0);
    let mut captures: Vec<_> = fact.captures.iter().map(capture_fact_to_wire).collect();
    captures.sort_by_key(|capture| capture.def_id.0);
    let mut param_modes: Vec<_> = fact.param_modes.iter().map(|(k, v)| (*k, *v)).collect();
    param_modes.sort_unstable_by_key(|(id, _)| id.0);
    FunctionFactWire {
        has_direct_failure: fact.direct_failure,
        may_fail: fact.may_fail,
        is_async: fact.is_async,
        is_generator: fact.is_generator,
        requires_await: fact.requires_await,
        call_edges,
        captures,
        param_modes,
        err_ty: fact.err_ty,
    }
}

/// Keep definition-keyed rows separate from the optional synthetic entry row.
/// Definition-keyed rows are sorted; an absent entry is not synthesized.
fn function_fact_table_to_wire(ft: &crate::semantic::FunctionFactTable) -> FunctionFactTableWire {
    let mut entries: Vec<_> = ft
        .iter()
        .map(|(def_id, fact)| (def_id, function_fact_to_wire(fact)))
        .collect();
    entries.sort_unstable_by_key(|(id, _)| id.0);
    FunctionFactTableWire { entries, entry: ft.entry.as_ref().map(function_fact_to_wire) }
}

/// Preserve local versus portable import keys and the recorded use category and enclosing owner.
/// No path resolution or provider loading is performed to reinterpret these identities.
fn resolved_use_to_wire(u: &crate::semantic::ResolvedUse) -> ResolvedUseWire {
    ResolvedUseWire {
        key: match &u.key {
            crate::semantic::ResolvedUseKey::Local(def_id) => ResolvedUseKeyWire::Local(*def_id),
            crate::semantic::ResolvedUseKey::Portable(s) => ResolvedUseKeyWire::Portable(s.clone()),
        },
        kind: match u.kind {
            crate::semantic::ResolvedUseKind::Path => ResolvedUseKindWire::Path,
            crate::semantic::ResolvedUseKind::Call => ResolvedUseKindWire::Call,
            crate::semantic::ResolvedUseKind::MethodCall => ResolvedUseKindWire::MethodCall,
            crate::semantic::ResolvedUseKind::TypeRef => ResolvedUseKindWire::TypeRef,
            crate::semantic::ResolvedUseKind::ImportBinding => ResolvedUseKindWire::ImportBinding,
        },
        enclosing: u.enclosing,
        local: u.local,
    }
}

/// Retain the analyzed kernel builtin identity rather than parsing its authored annotation again.
fn gpu_builtin_to_wire(b: radix_types::MirKernelBuiltin) -> GpuBuiltinWire {
    match b {
        radix_types::MirKernelBuiltin::GlobalInvocationX => GpuBuiltinWire::GlobalInvocationX,
        radix_types::MirKernelBuiltin::GlobalInvocationY => GpuBuiltinWire::GlobalInvocationY,
        radix_types::MirKernelBuiltin::GlobalInvocationZ => GpuBuiltinWire::GlobalInvocationZ,
        radix_types::MirKernelBuiltin::GlobalInvocationId => GpuBuiltinWire::GlobalInvocationId,
        radix_types::MirKernelBuiltin::WorkgroupIdX => GpuBuiltinWire::WorkgroupIdX,
        radix_types::MirKernelBuiltin::WorkgroupIdY => GpuBuiltinWire::WorkgroupIdY,
        radix_types::MirKernelBuiltin::WorkgroupIdZ => GpuBuiltinWire::WorkgroupIdZ,
        radix_types::MirKernelBuiltin::WorkgroupId => GpuBuiltinWire::WorkgroupId,
        radix_types::MirKernelBuiltin::LocalInvocationIdX => GpuBuiltinWire::LocalInvocationIdX,
        radix_types::MirKernelBuiltin::LocalInvocationIdY => GpuBuiltinWire::LocalInvocationIdY,
        radix_types::MirKernelBuiltin::LocalInvocationIdZ => GpuBuiltinWire::LocalInvocationIdZ,
        radix_types::MirKernelBuiltin::LocalInvocationId => GpuBuiltinWire::LocalInvocationId,
        radix_types::MirKernelBuiltin::WorkgroupSizeX => GpuBuiltinWire::WorkgroupSizeX,
        radix_types::MirKernelBuiltin::WorkgroupSizeY => GpuBuiltinWire::WorkgroupSizeY,
        radix_types::MirKernelBuiltin::WorkgroupSizeZ => GpuBuiltinWire::WorkgroupSizeZ,
    }
}

// ── Analyzed CLI schema to wire records ───────────────────────────────────

/// Preserve the analyzed CLI value category; this does not parse an argument or check a default.
fn cli_type_wire(ty: &crate::cli::CliType) -> CliTypeWire {
    match ty {
        crate::cli::CliType::Text => CliTypeWire::Textus,
        crate::cli::CliType::Int => CliTypeWire::Numerus,
        crate::cli::CliType::Float => CliTypeWire::Fractus,
        crate::cli::CliType::Bool => CliTypeWire::Bivalens,
        crate::cli::CliType::Bytes => CliTypeWire::Octeti,
        crate::cli::CliType::Unknown => CliTypeWire::Ignotum,
        crate::cli::CliType::TextList => CliTypeWire::ListaTextus,
        crate::cli::CliType::IntList => CliTypeWire::ListaNumerus,
    }
}

/// Copy literal defaults and retained expression text without evaluating expression defaults.
fn cli_default_wire(d: &crate::cli::CliDefault) -> CliDefaultWire {
    match d {
        crate::cli::CliDefault::Text(s) => CliDefaultWire::Text(s.clone()),
        crate::cli::CliDefault::Integer(i) => CliDefaultWire::Integer(*i),
        crate::cli::CliDefault::Float(f) => CliDefaultWire::Float(*f),
        crate::cli::CliDefault::Bool(b) => CliDefaultWire::Bool(*b),
        crate::cli::CliDefault::Nil => CliDefaultWire::Nil,
        crate::cli::CliDefault::Expr(s) => CliDefaultWire::Expr(s.clone()),
    }
}

/// Preserve fixed, binding-based, field-based, and unsupported exit policies distinctly.
/// `Unsupported` remains explicit rather than being replaced by a successful default exit code.
fn cli_exit_wire(e: &crate::cli::CliExit) -> CliExitWire {
    match e {
        crate::cli::CliExit::Fixed(v) => CliExitWire::Fixed(*v),
        crate::cli::CliExit::Binding(s) => CliExitWire::Binding(s.clone()),
        crate::cli::CliExit::Field { object, field } => {
            CliExitWire::Field { object: object.clone(), field: field.clone() }
        }
        crate::cli::CliExit::Unsupported => CliExitWire::Unsupported,
    }
}

/// Copy an option's binding identity, spellings, flag posture, and optional default.
/// `None` remains no recorded default; the wire adapter does not choose one from the value type.
fn cli_option_wire(o: &crate::cli::CliOption) -> CliOptionWire {
    CliOptionWire {
        binding: o.binding.clone(),
        binding_symbol: o.binding_symbol,
        ty: cli_type_wire(&o.ty),
        short: o.short.clone(),
        long: o.long.clone(),
        description: o.description.clone(),
        global: o.global,
        default: o.default.as_ref().map(cli_default_wire),
        is_flag: o.flag,
    }
}

/// Copy one positional operand, retaining rest/global posture and absent defaults.
fn cli_operand_wire(o: &crate::cli::CliOperand) -> CliOperandWire {
    CliOperandWire {
        binding: o.binding.clone(),
        binding_symbol: o.binding_symbol,
        ty: cli_type_wire(&o.ty),
        is_rest: o.rest,
        description: o.description.clone(),
        global: o.global,
        default: o.default.as_ref().map(cli_default_wire),
    }
}

/// Keep a subcommand's path, callable identity, aliases, options, and operands in analyzed order.
/// Interned symbols remain references into the accompanying interner snapshot.
fn cli_command_wire(c: &crate::cli::CliCommand) -> CliCommandWire {
    CliCommandWire {
        path: c.path.clone(),
        module_path: c.module_path.clone(),
        function: c.function.clone(),
        function_symbol: c.function_symbol,
        args_binding: c.args_binding.clone(),
        aliases: c.aliases.clone(),
        description: c.description.clone(),
        options: c.options.iter().map(cli_option_wire).collect(),
        operands: c.operands.iter().map(cli_operand_wire).collect(),
    }
}

/// Preserve non-CLI, single-command, and subcommand modes without inferring mode from list sizes.
fn cli_mode_wire(m: crate::cli::CliMode) -> CliModeWire {
    match m {
        crate::cli::CliMode::NotCli => CliModeWire::NotCli,
        crate::cli::CliMode::SingleCommand => CliModeWire::SingleCommand,
        crate::cli::CliMode::Subcommand => CliModeWire::Subcommand,
    }
}

/// Copy the analyzed CLI schema; this is metadata, not a generated argument-parser entry point.
/// Option/operand/command order and empty collections survive unchanged. An absent exit policy
/// stays absent rather than acquiring a target-specific fallback during artifact construction.
fn cli_program_wire(p: &crate::cli::CliProgram) -> CliProgramWire {
    CliProgramWire {
        name: p.name.clone(),
        entry_args: p.entry_args.clone(),
        mode: cli_mode_wire(p.mode),
        version: p.version.clone(),
        description: p.description.clone(),
        global_options: p.global_options.iter().map(cli_option_wire).collect(),
        global_operands: p.global_operands.iter().map(cli_operand_wire).collect(),
        options: p.options.iter().map(cli_option_wire).collect(),
        operands: p.operands.iter().map(cli_operand_wire).collect(),
        commands: p.commands.iter().map(cli_command_wire).collect(),
        exit: p.exit.as_ref().map(cli_exit_wire),
    }
}

#[cfg(test)]
#[path = "serialize_test.rs"]
mod tests;

/// Carry each marked local's admission fact with its own definition identities.
fn local_constant_facts_wire(
    facts: &[crate::semantic::passes::local_constants::LocalConstantFact],
) -> Vec<radix_hir_fhir::LocalConstantFactWire> {
    facts
        .iter()
        .map(|fact| radix_hir_fhir::LocalConstantFactWire {
            owner: fact.owner,
            local: fact.local,
            dependencies: fact.dependencies.clone(),
            deferred: fact.deferred,
        })
        .collect()
}

/// Carry eligibility status, dependencies, and structured refusal reasons sorted by function ID.
/// Diagnostic reasons keep code, issue, span, and arguments, never localized rendered text.
/// Empty or unproven rows are not promoted to proof of eligibility; no analysis runs here.
pub(crate) fn kernel_eligibility_wire(
    report: &crate::semantic::passes::kernel_eligibility::KernelEligibilityReport,
) -> radix_hir_fhir::KernelEligibilityWire {
    use crate::semantic::passes::kernel_eligibility::{EligibilityReason as R, EligibilityStatus as S};
    use radix_hir_fhir::{EligibilityReasonWire as W, EligibilityStatusWire as T};
    let mut functions: Vec<_> = report
        .functions
        .iter()
        .map(|(id, row)| {
            let status = match row.status {
                S::Proven => T::Proven,
                S::Conditional => T::Conditional,
                S::Rejected => T::Rejected,
                S::Unproven => T::Unproven,
            };
            let reasons = row
                .reasons
                .iter()
                .map(|reason| match reason {
                    R::Legality(error) => W::Legality(radix_hir_fhir::EligibilityDiagnosticWire {
                        code: error.code.clone(),
                        issue: error.issue.clone(),
                        span: error.span,
                        args: error.args.clone(),
                    }),
                    R::MissingBody => W::MissingBody,
                    R::MissingAnalysis => W::MissingAnalysis,
                    R::UnresolvedDependency(id) => W::UnresolvedDependency(*id),
                    R::Generic => W::Generic,
                    R::OutsideSupportedSubset(span) => W::OutsideSupportedSubset(*span),
                    R::UnknownCall(span) => W::UnknownCall(*span),
                    R::Recursion => W::Recursion,
                    R::Dependency(id) => W::Dependency(*id),
                })
                .collect();
            (
                *id,
                radix_hir_fhir::FunctionEligibilityWire { status, reasons, dependencies: row.dependencies.clone() },
            )
        })
        .collect();
    functions.sort_unstable_by_key(|(id, _)| id.0);
    radix_hir_fhir::KernelEligibilityWire { functions }
}

#[cfg(test)]
#[path = "serialize_facts_test.rs"]
mod facts_test;
#[cfg(test)]
#[path = "serialize_implied_zero_test.rs"]
mod implied_zero_test;
