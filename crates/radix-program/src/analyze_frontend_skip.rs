//! Summary-backed incremental package analysis skipping frontend semantic analysis for
//! eligible unchanged declaration-only callers (F2, #339).
//!
//! Only freshly analyzed modules carry a real [`AnalyzedProgramNode`] / `AnalyzedModule`.
//! Skipped modules carry a [`SkippedProgramNode`] holding verified `#333`–`#336` evidence,
//! `#338` transport reuse evidence, and a pinned manifest artifact handle — never a placeholder
//! `AnalyzedModule`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use radix_module::diagnostics::{Diagnostic, DiagnosticConvert};
use radix_module::driver::{AnalyzedModule, Session};
use radix_module::file_interface::{DeviceSourceBodies, FileInterface};
use radix_module::hir::visit::{HirVisitor, walk_object_field};
use radix_module::hir::{HirModule, HirObjectField, HirObjectKey};

use super::{
    AnalysisSeams, AnalyzeRequest, AnalyzedProgram, AnalyzedProgramNode, Config, ModuleGraph,
    ModuleId, ModuleImportContract, PackageFile, PackageKernelTemplateAdmissions, SourceSelection,
    VisibilityTier, analysis_source_for_file, analyze_source_with_kernel_template_admissions,
    apply_import_base_override, attach_library_provenance_with_links, build_module_graph,
    build_mount_plan, effective_package_config, file_interfaces_for_file,
    load_package_with_session, manifest_path_for_spec, namespace_declarations_for_file,
    namespace_exports_for_file, namespace_seams_for_file, package_analysis_order,
    package_import_identities_for_file, package_root_for_input, phase_counts,
    program_declaration_surface, program_export_surface, program_route_table,
    provider_carriage_for_file, read_manifest, resolve_scoped_deprecations,
};
use crate::LibraryImportBinding;
use crate::discovery::PackageSpec;
use crate::ir_cache::{
    DeclarationSummary, FrontendSkipBaseline, FrontendSkipLibraryFacts, FrontendSkipMissReason,
    FrontendSkipModuleEvidence, ImportContractCaptureContext, LiveProviderRequirement,
    LogicalModuleId, ModuleArtifactRecord, ModuleRouteFacts, ModuleTemplateDeps, NormaIdentity,
    ObservedImport, PackageCheckSummary, PackageInputFingerprint, PackageInstanceId,
    PackageTemplateDeps, PersistedProviderBinding, ResolvedImportContract, RouteModuleOrigin,
    Sha256Hex, TemplateReuseVerdict, TransportReuseEvidence, check_evidence_eligible,
    check_evidence_eligible_with_template_deps, check_import_contract_eligible,
    check_library_summary_eligible_with_template_deps, check_package_routes_for_non_device_skip,
    check_package_routes_for_non_device_skip_with_template_deps,
    check_summary_eligible_for_non_device_skip, compute_non_device_semantic_digest,
    compute_non_device_semantic_digest_with_template_deps, evaluate_package_template_reuse,
    has_hir_comptime_or_kernel, has_hir_param_defaults, logical_module_id_for_source,
    project_template_deps_for_incremental, summary_has_generic_or_default,
    validate_external_inputs_unchanged,
};
use crate::library::{
    LibraryInterfaceCache, LibraryResolver, library_cached_analysis, library_cached_file_interface,
};
use crate::paths::normalize_path;
use crate::route_table::RouteTable;

/// One unchanged package module skipped without running frontend semantic analysis (F2, #339).
///
/// Intentionally carries NO `AnalyzedModule`. Downstream transport staging forwards its verified
/// cached `.fab` blob directly from the pinned generation alongside freshly computed `package.json`
/// metadata and link edges.
pub struct SkippedProgramNode {
    /// Absolute normalized path of the module on disk.
    pub path: PathBuf,
    /// Normalized package-relative POSIX source path.
    pub source_path: String,
    /// Package module identity segments.
    pub module_segments: Vec<String>,
    /// Whether this module is the package entry module.
    pub is_entry: bool,
    /// Sorted public export names verified against baseline.
    pub export_names: Vec<String>,
    /// Expanded library import bindings resolved from the live graph.
    pub expanded_library_imports: Vec<LibraryImportBinding>,
    /// Verified `#333`–`#336` frontend-skip evidence carried forward on publish.
    pub evidence: FrontendSkipModuleEvidence,
    /// Verified `#338` transport reuse evidence carried forward on publish.
    pub transport_reuse: TransportReuseEvidence,
    /// Manifest artifact record handle for reading the verified cached `.fab` blob.
    pub artifact: ModuleArtifactRecord,
}

/// One node in an [`IncrementalPackageProgram`]: freshly analyzed, summary-skipped, or lazily
/// reloaded from its verified cached `.fab` blob (`#344`).
pub enum IncrementalPackageNode {
    /// Freshly analyzed module carrying a real [`AnalyzedModule`].
    Analyzed(Box<AnalyzedProgramNode>),
    /// Unchanged module satisfied by verified summaries and a cached transport blob handle
    /// (zero frontend analysis and zero HIR decode).
    Skipped(Box<SkippedProgramNode>),
    /// Unchanged module lazily reloaded via `#343` F5 / `#341` F4 solely because a freshly
    /// analyzed consumer demanded its live `FileInterface` / `ProviderUnit` handle.
    ///
    /// Its verified cached `.fab` bytes are still forwarded unchanged in transport staging
    /// (never re-encoded).
    ReloadedLazy(Box<SkippedProgramNode>),
}

/// Result of a successful summary-backed incremental package analysis (F2, #339; F6, #344).
pub struct IncrementalPackageProgram {
    /// Discovered package specification.
    pub spec: PackageSpec,
    /// Package entry module ID, if any.
    pub entry: Option<ModuleId>,
    /// All package nodes indexed by [`ModuleId`].
    pub nodes: BTreeMap<ModuleId, IncrementalPackageNode>,
    /// Live resolved module import graph.
    pub imports: ModuleGraph,
    /// Package-wide route table verified via `check_package_routes_from_summaries`.
    pub routes: RouteTable,
    /// Diagnostics (always empty on successful incremental skips).
    pub diagnostics: Vec<Diagnostic>,
    /// Active library resolver.
    pub library_resolver: LibraryResolver,
    /// Active library interface cache.
    pub library_cache: LibraryInterfaceCache,
    /// Number of local modules freshly analyzed in this run.
    pub fresh_count: usize,
    /// Number of local modules skipped without frontend semantic analysis or HIR decode.
    pub skipped_count: usize,
    /// Number of unchanged local modules lazily reloaded from validated cached HIR blobs (`#344`).
    pub reloaded_lazy_count: usize,
    /// Freshly captured `#339` evidence for every freshly analyzed local module.
    pub fresh_evidence: BTreeMap<PathBuf, FrontendSkipModuleEvidence>,
    /// Verified library route facts and summaries for publishing the new generation.
    pub library_facts: FrontendSkipLibraryFacts,
    /// Updated G2 template/field-walk/default dependency snapshot when active (`#346`, `#602`).
    pub template_deps: Option<PackageTemplateDeps>,
}

/// Outcome of attempting summary-backed incremental package analysis.
pub enum FrontendSkipAttempt {
    /// At least one unchanged module skipped frontend semantic analysis and every safety check
    /// passed.
    Incremental(Box<IncrementalPackageProgram>),
    /// Fail-closed fallback: run full `analyze_package_retaining_library_cache` instead.
    Fallback {
        /// Structured reason why incremental skipping was refused.
        reason: FrontendSkipMissReason,
    },
}

/// Captured cold-path `#339` evidence attached to a successful warning-free cold package analysis.
#[derive(Debug, Clone)]
pub struct CapturedFrontendSkipPackage {
    /// Per-local-source `#339` evidence keyed by normalized package-relative source path.
    pub modules: BTreeMap<String, FrontendSkipModuleEvidence>,
    /// Deduplicated library route facts and declaration summaries.
    pub library_facts: FrontendSkipLibraryFacts,
}

fn reject_provider_views(
    providers: &radix_module::driver::ProviderUnitView,
    target: radix_module::codegen::Target,
) -> Result<(), Diagnostic> {
    for (import_path, carried) in providers.iter() {
        if let Some(provider) = carried.lock_unit() {
            if let Some(error) = provider
                .view_requirements()
                .refusal_errors(target)
                .into_iter()
                .next()
            {
                return Err(Diagnostic::from_semantic_error(import_path, "", &error));
            }
            reject_provider_views(&provider.nested, target)?;
        }
    }
    Ok(())
}

pub(super) fn reject_own_views(
    path: &Path,
    analysis: &AnalyzedModule,
    target: &str,
) -> Result<(), Diagnostic> {
    let Some(consumer_target) = radix_module::codegen::Target::from_spelling(target) else {
        return Ok(());
    };
    if radix_module::driver::keeps_authored_form(consumer_target) {
        return Ok(());
    }
    if let Some(error) = analysis
        .view_requirements()
        .refusal_errors(consumer_target)
        .into_iter()
        .next()
    {
        return Err(Diagnostic::from_semantic_error(
            &path.display().to_string(),
            "",
            &error,
        ));
    }
    Ok(())
}

pub(super) fn reject_carried_provider_views(
    analysis: &AnalyzedModule,
    target: &str,
) -> Result<(), Diagnostic> {
    let Some(consumer_target) = radix_module::codegen::Target::from_spelling(target) else {
        return Ok(());
    };
    if radix_module::driver::keeps_authored_form(consumer_target) {
        return Ok(());
    }
    reject_provider_views(&analysis.provider_units, consumer_target)
}

fn reject_unsupported_views(
    path: &Path,
    analysis: &AnalyzedModule,
    target: &str,
) -> Result<(), Diagnostic> {
    reject_own_views(path, analysis, target)?;
    reject_carried_provider_views(analysis, target)
}

fn function_space_refusal(
    path: &str,
    hir: &radix_module::hir::HirModule,
    types: &radix_types::TypeTable,
    target: &str,
    plugin: &str,
) -> Option<Diagnostic> {
    let span = radix_codegen_shared::function_space_use_in_hir(hir, types)?;
    Some(
        Diagnostic::codegen_error(&format!(
            "finite function-space values and queries are not supported on the {target} target"
        ))
        .with_bridged_id(radix_module::diagnostics::DiagnosticId::CodegenUnsupportedNotYet)
        .with_arg("issue", "function_space_target_unsupported_not_yet")
        .with_arg("target", target)
        .with_arg("plugin", plugin)
        .with_file(path.to_owned())
        .with_span(span),
    )
}

fn reject_provider_function_spaces(
    providers: &radix_module::driver::ProviderUnitView,
    target: &str,
    plugin: &str,
) -> Result<(), Diagnostic> {
    for (path, carried) in providers.iter() {
        if let Some(provider) = carried.lock_unit() {
            if let Some(error) =
                function_space_refusal(path, &provider.hir, &provider.types, target, plugin)
            {
                return Err(error);
            }
            reject_provider_function_spaces(&provider.nested, target, plugin)?;
        }
    }
    Ok(())
}

pub(super) fn reject_function_spaces(
    path: &Path,
    analysis: &AnalyzedModule,
    target: &str,
    plugin: &str,
) -> Result<(), Diagnostic> {
    if !matches!(target, "c" | "go" | "python" | "rust" | "swift" | "ts") {
        return Ok(());
    }
    if let Some(error) = function_space_refusal(
        &path.display().to_string(),
        &analysis.hir,
        &analysis.types,
        target,
        plugin,
    ) {
        return Err(error);
    }
    reject_provider_function_spaces(&analysis.provider_units, target, plugin)
}

/// Run external-emitter preflight checks on a single freshly analyzed module node.
///
/// # Errors
///
/// Returns a named codegen diagnostic when the target rejects a construct, slice view, or unbounded integer.
pub fn preflight_external_emitter_node(
    path: &Path,
    analysis: &AnalyzedModule,
    target: &str,
    plugin: &str,
) -> Result<(), Diagnostic> {
    reject_unsupported_views(path, analysis, target)?;
    reject_function_spaces(path, analysis, target, plugin)?;
    if target == "rust" {
        use radix_module::hir::visit::HirVisitor;
        let mut scan = super::RustEmitterCapabilityScan { found: None };
        scan.visit_program(&analysis.hir);
        if let Some((issue, span)) = scan.found {
            return Err(Diagnostic::codegen_error(issue)
                .with_bridged_id(radix_module::diagnostics::DiagnosticId::CodegenUnsupportedNotYet)
                .with_arg("issue", issue)
                .with_file(path.display().to_string())
                .with_span(span));
        }
    }
    if let Err(error) =
        radix_codegen_shared::unbounded_gate::reject_unbounded_integer_for_plugin_with_device_scan(
            &analysis.types,
            target,
            plugin,
            || device_unit_names_inf_cross_module(analysis),
        )
    {
        return Err(Diagnostic::codegen_error(&error.message)
            .with_file(path.display().to_string())
            .with_args(error.args));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum DeviceModuleKey {
    Provider(usize),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum DeviceProviderSeed {
    /// Any top-level item matching `name` (function, const, struct, enum, interface, alias, variant).
    Item(String),
    /// A nominal declaration matching `(kind, name)` without entering struct methods.
    Nominal(radix_module::file_interface::InterfaceNominalKind, String),
    /// Method `method` declared on `struct_name`.
    Method { struct_name: String, method: String },
}

enum DeferredSeedTarget {
    Direct(DeviceModuleKey),
    Identity(radix_module::file_interface::InterfaceLibraryIdentity),
}

struct ModuleImportIndex {
    selective_items: std::collections::HashMap<radix_module::hir::DefId, (String, String)>,
    namespace_items: std::collections::HashMap<radix_module::hir::DefId, (String, String)>,
    import_paths: Vec<(String, String)>,
}

impl ModuleImportIndex {
    fn from_hir(hir: &HirModule, interner: &radix_module::lexer::Interner) -> Self {
        use radix_module::hir::HirItemKind;
        let mut selective_items = std::collections::HashMap::new();
        let mut namespace_items = std::collections::HashMap::new();
        let mut import_paths = Vec::new();
        for item in &hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            if import.target.is_some() {
                continue;
            }
            let import_path = interner.resolve(import.path).to_owned();
            if import.selective {
                import_paths.push((import_path.clone(), import_path.clone()));
                for member in &import.items {
                    let exported = interner.resolve(member.name).to_owned();
                    selective_items.insert(member.def_id, (import_path.clone(), exported));
                }
            } else {
                for binding in &import.items {
                    let local = interner
                        .resolve(binding.alias.unwrap_or(binding.name))
                        .to_owned();
                    import_paths.push((local.clone(), import_path.clone()));
                    namespace_items.insert(binding.def_id, (import_path.clone(), local));
                }
            }
        }
        Self {
            selective_items,
            namespace_items,
            import_paths,
        }
    }
}

fn register_provider(
    carried: &radix_module::driver::CarriedProviderUnit,
    providers_by_key: &mut std::collections::HashMap<
        usize,
        radix_module::driver::CarriedProviderUnit,
    >,
) -> Option<DeviceModuleKey> {
    let radix_module::driver::CarriedProviderUnit::Unit(arc) = carried else {
        return None;
    };
    let ptr = std::sync::Arc::as_ptr(arc) as usize;
    providers_by_key
        .entry(ptr)
        .or_insert_with(|| carried.clone());
    Some(DeviceModuleKey::Provider(ptr))
}

fn record_module_provider_identities(
    hir: &HirModule,
    interner: &radix_module::lexer::Interner,
    resolver: &radix_module::semantic::Resolver,
    providers: &radix_module::driver::ProviderUnitView,
    providers_by_key: &mut std::collections::HashMap<
        usize,
        radix_module::driver::CarriedProviderUnit,
    >,
    identity_to_provider: &mut std::collections::HashMap<
        radix_module::file_interface::InterfaceLibraryIdentity,
        DeviceModuleKey,
    >,
) {
    let index = ModuleImportIndex::from_hir(hir, interner);
    for (resolver_key, import_path) in index.import_paths {
        let Some(sym) = interner.lookup(&resolver_key) else {
            continue;
        };
        let Some(identity) = resolver.namespace_file_identity(sym) else {
            continue;
        };
        let Some(carried) = providers.get(&import_path) else {
            continue;
        };
        if let Some(key) = register_provider(carried, providers_by_key) {
            identity_to_provider.entry(identity.clone()).or_insert(key);
        }
    }
}

fn build_identity_to_provider_map(
    analysis: &AnalyzedModule,
    providers_by_key: &mut std::collections::HashMap<
        usize,
        radix_module::driver::CarriedProviderUnit,
    >,
) -> std::collections::HashMap<
    radix_module::file_interface::InterfaceLibraryIdentity,
    DeviceModuleKey,
> {
    let mut identity_to_provider = std::collections::HashMap::new();
    let mut queue = std::collections::VecDeque::new();
    let mut seen_ptrs = std::collections::HashSet::new();

    record_module_provider_identities(
        &analysis.hir,
        &analysis.interner,
        &analysis.resolver,
        &analysis.provider_units,
        providers_by_key,
        &mut identity_to_provider,
    );
    for (_, carried) in analysis.provider_units.iter() {
        if let Some(DeviceModuleKey::Provider(ptr)) = register_provider(carried, providers_by_key)
            && seen_ptrs.insert(ptr)
        {
            queue.push_back(ptr);
        }
    }

    while let Some(ptr) = queue.pop_front() {
        let Some(carried) = providers_by_key.get(&ptr).cloned() else {
            continue;
        };
        let Some(guard) = carried.lock_unit() else {
            continue;
        };
        record_module_provider_identities(
            &guard.hir,
            &guard.interner,
            &guard.resolver,
            &guard.nested,
            providers_by_key,
            &mut identity_to_provider,
        );
        for (_, nested) in guard.nested.iter() {
            if let Some(DeviceModuleKey::Provider(nested_ptr)) =
                register_provider(nested, providers_by_key)
                && seen_ptrs.insert(nested_ptr)
            {
                queue.push_back(nested_ptr);
            }
        }
    }

    identity_to_provider
}

fn resolve_provider_seed_defs(
    hir: &HirModule,
    interner: &radix_module::lexer::Interner,
    seeds: &[DeviceProviderSeed],
) -> Vec<radix_module::hir::DefId> {
    use radix_module::file_interface::InterfaceNominalKind;
    use radix_module::hir::HirItemKind;

    let mut defs = Vec::new();
    for seed in seeds {
        match seed {
            DeviceProviderSeed::Item(name) => {
                for item in &hir.items {
                    match &item.kind {
                        HirItemKind::Function(func) if interner.resolve(func.name) == name => {
                            defs.push(item.def_id);
                        }
                        HirItemKind::Struct(strukt) if interner.resolve(strukt.name) == name => {
                            defs.push(item.def_id);
                        }
                        HirItemKind::Enum(enum_item) => {
                            if interner.resolve(enum_item.name) == name
                                || enum_item
                                    .variants
                                    .iter()
                                    .any(|v| interner.resolve(v.name) == name)
                            {
                                defs.push(item.def_id);
                            }
                        }
                        HirItemKind::Interface(interface)
                            if interner.resolve(interface.name) == name =>
                        {
                            defs.push(item.def_id);
                        }
                        HirItemKind::TypeAlias(alias) if interner.resolve(alias.name) == name => {
                            defs.push(item.def_id);
                        }
                        HirItemKind::Constant(constant)
                            if interner.resolve(constant.name) == name =>
                        {
                            defs.push(item.def_id);
                        }
                        _ => {}
                    }
                }
            }
            DeviceProviderSeed::Nominal(kind, name) => {
                for item in &hir.items {
                    let matched = match (kind, &item.kind) {
                        (InterfaceNominalKind::Struct, HirItemKind::Struct(strukt)) => {
                            interner.resolve(strukt.name) == name
                        }
                        (InterfaceNominalKind::Enum, HirItemKind::Enum(enum_item)) => {
                            interner.resolve(enum_item.name) == name
                        }
                        (InterfaceNominalKind::Interface, HirItemKind::Interface(interface)) => {
                            interner.resolve(interface.name) == name
                        }
                        _ => false,
                    };
                    if matched {
                        defs.push(item.def_id);
                    }
                }
            }
            DeviceProviderSeed::Method {
                struct_name,
                method,
            } => {
                for item in &hir.items {
                    let HirItemKind::Struct(strukt) = &item.kind else {
                        continue;
                    };
                    if interner.resolve(strukt.name) != struct_name {
                        continue;
                    }
                    for m in &strukt.methods {
                        if interner.resolve(m.func.name) == method {
                            defs.push(m.def_id);
                        }
                    }
                }
            }
        }
    }
    defs
}

fn collect_external_requests(
    hir: &HirModule,
    types: &radix_module::semantic::TypeTable,
    interner: &radix_module::lexer::Interner,
    resolver: &radix_module::semantic::Resolver,
    providers: &radix_module::driver::ProviderUnitView,
    providers_by_key: &mut std::collections::HashMap<
        usize,
        radix_module::driver::CarriedProviderUnit,
    >,
    externals: &radix_codegen_shared::unbounded_gate::DeviceUnitExternals,
) -> Vec<(DeferredSeedTarget, DeviceProviderSeed)> {
    use radix_codegen_shared::unbounded_gate::collect_receiver_struct_defs;
    use radix_module::file_interface::InterfaceNominalKind;

    let mut out = Vec::new();
    if externals.defs.is_empty()
        && externals.method_calls.is_empty()
        && externals.member_refs.is_empty()
    {
        return out;
    }

    let import_index = ModuleImportIndex::from_hir(hir, interner);
    let nominal_by_def: std::collections::HashMap<_, _> = resolver
        .imported_nominal_identities()
        .map(|(def_id, kind, identity, name_sym)| {
            (
                def_id,
                (
                    kind,
                    identity.clone(),
                    interner.resolve(name_sym).to_owned(),
                ),
            )
        })
        .collect();

    for def_id in &externals.defs {
        if let Some((import_path, exported)) = import_index.selective_items.get(def_id) {
            if let Some(carried) = providers.get(import_path)
                && let Some(key) = register_provider(carried, providers_by_key)
            {
                out.push((
                    DeferredSeedTarget::Direct(key),
                    DeviceProviderSeed::Item(exported.clone()),
                ));
            }
        } else if import_index.namespace_items.contains_key(def_id) {
            continue;
        } else if let Some((kind, identity, name)) = nominal_by_def.get(def_id) {
            out.push((
                DeferredSeedTarget::Identity(identity.clone()),
                DeviceProviderSeed::Nominal(*kind, name.clone()),
            ));
        }
    }

    for (owner, member_sym) in &externals.member_refs {
        if let Some((import_path, _)) = import_index.namespace_items.get(owner)
            && let Some(carried) = providers.get(import_path)
            && let Some(key) = register_provider(carried, providers_by_key)
        {
            out.push((
                DeferredSeedTarget::Direct(key),
                DeviceProviderSeed::Item(interner.resolve(*member_sym).to_owned()),
            ));
        }
    }

    let push_all_imported_structs = |out: &mut Vec<(DeferredSeedTarget, DeviceProviderSeed)>,
                                     method: &str| {
        for (kind, identity, name) in nominal_by_def.values() {
            if *kind == InterfaceNominalKind::Struct {
                out.push((
                    DeferredSeedTarget::Identity(identity.clone()),
                    DeviceProviderSeed::Method {
                        struct_name: name.clone(),
                        method: method.to_owned(),
                    },
                ));
            }
        }
    };

    for (receiver_ty, path_owner, method_sym) in &externals.method_calls {
        let method = interner.resolve(*method_sym);
        if let Some(owner) = path_owner {
            if let Some((import_path, _)) = import_index.namespace_items.get(owner) {
                if let Some(carried) = providers.get(import_path)
                    && let Some(key) = register_provider(carried, providers_by_key)
                {
                    out.push((
                        DeferredSeedTarget::Direct(key),
                        DeviceProviderSeed::Item(method.to_owned()),
                    ));
                }
                continue;
            }
            if let Some((InterfaceNominalKind::Struct, identity, struct_name)) =
                nominal_by_def.get(owner)
            {
                out.push((
                    DeferredSeedTarget::Identity(identity.clone()),
                    DeviceProviderSeed::Method {
                        struct_name: struct_name.clone(),
                        method: method.to_owned(),
                    },
                ));
                continue;
            }
        }

        if let Some(ty) = receiver_ty {
            let mut seen_tys = std::collections::HashSet::new();
            let mut owner_defs = Vec::new();
            let mut is_open = false;
            collect_receiver_struct_defs(types, *ty, &mut seen_tys, &mut owner_defs, &mut is_open);
            if is_open {
                push_all_imported_structs(&mut out, method);
            } else {
                for owner_def in owner_defs {
                    if let Some((InterfaceNominalKind::Struct, identity, struct_name)) =
                        nominal_by_def.get(&owner_def)
                    {
                        out.push((
                            DeferredSeedTarget::Identity(identity.clone()),
                            DeviceProviderSeed::Method {
                                struct_name: struct_name.clone(),
                                method: method.to_owned(),
                            },
                        ));
                    }
                }
            }
        } else {
            push_all_imported_structs(&mut out, method);
        }
    }

    out
}

struct DeviceCrossModuleQueue<'a> {
    analysis: &'a AnalyzedModule,
    providers_by_key: std::collections::HashMap<usize, radix_module::driver::CarriedProviderUnit>,
    identity_to_provider: Option<
        std::collections::HashMap<
            radix_module::file_interface::InterfaceLibraryIdentity,
            DeviceModuleKey,
        >,
    >,
    requested_seeds: std::collections::HashSet<(DeviceModuleKey, DeviceProviderSeed)>,
    pending_seeds: std::collections::BTreeMap<usize, Vec<DeviceProviderSeed>>,
    pending_order: std::collections::VecDeque<usize>,
}

impl DeviceCrossModuleQueue<'_> {
    fn enqueue_requests(&mut self, requests: Vec<(DeferredSeedTarget, DeviceProviderSeed)>) {
        for (target, seed) in requests {
            let key = match target {
                DeferredSeedTarget::Direct(key) => Some(key),
                DeferredSeedTarget::Identity(identity) => {
                    if self.identity_to_provider.is_none() {
                        self.identity_to_provider = Some(build_identity_to_provider_map(
                            self.analysis,
                            &mut self.providers_by_key,
                        ));
                    }
                    self.identity_to_provider
                        .as_ref()
                        .and_then(|map| map.get(&identity))
                        .copied()
                }
            };
            let Some(DeviceModuleKey::Provider(ptr)) = key else {
                continue;
            };
            if !self
                .requested_seeds
                .insert((DeviceModuleKey::Provider(ptr), seed.clone()))
            {
                continue;
            }
            let entry = self.pending_seeds.entry(ptr).or_default();
            if entry.is_empty() {
                self.pending_order.push_back(ptr);
            }
            entry.push(seed);
        }
    }
}

fn device_unit_names_inf_cross_module(analysis: &AnalyzedModule) -> bool {
    use radix_codegen_shared::unbounded_gate::{
        DeviceUnitScan, DeviceUnitVisited, scan_device_unit_for_inf,
    };

    let mut root_visited = DeviceUnitVisited::default();
    let root_externals =
        match scan_device_unit_for_inf(&analysis.hir, &analysis.types, None, &mut root_visited) {
            DeviceUnitScan::FoundInf => return true,
            DeviceUnitScan::Clean(externals) => externals,
        };

    let mut queue = DeviceCrossModuleQueue {
        analysis,
        providers_by_key: std::collections::HashMap::new(),
        identity_to_provider: None,
        requested_seeds: std::collections::HashSet::new(),
        pending_seeds: std::collections::BTreeMap::new(),
        pending_order: std::collections::VecDeque::new(),
    };
    let mut visited_by_provider: std::collections::HashMap<usize, DeviceUnitVisited> =
        std::collections::HashMap::new();

    let root_requests = collect_external_requests(
        &analysis.hir,
        &analysis.types,
        &analysis.interner,
        &analysis.resolver,
        &analysis.provider_units,
        &mut queue.providers_by_key,
        &root_externals,
    );
    queue.enqueue_requests(root_requests);

    while let Some(ptr) = queue.pending_order.pop_front() {
        let Some(seeds) = queue.pending_seeds.remove(&ptr) else {
            continue;
        };
        let Some(carried) = queue.providers_by_key.get(&ptr).cloned() else {
            continue;
        };
        let requests = {
            let Some(guard) = carried.lock_unit() else {
                continue;
            };
            let seed_defs = resolve_provider_seed_defs(&guard.hir, &guard.interner, &seeds);
            if seed_defs.is_empty() {
                continue;
            }
            let visited = visited_by_provider.entry(ptr).or_default();
            let externals =
                match scan_device_unit_for_inf(&guard.hir, &guard.types, Some(&seed_defs), visited)
                {
                    DeviceUnitScan::FoundInf => return true,
                    DeviceUnitScan::Clean(externals) => externals,
                };
            collect_external_requests(
                &guard.hir,
                &guard.types,
                &guard.interner,
                &guard.resolver,
                &guard.nested,
                &mut queue.providers_by_key,
                &externals,
            )
        };
        // `guard` is dropped before resolving identities or locking any other provider.
        queue.enqueue_requests(requests);
    }

    false
}

/// Analyze a package using `analyze_package_retaining_library_cache` while opportunistically
/// capturing `#339` frontend-skip evidence if the package is warning-free and strictly eligible.
///
/// Capture is fail-open: ineligible packages (kernels, `@ nucleum`, `comptime`, generics, field
/// defaults, CLI/test roots, warnings) simply yield `None` without affecting analysis results.
///
/// # Errors
///
/// Returns the exact same diagnostics as [`super::analyze_package_retaining_library_cache`].
pub fn analyze_package_capturing_frontend_skip(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
    root_package: &PackageInstanceId,
) -> Result<
    (
        AnalyzedProgram,
        LibraryInterfaceCache,
        Option<CapturedFrontendSkipPackage>,
    ),
    Vec<Diagnostic>,
> {
    let mut captured: Option<CapturedFrontendSkipPackage> = None;
    let config = effective_package_config(config, input, seams.locale_loader)?;
    let mut spec = crate::discovery::discover_package(input).map_err(|diag| vec![*diag])?;
    apply_import_base_override(&config, &mut spec);
    let package_root = package_root_for_input(input);
    let library_resolver = (seams.resolver_for_package)(&config, &package_root)?;
    let (program, library_cache) = super::analyze_package_spec_with_optional_skip_capture(
        &config,
        spec,
        &library_resolver,
        false,
        None,
        super::TestDiscoveryScope::PackageWide,
        None,
        seams,
        SourceSelection::Automatic,
        Some((root_package, &mut captured)),
    )?;
    Ok((program, library_cache, captured))
}

/// Analyze a package capturing both `#339` frontend-skip evidence (admitting G2-tracked local
/// generics/defaults/field-walks when clean) and a complete `#346` [`PackageTemplateDeps`]
/// snapshot (`#602`).
///
/// Fails closed: if `PackageTemplateDeps` capture fails or records any conservative miss reason
/// (such as an unavailable template body, unresolved helper callee, indirect template reference, or
/// computed struct key), `frontend_skip` is cleared to `None` while the returned
/// `Option<PackageTemplateDeps>` still carries the miss snapshot so exact-hit lookups also take
/// the cold path cleanly.
///
/// # Errors
///
/// Returns the exact same diagnostics as [`super::analyze_package_retaining_library_cache`].
pub fn analyze_package_capturing_frontend_skip_and_template_deps(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
    root_package: &PackageInstanceId,
    policy_digest: Option<Sha256Hex>,
) -> Result<
    (
        AnalyzedProgram,
        LibraryInterfaceCache,
        Option<CapturedFrontendSkipPackage>,
        Option<PackageTemplateDeps>,
    ),
    Vec<Diagnostic>,
> {
    let mut captured: Option<CapturedFrontendSkipPackage> = None;
    let config = effective_package_config(config, input, seams.locale_loader)?;
    let mut spec = crate::discovery::discover_package(input).map_err(|diag| vec![*diag])?;
    apply_import_base_override(&config, &mut spec);
    let package_root = package_root_for_input(input);
    let library_resolver = (seams.resolver_for_package)(&config, &package_root)?;
    let (program, library_cache) = super::analyze_package_spec_with_skip_mode(
        &config,
        spec,
        &library_resolver,
        false,
        None,
        super::TestDiscoveryScope::PackageWide,
        None,
        seams,
        SourceSelection::Automatic,
        Some((root_package, &mut captured)),
        true,
    )?;
    let template_deps = if !program.diagnostics.iter().any(Diagnostic::is_error) {
        crate::ir_cache::capture_template_deps_from_analyzed_program(
            root_package.clone(),
            &program,
            policy_digest,
        )
        .ok()
    } else {
        None
    };
    let safe_for_skip = template_deps
        .as_ref()
        .is_some_and(|deps| !deps.has_conservative_miss());
    if !safe_for_skip {
        captured = None;
    }
    Ok((program, library_cache, captured, template_deps))
}

/// Attempt summary-backed incremental package analysis against a verified baseline (F2, #339).
///
/// Unchanged callers whose providers preserve their verified [`SemanticInterfaceDigest`] and
/// satisfy every non-device declaration-only gate skip `analyze_unit` completely without
/// constructing fake `AnalyzedModule` values. When any check fails, returns
/// [`FrontendSkipAttempt::Fallback`] so the caller runs full fresh analysis cleanly.
///
/// # Errors
///
/// Returns compile diagnostics directly only when fresh analysis of a changed module (or its
/// invalidated dependents) genuinely fails with errors matching a clean build.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn analyze_package_with_frontend_skip(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
    root_package: &PackageInstanceId,
    baseline: &FrontendSkipBaseline,
    norma_identity: NormaIdentity,
) -> Result<FrontendSkipAttempt, Vec<Diagnostic>> {
    analyze_package_with_frontend_skip_inner(
        config,
        input,
        seams,
        root_package,
        baseline,
        norma_identity,
        #[cfg(feature = "hir-fhir")]
        None,
    )
}

/// Attempt summary-backed incremental package analysis with on-demand lazy body reload of
/// demanded unchanged providers (F6, #344).
///
/// Unchanged modules that are not needed by any freshly analyzed consumer remain summary-only
/// skipped with zero HIR decode and zero frontend analysis. When a freshly analyzed consumer
/// imports an unchanged local provider, only that demanded provider (and its transitive local
/// dependencies) is lazily reconstructed via F5 `unit_reconstruct` / F4 `hir_validation` instead
/// of falling back to full analysis.
///
/// # Errors
///
/// Returns compile diagnostics directly when fresh analysis or target admission genuinely fails.
#[cfg(feature = "hir-fhir")]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn analyze_package_with_frontend_skip_and_lazy_reload(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
    root_package: &PackageInstanceId,
    baseline: &FrontendSkipBaseline,
    norma_identity: NormaIdentity,
    lazy_reload: Option<&crate::ir_cache::LazyReloadContext<'_>>,
) -> Result<FrontendSkipAttempt, Vec<Diagnostic>> {
    analyze_package_with_frontend_skip_inner(
        config,
        input,
        seams,
        root_package,
        baseline,
        norma_identity,
        lazy_reload,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn analyze_package_with_frontend_skip_inner(
    config: &Config,
    input: &Path,
    seams: &AnalysisSeams,
    root_package: &PackageInstanceId,
    baseline: &FrontendSkipBaseline,
    norma_identity: NormaIdentity,
    #[cfg(feature = "hir-fhir")] lazy_reload: Option<&crate::ir_cache::LazyReloadContext<'_>>,
) -> Result<FrontendSkipAttempt, Vec<Diagnostic>> {
    if baseline.carriage_mode != crate::ir_cache::ProviderCarriageMode::OmitCarried {
        return Ok(FrontendSkipAttempt::Fallback {
            reason: FrontendSkipMissReason::PolicyMismatch,
        });
    }
    let config = effective_package_config(config, input, seams.locale_loader)?;
    let mut spec = crate::discovery::discover_package(input).map_err(|diag| vec![*diag])?;
    apply_import_base_override(&config, &mut spec);
    let package_root = package_root_for_input(input);
    let library_resolver = (seams.resolver_for_package)(&config, &package_root)?;

    // Check external inputs (manifest, lock, norma, selected libraries, negative lookups,
    // template mounts, search roots) before analyzing any module.
    let observed_imports =
        observed_imports_from_fingerprint(&spec.package_root, &baseline.input_fingerprint);
    let capture_ctx = crate::ir_cache::InputCaptureContext {
        package: root_package,
        spec: &spec,
        library_resolver: &library_resolver,
        include_proba: false,
        norma_identity,
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &observed_imports,
    };
    let live_input = match PackageInputFingerprint::capture(&capture_ctx) {
        Ok(fp) => fp,
        Err(err) => {
            return Ok(FrontendSkipAttempt::Fallback {
                reason: FrontendSkipMissReason::ExternalInputsChanged {
                    detail: err.to_string(),
                },
            });
        }
    };
    if let Err(reason) = validate_external_inputs_unchanged(
        &baseline.input_fingerprint,
        &live_input,
        &spec.package_root,
    ) {
        return Ok(FrontendSkipAttempt::Fallback { reason });
    }

    let session = Session::new(config.clone());
    let (files, portable_standalone, mut library_cache) = match load_package_with_session(
        &spec,
        &library_resolver,
        &session,
        false,
        None,
        seams,
        true,
    ) {
        Ok(loaded) => loaded,
        Err(diags) => return Err(diags),
    };
    if !portable_standalone.is_empty() {
        return Ok(FrontendSkipAttempt::Fallback {
            reason: FrontendSkipMissReason::InvalidAnalysisOutcome {
                detail: "portable standalone cache active".to_owned(),
            },
        });
    }

    let mut config = config;
    if let Some(manifest_path) = manifest_path_for_spec(&spec)
        && let Ok(manifest) = read_manifest(&manifest_path)
    {
        let mut merged_routes = crate::manifest::manifest_route_aliases(&manifest);
        merged_routes.extend(config.route_aliases);
        config.route_aliases = merged_routes;
    }
    if !spec.templates.is_empty() {
        let mut templates = BTreeMap::new();
        for (name, path) in &spec.templates {
            templates.insert(name.clone(), path.display().to_string());
        }
        config.import_path_templates = Some(templates);
    }
    let session = session.re_wrap(config);
    let mount_plan = build_mount_plan(&spec, &files)?;
    if !mount_plan.module_cli.is_empty() || mount_plan.root_cli.is_some() {
        return Ok(FrontendSkipAttempt::Fallback {
            reason: FrontendSkipMissReason::CliOrTestMetadataPresent {
                source: relative_source_path(&spec.package_root, &spec.entry),
            },
        });
    }

    let path_to_id: BTreeMap<PathBuf, ModuleId> = files
        .iter()
        .map(|file| {
            (
                file.path.clone(),
                ModuleId::for_spec(&spec, file.module_segments.clone()),
            )
        })
        .collect();
    let real_nodes: BTreeMap<ModuleId, PathBuf> = path_to_id
        .iter()
        .map(|(path, id)| (id.clone(), path.clone()))
        .collect();
    let files_by_path: BTreeMap<PathBuf, &PackageFile> =
        files.iter().map(|file| (file.path.clone(), file)).collect();

    // Require exact module set parity with baseline (added/removed modules fall back cleanly).
    let live_sources: BTreeSet<String> = files
        .iter()
        .map(|file| relative_source_path(&spec.package_root, &file.path))
        .collect();
    let baseline_sources: BTreeSet<String> = baseline.modules.keys().cloned().collect();
    if live_sources != baseline_sources {
        return Ok(FrontendSkipAttempt::Fallback {
            reason: FrontendSkipMissReason::ModuleSetChanged,
        });
    }

    let export_surfaces_by_path: BTreeMap<PathBuf, BTreeMap<String, VisibilityTier>> = files
        .iter()
        .map(|file| {
            (
                file.path.clone(),
                program_export_surface(&file.program, &file.interner),
            )
        })
        .collect();
    let declaration_surfaces_by_path: BTreeMap<PathBuf, BTreeMap<String, VisibilityTier>> = files
        .iter()
        .map(|file| {
            (
                file.path.clone(),
                program_declaration_surface(&file.program, &file.interner),
            )
        })
        .collect();
    let package_name = manifest_path_for_spec(&spec)
        .and_then(|path| read_manifest(&path).ok())
        .map(|manifest| manifest.package.name);
    let imports = build_module_graph(&spec, &files, &path_to_id, &library_resolver);
    let imported_local_paths: BTreeSet<PathBuf> = {
        let id_to_path: BTreeMap<&ModuleId, &PathBuf> =
            path_to_id.iter().map(|(path, id)| (id, path)).collect();
        imports
            .local_targets()
            .filter_map(|target_id| id_to_path.get(target_id).map(|path| (*path).clone()))
            .collect()
    };
    let linked_library_crates = crate::artifact_plan::linked_library_crate_map(&spec.package_root);

    library_cache.update_config(&session.config);
    let mut diagnostics = Vec::new();
    let mut nodes: BTreeMap<ModuleId, IncrementalPackageNode> = BTreeMap::new();
    let mut analyzed_interfaces_by_path: BTreeMap<PathBuf, FileInterface> = BTreeMap::new();
    let mut failed_interface_paths: BTreeSet<PathBuf> = BTreeSet::new();
    let mut provider_carriage_minted = BTreeMap::new();
    let mut fresh_semantic_digests: BTreeMap<String, crate::ir_cache::SemanticInterfaceDigest> =
        BTreeMap::new();
    let mut skipped_sources: BTreeMap<String, PathBuf> = BTreeMap::new();
    #[cfg(feature = "hir-fhir")]
    let mut reloaded_lazy_sources: BTreeSet<String> = BTreeSet::new();
    #[cfg(feature = "hir-fhir")]
    let mut skipped_ids_by_source: BTreeMap<String, ModuleId> = BTreeMap::new();
    #[cfg(feature = "hir-fhir")]
    let mut live_provider_units_by_path: BTreeMap<
        PathBuf,
        radix_module::driver::CarriedProviderUnit,
    > = BTreeMap::new();
    let mut fresh_evidence: BTreeMap<PathBuf, FrontendSkipModuleEvidence> = BTreeMap::new();
    let mut route_facts_by_source: BTreeMap<String, ModuleRouteFacts> = BTreeMap::new();
    let mut summaries_for_check: Vec<DeclarationSummary> = Vec::new();
    let mut contracts_for_check: Vec<ResolvedImportContract> = Vec::new();
    let mut has_device_kernels_by_source: BTreeMap<String, bool> =
        baseline.library_facts.library_has_device_kernels.clone();
    let template_deps_enabled = baseline.template_deps.is_some();
    if let Some(base_td) = &baseline.template_deps {
        if let Err(err) = base_td.validate() {
            return Ok(FrontendSkipAttempt::Fallback {
                reason: FrontendSkipMissReason::TemplateDepsConservativeMiss {
                    detail: err.to_string(),
                },
            });
        }
        if let Some(reason) = base_td.first_miss_reason() {
            return Ok(FrontendSkipAttempt::Fallback {
                reason: FrontendSkipMissReason::TemplateDepsConservativeMiss {
                    detail: reason.to_string(),
                },
            });
        }
    }

    let mut fresh_count = 0usize;
    let mut skipped_count = 0usize;
    let mut reloaded_lazy_count = 0usize;
    let mut edited_sources_with_local_imports = Vec::new();
    let mut template_invalidated_sources: BTreeSet<String> = BTreeSet::new();

    for file in package_analysis_order(&spec, &files, &files_by_path, &library_resolver) {
        let source_path = relative_source_path(&spec.package_root, &file.path);
        let module_id = ModuleId::for_spec(&spec, file.module_segments.clone());
        let is_entry = file.path == spec.entry;
        let Some(base_entry) = baseline.modules.get(&source_path) else {
            return Ok(FrontendSkipAttempt::Fallback {
                reason: FrontendSkipMissReason::NoCachedEntry {
                    source: source_path,
                },
            });
        };

        let raw_bytes = std::fs::read(&file.path).ok();
        let source_sha256 = raw_bytes.as_deref().map(Sha256Hex::of_bytes);
        let source_unchanged = source_sha256.as_ref() == Some(&base_entry.evidence.source_sha256);

        let local_edges =
            match collect_local_edges_map(&spec.package_root, &imports, &module_id, &real_nodes) {
                Ok(edges) => edges,
                Err(reason) => return Ok(FrontendSkipAttempt::Fallback { reason }),
            };
        let export_names: Vec<String> = export_surfaces_by_path
            .get(&file.path)
            .map(|surface| {
                let mut names: Vec<String> = surface.keys().cloned().collect();
                names.sort();
                names
            })
            .unwrap_or_default();

        // Check deprecated console presence (synthetic import added during semantic analysis).
        let needs_deprecated_console =
            radix_module::semantic::deprecated_io::required(&file.program, &file.interner)
                .is_some();

        // Evaluate whether this module can skip frontend semantic analysis!
        let mut can_skip = source_unchanged
            && !needs_deprecated_console
            && file.section_warnings.is_empty()
            && base_entry.evidence.is_entry == is_entry
            && base_entry.evidence.module_segments == file.module_segments
            && base_entry.evidence.export_names == export_names
            && base_entry.evidence.local_edges == local_edges;

        let frontmatter_routes = match extract_frontmatter_routes(file) {
            Ok(routes) => routes,
            Err(()) => {
                can_skip = false;
                BTreeMap::new()
            }
        };
        if can_skip && frontmatter_routes != base_entry.evidence.frontmatter_routes {
            can_skip = false;
        }

        // Verify every direct local provider preserves its verified SemanticInterfaceDigest.
        if can_skip {
            for target_source in local_edges.values() {
                if template_invalidated_sources.contains(target_source) {
                    can_skip = false;
                    template_invalidated_sources.insert(source_path.clone());
                    break;
                }
                #[cfg(feature = "hir-fhir")]
                let is_reloaded = reloaded_lazy_sources.contains(target_source);
                #[cfg(not(feature = "hir-fhir"))]
                let is_reloaded = false;
                if skipped_sources.contains_key(target_source) || is_reloaded {
                    continue;
                }
                let Some(fresh_digest) = fresh_semantic_digests.get(target_source) else {
                    can_skip = false;
                    break;
                };
                let Some(base_provider) = baseline.modules.get(target_source) else {
                    can_skip = false;
                    break;
                };
                if fresh_digest != &base_provider.evidence.semantic_digest {
                    can_skip = false;
                    break;
                }
            }
        }

        // Verify external library bindings match baseline.
        let persisted_providers = collect_persisted_providers(&file.expanded_library_imports);
        if can_skip {
            let mut sorted_live = persisted_providers.clone();
            sorted_live.sort();
            let mut sorted_base = base_entry.evidence.external_providers.clone();
            sorted_base.sort();
            if sorted_live != sorted_base {
                can_skip = false;
            }
        }

        // Verify fresh ResolvedImportContract matches baseline.
        let live_import_contract = if can_skip {
            let mut contract_ctx = ImportContractCaptureContext {
                package: root_package,
                spec: &spec,
                file,
                files_by_path: &files_by_path,
                export_surfaces_by_path: &export_surfaces_by_path,
                declaration_surfaces_by_path: &declaration_surfaces_by_path,
                library_resolver: &library_resolver,
                library_cache: &mut library_cache,
            };
            match ResolvedImportContract::capture(&mut contract_ctx) {
                Ok(contract) => {
                    let eligible = check_import_contract_eligible(
                        &source_path,
                        &contract,
                        &frontmatter_routes,
                    )
                    .is_ok();
                    let matches =
                        eligible && contract.digest == base_entry.evidence.import_contract.digest;
                    if !matches {
                        can_skip = false;
                    }
                    Some(contract)
                }
                Err(_) => {
                    can_skip = false;
                    None
                }
            }
        } else {
            None
        };

        // Also check that the module's expanded library paths match baseline route facts.
        let live_lib_paths: Vec<String> = file
            .expanded_library_imports
            .iter()
            .map(|import| {
                normalize_path(&import.module.interface_path)
                    .display()
                    .to_string()
            })
            .collect();
        if can_skip && live_lib_paths != base_entry.evidence.route_facts.expanded_library_paths {
            can_skip = false;
        }

        // G2 (#346, #602): Evaluate projected template/field-walk/helper/default dependencies
        // against freshly analyzed providers before permitting this unchanged consumer to skip.
        if can_skip && let Some(base_td) = &baseline.template_deps {
            let mut fresh_providers = BTreeMap::new();
            for (id, node) in &nodes {
                if let IncrementalPackageNode::Analyzed(analyzed) = node {
                    fresh_providers.insert(
                        id.clone(),
                        (
                            analyzed.path.as_path(),
                            &analyzed.analysis,
                            imports.local_edges(id),
                            analyzed.expanded_library_imports.as_slice(),
                        ),
                    );
                }
            }
            if !fresh_providers.is_empty() {
                let projected = match project_template_deps_for_incremental(
                    root_package,
                    base_td,
                    &spec.package_root,
                    &fresh_providers,
                    Some(&baseline.policy_digest),
                ) {
                    Ok(deps) => deps,
                    Err(err) => {
                        return Ok(FrontendSkipAttempt::Fallback {
                            reason: FrontendSkipMissReason::TemplateDepsConservativeMiss {
                                detail: err.to_string(),
                            },
                        });
                    }
                };
                let verdicts = evaluate_package_template_reuse(Some(base_td), &projected);
                if let Some(miss_detail) = verdicts.values().find_map(|verdict| match verdict {
                    TemplateReuseVerdict::ConservativeMiss { reasons } => Some(
                        reasons
                            .first()
                            .map_or_else(|| "conservative miss".to_owned(), ToString::to_string),
                    ),
                    TemplateReuseVerdict::Reusable | TemplateReuseVerdict::Invalidated { .. } => {
                        None
                    }
                }) {
                    return Ok(FrontendSkipAttempt::Fallback {
                        reason: FrontendSkipMissReason::TemplateDepsConservativeMiss {
                            detail: miss_detail,
                        },
                    });
                }
                let logical_id = match logical_module_id_for_source(root_package, &source_path) {
                    Ok(id) => id,
                    Err(err) => {
                        return Ok(FrontendSkipAttempt::Fallback {
                            reason: FrontendSkipMissReason::TemplateDepsConservativeMiss {
                                detail: err.to_string(),
                            },
                        });
                    }
                };
                let mut wire_default_providers: BTreeSet<String> = BTreeSet::new();
                for (prov_logical, base_body) in &base_td.provider_bodies {
                    if let Some(proj_body) = projected.provider_bodies.get(prov_logical)
                        && base_body.struct_field_defaults != proj_body.struct_field_defaults
                    {
                        wire_default_providers.insert(prov_logical.source_path.clone());
                    }
                }
                if local_edges
                    .values()
                    .any(|target| wire_default_providers.contains(target))
                {
                    can_skip = false;
                    template_invalidated_sources.insert(source_path.clone());
                }
                if can_skip {
                    match verdicts.get(&logical_id) {
                        Some(TemplateReuseVerdict::Reusable) => {}
                        Some(TemplateReuseVerdict::Invalidated { .. }) | None => {
                            can_skip = false;
                            template_invalidated_sources.insert(source_path.clone());
                        }
                        Some(TemplateReuseVerdict::ConservativeMiss { reasons }) => {
                            let detail = reasons.first().map_or_else(
                                || "conservative miss".to_owned(),
                                ToString::to_string,
                            );
                            return Ok(FrontendSkipAttempt::Fallback {
                                reason: FrontendSkipMissReason::TemplateDepsConservativeMiss {
                                    detail,
                                },
                            });
                        }
                    }
                }
            }
        }

        if template_deps_enabled && !source_unchanged && !local_edges.is_empty() {
            edited_sources_with_local_imports.push(source_path.clone());
        }

        if can_skip && let Some(_contract) = live_import_contract {
            // Defer recording final disjoint phase counts until after demand-driven lazy reloads.
            skipped_count += 1;
            skipped_sources.insert(source_path.clone(), file.path.clone());
            #[cfg(feature = "hir-fhir")]
            skipped_ids_by_source.insert(source_path.clone(), module_id.clone());
            has_device_kernels_by_source.insert(source_path.clone(), false);
            route_facts_by_source
                .insert(source_path.clone(), base_entry.evidence.route_facts.clone());
            summaries_for_check.push(base_entry.evidence.declaration_summary.clone());
            contracts_for_check.push(base_entry.evidence.import_contract.clone());
            nodes.insert(
                module_id,
                IncrementalPackageNode::Skipped(Box::new(SkippedProgramNode {
                    path: file.path.clone(),
                    source_path,
                    module_segments: file.module_segments.clone(),
                    is_entry,
                    export_names,
                    expanded_library_imports: file.expanded_library_imports.clone(),
                    evidence: base_entry.evidence.clone(),
                    transport_reuse: base_entry.transport_reuse.clone(),
                    artifact: base_entry.artifact.clone(),
                })),
            );
            continue;
        }

        // If this module MUST be freshly analyzed, ensure every local provider it depends on
        // already has a live `FileInterface` (lazily reloading only demanded unchanged providers
        // when `#344` lazy reload is enabled; never fabricating partial interfaces).
        for target_source in local_edges.values() {
            if skipped_sources.contains_key(target_source) {
                #[cfg(feature = "hir-fhir")]
                if let Some(lazy_ctx) = lazy_reload {
                    let mut visiting = BTreeSet::new();
                    let mut reload_state = LazyReloadLoopState {
                        lazy_ctx,
                        spec: &spec,
                        files_by_path: &files_by_path,
                        export_surfaces_by_path: &export_surfaces_by_path,
                        declaration_surfaces_by_path: &declaration_surfaces_by_path,
                        imports: &imports,
                        real_nodes: &real_nodes,
                        library_resolver: &library_resolver,
                        library_cache: &mut library_cache,
                        failed_interface_paths: &failed_interface_paths,
                        session: &session,
                        package_name: package_name.as_deref(),
                        skipped_sources: &mut skipped_sources,
                        reloaded_lazy_sources: &mut reloaded_lazy_sources,
                        skipped_ids_by_source: &mut skipped_ids_by_source,
                        nodes: &mut nodes,
                        analyzed_interfaces_by_path: &mut analyzed_interfaces_by_path,
                        live_provider_units_by_path: &mut live_provider_units_by_path,
                        provider_carriage_minted: &mut provider_carriage_minted,
                        skipped_count: &mut skipped_count,
                        reloaded_lazy_count: &mut reloaded_lazy_count,
                    };
                    match ensure_provider_reloaded_lazy(
                        target_source,
                        &mut reload_state,
                        &mut visiting,
                    ) {
                        Ok(()) => continue,
                        Err(LazyEnsureOutcome::Fallback(reason)) => {
                            phase_counts::record_lazy_reload_fallback();
                            return Ok(FrontendSkipAttempt::Fallback { reason });
                        }
                        Err(LazyEnsureOutcome::Diagnostics(diags)) => {
                            return Err(diags);
                        }
                    }
                }
                return Ok(FrontendSkipAttempt::Fallback {
                    reason: FrontendSkipMissReason::FreshCallerRequiresSkippedProvider {
                        caller: source_path,
                        provider: target_source.clone(),
                    },
                });
            }
        }

        // Run full frontend semantic analysis on this single module (same logic as
        // `analyze_package_spec_with_deadline`).
        let namespace_exports = match namespace_exports_for_file(
            &spec,
            file,
            &export_surfaces_by_path,
            &library_resolver,
            &mut library_cache,
        ) {
            Ok(exports) => exports,
            Err(diag) => {
                diagnostics.push(diag);
                failed_interface_paths.insert(file.path.clone());
                continue;
            }
        };
        let mut file_interfaces = match file_interfaces_for_file(
            &spec,
            file,
            &files_by_path,
            &library_resolver,
            &mut library_cache,
            &analyzed_interfaces_by_path,
            &failed_interface_paths,
        ) {
            Ok(Some(interfaces)) => interfaces,
            Ok(None) => {
                failed_interface_paths.insert(file.path.clone());
                continue;
            }
            Err(diag) => {
                diagnostics.push(diag);
                failed_interface_paths.insert(file.path.clone());
                continue;
            }
        };
        let deprecated_console = if needs_deprecated_console {
            match crate::library::install_deprecated_console(
                &file.path,
                &mut file_interfaces,
                &library_resolver,
                &mut library_cache,
            ) {
                Ok(console) => Some(console),
                Err(diagnostic) => {
                    diagnostics.push(diagnostic);
                    failed_interface_paths.insert(file.path.clone());
                    continue;
                }
            }
        } else {
            None
        };
        let mut expanded_library_imports = file.expanded_library_imports.clone();
        expanded_library_imports.extend(deprecated_console.iter().cloned());
        crate::library::extend_deprecated_console_closure(
            &mut expanded_library_imports,
            &library_cache,
        );
        let analysis_source =
            match analysis_source_for_file(file, &library_resolver, &mut library_cache) {
                Ok(source) => source,
                Err(diag) => {
                    diagnostics.push(diag);
                    failed_interface_paths.insert(file.path.clone());
                    continue;
                }
            };
        let namespace_seams = namespace_seams_for_file(&spec, file, &library_resolver);
        let namespace_declarations = match namespace_declarations_for_file(
            &spec,
            file,
            &declaration_surfaces_by_path,
            &library_resolver,
            &mut library_cache,
        ) {
            Ok(declarations) => declarations,
            Err(diag) => {
                diagnostics.push(diag);
                failed_interface_paths.insert(file.path.clone());
                continue;
            }
        };
        let mut file_config = match file.locale_pack.as_ref() {
            Some(pack) if file.locale_declared => session
                .config
                .clone()
                .with_resolved_locale_pack(pack.clone()),
            Some(pack) => session.config.clone().with_locale_pack(pack.clone()),
            None => session.config.clone(),
        }
        .with_explicit_edition(file.edition);
        if let Some(routes_res) = file
            .frontmatter
            .as_ref()
            .and_then(radix_module::driver::FileFrontmatter::routes_result)
        {
            match routes_res {
                Ok(file_routes) => file_config.route_aliases.extend(file_routes),
                Err(message) => {
                    diagnostics.push(
                        crate::package_diagnostic_error(message)
                            .with_file(file.path.display().to_string())
                            .with_arg("issue", "frontmatter_routes_invalid"),
                    );
                    failed_interface_paths.insert(file.path.clone());
                    continue;
                }
            }
        }
        let library_roots: BTreeSet<PathBuf> = file
            .library_imports
            .iter()
            .chain(file.expanded_library_imports.iter())
            .filter_map(|import| {
                import
                    .module
                    .interface_path
                    .ancestors()
                    .find(|ancestor| ancestor.join(crate::MANIFEST_FILE).is_file())
                    .map(Path::to_path_buf)
            })
            .collect();
        for (route, symbols) in
            radix_module::program::compile::load_library_annotation_bindings_for_config(
                &file_config,
                &library_roots,
                None,
            )
        {
            file_config
                .lint_annotation_bindings
                .entry(route)
                .or_default()
                .extend(symbols);
        }
        #[cfg(feature = "mir-clif")]
        let file_config = file_config.with_defer_imported_praefixum();
        let numeric_policy = crate::qualify::package_numeric_specialize_policy(file_config.target);
        let file_config = file_config.with_cross_module_numeric_specialize_policy(numeric_policy);
        let file_session = session.re_wrap(file_config);
        let kernel_template_admissions = export_surfaces_by_path
            .get(&file.path)
            .map(PackageKernelTemplateAdmissions::from_export_surface)
            .unwrap_or_default();
        let contract = ModuleImportContract {
            namespace_exports: namespace_exports.clone(),
            file_interfaces,
            namespace_seams,
            namespace_declarations,
            default_import_names: file.default_import_names.clone(),
            self_test_import: (crate::test_sections::is_test_section_unit_path(&file.path))
                .then(|| {
                    crate::test_sections::program_path_of_test_unit(&file.path)
                        .filter(|program_path| files_by_path.contains_key(program_path))
                        .and_then(|program_path| {
                            crate::test_sections::self_import_path(&program_path)
                        })
                })
                .flatten(),
            is_test_section: crate::test_sections::is_test_section_unit_path(&file.path),
        };
        phase_counts::record_module_analyzed();
        fresh_count += 1;
        let analyzed = analyze_source_with_kernel_template_admissions(
            &file_session,
            &file.path.display().to_string(),
            &analysis_source,
            AnalyzeRequest {
                cli_program: None,
                contract,
            },
            &kernel_template_admissions,
        );
        let mut analysis = match analyzed {
            Ok(mut analysis) => {
                radix_module::driver::adjust_diagnostic_lines_for_body(
                    &mut analysis.diagnostics,
                    &file.raw_source,
                    file.body_byte_offset,
                );
                analysis
                    .diagnostics
                    .extend(radix_module::driver::section_warning_diagnostics(
                        &file.path.display().to_string(),
                        &file.section_warnings,
                    ));
                analysis.provider_units = provider_carriage_for_file(
                    &spec,
                    file,
                    &files_by_path,
                    &library_resolver,
                    &mut library_cache,
                    &session,
                    &mut provider_carriage_minted,
                );
                analysis
            }
            Err(mut file_diagnostics) => {
                radix_module::driver::adjust_diagnostic_lines_for_body(
                    &mut file_diagnostics,
                    &file.raw_source,
                    file.body_byte_offset,
                );
                file_diagnostics.extend(radix_module::driver::section_warning_diagnostics(
                    &file.path.display().to_string(),
                    &file.section_warnings,
                ));
                let scopes = radix_module::semantic::faber_annotations::collect_and_validate(
                    &file.program,
                    &file.interner,
                    &mut Vec::new(),
                );
                resolve_scoped_deprecations(
                    &mut file_diagnostics,
                    &file_session.config,
                    &scopes.scoped_policies,
                );
                diagnostics.extend(file_diagnostics);
                failed_interface_paths.insert(file.path.clone());
                continue;
            }
        };
        if let Some(console) = &deprecated_console {
            if let Err(diagnostic) = crate::library::carry_deprecated_console(
                &mut analysis,
                console,
                &library_resolver,
                &mut library_cache,
            ) {
                diagnostics.push(diagnostic);
                failed_interface_paths.insert(file.path.clone());
                continue;
            }
        }
        if let Err(diag) = attach_library_provenance_with_links(
            &mut analysis,
            &file.library_imports,
            &library_resolver,
            &mut library_cache,
            Some(&linked_library_crates),
        ) {
            diagnostics.push(diag);
            failed_interface_paths.insert(file.path.clone());
            continue;
        }
        if !is_entry {
            analysis.discard_imported_entry();
        }
        if imported_local_paths.contains(&file.path) {
            provider_carriage_minted.insert(
                (file.path.clone(), false),
                super::carried_provider_unit_from_analyzed(&analysis),
            );
        }
        let export_identity = crate::file_interface::ExportIdentityContext {
            provider: "package".to_owned(),
            package: package_name.clone(),
            module_path: file.module_segments.clone(),
        };
        analysis.module_identity = Some(radix_module::file_interface::InterfaceLibraryIdentity {
            provider: export_identity.provider.clone(),
            package: export_identity.package.clone(),
            module_path: export_identity.module_path.clone(),
        });
        let mut file_interface = match crate::file_interface::extract_file_interface_with_identity(
            &analysis,
            &export_names,
            &file.path.display().to_string(),
            Some(&export_identity),
        ) {
            Ok(interface) => interface,
            Err(diag) => {
                diagnostics.push(diag);
                failed_interface_paths.insert(file.path.clone());
                continue;
            }
        };
        crate::file_interface::attach_device_source_bodies(&mut file_interface, &analysis);
        analyzed_interfaces_by_path.insert(file.path.clone(), file_interface.clone());
        #[cfg(feature = "hir-fhir")]
        if lazy_reload.is_some() {
            live_provider_units_by_path.insert(
                file.path.clone(),
                radix_module::driver::CarriedProviderUnit::Unit(std::sync::Arc::new(
                    std::sync::Mutex::new(crate::ir_cache::provider_unit_from_analyzed(&analysis)),
                )),
            );
        }
        if !radix_module::driver::keeps_authored_form(file_session.config.target)
            && !file_session
                .config
                .target
                .supports_cross_module_numeric_specialize()
        {
            let selector = if file_session.config.target.is_source_language() {
                radix_module::semantic::passes::air_specialize::SpecializationSelector::NumericAll
            } else {
                radix_module::semantic::passes::air_specialize::SpecializationSelector::NumericHost
            };
            let removed = radix_module::semantic::passes::air_specialize::remove_unused_numeric_templates_in_module(
                &mut analysis.hir,
                &analysis.radix_lanes,
                selector,
            );
            analysis
                .presentation
                .loops
                .control_destinations
                .retain(|(id, _)| !removed.contains(id));
        }
        resolve_scoped_deprecations(
            &mut analysis.diagnostics,
            &file_session.config,
            &analysis.scoped_policies,
        );
        diagnostics.extend(std::mem::take(&mut analysis.diagnostics));
        analysis.package_import_identities = Some(package_import_identities_for_file(
            &spec,
            file,
            &files_by_path,
            &library_resolver,
            &analyzed_interfaces_by_path,
        ));

        // Capture `#333`–`#336` evidence for the freshly analyzed module.
        // If it introduces warnings, kernels, `@ nucleum`, `comptime`, generics, defaults, or
        // any unsupported construct, abort skipping cleanly so full analysis produces identical
        // clean output and diagnostics.
        let fresh_ev = if diagnostics.is_empty() {
            match build_module_evidence(
                root_package,
                &spec,
                file,
                &files_by_path,
                &export_surfaces_by_path,
                &declaration_surfaces_by_path,
                &imports,
                &module_id,
                &real_nodes,
                &library_resolver,
                &mut library_cache,
                &analysis,
                &file_interface,
                &export_names,
                &expanded_library_imports,
                is_entry,
                package_name.clone(),
                template_deps_enabled,
            ) {
                Ok(ev) => {
                    let eligibility = if template_deps_enabled {
                        check_evidence_eligible_with_template_deps(&ev)
                    } else {
                        check_evidence_eligible(&ev)
                    };
                    if let Err(reason) = eligibility {
                        if skipped_count > 0 || reloaded_lazy_count > 0 {
                            return Ok(FrontendSkipAttempt::Fallback { reason });
                        }
                        None
                    } else {
                        fresh_semantic_digests
                            .insert(source_path.clone(), ev.semantic_digest.clone());
                        has_device_kernels_by_source
                            .insert(source_path.clone(), ev.has_device_kernels);
                        route_facts_by_source.insert(source_path.clone(), ev.route_facts.clone());
                        summaries_for_check.push(ev.declaration_summary.clone());
                        contracts_for_check.push(ev.import_contract.clone());
                        Some(ev)
                    }
                }
                Err(reason) => {
                    if skipped_count > 0 || reloaded_lazy_count > 0 {
                        return Ok(FrontendSkipAttempt::Fallback { reason });
                    }
                    None
                }
            }
        } else {
            if skipped_count > 0 || reloaded_lazy_count > 0 {
                return Ok(FrontendSkipAttempt::Fallback {
                    reason: FrontendSkipMissReason::WarningBearingBuild,
                });
            }
            None
        };
        if let Some(ev) = fresh_ev {
            fresh_evidence.insert(file.path.clone(), ev);
        }

        let program_node = AnalyzedProgramNode {
            path: file.path.clone(),
            module_segments: file.module_segments.clone(),
            is_entry,
            analysis,
            file_interface,
            export_names,
            namespace_exports,
            portable_hir_import_digests: None,
            expanded_library_imports,
            locale_pack: file.locale_pack.clone(),
        };
        nodes.insert(
            module_id,
            IncrementalPackageNode::Analyzed(Box::new(program_node)),
        );
    }

    // If zero modules were skipped or lazily reloaded (e.g., provider public signature changed so
    // every caller was freshly analyzed in this exact pass!), finish route checking by moving the
    // real analyzed nodes out of `nodes` without deep-cloning them.
    if skipped_count == 0 && reloaded_lazy_count == 0 {
        let analyzed_nodes_for_route_fallback: BTreeMap<ModuleId, AnalyzedProgramNode> = nodes
            .into_iter()
            .filter_map(|(id, node)| match node {
                IncrementalPackageNode::Analyzed(analyzed) => Some((id, *analyzed)),
                IncrementalPackageNode::Skipped(_) | IncrementalPackageNode::ReloadedLazy(_) => {
                    None
                }
            })
            .collect();
        let routes = match program_route_table(
            &analyzed_nodes_for_route_fallback,
            package_name.as_ref(),
            &library_resolver,
            &mut library_cache,
        ) {
            Ok(routes) => routes,
            Err(route_diagnostics) => {
                diagnostics.extend(route_diagnostics);
                RouteTable::default()
            }
        };
        if !diagnostics.iter().any(Diagnostic::is_error) {
            diagnostics.extend(crate::route_table::unknown_call_diagnostics(
                &analyzed_nodes_for_route_fallback,
                &routes,
                &library_resolver,
                &mut library_cache,
            ));
        }
        if diagnostics.iter().any(Diagnostic::is_error) {
            return Err(diagnostics);
        }
        // Zero skips & zero errors: return Fallback so the ordinary clean path handles output
        // (wait: this only happens on rare non-error signature edits where callers didn't break).
        return Ok(FrontendSkipAttempt::Fallback {
            reason: FrontendSkipMissReason::NoModulesSkipped,
        });
    }

    if !diagnostics.is_empty() {
        return Ok(FrontendSkipAttempt::Fallback {
            reason: FrontendSkipMissReason::WarningBearingBuild,
        });
    }

    // Run package-wide route checks from combined fresh + skipped summaries (`#336`).
    let mut local_modules: Vec<ModuleRouteFacts> = route_facts_by_source.into_values().collect();
    local_modules.sort_by(|left, right| left.source_path.cmp(&right.source_path));
    let package_check = PackageCheckSummary {
        local_modules,
        library_modules: baseline.library_facts.library_modules.clone(),
        import_contracts: contracts_for_check,
        declaration_summaries: summaries_for_check
            .into_iter()
            .chain(baseline.library_facts.library_summaries.iter().cloned())
            .collect(),
    };
    let routes_res = if template_deps_enabled {
        check_package_routes_for_non_device_skip_with_template_deps(
            &package_check,
            &has_device_kernels_by_source,
        )
    } else {
        check_package_routes_for_non_device_skip(&package_check, &has_device_kernels_by_source)
    };
    let routes = match routes_res {
        Ok(table) => table,
        Err(reason) => return Ok(FrontendSkipAttempt::Fallback { reason }),
    };

    let entry = files
        .iter()
        .find(|file| file.path == spec.entry)
        .map(|file| ModuleId::for_spec(&spec, file.module_segments.clone()))
        .filter(|id| match nodes.get(id) {
            Some(IncrementalPackageNode::Analyzed(node)) => node.is_entry,
            Some(
                IncrementalPackageNode::Skipped(node) | IncrementalPackageNode::ReloadedLazy(node),
            ) => node.is_entry,
            None => false,
        });

    // G2 (#346, #602): Recompute and verify updated PackageTemplateDeps before committing
    // incremental results. If an edited consumer has local imports (so its template call set may
    // have gained a computed struct key or new instantiation without a full provider graph), fail
    // closed to the cold path so stale template deps are never persisted.
    let updated_template_deps = if let Some(base_td) = &baseline.template_deps {
        let mut template_free_updates: BTreeMap<LogicalModuleId, BTreeSet<LogicalModuleId>> =
            BTreeMap::new();
        for edited_source in &edited_sources_with_local_imports {
            let Some((consumer_logical, ordinary_deps)) = edited_consumer_is_template_free(
                edited_source,
                root_package,
                &nodes,
                &imports,
                base_td,
                &fresh_evidence,
                &spec.package_root,
            ) else {
                return Ok(FrontendSkipAttempt::Fallback {
                    reason: FrontendSkipMissReason::TemplateDepsConservativeMiss {
                        detail: format!(
                            "edited consumer `{edited_source}` requires full template dependency recapture"
                        ),
                    },
                });
            };
            template_free_updates.insert(consumer_logical, ordinary_deps);
        }
        let mut fresh_providers = BTreeMap::new();
        for (id, node) in &nodes {
            if let IncrementalPackageNode::Analyzed(analyzed) = node {
                fresh_providers.insert(
                    id.clone(),
                    (
                        analyzed.path.as_path(),
                        &analyzed.analysis,
                        imports.local_edges(id),
                        analyzed.expanded_library_imports.as_slice(),
                    ),
                );
            }
        }
        let projected = match project_template_deps_for_incremental(
            root_package,
            base_td,
            &spec.package_root,
            &fresh_providers,
            Some(&baseline.policy_digest),
        ) {
            Ok(deps) => deps,
            Err(err) => {
                return Ok(FrontendSkipAttempt::Fallback {
                    reason: FrontendSkipMissReason::TemplateDepsConservativeMiss {
                        detail: err.to_string(),
                    },
                });
            }
        };
        let projected = if template_free_updates.is_empty() {
            projected
        } else {
            let mut next_modules = projected.modules;
            for (consumer_logical, ordinary_deps) in template_free_updates {
                let updated = match ModuleTemplateDeps::build(
                    consumer_logical.clone(),
                    ordinary_deps,
                    Vec::new(),
                    Vec::new(),
                ) {
                    Ok(record) => record,
                    Err(err) => {
                        return Ok(FrontendSkipAttempt::Fallback {
                            reason: FrontendSkipMissReason::TemplateDepsConservativeMiss {
                                detail: err.to_string(),
                            },
                        });
                    }
                };
                next_modules.insert(consumer_logical, updated);
            }
            match PackageTemplateDeps::build(
                Some(baseline.policy_digest.clone()),
                next_modules,
                projected.provider_bodies,
            ) {
                Ok(deps) => deps,
                Err(err) => {
                    return Ok(FrontendSkipAttempt::Fallback {
                        reason: FrontendSkipMissReason::TemplateDepsConservativeMiss {
                            detail: err.to_string(),
                        },
                    });
                }
            }
        };
        if let Some(reason) = projected.first_miss_reason() {
            return Ok(FrontendSkipAttempt::Fallback {
                reason: FrontendSkipMissReason::TemplateDepsConservativeMiss {
                    detail: reason.to_string(),
                },
            });
        }
        Some(projected)
    } else {
        None
    };

    for node in nodes.values() {
        match node {
            IncrementalPackageNode::Skipped(_) => phase_counts::record_module_skipped_frontend(),
            IncrementalPackageNode::ReloadedLazy(_) => phase_counts::record_module_reloaded_lazy(),
            IncrementalPackageNode::Analyzed(_) => {}
        }
    }

    Ok(FrontendSkipAttempt::Incremental(Box::new(
        IncrementalPackageProgram {
            spec,
            entry,
            nodes,
            imports,
            routes,
            diagnostics,
            library_resolver,
            library_cache,
            fresh_count,
            skipped_count,
            reloaded_lazy_count,
            fresh_evidence,
            library_facts: baseline.library_facts.clone(),
            template_deps: updated_template_deps,
        },
    )))
}

fn hir_has_computed_object_key(hir: &HirModule) -> bool {
    struct Scan {
        found: bool,
    }
    impl HirVisitor for Scan {
        fn visit_object_field(&mut self, field: &HirObjectField) {
            if matches!(field.key, HirObjectKey::Computed(_)) {
                self.found = true;
                return;
            }
            if !self.found {
                walk_object_field(self, field);
            }
        }
    }
    let mut scan = Scan { found: false };
    scan.visit_program(hir);
    if !scan.found
        && let Some(entry) = &hir.entry
    {
        scan.visit_block(entry);
    }
    scan.found
}

/// Prove that an edited consumer importing local modules cannot introduce or retain any G2
/// template, field-walk, default, or computed-key dependency.
///
/// WHY: When every live local provider is free of generics, defaults, templates, and unfolded
/// constants, and the consumer's own HIR contains no computed object key, the consumer's
/// `ModuleTemplateDeps` is provably pure-ordinary without re-analyzing the whole package.
fn edited_consumer_is_template_free(
    edited_source: &str,
    root_package: &PackageInstanceId,
    nodes: &BTreeMap<ModuleId, IncrementalPackageNode>,
    imports: &ModuleGraph,
    base_td: &PackageTemplateDeps,
    fresh_evidence: &BTreeMap<PathBuf, FrontendSkipModuleEvidence>,
    package_root: &Path,
) -> Option<(LogicalModuleId, BTreeSet<LogicalModuleId>)> {
    let consumer_logical = logical_module_id_for_source(root_package, edited_source).ok()?;
    if base_td
        .modules
        .get(&consumer_logical)
        .is_some_and(|m| !m.template_deps.is_empty() || m.has_conservative_miss())
    {
        return None;
    }
    let (consumer_id, consumer_node) = nodes.iter().find_map(|(id, node)| match node {
        IncrementalPackageNode::Analyzed(analyzed)
            if relative_source_path(package_root, &analyzed.path) == edited_source =>
        {
            Some((id, analyzed))
        }
        _ => None,
    })?;
    if hir_has_computed_object_key(&consumer_node.analysis.hir) {
        return None;
    }
    let mut ordinary_deps = BTreeSet::new();
    for (_binding, target_id) in imports.local_edges(consumer_id) {
        let target_node = nodes.get(target_id)?;
        let (target_source, evidence) = match target_node {
            IncrementalPackageNode::Analyzed(analyzed) => {
                let ev = fresh_evidence.get(&analyzed.path)?;
                (relative_source_path(package_root, &analyzed.path), ev)
            }
            IncrementalPackageNode::Skipped(skipped)
            | IncrementalPackageNode::ReloadedLazy(skipped) => {
                (skipped.source_path.clone(), &skipped.evidence)
            }
        };
        if evidence.has_generic_or_default_decl {
            return None;
        }
        let has_body_req = evidence
            .declaration_summary
            .eligibility
            .reasons()
            .iter()
            .any(|reason| {
                matches!(
                    reason,
                    LiveProviderRequirement::FieldWalkTemplateBody { .. }
                        | LiveProviderRequirement::FieldDefaultBody { .. }
                        | LiveProviderRequirement::UnfoldedConstBody { .. }
                )
            });
        if has_body_req {
            return None;
        }
        let target_logical = logical_module_id_for_source(root_package, &target_source).ok()?;
        ordinary_deps.insert(target_logical);
    }
    Some((consumer_logical, ordinary_deps))
}

/// Capture `#339` evidence for every local and library module of a completed warning-free
/// [`AnalyzedProgram`]. Called from `analyze_package_spec_with_optional_skip_capture` while
/// `files`, `export_surfaces_by_path`, and `declaration_surfaces_by_path` are still in scope.
#[allow(clippy::too_many_arguments)]
pub(super) fn capture_from_completed_program(
    root_package: &PackageInstanceId,
    spec: &PackageSpec,
    package_name: Option<&str>,
    files: &[PackageFile],
    files_by_path: &BTreeMap<PathBuf, &PackageFile>,
    export_surfaces_by_path: &BTreeMap<PathBuf, BTreeMap<String, VisibilityTier>>,
    declaration_surfaces_by_path: &BTreeMap<PathBuf, BTreeMap<String, VisibilityTier>>,
    imports: &ModuleGraph,
    real_nodes: &BTreeMap<ModuleId, PathBuf>,
    nodes: &BTreeMap<ModuleId, AnalyzedProgramNode>,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    allow_template_deps: bool,
) -> Result<CapturedFrontendSkipPackage, FrontendSkipMissReason> {
    let mut modules = BTreeMap::new();
    let mut lib_modules_by_path: BTreeMap<String, ModuleRouteFacts> = BTreeMap::new();
    let mut lib_summaries_by_path: BTreeMap<String, DeclarationSummary> = BTreeMap::new();
    let mut lib_has_kernels: BTreeMap<String, bool> = BTreeMap::new();
    let mut lib_has_comptime: BTreeMap<String, bool> = BTreeMap::new();

    for file in files {
        let module_id = ModuleId::for_spec(spec, file.module_segments.clone());
        let Some(node) = nodes.get(&module_id) else {
            return Err(FrontendSkipMissReason::NoCachedEntry {
                source: relative_source_path(&spec.package_root, &file.path),
            });
        };
        let evidence = build_module_evidence(
            root_package,
            spec,
            file,
            files_by_path,
            export_surfaces_by_path,
            declaration_surfaces_by_path,
            imports,
            &module_id,
            real_nodes,
            library_resolver,
            library_cache,
            &node.analysis,
            &node.file_interface,
            &node.export_names,
            &node.expanded_library_imports,
            node.is_entry,
            package_name.map(str::to_owned),
            allow_template_deps,
        )?;
        if allow_template_deps {
            check_evidence_eligible_with_template_deps(&evidence)?;
        } else {
            check_evidence_eligible(&evidence)?;
        }
        modules.insert(evidence.source_path.clone(), evidence);

        for lib_binding in &node.expanded_library_imports {
            let norm_lib_path = normalize_path(&lib_binding.module.interface_path);
            let lib_key = norm_lib_path.display().to_string();
            if lib_modules_by_path.contains_key(&lib_key) {
                continue;
            }
            let Ok(lib_interface) =
                library_cached_file_interface(lib_binding, library_resolver, library_cache)
            else {
                return Err(FrontendSkipMissReason::RouteCheckFallback {
                    detail: format!("missing cached library file interface for `{lib_key}`"),
                });
            };
            let Ok(lib_analysis) =
                library_cached_analysis(lib_binding, library_resolver, library_cache)
            else {
                return Err(FrontendSkipMissReason::RouteCheckFallback {
                    detail: format!("missing cached library analysis for `{lib_key}`"),
                });
            };
            let (lib_is_comptime, lib_has_k) = has_hir_comptime_or_kernel(&lib_analysis.hir);
            if lib_has_k {
                return Err(FrontendSkipMissReason::DeviceKernelPresent { source: lib_key });
            }
            if lib_is_comptime {
                return Err(FrontendSkipMissReason::ComptimeConstructPresent { source: lib_key });
            }
            let lib_has_param_defaults = has_hir_param_defaults(&lib_analysis.hir);
            let lib_pkg_name = lib_binding.module.package.clone();
            let lib_pkg_version = norm_lib_path
                .ancestors()
                .find(|ancestor| ancestor.join(crate::MANIFEST_FILE).is_file())
                .map(|root| root.join(crate::MANIFEST_FILE))
                .and_then(|manifest_path| read_manifest(&manifest_path).ok())
                .map_or_else(|| "0.0.0".to_owned(), |manifest| manifest.package.version);
            let lib_pkg_id =
                PackageInstanceId::new(lib_pkg_name.as_str(), lib_pkg_version, "library").map_err(
                    |err| FrontendSkipMissReason::InvalidEvidence {
                        detail: err.to_string(),
                    },
                )?;
            let lib_rel = if lib_binding.module.module_path.is_empty() {
                norm_lib_path.file_name().map_or_else(
                    || "lib.fab".to_owned(),
                    |n| n.to_string_lossy().into_owned(),
                )
            } else {
                format!("{}.fab", lib_binding.module.module_path.join("/"))
            };
            let lib_module_id =
                logical_module_id_for_source(&lib_pkg_id, &lib_rel).map_err(|err| {
                    FrontendSkipMissReason::InvalidEvidence {
                        detail: err.to_string(),
                    }
                })?;
            let lib_export_names: Vec<String> = lib_interface.exports.keys().cloned().collect();
            let lib_facts = ModuleRouteFacts::from_analyzed_module(
                lib_module_id.clone(),
                RouteModuleOrigin::Library,
                Some(lib_pkg_name),
                &norm_lib_path,
                lib_binding.module.module_path.clone(),
                Vec::new(),
                lib_analysis,
                &lib_interface,
                &lib_export_names,
                None,
            );
            if lib_facts.unsupported.has_nucleum_items {
                return Err(FrontendSkipMissReason::KernelMetadataPresent { source: lib_key });
            }
            let lib_summary =
                DeclarationSummary::from_file_interface(lib_module_id, &lib_interface).map_err(
                    |err| FrontendSkipMissReason::InvalidEvidence {
                        detail: err.to_string(),
                    },
                )?;
            let lib_has_generic_or_default =
                lib_has_param_defaults || summary_has_generic_or_default(&lib_summary);
            if allow_template_deps {
                // WHY: external library modules (including Norma modules like `norma:sink` and
                // `norma:console`) are pinned by `selected_libraries` and `norma_identity`, which
                // `validate_external_inputs_unchanged` verifies unchanged before any skip occurs.
                check_library_summary_eligible_with_template_deps(
                    &lib_summary,
                    lib_has_k,
                    lib_facts.unsupported.has_nucleum_items,
                    lib_is_comptime,
                )?;
            } else {
                check_summary_eligible_for_non_device_skip(
                    &lib_summary,
                    lib_has_k,
                    lib_facts.unsupported.has_nucleum_items,
                    lib_is_comptime,
                    lib_has_generic_or_default,
                )?;
            }
            lib_has_kernels.insert(lib_key.clone(), lib_has_k);
            lib_has_comptime.insert(lib_key.clone(), lib_is_comptime);
            lib_modules_by_path.insert(lib_key.clone(), lib_facts);
            lib_summaries_by_path.insert(lib_key, lib_summary);
        }
    }

    let library_facts = FrontendSkipLibraryFacts::build(
        lib_modules_by_path.into_values().collect(),
        lib_summaries_by_path.into_values().collect(),
        lib_has_kernels,
        lib_has_comptime,
    )
    .map_err(|err| FrontendSkipMissReason::InvalidEvidence {
        detail: err.to_string(),
    })?;

    Ok(CapturedFrontendSkipPackage {
        modules,
        library_facts,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_module_evidence(
    root_package: &PackageInstanceId,
    spec: &PackageSpec,
    file: &PackageFile,
    files_by_path: &BTreeMap<PathBuf, &PackageFile>,
    export_surfaces_by_path: &BTreeMap<PathBuf, BTreeMap<String, VisibilityTier>>,
    declaration_surfaces_by_path: &BTreeMap<PathBuf, BTreeMap<String, VisibilityTier>>,
    imports: &ModuleGraph,
    module_id: &ModuleId,
    real_nodes: &BTreeMap<ModuleId, PathBuf>,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    analysis: &AnalyzedModule,
    file_interface: &FileInterface,
    export_names: &[String],
    expanded_library_imports: &[LibraryImportBinding],
    is_entry: bool,
    package_name: Option<String>,
    allow_template_deps: bool,
) -> Result<FrontendSkipModuleEvidence, FrontendSkipMissReason> {
    let source_path = relative_source_path(&spec.package_root, &file.path);
    let relative_path = portable_relative_path(&source_path);
    let logical_id = logical_module_id_for_source(root_package, &source_path).map_err(|err| {
        FrontendSkipMissReason::InvalidEvidence {
            detail: err.to_string(),
        }
    })?;
    let raw_bytes =
        std::fs::read(&file.path).map_err(|err| FrontendSkipMissReason::InvalidEvidence {
            detail: format!("read `{source_path}`: {err}"),
        })?;
    let source_sha256 = Sha256Hex::of_bytes(&raw_bytes);
    let local_edges = collect_local_edges_map(&spec.package_root, imports, module_id, real_nodes)?;
    let external_providers = collect_persisted_providers(expanded_library_imports);
    let frontmatter_routes = extract_frontmatter_routes(file).map_err(|()| {
        FrontendSkipMissReason::FrontmatterRoutesMismatch {
            source: source_path.clone(),
        }
    })?;

    let (has_comptime, has_hir_kernel) = has_hir_comptime_or_kernel(&analysis.hir);
    let has_device_kernels = has_hir_kernel
        || file_interface
            .device_source_bodies
            .as_ref()
            .is_some_and(DeviceSourceBodies::has_kernels);

    let declaration_summary =
        DeclarationSummary::from_file_interface(logical_id.clone(), file_interface).map_err(
            |err| FrontendSkipMissReason::InvalidEvidence {
                detail: err.to_string(),
            },
        )?;
    let has_generic_or_default_decl = summary_has_generic_or_default(&declaration_summary)
        || has_hir_param_defaults(&analysis.hir);

    let mut contract_ctx = ImportContractCaptureContext {
        package: root_package,
        spec,
        file,
        files_by_path,
        export_surfaces_by_path,
        declaration_surfaces_by_path,
        library_resolver,
        library_cache,
    };
    let import_contract = ResolvedImportContract::capture(&mut contract_ctx).map_err(|err| {
        FrontendSkipMissReason::InvalidEvidence {
            detail: err.to_string(),
        }
    })?;

    let expanded_library_paths: Vec<String> = expanded_library_imports
        .iter()
        .map(|import| {
            normalize_path(&import.module.interface_path)
                .display()
                .to_string()
        })
        .collect();
    let route_facts = ModuleRouteFacts::from_analyzed_module(
        logical_id,
        RouteModuleOrigin::Local,
        package_name,
        &file.path,
        file.module_segments.clone(),
        expanded_library_paths,
        analysis,
        file_interface,
        export_names,
        Some(&import_contract),
    );
    let has_nucleum_items = route_facts.unsupported.has_nucleum_items;
    let has_cli_metadata = route_facts.unsupported.has_cli_metadata;
    let is_test_root = route_facts.unsupported.is_test_root;

    let semantic_digest = if allow_template_deps {
        compute_non_device_semantic_digest_with_template_deps(
            &declaration_summary,
            has_device_kernels,
            has_nucleum_items,
            has_comptime,
            has_generic_or_default_decl,
        )?
    } else {
        compute_non_device_semantic_digest(
            &declaration_summary,
            has_device_kernels,
            has_nucleum_items,
            has_comptime,
            has_generic_or_default_decl,
        )?
    };

    let mut sorted_export_names = export_names.to_vec();
    sorted_export_names.sort();
    sorted_export_names.dedup();

    FrontendSkipModuleEvidence::build(FrontendSkipModuleEvidence {
        schema_version: crate::ir_cache::FRONTEND_SKIP_SCHEMA_VERSION,
        source_sha256,
        source_path,
        relative_path,
        module_segments: file.module_segments.clone(),
        is_entry,
        declaration_summary,
        semantic_digest,
        import_contract,
        route_facts,
        frontmatter_routes,
        has_device_kernels,
        has_nucleum_items,
        has_comptime,
        has_generic_or_default_decl,
        has_cli_metadata,
        is_test_root,
        export_names: sorted_export_names,
        local_edges,
        external_providers,
        evidence_digest: Sha256Hex::of_bytes(b""),
    })
    .map_err(|err| FrontendSkipMissReason::InvalidEvidence {
        detail: err.to_string(),
    })
}

fn collect_local_edges_map(
    package_root: &Path,
    imports: &ModuleGraph,
    module_id: &ModuleId,
    real_nodes: &BTreeMap<ModuleId, PathBuf>,
) -> Result<BTreeMap<String, String>, FrontendSkipMissReason> {
    let mut map = BTreeMap::new();
    for (binding, target_id) in imports.local_edges(module_id) {
        let Some(target_path) = real_nodes.get(target_id) else {
            return Err(FrontendSkipMissReason::InvalidAnalysisOutcome {
                detail: "local import target missing from loaded files".to_owned(),
            });
        };
        let target_source = relative_source_path(package_root, target_path);
        if let Some(prev) = map.insert(binding.clone(), target_source.clone())
            && prev != target_source
        {
            return Err(FrontendSkipMissReason::LocalEdgesChanged {
                source: binding.clone(),
            });
        }
    }
    Ok(map)
}

fn collect_persisted_providers(
    expanded_library_imports: &[LibraryImportBinding],
) -> Vec<PersistedProviderBinding> {
    expanded_library_imports
        .iter()
        .map(|binding| PersistedProviderBinding {
            binding: binding.binding.clone(),
            selective: binding.selective,
            provider: binding.module.package.clone(),
            module: binding.module.module_path.clone(),
            visibility: match binding.visibility {
                radix_module::syntax::Visibility::Private => "private".to_owned(),
                radix_module::syntax::Visibility::Public => "public".to_owned(),
            },
        })
        .collect()
}

fn extract_frontmatter_routes(file: &PackageFile) -> Result<BTreeMap<String, String>, ()> {
    let Some(routes_res) = file
        .frontmatter
        .as_ref()
        .and_then(radix_module::driver::FileFrontmatter::routes_result)
    else {
        return Ok(BTreeMap::new());
    };
    routes_res.map_err(|_| ())
}

fn observed_imports_from_fingerprint(
    package_root: &Path,
    fingerprint: &PackageInputFingerprint,
) -> Vec<ObservedImport> {
    fingerprint
        .resolved_imports
        .iter()
        .map(|edge| ObservedImport {
            from_file: package_root.join(&edge.from_module.source_path),
            specifier: edge.specifier.clone(),
            alias: edge.alias.clone(),
            import_kind: edge.import_kind,
        })
        .collect()
}

fn relative_source_path(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .ok()
        .map(|rel| {
            rel.components()
                .filter_map(|component| match component {
                    std::path::Component::Normal(part) => part.to_str(),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("/")
        })
        .filter(|joined| !joined.is_empty())
        .unwrap_or_else(|| {
            path.file_name().map_or_else(
                || "module.fab".to_owned(),
                |n| n.to_string_lossy().into_owned(),
            )
        })
}

#[cfg(feature = "hir-fhir")]
struct LazyReloadLoopState<'a> {
    lazy_ctx: &'a crate::ir_cache::LazyReloadContext<'a>,
    spec: &'a PackageSpec,
    files_by_path: &'a BTreeMap<PathBuf, &'a PackageFile>,
    export_surfaces_by_path: &'a BTreeMap<PathBuf, BTreeMap<String, VisibilityTier>>,
    declaration_surfaces_by_path: &'a BTreeMap<PathBuf, BTreeMap<String, VisibilityTier>>,
    imports: &'a ModuleGraph,
    real_nodes: &'a BTreeMap<ModuleId, PathBuf>,
    library_resolver: &'a LibraryResolver,
    library_cache: &'a mut LibraryInterfaceCache,
    failed_interface_paths: &'a BTreeSet<PathBuf>,
    session: &'a Session,
    package_name: Option<&'a str>,
    skipped_sources: &'a mut BTreeMap<String, PathBuf>,
    reloaded_lazy_sources: &'a mut BTreeSet<String>,
    skipped_ids_by_source: &'a mut BTreeMap<String, ModuleId>,
    nodes: &'a mut BTreeMap<ModuleId, IncrementalPackageNode>,
    analyzed_interfaces_by_path: &'a mut BTreeMap<PathBuf, FileInterface>,
    live_provider_units_by_path:
        &'a mut BTreeMap<PathBuf, radix_module::driver::CarriedProviderUnit>,
    provider_carriage_minted:
        &'a mut BTreeMap<(PathBuf, bool), radix_module::driver::CarriedProviderUnit>,
    skipped_count: &'a mut usize,
    reloaded_lazy_count: &'a mut usize,
}

#[cfg(feature = "hir-fhir")]
enum LazyEnsureOutcome {
    Fallback(FrontendSkipMissReason),
    Diagnostics(Vec<Diagnostic>),
}

#[cfg(feature = "hir-fhir")]
#[allow(clippy::too_many_lines)]
fn ensure_provider_reloaded_lazy(
    provider_source: &str,
    state: &mut LazyReloadLoopState<'_>,
    visiting: &mut BTreeSet<String>,
) -> Result<(), LazyEnsureOutcome> {
    if !state.skipped_sources.contains_key(provider_source) {
        return Ok(());
    }
    if !visiting.insert(provider_source.to_owned()) {
        return Err(LazyEnsureOutcome::Fallback(
            FrontendSkipMissReason::LazyReloadFailed {
                source: provider_source.to_owned(),
                detail: "cyclic local dependency encountered during lazy reload".to_owned(),
            },
        ));
    }

    let Some(provider_path) = state.skipped_sources.get(provider_source).cloned() else {
        visiting.remove(provider_source);
        return Ok(());
    };
    let Some(provider_id) = state.skipped_ids_by_source.get(provider_source).cloned() else {
        visiting.remove(provider_source);
        return Err(LazyEnsureOutcome::Fallback(
            FrontendSkipMissReason::LazyReloadFailed {
                source: provider_source.to_owned(),
                detail: "missing skipped module id".to_owned(),
            },
        ));
    };
    let Some(provider_file) = state.files_by_path.get(&provider_path).copied() else {
        visiting.remove(provider_source);
        return Err(LazyEnsureOutcome::Fallback(
            FrontendSkipMissReason::LazyReloadFailed {
                source: provider_source.to_owned(),
                detail: "missing loaded PackageFile for skipped provider".to_owned(),
            },
        ));
    };

    // Ensure every direct local dependency is live first (providers before consumers).
    let local_edges = collect_local_edges_map(
        &state.spec.package_root,
        state.imports,
        &provider_id,
        state.real_nodes,
    )
    .map_err(|reason| {
        visiting.remove(provider_source);
        LazyEnsureOutcome::Fallback(reason)
    })?;
    for dep_source in local_edges.values() {
        if state.skipped_sources.contains_key(dep_source)
            && let Err(err) = ensure_provider_reloaded_lazy(dep_source, state, visiting)
        {
            visiting.remove(provider_source);
            return Err(err);
        }
    }

    let mut current_providers = radix_module::driver::ProviderUnitView::default();
    let mut allowed_external_providers = BTreeSet::new();
    for stmt in &provider_file.program.statements {
        let radix_module::syntax::StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        if decl.target.is_some() {
            continue;
        }
        let import_path = provider_file.interner.resolve(decl.path);
        match super::resolve_import(
            state.spec,
            state.library_resolver,
            &provider_file.path,
            import_path,
        ) {
            super::ImportResolution::Local(dep_path)
            | super::ImportResolution::Template { path: dep_path, .. } => {
                let Some(carried) = state.live_provider_units_by_path.get(&dep_path) else {
                    visiting.remove(provider_source);
                    return Err(LazyEnsureOutcome::Fallback(
                        FrontendSkipMissReason::LazyReloadFailed {
                            source: provider_source.to_owned(),
                            detail: format!(
                                "missing live provider handle for local import `{import_path}`"
                            ),
                        },
                    ));
                };
                current_providers.insert(import_path, carried.clone());
            }
            super::ImportResolution::Library(_) => {
                allowed_external_providers.insert(import_path.to_owned());
            }
            super::ImportResolution::Unsupported | super::ImportResolution::Error(_) => {
                visiting.remove(provider_source);
                return Err(LazyEnsureOutcome::Fallback(
                    FrontendSkipMissReason::LazyReloadFailed {
                        source: provider_source.to_owned(),
                        detail: format!("unresolved import `{import_path}` during lazy reload"),
                    },
                ));
            }
        }
    }

    let mut file_config = match provider_file.locale_pack.as_ref() {
        Some(pack) if provider_file.locale_declared => state
            .session
            .config
            .clone()
            .with_resolved_locale_pack(pack.clone()),
        Some(pack) => state.session.config.clone().with_locale_pack(pack.clone()),
        None => state.session.config.clone(),
    }
    .with_explicit_edition(provider_file.edition);
    if let Some(routes_res) = provider_file
        .frontmatter
        .as_ref()
        .and_then(radix_module::driver::FileFrontmatter::routes_result)
    {
        match routes_res {
            Ok(file_routes) => file_config.route_aliases.extend(file_routes),
            Err(message) => {
                visiting.remove(provider_source);
                return Err(LazyEnsureOutcome::Fallback(
                    FrontendSkipMissReason::LazyReloadFailed {
                        source: provider_source.to_owned(),
                        detail: format!("invalid frontmatter routes: {message}"),
                    },
                ));
            }
        }
    }
    let library_roots: BTreeSet<PathBuf> = provider_file
        .library_imports
        .iter()
        .chain(provider_file.expanded_library_imports.iter())
        .filter_map(|import| {
            import
                .module
                .interface_path
                .ancestors()
                .find(|ancestor| ancestor.join(crate::MANIFEST_FILE).is_file())
                .map(Path::to_path_buf)
        })
        .collect();
    for (route, symbols) in
        radix_module::program::compile::load_library_annotation_bindings_for_config(
            &file_config,
            &library_roots,
            None,
        )
    {
        file_config
            .lint_annotation_bindings
            .entry(route)
            .or_default()
            .extend(symbols);
    }
    #[cfg(feature = "mir-clif")]
    let file_config = file_config.with_defer_imported_praefixum();
    let numeric_policy = crate::qualify::package_numeric_specialize_policy(file_config.target);
    let file_config = file_config.with_cross_module_numeric_specialize_policy(numeric_policy);
    let file_session = state.session.re_wrap(file_config);
    let kernel_template_admissions = state
        .export_surfaces_by_path
        .get(&provider_file.path)
        .map(PackageKernelTemplateAdmissions::from_export_surface)
        .unwrap_or_default();
    let namespace_exports = match namespace_exports_for_file(
        state.spec,
        provider_file,
        state.export_surfaces_by_path,
        state.library_resolver,
        state.library_cache,
    ) {
        Ok(exports) => exports,
        Err(diag) => {
            visiting.remove(provider_source);
            return Err(LazyEnsureOutcome::Fallback(
                FrontendSkipMissReason::LazyReloadFailed {
                    source: provider_source.to_owned(),
                    detail: format!("failed to build namespace exports: {}", diag.message),
                },
            ));
        }
    };
    let mut file_interfaces = match file_interfaces_for_file(
        state.spec,
        provider_file,
        state.files_by_path,
        state.library_resolver,
        state.library_cache,
        state.analyzed_interfaces_by_path,
        state.failed_interface_paths,
    ) {
        Ok(Some(interfaces)) => interfaces,
        Ok(None) => {
            visiting.remove(provider_source);
            return Err(LazyEnsureOutcome::Fallback(
                FrontendSkipMissReason::LazyReloadFailed {
                    source: provider_source.to_owned(),
                    detail: "missing dependency interface while building lazy-reload contract"
                        .to_owned(),
                },
            ));
        }
        Err(diag) => {
            visiting.remove(provider_source);
            return Err(LazyEnsureOutcome::Fallback(
                FrontendSkipMissReason::LazyReloadFailed {
                    source: provider_source.to_owned(),
                    detail: format!("failed to build file interfaces: {}", diag.message),
                },
            ));
        }
    };
    let needs_deprecated_console = radix_module::semantic::deprecated_io::required(
        &provider_file.program,
        &provider_file.interner,
    )
    .is_some();
    if needs_deprecated_console
        && let Err(diag) = crate::library::install_deprecated_console(
            &provider_file.path,
            &mut file_interfaces,
            state.library_resolver,
            state.library_cache,
        )
    {
        visiting.remove(provider_source);
        return Err(LazyEnsureOutcome::Fallback(
            FrontendSkipMissReason::LazyReloadFailed {
                source: provider_source.to_owned(),
                detail: format!(
                    "failed to install implicit console interface: {}",
                    diag.message
                ),
            },
        ));
    }
    let namespace_seams =
        namespace_seams_for_file(state.spec, provider_file, state.library_resolver);
    let namespace_declarations = match namespace_declarations_for_file(
        state.spec,
        provider_file,
        state.declaration_surfaces_by_path,
        state.library_resolver,
        state.library_cache,
    ) {
        Ok(declarations) => declarations,
        Err(diag) => {
            visiting.remove(provider_source);
            return Err(LazyEnsureOutcome::Fallback(
                FrontendSkipMissReason::LazyReloadFailed {
                    source: provider_source.to_owned(),
                    detail: format!("failed to build namespace declarations: {}", diag.message),
                },
            ));
        }
    };
    let contract = ModuleImportContract {
        namespace_exports,
        file_interfaces,
        namespace_seams,
        namespace_declarations,
        default_import_names: provider_file.default_import_names.clone(),
        ..ModuleImportContract::default()
    };
    let Some(persisted_entry) = state
        .lazy_ctx
        .admission_record
        .manifest_metadata
        .modules
        .iter()
        .find(|entry| entry.source == provider_source)
    else {
        visiting.remove(provider_source);
        return Err(LazyEnsureOutcome::Fallback(
            FrontendSkipMissReason::LazyReloadFailed {
                source: provider_source.to_owned(),
                detail: "module absent from baseline admission record".to_owned(),
            },
        ));
    };
    let relocation_table = match crate::ir_cache::ImportedReferenceTable::new(
        persisted_entry.artifact.module.clone(),
        Vec::new(),
    ) {
        Ok(table) => table,
        Err(err) => {
            visiting.remove(provider_source);
            return Err(LazyEnsureOutcome::Fallback(
                FrontendSkipMissReason::LazyReloadFailed {
                    source: provider_source.to_owned(),
                    detail: format!("failed to construct relocation table: {err}"),
                },
            ));
        }
    };
    let mut provider_exports = crate::ir_cache::ProviderExportMap::new();
    for dep_source in local_edges.values() {
        let Some(dep_entry) = state
            .lazy_ctx
            .admission_record
            .manifest_metadata
            .modules
            .iter()
            .find(|entry| entry.source == *dep_source)
        else {
            continue;
        };
        let dep_table = if let Some(skip_ev) = dep_entry.frontend_skip.as_ref() {
            crate::ir_cache::ProviderModuleExports::from_declaration_summary(
                &skip_ev.declaration_summary,
                dep_entry.payload_digest.clone(),
                &BTreeMap::new(),
            )
        } else {
            crate::ir_cache::ProviderModuleExports::new(
                dep_entry.artifact.module.package.clone(),
                dep_entry.artifact.module.clone(),
                dep_entry.payload_digest.clone(),
            )
        };
        match dep_table {
            Ok(exports) => provider_exports.replace_provider(exports),
            Err(err) => {
                visiting.remove(provider_source);
                return Err(LazyEnsureOutcome::Fallback(
                    FrontendSkipMissReason::LazyReloadFailed {
                        source: provider_source.to_owned(),
                        detail: format!(
                            "failed to construct provider export map for `{dep_source}`: {err}"
                        ),
                    },
                ));
            }
        }
    }
    let request = AnalyzeRequest {
        cli_program: None,
        contract,
    };
    let reload_req = crate::ir_cache::LazyProviderReloadRequest {
        session: &file_session,
        request: &request,
        admissions: &kernel_template_admissions,
        source_text: &provider_file.raw_source,
        current_providers: &current_providers,
        allowed_external_providers: &allowed_external_providers,
        relocation_table: Some(&relocation_table),
        provider_exports: Some(&provider_exports),
    };

    let reconstructed =
        match crate::ir_cache::reload_cached_provider(state.lazy_ctx, provider_source, &reload_req)
        {
            Ok(unit) => unit,
            Err(crate::ir_cache::LazyReloadFailure::Fallback { source, detail }) => {
                visiting.remove(provider_source);
                return Err(LazyEnsureOutcome::Fallback(
                    FrontendSkipMissReason::LazyReloadFailed { source, detail },
                ));
            }
            Err(crate::ir_cache::LazyReloadFailure::Diagnostics(diags)) => {
                visiting.remove(provider_source);
                return Err(LazyEnsureOutcome::Diagnostics(diags));
            }
        };

    let mut analysis = reconstructed.unit;
    let export_identity = crate::file_interface::ExportIdentityContext {
        provider: "package".to_owned(),
        package: state.package_name.map(str::to_owned),
        module_path: provider_file.module_segments.clone(),
    };
    analysis.module_identity = Some(radix_module::file_interface::InterfaceLibraryIdentity {
        provider: export_identity.provider.clone(),
        package: export_identity.package.clone(),
        module_path: export_identity.module_path.clone(),
    });
    let export_names = match state.nodes.get(&provider_id) {
        Some(IncrementalPackageNode::Skipped(node)) => node.export_names.clone(),
        _ => Vec::new(),
    };
    let mut file_interface = match crate::file_interface::extract_file_interface_with_identity(
        &analysis,
        &export_names,
        &provider_file.path.display().to_string(),
        Some(&export_identity),
    ) {
        Ok(interface) => interface,
        Err(diag) => {
            visiting.remove(provider_source);
            return Err(LazyEnsureOutcome::Fallback(
                FrontendSkipMissReason::LazyReloadFailed {
                    source: provider_source.to_owned(),
                    detail: format!("failed to extract reloaded interface: {}", diag.message),
                },
            ));
        }
    };
    crate::file_interface::attach_device_source_bodies(&mut file_interface, &analysis);
    let carried = radix_module::driver::CarriedProviderUnit::Unit(std::sync::Arc::new(
        std::sync::Mutex::new(crate::ir_cache::provider_unit_from_analyzed(&analysis)),
    ));
    state
        .analyzed_interfaces_by_path
        .insert(provider_file.path.clone(), file_interface);
    state
        .live_provider_units_by_path
        .insert(provider_file.path.clone(), carried.clone());
    state
        .provider_carriage_minted
        .insert((provider_file.path.clone(), false), carried);
    state.skipped_sources.remove(provider_source);
    state.skipped_ids_by_source.remove(provider_source);
    state
        .reloaded_lazy_sources
        .insert(provider_source.to_owned());

    if let Some(IncrementalPackageNode::Skipped(skipped_node)) = state.nodes.remove(&provider_id) {
        state.nodes.insert(
            provider_id,
            IncrementalPackageNode::ReloadedLazy(skipped_node),
        );
        *state.skipped_count = state.skipped_count.saturating_sub(1);
        *state.reloaded_lazy_count += 1;
    }

    visiting.remove(provider_source);
    Ok(())
}

fn portable_relative_path(name: &str) -> String {
    Path::new(name)
        .file_name()
        .and_then(|file| file.to_str())
        .unwrap_or(name)
        .to_owned()
}
