use super::*;
use crate::mir::cli_plan::SharedNominalKey;

/// Sorted definition identities this unit contributes a signature for but no body.
///
/// Package linking reserves one destination identity per linked source, so a signature whose
/// definition has no program or template body must travel with the unit's own sources; otherwise
/// `collect_remapped_validation` refuses it as a foreign identity. Companion templates flag
/// themselves on the identity, while contract methods are recorded in validation metadata
/// because a contract declares no body at all. The ordering-bound sentinel signature is keyed
/// by the contract's own definition, so its reservation keeps a linked template's bound call
/// rewriting to the identity its signature travels under. A declaration need not intern its own
/// interface type, so the source HIR supplies those identities separately.
fn signature_only_sources(
    lowered: &LoweredMirUnit<'_>,
    declared_interfaces: &HashSet<DefId>,
) -> Vec<DefId> {
    let validation = lowered.validated.validation();
    let types = validation.types.as_table();
    let interface_defs: Vec<DefId> = (0..types.type_count())
        .filter_map(
            |index| match types.get(TypeId(u32::try_from(index).unwrap_or(u32::MAX))) {
                Type::Interface(def) => Some(*def),
                _ => None,
            },
        )
        .collect();
    let mut sources: Vec<DefId> = validation
        .functions
        .keys()
        .copied()
        .filter(|def| {
            def.is_companion()
                || validation.contract_method_defs.contains(def)
                || interface_defs.contains(def)
                || declared_interfaces.contains(def)
        })
        .collect();
    sources.sort_unstable_by_key(|def| def.0);
    sources
}

fn interface_definitions(hir: &radix_module::hir::HirModule) -> HashSet<DefId> {
    hir.items
        .iter()
        .filter_map(|item| matches!(item.kind, HirItemKind::Interface(_)).then_some(item.def_id))
        .collect()
}

/// Map the ordering sentinel only when the entry imported this exact interface.
fn imported_ordering_source(
    source: &AnalyzedModule,
    identity: Option<&radix_module::file_interface::InterfaceLibraryIdentity>,
    entry: &AnalyzedModule,
    declared: &HashSet<DefId>,
) -> Option<(DefId, DefId)> {
    let (def, target, identity) = (
        source.types.ordering_contract?,
        entry.types.ordering_contract?,
        identity?,
    );
    if !declared.contains(&def) {
        return None;
    }
    let symbol = source.resolver.get_symbol(def)?;
    let name = entry
        .interner
        .lookup(source.interner.resolve(symbol.name))?;
    let imported = entry.resolver.imported_nominal_type_by_identity(
        InterfaceNominalKind::Interface,
        Some(identity),
        name,
    )?;
    matches!(entry.types.get(imported), Type::Interface(id) if *id == target)
        .then_some((def, target))
}

/// Lower and merge a linked, qualified package using the selected entry's arenas.
///
/// `entry_id` must identify a retained node. The driver must reject analysis errors and rewrite
/// package-unit namespace uses before calling; `links` and `cli_plan` must come from that same
/// package. Cached library analyses are rewritten here. CLI record/default metadata and
/// `kernel_lowering` are forwarded to single-module lowering; `infer_kernel_helpers` enables its
/// eligible-helper inference rather than selecting a device backend. `no_fuse` controls
/// backward-bundle application, not reachability pruning.
///
/// Siblings and libraries contribute imported semantic types, symbols, and validation facts
/// before the entry lowers. Linked libraries are then pruned by a cross-library reachability
/// fixpoint. Function IDs are shifted past executable, template, and device-metadata IDs;
/// package generics are instantiated incrementally and once more after all appends. Success
/// returns revalidated MIR with the merged companion metadata, optionally replacing the root
/// CLI entry with the selected zero-argument command call. Package siblings are retained in full;
/// the reachability pruning here applies only to linked libraries.
///
/// The order is significant: transplant bindings/defaults while analyses are borrowable, lower
/// and rehome non-entry units while the entry arenas can grow, prune libraries, then lower the
/// entry against those extended arenas. Appending and specialization operate on owned MIR parts,
/// not on independently mutable validated programs.
///
/// This consumes sibling nodes from `package.nodes` and mutates entry/cache analyses and arenas.
/// It does not restore those inputs on error or support retrying the same mutated analysis as
/// though it were fresh. The returned lifetime is tied to the mutable package borrow.
///
/// # Errors
///
/// Returns source-associated diagnostics for missing entry/link identities, unsupported constant
/// or default transplantation, library loading/analysis, single-module lowering, type snapshots,
/// ID overflow, generic/device composition, CLI dispatch selection, or rewritten-MIR validation.
/// No partially merged carrier is returned on failure.
///
/// # Panics
///
/// Coherent arena handles and a nonexhausted synthetic-definition range are required. Invalid
/// type/index/symbol handles can panic during lookup or validation; synthetic allocation uses
/// ordinary addition and can panic on overflow when overflow checks are enabled.
pub(crate) fn lower_package_units<'a>(
    package: &'a mut AnalyzedProgram,
    entry_id: &ModuleId,
    links: &PackageMirLinks,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    cli_plan: &CliPackagePlan,
    no_fuse: bool,
    kernel_lowering: KernelLowering,
    infer_kernel_helpers: bool,
) -> Result<LoweredMirUnit<'a>, Vec<Diagnostic>> {
    let PackageUnitOutput::Merged(unit) = lower_package_units_with_mode(
        package,
        entry_id,
        links,
        library_resolver,
        library_cache,
        cli_plan,
        no_fuse,
        kernel_lowering,
        infer_kernel_helpers,
        false,
    )?
    else {
        return Err(vec![crate::package_diagnostic_error(
            "internal invariant: expected merged package MIR",
        )]);
    };
    Ok(unit)
}

#[path = "external_package.rs"]
mod external;
#[path = "space_method_imports.rs"]
mod space_method_imports;
pub use external::{
    ExternalMirLink, ExternalMirNominal, ExternalMirPackage, ExternalMirProvider, ExternalMirUnit,
};
use space_method_imports::{ImportedSpaceMethods, imported_space_methods_for_caller};

pub(in crate::mir) enum PackageUnitOutput<'a> {
    Merged(LoweredMirUnit<'a>),
    Portable(ExternalMirPackage),
}

fn stage_library_unit(
    lowered: LoweredMirUnit<'_>,
    template_tokens: &mut HashMap<
        DefId,
        radix_module::runtime_contract::display_tokens::DisplayTokens,
    >,
) -> LibraryMirParts {
    record_template_display_tokens(
        template_tokens,
        &lowered.generic_templates,
        &lowered.display_tokens,
    );
    let (program, mut validation) = lowered.validated.into_parts();
    let carried_ranges = std::mem::take(&mut validation.carried_ranges);
    let proven_int_ranges = std::mem::take(&mut validation.proven_int_ranges);
    LibraryMirParts {
        program,
        display_tokens: validation.display_tokens.clone(),
        environments: lowered.closure_environments,
        templates: lowered.generic_templates,
        generic_params: lowered.generic_params,
        tensor_edge_policy_metadata: lowered.tensor_edge_policy_metadata,
        device_function_metadata: lowered.device_function_metadata,
        monomorphizations: lowered.monomorphizations,
        carried_ranges,
        proven_int_ranges,
    }
}

pub(in crate::mir) fn lower_package_units_with_mode<'a>(
    package: &'a mut AnalyzedProgram,
    entry_id: &ModuleId,
    links: &PackageMirLinks,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    cli_plan: &CliPackagePlan,
    no_fuse: bool,
    kernel_lowering: KernelLowering,
    infer_kernel_helpers: bool,
    portable: bool,
) -> Result<PackageUnitOutput<'a>, Vec<Diagnostic>> {
    lower_package_units_with_host_mir_cache(
        package,
        entry_id,
        links,
        library_resolver,
        library_cache,
        cli_plan,
        no_fuse,
        kernel_lowering,
        infer_kernel_helpers,
        portable,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(in crate::mir) fn lower_package_units_with_host_mir_cache<'a>(
    package: &'a mut AnalyzedProgram,
    entry_id: &ModuleId,
    links: &PackageMirLinks,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    cli_plan: &CliPackagePlan,
    no_fuse: bool,
    kernel_lowering: KernelLowering,
    infer_kernel_helpers: bool,
    portable: bool,
    host_mir_cache: Option<&crate::ir_cache::HostMirCacheContext<'_>>,
    wasm32_answer_roots: bool,
) -> Result<PackageUnitOutput<'a>, Vec<Diagnostic>> {
    /// Sibling MIR staged until the entry has finished allocating its merged arenas.
    struct PendingUnit<'a> {
        /// Rehomed semantic identities with still-unit-local MIR function IDs.
        lowered: LoweredMirUnit<'a>,
        /// Selected CLI command in local MIR IDs, or no command in this sibling.
        dispatch_function: Option<MirFunctionId>,
    }

    // The package's rewritten unit HIR references
    // linked library functions through package-MIR synthetic def ids
    // (`Path(synthetic)` namespace-call targets and const data-member
    // references). That set seeds the library-function reachability closure
    // below. Libraries still lower in full; only reachable MIR bodies are retained for merge.
    let mut reachable_seed = collect_package_synthetic_references(package);
    collect_sink_method_references(package, &links.method_targets, &mut reachable_seed);
    collect_tensor_edge_policy_callback_references(
        package,
        &links.method_targets,
        &mut reachable_seed,
    );

    let other_ids = package
        .nodes
        .keys()
        .filter(|id| *id != entry_id)
        .cloned()
        .collect::<Vec<_>>();
    let mut others = BTreeMap::new();
    for id in other_ids {
        if let Some(node) = package.nodes.remove(&id) {
            others.insert(id, node);
        }
    }
    let Some(entry) = package.nodes.get_mut(entry_id) else {
        return Err(vec![crate::package_diagnostic_error(
            "internal invariant: entry id selected from program nodes",
        )]);
    };
    let mut next_synthetic = links.next_synthetic;
    // Transplant defaults into the entry and sibling callers before data-member
    // injection so consts referenced only inside transplanted default expressions
    // are also discovered when computing each unit's needed data members.
    let entry_imported_function_params = imported_function_params_for_caller(
        &entry.path,
        &mut entry.analysis,
        others.values(),
        links,
        library_resolver,
        library_cache,
    )?;
    let entry_imported_space_methods = imported_space_methods_for_caller(
        &entry.path,
        &mut entry.analysis,
        others.values(),
        links,
        library_resolver,
        library_cache,
        &mut next_synthetic,
    )?;
    let mut entry_extra_const_refs = HashSet::new();
    collect_default_param_paths(&entry_imported_function_params, &mut entry_extra_const_refs);
    // Linked const data members (sibling units + libraries) referenced by the
    // entry (or its transplanted defaults) are transplanted into the entry
    // analysis before the entry lowers so rewritten `Path(synthetic_def)` reads
    // materialize through the entry's top-level-const seam without leaking
    // unrelated modules' nominal types into this unit.
    inject_package_data_members(
        &entry.path,
        &mut entry.analysis,
        others.values(),
        links,
        library_resolver,
        library_cache,
        &entry_extra_const_refs,
    )?;
    let entry_path = entry.path.clone();
    // Transplant defaults into each sibling caller before lowering begins.
    // The lowered units retain borrows into their map nodes until package
    // merging, so keep those owners in `others` while doing this id-driven
    // remove/inspect/reinsert pass.
    let sibling_ids: Vec<ModuleId> = others.keys().cloned().collect();
    let mut sibling_imported_function_params = HashMap::new();
    let mut sibling_imported_space_methods = HashMap::new();
    for id in &sibling_ids {
        let Some((_, mut unit)) = others.remove_entry(id) else {
            continue;
        };
        let unit_path = unit.path.clone();
        let imported_function_params = imported_function_params_for_caller(
            &unit_path,
            &mut unit.analysis,
            std::iter::once(&*entry).chain(others.values()),
            links,
            library_resolver,
            library_cache,
        )?;
        let imported_space_methods = imported_space_methods_for_caller(
            &unit_path,
            &mut unit.analysis,
            std::iter::once(&*entry).chain(others.values()),
            links,
            library_resolver,
            library_cache,
            &mut next_synthetic,
        )?;
        others.insert(id.clone(), unit);
        sibling_imported_function_params.insert(unit_path.clone(), imported_function_params);
        sibling_imported_space_methods.insert(unit_path, imported_space_methods);
    }
    // The same const rewrite also fires inside SIBLING units: a reader unit's
    // function body referencing another unit's exported const
    // (`k between keys.KEYS`) was rewritten to `Path(synthetic)`, so transplant
    // only the linked consts reachable from each sibling (and its transplanted
    // default expressions) before it lowers.
    if !links.data_members.is_empty() {
        for id in &sibling_ids {
            let Some((_, mut reader)) = others.remove_entry(id) else {
                return Err(vec![crate::package_diagnostic_error(
                    "internal invariant: reader id from map",
                )]);
            };
            let mut extra_refs = HashSet::new();
            if let Some(params) = sibling_imported_function_params.get(&reader.path) {
                collect_default_param_paths(params, &mut extra_refs);
            }
            let injection = inject_package_data_members(
                &reader.path,
                &mut reader.analysis,
                std::iter::once(&*entry).chain(others.values()),
                links,
                library_resolver,
                library_cache,
                &extra_refs,
            );
            others.insert(id.clone(), reader);
            injection?;
        }
    }

    let mut pending = Vec::new();
    let mut extra_validation = RemappedValidation::default();
    let mut shared_nominals: HashMap<SharedNominalKey, TypeId> = HashMap::new();
    // Variants of an enum only the shared-nominal fallback knows have no resolver children;
    // one destination per `(home_identity, enum, variant)` keeps every unit's copies identical
    // without colliding across distinct modules.
    let mut shared_variants: HashMap<(SharedNominalKey, String), DefId> = HashMap::new();
    // Imported-device routes join synthetic template sources:
    // seeded from the linker's library join, extended by each lowered unit's
    // module-owned route map.
    let mut imported_device_routes = links.imported_device_routes.clone();
    // The consumer units' own device roles (full role map, private
    // helpers included) and public Kernel launch-entry sources, keyed by the
    // merged program's source DefIds. Collected at each unit's `lower_unit`
    // site while its analysis is freely borrowable; consumed by the
    // package-seam composition as the leaf-tail union with the routes.
    let mut consumer_device_roles: HashMap<DefId, radix_mir::MirDeviceRole> = HashMap::default();
    let mut consumer_launch_entries: HashSet<DefId> = HashSet::default();
    // Mutable copy of the link sources: the library-lowering pass extends it
    // with synthetic ids for auto-generated sub-companion sources.
    let mut source_rewrites = links.sources.clone();

    let mut rewritten_libraries: HashSet<PathBuf> = HashSet::new();
    let mut library_referenced_synthetics = HashSet::new();
    crate::mir::air_specialize::collect_referenced_paths(
        &entry.analysis.hir,
        &mut library_referenced_synthetics,
    );
    for unit in others.values() {
        crate::mir::air_specialize::collect_referenced_paths(
            &unit.analysis.hir,
            &mut library_referenced_synthetics,
        );
    }
    for library in &links.libraries {
        if rewritten_libraries.contains(&library.path) {
            continue;
        }
        let mut rewrite_diagnostics = Vec::new();
        if let Err(diag) = with_library_cached_analysis_mut(
            &library.import,
            library_resolver,
            library_cache,
            |analysis, _| {
                if let Err(errors) = rewrite_analysis_namespace_calls(
                    &library.path,
                    analysis,
                    &links.calls,
                    &links.data_member_targets,
                    &links.namespaces,
                    &links.method_targets,
                ) {
                    rewrite_diagnostics.extend(errors);
                    return Ok(());
                }
                crate::mir::air_specialize::rewrite_analysis_instance_calls(
                    &library.path,
                    analysis,
                    &links.air_calls,
                );
                crate::mir::air_specialize::collect_referenced_paths(
                    &analysis.hir,
                    &mut library_referenced_synthetics,
                );
                Ok(())
            },
        ) {
            return Err(vec![diag]);
        }
        if !rewrite_diagnostics.is_empty() {
            return Err(rewrite_diagnostics);
        }
        rewritten_libraries.insert(library.path.clone());
    }
    // Cached library analyses sit outside `others`, and their namespace const
    // reads were just rewritten to `Path(synthetic)` above. Transplant their
    // imported-call defaults first, then inject only the linked consts
    // reachable from each library's HIR or transplanted default expressions
    // while package source analyses are still borrowable (pending sibling MIR
    // retains their borrows below).
    let mut library_imported_function_params: HashMap<
        PathBuf,
        std::sync::Arc<HashMap<DefId, Vec<radix_mir_lower::lower::ImportedCallableParam>>>,
    > = HashMap::new();
    let mut library_imported_space_methods: HashMap<PathBuf, ImportedSpaceMethods> = HashMap::new();
    for library in &links.libraries {
        if library_imported_function_params.contains_key(&library.path) {
            continue;
        }
        let mut diagnostics = Vec::new();
        let mut collected_params = None;
        let mut collected_space_methods = None;
        with_library_cached_analysis_mut(
            &library.import,
            library_resolver,
            library_cache,
            |analysis, cache| {
                let imported_params = match imported_function_params_for_caller(
                    &library.path,
                    analysis,
                    std::iter::empty::<&AnalyzedProgramNode>(),
                    links,
                    library_resolver,
                    cache,
                ) {
                    Ok(parameters) => parameters,
                    Err(errors) => {
                        diagnostics.extend(errors);
                        return Ok(());
                    }
                };
                let imported_space_methods = match imported_space_methods_for_caller(
                    &library.path,
                    analysis,
                    std::iter::empty::<&AnalyzedProgramNode>(),
                    links,
                    library_resolver,
                    cache,
                    &mut next_synthetic,
                ) {
                    Ok(methods) => methods,
                    Err(errors) => {
                        diagnostics.extend(errors);
                        return Ok(());
                    }
                };
                if !links.data_members.is_empty() {
                    let mut extra_refs = HashSet::new();
                    collect_default_param_paths(&imported_params, &mut extra_refs);
                    if let Err(errors) = inject_package_data_members(
                        &library.path,
                        analysis,
                        std::iter::once(&*entry).chain(others.values()),
                        links,
                        library_resolver,
                        cache,
                        &extra_refs,
                    ) {
                        diagnostics.extend(errors);
                    }
                }
                collected_params = Some(imported_params);
                collected_space_methods = Some(imported_space_methods);
                Ok(())
            },
        )
        .map_err(|diagnostic| vec![diagnostic])?;
        if !diagnostics.is_empty() {
            return Err(diagnostics);
        }
        if let Some(imported_params) = collected_params {
            library_imported_function_params.insert(library.path.clone(), imported_params);
        }
        if let Some(imported_space_methods) = collected_space_methods {
            library_imported_space_methods.insert(library.path.clone(), imported_space_methods);
        }
    }
    let air_import_plan = if super::air_backward::any_unit_has_backward(
        &entry.analysis,
        &others,
        links,
        library_resolver,
        library_cache,
    ) {
        super::air_backward::collect_air_import_plan(
            &entry_path,
            &entry.analysis,
            &entry.file_interface,
            &others,
            links,
            library_resolver,
            library_cache,
            &mut source_rewrites,
            &mut next_synthetic,
        )
    } else {
        super::air_backward::AirImportPlan::default()
    };

    if portable {
        return external::capture_units(
            entry,
            &mut others,
            links,
            library_resolver,
            library_cache,
            cli_plan,
            no_fuse,
            kernel_lowering,
            infer_kernel_helpers,
            &air_import_plan,
            &source_rewrites,
            &entry_imported_function_params,
            &sibling_imported_function_params,
            &library_imported_function_params,
            &entry_imported_space_methods,
            &sibling_imported_space_methods,
            &library_imported_space_methods,
            &library_referenced_synthetics,
        )
        .map(PackageUnitOutput::Portable);
    }

    let mut library_parts: Vec<LibraryMirParts> = Vec::new();
    // Display tokens of the file that defines each generic template, keyed by
    // the template's source DefId (stable across id shifts and pruning).
    let mut template_tokens: HashMap<
        DefId,
        radix_module::runtime_contract::display_tokens::DisplayTokens,
    > = HashMap::new();

    let host_mir_lookup_session =
        host_mir_cache.and_then(|ctx| ctx.cache.open_lookup_session().ok());
    let mut pending_host_mir_publishes: Vec<(crate::ir_cache::HostMirCacheKeyInputs, Vec<u8>)> =
        Vec::new();

    for unit in others.values_mut() {
        let unit_path = unit.path.clone();
        let imported_function_params = sibling_imported_function_params
            .get(&unit_path)
            .cloned()
            .unwrap_or_else(|| std::sync::Arc::new(HashMap::new()));
        let imported_space_methods = sibling_imported_space_methods
            .get(&unit_path)
            .cloned()
            .unwrap_or_default();
        let source_exports = exported_nominal_names(&unit.file_interface);
        let source_declared = declared_nominal_defs(&unit.analysis.hir);
        let declared_interfaces = interface_definitions(&unit.analysis.hir);
        let ordering_source = imported_ordering_source(
            &unit.analysis,
            unit.file_interface.identity.as_ref(),
            &entry.analysis,
            &declared_interfaces,
        );

        // Build the canonical nominal remap while the
        // source analysis is freely borrowable (lowering mutates it below).
        let nominal_map = match build_nominal_remap(
            &unit.analysis.types,
            &unit.analysis.interner,
            &unit.analysis.resolver,
            unit.file_interface.identity.as_ref(),
            &source_exports,
            &source_declared,
            &entry.analysis,
            &shared_nominals,
        ) {
            Ok(map) => map,
            Err(message) => {
                return Err(vec![mir_issue_diag(
                    &unit_path,
                    "package_mir_nominal_identity_unknown",
                    message,
                )]);
            }
        };
        // Variants need their own canonical destinations alongside nominal types.
        let variant_remaps = match build_variant_remap(
            &unit.analysis.interner,
            &unit.analysis.resolver,
            unit.file_interface.identity.as_ref(),
            &source_exports,
            &entry.analysis,
            &shared_nominals,
            &shared_variants,
        ) {
            Ok(remaps) => remaps,
            Err(message) => {
                return Err(vec![mir_issue_diag(
                    &unit_path,
                    "package_mir_variant_identity_unknown",
                    message,
                )]);
            }
        };
        let VariantRemaps {
            variants: variant_remap,
            enums: enum_def_remap,
            names: variant_names,
        } = variant_remaps;
        let source_names = source_nominal_names(
            &unit.analysis.types,
            &unit.analysis.interner,
            &unit.analysis.resolver,
            unit.file_interface.identity.as_ref(),
            &source_declared,
            &source_exports,
        );
        // Collect this sibling unit's own device facts before
        // lowering takes the mutable analysis borrow. Keys remap through the
        // same `source_rewrites` map `rewrite_program_sources` applies to
        // this unit's lowered program, so they join the merged program's
        // synthetic template sources.
        if kernel_lowering == KernelLowering::Device {
            collect_consumer_device_facts(
                &unit.analysis,
                &unit_path,
                Some(&source_rewrites),
                &mut consumer_device_roles,
                &mut consumer_launch_entries,
            );
        }
        source_rewrites.extend(imported_method_source_rewrites(
            &unit.analysis,
            &unit_path,
            &links.method_targets,
        ));
        let sibling_imported_air = super::air_backward::materialize_for_caller(
            &unit_path,
            &mut unit.analysis,
            &air_import_plan,
            &source_rewrites,
        )
        .map_err(|message| vec![mir_lowering_diag(&unit_path, message)])?;
        let assoc_resolver = unit.analysis.resolver.clone();
        let binding_names = size_binding_names(&unit.analysis.hir, &unit.analysis.interner);
        let forward_roots = super::air_backward::forward_roots(&unit_path, &air_import_plan);
        let mut lowered = if let Some(cache_ctx) = host_mir_cache {
            lower_local_unit_with_host_mir_cache(
                unit,
                &unit_path,
                &cli_plan.entry_records,
                no_fuse,
                kernel_lowering,
                infer_kernel_helpers,
                &imported_function_params,
                &imported_space_methods,
                &sibling_imported_air,
                &forward_roots,
                &source_rewrites,
                cache_ctx,
                host_mir_lookup_session.as_ref(),
                &mut pending_host_mir_publishes,
            )?
        } else {
            lower_unit_with_air_imports(
                unit,
                &cli_plan.entry_records,
                no_fuse,
                kernel_lowering,
                infer_kernel_helpers,
                &imported_function_params,
                &imported_space_methods,
                &sibling_imported_air,
                &forward_roots,
                None,
                &HashMap::new(),
                false,
            )?
        };
        // Use the post-lowering interner: synthesized runtime/diagnostic text, such as format
        // templates and length-mismatch messages, need not exist in the analyzed interner.
        let source_interner = lowered.interner.clone();
        let lowered_source_types = TypeTable::from_snapshot(
            lowered.validated.validation().types.snapshot(),
        )
        .map_err(|message| {
            vec![mir_issue_diag(
                &unit_path,
                "package_mir_source_types_snapshot",
                message,
            )]
        })?;
        // This unit's module-owned route map was transferred
        // into the lowered unit instead of being dropped; join it to the
        // linker's synthetic template sources for this caller now, while the
        // unit path is in hand.
        imported_device_routes.extend(joined_imported_device_routes(
            &lowered.imported_device_routes,
            links,
            &unit_path,
        ));
        lowered.imported_device_routes.clear();
        // Sibling struct/union literals constructed in the source analysis
        // carry the source `DefId` in aggregate kinds and interned types; the
        // merged program's metadata is keyed by the entry's canonical nominal
        // def, so leftover unions ride the same (kind, name) remap instead of
        // intern-colliding on source-local DefIds.
        let mut nominal_def_remap = build_nominal_def_remap(&nominal_map, &entry.analysis.types);
        for (source_enum, entry_enum) in &enum_def_remap {
            nominal_def_remap.entry(*source_enum).or_insert(*entry_enum);
        }
        let (program_structs, program_variants) = lowered_aggregate_defs(&lowered);
        complete_def_remap(
            &mut nominal_def_remap,
            source_nominal_defs(lowered.validated.validation())
                .into_iter()
                .chain(program_structs),
            &mut next_synthetic,
        );
        let mut variant_remap = variant_remap;
        complete_def_remap(
            &mut variant_remap,
            source_variant_defs(lowered.validated.validation())
                .into_iter()
                .chain(program_variants),
            &mut next_synthetic,
        );
        let mut def_remap = nominal_def_remap.clone();
        def_remap.extend(variant_remap.iter().map(|(key, dest)| (*key, *dest)));
        let param_symbols = super::intern_param_symbols(
            lowered.validated.validation().types.as_table(),
            &lowered.interner,
            &mut entry.analysis.interner,
        );
        let record_field_symbols = super::intern_record_field_symbols(
            lowered.validated.validation().types.as_table(),
            &lowered.interner,
            &mut entry.analysis.interner,
        );
        let space_refinement_spans = rehome_space_refinement_spans(
            lowered.validated.validation().types.as_table(),
            &entry.analysis.types,
        );
        let unmapped_space_refinement = std::cell::Cell::new(false);
        let source_to_entry_types = {
            let nominal = NominalImportContext {
                nominal_map: &nominal_map,
                def_remap: &def_remap,
                source_names: &source_names,
                shared_nominals: &shared_nominals,
                param_symbols: &param_symbols,
                record_field_symbols: &record_field_symbols,
                space_refinement_spans: Some(&space_refinement_spans),
                unmapped_space_refinement: &unmapped_space_refinement,
            };
            import_lowered_semantic_types(
                lowered.validated.validation().types.as_table(),
                &mut entry.analysis.types,
                Some(&nominal),
            )
        };
        if unmapped_space_refinement.get() {
            return Err(vec![mir_lowering_diag(
                &unit_path,
                "space refinement has no checked destination key",
            )]);
        }
        rehome_space_metadata(
            lowered.validated.validation().types.as_table(),
            &mut entry.analysis.types,
            &source_interner,
            &mut entry.analysis.interner,
            &source_to_entry_types,
            &nominal_def_remap,
            &variant_remap,
            &param_symbols,
            &record_field_symbols,
            &space_refinement_spans,
            &mut next_synthetic,
        )
        .map_err(|message| vec![mir_lowering_diag(&unit_path, message)])?;
        record_shared_nominals(
            &source_names,
            lowered.validated.validation().types.as_table(),
            &source_to_entry_types,
            &mut shared_nominals,
        );
        record_shared_variants(
            &source_names,
            &variant_names,
            &variant_remap,
            &mut shared_variants,
        );
        // Capture validation facts while their keys still mean source-local definitions and
        // symbols. Reserve synthetic sources for unmapped functions and generic templates
        // (including `@ radix backward` companion templates and contract methods, neither of
        // which has a body) first, so `collect_remapped_validation` maps their signatures into
        // the merged namespace instead of refusing them as foreign.
        let signature_only_sigs = signature_only_sources(&lowered, &declared_interfaces);
        extend_unmapped_library_sources(
            lowered.validated.program(),
            &lowered.generic_templates,
            &signature_only_sigs,
            &unit_path,
            &mut source_rewrites,
            &mut next_synthetic,
        );
        // Keep the entry-local sentinel out of the global synthetic destination set: its
        // numeric identity may be a different source in another unit.
        let mut unit_rewrites = source_rewrites.clone();
        if let Some((source, target)) = ordering_source {
            unit_rewrites.insert((unit_path.clone(), source), target);
        }
        let mut validation = match collect_remapped_validation(
            lowered.validated.validation(),
            &source_interner,
            &mut entry.analysis.interner,
            &source_to_entry_types,
            &nominal_def_remap,
            &variant_remap,
            &nominal_map,
            &entry.analysis.types,
            &unit_rewrites,
            &unit_path,
        ) {
            Ok(validation) => validation,
            Err((def, table)) => {
                return Err(vec![super::link_metadata_diag(&unit_path, def, table)]);
            }
        };
        collect_assoc_size_facts(
            &mut validation,
            &assoc_resolver,
            lowered.validated.validation(),
            &source_interner,
            &mut entry.analysis.interner,
            &nominal_def_remap,
            &binding_names,
        );
        lowered = remap_lowered_program_text_symbols(
            lowered,
            &source_interner,
            &mut entry.analysis.interner,
            &unit_path,
        )?;
        lowered = remap_templates_text_symbols(lowered, &mut entry.analysis.interner);
        lowered = rewrite_lowered_type_ids(
            lowered,
            &source_to_entry_types,
            &entry.analysis.types,
            &variant_remap,
            &nominal_def_remap,
            &validation,
            &unit_path,
        )?;
        if let Some(rewrite) = cli_plan
            .dispatch
            .as_ref()
            .filter(|dispatch| dispatch.unit_path == unit_path)
            .and_then(|dispatch| dispatch.record_type_rewrite.as_ref())
        {
            let dispatch_rewrites =
                imported_dispatch_type_rewrites(rewrite, &source_to_entry_types);
            // Struct/variant DefIds were remapped on the pass above. A second
            // pass through the same maps chains when a destination is also a
            // source key (imported norma:console `ConsoleOut {}` on mounted
            // commands: Construct 4099→4098→4097 while the type stays
            // Struct(4098) → E0470 "struct aggregate DefId does not match").
            // Only the CLI record TypeId substitutions remain to apply.
            lowered = rewrite_lowered_type_ids(
                lowered,
                &dispatch_rewrites,
                &entry.analysis.types,
                &HashMap::new(),
                &HashMap::new(),
                &validation,
                &unit_path,
            )?;
        }
        lowered = rewrite_lowered_shape_size_indices(
            lowered,
            &lowered_source_types,
            &mut entry.analysis.types,
            &param_symbols,
            &record_field_symbols,
            &validation,
            &unit_path,
        )?;
        lowered = rewrite_lowered_variant_defs(lowered, &variant_remap, &unit_path);
        lowered = rewrite_lowered_struct_defs(lowered, &nominal_def_remap, &unit_path);
        lowered = rewrite_lowered_program_sources(lowered, &unit_path, &unit_rewrites, &unit_path)?;
        lowered = rewrite_generic_identity(
            lowered,
            &unit_path,
            &unit_rewrites,
            &nominal_def_remap,
            links.method_targets.get(&unit_path),
        );
        ensure_unique_definition_sources(lowered.validated.program(), &unit_path)?;
        extra_validation.merge(&validation);
        let dispatch_function = selected_cli_dispatch_function(
            cli_plan,
            &unit_path,
            lowered.validated.program(),
            &source_interner,
            &entry.analysis.interner,
        );
        if dispatch_function.is_none() && links.carried_console_libraries.contains(&unit_path) {
            library_parts.push(stage_library_unit(lowered, &mut template_tokens));
        } else {
            pending.push(PendingUnit {
                lowered,
                dispatch_function,
            });
        }
    }

    // Release the shared lifetime lease before publishing newly lowered siblings so `V2Store`
    // two-lock ordering is strictly respected, then commit all missed siblings in one generation.
    drop(host_mir_lookup_session);
    if !pending_host_mir_publishes.is_empty()
        && let Some(cache_ctx) = host_mir_cache
    {
        // Fail-open publication: cache write failures must not break lowering.
        drop(cache_ctx.cache.publish_prevalidated_batch(
            &pending_host_mir_publishes,
            crate::ir_cache::PayloadEncoding::Bfab,
        ));
    }

    // Lower linked library modules before the entry, so names and types can be
    // remapped into its tables before composing the validated program.
    for library in &links.libraries {
        let mut diagnostics = Vec::new();
        // Read the library's own file interface before its cache entry is
        // lent out below: while the entry is lent, a lookup of this very key
        // misses and would re-analyze the whole library.
        let cached_interface =
            library_cached_file_interface(&library.import, library_resolver, library_cache).ok();
        with_library_cached_analysis_mut(
            &library.import,
            library_resolver,
            library_cache,
            |analysis, cache| {
                // All linked libraries were rewritten above before collecting synthetic references.
                // Build the canonical nominal remap
                // while the library analysis is freely borrowable (the entry
                // registered the library's file interface under the same
                // module identity during analysis).
                let declared_interfaces = interface_definitions(&analysis.hir);

                let source_identity = cached_interface
                    .as_ref()
                    .and_then(|interface| interface.identity.clone());
                let ordering_source = imported_ordering_source(
                    analysis,
                    source_identity.as_ref(),
                    &entry.analysis,
                    &declared_interfaces,
                );
                let source_exports = cached_interface
                    .as_ref()
                    .map(exported_nominal_names)
                    .unwrap_or_default();
                let nominal_map = match build_nominal_remap(
                    &analysis.types,
                    &analysis.interner,
                    &analysis.resolver,
                    source_identity.as_ref(),
                    &source_exports,
                    &declared_nominal_defs(&analysis.hir),
                    &entry.analysis,
                    &shared_nominals,
                ) {
                    Ok(map) => map,
                    Err(message) => {
                        diagnostics.push(mir_issue_diag(
                            &library.path,
                            "package_mir_nominal_identity_unknown",
                            message,
                        ));
                        return Ok(());
                    }
                };
                // Variants need their own canonical destinations alongside nominal types.
                let variant_remaps = match build_variant_remap(
                    &analysis.interner,
                    &analysis.resolver,
                    source_identity.as_ref(),
                    &source_exports,
                    &entry.analysis,
                    &shared_nominals,
                    &shared_variants,
                ) {
                    Ok(remaps) => remaps,
                    Err(message) => {
                        diagnostics.push(mir_issue_diag(
                            &library.path,
                            "package_mir_variant_identity_unknown",
                            message,
                        ));
                        return Ok(());
                    }
                };
                let VariantRemaps {
                    variants: variant_remap,
                    enums: enum_def_remap,
                    names: variant_names,
                } = variant_remaps;
                let source_names = source_nominal_names(
                    &analysis.types,
                    &analysis.interner,
                    &analysis.resolver,
                    source_identity.as_ref(),
                    &declared_nominal_defs(&analysis.hir),
                    &source_exports,
                );
                let library_imported_air = match super::air_backward::materialize_for_caller(
                    &library.path,
                    analysis,
                    &air_import_plan,
                    &source_rewrites,
                ) {
                    Ok(air) => air,
                    Err(message) => {
                        diagnostics.push(mir_lowering_diag(&library.path, message));
                        return Ok(());
                    }
                };
                let bundle = match super::air_backward::prepare_with_roots(
                    analysis,
                    &library_imported_air,
                    &super::air_backward::forward_roots(&library.path, &air_import_plan),
                ) {
                    Ok(bundle) => bundle,
                    Err(message) => {
                        diagnostics.push(mir_lowering_diag(&library.path, message));
                        return Ok(());
                    }
                };
                let imported_function_params = library_imported_function_params
                    .get(&library.path)
                    .cloned()
                    .unwrap_or_else(|| std::sync::Arc::new(HashMap::new()));
                let imported_space_methods = library_imported_space_methods
                    .get(&library.path)
                    .cloned()
                    .unwrap_or_default();
                let removed_templates =
                    crate::mir::air_specialize::take_unused_numeric_host_templates_in_analysis(
                        &library.path,
                        analysis,
                        links,
                        &library_referenced_synthetics,
                    );
                let cached_mir = if is_cacheable_plain_host_library_mir(analysis)
                    && bundle.is_none()
                    && imported_function_params.is_empty()
                    && imported_space_methods.is_empty()
                    && removed_templates.is_empty()
                {
                    #[cfg(feature = "hir-fhir")]
                    {
                        cached_mir_library_unit(
                            &library.path,
                            &analysis.hir,
                            &analysis.interner,
                            &radix_module::driver::PortableMirLoweringPolicy {
                                schema_version: radix_mir::sexp::serde_codec::ARENA_SCHEMA_VERSION,
                                device_kernels: false,
                                infer_kernel_helpers,
                            },
                            || {
                                crate::library::library_mir_import_contract(
                                    &library.import,
                                    library_resolver,
                                    cache,
                                )
                            },
                        )
                    }
                    #[cfg(not(feature = "hir-fhir"))]
                    {
                        None
                    }
                } else {
                    None
                };
                if cached_mir.is_some() {
                    MIR_SECTION_CACHE_HITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                }
                let assoc_resolver = analysis.resolver.clone();
                let binding_names = size_binding_names(&analysis.hir, &analysis.interner);
                let lower_step = || {
                    let mut lowered = if let Some(cached) = cached_mir {
                        cached
                    } else {
                        match lower_library_unit(
                            analysis,
                            &library.path,
                            kernel_lowering,
                            infer_kernel_helpers,
                            &imported_function_params,
                            &imported_space_methods,
                            bundle.as_ref(),
                        ) {
                            Ok(lowered) => lowered,
                            Err(errors) => {
                                diagnostics.extend(errors);
                                return;
                            }
                        }
                    };
                    let lowered_source_types = match TypeTable::from_snapshot(
                        lowered.validated.validation().types.snapshot(),
                    ) {
                        Ok(types) => types,
                        Err(message) => {
                            diagnostics.push(mir_lowering_diag(&library.path, message));
                            return;
                        }
                    };
                    if let Some(bundle) = bundle {
                        lowered =
                            match super::air_backward::apply(lowered, bundle, analysis, no_fuse) {
                                Ok(lowered) => lowered,
                                Err(message) => {
                                    diagnostics.push(mir_lowering_diag(&library.path, message));
                                    return;
                                }
                            };
                    }
                    let source_interner = lowered.interner.clone();
                    let mut nominal_def_remap =
                        build_nominal_def_remap(&nominal_map, &entry.analysis.types);
                    for (source_enum, entry_enum) in &enum_def_remap {
                        nominal_def_remap.entry(*source_enum).or_insert(*entry_enum);
                    }
                    let (program_structs, program_variants) = lowered_aggregate_defs(&lowered);
                    complete_def_remap(
                        &mut nominal_def_remap,
                        source_nominal_defs(lowered.validated.validation())
                            .into_iter()
                            .chain(program_structs),
                        &mut next_synthetic,
                    );
                    let mut variant_remap = variant_remap;
                    complete_def_remap(
                        &mut variant_remap,
                        source_variant_defs(lowered.validated.validation())
                            .into_iter()
                            .chain(program_variants),
                        &mut next_synthetic,
                    );
                    let mut def_remap = nominal_def_remap.clone();
                    def_remap.extend(variant_remap.iter().map(|(key, dest)| (*key, *dest)));
                    let param_symbols = super::intern_param_symbols(
                        lowered.validated.validation().types.as_table(),
                        &lowered.interner,
                        &mut entry.analysis.interner,
                    );
                    let record_field_symbols = super::intern_record_field_symbols(
                        lowered.validated.validation().types.as_table(),
                        &lowered.interner,
                        &mut entry.analysis.interner,
                    );
                    let space_refinement_spans = rehome_space_refinement_spans(
                        lowered.validated.validation().types.as_table(),
                        &entry.analysis.types,
                    );
                    let unmapped_space_refinement = std::cell::Cell::new(false);
                    let source_to_entry_types = {
                        let nominal = NominalImportContext {
                            nominal_map: &nominal_map,
                            def_remap: &def_remap,
                            source_names: &source_names,
                            shared_nominals: &shared_nominals,
                            param_symbols: &param_symbols,
                            record_field_symbols: &record_field_symbols,
                            space_refinement_spans: Some(&space_refinement_spans),
                            unmapped_space_refinement: &unmapped_space_refinement,
                        };
                        import_lowered_semantic_types(
                            lowered.validated.validation().types.as_table(),
                            &mut entry.analysis.types,
                            Some(&nominal),
                        )
                    };
                    if unmapped_space_refinement.get() {
                        diagnostics.push(mir_lowering_diag(
                            &library.path,
                            "space refinement has no checked destination key",
                        ));
                        return;
                    }
                    if let Err(message) = rehome_space_metadata(
                        lowered.validated.validation().types.as_table(),
                        &mut entry.analysis.types,
                        &source_interner,
                        &mut entry.analysis.interner,
                        &source_to_entry_types,
                        &nominal_def_remap,
                        &variant_remap,
                        &param_symbols,
                        &record_field_symbols,
                        &space_refinement_spans,
                        &mut next_synthetic,
                    ) {
                        diagnostics.push(mir_lowering_diag(&library.path, message));
                        return;
                    }
                    record_shared_nominals(
                        &source_names,
                        lowered.validated.validation().types.as_table(),
                        &source_to_entry_types,
                        &mut shared_nominals,
                    );
                    record_shared_variants(
                        &source_names,
                        &variant_names,
                        &variant_remap,
                        &mut shared_variants,
                    );
                    let signature_only_sigs =
                        signature_only_sources(&lowered, &declared_interfaces);
                    extend_unmapped_library_sources(
                        lowered.validated.program(),
                        &lowered.generic_templates,
                        &signature_only_sigs,
                        &library.path,
                        &mut source_rewrites,
                        &mut next_synthetic,
                    );
                    // Library-private device helpers must retain their role after source
                    // remapping, just like helpers from sibling modules. Their generic
                    // instances need that role when package composition runs.
                    if kernel_lowering == KernelLowering::Device {
                        collect_consumer_device_facts(
                            analysis,
                            &library.path,
                            Some(&source_rewrites),
                            &mut consumer_device_roles,
                            &mut consumer_launch_entries,
                        );
                    }
                    // As for sibling units, keep the entry-local sentinel scoped to this unit.
                    let mut unit_rewrites = source_rewrites.clone();
                    if let Some((source, target)) = ordering_source {
                        unit_rewrites.insert((library.path.clone(), source), target);
                    }
                    let mut validation = match collect_remapped_validation(
                        lowered.validated.validation(),
                        &source_interner,
                        &mut entry.analysis.interner,
                        &source_to_entry_types,
                        &nominal_def_remap,
                        &variant_remap,
                        &nominal_map,
                        &entry.analysis.types,
                        &unit_rewrites,
                        &library.path,
                    ) {
                        Ok(validation) => validation,
                        Err((def, table)) => {
                            diagnostics.push(super::link_metadata_diag(&library.path, def, table));
                            return;
                        }
                    };
                    collect_assoc_size_facts(
                        &mut validation,
                        &assoc_resolver,
                        lowered.validated.validation(),
                        &source_interner,
                        &mut entry.analysis.interner,
                        &nominal_def_remap,
                        &binding_names,
                    );
                    lowered = match remap_lowered_program_text_symbols(
                        lowered,
                        &source_interner,
                        &mut entry.analysis.interner,
                        &library.path,
                    ) {
                        Ok(lowered) => lowered,
                        Err(errors) => {
                            diagnostics.extend(errors);
                            return;
                        }
                    };
                    lowered = remap_templates_text_symbols(lowered, &mut entry.analysis.interner);
                    lowered = match rewrite_lowered_type_ids(
                        lowered,
                        &source_to_entry_types,
                        &entry.analysis.types,
                        &variant_remap,
                        &nominal_def_remap,
                        &validation,
                        &library.path,
                    ) {
                        Ok(lowered) => lowered,
                        Err(errors) => {
                            diagnostics.extend(errors);
                            return;
                        }
                    };
                    lowered = match rewrite_lowered_shape_size_indices(
                        lowered,
                        &lowered_source_types,
                        &mut entry.analysis.types,
                        &param_symbols,
                        &record_field_symbols,
                        &validation,
                        &library.path,
                    ) {
                        Ok(lowered) => lowered,
                        Err(errors) => {
                            diagnostics.extend(errors);
                            return;
                        }
                    };
                    lowered = rewrite_lowered_variant_defs(lowered, &variant_remap, &library.path);
                    lowered =
                        rewrite_lowered_struct_defs(lowered, &nominal_def_remap, &library.path);
                    lowered = match rewrite_lowered_program_sources(
                        lowered,
                        &library.path,
                        &unit_rewrites,
                        &library.path,
                    ) {
                        Ok(lowered) => lowered,
                        Err(errors) => {
                            diagnostics.extend(errors);
                            return;
                        }
                    };
                    lowered = rewrite_generic_identity(
                        lowered,
                        &library.path,
                        &unit_rewrites,
                        &nominal_def_remap,
                        links.method_targets.get(&library.path),
                    );
                    if let Err(errors) =
                        ensure_unique_definition_sources(lowered.validated.program(), &library.path)
                    {
                        diagnostics.extend(errors);
                        return;
                    }
                    extra_validation.merge(&validation);
                    library_parts.push(stage_library_unit(lowered, &mut template_tokens));
                };
                lower_step();
                crate::mir::air_specialize::restore_numeric_host_templates(
                    &mut analysis.hir.items,
                    removed_templates,
                );
                Ok(())
            },
        )
        .map_err(|diag| vec![diag])?;
        if !diagnostics.is_empty() {
            return Err(diagnostics);
        }
    }

    // Drop linked library MIR bodies unreachable from the package's synthetic references
    // before appending them; this happens after each library has lowered successfully.
    // A custom limes provider is a static dispatch edge rather than an
    // ordinary MIR call in the generic template. Keep its checked callback
    // bodies alive until package specialization replaces the template's
    // placeholder with concrete callback MIDs.
    for library in &library_parts {
        for provider in &library.tensor_edge_policy_metadata.providers {
            if let MirTensorEdgePolicySelector::Custom {
                remap, transform, ..
            } = provider.selector
            {
                reachable_seed.insert(remap);
                reachable_seed.extend(transform);
            }
        }
    }
    reachable_seed.extend(air_import_plan.reachable_library_defs.iter().copied());
    if wasm32_answer_roots {
        reachable_seed.extend(extra_validation.ad_routes.values().copied());
    }
    prune_unreachable_library_functions(&mut library_parts, &mut reachable_seed);
    let Some(entry) = package.nodes.get_mut(entry_id) else {
        return Err(vec![crate::package_diagnostic_error(
            "internal invariant: entry id selected from program nodes",
        )]);
    };

    // The entry unit's own device facts join the consumer-local
    // collection the same way (identity-keyed: the merged program never
    // source-rewrites the entry's own definitions).
    if kernel_lowering == KernelLowering::Device {
        collect_consumer_device_facts(
            &entry.analysis,
            &entry_path,
            None,
            &mut consumer_device_roles,
            &mut consumer_launch_entries,
        );
    }
    // The entry's own definitions are never source-rewritten, but a contract
    // dispatch arm calls an imported method by its consumer-local identity.
    let entry_method_rewrites: SourceRewrites =
        imported_method_source_rewrites(&entry.analysis, &entry_path, &links.method_targets)
            .into_iter()
            .collect();
    let entry_imported_air = super::air_backward::materialize_for_caller(
        &entry_path,
        &mut entry.analysis,
        &air_import_plan,
        &source_rewrites,
    )
    .map_err(|message| vec![mir_lowering_diag(&entry_path, message)])?;
    let entry_assoc_resolver = entry.analysis.resolver.clone();
    let entry_binding_names = size_binding_names(&entry.analysis.hir, &entry.analysis.interner);
    let mut merged = lower_unit_with_air_imports(
        entry,
        &cli_plan.entry_records,
        no_fuse,
        kernel_lowering,
        infer_kernel_helpers,
        &entry_imported_function_params,
        &entry_imported_space_methods,
        &entry_imported_air,
        &super::air_backward::forward_roots(&entry_path, &air_import_plan),
        cli_plan.native_cli_record,
        &cli_plan.native_cli_records,
        false,
    )?;
    let entry_nominals: HashMap<_, _> = source_nominal_defs(merged.validated.validation())
        .into_iter()
        .map(|id| (id, id))
        .collect();
    let entry_interner = merged.interner.clone();
    collect_assoc_size_facts(
        &mut extra_validation,
        &entry_assoc_resolver,
        merged.validated.validation(),
        &entry_interner,
        &mut merged.interner,
        &entry_nominals,
        &entry_binding_names,
    );
    if !entry_method_rewrites.is_empty() {
        merged = rewrite_lowered_program_sources(
            merged,
            &entry_path,
            &entry_method_rewrites,
            &entry_path,
        )?;
    }
    ensure_unique_definition_sources(merged.validated.program(), &entry_path)?;
    // Generic limes templates from future library units are already offered
    // to the incremental linker below. Make their portable policy sites
    // visible at the same time, so a template cannot be specialized with its
    // default Clamp placeholder before the defining library is appended.
    for library in &library_parts {
        merge_tensor_edge_policy_sites_without_helpers(
            &mut merged.tensor_edge_policy_metadata,
            &library.tensor_edge_policy_metadata,
        );
    }
    for unit in &pending {
        merge_tensor_edge_policy_sites_without_helpers(
            &mut merged.tensor_edge_policy_metadata,
            &unit.lowered.tensor_edge_policy_metadata,
        );
    }
    // The entry's module-owned route map joins the same way as
    // the siblings'; the transferred map is consumed exactly once.
    imported_device_routes.extend(joined_imported_device_routes(
        &merged.imported_device_routes,
        links,
        &entry_path,
    ));
    merged.imported_device_routes.clear();
    let mut dispatch_function = selected_cli_dispatch_function(
        cli_plan,
        &entry_path,
        merged.validated.program(),
        &merged.interner,
        &merged.interner,
    );

    let mut generic_templates = std::mem::take(&mut merged.generic_templates);
    let mut generic_params = std::mem::take(&mut merged.generic_params);
    record_template_display_tokens(
        &mut template_tokens,
        &generic_templates,
        &merged.display_tokens,
    );
    // Host kernel lowering has no device routes: imported kernels are plain
    // functions, so the composition inputs stay empty.
    let imported_device_index = match kernel_lowering {
        KernelLowering::Device => {
            radix_mir_lower::lower::ImportedDeviceIndex::from_routes(imported_device_routes.clone())
        }
        KernelLowering::Host => radix_mir_lower::lower::ImportedDeviceIndex::default(),
    };
    // Future templates need provisional IDs outside their simulated predecessors before their
    // executable bodies arrive. Simulate bare-part appends on clones; actual appends reserve
    // accumulated templates/device rows, not every speculative template offered to specialization.
    // Speculative IDs must not force the real prefix's next append offset.
    let mut planning_program = merged.validated.program().clone();
    let mut planning_environments = merged.closure_environments.clone();
    let mut planning_reserved_ids =
        template_metadata_function_ids(generic_templates.iter(), &merged.device_function_metadata);
    let mut future_library_templates = Vec::new();
    let mut future_library_generic_params = Vec::new();
    for unit in &pending {
        let mut program = unit.lowered.validated.program().clone();
        let mut environments = unit.lowered.closure_environments.clone();
        let incoming_ids = template_metadata_function_ids(
            unit.lowered.generic_templates.iter(),
            &unit.lowered.device_function_metadata,
        );
        let offset = append_shifted_parts(
            &mut planning_program,
            &mut planning_environments,
            &mut program,
            &mut environments,
            &planning_reserved_ids,
            &incoming_ids,
            &entry_path,
        )?;
        planning_reserved_ids.extend(shift_package_function_ids(
            &incoming_ids,
            offset,
            &entry_path,
        )?);
    }
    for library in &library_parts {
        let mut program = library.program.clone();
        let mut environments = library.environments.clone();
        let incoming_ids = template_metadata_function_ids(
            library.templates.iter(),
            &library.device_function_metadata,
        );
        let offset = append_shifted_parts(
            &mut planning_program,
            &mut planning_environments,
            &mut program,
            &mut environments,
            &planning_reserved_ids,
            &incoming_ids,
            &entry_path,
        )?;
        planning_reserved_ids.extend(shift_package_function_ids(
            &incoming_ids,
            offset,
            &entry_path,
        )?);
        let mut templates = library.templates.clone();
        shift_templates(&mut templates, offset);
        // A template body that names a function or closure environment of its
        // own library (for example, a synthetic failure-conversion helper
        // behind `⇥` or a capture closure inside a generic method) cannot be
        // instantiated before that library is appended: the instance would
        // reference a function or environment id the merged program does not
        // hold yet, and merge validation rejects it. Such templates
        // instantiate when their library is appended, which sees the whole
        // merged program including the entry and sibling call sites.
        templates.retain(|template| {
            let scan = scan_mir_function_body_references(template);
            scan.functions.is_empty() && scan.environments.is_empty()
        });
        future_library_templates.extend(templates);
        future_library_generic_params.extend(library.generic_params.clone());
    }
    for unit in pending {
        let PendingUnit {
            lowered,
            dispatch_function: unit_dispatch,
        } = unit;
        record_template_display_tokens(
            &mut template_tokens,
            &lowered.generic_templates,
            &lowered.display_tokens,
        );
        let mut available_templates = generic_templates.clone();
        available_templates.extend(future_library_templates.iter().cloned());
        let mut available_generic_params = generic_params.clone();
        available_generic_params.extend(future_library_generic_params.iter().cloned());
        let (next, mut incoming, offset) = append_shifted_program(
            merged,
            lowered,
            &entry_path,
            &extra_validation,
            &available_templates,
            &generic_templates,
            &available_generic_params,
            &imported_device_index,
            &consumer_device_roles,
            &consumer_launch_entries,
        )?;
        merged = next;
        shift_templates(&mut incoming.templates, offset);
        generic_templates.append(&mut incoming.templates);
        generic_params.append(&mut incoming.generic_params);
        if let Some(local_id) = unit_dispatch {
            dispatch_function = Some(checked_shifted_function_id(local_id, offset, &entry_path)?);
        }
        ensure_unique_definition_sources(merged.validated.program(), &entry_path)?;
    }
    for library in library_parts {
        let (next, mut library, offset) = append_shifted_library_parts(
            merged,
            library,
            &entry_path,
            &extra_validation,
            &generic_templates,
            &generic_templates,
            &generic_params,
            &imported_device_index,
            &consumer_device_roles,
            &consumer_launch_entries,
        )?;
        merged = next;
        shift_templates(&mut library.templates, offset);
        generic_templates.append(&mut library.templates);
        generic_params.append(&mut library.generic_params);
        ensure_unique_definition_sources(merged.validated.program(), &entry_path)?;
    }
    merged = instantiate_package_generics(
        merged,
        generic_templates,
        generic_params,
        &entry_path,
        Some(&extra_validation),
        &imported_device_index,
        &consumer_device_roles,
        &consumer_launch_entries,
    )?;
    // Only the embedded resolver can supply an archive identity. Explicit provider
    // checkouts and ordinary user functions always retain their own implementation.
    for ((path, original), linked) in &source_rewrites {
        if crate::stdlib_bundle::embedded_norma_module(path).is_some()
            && let Ok(relative) = path.strip_prefix(crate::stdlib_bundle::VIRTUAL_ROOT)
            && let Some(module) = relative.with_extension("").to_str()
            && let Some(symbol) = radix_mir::norma_symbol(&module.replace('\\', "/"), original.0)
        {
            extra_validation.norma_symbols.insert(*linked, symbol);
        }
    }
    merged = rebuild_merged_validated(
        merged,
        &entry_path,
        Some(&extra_validation),
        &template_tokens,
    )?;

    if cli_plan.dispatch.is_some() {
        let Some(function) = dispatch_function else {
            return Err(vec![mir_diag(
                &entry_path,
                "package MIR could not find selected CLI command function",
            )]);
        };
        merged = install_cli_dispatch_entry(merged, function, &entry_path)?;
    }
    if let Some(dispatch) = &cli_plan.native_cli_dispatch {
        merged = install_native_cli_dispatch_entry(
            merged,
            dispatch.provider,
            dispatch.route,
            &dispatch.commands,
            &entry_path,
        )?;
    }

    Ok(PackageUnitOutput::Merged(merged))
}

/// Whether a unit is strictly plain-host with respect to `KernelLowering::Device` vs
/// `KernelLowering::Host`: no kernels, kernel regions, eligible helpers, tensor-edge-policy
/// providers, device roles, imported device interfaces, or kernel-lowering-sensitive expressions.
///
/// Such units lower to identical canonical MIR under both host and device lowering, so cached
/// plain-host MIR sections and `HostMirCache` entries are reusable regardless of consumer mode.
fn is_plain_host_unit(analysis: &AnalyzedModule) -> bool {
    analysis.kernel_requirements.kernels.is_empty()
        && analysis.kernel_requirements.regions.is_empty()
        && analysis.kernel_eligibility.eligible_helpers().is_empty()
        && analysis.tensor_edge_policies.provider_impls.is_empty()
        && analysis
            .package_import_identities
            .as_ref()
            .is_none_or(|identities| identities.device_interfaces.is_empty())
        && radix_mir::device_roles_from_hir(&analysis.hir).is_empty()
        && !hir_uses_kernel_lowering_sensitive_expr(&analysis.hir)
}

fn hir_uses_kernel_lowering_sensitive_expr(hir: &radix_module::hir::HirModule) -> bool {
    use radix_module::hir::visit::{HirVisitor, walk_expr, walk_program};

    struct SensitivityVisitor {
        sensitive: bool,
    }

    impl HirVisitor for SensitivityVisitor {
        fn visit_expr(&mut self, expr: &radix_module::hir::HirExpression) {
            if self.sensitive {
                return;
            }
            if matches!(
                expr.kind,
                radix_module::hir::HirExpressionKind::Scan { .. }
                    | radix_module::hir::HirExpressionKind::Reduction { .. }
                    | radix_module::hir::HirExpressionKind::CarriedReduce { .. }
            ) {
                self.sensitive = true;
                return;
            }
            walk_expr(self, expr);
        }
    }

    let mut visitor = SensitivityVisitor { sensitive: false };
    walk_program(&mut visitor, hir);
    visitor.sensitive
}

/// Whether a library unit's HIR → MIR lowering is a strictly plain-host, sidecar-free lowering
/// whose canonical MIR survives the `+++ sexp mir` schema identically under both host and device
/// lowering.
///
/// The arena document carries the validated program, its type/symbol arenas, closure
/// environments and display tokens only. Device kernel metadata, generic monomorphizations and
/// templates, and tensor-edge-policy providers/templates are lowering sidecars the schema does
/// not carry, so a unit that would populate any of them must lower from HIR.
pub(crate) fn is_cacheable_plain_host_library_mir(analysis: &AnalyzedModule) -> bool {
    is_plain_host_unit(analysis)
        && !analysis.hir.items.iter().any(|item| match &item.kind {
            HirItemKind::Function(f) => !f.type_params.is_empty(),
            HirItemKind::Struct(s) => {
                !s.type_params.is_empty()
                    || s.methods.iter().any(|m| !m.func.type_params.is_empty())
            }
            HirItemKind::Enum(e) => !e.type_params.is_empty(),
            _ => false,
        })
}

/// Library units served from a fresh `+++ sexp mir` section, for tests that must observe a hit.
static MIR_SECTION_CACHE_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Read and reset the precompiled `+++ sexp mir` library section cache-hit counter.
#[doc(hidden)]
pub fn take_mir_section_cache_hits() -> usize {
    MIR_SECTION_CACHE_HITS.swap(0, std::sync::atomic::Ordering::SeqCst)
}

/// Local sibling units served from a verified plain-host `HostMirCache` entry.
static LOCAL_HOST_MIR_CACHE_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Read and reset the local plain-host MIR cache-hit counter.
#[doc(hidden)]
pub fn take_local_host_mir_cache_hits() -> usize {
    LOCAL_HOST_MIR_CACHE_HITS.swap(0, std::sync::atomic::Ordering::SeqCst)
}

/// Local sibling units lowered from HIR while a `HostMirCacheContext` was active.
static LOCAL_HOST_MIR_LOWERING_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Read and reset the local plain-host MIR lowering invocation counter.
#[doc(hidden)]
pub fn take_local_host_mir_lowering_calls() -> usize {
    LOCAL_HOST_MIR_LOWERING_CALLS.swap(0, std::sync::atomic::Ordering::SeqCst)
}

#[cfg(test)]
pub(crate) fn build_local_unit_host_mir_key_inputs_for_test(
    analysis: &AnalyzedModule,
    unit_path: &Path,
    no_fuse: bool,
    kernel_lowering: KernelLowering,
    infer_kernel_helpers: bool,
    source_rewrites: &SourceRewrites,
    cache_ctx: &crate::ir_cache::HostMirCacheContext<'_>,
) -> Option<crate::ir_cache::HostMirCacheKeyInputs> {
    let imported_function_params_digest =
        crate::ir_cache::compute_imported_function_params_digest(&analysis.types, &HashMap::new())
            .ok()?;
    build_local_unit_host_mir_key_inputs(
        analysis,
        unit_path,
        no_fuse,
        kernel_lowering,
        infer_kernel_helpers,
        source_rewrites,
        imported_function_params_digest,
        cache_ctx,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_local_unit_host_mir_key_inputs(
    analysis: &AnalyzedModule,
    unit_path: &Path,
    no_fuse: bool,
    kernel_lowering: KernelLowering,
    infer_kernel_helpers: bool,
    source_rewrites: &SourceRewrites,
    imported_function_params_digest: crate::ir_cache::Sha256Hex,
    cache_ctx: &crate::ir_cache::HostMirCacheContext<'_>,
) -> Option<crate::ir_cache::HostMirCacheKeyInputs> {
    let rel_path = unit_path
        .strip_prefix(&cache_ctx.package_root)
        .ok()
        .map(|rel| rel.to_string_lossy().replace('\\', "/"))?;
    let module = crate::ir_cache::LogicalModuleId::new(cache_ctx.package.clone(), rel_path).ok()?;
    let validated_hir_digest = crate::ir_cache::compute_validated_hir_digest(analysis).ok()?;
    // WHY: `AnalyzedModule` does not retain raw authored bytes; re-reading `unit_path` from disk
    // after analysis introduces a TOCTOU mismatch if the file changes between frontend analysis
    // and MIR lowering. Bind `source_digest` to the already-analyzed in-memory HIR snapshot.
    let source_digest = {
        let mut hasher = handroll::Sha256::new();
        hasher.update(b"faber.ir-cache.host-mir.analyzed-source.v1\0");
        hasher.update(validated_hir_digest.as_str().as_bytes());
        crate::ir_cache::Sha256Hex::from_hasher(hasher)
    };
    let imported_nominal_layouts_digest =
        crate::ir_cache::compute_imported_nominal_layouts_digest(analysis).ok()?;

    let mut unit_rewrites: Vec<(u32, u32)> = source_rewrites
        .iter()
        .filter(|((path, _), _)| path == unit_path)
        .map(|((_, src), dst)| (src.0, dst.0))
        .collect();
    unit_rewrites.sort_unstable();
    let synthetic_remap_digest = if unit_rewrites.is_empty() {
        None
    } else {
        let mut hasher = handroll::Sha256::new();
        hasher.update(&(unit_rewrites.len() as u64).to_be_bytes());
        for (src, dst) in &unit_rewrites {
            hasher.update(&src.to_be_bytes());
            hasher.update(&dst.to_be_bytes());
        }
        Some(crate::ir_cache::Sha256Hex::of_bytes(
            hasher.finalize_hex().as_bytes(),
        ))
    };

    let mut imported_interface_digests = BTreeMap::new();
    let mut resolved_imports = BTreeMap::new();
    for item in &analysis.hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let specifier = analysis.interner.resolve(import.path).to_owned();
        let mut bindings: Vec<(String, String)> = import
            .items
            .iter()
            .map(|entry| {
                let original = analysis.interner.resolve(entry.name).to_owned();
                let local = entry
                    .alias
                    .map(|alias| analysis.interner.resolve(alias).to_owned())
                    .unwrap_or_else(|| original.clone());
                (local, original)
            })
            .collect();
        bindings.sort();

        let binding = if bindings.is_empty() {
            specifier.clone()
        } else if !import.selective && bindings.len() == 1 {
            bindings[0].0.clone()
        } else {
            let joined = bindings
                .iter()
                .map(|(local, original)| {
                    if local == original {
                        local.clone()
                    } else {
                        format!("{original}->{local}")
                    }
                })
                .collect::<Vec<_>>()
                .join(",");
            if import.selective {
                format!("selective:{{{joined}}}")
            } else {
                format!("{{{joined}}}")
            }
        };

        let mut ns_hasher = handroll::Sha256::new();
        ns_hasher.update(&[u8::from(import.selective)]);
        ns_hasher.update(specifier.as_bytes());
        ns_hasher.update(&[0]);
        ns_hasher.update(&(bindings.len() as u64).to_be_bytes());
        for (local, original) in &bindings {
            ns_hasher.update(original.as_bytes());
            ns_hasher.update(&[0]);
            ns_hasher.update(local.as_bytes());
            ns_hasher.update(&[0]);
        }
        ns_hasher.update(imported_nominal_layouts_digest.as_str().as_bytes());
        for (local, _) in &bindings {
            if let Some(binding_sym) = analysis.interner.lookup(local) {
                let mut structs = analysis
                    .resolver
                    .imported_file_structs_for_namespace(binding_sym);
                structs.sort_by_key(|entry| entry.0.0);
                for (def_id, fields, methods, _) in &structs {
                    ns_hasher.update(&def_id.0.to_be_bytes());
                    ns_hasher.update(&(fields.len() as u64).to_be_bytes());
                    for field in fields {
                        ns_hasher.update(analysis.interner.resolve(field.name).as_bytes());
                        ns_hasher.update(&[0]);
                    }
                    ns_hasher.update(&(methods.len() as u64).to_be_bytes());
                }
            }
        }
        let iface_digest =
            crate::ir_cache::Sha256Hex::of_bytes(ns_hasher.finalize_hex().as_bytes());
        let base_key = format!("{binding}->{specifier}");
        let mut key = base_key.clone();
        let mut dup_idx = 1usize;
        while imported_interface_digests.contains_key(&key) {
            key = format!("{base_key}#{dup_idx}");
            dup_idx += 1;
        }
        imported_interface_digests.insert(key.clone(), iface_digest.clone());
        resolved_imports.insert(
            key,
            crate::ir_cache::HostMirResolvedImport {
                binding,
                target_identity: specifier,
                interface_digest: iface_digest,
                synthetic_remap_digest: synthetic_remap_digest.clone(),
            },
        );
    }

    if let Some(remap) = synthetic_remap_digest {
        imported_interface_digests.insert("__unit_source_rewrites__".to_owned(), remap);
    }

    let policy = crate::ir_cache::HostMirLoweringPolicy {
        mir_schema_version: radix_mir::sexp::serde_codec::ARENA_SCHEMA_VERSION,
        device_kernels: kernel_lowering == KernelLowering::Device,
        infer_kernel_helpers,
        air_lanes_as_host: cache_ctx.air_lanes_as_host,
        no_fuse,
        profile_id: cache_ctx.profile_id.clone(),
        extra_switches: BTreeMap::new(),
    };

    Some(crate::ir_cache::HostMirCacheKeyInputs {
        cache_schema_version: crate::ir_cache::HOST_MIR_CACHE_SCHEMA_VERSION,
        module,
        source_digest,
        validated_hir_digest,
        imported_nominal_layouts_digest,
        imported_function_params_digest,
        imported_interface_digests,
        resolved_imports,
        producer_version: cache_ctx.producer_version.clone(),
        producer_build_identity: Some(cache_ctx.producer_build_identity.clone()),
        edition: cache_ctx.edition.clone(),
        policy,
    })
}

// Cache only metadata that can be bound to the key; otherwise retain fresh lowering.
fn local_imported_params_digest(
    types: &radix_types::TypeTable,
    params: &ImportedParams,
) -> Result<crate::ir_cache::Sha256Hex, crate::ir_cache::HostMirIneligibilityReason> {
    crate::ir_cache::compute_imported_function_params_digest(types, params)
        .map_err(|_| crate::ir_cache::HostMirIneligibilityReason::HasImportedFunctionParams)
}

#[test]
fn local_imported_params_digest_fails_closed() {
    let params = std::sync::Arc::new(HashMap::from([(
        DefId(1),
        vec![radix_mir_lower::lower::ImportedCallableParam {
            ty: Some(TypeId(u32::MAX)),
            optional: true,
            default: None,
        }],
    )]));
    assert!(matches!(
        local_imported_params_digest(&radix_types::TypeTable::new(), &params),
        Err(crate::ir_cache::HostMirIneligibilityReason::HasImportedFunctionParams)
    ));
}

#[allow(clippy::too_many_arguments)]
fn lower_local_unit_with_host_mir_cache<'a>(
    unit: &'a mut AnalyzedProgramNode,
    unit_path: &Path,
    cli_entry_records: &CliEntryRecords,
    no_fuse: bool,
    kernel_lowering: KernelLowering,
    infer_kernel_helpers: bool,
    imported_function_params: &ImportedParams,
    imported_space_methods: &ImportedSpaceMethods,
    imported_air: &[super::air_backward::ImportedAirFunction],
    air_forward_roots: &handroll::FxHashSet<DefId>,
    source_rewrites: &SourceRewrites,
    cache_ctx: &crate::ir_cache::HostMirCacheContext<'_>,
    lookup_session: Option<&crate::ir_cache::HostMirLookupSession>,
    pending_publishes: &mut Vec<(crate::ir_cache::HostMirCacheKeyInputs, Vec<u8>)>,
) -> Result<LoweredMirUnit<'a>, Vec<Diagnostic>> {
    let bundle = super::air_backward::prepare_with_roots(
        &mut unit.analysis,
        imported_air,
        air_forward_roots,
    )
    .map_err(|message| vec![mir_lowering_diag(unit_path, message)])?;

    let has_air_backward =
        bundle.is_some() || !imported_air.is_empty() || !air_forward_roots.is_empty();
    // Strictly plain-host units lower identically under `KernelLowering::Device` and
    // `KernelLowering::Host`, so they can reuse the canonical plain-host `HostMirCache` profile
    // regardless of the consumer's kernel lowering mode without overriding the actual lowering.
    let cache_kernel_lowering =
        if kernel_lowering == KernelLowering::Device && is_plain_host_unit(&unit.analysis) {
            KernelLowering::Host
        } else {
            kernel_lowering
        };
    let mut eligibility = crate::ir_cache::check_local_unit_host_mir_eligibility(
        &unit.analysis,
        cache_kernel_lowering,
        has_air_backward,
        false,
    );

    let imported_function_params_digest =
        if eligibility.is_eligible() && imported_space_methods.is_empty() {
            match local_imported_params_digest(&unit.analysis.types, imported_function_params) {
                Ok(digest) => Some(digest),
                Err(reason) => {
                    eligibility = crate::ir_cache::HostMirEligibility::Ineligible(reason);
                    None
                }
            }
        } else {
            None
        };

    let key_inputs = if eligibility.is_eligible()
        && imported_space_methods.is_empty()
        && let Some(params_digest) = imported_function_params_digest
    {
        build_local_unit_host_mir_key_inputs(
            &unit.analysis,
            unit_path,
            no_fuse,
            cache_kernel_lowering,
            infer_kernel_helpers,
            source_rewrites,
            params_digest,
            cache_ctx,
        )
    } else {
        None
    };

    if let Some(inputs) = &key_inputs
        && let Some(session) = lookup_session
        && let Ok(crate::ir_cache::HostMirDecodedLookupOutcome::Hit {
            value: reconstructed,
            ..
        }) = session.lookup_decoded(
            inputs,
            crate::ir_cache::reconstruct_binary_plain_host_mir_unit,
        )
        && verify_cached_unit_coherence(&reconstructed, &unit.analysis, unit_path, source_rewrites)
    {
        LOCAL_HOST_MIR_CACHE_HITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        return Ok(reconstructed);
    }

    LOCAL_HOST_MIR_LOWERING_CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let lowered = lower_unit_with_prepared_bundle(
        unit,
        cli_entry_records,
        no_fuse,
        kernel_lowering,
        infer_kernel_helpers,
        imported_function_params,
        imported_space_methods,
        bundle,
        None,
        &HashMap::new(),
        false,
    )?;

    if let Some(inputs) = key_inputs
        && crate::ir_cache::unserializable_mir_sidecar(&lowered).is_none()
        && let Ok(encoded) = crate::ir_cache::encode_binary_host_mir_bytes(
            lowered.validated.program(),
            lowered.validated.validation(),
        )
    {
        pending_publishes.push((inputs, encoded));
    }

    Ok(lowered)
}

/// Fail-closed coherence check verifying a decoded cached plain-host MIR unit against the freshly
/// analyzed HIR and link metadata before accepting it for package relinking.
///
/// Rejects payloads whose declared function sources or names disagree with `analysis.hir`, whose
/// direct `MirCallee::Function` edges dangle, whose `MirCallee::Definition` edges reference
/// definitions unknown to this unit or its rewritten HIR/validation context, or whose closure
/// environment IDs collide or dangle. Any failure causes the caller to fall back cleanly to fresh
/// HIR → MIR lowering.
fn verify_cached_unit_coherence(
    reconstructed: &LoweredMirUnit<'_>,
    analysis: &AnalyzedModule,
    unit_path: &Path,
    source_rewrites: &SourceRewrites,
) -> bool {
    use radix_mir::visit::{MirVisitor, walk_aggregate, walk_callee, walk_place, walk_value};
    use std::collections::BTreeSet;

    struct CachedRefCheck {
        fn_ids: BTreeSet<u32>,
        env_ids: BTreeSet<u32>,
        allowed_defs: BTreeSet<u32>,
        ok: bool,
    }

    impl MirVisitor for CachedRefCheck {
        fn visit_callee(&mut self, callee: &MirCallee) {
            if !self.ok {
                return;
            }
            match callee {
                MirCallee::Function(id) if !self.fn_ids.contains(&id.0) => {
                    self.ok = false;
                }
                MirCallee::Definition { source, .. } if !self.allowed_defs.contains(&source.0) => {
                    self.ok = false;
                }
                MirCallee::Closure(closure) if !self.fn_ids.contains(&closure.function.0) => {
                    self.ok = false;
                }
                _ => {}
            }
            walk_callee(self, callee);
        }

        fn visit_value(&mut self, value: &radix_mir::MirValue) {
            if !self.ok {
                return;
            }
            if let radix_mir::MirValueKind::Closure(closure) = &value.kind
                && !self.fn_ids.contains(&closure.function.0)
            {
                self.ok = false;
                return;
            }
            walk_value(self, value);
        }

        fn visit_aggregate(&mut self, aggregate: &radix_mir::MirAggregate) {
            if !self.ok {
                return;
            }
            if let MirAggregateKind::ClosureEnvironment(env) = &aggregate.kind
                && !self.env_ids.contains(&env.0)
            {
                self.ok = false;
                return;
            }
            walk_aggregate(self, aggregate);
        }

        fn visit_place(&mut self, place: &radix_mir::MirPlace) {
            if !self.ok {
                return;
            }
            for projection in &place.projections {
                if let radix_mir::MirProjection::ClosureCapture { environment, .. } = projection
                    && !self.env_ids.contains(&environment.0)
                {
                    self.ok = false;
                    return;
                }
            }
            walk_place(self, place);
        }
    }

    let program = reconstructed.validated.program();
    let validation = reconstructed.validated.validation();

    let mut fn_ids = BTreeSet::new();
    let mut local_sources = BTreeSet::new();
    let mut fn_names_by_source: BTreeMap<u32, &str> = BTreeMap::new();
    for function in &program.functions {
        if !fn_ids.insert(function.id.0) {
            return false;
        }
        if let Some(source) = function.source {
            local_sources.insert(source.0);
            if let Some(name_sym) = function.name {
                fn_names_by_source
                    .entry(source.0)
                    .or_insert_with(|| reconstructed.interner.resolve(name_sym));
            }
        }
    }

    let mut env_ids = BTreeSet::new();
    for env in &reconstructed.closure_environments {
        if !env_ids.insert(env.id.0) || !fn_ids.contains(&env.function.0) {
            return false;
        }
    }

    let mut expected_fn_names: BTreeMap<u32, &str> = BTreeMap::new();
    for item in &analysis.hir.items {
        if item.is_unavailable_declaration(&analysis.interner)
            || item.is_external_route(&analysis.interner)
        {
            continue;
        }
        match &item.kind {
            HirItemKind::Function(func) if !func.field_walk_template => {
                expected_fn_names.insert(item.def_id.0, analysis.interner.resolve(func.name));
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    if !method.is_unavailable_declaration(&analysis.interner) {
                        expected_fn_names
                            .insert(method.def_id.0, analysis.interner.resolve(method.func.name));
                    }
                }
            }
            _ => {}
        }
    }

    for (def_raw, expected_name) in &expected_fn_names {
        let Some(found_name) = fn_names_by_source.get(def_raw) else {
            return false;
        };
        if found_name != expected_name {
            return false;
        }
    }

    let mut hir_refs = HashSet::new();
    crate::mir::air_specialize::collect_referenced_paths(&analysis.hir, &mut hir_refs);
    let mut allowed_defs = local_sources;
    for def_id in hir_refs {
        allowed_defs.insert(def_id.0);
    }
    for def_id in validation.functions.keys() {
        allowed_defs.insert(def_id.0);
    }
    for def_id in &validation.contract_method_defs {
        allowed_defs.insert(def_id.0);
    }
    for def_id in validation.external_function_identities.keys() {
        allowed_defs.insert(def_id.0);
    }
    for ((path, src), dst) in source_rewrites {
        if path == unit_path {
            allowed_defs.insert(src.0);
            allowed_defs.insert(dst.0);
        }
    }

    let mut checker = CachedRefCheck {
        fn_ids,
        env_ids,
        allowed_defs,
        ok: true,
    };
    checker.visit_program(program);
    checker.ok
}

/// Decode a fresh schema-4 `+++ sexp mir` section into a lowered unit.
///
/// Any absent, unstamped, stale, malformed or program-only section yields
/// `None`, and the caller falls back to ordinary HIR → MIR lowering. The
/// decoded unit then flows through the same nominal/variant/interner remap
/// as a freshly lowered library unit. Freshness is decided only by
/// [`radix_module::driver::portable_mir_freshness_matches`] so the stamp
/// predicate cannot drift from the shared contract.
#[cfg(feature = "hir-fhir")]
fn cached_mir_library_unit(
    path: &Path,
    hir: &radix_module::hir::HirModule,
    interner: &radix_module::lexer::Interner,
    policy: &radix_module::driver::PortableMirLoweringPolicy,
    import_contract: impl FnOnce() -> Option<radix_module::driver::ModuleImportContract>,
) -> Option<LoweredMirUnit<'static>> {
    let document = std::fs::read_to_string(path).ok()?;
    let split = radix_module::driver::split_frontmatter(&document).ok()?;
    let section = split.mir_section()?;
    let stamp = section.digest?;
    let body = radix_module::driver::body_after_hir_splice(&document, &split);
    let contract = import_contract()?;
    if !radix_module::driver::portable_mir_freshness_matches(
        stamp, &body, hir, interner, &contract, policy,
    ) {
        return None;
    }
    crate::ir_cache::reconstruct_plain_host_mir_unit(section.content)
}

fn lower_library_unit<'a>(
    analysis: &'a AnalyzedModule,
    path: &Path,
    kernel_lowering: KernelLowering,
    infer_kernel_helpers: bool,
    imported_function_params: &ImportedParams,
    imported_space_methods: &ImportedSpaceMethods,
    bundle: Option<&super::air_backward::AirBundle>,
) -> Result<LoweredMirUnit<'a>, Vec<Diagnostic>> {
    lower_analyzed_unit(
        analysis.application_view(),
        radix_mir_lower::lower::MirLoweringOptions {
            kernel_lowering,
            infer_kernel_helpers,
            air_forward_bodies: super::air_backward::forward_bodies(bundle),
            imported_function_params: std::sync::Arc::new(
                imported_function_params
                    .iter()
                    .map(|(def, params)| (*def, params.clone()))
                    .collect(),
            ),
            imported_space_methods: std::sync::Arc::new(
                imported_space_methods
                    .iter()
                    .map(|(def, method)| (*def, method.clone()))
                    .collect(),
            ),
            ..Default::default()
        },
    )
    .map_err(|errors| {
        errors
            .into_iter()
            .map(|error| mir_error_diag(path, error))
            .collect()
    })
}

type ImportedParams =
    std::sync::Arc<HashMap<DefId, Vec<radix_mir_lower::lower::ImportedCallableParam>>>;

// Restrict source rewrites to linked constants: initializers and defaults must not
// acquire references to linked functions through the shared source map.
fn linked_const_path_rewrites(links: &PackageMirLinks) -> HashMap<&PathBuf, HashMap<DefId, DefId>> {
    let const_members: HashSet<DefId> = links
        .data_members
        .iter()
        .map(|member| member.synthetic)
        .collect();
    let mut rewrites: HashMap<&PathBuf, HashMap<DefId, DefId>> = HashMap::new();
    for ((source_path, def_id), synthetic) in &links.sources {
        if const_members.contains(synthetic) {
            rewrites
                .entry(source_path)
                .or_default()
                .insert(*def_id, *synthetic);
        }
    }
    rewrites
}

fn collect_default_param_paths(
    params: &HashMap<DefId, Vec<radix_mir_lower::lower::ImportedCallableParam>>,
    out: &mut HashSet<DefId>,
) {
    for list in params.values() {
        for param in list {
            if let Some(default) = &param.default {
                crate::mir::air_specialize::collect_referenced_expr_paths(default, out);
            }
        }
    }
}

/// Compute the transitive set of linked-const synthetic definitions actually
/// referenced by `target` (or `extra_referenced`, such as transplanted default
/// parameter expressions). Restricting injection to reachable consts prevents
/// unrelated modules' struct-typed constants from leaking unmapped nominal
/// definitions into readers that never imported those modules.
fn needed_package_data_members(
    target: &AnalyzedModule,
    extra_referenced: &HashSet<DefId>,
    links: &PackageMirLinks,
    const_path_rewrites: &HashMap<&PathBuf, HashMap<DefId, DefId>>,
) -> HashSet<DefId> {
    let all_synthetics: HashSet<DefId> = links
        .data_members
        .iter()
        .map(|member| member.synthetic)
        .collect();
    if all_synthetics.is_empty() {
        return HashSet::new();
    }
    let mut direct_refs = HashSet::new();
    crate::mir::air_specialize::collect_referenced_paths(&target.hir, &mut direct_refs);
    direct_refs.extend(extra_referenced.iter().copied());
    let mut needed: HashSet<DefId> = direct_refs
        .into_iter()
        .filter(|def_id| all_synthetics.contains(def_id))
        .collect();
    let mut expanded = HashSet::new();
    loop {
        let mut added = false;
        for member in &links.data_members {
            if !needed.contains(&member.synthetic) || !expanded.insert(member.synthetic) {
                continue;
            }
            let mut init_refs = HashSet::new();
            crate::mir::air_specialize::collect_referenced_expr_paths(
                &member.konst.value,
                &mut init_refs,
            );
            let source_rewrites = const_path_rewrites.get(&member.source_path);
            for def_id in init_refs {
                let mapped = source_rewrites
                    .and_then(|map| map.get(&def_id).copied())
                    .unwrap_or(def_id);
                if all_synthetics.contains(&mapped) && needed.insert(mapped) {
                    added = true;
                }
            }
        }
        if !added {
            break;
        }
    }
    needed
}

/// Inject linked constant bindings reachable from a reader analysis before single-module lowering.
///
/// Only linked members reachable from `target`'s HIR or `extra_referenced` (transitively through
/// constant initializers) are injected, avoiding leaking unrelated modules' nominal types into
/// readers that never imported them. Text and types are imported, and a synthetic constant item
/// gives the ordinary top-level-constant lowerer a binding to find. Source analyses come from
/// `others` or the library cache; same-source and already-present members are skipped.
///
/// # Errors
///
/// Accumulates missing-source, nominal-identity, and unsupported-expression diagnostics at the
/// reader path. Successful injections and arena additions are not rolled back when another
/// member fails; cache lookups can load/analyze source.
fn inject_package_data_members<'a>(
    target_path: &Path,
    target: &mut AnalyzedModule,
    others: impl IntoIterator<Item = &'a AnalyzedProgramNode>,
    links: &PackageMirLinks,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    extra_referenced: &HashSet<DefId>,
) -> Result<(), Vec<Diagnostic>> {
    let const_path_rewrites = linked_const_path_rewrites(links);
    let needed = needed_package_data_members(target, extra_referenced, links, &const_path_rewrites);
    if needed.is_empty() {
        return Ok(());
    }
    let others = others.into_iter().collect::<Vec<_>>();
    let mut diagnostics = Vec::new();
    let no_rewrites = HashMap::new();
    let mut injected: HashSet<DefId> = target.hir.items.iter().map(|item| item.def_id).collect();
    for member in &links.data_members {
        if member.source_path == target_path
            || !needed.contains(&member.synthetic)
            || !injected.insert(member.synthetic)
        {
            // Same-unit reads already use the target's original const
            // definitions, unreachable consts must not leak foreign types,
            // and repeated imports share one synthetic item.
            continue;
        }
        // The source analysis is borrowed from the sibling nodes (disjoint
        // from `target`) or the library cache; only the interner needs cloning
        // (the target borrow must not conflict with the package-unit borrow).
        let source = others
            .iter()
            .copied()
            .find(|unit| unit.path == member.source_path)
            .map(|unit| {
                (
                    unit.analysis.interner.clone(),
                    &unit.analysis.types,
                    &unit.analysis.resolver,
                    unit.file_interface.clone(),
                )
            })
            .or_else(|| {
                let library = links
                    .libraries
                    .iter()
                    .find(|library| library.path == member.source_path)?;
                let interface =
                    library_cached_file_interface(&library.import, library_resolver, library_cache)
                        .ok()?;
                let analysis =
                    library_cached_analysis(&library.import, library_resolver, library_cache)
                        .ok()?;
                Some((
                    analysis.interner.clone(),
                    &analysis.types,
                    &analysis.resolver,
                    interface,
                ))
            });
        let Some((source_interner, source_types, source_resolver, source_interface)) = source
        else {
            diagnostics.push(mir_issue_diag(
                target_path,
                "package_mir_data_member_unsupported",
                format!(
                    "package MIR could not find const data member source unit `{}`",
                    member.source_path.display()
                ),
            ));
            continue;
        };
        let item = match transplant_data_member(
            member,
            &source_interner,
            source_types,
            source_resolver,
            &source_interface,
            const_path_rewrites
                .get(&member.source_path)
                .unwrap_or(&no_rewrites),
            target,
        ) {
            Ok(item) => item,
            Err(message) => {
                diagnostics.push(mir_issue_diag(
                    target_path,
                    "package_mir_data_member_unsupported",
                    message,
                ));
                continue;
            }
        };
        target.hir.items.push(item);
    }
    if diagnostics.is_empty() {
        Ok(())
    } else {
        Err(diagnostics)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CallableUse {
    minimum_args: Option<usize>,
    indirect: bool,
}

struct CallableUseCollector<'a> {
    uses: HashMap<DefId, CallableUse>,
    types: &'a TypeTable,
    interner: &'a Interner,
    method_targets: Option<&'a HashMap<(DefId, String), DefId>>,
}

impl CallableUseCollector<'_> {
    fn resolve_method_target(&self, receiver: &HirExpression, method: Symbol) -> Option<DefId> {
        let targets = self.method_targets?;
        let mut current = receiver.ty?;
        let owner_def = loop {
            match self.types.get(current) {
                Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Option(inner) => {
                    current = *inner;
                }
                Type::Struct(def_id) => break *def_id,
                Type::Applied(base, _) => current = *base,
                _ => return None,
            }
        };
        targets
            .get(&(owner_def, self.interner.resolve(method).to_owned()))
            .copied()
    }

    fn record_call_args(
        &mut self,
        def: DefId,
        args: &[radix_module::hir::HirCallArg],
        arg_offset: usize,
    ) {
        let usage = self.uses.entry(def).or_default();
        if args.iter().any(|arg| arg.spread) {
            usage.indirect = true;
        } else {
            let count = arg_offset + args.len();
            usage.minimum_args = Some(usage.minimum_args.map_or(count, |old| old.min(count)));
        }
    }
}

impl radix_module::hir::visit::HirVisitor for CallableUseCollector<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        use radix_module::hir::visit::walk_expr;
        if let HirExpressionKind::Call(callee, _, args, _) = &expr.kind {
            if let HirExpressionKind::Path(def) = callee.kind {
                self.record_call_args(def, args, 0);
                for arg in args {
                    self.visit_expr(&arg.expr);
                }
                return;
            }
            if let HirExpressionKind::OptionalChain(
                receiver,
                radix_module::hir::HirOptionalChainKind::Member(method),
            ) = &callee.kind
                && let Some(def) = self.resolve_method_target(receiver, *method)
            {
                self.record_call_args(def, args, 1);
                self.visit_expr(receiver);
                for arg in args {
                    self.visit_expr(&arg.expr);
                }
                return;
            }
        }
        if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind
            && let Some(def) = self.resolve_method_target(receiver, *method)
        {
            self.record_call_args(def, args, 1);
            self.visit_expr(receiver);
            for arg in args {
                self.visit_expr(&arg.expr);
            }
            return;
        }
        if let HirExpressionKind::Path(def) = expr.kind {
            self.uses.entry(def).or_default().indirect = true;
        }
        walk_expr(self, expr);
    }
}

#[derive(Default)]
struct UnsafeCallableRefinements {
    parameter_type: bool,
    defaults: HashSet<usize>,
}

/// Build synthetic-callee parameter metadata with defaults transplanted into the caller.
///
/// Namespace-call and linked struct-method targets for `caller_path` participate. The shared map is
/// empty when there are no such targets; a target without linked parameter metadata gets no entry.
/// Each parameter retains its optional flag, and `default == None` means there is no supplied
/// default expression. Single-module call and method lowering use this map to supply omitted
/// imported arguments.
///
/// Defaults use the caller's interner/types and the linked-constant path map. Deterministic
/// call-target order matters because transplanting defaults allocates symbols and types.
///
/// # Errors
///
/// Accumulates diagnostics for unavailable source analyses, unknown nominal identities, and
/// unsupported defaults. Caller arena/cache mutations are not rolled back on failure.
fn imported_function_params_for_caller<'a>(
    caller_path: &Path,
    caller: &mut AnalyzedModule,
    others: impl IntoIterator<Item = &'a AnalyzedProgramNode>,
    links: &PackageMirLinks,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<
    std::sync::Arc<HashMap<DefId, Vec<radix_mir_lower::lower::ImportedCallableParam>>>,
    Vec<Diagnostic>,
> {
    let others = others.into_iter().collect::<Vec<_>>();
    // Never walk the std `HashMap` directly: each transplanted default interns
    // symbols/types into the caller, so the visit order fixes the emitted ids.
    let mut targets = links
        .calls
        .iter()
        .filter(|((path, _, _), _)| path == caller_path)
        .map(|((_, def_id, name), synthetic)| (0u8, def_id.0, name.as_str(), *synthetic))
        .collect::<Vec<_>>();
    if let Some(methods) = links.method_targets.get(caller_path) {
        targets.extend(
            methods
                .iter()
                .map(|((def_id, name), synthetic)| (1u8, def_id.0, name.as_str(), *synthetic)),
        );
    }
    if targets.is_empty() {
        return Ok(std::sync::Arc::new(HashMap::new()));
    }
    targets.sort_by(|lhs, rhs| (lhs.0, lhs.1, lhs.2).cmp(&(rhs.0, rhs.1, rhs.2)));
    let const_path_rewrites = linked_const_path_rewrites(links);
    let no_rewrites = HashMap::new();
    let mut parameters = HashMap::new();
    let mut diagnostics = Vec::new();
    let mut unsafe_refinements: HashMap<DefId, UnsafeCallableRefinements> = HashMap::new();
    for (_, _, _, synthetic) in targets {
        if parameters.contains_key(&synthetic) {
            continue;
        }
        let Some(imported) = links.imported_function_params.get(&synthetic) else {
            continue;
        };
        // The source analysis is borrowed from the sibling nodes (disjoint
        // from `caller`) or the library cache; only the interner needs cloning
        // (the caller borrow must not conflict with the package-unit borrow).
        let source = others
            .iter()
            .copied()
            .find(|unit| unit.path == imported.source_path)
            .map(|unit| {
                (
                    unit.analysis.interner.clone(),
                    &unit.analysis.types,
                    &unit.analysis.resolver,
                    unit.file_interface.clone(),
                )
            })
            .or_else(|| {
                let library = links
                    .libraries
                    .iter()
                    .find(|library| library.path == imported.source_path)?;
                let interface =
                    library_cached_file_interface(&library.import, library_resolver, library_cache)
                        .ok()?;
                let analysis =
                    library_cached_analysis(&library.import, library_resolver, library_cache)
                        .ok()?;
                Some((
                    analysis.interner.clone(),
                    &analysis.types,
                    &analysis.resolver,
                    interface,
                ))
            });
        let Some((source_interner, source_types, source_resolver, source_interface)) = source
        else {
            diagnostics.push(mir_issue_diag(
                caller_path,
                "package_mir_imported_default_unsupported",
                format!(
                    "package MIR could not find callable source unit `{}`",
                    imported.source_path.display()
                ),
            ));
            continue;
        };
        let source_exports = exported_nominal_names(&source_interface);
        let nominal_map = match build_nominal_remap(
            source_types,
            &source_interner,
            source_resolver,
            source_interface.identity.as_ref(),
            &source_exports,
            &HashSet::new(),
            caller,
            &HashMap::new(),
        ) {
            Ok(map) => map,
            Err(message) => {
                diagnostics.push(mir_issue_diag(
                    caller_path,
                    "package_mir_imported_default_unsupported",
                    message,
                ));
                continue;
            }
        };
        let empty_def_remap = HashMap::new();
        let empty_source_names = HashMap::new();
        let empty_shared_nominals = HashMap::new();
        let param_symbols =
            super::intern_param_symbols(source_types, &source_interner, &mut caller.interner);
        let record_field_symbols = super::intern_record_field_symbols(
            source_types,
            &source_interner,
            &mut caller.interner,
        );
        let unmapped_space_refinement = std::cell::Cell::new(false);
        let nominal = NominalImportContext {
            nominal_map: &nominal_map,
            def_remap: &empty_def_remap,
            source_names: &empty_source_names,
            shared_nominals: &empty_shared_nominals,
            param_symbols: &param_symbols,
            record_field_symbols: &record_field_symbols,
            space_refinement_spans: None,
            unmapped_space_refinement: &unmapped_space_refinement,
        };
        let mut imported_types = HashMap::new();
        let needs_param_types = imported.params.iter().any(|param| {
            (param.optional && param.default.is_none())
                || source_types.peel_access_marker(param.ty).0.is_some()
        });
        let mut params = Vec::with_capacity(imported.params.len());
        let mut failed = false;
        let mut unsafe_callable = UnsafeCallableRefinements::default();
        for (index, param) in imported.params.iter().enumerate() {
            imported_types.clear();
            let ty = needs_param_types.then(|| {
                import_semantic_type_with_nominal(
                    source_types,
                    &mut caller.types,
                    param.ty,
                    &mut imported_types,
                    Some(&nominal),
                )
            });
            let ty = if unmapped_space_refinement.replace(false) {
                unsafe_callable.parameter_type = true;
                None
            } else {
                ty
            };
            imported_types.clear();
            let default = match &param.default {
                Some(default) => match transplant_expr(
                    default,
                    &source_interner,
                    source_types,
                    &mut caller.interner,
                    &mut caller.types,
                    &mut imported_types,
                    Some(&nominal),
                    const_path_rewrites
                        .get(&imported.source_path)
                        .unwrap_or(&no_rewrites),
                ) {
                    Ok(expression) => Some(expression),
                    Err(message) => {
                        diagnostics.push(mir_issue_diag(
                            caller_path,
                            "package_mir_imported_default_unsupported",
                            message,
                        ));
                        failed = true;
                        break;
                    }
                },
                None => None,
            };
            let default = if unmapped_space_refinement.replace(false) {
                unsafe_callable.defaults.insert(index);
                None
            } else {
                default
            };
            params.push(radix_mir_lower::lower::ImportedCallableParam {
                ty,
                optional: param.optional,
                default,
            });
        }
        if unsafe_callable.parameter_type || !unsafe_callable.defaults.is_empty() {
            unsafe_refinements.insert(synthetic, unsafe_callable);
        }
        if !failed {
            parameters.insert(synthetic, params);
        }
    }
    // Namespace metadata can include unused exports. Refuse an unsafe default only if the
    // caller or one of its reachable defaults references it; unrelated exports must not block.
    use radix_module::hir::visit::HirVisitor;
    let mut collector = CallableUseCollector {
        uses: HashMap::new(),
        types: &caller.types,
        interner: &caller.interner,
        method_targets: links.method_targets.get(caller_path),
    };
    collector.visit_program(&caller.hir);
    loop {
        let before = collector.uses.clone();
        for ((path, _, _, template), instance) in &links.air_calls {
            if path == caller_path
                && let Some(usage) = collector.uses.get(&instance.target).copied()
            {
                let existing = collector.uses.entry(*template).or_default();
                existing.indirect |= usage.indirect;
                if let Some(count) = usage.minimum_args {
                    existing.minimum_args =
                        Some(existing.minimum_args.map_or(count, |old| old.min(count)));
                }
            }
        }
        for (target, usage) in collector.uses.clone() {
            if let Some(params) = parameters.get(&target) {
                for (index, param) in params.iter().enumerate() {
                    if (usage.indirect || usage.minimum_args.is_some_and(|count| count <= index))
                        && let Some(default) = &param.default
                    {
                        collector.visit_expr(default);
                    }
                }
            }
        }
        if collector.uses == before {
            break;
        }
    }
    if unsafe_refinements.iter().any(|(target, unsafe_params)| {
        collector.uses.get(target).is_some_and(|usage| {
            unsafe_params.parameter_type
                || usage.indirect
                || unsafe_params
                    .defaults
                    .iter()
                    .any(|index| usage.minimum_args.is_some_and(|count| count <= *index))
        })
    }) {
        diagnostics.push(mir_issue_diag(
            caller_path,
            "package_mir_imported_default_unsupported",
            "imported callable metadata contains a refined point without a checked refinement mapping"
                .to_owned(),
        ));
    }
    if diagnostics.is_empty() {
        Ok(std::sync::Arc::new(parameters))
    } else {
        Err(diagnostics)
    }
}

/// Build one synthetic constant item with its name, initializer, and types rehomed.
///
/// `member.konst` and all source tables must come from the same analysis. The member's synthetic
/// ID becomes the item definition and item HIR ID; nested expression IDs/spans remain copied.
/// Presentation annotations are discarded because the item is for execution, not re-emission.
///
/// # Errors
///
/// Returns an unknown-nominal or unsupported-initializer message. Target types/text may already
/// have been interned before failure.
fn transplant_data_member(
    member: &DataMemberLink,
    source_interner: &Interner,
    source_types: &TypeTable,
    source_resolver: &Resolver,
    source_interface: &FileInterface,
    const_path_rewrites: &HashMap<DefId, DefId>,
    target: &mut AnalyzedModule,
) -> Result<HirItem, String> {
    let mut imported = HashMap::new();
    let source_exports = exported_nominal_names(source_interface);
    // Build the canonical nominal remap so const
    // types/initializers referencing library nominals unify with the target's
    // semantic types (the linked source module's identity is the key).
    let nominal_map = build_nominal_remap(
        source_types,
        source_interner,
        source_resolver,
        source_interface.identity.as_ref(),
        &source_exports,
        &HashSet::new(),
        target,
        &HashMap::new(),
    )?;
    let empty_def_remap = HashMap::new();
    let empty_source_names = HashMap::new();
    let empty_shared_nominals = HashMap::new();
    let param_symbols =
        super::intern_param_symbols(source_types, source_interner, &mut target.interner);
    let record_field_symbols =
        super::intern_record_field_symbols(source_types, source_interner, &mut target.interner);
    let unmapped_space_refinement = std::cell::Cell::new(false);
    let nominal = NominalImportContext {
        nominal_map: &nominal_map,
        def_remap: &empty_def_remap,
        source_names: &empty_source_names,
        shared_nominals: &empty_shared_nominals,
        param_symbols: &param_symbols,
        record_field_symbols: &record_field_symbols,
        space_refinement_spans: None,
        unmapped_space_refinement: &unmapped_space_refinement,
    };
    let konst = HirConst {
        name: remap_symbol(member.konst.name, source_interner, &mut target.interner),
        ty: member.konst.ty.map(|ty| {
            import_semantic_type_with_nominal(
                source_types,
                &mut target.types,
                ty,
                &mut imported,
                Some(&nominal),
            )
        }),
        value: transplant_expr(
            &member.konst.value,
            source_interner,
            source_types,
            &mut target.interner,
            &mut target.types,
            &mut imported,
            Some(&nominal),
            const_path_rewrites,
        )?,
        mutable: member.konst.mutable,
        is_await: member.konst.is_await,
        // The authored form belongs to the source module's re-emission only.
        statica: member
            .konst
            .statica
            .as_ref()
            .map(|statica| radix_module::hir::HirStatic {
                authored: None,
                size_decl: statica.size_decl,
            }),
    };
    if unmapped_space_refinement.get() {
        return Err(
            "imported constant contains a refined point without a checked refinement mapping"
                .to_owned(),
        );
    }
    Ok(HirItem {
        annotations: Vec::new(),
        // Only the synthesized item's identity is new. Nested initializer expression IDs remain
        // copied from the source; this transplant does not allocate a fresh HIR subtree.
        id: HirId(member.synthetic.0),
        def_id: member.synthetic,
        kind: HirItemKind::Constant(konst),
        span: member.konst.value.span,
    })
}

/// Re-intern one genuine source text symbol in the target table.
///
/// The optional-symbol adapter is always given `Some`, so its fallback does not admit synthetic
/// tokens outside the source string table. Every caller must supply a resolvable text handle.
///
/// # Panics
///
/// Panics through `Interner::resolve` when `symbol` is outside `source`.
pub(super) fn remap_symbol(symbol: Symbol, source: &Interner, target: &mut Interner) -> Symbol {
    remap_optional_symbol(Some(symbol), source, target).unwrap_or(symbol)
}

/// Re-intern literal payload text (string, ascii, byte and regex contents, templates, string
/// keys) byte for byte. Payloads are data, not identifiers, so they skip the NFKC normalization
/// identifier interning applies (`…` would become `...`).
///
/// # Panics
///
/// Panics through `Interner::resolve` when `symbol` is outside `source`.
fn remap_payload_symbol(symbol: Symbol, source: &Interner, target: &mut Interner) -> Symbol {
    target.intern_raw(source.resolve(symbol))
}

/// Copy an admitted initializer/default expression into a caller's symbol and type arenas.
///
/// Preserve expression IDs and spans, import optional expression types, and recursively carry
/// literals, arithmetic, collection/formatting forms, type ascriptions, and unrouted conversions.
/// `const_path_rewrites` admits only paths to linked constants; calls, field accesses, struct
/// literals, and other unhandled shapes return an error rather than retaining foreign definitions.
/// `nominal == None` supplies no nominal-import context; `imported` memoizes type imports across
/// this transplant. Neither parameter makes arbitrary cross-analysis expressions safe.
///
/// # Errors
///
/// Returns a message for an unsupported expression, an unlinked path, or a routed conversion.
/// The destination arenas may have grown before the error; no rollback or HIR-ID allocation is
/// performed here.
fn transplant_expr(
    expr: &HirExpression,
    source_interner: &Interner,
    source_types: &TypeTable,
    entry_interner: &mut Interner,
    entry_types: &mut TypeTable,
    imported: &mut HashMap<TypeId, TypeId>,
    nominal: Option<&NominalImportContext<'_>>,
    const_path_rewrites: &HashMap<DefId, DefId>,
) -> Result<HirExpression, String> {
    let ty = expr.ty.map(|ty| {
        import_semantic_type_with_nominal(source_types, entry_types, ty, imported, nominal)
    });
    let kind = match &expr.kind {
        HirExpressionKind::Literal(literal) => {
            HirExpressionKind::Literal(transplant_literal(literal, source_interner, entry_interner))
        }
        HirExpressionKind::Empty => HirExpressionKind::Empty,
        HirExpressionKind::Binary(op, lhs, rhs) => HirExpressionKind::Binary(
            *op,
            Box::new(transplant_expr(
                lhs,
                source_interner,
                source_types,
                entry_interner,
                entry_types,
                imported,
                nominal,
                const_path_rewrites,
            )?),
            Box::new(transplant_expr(
                rhs,
                source_interner,
                source_types,
                entry_interner,
                entry_types,
                imported,
                nominal,
                const_path_rewrites,
            )?),
        ),
        HirExpressionKind::Unary(op, inner) => HirExpressionKind::Unary(
            *op,
            Box::new(transplant_expr(
                inner,
                source_interner,
                source_types,
                entry_interner,
                entry_types,
                imported,
                nominal,
                const_path_rewrites,
            )?),
        ),
        HirExpressionKind::Array(elements) => {
            let mut transplanted = Vec::with_capacity(elements.len());
            for element in elements {
                transplanted.push(match element {
                    radix_module::hir::HirArrayElement::Expr(element) => {
                        radix_module::hir::HirArrayElement::Expr(transplant_expr(
                            element,
                            source_interner,
                            source_types,
                            entry_interner,
                            entry_types,
                            imported,
                            nominal,
                            const_path_rewrites,
                        )?)
                    }
                    radix_module::hir::HirArrayElement::Spread(element) => {
                        radix_module::hir::HirArrayElement::Spread(transplant_expr(
                            element,
                            source_interner,
                            source_types,
                            entry_interner,
                            entry_types,
                            imported,
                            nominal,
                            const_path_rewrites,
                        )?)
                    }
                    radix_module::hir::HirArrayElement::Infer(span) => {
                        radix_module::hir::HirArrayElement::Infer(*span)
                    }
                });
            }
            HirExpressionKind::Array(transplanted)
        }
        HirExpressionKind::Tuple(items, type_args) => {
            let mut transplanted = Vec::with_capacity(items.len());
            for item in items {
                transplanted.push(transplant_expr(
                    item,
                    source_interner,
                    source_types,
                    entry_interner,
                    entry_types,
                    imported,
                    nominal,
                    const_path_rewrites,
                )?);
            }
            let type_args = type_args.as_ref().map(|args| {
                args.iter()
                    .map(|ty| {
                        import_semantic_type_with_nominal(
                            source_types,
                            entry_types,
                            *ty,
                            imported,
                            nominal,
                        )
                    })
                    .collect()
            });
            HirExpressionKind::Tuple(transplanted, type_args)
        }
        HirExpressionKind::FormatCall(template, items) => {
            let mut transplanted = Vec::with_capacity(items.len());
            for item in items {
                transplanted.push(transplant_expr(
                    item,
                    source_interner,
                    source_types,
                    entry_interner,
                    entry_types,
                    imported,
                    nominal,
                    const_path_rewrites,
                )?);
            }
            HirExpressionKind::FormatCall(
                remap_payload_symbol(*template, source_interner, entry_interner),
                transplanted,
            )
        }
        // Static type ascription (`∷`): the source expression and the target
        // type both travel. Const data members across library boundaries use
        // this shape for typed literals (`sit f32 GELU_ALPHA ← (0.79… ∷
        // f32)`), so the transplant must carry it through the entry's
        // top-level-const seam instead of failing closed.
        HirExpressionKind::Ascribe {
            source,
            target,
            entries,
        } => {
            let source = Box::new(transplant_expr(
                source,
                source_interner,
                source_types,
                entry_interner,
                entry_types,
                imported,
                nominal,
                const_path_rewrites,
            )?);
            let target = import_semantic_type_with_nominal(
                source_types,
                entry_types,
                *target,
                imported,
                nominal,
            );
            let entries = match entries {
                Some(fields) => {
                    let mut transplanted = Vec::with_capacity(fields.len());
                    for field in fields {
                        let key = match &field.key {
                            radix_module::hir::HirObjectKey::Ident(symbol) => {
                                radix_module::hir::HirObjectKey::Ident(remap_symbol(
                                    *symbol,
                                    source_interner,
                                    entry_interner,
                                ))
                            }
                            radix_module::hir::HirObjectKey::String(symbol) => {
                                radix_module::hir::HirObjectKey::String(remap_payload_symbol(
                                    *symbol,
                                    source_interner,
                                    entry_interner,
                                ))
                            }
                            radix_module::hir::HirObjectKey::Computed(expr) => {
                                radix_module::hir::HirObjectKey::Computed(transplant_expr(
                                    expr,
                                    source_interner,
                                    source_types,
                                    entry_interner,
                                    entry_types,
                                    imported,
                                    nominal,
                                    const_path_rewrites,
                                )?)
                            }
                            radix_module::hir::HirObjectKey::Spread(expr) => {
                                radix_module::hir::HirObjectKey::Spread(transplant_expr(
                                    expr,
                                    source_interner,
                                    source_types,
                                    entry_interner,
                                    entry_types,
                                    imported,
                                    nominal,
                                    const_path_rewrites,
                                )?)
                            }
                        };
                        let value = field
                            .value
                            .as_ref()
                            .map(|value| {
                                transplant_expr(
                                    value,
                                    source_interner,
                                    source_types,
                                    entry_interner,
                                    entry_types,
                                    imported,
                                    nominal,
                                    const_path_rewrites,
                                )
                            })
                            .transpose()?;
                        transplanted.push(HirObjectField { key, value });
                    }
                    Some(transplanted)
                }
                None => None,
            };
            HirExpressionKind::Ascribe {
                source,
                target,
                entries,
            }
        }
        // Runtime conversion (`↦ target`): module-level collection consts
        // convert their literal at initialization (for example, an array to a set).
        // The source expression, the conversion target
        // (type or clamp range), the codegen hint symbols, and the optional
        // inline recovery all travel; cross-analysis definitions inside them
        // still fail closed through the recursive transplant below.
        HirExpressionKind::Conversion {
            route,
            source,
            target,
            params,
            recovery,
            implicit,
        } => {
            // A routed conversion (ordo row, registered `@ conversio`)
            // names definitions of the source analysis; fail closed rather
            // than transplant them unmapped.
            if route.is_some() {
                return Err(
                    "package MIR cannot transplant a const data member initializer with an ordo or registered conversio row"
                        .to_string(),
                );
            }
            let source = Box::new(transplant_expr(
                source,
                source_interner,
                source_types,
                entry_interner,
                entry_types,
                imported,
                nominal,
                const_path_rewrites,
            )?);
            let radix_module::hir::HirConversionTarget::Type(ty) = target;
            let target =
                radix_module::hir::HirConversionTarget::Type(import_semantic_type_with_nominal(
                    source_types,
                    entry_types,
                    *ty,
                    imported,
                    nominal,
                ));
            let params = params
                .iter()
                .map(|param| remap_symbol(*param, source_interner, entry_interner))
                .collect();
            let recovery = match recovery {
                Some(recovery) => Some(Box::new(transplant_expr(
                    recovery,
                    source_interner,
                    source_types,
                    entry_interner,
                    entry_types,
                    imported,
                    nominal,
                    const_path_rewrites,
                )?)),
                None => None,
            };
            let implicit = implicit
                .clone()
                .map(|site| radix_module::hir::HirStoreSite {
                    slot: site
                        .slot
                        .map(|slot| remap_symbol(slot, source_interner, entry_interner)),
                    ..site
                });
            HirExpressionKind::Conversion {
                route: None,
                source,
                target,
                params,
                recovery,
                implicit,
            }
        }
        // Const-to-const reference: the initializer names another linked
        // const data member of the same source unit. Rewriting to its synthetic def
        // id materializes the reference through the entry's top-level-const
        // seam, exactly like the entry's own rewritten member references.
        // Paths without a linked const target — functions, non-linked
        // definitions, anything else the source analysis resolves — fail
        // closed below.
        HirExpressionKind::Path(def_id) => match const_path_rewrites.get(def_id) {
            Some(synthetic) => HirExpressionKind::Path(*synthetic),
            None => {
                return Err(
                    "package MIR cannot transplant const data member initializer Path reference without a linked const data member target"
                        .to_string(),
                );
            }
        },
        _ => {
            return Err(
                "package MIR cannot transplant const data member initializer with unsupported expression shape"
                    .to_string(),
            );
        }
    };
    Ok(HirExpression {
        id: expr.id,
        kind,
        ty,
        span: expr.span,
    })
}

/// Copy literal payloads, re-interning every text-backed component in the caller.
///
/// Owned integer/JSON payloads are cloned and scalar payloads are copied. Decimal digit text
/// must travel independently of its approximate floating value.
fn transplant_literal(
    literal: &HirLiteral,
    source_interner: &Interner,
    entry_interner: &mut Interner,
) -> HirLiteral {
    match literal {
        HirLiteral::String(symbol) => HirLiteral::String(remap_payload_symbol(
            *symbol,
            source_interner,
            entry_interner,
        )),
        HirLiteral::Ascii(symbol) => HirLiteral::Ascii(remap_payload_symbol(
            *symbol,
            source_interner,
            entry_interner,
        )),
        HirLiteral::Bytes(symbol) => HirLiteral::Bytes(remap_payload_symbol(
            *symbol,
            source_interner,
            entry_interner,
        )),
        HirLiteral::Regex(pattern, flags) => HirLiteral::Regex(
            remap_payload_symbol(*pattern, source_interner, entry_interner),
            flags
                .as_ref()
                .map(|flags| remap_payload_symbol(*flags, source_interner, entry_interner)),
        ),
        HirLiteral::Int(value) => HirLiteral::Int(*value),
        HirLiteral::IntText { value, text } => HirLiteral::IntText {
            value: *value,
            text: remap_symbol(*text, source_interner, entry_interner),
        },
        // Canonical integer digits are owned text, not an interner symbol.
        HirLiteral::BigInt(digits) => HirLiteral::BigInt(digits.clone()),
        HirLiteral::Infinity => HirLiteral::Infinity,
        HirLiteral::NaN => HirLiteral::NaN,
        // Plain floating payloads copy directly. The FloatText case must also re-intern its
        // decimal digits so lowering can derive the exact scaled carrier, not only an f64.
        HirLiteral::Float(value) => HirLiteral::Float(*value),
        HirLiteral::FloatText { value, text, atom } => HirLiteral::FloatText {
            value: *value,
            text: remap_symbol(*text, source_interner, entry_interner),
            atom: *atom,
        },
        HirLiteral::JsonValue(value) => HirLiteral::JsonValue(value.clone()),
        HirLiteral::Bool(value) => HirLiteral::Bool(*value),
        HirLiteral::Nil => HirLiteral::Nil,
    }
}

#[cfg(test)]
#[path = "lower_package_test.rs"]
mod tests;
