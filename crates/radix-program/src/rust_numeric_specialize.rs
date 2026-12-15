//! Cross-module numeric-generic instance materialization for the package Rust route.
//!
//! During per-unit qualification for the Rust target, packages defer cross-module numeric-generic
//! calls and retain exported templates so this pass can materialize concrete `<name>__<width>`
//! clones inside their provider modules (in-package siblings and inlined libraries), retarget
//! namespace and selective calls in importers, run the concrete post-specialization gates
//! (`check_instance_constant_stores`, `kernel_legality`, `float_literal_fold`, `float_widen`,
//! and `function_facts` refresh), and prune unreferenced templates before Rust source emission.
//!
//! Runs in a bounded fixpoint loop so multi-hop cross-module generic chains (`main` → `a.f<f32>`
//! → `b.g<f32>`) specialize cleanly. Any cross-module call whose concrete witness cannot be
//! established fails closed with `SEM011 numeric_param_cross_module_unspecialized`.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};

use radix_module::DiagnosticConvert;
use radix_module::diagnostics::Diagnostic;

use radix_module::driver::AnalyzedModule;
use radix_module::hir::visit::{
    HirVisitor, HirVisitorMut, walk_block, walk_expr, walk_expr_mut, walk_item, walk_item_mut,
};
use radix_module::hir::{
    DefId, HirExpression, HirExpressionKind, HirImportItem, HirItem, HirItemKind, HirTypeParam,
    LibraryIdentity, LibraryItem, LibraryItemKind, LibraryProvider,
};
use radix_module::lexer::{Interner, Span, Symbol};
use radix_module::semantic::passes::air_specialize::{
    AirInstanceKey, AirSpecializationRequest, SpecializationSelector, instance_key,
    remove_unused_numeric_templates_in_module,
};
use radix_types::{DeviceMode, ResolvedGenericCall, TypeId, TypeTableSnapshot};

use crate::LibraryImportBinding;
use crate::analyze::{AnalyzedProgram, ModuleId};
use crate::import_graph::{ImportResolution, resolve_import};
use crate::library::{
    LibraryInterfaceCache, LibraryResolver, library_cached_analysis,
    library_cached_expanded_imports, synthetic_library_item_def_id,
    with_library_cached_analysis_and_locale_mut, with_library_cached_analysis_mut,
};
use crate::paths::normalize_path;
use crate::specialize_support::{
    bindings_are_concrete, cross_module_unspecialized_diagnostic,
    filter_call_type_args_for_instance, find_hir_function, generic_numeric_params,
    infer_concrete_call, is_uninstantiated_numeric_template, rehome_bindings_for_target,
    run_numeric_concrete_gates,
};

/// Owner of a caller or provider module in the Rust package closure.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum ModuleOwner {
    Sibling(ModuleId),
    Library(PathBuf),
    /// Prebuilt crate-linked library dependency (`linked_library_crates`): this consumer cannot
    /// materialize new concrete clones inside the external crate, so calls to exported
    /// numeric-generic templates in it must fail closed with
    /// `SEM011 numeric_param_cross_module_unspecialized`.
    LinkedCrateLibrary(PathBuf),
}

/// Syntactic shape of one discovered cross-module call site in caller HIR.
#[derive(Clone, Debug)]
enum CallForm {
    NamespaceMethod { import_def: DefId },
    NamespaceField { import_def: DefId },
    SelectivePath { import_item_def: DefId },
}

/// One discovered cross-module call to an exported numeric-generic template.
#[derive(Clone)]
struct DiscoveredNumericCall {
    caller: ModuleOwner,
    caller_path: PathBuf,
    caller_def: Option<DefId>,
    call_span: Span,
    callee_name: String,
    form: CallForm,
    provider: ModuleOwner,
    provider_library: Option<LibraryImportBinding>,
    target_def: DefId,
    target_params: Vec<HirTypeParam>,
    resolved: Option<ResolvedGenericCall>,
    explicit_args: Vec<TypeId>,
    caller_types: TypeTableSnapshot,
    caller_interner: Interner,
}

/// One planned rewrite for a discovered call site after provider materialization.
#[derive(Clone)]
struct PlannedRustRewrite {
    caller_def: Option<DefId>,
    call_span: Span,
    form: CallForm,
    instance_name: String,
    has_residual_size_params: bool,
    provider_library: Option<LibraryImportBinding>,
}

/// Materialize concrete cross-module numeric-generic instances across the Rust package closure,
/// retarget all importer call sites, and prune unreferenced numeric-generic templates.
///
/// # Errors
/// Returns `SEM011 numeric_param_cross_module_unspecialized` for calls without concrete witnesses
/// or if cross-module specialization fails to converge within the round budget, plus any
/// post-specialization store/bits/legality or library-cache diagnostics.
pub(crate) fn specialize_package_numeric_instances(
    package: &mut AnalyzedProgram,
    nodes_by_path: &HashMap<PathBuf, ModuleId>,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    loaded_links: Option<&BTreeMap<PathBuf, BTreeMap<String, PathBuf>>>,
) -> Result<(), Vec<Diagnostic>> {
    let linked_library_crates =
        crate::artifact_plan::linked_library_crate_map(&package.spec.package_root);
    let inlined_libraries = collect_inlined_libraries(
        package,
        library_resolver,
        library_cache,
        &linked_library_crates,
    )?;
    let max_rounds = package
        .nodes
        .len()
        .saturating_add(inlined_libraries.len())
        .saturating_mul(8)
        .max(64);
    specialize_package_numeric_instances_inner(
        package,
        nodes_by_path,
        &inlined_libraries,
        &linked_library_crates,
        library_resolver,
        library_cache,
        loaded_links,
        max_rounds,
    )
}

#[cfg(test)]
pub(super) fn specialize_package_numeric_instances_with_limit(
    package: &mut AnalyzedProgram,
    nodes_by_path: &HashMap<PathBuf, ModuleId>,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    loaded_links: Option<&BTreeMap<PathBuf, BTreeMap<String, PathBuf>>>,
    max_rounds: usize,
) -> Result<(), Vec<Diagnostic>> {
    let linked_library_crates =
        crate::artifact_plan::linked_library_crate_map(&package.spec.package_root);
    let inlined_libraries = collect_inlined_libraries(
        package,
        library_resolver,
        library_cache,
        &linked_library_crates,
    )?;
    specialize_package_numeric_instances_inner(
        package,
        nodes_by_path,
        &inlined_libraries,
        &linked_library_crates,
        library_resolver,
        library_cache,
        loaded_links,
        max_rounds,
    )
}

#[allow(clippy::too_many_arguments)]
fn specialize_package_numeric_instances_inner(
    package: &mut AnalyzedProgram,
    nodes_by_path: &HashMap<PathBuf, ModuleId>,
    inlined_libraries: &BTreeMap<PathBuf, LibraryImportBinding>,
    linked_library_crates: &BTreeMap<String, String>,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    loaded_links: Option<&BTreeMap<PathBuf, BTreeMap<String, PathBuf>>>,
    max_rounds: usize,
) -> Result<(), Vec<Diagnostic>> {
    let device_mode = package.device_mode;
    let keep_authored_constants = package.keep_authored_constants;
    let package_locale_pack = package.locale_pack.clone();
    let mut replaced_selective_defs: HashMap<ModuleOwner, HashSet<DefId>> = HashMap::new();
    let mut errors = Vec::new();
    let mut converged = false;

    for _ in 0..max_rounds {
        let calls = discover_all_calls(
            package,
            nodes_by_path,
            inlined_libraries,
            linked_library_crates,
            library_resolver,
            library_cache,
            loaded_links,
        );
        if calls.is_empty() {
            converged = true;
            break;
        }

        let mut grouped: BTreeMap<ModuleOwner, Vec<DiscoveredNumericCall>> = BTreeMap::new();
        for call in calls {
            if matches!(call.provider, ModuleOwner::LinkedCrateLibrary(_))
                || (call.resolved.is_none() && call.explicit_args.is_empty())
            {
                errors.push(cross_module_unspecialized_diagnostic(
                    &call.caller_path,
                    call.call_span,
                    call.callee_name.clone(),
                ));
                continue;
            }
            grouped.entry(call.provider.clone()).or_default().push(call);
        }
        if !errors.is_empty() {
            return Err(errors);
        }

        let mut rewrites_by_caller: BTreeMap<ModuleOwner, Vec<PlannedRustRewrite>> =
            BTreeMap::new();

        for (provider, provider_calls) in grouped {
            match provider {
                ModuleOwner::Sibling(ref module_id) => {
                    materialize_sibling_provider(
                        module_id,
                        &provider_calls,
                        package,
                        device_mode,
                        keep_authored_constants,
                        &mut rewrites_by_caller,
                        &mut errors,
                    );
                }
                ModuleOwner::Library(_) => {
                    materialize_library_provider(
                        &provider_calls,
                        library_resolver,
                        library_cache,
                        device_mode,
                        keep_authored_constants,
                        package_locale_pack.as_ref(),
                        &mut rewrites_by_caller,
                        &mut errors,
                    );
                }
                ModuleOwner::LinkedCrateLibrary(_) => {
                    for call in &provider_calls {
                        errors.push(cross_module_unspecialized_diagnostic(
                            &call.caller_path,
                            call.call_span,
                            call.callee_name.clone(),
                        ));
                    }
                }
            }
        }
        if !errors.is_empty() {
            return Err(errors);
        }

        if rewrites_by_caller.is_empty() {
            break;
        }

        let mut any_applied = false;
        for (caller, rewrites) in rewrites_by_caller {
            if rewrites.is_empty() {
                continue;
            }
            any_applied = true;
            let replaced = replaced_selective_defs.entry(caller.clone()).or_default();
            match caller {
                ModuleOwner::Sibling(module_id) => {
                    if let Some(unit) = package.nodes.get_mut(&module_id) {
                        apply_caller_rewrites(&mut unit.analysis, &rewrites, replaced);
                    }
                }
                ModuleOwner::Library(lib_path) => {
                    if let Some(import) = inlined_libraries.get(&lib_path) {
                        with_library_cached_analysis_mut(
                            import,
                            library_resolver,
                            library_cache,
                            |analysis, _| {
                                apply_caller_rewrites(analysis, &rewrites, replaced);
                                Ok(())
                            },
                        )
                        .map_err(|diag| vec![diag])?;
                    }
                }
                ModuleOwner::LinkedCrateLibrary(_) => {}
            }
        }

        if !any_applied {
            break;
        }
    }

    if !converged {
        let remaining = discover_all_calls(
            package,
            nodes_by_path,
            inlined_libraries,
            linked_library_crates,
            library_resolver,
            library_cache,
            loaded_links,
        );
        if !remaining.is_empty() {
            return Err(remaining
                .into_iter()
                .map(|call| {
                    cross_module_unspecialized_diagnostic(
                        &call.caller_path,
                        call.call_span,
                        call.callee_name,
                    )
                })
                .collect());
        }
    }

    // Prune unreferenced numeric-generic templates across all package units and inlined libraries
    // now that every concrete cross-module call has been retargeted.
    for (module_id, unit) in &mut package.nodes {
        let removed = remove_unused_numeric_templates_in_module(
            &mut unit.analysis.hir,
            &unit.analysis.radix_lanes,
            SpecializationSelector::NumericAll,
        );
        unit.analysis.presentation.loops.control_destinations.retain(|(id, _)| !removed.contains(id));
        if let Some(replaced) =
            replaced_selective_defs.get(&ModuleOwner::Sibling(module_id.clone()))
        {
            prune_unused_selective_import_items(&mut unit.analysis.hir, replaced);
        }
    }
    for (lib_path, import) in inlined_libraries {
        let replaced = replaced_selective_defs
            .get(&ModuleOwner::Library(lib_path.clone()))
            .cloned()
            .unwrap_or_default();
        with_library_cached_analysis_mut(import, library_resolver, library_cache, |analysis, _| {
            let removed = remove_unused_numeric_templates_in_module(
                &mut analysis.hir,
                &analysis.radix_lanes,
                SpecializationSelector::NumericAll,
            );
            analysis.presentation.loops.control_destinations.retain(|(id, _)| !removed.contains(id));
            if !replaced.is_empty() {
                prune_unused_selective_import_items(&mut analysis.hir, &replaced);
            }
            Ok(())
        })
        .map_err(|diag| vec![diag])?;
    }

    Ok(())
}

/// Collect the transitive closure of inlined library imports keyed by normalized interface path.
fn collect_inlined_libraries(
    package: &AnalyzedProgram,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    linked_library_crates: &BTreeMap<String, String>,
) -> Result<BTreeMap<PathBuf, LibraryImportBinding>, Vec<Diagnostic>> {
    let mut found = BTreeMap::new();
    let mut pending: VecDeque<LibraryImportBinding> = package
        .nodes
        .values()
        .flat_map(|unit| unit.expanded_library_imports.iter().cloned())
        .collect();
    while let Some(import) = pending.pop_front() {
        if linked_library_crates.contains_key(&import.module.package) {
            continue;
        }
        let path = normalize_path(&import.module.interface_path);
        if found.contains_key(&path) {
            continue;
        }
        let nested = library_cached_expanded_imports(&import, library_resolver, library_cache)
            .map_err(|diag| vec![diag])?;
        pending.extend(nested);
        found.insert(path, import);
    }
    Ok(found)
}

#[derive(Clone)]
struct ResolvedImportTarget {
    owner: ModuleOwner,
    library: Option<LibraryImportBinding>,
}

/// Imported namespace and selective targets visible in one caller module.
struct CallerImports {
    /// Import binding `DefId` → `(target, binding symbol)`.
    namespaces: HashMap<DefId, (ResolvedImportTarget, Symbol)>,
    /// Selective import item `DefId` → `(target, imported member name)`.
    selective: HashMap<DefId, (ResolvedImportTarget, String)>,
}

#[allow(clippy::too_many_arguments)]
fn resolve_caller_imports(
    caller_path: &Path,
    analysis: &AnalyzedModule,
    expanded_library_imports: &[LibraryImportBinding],
    package: &AnalyzedProgram,
    nodes_by_path: &HashMap<PathBuf, ModuleId>,
    inlined_libraries: &BTreeMap<PathBuf, LibraryImportBinding>,
    linked_library_crates: &BTreeMap<String, String>,
    library_resolver: &LibraryResolver,
    loaded_links: Option<&BTreeMap<String, PathBuf>>,
) -> CallerImports {
    let mut namespaces = HashMap::new();
    let mut selective = HashMap::new();

    let match_expanded_library =
        |import_selective: bool, import_path_str: &str, binding_name: &str| {
            expanded_library_imports
                .iter()
                .find(|lib| {
                    if import_selective {
                        lib.binding == import_path_str
                    } else {
                        lib.binding == binding_name
                    }
                })
                .and_then(|lib| {
                    let norm = normalize_path(&lib.module.interface_path);
                    if let Some(entry) = inlined_libraries.get(&norm) {
                        Some(ResolvedImportTarget {
                            owner: ModuleOwner::Library(norm),
                            library: Some(entry.clone()),
                        })
                    } else if linked_library_crates.contains_key(&lib.module.package) {
                        Some(ResolvedImportTarget {
                            owner: ModuleOwner::LinkedCrateLibrary(norm),
                            library: Some(lib.clone()),
                        })
                    } else {
                        None
                    }
                })
        };

    for item in &analysis.hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let import_path_str = analysis.interner.resolve(import.path);

        for import_item in &import.items {
            let binding_sym = import_item.alias.unwrap_or(import_item.name);
            let binding_name = analysis.interner.resolve(binding_sym);
            let member_name = analysis.interner.resolve(import_item.name);

            let target = if let Some(links) = loaded_links {
                links
                    .get(binding_name)
                    .and_then(|target_path| {
                        let norm = normalize_path(target_path);
                        nodes_by_path.get(&norm).map(|id| ResolvedImportTarget {
                            owner: ModuleOwner::Sibling(id.clone()),
                            library: None,
                        })
                    })
                    .or_else(|| {
                        match_expanded_library(import.selective, import_path_str, binding_name)
                    })
            } else {
                match resolve_import(
                    &package.spec,
                    library_resolver,
                    caller_path,
                    import_path_str,
                ) {
                    ImportResolution::Local(target_path)
                    | ImportResolution::Template {
                        path: target_path, ..
                    } => {
                        let norm = normalize_path(&target_path);
                        nodes_by_path.get(&norm).map(|id| ResolvedImportTarget {
                            owner: ModuleOwner::Sibling(id.clone()),
                            library: None,
                        })
                    }
                    ImportResolution::Library(resolved_module) => {
                        let norm = normalize_path(&resolved_module.interface_path);
                        if let Some(entry) = inlined_libraries.get(&norm) {
                            Some(ResolvedImportTarget {
                                owner: ModuleOwner::Library(norm),
                                library: Some(entry.clone()),
                            })
                        } else if linked_library_crates.contains_key(&resolved_module.package) {
                            let binding = expanded_library_imports
                                .iter()
                                .find(|lib| normalize_path(&lib.module.interface_path) == norm)
                                .cloned()
                                .unwrap_or(LibraryImportBinding {
                                    binding: if import.selective {
                                        import_path_str.to_owned()
                                    } else {
                                        binding_name.to_owned()
                                    },
                                    selective: import.selective,
                                    visibility: radix_module::syntax::Visibility::Private,
                                    import_span: item.span,
                                    module: resolved_module,
                                });
                            Some(ResolvedImportTarget {
                                owner: ModuleOwner::LinkedCrateLibrary(norm),
                                library: Some(binding),
                            })
                        } else {
                            None
                        }
                    }
                    _ => match_expanded_library(import.selective, import_path_str, binding_name),
                }
            };

            let Some(target) = target else {
                continue;
            };
            if import.selective {
                selective.insert(import_item.def_id, (target, member_name.to_owned()));
            } else {
                namespaces.insert(import_item.def_id, (target, binding_sym));
            }
        }
    }

    CallerImports {
        namespaces,
        selective,
    }
}

struct RawRustCall {
    call_id: radix_module::hir::HirId,
    caller_def: Option<DefId>,
    call_span: Span,
    form: CallForm,
    target: ResolvedImportTarget,
    canonical_member: String,
    callee_name: String,
    explicit_args: Vec<TypeId>,
    arg_types: Vec<Option<TypeId>>,
    ret_type: Option<TypeId>,
}

struct CallerCallCollector<'a> {
    analysis: &'a AnalyzedModule,
    imports: &'a CallerImports,
    caller_def: Option<DefId>,
    calls: Vec<RawRustCall>,
}

impl HirVisitor for CallerCallCollector<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::MethodCall(receiver, method, explicit_args, args, _) => {
                if let HirExpressionKind::Path(import_def) = receiver.kind
                    && let Some((target, binding_sym)) = self.imports.namespaces.get(&import_def)
                {
                    let canonical_sym = self
                        .analysis
                        .resolver
                        .imported_export_canonical_name(*binding_sym, *method);
                    let canonical_member = self.analysis.interner.resolve(canonical_sym).to_owned();
                    let callee_name = format!(
                        "{}.{}",
                        self.analysis.interner.resolve(*binding_sym),
                        self.analysis.interner.resolve(*method)
                    );
                    self.calls.push(RawRustCall {
                        call_id: expr.id,
                        caller_def: self.caller_def,
                        call_span: expr.span,
                        form: CallForm::NamespaceMethod { import_def },
                        target: target.clone(),
                        canonical_member,
                        callee_name,
                        explicit_args: explicit_args.clone(),
                        arg_types: args.iter().map(|arg| arg.expr.ty).collect(),
                        ret_type: expr.ty,
                    });
                }
            }
            HirExpressionKind::Call(callee, explicit_args, args, _) => match &callee.kind {
                HirExpressionKind::Field(receiver, member) => {
                    if let HirExpressionKind::Path(import_def) = receiver.kind
                        && let Some((target, binding_sym)) =
                            self.imports.namespaces.get(&import_def)
                    {
                        let canonical_sym = self
                            .analysis
                            .resolver
                            .imported_export_canonical_name(*binding_sym, *member);
                        let canonical_member =
                            self.analysis.interner.resolve(canonical_sym).to_owned();
                        let callee_name = format!(
                            "{}.{}",
                            self.analysis.interner.resolve(*binding_sym),
                            self.analysis.interner.resolve(*member)
                        );
                        self.calls.push(RawRustCall {
                            call_id: expr.id,
                            caller_def: self.caller_def,
                            call_span: expr.span,
                            form: CallForm::NamespaceField { import_def },
                            target: target.clone(),
                            canonical_member,
                            callee_name,
                            explicit_args: explicit_args.clone(),
                            arg_types: args.iter().map(|arg| arg.expr.ty).collect(),
                            ret_type: expr.ty,
                        });
                    }
                }
                HirExpressionKind::Path(def_id) => {
                    if let Some((target, member_name)) = self.imports.selective.get(def_id) {
                        self.calls.push(RawRustCall {
                            call_id: expr.id,
                            caller_def: self.caller_def,
                            call_span: expr.span,
                            form: CallForm::SelectivePath {
                                import_item_def: *def_id,
                            },
                            target: target.clone(),
                            canonical_member: member_name.clone(),
                            callee_name: member_name.clone(),
                            explicit_args: explicit_args.clone(),
                            arg_types: args.iter().map(|arg| arg.expr.ty).collect(),
                            ret_type: expr.ty,
                        });
                    }
                }
                _ => {}
            },
            _ => {}
        }
        walk_expr(self, expr);
    }
}

#[allow(clippy::too_many_arguments)]
fn discover_all_calls(
    package: &AnalyzedProgram,
    nodes_by_path: &HashMap<PathBuf, ModuleId>,
    inlined_libraries: &BTreeMap<PathBuf, LibraryImportBinding>,
    linked_library_crates: &BTreeMap<String, String>,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    loaded_links: Option<&BTreeMap<PathBuf, BTreeMap<String, PathBuf>>>,
) -> Vec<DiscoveredNumericCall> {
    let mut discovered = Vec::new();

    for (module_id, unit) in &package.nodes {
        let imports = resolve_caller_imports(
            &unit.path,
            &unit.analysis,
            &unit.expanded_library_imports,
            package,
            nodes_by_path,
            inlined_libraries,
            linked_library_crates,
            library_resolver,
            loaded_links.and_then(|links| links.get(&unit.path)),
        );
        discover_unit_calls(
            ModuleOwner::Sibling(module_id.clone()),
            &unit.path,
            &unit.analysis,
            &imports,
            package,
            library_resolver,
            library_cache,
            &mut discovered,
        );
    }

    for (lib_path, import) in inlined_libraries {
        let Ok(analysis) = library_cached_analysis(import, library_resolver, library_cache) else {
            continue;
        };
        let lib_analysis = analysis.clone();
        let nested_imports =
            library_cached_expanded_imports(import, library_resolver, library_cache)
                .unwrap_or_default();
        let imports = resolve_caller_imports(
            lib_path,
            &lib_analysis,
            &nested_imports,
            package,
            nodes_by_path,
            inlined_libraries,
            linked_library_crates,
            library_resolver,
            None,
        );
        discover_unit_calls(
            ModuleOwner::Library(lib_path.clone()),
            lib_path,
            &lib_analysis,
            &imports,
            package,
            library_resolver,
            library_cache,
            &mut discovered,
        );
    }

    discovered
}

#[allow(clippy::too_many_arguments)]
fn discover_unit_calls(
    caller: ModuleOwner,
    caller_path: &Path,
    analysis: &AnalyzedModule,
    imports: &CallerImports,
    package: &AnalyzedProgram,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    discovered: &mut Vec<DiscoveredNumericCall>,
) {
    if imports.namespaces.is_empty() && imports.selective.is_empty() {
        return;
    }

    let mut raw_calls = Vec::new();
    if let Some(entry) = &analysis.hir.entry {
        let mut collector = CallerCallCollector {
            analysis,
            imports,
            caller_def: None,
            calls: Vec::new(),
        };
        walk_block(&mut collector, entry);
        raw_calls.extend(collector.calls);
    }
    for item in &analysis.hir.items {
        if is_uninstantiated_numeric_template(
            item,
            &analysis.radix_lanes,
            &analysis.types,
            &analysis.tensor_edge_policies,
        ) {
            continue;
        }
        let mut collector = CallerCallCollector {
            analysis,
            imports,
            caller_def: Some(item.def_id),
            calls: Vec::new(),
        };
        walk_item(&mut collector, item);
        raw_calls.extend(collector.calls);
    }

    for raw in raw_calls {
        let provider_info = match &raw.target.owner {
            ModuleOwner::Sibling(target_id) => package.nodes.get(target_id).and_then(|node| {
                let target_def = find_function_def_by_name(
                    &node.analysis.hir,
                    &node.analysis.interner,
                    &raw.canonical_member,
                )?;
                let target_params = generic_numeric_params(
                    &node.analysis.hir,
                    &node.analysis.radix_lanes,
                    &node.analysis.types,
                    &node.analysis.tensor_edge_policies,
                    target_def,
                    true,
                )?;
                let target_fn = find_hir_function(&node.analysis.hir, target_def)?.clone();
                Some((
                    target_def,
                    target_params,
                    target_fn,
                    node.analysis.types.clone(),
                    node.analysis.interner.clone(),
                ))
            }),
            ModuleOwner::Library(_) | ModuleOwner::LinkedCrateLibrary(_) => {
                raw.target.library.as_ref().and_then(|import| {
                    let target_analysis =
                        library_cached_analysis(import, library_resolver, library_cache).ok()?;
                    let target_def = find_function_def_by_name(
                        &target_analysis.hir,
                        &target_analysis.interner,
                        &raw.canonical_member,
                    )?;
                    let target_params = generic_numeric_params(
                        &target_analysis.hir,
                        &target_analysis.radix_lanes,
                        &target_analysis.types,
                        &target_analysis.tensor_edge_policies,
                        target_def,
                        true,
                    )?;
                    let target_fn = find_hir_function(&target_analysis.hir, target_def)?.clone();
                    Some((
                        target_def,
                        target_params,
                        target_fn,
                        target_analysis.types.clone(),
                        target_analysis.interner.clone(),
                    ))
                })
            }
        };

        let Some((target_def, target_params, target_fn, target_types, target_interner)) =
            provider_info
        else {
            continue;
        };

        let mut caller_types_work = analysis.types.clone();
        let mut caller_interner_work = analysis.interner.clone();
        let mut resolved = analysis
            .types
            .resolved_generic_calls
            .iter()
            .find(|row| row.call_id == Some(raw.call_id))
            .cloned();
        let is_concrete = resolved
            .as_ref()
            .is_some_and(|row| bindings_are_concrete(&row.bindings, &caller_types_work, false));
        if !is_concrete
            && let Some(inferred) = infer_concrete_call(
                target_def,
                &target_params,
                &target_fn,
                &target_types,
                &target_interner,
                &raw.explicit_args,
                &raw.arg_types,
                raw.ret_type,
                &mut caller_types_work,
                &mut caller_interner_work,
                raw.call_span,
                raw.call_id,
                false,
            )
        {
            resolved = Some(inferred);
        }

        discovered.push(DiscoveredNumericCall {
            caller: caller.clone(),
            caller_path: caller_path.to_path_buf(),
            caller_def: raw.caller_def,
            call_span: raw.call_span,
            callee_name: raw.callee_name,
            form: raw.form,
            provider: raw.target.owner,
            provider_library: raw.target.library,
            target_def,
            target_params,
            resolved,
            explicit_args: raw.explicit_args,
            caller_types: caller_types_work.snapshot(),
            caller_interner: caller_interner_work,
        });
    }
}

fn find_function_def_by_name(
    hir: &radix_module::hir::HirModule,
    interner: &Interner,
    name: &str,
) -> Option<DefId> {
    hir.items.iter().find_map(|item| {
        let HirItemKind::Function(func) = &item.kind else {
            return None;
        };
        (interner.resolve(func.name) == name).then_some(item.def_id)
    })
}

fn materialize_sibling_provider(
    module_id: &ModuleId,
    calls: &[DiscoveredNumericCall],
    package: &mut AnalyzedProgram,
    device_mode: DeviceMode,
    keep_authored_constants: bool,
    rewrites_by_caller: &mut BTreeMap<ModuleOwner, Vec<PlannedRustRewrite>>,
    errors: &mut Vec<Diagnostic>,
) {
    let package_locale_pack = package.locale_pack.clone();
    let Some(provider) = package.nodes.get_mut(module_id) else {
        return;
    };
    let target_path = provider.path.clone();
    let locale_pack = provider
        .locale_pack
        .as_ref()
        .or(package_locale_pack.as_ref());
    let materialized = materialize_in_analysis(
        &target_path,
        calls,
        &mut provider.analysis,
        device_mode,
        keep_authored_constants,
        locale_pack,
        errors,
    );
    if !errors.is_empty() {
        return;
    }

    for (instance_name, _) in materialized.by_key.values() {
        if !provider.export_names.contains(instance_name) {
            provider.export_names.push(instance_name.clone());
        }
    }

    for (call, key) in calls.iter().zip(materialized.keys) {
        let Some((instance_name, has_residual_size_params)) = materialized.by_key.get(&key) else {
            errors.push(cross_module_unspecialized_diagnostic(
                &call.caller_path,
                call.call_span,
                call.callee_name.clone(),
            ));
            continue;
        };
        rewrites_by_caller
            .entry(call.caller.clone())
            .or_default()
            .push(PlannedRustRewrite {
                caller_def: call.caller_def,
                call_span: call.call_span,
                form: call.form.clone(),
                instance_name: instance_name.clone(),
                has_residual_size_params: *has_residual_size_params,
                provider_library: None,
            });
    }
}

#[allow(clippy::too_many_arguments)]
fn materialize_library_provider(
    calls: &[DiscoveredNumericCall],
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    device_mode: DeviceMode,
    keep_authored_constants: bool,
    package_locale_pack: Option<&radix_module::locale::LocalePack>,
    rewrites_by_caller: &mut BTreeMap<ModuleOwner, Vec<PlannedRustRewrite>>,
    errors: &mut Vec<Diagnostic>,
) {
    let Some(import) = calls.first().and_then(|c| c.provider_library.clone()) else {
        return;
    };
    let target_path = normalize_path(&import.module.interface_path);
    let mut local_errors = Vec::new();
    let result = with_library_cached_analysis_and_locale_mut(
        &import,
        library_resolver,
        library_cache,
        |analysis, library_locale_pack, _| {
            Ok(materialize_in_analysis(
                &target_path,
                calls,
                analysis,
                device_mode,
                keep_authored_constants,
                library_locale_pack.or(package_locale_pack),
                &mut local_errors,
            ))
        },
    );
    let materialized = match result {
        Ok(mat) => mat,
        Err(diag) => {
            errors.push(diag);
            return;
        }
    };
    if !local_errors.is_empty() {
        errors.extend(local_errors);
        return;
    }

    for (call, key) in calls.iter().zip(materialized.keys) {
        let Some((instance_name, has_residual_size_params)) = materialized.by_key.get(&key) else {
            errors.push(cross_module_unspecialized_diagnostic(
                &call.caller_path,
                call.call_span,
                call.callee_name.clone(),
            ));
            continue;
        };
        rewrites_by_caller
            .entry(call.caller.clone())
            .or_default()
            .push(PlannedRustRewrite {
                caller_def: call.caller_def,
                call_span: call.call_span,
                form: call.form.clone(),
                instance_name: instance_name.clone(),
                has_residual_size_params: *has_residual_size_params,
                provider_library: Some(import.clone()),
            });
    }
}

struct MaterializedInstances {
    keys: Vec<AirInstanceKey>,
    by_key: HashMap<AirInstanceKey, (String, bool)>,
}

fn materialize_in_analysis(
    target_path: &Path,
    calls: &[DiscoveredNumericCall],
    analysis: &mut AnalyzedModule,
    device_mode: DeviceMode,
    keep_authored_constants: bool,
    locale_pack: Option<&radix_module::locale::LocalePack>,
    errors: &mut Vec<Diagnostic>,
) -> MaterializedInstances {
    let mut requests = Vec::with_capacity(calls.len());
    let mut keys = Vec::with_capacity(calls.len());
    for call in calls {
        let Some(bindings) = rehome_bindings_for_target(
            &call.target_params,
            call.resolved.as_ref(),
            &call.explicit_args,
            &call.caller_types,
            &call.caller_interner,
            &mut analysis.types,
            &mut analysis.interner,
            false,
        ) else {
            errors.push(cross_module_unspecialized_diagnostic(
                &call.caller_path,
                call.call_span,
                call.callee_name.clone(),
            ));
            continue;
        };
        keys.push(instance_key(
            call.target_def,
            &bindings,
            &analysis.types,
            SpecializationSelector::NumericAll,
        ));
        requests.push(AirSpecializationRequest {
            template: call.target_def,
            bindings,
        });
    }
    if !errors.is_empty() || requests.is_empty() {
        return MaterializedInstances {
            keys,
            by_key: HashMap::new(),
        };
    }

    let report = match radix_module::semantic::passes::numeric_specialize::materialize_checked(
        &mut analysis.hir,
        &mut analysis.radix_lanes,
        &mut analysis.types,
        &mut analysis.interner,
        &analysis.resolver,
        locale_pack,
        &analysis.local_constant_facts,
        &requests,
        SpecializationSelector::NumericAll,
        false,
    ) {
        Ok(report) => report,
        Err(found) => {
            let file = target_path.display().to_string();
            errors.extend(
                found
                    .iter()
                    .map(|error| Diagnostic::from_semantic_error(&file, "", error)),
            );
            return MaterializedInstances {
                keys,
                by_key: HashMap::new(),
            };
        }
    };
    report.transfer_tensor_edge_policies(
        &mut analysis.tensor_edge_policies,
        &analysis.hir,
        &mut analysis.types,
        &analysis.interner,
        &analysis.resolver,
        locale_pack,
    );
    report.transfer_control_destinations(&mut analysis.presentation.loops);
    run_numeric_concrete_gates(
        target_path,
        analysis,
        &report,
        device_mode,
        keep_authored_constants,
        errors,
    );
    if !errors.is_empty() {
        return MaterializedInstances {
            keys,
            by_key: HashMap::new(),
        };
    }

    let mut by_key = HashMap::new();
    for (key, def_id) in report.instance_defs {
        if let Some(func) = find_hir_function(&analysis.hir, def_id) {
            let name = analysis.interner.resolve(func.name).to_owned();
            let has_residual_size_params = !func.type_params.is_empty();
            by_key.insert(key, (name, has_residual_size_params));
        }
    }

    MaterializedInstances { keys, by_key }
}

fn apply_caller_rewrites(
    analysis: &mut AnalyzedModule,
    rewrites: &[PlannedRustRewrite],
    replaced_selective: &mut HashSet<DefId>,
) {
    let mut next_def_id = max_def_id_in_hir(&analysis.hir).saturating_add(1);
    let mut selective_item_defs: HashMap<(DefId, String), DefId> = HashMap::new();
    let mut selective_rewrites: HashMap<(Option<DefId>, u32, u32, DefId), (DefId, bool)> =
        HashMap::new();
    let mut namespace_method_rewrites: HashMap<(Option<DefId>, u32, u32, DefId), (Symbol, bool)> =
        HashMap::new();
    let mut namespace_field_rewrites: HashMap<(Option<DefId>, u32, u32, DefId), (Symbol, bool)> =
        HashMap::new();

    for rewrite in rewrites {
        match &rewrite.form {
            CallForm::NamespaceMethod { import_def } => {
                register_library_instance_export(
                    analysis,
                    *import_def,
                    &rewrite.instance_name,
                    rewrite.provider_library.as_ref(),
                );
                let sym = analysis.interner.intern(&rewrite.instance_name);
                namespace_method_rewrites.insert(
                    (
                        rewrite.caller_def,
                        rewrite.call_span.start,
                        rewrite.call_span.end,
                        *import_def,
                    ),
                    (sym, rewrite.has_residual_size_params),
                );
            }
            CallForm::NamespaceField { import_def } => {
                register_library_instance_export(
                    analysis,
                    *import_def,
                    &rewrite.instance_name,
                    rewrite.provider_library.as_ref(),
                );
                let sym = analysis.interner.intern(&rewrite.instance_name);
                namespace_field_rewrites.insert(
                    (
                        rewrite.caller_def,
                        rewrite.call_span.start,
                        rewrite.call_span.end,
                        *import_def,
                    ),
                    (sym, rewrite.has_residual_size_params),
                );
            }
            CallForm::SelectivePath { import_item_def } => {
                let key = (*import_item_def, rewrite.instance_name.clone());
                let new_def = if let Some(&existing) = selective_item_defs.get(&key) {
                    existing
                } else {
                    let allocated = ensure_selective_instance_import(
                        analysis,
                        *import_item_def,
                        &rewrite.instance_name,
                        &mut next_def_id,
                    );
                    if let Some(lib) = rewrite.provider_library.as_ref() {
                        let base = analysis.libraries.items.get(import_item_def).cloned();
                        let (is_failable, is_async) = base
                            .as_ref()
                            .map_or((false, false), |item| (item.is_failable, item.is_async));
                        let identity = base.map_or_else(
                            || LibraryIdentity {
                                provider: LibraryProvider::Package(lib.module.package.clone()),
                                module_path: lib.module.module_path.clone(),
                            },
                            |item| item.identity,
                        );
                        analysis.libraries.items.insert(
                            allocated,
                            LibraryItem {
                                def_id: allocated,
                                identity,
                                exported_name: rewrite.instance_name.clone(),
                                kind: LibraryItemKind::Function,
                                is_failable,
                                is_async,
                                rust_runtime_type: None,
                                elide_rust_decl: false,
                            },
                        );
                    }
                    selective_item_defs.insert(key, allocated);
                    allocated
                };
                replaced_selective.insert(*import_item_def);
                selective_rewrites.insert(
                    (
                        rewrite.caller_def,
                        rewrite.call_span.start,
                        rewrite.call_span.end,
                        *import_item_def,
                    ),
                    (new_def, rewrite.has_residual_size_params),
                );
            }
        }
    }

    struct RustCallRewriter<'a> {
        current_item: Option<DefId>,
        namespace_method_rewrites: &'a HashMap<(Option<DefId>, u32, u32, DefId), (Symbol, bool)>,
        namespace_field_rewrites: &'a HashMap<(Option<DefId>, u32, u32, DefId), (Symbol, bool)>,
        selective_rewrites: &'a HashMap<(Option<DefId>, u32, u32, DefId), (DefId, bool)>,
        types: &'a radix_types::TypeTable,
        interner: &'a Interner,
    }

    impl HirVisitorMut for RustCallRewriter<'_> {
        fn visit_item_mut(&mut self, item: &mut HirItem) {
            let saved = self.current_item;
            self.current_item = Some(item.def_id);
            walk_item_mut(self, item);
            self.current_item = saved;
        }

        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            match &mut expr.kind {
                HirExpressionKind::MethodCall(receiver, method, type_args, _, _) => {
                    if let HirExpressionKind::Path(import_def) = receiver.kind
                        && let Some(&(new_sym, has_residual)) =
                            self.namespace_method_rewrites.get(&(
                                self.current_item,
                                expr.span.start,
                                expr.span.end,
                                import_def,
                            ))
                    {
                        *method = new_sym;
                        filter_call_type_args_for_instance(
                            type_args,
                            has_residual,
                            self.types,
                            self.interner,
                        );
                    }
                }
                HirExpressionKind::Call(callee, type_args, _, _) => match &mut callee.kind {
                    HirExpressionKind::Field(receiver, member) => {
                        if let HirExpressionKind::Path(import_def) = receiver.kind
                            && let Some(&(new_sym, has_residual)) =
                                self.namespace_field_rewrites.get(&(
                                    self.current_item,
                                    expr.span.start,
                                    expr.span.end,
                                    import_def,
                                ))
                        {
                            *member = new_sym;
                            filter_call_type_args_for_instance(
                                type_args,
                                has_residual,
                                self.types,
                                self.interner,
                            );
                        }
                    }
                    HirExpressionKind::Path(callee_def) => {
                        if let Some(&(new_def, has_residual)) = self.selective_rewrites.get(&(
                            self.current_item,
                            expr.span.start,
                            expr.span.end,
                            *callee_def,
                        )) {
                            *callee_def = new_def;
                            filter_call_type_args_for_instance(
                                type_args,
                                has_residual,
                                self.types,
                                self.interner,
                            );
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
            walk_expr_mut(self, expr);
        }
    }

    let mut rewriter = RustCallRewriter {
        current_item: None,
        namespace_method_rewrites: &namespace_method_rewrites,
        namespace_field_rewrites: &namespace_field_rewrites,
        selective_rewrites: &selective_rewrites,
        types: &analysis.types,
        interner: &analysis.interner,
    };
    rewriter.visit_program_mut(&mut analysis.hir);
}

fn register_library_instance_export(
    analysis: &mut AnalyzedModule,
    import_def: DefId,
    instance_name: &str,
    provider_library: Option<&LibraryImportBinding>,
) {
    let Some(lib) = provider_library else {
        return;
    };
    analysis
        .libraries
        .exports
        .entry(import_def)
        .or_default()
        .insert(instance_name.to_owned());
    let item_def =
        synthetic_library_item_def_id(&lib.module, instance_name, &LibraryItemKind::Function);
    let identity = analysis.libraries.bindings.get(&import_def).map_or_else(
        || LibraryIdentity {
            provider: LibraryProvider::Package(lib.module.package.clone()),
            module_path: lib.module.module_path.clone(),
        },
        |binding| binding.identity.clone(),
    );
    analysis.libraries.items.insert(
        item_def,
        LibraryItem {
            def_id: item_def,
            identity,
            exported_name: instance_name.to_owned(),
            kind: LibraryItemKind::Function,
            is_failable: false,
            is_async: false,
            rust_runtime_type: None,
            elide_rust_decl: false,
        },
    );
}

fn ensure_selective_instance_import(
    analysis: &mut AnalyzedModule,
    original_item_def: DefId,
    instance_name: &str,
    next_def_id: &mut u32,
) -> DefId {
    let name_sym = analysis.interner.intern(instance_name);
    for item in &mut analysis.hir.items {
        let HirItemKind::Import(import) = &mut item.kind else {
            continue;
        };
        if !import.selective {
            continue;
        }
        let Some(orig_item) = import
            .items
            .iter()
            .find(|entry| entry.def_id == original_item_def)
            .cloned()
        else {
            continue;
        };
        let alias_sym = orig_item.alias.map(|alias| {
            let orig_name = analysis.interner.resolve(orig_item.name);
            let orig_alias = analysis.interner.resolve(alias);
            let suffix = instance_name.strip_prefix(orig_name).unwrap_or("");
            analysis.interner.intern(&format!("{orig_alias}{suffix}"))
        });
        if let Some(existing) = import
            .items
            .iter()
            .find(|entry| entry.name == name_sym && entry.alias == alias_sym)
        {
            return existing.def_id;
        }
        let def_id = DefId(*next_def_id);
        *next_def_id = next_def_id.saturating_add(1);
        import.items.push(HirImportItem {
            name: name_sym,
            alias: alias_sym,
            def_id,
        });
        return def_id;
    }
    original_item_def
}

fn max_def_id_in_hir(hir: &radix_module::hir::HirModule) -> u32 {
    struct Scan(u32);
    impl HirVisitor for Scan {
        fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
            self.0 = self.0.max(def_id.0);
        }
    }
    let mut scan = Scan(0);
    scan.visit_program(hir);
    for item in &hir.items {
        scan.0 = scan.0.max(item.def_id.0);
        if let HirItemKind::Import(import) = &item.kind {
            for import_item in &import.items {
                scan.0 = scan.0.max(import_item.def_id.0);
            }
        }
    }
    scan.0
}

fn prune_unused_selective_import_items(
    hir: &mut radix_module::hir::HirModule,
    replaced: &HashSet<DefId>,
) {
    struct PathUseCollector(HashSet<DefId>);
    impl HirVisitor for PathUseCollector {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Path(def_id) = expr.kind {
                self.0.insert(def_id);
            }
            walk_expr(self, expr);
        }
    }

    let mut used = PathUseCollector(HashSet::new());
    used.visit_program(hir);

    for item in &mut hir.items {
        let HirItemKind::Import(import) = &mut item.kind else {
            continue;
        };
        if !import.selective {
            continue;
        }
        import
            .items
            .retain(|entry| !replaced.contains(&entry.def_id) || used.0.contains(&entry.def_id));
    }
}
