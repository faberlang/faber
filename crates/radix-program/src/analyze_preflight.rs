//! External-emitter preflight checks (view refusals, function-space refusals, and cross-module `inf` scans).

use std::path::Path;

use radix_module::diagnostics::{Diagnostic, DiagnosticConvert};
use radix_module::driver::AnalyzedModule;
use radix_module::hir::HirModule;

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
