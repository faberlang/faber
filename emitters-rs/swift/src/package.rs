use crate::document::{DocumentError, EmitError};
use crate::loaded_adapter::{
    EmitOptions, emit_configured, emit_provider_configured, is_inline_runtime_provider,
};
use crate::{RuntimeHelpers, SwiftNeeds, SwiftOutput};
use radix_hir_fhir::emitter_package::{EmitterPackage, load_units};
use radix_hir_fhir::loaded::{LoadedProvider, LoadedProviderEntry};
use radix_runtime_contract::display_tokens::DisplayTokens;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

pub fn emit_swift_package_dir(dir: &Path) -> Result<SwiftOutput, EmitError> {
    emit_swift_package_dir_with_options(dir, &EmitOptions::default())
}

pub fn emit_swift_package_dir_with_options(
    dir: &Path,
    options: &EmitOptions,
) -> Result<SwiftOutput, EmitError> {
    let root = std::fs::canonicalize(dir).map_err(|e| DocumentError::Codec(e.to_string()))?;
    let read = |rel: &str| -> Result<String, String> {
        let path = std::fs::canonicalize(root.join(rel)).map_err(|e| e.to_string())?;
        if !path.starts_with(&root) {
            return Err(format!("transport path `{rel}` escapes package"));
        }
        std::fs::read_to_string(path).map_err(|e| e.to_string())
    };
    let text = read("package.json").map_err(DocumentError::Codec)?;
    let package: EmitterPackage =
        serde_json::from_str(&text).map_err(|e| DocumentError::Codec(e.to_string()))?;
    let units = load_units(&package, read).map_err(DocumentError::Codec)?;
    emit_swift_package_units_with_options(&package, &units, options)
}

fn is_relative_specifier(path: &str) -> bool {
    path.starts_with("./") || path.starts_with("../")
}

fn strip_fab_suffix_from_last(segments: &mut [String]) {
    if let Some(last) = segments.last_mut()
        && let Some(stem) = last.strip_suffix(".fab")
    {
        *last = stem.to_owned();
    }
}

fn split_single_colon_provider(specifier: &str) -> Option<(&str, &str)> {
    let (provider, module) = specifier.split_once(':')?;
    if provider.is_empty() || module.is_empty() || module.contains(':') {
        return None;
    }
    let canonical_provider = if provider == "faber" {
        "norma"
    } else {
        provider
    };
    Some((canonical_provider, module))
}

/// Derive the canonical deduplication/namespace key for a carried provider import,
/// stripping any trailing `.fab` suffix on the leaf segment.
///
/// Mirrors `import_target_identity` for provider-form and bare package-form
/// imports while normalizing `./` and `../` relative paths against the parent's
/// canonical directory so equivalent spellings share one emitted Swift enum.
fn canonical_provider_key(parent: Option<&str>, specifier: &str) -> String {
    if let Some((provider, module)) = split_single_colon_provider(specifier) {
        let mut segments: Vec<String> = module
            .split('/')
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        strip_fab_suffix_from_last(&mut segments);
        return format!("{provider}:{}", segments.join("/"));
    }
    if is_relative_specifier(specifier)
        && let Some(parent_key) = parent
        && let Some((provider, rest)) = parent_key.split_once(':')
    {
        let mut segments: Vec<String> = rest
            .split('/')
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        // Drop the parent module leaf to resolve relative to its directory.
        segments.pop();
        for part in specifier.split('/').filter(|s| !s.is_empty()) {
            match part {
                "." => {}
                ".." => {
                    segments.pop();
                }
                seg => segments.push(seg.to_owned()),
            }
        }
        strip_fab_suffix_from_last(&mut segments);
        return format!("{provider}:{}", segments.join("/"));
    }
    if !specifier.starts_with('§')
        && let Some(parent_key) = parent
        && let Some((provider, _)) = parent_key.split_once(':')
    {
        let mut segments: Vec<String> = specifier
            .split('/')
            .filter(|s| !s.is_empty() && *s != ".")
            .map(str::to_owned)
            .collect();
        if !segments.is_empty() {
            strip_fab_suffix_from_last(&mut segments);
            return format!("{provider}:{}", segments.join("/"));
        }
    }
    specifier.to_owned()
}

/// Derive the analyzer's `InterfaceLibraryIdentityWire` path key for a carried
/// provider import, matching `import_target_identity`:
/// - `provider:module` replaces both provider and module path (`faber` -> `norma`).
/// - `./rel` extends the parent identity's module path.
/// - bare package-form paths replace the module path under the parent's provider.
fn identity_provider_key(parent_identity: Option<&str>, specifier: &str) -> Option<String> {
    if let Some((provider, module)) = split_single_colon_provider(specifier) {
        let segments: Vec<&str> = module.split('/').collect();
        return Some(format!("{provider}:{}", segments.join("/")));
    }
    if let Some(relative) = specifier.strip_prefix("./") {
        let parent = parent_identity?;
        let (provider, rest) = parent.split_once(':')?;
        let mut segments: Vec<&str> = rest.split('/').filter(|s| !s.is_empty()).collect();
        segments.extend(relative.split('/').filter(|s| !s.is_empty() && *s != "."));
        return Some(format!("{provider}:{}", segments.join("/")));
    }
    if !specifier.starts_with('§') {
        let parent = parent_identity?;
        let (provider, _) = parent.split_once(':')?;
        let segments: Vec<&str> = specifier
            .split('/')
            .filter(|s| !s.is_empty() && *s != ".")
            .collect();
        if !segments.is_empty() {
            return Some(format!("{provider}:{}", segments.join("/")));
        }
    }
    None
}

fn find_provider_entry<'a>(
    providers: &'a BTreeMap<String, LoadedProviderEntry>,
    path: &str,
) -> Option<&'a LoadedProviderEntry> {
    if let Some(entry) = providers.get(path) {
        return Some(entry);
    }
    let (prefix, rest) = path.split_once(':')?;
    let alt_sep = if rest.contains('/') {
        rest.replace('/', ":")
    } else {
        rest.replace(':', "/")
    };
    let mut keys = vec![format!("{prefix}:{alt_sep}")];
    let alt_prefix = match prefix {
        "norma" => Some("faber"),
        "faber" => Some("norma"),
        _ => None,
    };
    if let Some(other) = alt_prefix {
        keys.push(format!("{other}:{rest}"));
        keys.push(format!("{other}:{alt_sep}"));
    }
    keys.into_iter().find_map(|key| providers.get(&key))
}

fn sanitize_provider_namespace(canonical_key: &str) -> String {
    let mut raw = String::with_capacity(canonical_key.len());
    for ch in canonical_key.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            raw.push(ch);
        } else {
            raw.push('_');
        }
    }
    if raw.is_empty()
        || raw
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit() || c == '_')
    {
        return format!("Provider_{raw}");
    }
    let mut chars = raw.chars();
    chars
        .next()
        .map(|c| c.to_uppercase().chain(chars).collect())
        .unwrap_or_else(|| "Provider".into())
}

fn allocate_provider_namespace(
    canonical_key: &str,
    used: &mut HashSet<String>,
    entry_decl_names: &HashSet<String>,
) -> String {
    let base = sanitize_provider_namespace(canonical_key);
    let mut candidate = base.clone();
    let mut suffix = 2usize;
    while used.contains(&candidate) || entry_decl_names.contains(&candidate) {
        candidate = format!("{base}_{suffix}");
        suffix += 1;
    }
    used.insert(candidate.clone());
    candidate
}

fn import_satisfied_by_aliases(
    import: &radix_hir::HirImport,
    interner: &radix_lexer::Interner,
    aliases: &HashMap<String, String>,
) -> bool {
    let path = interner.resolve(import.path);
    if import.selective {
        aliases.contains_key(path)
    } else {
        !import.items.is_empty()
            && import.items.iter().all(|entry| {
                let binding = entry.alias.unwrap_or(entry.name);
                aliases.contains_key(interner.resolve(binding))
            })
    }
}

struct PlannedProvider<'a> {
    provider: &'a LoadedProvider,
    display_tokens: &'a DisplayTokens,
    namespace: String,
    aliases: HashMap<String, String>,
}

struct CarriedProviderPlan<'a> {
    namespace_by_canonical: HashMap<String, String>,
    namespace_by_identity: HashMap<String, String>,
    order: Vec<PlannedProvider<'a>>,
    visiting: HashSet<String>,
    used: &'a mut HashSet<String>,
    entry_decl_names: &'a HashSet<String>,
}

impl<'a> CarriedProviderPlan<'a> {
    fn new(used: &'a mut HashSet<String>, entry_decl_names: &'a HashSet<String>) -> Self {
        Self {
            namespace_by_canonical: HashMap::new(),
            namespace_by_identity: HashMap::new(),
            order: Vec::new(),
            visiting: HashSet::new(),
            used,
            entry_decl_names,
        }
    }

    fn record_identity_alias(&mut self, identity_key: &str, ns: &str) {
        self.namespace_by_identity
            .entry(identity_key.to_owned())
            .or_insert_with(|| ns.to_owned());
        if let Some(stem) = identity_key.strip_suffix(".fab") {
            self.namespace_by_identity
                .entry(stem.to_owned())
                .or_insert_with(|| ns.to_owned());
        }
    }

    fn record_nested_identities(
        &mut self,
        hir: &radix_hir::HirModule,
        providers: &'a BTreeMap<String, LoadedProviderEntry>,
        interner: &radix_lexer::Interner,
        parent_canonical: &str,
        parent_identity: &str,
        seen: &mut HashSet<String>,
    ) {
        for item in &hir.items {
            let radix_hir::HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            if import.target.is_some() {
                continue;
            }
            let path = interner.resolve(import.path);
            if is_inline_runtime_provider(path) {
                continue;
            }
            let Some(LoadedProviderEntry::Unit(provider)) = find_provider_entry(providers, path)
            else {
                continue;
            };
            let canonical = canonical_provider_key(Some(parent_canonical), path);
            let identity = identity_provider_key(Some(parent_identity), path)
                .unwrap_or_else(|| canonical.clone());
            if let Some(ns) = self.namespace_by_canonical.get(&canonical).cloned() {
                self.record_identity_alias(&identity, &ns);
            }
            if seen.insert(identity.clone()) {
                self.record_nested_identities(
                    &provider.artifact.hir,
                    &provider.nested,
                    &provider.interner,
                    &canonical,
                    &identity,
                    seen,
                );
            }
        }
    }

    fn collect_from_unit(
        &mut self,
        hir: &radix_hir::HirModule,
        providers: &'a BTreeMap<String, LoadedProviderEntry>,
        interner: &radix_lexer::Interner,
        display_tokens: &'a DisplayTokens,
        parent_canonical: Option<&str>,
        parent_identity: Option<&str>,
        local_aliases: &HashMap<String, String>,
    ) -> Result<(), EmitError> {
        let empty = HashMap::new();
        for item in &hir.items {
            let radix_hir::HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            if import.target.is_some() {
                continue;
            }
            let path = interner.resolve(import.path);
            if is_inline_runtime_provider(path)
                || import_satisfied_by_aliases(import, interner, local_aliases)
            {
                continue;
            }
            let Some(entry) = find_provider_entry(providers, path) else {
                continue;
            };
            let provider = match entry {
                LoadedProviderEntry::Unit(provider) => provider.as_ref(),
                LoadedProviderEntry::Failed { message } => {
                    return Err(DocumentError::Codec(format!(
                        "Swift carried provider `{path}` failed analysis: {message}"
                    ))
                    .into());
                }
            };
            let canonical = canonical_provider_key(parent_canonical, path);
            let identity =
                identity_provider_key(parent_identity, path).unwrap_or_else(|| canonical.clone());
            if let Some(existing_ns) = self.namespace_by_canonical.get(&canonical).cloned() {
                self.record_identity_alias(&identity, &existing_ns);
                let mut seen = HashSet::from([identity.clone()]);
                self.record_nested_identities(
                    &provider.artifact.hir,
                    &provider.nested,
                    &provider.interner,
                    &canonical,
                    &identity,
                    &mut seen,
                );
                continue;
            }
            if !self.visiting.insert(canonical.clone()) {
                continue;
            }
            self.collect_from_unit(
                &provider.artifact.hir,
                &provider.nested,
                &provider.interner,
                display_tokens,
                Some(&canonical),
                Some(&identity),
                &empty,
            )?;
            let ns = allocate_provider_namespace(&canonical, self.used, self.entry_decl_names);
            let aliases = self.build_aliases(
                &provider.artifact.hir,
                &provider.artifact.resolver,
                &provider.nested,
                &provider.interner,
                Some(&canonical),
                &empty,
            );
            self.namespace_by_canonical
                .insert(canonical.clone(), ns.clone());
            self.record_identity_alias(&identity, &ns);
            self.order.push(PlannedProvider {
                provider,
                display_tokens,
                namespace: ns,
                aliases,
            });
            self.visiting.remove(&canonical);
        }
        Ok(())
    }

    fn lookup_identity_namespace(
        &self,
        identity: &radix_hir_fhir::artifact::InterfaceLibraryIdentityWire,
    ) -> Option<&str> {
        let provider = if identity.provider == "faber" {
            "norma"
        } else {
            identity.provider.as_str()
        };
        let key = format!("{provider}:{}", identity.module_path.join("/"));
        self.namespace_by_identity
            .get(&key)
            .or_else(|| self.namespace_by_canonical.get(&key))
            .or_else(|| {
                key.strip_suffix(".fab").and_then(|stem| {
                    self.namespace_by_identity
                        .get(stem)
                        .or_else(|| self.namespace_by_canonical.get(stem))
                })
            })
            .map(String::as_str)
    }

    fn build_aliases(
        &self,
        hir: &radix_hir::HirModule,
        resolver: &radix_hir_fhir::artifact::ResolverSnapshot,
        providers: &BTreeMap<String, LoadedProviderEntry>,
        interner: &radix_lexer::Interner,
        parent_canonical: Option<&str>,
        base_aliases: &HashMap<String, String>,
    ) -> HashMap<String, String> {
        let mut aliases = base_aliases.clone();
        for item in &hir.items {
            let radix_hir::HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            if import.target.is_some() {
                continue;
            }
            let path = interner.resolve(import.path);
            if is_inline_runtime_provider(path)
                || import_satisfied_by_aliases(import, interner, base_aliases)
            {
                continue;
            }
            if find_provider_entry(providers, path).is_none() {
                continue;
            }
            let canonical = canonical_provider_key(parent_canonical, path);
            let Some(ns) = self.namespace_by_canonical.get(&canonical) else {
                continue;
            };
            if import.selective {
                aliases.entry(path.to_owned()).or_insert_with(|| ns.clone());
            } else {
                for entry in &import.items {
                    let binding = interner.resolve(entry.alias.unwrap_or(entry.name));
                    aliases
                        .entry(binding.to_owned())
                        .or_insert_with(|| ns.clone());
                }
            }
        }
        // Transitive carried types (e.g. a provider re-exposing a type from
        // its own relative or bare import) are absent from `hir.items` imports
        // but carry their source `identity` in `resolver.file_interfaces`.
        for (ns_sym, iface) in &resolver.file_interfaces {
            let name = interner.resolve(*ns_sym);
            if aliases.contains_key(name) {
                continue;
            }
            if let Some(identity) = &iface.identity
                && let Some(ns) = self.lookup_identity_namespace(identity)
            {
                aliases.insert(name.to_owned(), ns.to_owned());
            }
        }
        aliases
    }
}

pub fn emit_swift_package_units_with_options(
    package: &EmitterPackage,
    units: &[radix_hir_fhir::loaded::LoadedUnit],
    options: &EmitOptions,
) -> Result<SwiftOutput, EmitError> {
    let entry = package
        .entry
        .as_ref()
        .ok_or_else(|| DocumentError::Codec("Swift package requires an entry".into()))?;
    let indexes: HashMap<_, _> = package
        .modules
        .iter()
        .enumerate()
        .map(|(i, m)| (m.source.as_str(), i))
        .collect();
    let mut namespaces = HashMap::new();
    let mut used = HashSet::new();
    for m in &package.modules {
        if &m.source == entry {
            continue;
        }
        let base = if m.segments.is_empty() {
            Path::new(&m.source)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Module")
                .to_owned()
        } else {
            m.segments.join("_")
        };
        let mut chars = base.chars();
        let name: String = chars
            .next()
            .map(|c| c.to_uppercase().chain(chars).collect())
            .unwrap_or_else(|| "Module".into());
        if !used.insert(name.clone()) {
            return Err(
                DocumentError::Codec(format!("Swift package namespace collision: {name}")).into(),
            );
        }
        namespaces.insert(m.source.as_str(), name);
    }
    let entry_index = indexes[entry.as_str()];
    let mut entry_decl_names = HashSet::new();
    for item in &units[entry_index].artifact.hir.items {
        use radix_hir::HirItemKind;
        let name = match &item.kind {
            HirItemKind::Function(v) => Some(v.name),
            HirItemKind::Struct(v) => Some(v.name),
            HirItemKind::Enum(v) => Some(v.name),
            HirItemKind::Interface(v) => Some(v.name),
            HirItemKind::TypeAlias(v) => Some(v.name),
            HirItemKind::Constant(v) => Some(v.name),
            _ => None,
        };
        if let Some(n) = name {
            let resolved = units[entry_index].interner.resolve(n);
            if used.contains(resolved) {
                return Err(
                    DocumentError::Codec("Swift package entry namespace collision".into()).into(),
                );
            }
            entry_decl_names.insert(resolved.to_owned());
        }
    }
    fn visit(
        i: usize,
        package: &EmitterPackage,
        indexes: &HashMap<&str, usize>,
        visited: &mut HashSet<usize>,
        order: &mut Vec<usize>,
    ) {
        if !visited.insert(i) {
            return;
        }
        for edge in &package.modules[i].imports {
            visit(
                indexes[edge.source.as_str()],
                package,
                indexes,
                visited,
                order,
            );
        }
        order.push(i);
    }
    let mut order = Vec::new();
    let mut visited = HashSet::new();
    visit(entry_index, &package, &indexes, &mut visited, &mut order);
    for i in 0..units.len() {
        visit(i, &package, &indexes, &mut visited, &mut order);
    }
    order.retain(|i| *i != entry_index);
    order.push(entry_index);
    let local_aliases: Vec<HashMap<String, String>> = package
        .modules
        .iter()
        .map(|m| {
            m.imports
                .iter()
                .filter_map(|e| {
                    namespaces
                        .get(e.source.as_str())
                        .map(|n| (e.binding.clone(), n.clone()))
                })
                .collect()
        })
        .collect();

    let mut provider_plan = CarriedProviderPlan::new(&mut used, &entry_decl_names);
    for &i in &order {
        let unit = &units[i];
        provider_plan.collect_from_unit(
            &unit.artifact.hir,
            &unit.provider_units,
            &unit.interner,
            &unit.display_tokens,
            None,
            None,
            &local_aliases[i],
        )?;
    }

    let mut needs = SwiftNeeds::default();
    let mut helpers = RuntimeHelpers::default();
    let mut served_routes = Vec::new();
    let mut external_routes = Vec::new();
    let mut failable_exports = Vec::new();
    let mut pieces = Vec::new();
    for planned in &provider_plan.order {
        let output = emit_provider_configured(
            planned.provider,
            planned.display_tokens,
            &planned.namespace,
            &planned.aliases,
            Some((&needs, helpers)),
            options.library,
            &failable_exports,
        )?;
        needs = output.needs;
        helpers = output.runtime_helpers;
        served_routes.extend(output.served_routes);
        external_routes.extend(output.external_routes);
        failable_exports.extend(output.failable_exports);
        pieces.push(output.code);
    }
    for i in order {
        let m = &package.modules[i];
        let aliases = provider_plan.build_aliases(
            &units[i].artifact.hir,
            &units[i].artifact.resolver,
            &units[i].provider_units,
            &units[i].interner,
            None,
            &local_aliases[i],
        );
        let is_entry = i == entry_index;
        let passed_routes = if is_entry {
            (served_routes.clone(), external_routes.clone())
        } else {
            (Vec::new(), Vec::new())
        };
        let output = emit_configured(
            &units[i],
            namespaces.get(m.source.as_str()).map(String::as_str),
            &aliases,
            Some((&needs, helpers)),
            options.library,
            passed_routes,
            &failable_exports,
        )?;
        needs = output.needs;
        helpers = output.runtime_helpers;
        served_routes.extend(output.served_routes);
        external_routes.extend(output.external_routes);
        failable_exports.extend(output.failable_exports);
        pieces.push(output.code);
    }
    Ok(SwiftOutput {
        code: pieces.join("\n"),
        needs,
        runtime_helpers: helpers,
        served_routes,
        external_routes,
        failable_exports,
    })
}

#[cfg(test)]
#[path = "package_test.rs"]
mod package_test;
