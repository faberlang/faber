//! Single-unit and multi-module `EmitterPackage` v1 emission and virtual ESM
//! planning for `faber-emit-ts`.

use crate::TsCodegen;
use crate::package_merge::merge_package_modules;
use crate::protocol::Refusal;
use radix_codegen_shared::Codegen;
use radix_hir::HirItemKind;
use radix_hir_fhir::artifact::{FileExportSnapshot, GpuBuiltinWire};
use radix_hir_fhir::emitter_package::{EmitterPackage, load_units};
use radix_hir_fhir::loaded::{LoadedProvider, LoadedProviderEntry, LoadedUnit};
use radix_target::Target;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Component, Path, PathBuf};

/// A planned set of virtual `faber:///pkg/...` TypeScript modules ready for
/// [`crate::node_artifact::build_modules`].
#[derive(Debug, Clone)]
pub struct PlannedTsBuild {
    /// Virtual URL of the executable entry module (e.g. `faber:///pkg/main.ts`).
    pub entry_url: String,
    /// Map of `faber:///pkg/<relative>.ts` -> emitted TypeScript source.
    pub modules: BTreeMap<String, String>,
}

/// Emit a single decoded HIR unit as standalone TypeScript source.
///
/// # Errors
///
/// Returns a structured [`Refusal`] when admission or TypeScript generation fails.
pub fn emit_single_unit(unit: &LoadedUnit) -> Result<String, Refusal> {
    if let Some(msg) = first_provider_failure(&unit.provider_units) {
        return Err(Refusal::new(
            "hir_codec",
            "ts_provider_load_failed",
            "provider",
            msg,
        ));
    }
    if has_external_carried_providers(&unit.provider_units) {
        return Err(Refusal::new(
            "not_yet",
            "ts_provider_not_in_single_stream",
            "provider",
            "single-stream TypeScript emit does not bundle external carried providers; use `build` or package mode",
        ));
    }
    emit_unit_source(unit, None, false)
}

/// Plan a single decoded HIR unit (and any carried providers) for Node artifact building.
///
/// # Errors
///
/// Returns a structured [`Refusal`] when admission, provider loading, or emission fails.
pub fn plan_single_unit(unit: &LoadedUnit) -> Result<PlannedTsBuild, Refusal> {
    if let Some(msg) = first_provider_failure(&unit.provider_units) {
        return Err(Refusal::new(
            "hir_codec",
            "ts_provider_load_failed",
            "provider",
            msg,
        ));
    }
    let carry = has_external_carried_providers(&unit.provider_units);
    let mut modules = BTreeMap::new();
    if carry {
        collect_provider_modules(&unit.provider_units, &mut modules)?;
    }
    let entry_code = emit_unit_source(unit, None, carry)?;
    let entry_url = "faber:///pkg/entry.ts".to_owned();
    modules.insert(entry_url.clone(), entry_code);
    Ok(PlannedTsBuild { entry_url, modules })
}

/// Load and validate an `EmitterPackage` v1 transport directory with confinement checks.
fn load_confined_package(dir: &Path) -> Result<(EmitterPackage, Vec<LoadedUnit>), Refusal> {
    let root = dir
        .canonicalize()
        .map_err(|e| Refusal::io(format!("cannot open package directory: {e}")))?;
    let manifest_path = root
        .join("package.json")
        .canonicalize()
        .map_err(|e| Refusal::io(format!("cannot open package.json: {e}")))?;
    if !manifest_path.starts_with(&root) {
        return Err(Refusal::new(
            "section",
            "ts_package_manifest_escape",
            "package",
            "package manifest escapes transport directory",
        ));
    }
    let bytes = std::fs::read(&manifest_path)
        .map_err(|e| Refusal::io(format!("cannot read package.json: {e}")))?;
    let package: EmitterPackage = serde_json::from_slice(&bytes).map_err(|e| {
        Refusal::new(
            "section",
            "ts_package_manifest_invalid",
            "package",
            e.to_string(),
        )
    })?;
    package
        .validate()
        .map_err(|e| Refusal::new("section", "ts_package_manifest_invalid", "package", e))?;
    if package.device.is_some() {
        return Err(Refusal::new(
            "not_yet",
            "ts_package_device_unsupported",
            "package",
            "device inputs are not supported by faber-emit-ts",
        ));
    }
    let units = load_units(&package, |name| {
        let path = root
            .join(name)
            .canonicalize()
            .map_err(|e| format!("cannot open `{name}`: {e}"))?;
        if !path.starts_with(&root) {
            return Err("package document escapes transport directory".into());
        }
        let raw = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let section = crate::document::select_hir_section(&raw).map_err(|e| format!("{e:?}"))?;
        Ok(format!("+++ sexp hir\n{section}\n"))
    })
    .map_err(|e| Refusal::new("hir_codec", "ts_hir_decode_failed", "package", e))?;
    Ok((package, units))
}

/// Emit a multi-module `EmitterPackage` v1 transport directory as a single folded
/// TypeScript stream (`faber-emit-ts emit <package-dir>`).
///
/// # Errors
///
/// Returns a structured [`Refusal`] when loading, admission, emission, or
/// top-level declaration merging fails.
pub fn emit_package_source(dir: &Path) -> Result<String, Refusal> {
    let (package, units) = load_confined_package(dir)?;
    emit_package_source_units(&package, &units)
}

/// Emit an already-decoded `EmitterPackage` and its `LoadedUnit`s as a folded TypeScript stream.
///
/// # Errors
///
/// Returns a structured [`Refusal`] when admission, emission, or declaration merging fails.
pub fn emit_package_source_units(
    package: &EmitterPackage,
    units: &[LoadedUnit],
) -> Result<String, Refusal> {
    if package.modules.len() == 1
        && package.entry.as_deref() == Some(package.modules[0].source.as_str())
        && package.modules[0].imports.is_empty()
    {
        return emit_single_unit(&units[0]);
    }
    let Some(entry_source) = package.entry.as_deref() else {
        return Err(Refusal::new(
            "section",
            "ts_package_entry_missing",
            "package",
            "package has no entry unit for TypeScript emission",
        ));
    };
    let entry_idx = package
        .modules
        .iter()
        .position(|m| m.source == entry_source)
        .ok_or_else(|| {
            Refusal::new(
                "section",
                "ts_package_entry_missing",
                "package",
                format!("entry `{entry_source}` not found in package modules"),
            )
        })?;

    for unit in units {
        if let Some(msg) = first_provider_failure(&unit.provider_units) {
            return Err(Refusal::new(
                "hir_codec",
                "ts_provider_load_failed",
                "provider",
                msg,
            ));
        }
    }

    let order = dependency_postorder(package, entry_idx);
    let entry_code = emit_unit_source(&units[entry_idx], None, false)?;
    let mut siblings = Vec::new();
    for idx in order {
        if idx == entry_idx {
            continue;
        }
        let module = &package.modules[idx];
        let unit = &units[idx];
        let raw = emit_unit_source(unit, None, false)?;
        let stem = Path::new(&module.source)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("module");
        let label = format!("{stem}.ts");
        siblings.push((label, raw));
    }

    let internal_specifiers = collect_internal_specifiers(package, units);
    merge_package_modules(&entry_code, &siblings, &internal_specifiers).map_err(|err| {
        Refusal::new(
            "target_refusal",
            "package_ts_merge_collision",
            "package",
            err.to_string(),
        )
    })
}

/// Plan a multi-module `EmitterPackage` v1 transport directory into virtual ESM
/// modules ready for [`crate::node_artifact::build_modules`].
///
/// Each local unit retains its relative directory layout beneath `faber:///pkg/`
/// so sibling `./` and `../` `.js` imports resolve natively without text rewriting.
///
/// # Errors
///
/// Returns a structured [`Refusal`] when loading, path confinement, admission,
/// or emission fails.
pub fn plan_package_modules(dir: &Path) -> Result<PlannedTsBuild, Refusal> {
    let (package, units) = load_confined_package(dir)?;
    plan_package_modules_units(&package, &units)
}

/// Plan an already-decoded `EmitterPackage` and its `LoadedUnit`s into virtual ESM modules.
///
/// # Errors
///
/// Returns a structured [`Refusal`] when admission or emission fails.
pub fn plan_package_modules_units(
    package: &EmitterPackage,
    units: &[LoadedUnit],
) -> Result<PlannedTsBuild, Refusal> {
    let Some(entry_source) = package.entry.as_deref() else {
        return Err(Refusal::new(
            "section",
            "ts_package_entry_missing",
            "package",
            "package has no entry unit for TypeScript build",
        ));
    };
    let entry_idx = package
        .modules
        .iter()
        .position(|m| m.source == entry_source)
        .ok_or_else(|| {
            Refusal::new(
                "section",
                "ts_package_entry_missing",
                "package",
                format!("entry `{entry_source}` not found in package modules"),
            )
        })?;

    for unit in units {
        if let Some(msg) = first_provider_failure(&unit.provider_units) {
            return Err(Refusal::new(
                "hir_codec",
                "ts_provider_load_failed",
                "provider",
                msg,
            ));
        }
    }

    let carry = units
        .iter()
        .any(|unit| has_external_carried_providers(&unit.provider_units));
    let mut modules = BTreeMap::new();
    if carry {
        for unit in units {
            collect_provider_modules(&unit.provider_units, &mut modules)?;
        }
    }

    let common_root = common_source_root(package);
    let mut entry_url = None;
    let order = dependency_postorder(package, entry_idx);

    for idx in order {
        let module = &package.modules[idx];
        let unit = &units[idx];
        let is_entry = idx == entry_idx;
        let rel_ts = relative_ts_path(&module.source, &common_root)?;
        let url = format!("faber:///pkg/{rel_ts}");
        let code = if is_entry {
            emit_unit_source(unit, None, carry)?
        } else {
            let namespace = module
                .segments
                .last()
                .map(String::as_str)
                .or_else(|| {
                    Path::new(&module.source)
                        .file_stem()
                        .and_then(|s| s.to_str())
                })
                .unwrap_or("module");
            emit_unit_source(unit, Some(namespace), carry)?
        };
        if modules.insert(url.clone(), code).is_some() {
            return Err(Refusal::new(
                "section",
                "ts_package_path_collision",
                "package",
                format!("duplicate virtual module path `{url}`"),
            ));
        }
        if is_entry {
            entry_url = Some(url);
        }
    }

    let entry_url = entry_url.ok_or_else(|| {
        Refusal::new(
            "section",
            "ts_package_entry_missing",
            "package",
            "entry module was not emitted",
        )
    })?;

    Ok(PlannedTsBuild { entry_url, modules })
}

fn dependency_postorder(package: &EmitterPackage, entry_idx: usize) -> Vec<usize> {
    let by_source: HashMap<&str, usize> = package
        .modules
        .iter()
        .enumerate()
        .map(|(idx, m)| (m.source.as_str(), idx))
        .collect();
    let mut visited = vec![false; package.modules.len()];
    let mut order = Vec::with_capacity(package.modules.len());

    fn visit(
        idx: usize,
        package: &EmitterPackage,
        by_source: &HashMap<&str, usize>,
        visited: &mut [bool],
        order: &mut Vec<usize>,
    ) {
        if visited[idx] {
            return;
        }
        visited[idx] = true;
        for dep in &package.modules[idx].imports {
            if let Some(&dep_idx) = by_source.get(dep.source.as_str()) {
                visit(dep_idx, package, by_source, visited, order);
            }
        }
        order.push(idx);
    }

    visit(entry_idx, package, &by_source, &mut visited, &mut order);
    for idx in 0..package.modules.len() {
        visit(idx, package, &by_source, &mut visited, &mut order);
    }
    order
}

fn collect_internal_specifiers(package: &EmitterPackage, units: &[LoadedUnit]) -> BTreeSet<String> {
    let mut specs = BTreeSet::new();
    for unit in units {
        for item in &unit.artifact.hir.items {
            if let HirItemKind::Import(import) = &item.kind {
                let raw = unit.interner.resolve(import.path);
                if raw.starts_with("./") || raw.starts_with("../") {
                    specs.insert(raw.to_owned());
                    let trimmed = raw.strip_suffix(".fab").unwrap_or(raw);
                    specs.insert(trimmed.to_owned());
                    if !trimmed.ends_with(".js") {
                        specs.insert(format!("{trimmed}.js"));
                    }
                }
            }
        }
    }
    for module in &package.modules {
        for dep in &module.imports {
            if let Some(stem) = Path::new(&dep.source).file_stem().and_then(|s| s.to_str()) {
                specs.insert(format!("./{stem}"));
                specs.insert(format!("./{stem}.js"));
            }
        }
    }
    specs
}

fn common_source_root(package: &EmitterPackage) -> PathBuf {
    let mut root: Option<PathBuf> = None;
    for module in &package.modules {
        let dir = Path::new(&module.source)
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default();
        root = Some(match root {
            None => dir,
            Some(current) => current
                .components()
                .zip(dir.components())
                .take_while(|(a, b)| a == b)
                .map(|(a, _)| a)
                .collect(),
        });
    }
    root.unwrap_or_default()
}

fn relative_ts_path(source: &str, common_root: &Path) -> Result<String, Refusal> {
    let src = Path::new(source);
    let stripped = src.strip_prefix(common_root).unwrap_or(src);
    let mut parts = Vec::new();
    for comp in stripped.components() {
        match comp {
            Component::Normal(seg) => {
                let text = seg.to_str().ok_or_else(|| {
                    Refusal::new(
                        "section",
                        "ts_package_invalid_path",
                        "package",
                        format!("non-UTF-8 module path `{source}`"),
                    )
                })?;
                parts.push(text.to_owned());
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(Refusal::new(
                    "section",
                    "ts_package_invalid_path",
                    "package",
                    format!("unsafe relative module path `{source}`"),
                ));
            }
        }
    }
    if parts.is_empty() {
        return Err(Refusal::new(
            "section",
            "ts_package_invalid_path",
            "package",
            format!("empty module path `{source}`"),
        ));
    }
    let last = parts.last_mut().expect("non-empty parts");
    let stem = Path::new(last.as_str())
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(last.as_str());
    *last = format!("{stem}.ts");
    Ok(parts.join("/"))
}

fn first_provider_failure(providers: &BTreeMap<String, LoadedProviderEntry>) -> Option<String> {
    for entry in providers.values() {
        match entry {
            LoadedProviderEntry::Failed { message } => return Some(message.clone()),
            LoadedProviderEntry::Unit(unit) => {
                if let Some(msg) = first_provider_failure(&unit.nested) {
                    return Some(msg);
                }
            }
        }
    }
    None
}

pub(crate) fn is_inline_runtime_provider(name: &str) -> bool {
    matches!(
        name,
        "norma:console"
            | "faber:console"
            | "norma:fault"
            | "faber:fault"
            | "norma:time"
            | "faber:time"
            | "norma:json"
            | "faber:json"
    )
}

fn is_local_provider_specifier(name: &str) -> bool {
    name.starts_with("./") || name.starts_with("../")
}

fn has_external_carried_providers(providers: &BTreeMap<String, LoadedProviderEntry>) -> bool {
    providers
        .keys()
        .any(|name| !is_inline_runtime_provider(name) && !is_local_provider_specifier(name))
}

fn collect_provider_modules(
    providers: &BTreeMap<String, LoadedProviderEntry>,
    out: &mut BTreeMap<String, String>,
) -> Result<(), Refusal> {
    for (specifier, entry) in providers {
        if is_inline_runtime_provider(specifier) || is_local_provider_specifier(specifier) {
            continue;
        }
        let LoadedProviderEntry::Unit(provider) = entry else {
            continue;
        };
        collect_provider_modules(&provider.nested, out)?;
        let Some(dash_name) = provider_dash_name(specifier) else {
            continue;
        };
        let url = format!("faber:///pkg/{dash_name}.ts");
        if out.contains_key(&url) {
            continue;
        }
        let code = emit_provider_unit(specifier, provider)?;
        out.insert(url, code);
    }
    Ok(())
}

fn provider_dash_name(specifier: &str) -> Option<String> {
    let (pkg, rest) = specifier.split_once(':')?;
    if pkg.is_empty() || rest.is_empty() {
        return None;
    }
    let segments: Vec<&str> = rest.split('/').filter(|s| !s.is_empty()).collect();
    if segments.is_empty() {
        return None;
    }
    Some(format!("{pkg}-{}", segments.join("-")))
}

fn emit_provider_unit(specifier: &str, provider: &LoadedProvider) -> Result<String, Refusal> {
    let original = &provider.artifact.hir;
    run_ts_admission(original, &provider.types, &provider.interner)?;
    let hir = original.without_unavailable_declarations(&provider.interner);
    let mut interner = provider.interner.clone();
    let ns_name = specifier.rsplit([':', '/']).next().unwrap_or("module");
    let ns_sym = interner.intern(ns_name);
    let mut generator = TsCodegen::new_module(&hir, &provider.types, &interner, ns_sym);
    generator.set_provider_imports_carried(true);
    generator.set_ordo_order_rows(&provider.tensor_edge_policies.ordo_order.comparisons);
    register_imported_names_from_resolver(
        &mut generator,
        &provider.artifact.hir,
        &provider.artifact.resolver,
        None,
    );
    generator
        .generate(&hir, &provider.types, &interner)
        .map(|out| out.code)
        .map_err(codegen_failure)
}

fn emit_unit_source(
    unit: &LoadedUnit,
    library_namespace: Option<&str>,
    carry_providers: bool,
) -> Result<String, Refusal> {
    let original = &unit.artifact.hir;
    run_ts_admission(original, &unit.types, &unit.interner)?;
    let hir = original.without_unavailable_declarations(&unit.interner);
    let builtins: Vec<_> = unit
        .artifact
        .gpu_builtins
        .iter()
        .map(|(id, b)| (*id, builtin_spelling(b)))
        .collect();

    if let Some(ns_name) = library_namespace {
        let mut interner = unit.interner.clone();
        let ns_sym = interner.intern(ns_name);
        let mut generator = TsCodegen::new_module(&hir, &unit.types, &interner, ns_sym);
        generator.set_display_tokens(unit.display_tokens.clone());
        generator.set_failable_facts(&unit.failable_facts);
        generator.set_library_registry(&unit.artifact.libraries);
        generator.set_gpu_builtins(&builtins);
        generator.set_ordo_order_rows(&unit.tensor_edge_policies.ordo_order.comparisons);
        generator.set_provider_imports_carried(carry_providers);
        register_imported_names_from_resolver(
            &mut generator,
            &unit.artifact.hir,
            &unit.artifact.resolver,
            Some(&unit.artifact.libraries),
        );
        return generator
            .generate(&hir, &unit.types, &interner)
            .map(|out| out.code)
            .map_err(codegen_failure);
    }

    let mut generator = TsCodegen::new(&hir, &unit.types, &unit.interner);
    generator.set_display_tokens(unit.display_tokens.clone());
    generator.set_failable_facts(&unit.failable_facts);
    generator.set_library_registry(&unit.artifact.libraries);
    generator.set_gpu_builtins(&builtins);
    generator.set_ordo_order_rows(&unit.tensor_edge_policies.ordo_order.comparisons);
    generator.set_provider_imports_carried(carry_providers);
    register_imported_names_from_resolver(
        &mut generator,
        &unit.artifact.hir,
        &unit.artifact.resolver,
        Some(&unit.artifact.libraries),
    );
    let out = if let Some(cli) = &unit.cli_program {
        generator.generate_cli(&hir, &unit.types, &unit.interner, cli)
    } else {
        generator.generate(&hir, &unit.types, &unit.interner)
    };
    out.map(|x| x.code).map_err(codegen_failure)
}

fn run_ts_admission(
    original: &radix_hir::HirModule,
    types: &radix_types::TypeTable,
    interner: &radix_lexer::Interner,
) -> Result<(), Refusal> {
    let target = Target::HirTypeScript;
    radix_codegen_shared::reject_hir_errors(original).map_err(codegen_failure)?;
    radix_codegen_shared::reject_unlowered_value_types(types, target).map_err(codegen_failure)?;
    radix_codegen_shared::reject_carried_reduce(original, target).map_err(codegen_failure)?;
    radix_codegen_shared::reject_reduction_binder_conversion(original, target)
        .map_err(codegen_failure)?;
    radix_codegen_shared::reject_unbounded_range_loop(original, target).map_err(codegen_failure)?;
    let mut routes = Vec::new();
    radix_codegen_shared::collect_ad_routes(original, interner, &mut routes);
    radix_codegen_shared::reject_unsupported_leaf(&routes, target).map_err(codegen_failure)?;
    Ok(())
}

fn codegen_failure(e: radix_codegen_shared::CodegenError) -> Refusal {
    let issue = e
        .args
        .iter()
        .find(|arg| arg.name == "issue")
        .map_or_else(|| "ts_emit_refused".to_owned(), |arg| arg.value.clone());
    Refusal::new("target_refusal", issue, "hir", e.message)
}

fn builtin_spelling(b: &GpuBuiltinWire) -> &'static str {
    use GpuBuiltinWire::*;
    match b {
        GlobalInvocationX => "global_invocation_x",
        GlobalInvocationY => "global_invocation_y",
        GlobalInvocationZ => "global_invocation_z",
        GlobalInvocationId => "global_invocation_id",
        WorkgroupIdX => "workgroup_id_x",
        WorkgroupIdY => "workgroup_id_y",
        WorkgroupIdZ => "workgroup_id_z",
        WorkgroupId => "workgroup_id",
        LocalInvocationIdX => "local_invocation_id_x",
        LocalInvocationIdY => "local_invocation_id_y",
        LocalInvocationIdZ => "local_invocation_id_z",
        LocalInvocationId => "local_invocation_id",
        WorkgroupSizeX => "workgroup_size_x",
        WorkgroupSizeY => "workgroup_size_y",
        WorkgroupSizeZ => "workgroup_size_z",
    }
}

/// Reconstruct imported nominal names from the consumer-local interface snapshot.
fn register_imported_names_from_resolver(
    generator: &mut TsCodegen<'_>,
    hir: &radix_hir::HirModule,
    resolver: &radix_hir_fhir::artifact::ResolverSnapshot,
    libraries: Option<&radix_hir::LibraryRegistry>,
) {
    let mut bindings = HashSet::new();
    let mut selective_items = Vec::new();
    for item in &hir.items {
        if let HirItemKind::Import(import) = &item.kind {
            if import.selective {
                let path = generator.resolve_symbol(import.path);
                let stem = Path::new(path)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .or_else(|| path.rsplit([':', '/']).next())
                    .map(str::to_owned);
                for import_item in &import.items {
                    selective_items.push((
                        stem.clone(),
                        import_item.def_id,
                        import_item.name,
                        import_item.alias.unwrap_or(import_item.name),
                    ));
                }
            } else {
                for import_item in &import.items {
                    bindings.insert(import_item.alias.unwrap_or(import_item.name));
                }
            }
        }
    }
    for (namespace, interface) in &resolver.file_interfaces {
        let ns_name = generator.resolve_symbol(*namespace).to_owned();
        let has_namespace_binding = bindings.contains(namespace);
        for (member, export) in &interface.exports {
            if let FileExportSnapshot::Type { def_id, .. } = export
                && !interface.const_members.contains(member)
            {
                for (stem, import_def, import_name, _) in &selective_items {
                    let matches_def = def_id.is_some_and(|def| def == *import_def);
                    let matches_name =
                        stem.as_deref() == Some(ns_name.as_str()) && import_name == member;
                    if matches_def || matches_name {
                        generator.register_type_only_import(*import_def);
                    }
                }
            }
            let def = match export {
                FileExportSnapshot::Type {
                    def_id: Some(def), ..
                }
                | FileExportSnapshot::Struct { def_id: def, .. }
                | FileExportSnapshot::Enum { def_id: def, .. } => *def,
                _ => continue,
            };
            let canonical = interface
                .canonical_exports
                .iter()
                .find_map(|(canonical, visible)| (visible == member).then_some(*canonical))
                .unwrap_or(*member);
            if has_namespace_binding {
                generator.register_external_def(def, canonical, *namespace);
            }
            if !libraries.is_some_and(|lib| lib.items.contains_key(&def)) {
                generator.register_named_def(def, canonical);
            }
            if let FileExportSnapshot::Enum {
                variants,
                shared_fields,
                ..
            } = export
            {
                for (stem, import_def, import_name, local_binding) in &selective_items {
                    let matches_def = def == *import_def;
                    let matches_name =
                        stem.as_deref() == Some(ns_name.as_str()) && import_name == member;
                    if matches_def || matches_name {
                        generator.register_selective_enum_binding(def, *local_binding);
                    }
                }
                let enum_module = (!has_namespace_binding).then_some(ns_name.as_str());
                for variant in variants {
                    let fields = shared_fields
                        .iter()
                        .chain(&variant.fields)
                        .map(|field| field.name)
                        .collect();
                    generator.register_external_variant(
                        def,
                        enum_module,
                        variant.def_id,
                        variant.name,
                        fields,
                        has_namespace_binding.then_some(*namespace),
                    );
                }
            }
            if let FileExportSnapshot::Struct {
                fields, methods, ..
            } = export
            {
                for method in methods {
                    if fields
                        .iter()
                        .any(|field| field.name == method.name || field.name == method.surface_name)
                    {
                        generator.register_colliding_method(def, method.name);
                        generator.register_colliding_method(def, method.surface_name);
                    }
                }
            }
        }
    }
}
