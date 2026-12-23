//! Single-unit and multi-module `EmitterPackage` v1 emission and `package_files_v1`
//! planning for `faber-emit-python`.

use crate::protocol::Refusal;
use crate::{
    ConsoleOperation, FailableFacts, PythonCodegen, SHARED_ERROR_FILE, SHARED_ERROR_MODULE,
    python_module_spelling, sanitize_python_identifier, shared_error_source,
};
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::{Codegen, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirId, HirImport, HirImportItem, HirItem, HirItemKind,
    HirModule,
};
use radix_hir_fhir::artifact::{
    FileExportSnapshot, FileInterfaceSnapshot, InterfaceLibraryIdentityWire, ResolverSnapshot,
};
use radix_hir_fhir::emitter_package::{EmitterPackage, load_units};
use radix_hir_fhir::loaded::{LoadedProvider, LoadedProviderEntry, LoadedUnit};
use radix_lexer::{Interner, Symbol};
use radix_syntax::Visibility;
use radix_target::Target;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

/// Entry filename emitted for Python packages.
pub const PYTHON_ENTRY_FILE: &str = "main.py";

/// Synthetic module-binding key emitted by Radix for deprecated implicit console I/O.
const DEPRECATED_IO_CONSOLE_BINDING: &str = "norma:console#deprecated-io";

/// One emitted file in a `package_files_v1` response bundle.
#[derive(Debug, Clone, Serialize)]
pub struct PackageFileArtifact {
    pub path: String,
    pub text: String,
}

/// Multi-file `package_files_v1` response serialized by `faber-emit-python build-files`.
#[derive(Debug, Clone, Serialize)]
pub struct PackageFilesBundle {
    pub entry: String,
    pub files: Vec<PackageFileArtifact>,
}

/// Derive a package module's relative Python artifact path from its analyzed identity.
#[must_use]
pub fn package_module_file(segments: &[String], source_file: &Path) -> String {
    if segments.is_empty() {
        return "__init__.py".to_owned();
    }
    let spelling = python_module_spelling(segments).replace('.', "/");
    let directory_module = matches!(
        source_file.file_name().and_then(|name| name.to_str()),
        Some("mod.fab" | "main.fab")
    );
    if directory_module {
        format!("{spelling}/__init__.py")
    } else {
        format!("{spelling}.py")
    }
}

/// Emit a single decoded HIR unit as standalone Python source.
///
/// # Errors
///
/// Returns a structured [`Refusal`] when admission or Python generation fails.
pub fn emit_single_unit(unit: &LoadedUnit) -> Result<String, Refusal> {
    if let Some(msg) = first_provider_failure(&unit.provider_units) {
        return Err(Refusal::new(
            "hir_codec",
            "python_provider_load_failed",
            "provider",
            msg,
        ));
    }
    let (code, _) = emit_unit_source(unit, None, BTreeMap::new())?;
    Ok(code)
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
            "python_package_manifest_escape",
            "package",
            "package manifest escapes transport directory",
        ));
    }
    let bytes = std::fs::read(&manifest_path)
        .map_err(|e| Refusal::io(format!("cannot read package.json: {e}")))?;
    let package: EmitterPackage = serde_json::from_slice(&bytes).map_err(|e| {
        Refusal::new(
            "section",
            "python_package_manifest_invalid",
            "package",
            e.to_string(),
        )
    })?;
    package
        .validate()
        .map_err(|e| Refusal::new("section", "python_package_manifest_invalid", "package", e))?;
    if package.device.is_some() {
        return Err(Refusal::not_yet(
            "device inputs are not supported by faber-emit-python",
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
    .map_err(|e| Refusal::new("hir_codec", "python_hir_decode_failed", "package", e))?;
    Ok((package, units))
}

/// Emit a single-stream Python script from a package transport directory.
///
/// Single-module packages emit their entry unit directly. Multi-module Python packages
/// require `build-files` so sibling `.py` modules can be imported cleanly without
/// concatenating namespaces into one stream.
///
/// # Errors
///
/// Returns a structured [`Refusal`] when loading fails or when multiple modules are present.
pub fn emit_package_single_stream(dir: &Path) -> Result<String, Refusal> {
    let (package, units) = load_confined_package(dir)?;
    emit_package_single_stream_units(&package, &units)
}

/// Emit an already-decoded `EmitterPackage` and its `LoadedUnit`s as a single Python stream.
///
/// # Errors
///
/// Returns a structured [`Refusal`] when multiple modules are present or emission fails.
pub fn emit_package_single_stream_units(
    package: &EmitterPackage,
    units: &[LoadedUnit],
) -> Result<String, Refusal> {
    if package.modules.len() > 1 {
        return Err(Refusal::new(
            "target_refusal",
            "package_python_single_stream_unsupported",
            "package",
            format!(
                "Python package requires a multi-file build ({} sibling module(s))",
                package.modules.len() - 1
            ),
        ));
    }
    let entry_idx = find_entry_index(package)?;
    if let Some(msg) = first_provider_failure(&units[entry_idx].provider_units) {
        return Err(Refusal::new(
            "hir_codec",
            "python_provider_load_failed",
            "provider",
            msg,
        ));
    }
    let (code, _) = emit_unit_source(&units[entry_idx], None, BTreeMap::new())?;
    Ok(code)
}

/// Assemble all modules of an `EmitterPackage` v1 transport directory into a
/// `package_files_v1` multi-file bundle (`faber-emit-python build-files <dir>`).
///
/// # Errors
///
/// Returns a structured [`Refusal`] on missing entry, module path collisions,
/// source-root sibling modules, provider load failures, or codegen refusals.
pub fn build_package_files(dir: &Path) -> Result<PackageFilesBundle, Refusal> {
    let (package, units) = load_confined_package(dir)?;
    build_package_files_units(&package, &units)
}

/// Assemble an already-decoded `EmitterPackage` and its `LoadedUnit`s into a `package_files_v1` bundle.
///
/// # Errors
///
/// Returns a structured [`Refusal`] on missing entry, module path collisions,
/// source-root sibling modules, provider load failures, or codegen refusals.
pub fn build_package_files_units(
    package: &EmitterPackage,
    units: &[LoadedUnit],
) -> Result<PackageFilesBundle, Refusal> {
    let entry_idx = find_entry_index(package)?;

    check_module_file_collisions(package, entry_idx)?;
    reject_source_root_modules(package, entry_idx)?;

    for unit in units {
        if let Some(msg) = first_provider_failure(&unit.provider_units) {
            return Err(Refusal::new(
                "hir_codec",
                "python_provider_load_failed",
                "provider",
                msg,
            ));
        }
    }

    let segments_by_source: HashMap<&str, &[String]> = package
        .modules
        .iter()
        .map(|m| (m.source.as_str(), m.segments.as_slice()))
        .collect();

    let multi_module = package.modules.len() > 1;
    let shared_error_module = multi_module.then_some(SHARED_ERROR_MODULE);
    let mut needs_shared_error = false;
    let mut files = Vec::with_capacity(package.modules.len() + usize::from(multi_module));
    let mut entry_code = None;

    for (idx, (module, unit)) in package.modules.iter().zip(units.iter()).enumerate() {
        let import_modules = sibling_import_modules(module, unit, &segments_by_source);
        let (code, used_shared_error) = emit_unit_source(unit, shared_error_module, import_modules)
            .map_err(|r| r.with_file(module.source.clone()))?;
        needs_shared_error |= used_shared_error;
        if idx == entry_idx {
            entry_code = Some(code);
        } else {
            let file = package_module_file(&module.segments, Path::new(&module.source));
            files.push(PackageFileArtifact {
                path: file,
                text: code,
            });
        }
    }

    let entry_code = entry_code.ok_or_else(|| {
        Refusal::new(
            "section",
            "package_python_codegen_failed",
            "package",
            "entry unit produced no Python output",
        )
    })?;

    if multi_module && needs_shared_error {
        files.insert(
            0,
            PackageFileArtifact {
                path: SHARED_ERROR_FILE.to_owned(),
                text: shared_error_source(),
            },
        );
    }

    files.push(PackageFileArtifact {
        path: PYTHON_ENTRY_FILE.to_owned(),
        text: entry_code,
    });

    Ok(PackageFilesBundle {
        entry: PYTHON_ENTRY_FILE.to_owned(),
        files,
    })
}

fn find_entry_index(package: &EmitterPackage) -> Result<usize, Refusal> {
    let Some(entry_source) = package.entry.as_deref() else {
        return Err(Refusal::new(
            "section",
            "package_python_entry_missing",
            "package",
            "package has no entry unit for Python assembly",
        ));
    };
    package
        .modules
        .iter()
        .position(|m| m.source == entry_source)
        .ok_or_else(|| {
            Refusal::new(
                "section",
                "package_python_entry_missing",
                "package",
                format!("entry `{entry_source}` not found in package modules"),
            )
        })
}

fn check_module_file_collisions(package: &EmitterPackage, entry_idx: usize) -> Result<(), Refusal> {
    let mut owners: BTreeMap<String, String> = BTreeMap::new();
    owners.insert(
        PYTHON_ENTRY_FILE.to_owned(),
        format!("the entry {}", package.modules[entry_idx].source),
    );
    if package.modules.len() > 1 {
        owners.insert(
            SHARED_ERROR_FILE.to_owned(),
            "the shared FaberError module".to_owned(),
        );
    }
    for (idx, module) in package.modules.iter().enumerate() {
        if idx == entry_idx {
            continue;
        }
        let file = package_module_file(&module.segments, Path::new(&module.source));
        let name = file
            .strip_suffix(".py")
            .map_or_else(String::new, |stem| stem.replace('/', "."));
        if let Some(prior) = owners.get(&file) {
            return Err(Refusal::new(
                "target_refusal",
                "package_python_module_collision",
                "package",
                format!(
                    "Python package assembly: module `{name}` ({}) writes `{file}`, \
                     already claimed by {prior}; rename one of the units so every module \
                     keeps its own file",
                    module.source
                ),
            )
            .with_file(module.source.clone()));
        }
        owners.insert(file, format!("module `{name}` ({})", module.source));
    }
    Ok(())
}

fn reject_source_root_modules(package: &EmitterPackage, entry_idx: usize) -> Result<(), Refusal> {
    for (idx, module) in package.modules.iter().enumerate() {
        if idx == entry_idx || !module.segments.is_empty() {
            continue;
        }
        return Err(Refusal::new(
            "target_refusal",
            "package_python_root_module_unsupported",
            "package",
            format!(
                "Python package assembly: source-root module `{}` has no importable \
                 Python module name (the unit would write the package root's `__init__.py`); \
                 rename the file (for example `lib.fab`) so importers can spell it",
                module.source
            ),
        )
        .with_file(module.source.clone()));
    }
    Ok(())
}

fn sibling_import_modules(
    module: &radix_hir_fhir::emitter_package::EmitterModule,
    unit: &LoadedUnit,
    segments_by_source: &HashMap<&str, &[String]>,
) -> BTreeMap<String, String> {
    let mut binding_to_segments: HashMap<&str, &[String]> = HashMap::new();
    for edge in &module.imports {
        if let Some(&segments) = segments_by_source.get(edge.source.as_str()) {
            binding_to_segments.insert(edge.binding.as_str(), segments);
        }
    }
    let mut modules = BTreeMap::new();
    for item in &unit.artifact.hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.target.is_some() {
            continue;
        }
        let path = unit.interner.resolve(import.path).to_owned();
        let keys: Vec<String> = if import.selective {
            vec![path.clone()]
        } else {
            import
                .items
                .iter()
                .map(|binding| {
                    unit.interner
                        .resolve(binding.alias.unwrap_or(binding.name))
                        .to_owned()
                })
                .collect()
        };
        for key in keys {
            if let Some(&segments) = binding_to_segments.get(key.as_str())
                && !segments.is_empty()
            {
                modules.insert(path.clone(), python_module_spelling(segments));
            }
        }
    }
    modules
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

fn emit_unit_source(
    unit: &LoadedUnit,
    shared_error_module: Option<&str>,
    import_modules: BTreeMap<String, String>,
) -> Result<(String, bool), Refusal> {
    let original = &unit.artifact.hir;
    run_python_admission(unit, original)?;

    let deprecated_console = deprecated_io_console(&unit.artifact.resolver, &unit.interner);
    let mut interner = unit.interner.clone();
    let mut hir = original
        .without_unavailable_declarations(&interner)
        .into_owned();
    let mut extra_module_binding = None;

    if let Some(def_id) = deprecated_console {
        let mut index = 0usize;
        let alias = loop {
            let candidate = format!("__faber_compat_console_{index}");
            if interner.lookup(&candidate).is_none() {
                break interner.intern(&candidate);
            }
            index += 1;
        };
        let path = interner.intern("norma:console");
        let module = interner.intern("console");
        let next_hir_id = HirId(max_hir_id(&hir) + 1);
        hir.items.insert(
            0,
            HirItem {
                id: next_hir_id,
                def_id,
                annotations: Vec::new(),
                kind: HirItemKind::Import(HirImport {
                    path,
                    visibility: Visibility::Private,
                    items: vec![HirImportItem {
                        def_id,
                        name: module,
                        alias: Some(alias),
                    }],
                    selective: false,
                    target: None,
                }),
                span: radix_diagnostics::Span::default(),
            },
        );
        extra_module_binding = Some((def_id, alias));
    }

    let mut generator = PythonCodegen::new(&hir, &unit.types, &interner);
    generator.set_display_tokens(unit.display_tokens.clone());
    generator.set_failable_facts(&failable_facts(&unit.failable_facts));
    generator.set_ordo_order_rows(&unit.tensor_edge_policies.ordo_order.comparisons);
    generator.set_word_routes(&unit.tensor_edge_policies.word_routes);
    if !import_modules.is_empty() {
        generator.set_package_import_modules(import_modules);
    }
    if let Some(module) = shared_error_module {
        generator.set_shared_error_module(Some(module.to_owned()));
    }
    register_python_imports_from_resolver(
        &mut generator,
        &hir,
        &unit.artifact.resolver,
        &unit.artifact.libraries,
        &interner,
    );
    install_python_console_from_resolver(
        &mut generator,
        &hir,
        &unit.artifact.resolver,
        &interner,
        deprecated_console,
        extra_module_binding,
    );

    let output = if let Some(cli) = &unit.cli_program {
        generator.generate_cli(&hir, &unit.types, &interner, cli)
    } else {
        generator.generate(&hir, &unit.types, &interner)
    }
    .map_err(codegen_failure)?;

    let used_shared_error = generator.shared_faber_error_used();
    Ok((output.code, used_shared_error))
}

fn failable_facts(facts: &radix_hir::FailableFacts) -> FailableFacts {
    FailableFacts {
        failable: facts.failable.clone(),
        err_tys: facts.err_tys.clone(),
        async_defs: facts.async_defs.clone(),
    }
}

fn run_python_admission(unit: &LoadedUnit, original: &HirModule) -> Result<(), Refusal> {
    let target = Target::HirPython;
    radix_codegen_shared::reject_hir_errors(original).map_err(codegen_failure)?;
    radix_codegen_shared::reject_rational_in_hir(original, &unit.types, target.as_str())
        .map_err(codegen_failure)?;
    radix_codegen_shared::reject_unlowered_non_rational_types(&unit.types, target)
        .map_err(codegen_failure)?;
    radix_codegen_shared::reject_carried_reduce(original, target).map_err(codegen_failure)?;
    radix_codegen_shared::reject_reduction_binder_conversion(original, target)
        .map_err(codegen_failure)?;
    radix_codegen_shared::reject_unbounded_range_loop(original, target).map_err(codegen_failure)?;

    let mut routes = Vec::new();
    radix_codegen_shared::collect_ad_routes(original, &unit.interner, &mut routes);
    let deprecated_console = deprecated_io_console(&unit.artifact.resolver, &unit.interner);
    for (specifier, entry) in &unit.provider_units {
        if replaces_console_provider(
            specifier,
            original,
            &unit.artifact.resolver,
            &unit.interner,
            deprecated_console,
        ) {
            continue;
        }
        if let LoadedProviderEntry::Unit(provider) = entry {
            collect_provider_ad_routes(provider, &mut routes);
        }
    }
    radix_codegen_shared::reject_unsupported_leaf(&routes, target).map_err(codegen_failure)?;
    Ok(())
}

fn collect_provider_ad_routes(provider: &LoadedProvider, routes: &mut Vec<String>) {
    radix_codegen_shared::collect_ad_routes(&provider.artifact.hir, &provider.interner, routes);
    for entry in provider.nested.values() {
        if let LoadedProviderEntry::Unit(nested) = entry {
            collect_provider_ad_routes(nested, routes);
        }
    }
}

fn codegen_failure(e: CodegenError) -> Refusal {
    Refusal::not_yet(e.message)
}

fn deprecated_io_console(resolver: &ResolverSnapshot, interner: &Interner) -> Option<DefId> {
    resolver.module_bindings.iter().find_map(|(def_id, sym)| {
        (interner.resolve(*sym) == DEPRECATED_IO_CONSOLE_BINDING).then_some(*def_id)
    })
}

fn is_console_identity(import_path: &str, identity: Option<&InterfaceLibraryIdentityWire>) -> bool {
    let Some((provider, module)) = import_path.split_once([':', '/']) else {
        return false;
    };
    if provider != "norma" || module != "console" {
        return false;
    }
    matches!(
        identity,
        Some(identity)
            if identity.module_path.as_slice() == ["console"]
                && (identity.provider == "norma"
                    || identity.package.as_deref() == Some("norma"))
    )
}

fn interface_for_namespace(
    resolver: &ResolverSnapshot,
    namespace: Symbol,
) -> Option<&FileInterfaceSnapshot> {
    resolver
        .file_interfaces
        .iter()
        .find_map(|(ns, iface)| (*ns == namespace).then_some(iface))
}

fn module_binding_symbol(
    resolver: &ResolverSnapshot,
    def_id: DefId,
    extra: Option<(DefId, Symbol)>,
) -> Option<Symbol> {
    if let Some((extra_id, sym)) = extra
        && extra_id == def_id
    {
        return Some(sym);
    }
    resolver
        .module_bindings
        .iter()
        .find_map(|(id, sym)| (*id == def_id).then_some(*sym))
}

fn is_console_namespace_import(
    import: &HirImport,
    resolver: &ResolverSnapshot,
    interner: &Interner,
    extra: Option<(DefId, Symbol)>,
) -> bool {
    if import.visibility != Visibility::Private
        || import.selective
        || import.target.is_some()
        || import.items.is_empty()
    {
        return false;
    }
    let path = interner.resolve(import.path);
    import.items.iter().all(|binding| {
        let Some(ns_sym) = module_binding_symbol(resolver, binding.def_id, extra) else {
            return false;
        };
        if let Some((extra_id, _)) = extra
            && extra_id == binding.def_id
        {
            return path == "norma:console";
        }
        let identity =
            interface_for_namespace(resolver, ns_sym).and_then(|iface| iface.identity.as_ref());
        is_console_identity(path, identity)
    })
}

fn replaces_console_provider(
    key: &str,
    hir: &HirModule,
    resolver: &ResolverSnapshot,
    interner: &Interner,
    deprecated_console: Option<DefId>,
) -> bool {
    if !matches!(key, "norma:console" | "norma/console") {
        return false;
    }
    let mut imports = hir.items.iter().filter_map(|item| match &item.kind {
        HirItemKind::Import(import) if interner.resolve(import.path) == key => Some(import),
        _ => None,
    });
    match imports.next() {
        Some(first) => {
            is_console_namespace_import(first, resolver, interner, None)
                && imports.all(|imp| is_console_namespace_import(imp, resolver, interner, None))
        }
        None => key == "norma:console" && deprecated_console.is_some(),
    }
}

fn canonical_export_name(
    resolver: &ResolverSnapshot,
    namespace: Symbol,
    visible: Symbol,
) -> Symbol {
    interface_for_namespace(resolver, namespace)
        .and_then(|iface| {
            iface
                .canonical_exports
                .iter()
                .find_map(|(canonical, exp)| (*exp == visible).then_some(*canonical))
        })
        .unwrap_or(visible)
}

fn install_python_console_from_resolver(
    generator: &mut PythonCodegen<'_>,
    hir: &HirModule,
    resolver: &ResolverSnapshot,
    interner: &Interner,
    deprecated_console: Option<DefId>,
    extra_binding: Option<(DefId, Symbol)>,
) {
    let mut modules = FxHashSet::default();
    if let Some(def_id) = deprecated_console {
        modules.insert(def_id);
    }
    for item in &hir.items {
        if let HirItemKind::Import(import) = &item.kind
            && is_console_namespace_import(import, resolver, interner, extra_binding)
        {
            modules.extend(import.items.iter().map(|binding| binding.def_id));
        }
    }
    if modules.is_empty() {
        return;
    }
    struct Operations<'a> {
        resolver: &'a ResolverSnapshot,
        interner: &'a Interner,
        modules: &'a FxHashSet<DefId>,
        found: FxHashMap<(DefId, Symbol), ConsoleOperation>,
    }
    impl HirVisitor for Operations<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Field(receiver, member)
            | HirExpressionKind::MethodCall(receiver, member, ..) = &expr.kind
                && let HirExpressionKind::Path(module) = receiver.kind
                && self.modules.contains(&module)
            {
                let canonical = self
                    .resolver
                    .module_bindings
                    .iter()
                    .find_map(|(id, sym)| (*id == module).then_some(*sym))
                    .map_or(*member, |ns| {
                        canonical_export_name(self.resolver, ns, *member)
                    });
                let operation = match self.interner.resolve(canonical) {
                    "read_line" => Some(ConsoleOperation::ReadLine),
                    "print" | "write_line" => Some(ConsoleOperation::Print),
                    "write_partial" => Some(ConsoleOperation::WritePartial),
                    "warn_line" | "debug_line" => Some(ConsoleOperation::WarnLine),
                    "out" => Some(ConsoleOperation::Out),
                    "err" => Some(ConsoleOperation::Err),
                    _ => None,
                };
                if let Some(operation) = operation {
                    self.found.insert((module, *member), operation);
                }
            }
            walk_expr(self, expr);
        }
    }
    let found = {
        let mut operations = Operations {
            resolver,
            interner,
            modules: &modules,
            found: FxHashMap::default(),
        };
        walk_program(&mut operations, hir);
        operations.found
    };
    generator.set_console_bindings(modules, found);
}

fn export_type_def_id(export: &FileExportSnapshot) -> Option<DefId> {
    match export {
        FileExportSnapshot::Type {
            def_id: Some(def), ..
        }
        | FileExportSnapshot::Struct { def_id: def, .. }
        | FileExportSnapshot::Enum { def_id: def, .. } => Some(*def),
        _ => None,
    }
}

fn register_python_imports_from_resolver(
    generator: &mut PythonCodegen<'_>,
    hir: &HirModule,
    resolver: &ResolverSnapshot,
    libraries: &radix_hir::LibraryRegistry,
    interner: &Interner,
) {
    let spelling = |symbol: Symbol| sanitize_python_identifier(interner.resolve(symbol));
    let mut registered: HashSet<DefId> = HashSet::new();
    let mut enum_bindings: HashMap<DefId, Symbol> = HashMap::new();

    for item in &hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.target.is_some() {
            continue;
        }
        for import_item in &import.items {
            let binding = import_item.alias.unwrap_or(import_item.name);
            let Some(iface) = interface_for_namespace(resolver, binding) else {
                continue;
            };
            generator.register_imported_def(import_item.def_id, spelling(binding));
            for (member, export) in &iface.exports {
                let Some(def_id) = export_type_def_id(export) else {
                    continue;
                };
                if libraries.items.contains_key(&def_id) {
                    continue;
                }
                let canonical = canonical_export_name(resolver, binding, *member);
                generator.register_imported_def(
                    def_id,
                    format!("{}.{}", spelling(binding), spelling(canonical)),
                );
                registered.insert(def_id);
                enum_bindings.insert(def_id, binding);
            }
        }
        if import.selective
            && let Some(iface) = interface_for_namespace(resolver, import.path)
        {
            for import_item in &import.items {
                let binding = import_item.alias.unwrap_or(import_item.name);
                let Some(def_id) = iface
                    .exports
                    .iter()
                    .find(|(member, _)| *member == import_item.name)
                    .and_then(|(_, export)| export_type_def_id(export))
                else {
                    continue;
                };
                if libraries.items.contains_key(&def_id) {
                    continue;
                }
                generator.register_imported_def(def_id, spelling(binding));
                registered.insert(def_id);
            }
        }
    }

    for (_, iface) in &resolver.file_interfaces {
        for (_, export) in &iface.exports {
            let FileExportSnapshot::Enum {
                def_id: enum_def,
                variants,
                shared_fields,
                ..
            } = export
            else {
                continue;
            };
            let Some(binding) = enum_bindings.get(enum_def) else {
                continue;
            };
            for variant in variants {
                let fields = shared_fields
                    .iter()
                    .chain(&variant.fields)
                    .map(|field| field.name)
                    .collect();
                generator.register_imported_variant(
                    variant.def_id,
                    format!("{}.{}", spelling(*binding), spelling(variant.name)),
                    fields,
                );
            }
        }
    }

    for (namespace, iface) in &resolver.file_interfaces {
        for (member, export) in &iface.exports {
            let Some(def_id) = export_type_def_id(export) else {
                continue;
            };
            if libraries.items.contains_key(&def_id) || registered.contains(&def_id) {
                continue;
            }
            let canonical = canonical_export_name(resolver, *namespace, *member);
            generator.register_imported_def(def_id, spelling(canonical));
        }
    }
}

fn max_hir_id(hir: &HirModule) -> u32 {
    struct MaxId(u32);
    impl HirVisitor for MaxId {
        fn visit_item(&mut self, item: &HirItem) {
            self.0 = self.0.max(item.id.0);
            radix_hir::visit::walk_item(self, item);
        }
        fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
            self.0 = self.0.max(stmt.id.0);
            radix_hir::visit::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            self.0 = self.0.max(expr.id.0);
            walk_expr(self, expr);
        }
    }
    let mut visitor = MaxId(0);
    walk_program(&mut visitor, hir);
    visitor.0
}
