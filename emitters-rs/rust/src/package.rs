//! Multi-module Rust crate assembly over `radix_hir_fhir::emitter_package::EmitterPackage`.
//!
//! Consumes the version 1 external emitter package transport (`package.json` +
//! per-module `+++ sexp hir` documents) prepared by `faber`, links local sibling
//! modules across independent HIR/type arenas, mounts carried provider modules,
//! applies package-wide `ParamBorrowPlan` and `@ ad` static route tables, joins
//! the crate root with the nested `pub mod` tree, and resolves the crate-wide
//! runtime trap slot.

use crate::ad_serve::{self, StaticRouteEntry};
use crate::document::{DocumentError, EmitError};
use crate::import_params::{
    ImportedEnumVariantInfo, ImportedNamespaceFunctionEffects, NamespaceImportLookup,
    collect_sibling_mut_self_methods, collect_sibling_nominal_def_map,
    collect_sibling_struct_methods, remap_function_param_info, remap_type_id_with_nominal_defs,
};
use crate::loaded_adapter::{
    EmitOptions, ResolverSnapshotBridge, enrich_provider_contract_roles,
    extend_resolver_struct_methods, file_namespaces,
    imported_tensor_edge_policy_callback_identities, map_failable_facts, map_gpu_builtins,
    map_returned_borrow_origins, map_shape_obligations, reject_rust_unsupported_types,
    rust_console_sinks, used_import_defs,
};
use crate::{
    ImportedFunctionParams, ImportedNamespaceInfo, ModuleGenerationRequest, ParamBorrowPlan,
    RustCodegen, RustFieldNamePolicy, RustOutput, SiblingModuleExports,
    build_local_import_function_params, build_local_import_namespaces, local_import_module_key,
    register_transitive_sibling_type_paths, resolve_exit_on_trap_slot,
};
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirFunction, HirId, HirItemKind, LibraryRegistry,
};
use radix_hir_fhir::emitter_package::{
    EmitterImport, EmitterModule, EmitterPackage, EmitterProvider, load_units,
};
use radix_hir_fhir::loaded::{LoadedProvider, LoadedProviderEntry, LoadedUnit};
use radix_lexer::Symbol;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::Path;

mod external_norma;
mod provider_type_paths;

/// Compatibility console import specifier synthesized for deprecated `print` / `nota`.
const CONSOLE_IMPORT: &str = "norma:console";
/// Resolver-internal namespace name for the deprecated-io console module binding.
const CONSOLE_DEPRECATED_NAMESPACE: &str = "norma:console#deprecated-io";

/// Crate root synthesized for entryless library packages (`build.kind = "lib"`
/// with no `paths.entry`), matching `radix-program/src/rust_target.rs`.
///
/// Kept with a single-line leading `#![allow(...)]` so `assemble_crate` inserts
/// nested `pub mod` items directly beneath it and generated library crates
/// compile cleanly under workspace `clippy::pedantic = "deny"`.
const LIBRARY_PACKAGE_HARNESS_ENTRY: &str = "\
// Generated library package crate root — no paths.entry file.
// Package units live in nested modules below.
#![allow(non_camel_case_types, non_snake_case, dead_code, unused_variables, unused_parens, clippy::all, clippy::pedantic)]
";

/// Ordered tree of inline Rust modules, optionally carrying source at each node.
#[derive(Default)]
pub struct ModuleNode {
    code: Option<String>,
    children: BTreeMap<String, ModuleNode>,
}

impl ModuleNode {
    /// Store emitted source at `path`, creating intermediate nodes as needed.
    pub fn insert(&mut self, path: &[String], code: String) {
        if path.is_empty() {
            self.code = Some(code);
            return;
        }
        let child = self.children.entry(path[0].clone()).or_default();
        child.insert(&path[1..], code);
    }

    /// Render this node's body followed by lexically ordered `pub mod` children.
    #[must_use]
    pub fn render(&self, indent: usize) -> String {
        let mut rendered = String::new();
        let pad = " ".repeat(indent);

        if let Some(code) = &self.code {
            for line in code.lines() {
                rendered.push_str(&pad);
                rendered.push_str(line);
                rendered.push('\n');
            }
        }

        for (name, child) in &self.children {
            rendered.push_str(&pad);
            rendered.push_str("pub mod ");
            rendered.push_str(name);
            rendered.push_str(" {\n");
            rendered.push_str(&child.render(indent + 4));
            rendered.push_str(&pad);
            rendered.push_str("}\n");
        }

        rendered
    }
}

/// Join crate-root source and rendered sibling modules into one Rust source string.
#[must_use]
pub fn assemble_crate(entry_code: &str, module_code: &str) -> String {
    if module_code.trim().is_empty() {
        return if entry_code.ends_with('\n') {
            entry_code.to_owned()
        } else {
            format!("{entry_code}\n")
        };
    }

    let mut output = String::new();
    let lines: Vec<&str> = entry_code.lines().collect();
    let insert_after = leading_crate_attribute_end(&lines);

    for (idx, line) in lines.iter().enumerate() {
        output.push_str(line);
        output.push('\n');

        if idx + 1 == insert_after {
            output.push('\n');
            output.push_str(module_code);
            if !module_code.ends_with('\n') {
                output.push('\n');
            }
            output.push('\n');
        }
    }

    if insert_after == 0 {
        output.push('\n');
        output.push_str(module_code);
        if !module_code.ends_with('\n') {
            output.push('\n');
        }
    }

    output
}

fn leading_crate_attribute_end(lines: &[&str]) -> usize {
    let mut last_attr = 0;
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        if trimmed.starts_with("#![") {
            last_attr = idx + 1;
            continue;
        }
        break;
    }
    last_attr
}

/// Parse `[build] rust_field_names` from an optional raw `faber.toml` manifest.
///
/// Defaults to `RustFieldNamePolicy::Preserve` when absent or unspecified.
fn manifest_field_name_policy(
    manifest: Option<&str>,
) -> Result<RustFieldNamePolicy, DocumentError> {
    let Some(text) = manifest else {
        return Ok(RustFieldNamePolicy::Preserve);
    };
    let mut in_build = false;
    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_build = line == "[build]";
            continue;
        }
        if !in_build {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim() != "rust_field_names" {
            continue;
        }
        let value = value.trim().trim_matches('"');
        return match value {
            "preserve" => Ok(RustFieldNamePolicy::Preserve),
            "snake_case" => Ok(RustFieldNamePolicy::SnakeCase),
            other => Err(DocumentError::Codec(format!(
                "unsupported `build.rust_field_names` value `{other}` in package manifest"
            ))),
        };
    }
    Ok(RustFieldNamePolicy::Preserve)
}

/// Load a version 1 external emitter package transport directory with strict
/// path confinement and emit a complete assembled Rust crate.
///
/// # Errors
///
/// Returns `EmitError` if `package.json` or any module document cannot be read
/// inside `dir`, escapes `dir` via symlinks, fails validation/HIR decoding, or
/// encounters a Rust emission refusal.
pub fn emit_rust_package_dir(dir: &Path) -> Result<RustOutput, EmitError> {
    emit_rust_package_dir_with_options(dir, &EmitOptions::default())
}

/// [`emit_rust_package_dir`] with explicit emission options.
///
/// # Errors
///
/// Returns `EmitError` on confinement/I/O, package validation, HIR decoding, or
/// Rust emission errors.
pub fn emit_rust_package_dir_with_options(
    dir: &Path,
    options: &EmitOptions,
) -> Result<RustOutput, EmitError> {
    let (package, units) = load_rust_package_dir(dir)?;
    emit_emitter_package(&package, units, options)
}

pub(crate) fn emit_bootstrap_package_dir(
    dir: &Path,
    options: &EmitOptions,
) -> Result<RustOutput, EmitError> {
    let (package, units) = load_rust_package_dir(dir)?;
    emit_bootstrap_package(&package, units, options)
}

/// Load and validate a version 1 external emitter package transport directory
/// with strict path confinement.
pub(crate) fn load_rust_package_dir(
    dir: &Path,
) -> Result<(EmitterPackage, Vec<LoadedUnit>), DocumentError> {
    let root = fs::canonicalize(dir).map_err(|err| {
        DocumentError::Codec(format!(
            "cannot access package transport directory `{}`: {err}",
            dir.display()
        ))
    })?;
    let package_json = read_confined_file(&root, "package.json")?;
    let package: EmitterPackage = serde_json::from_str(&package_json)
        .map_err(|err| DocumentError::Codec(format!("invalid `package.json`: {err}")))?;
    let units = load_units(&package, |rel| {
        read_confined_file(&root, rel).map_err(|err| err.to_string())
    })
    .map_err(DocumentError::Codec)?;
    Ok((package, units))
}

fn read_confined_file(root: &Path, rel: &str) -> Result<String, DocumentError> {
    let candidate = root.join(rel);
    let canonical = fs::canonicalize(&candidate).map_err(|err| {
        DocumentError::Codec(format!("cannot open transport file `{rel}`: {err}"))
    })?;
    if !canonical.starts_with(root) {
        return Err(DocumentError::Codec(format!(
            "transport path `{rel}` escapes the package transport directory"
        )));
    }
    fs::read_to_string(&canonical)
        .map_err(|err| DocumentError::Codec(format!("cannot read transport file `{rel}`: {err}")))
}

/// Emit one assembled Rust crate from a validated `EmitterPackage` and its
/// corresponding decoded `LoadedUnit`s (in envelope order).
///
/// # Errors
///
/// Returns `EmitError` if envelope/unit lengths mismatch, manifest policy is
/// invalid, any unit fails Rust admission/codegen, or output contains unresolved
/// definition sentinels.
pub fn emit_emitter_package(
    package: &EmitterPackage,
    units: Vec<LoadedUnit>,
    options: &EmitOptions,
) -> Result<RustOutput, EmitError> {
    emit_emitter_package_inner(package, units, options, PackageMode::Inline)
}

pub(crate) fn emit_emitter_package_external_norma(
    package: &EmitterPackage,
    units: Vec<LoadedUnit>,
    options: &EmitOptions,
) -> Result<RustOutput, EmitError> {
    emit_emitter_package_inner(package, units, options, PackageMode::ExternalNorma)
}

pub(crate) fn emit_bootstrap_package(
    package: &EmitterPackage,
    units: Vec<LoadedUnit>,
    options: &EmitOptions,
) -> Result<RustOutput, EmitError> {
    emit_emitter_package_inner(package, units, options, PackageMode::Bootstrap)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PackageMode {
    Inline,
    ExternalNorma,
    /// Only stage 1 owns both the generated library and its bundle adapter.
    Bootstrap,
}

fn emit_emitter_package_inner(
    package: &EmitterPackage,
    units: Vec<LoadedUnit>,
    options: &EmitOptions,
    mode: PackageMode,
) -> Result<RustOutput, EmitError> {
    package.validate().map_err(DocumentError::Codec)?;
    if package.modules.len() != units.len() {
        return Err(DocumentError::Codec(format!(
            "emitter package has {} module records but {} loaded units",
            package.modules.len(),
            units.len()
        ))
        .into());
    }

    let manifest_policy = manifest_field_name_policy(package.manifest.as_deref())?;
    let field_name_policy = if options.field_name_policy == RustFieldNamePolicy::Preserve {
        manifest_policy
    } else {
        options.field_name_policy
    };

    for unit in &units {
        radix_codegen_shared::reject_hir_errors(&unit.artifact.hir)?;
        crate::loaded_adapter::reject_space_types_in_unit(unit)?;
        reject_rust_unsupported_types(&unit.types)?;
    }

    let source_to_index: FxHashMap<&str, usize> = package
        .modules
        .iter()
        .enumerate()
        .map(|(idx, module)| (module.source.as_str(), idx))
        .collect();

    let static_routes = collect_package_static_routes(package, &units);
    let borrow_plans = compute_package_borrow_plans(
        package,
        &units,
        &source_to_index,
        mode == PackageMode::Bootstrap,
    );
    let relocations = norma_module_relocations(package, &units);
    let external_plan = if mode != PackageMode::Inline {
        external_norma::plan(package, &units, &relocations)?
    } else {
        Default::default()
    };
    let collection_plan = crate::package_collection_plan::plan(
        package,
        &units,
        &source_to_index,
        &relocations,
        &external_plan,
    )?;
    let shared_collections = collection_plan.modules;
    let provider_mounts =
        provider_type_paths::package_provider_mounts(package, &units, &relocations, &external_plan);

    let mut emitted_tensor_policy_providers = FxHashSet::default();
    let mut module_tree = ModuleNode::default();
    let mut slots: Vec<Option<LoadedUnit>> = units.into_iter().map(Some).collect();
    let mut entry_code: Option<String> = None;

    for idx in 0..package.modules.len() {
        let module = &package.modules[idx];
        let is_entry = package.entry.as_deref() == Some(module.source.as_str());
        let Some(mut unit) = slots[idx].take() else {
            continue;
        };

        let siblings = build_siblings_for_unit(idx, &unit, package, &slots, &source_to_index);
        let mut imported_function_params = build_local_import_function_params(
            &unit.artifact.hir,
            &unit.interner,
            &mut unit.types,
            &siblings,
        );
        let local_lookup = |import: &radix_hir::HirImport| {
            let edge = find_local_import_edge(module, import, &unit.interner)?;
            let &target_idx = source_to_index.get(edge.source.as_str())?;
            let target_unit = if target_idx == idx {
                &unit
            } else {
                slots.get(target_idx).and_then(Option::as_ref)?
            };
            Some((&target_unit.artifact.hir, &target_unit.interner))
        };
        let bridge = ResolverSnapshotBridge::new_with_local_lookup(
            &unit.artifact.resolver,
            &unit.interner,
            &unit.artifact.hir,
            &unit.provider_units,
            Some(&local_lookup),
        );
        let mut imported_namespace_info = build_local_import_namespaces(
            &unit.artifact.hir,
            &unit.interner,
            &mut unit.types,
            &bridge,
            &siblings,
        );
        extend_provider_namespaces_for_unit(
            module,
            &unit.artifact.hir,
            &unit.artifact.resolver,
            &unit.interner,
            &unit.provider_units,
            &mut unit.types,
            &bridge,
            &relocations,
            &mut imported_namespace_info,
        );
        crate::loaded_adapter::register_norma_sink_types_with_bridge(
            &unit.artifact.resolver,
            &unit.interner,
            &unit.artifact.hir,
            &unit.provider_units,
            &bridge,
            &mut unit.types,
            &mut imported_namespace_info,
        );
        provider_type_paths::register_provider_type_paths(
            package,
            &unit,
            &bridge,
            &provider_mounts,
            &mut imported_namespace_info,
        );
        extend_resolver_struct_methods(
            &unit.artifact.resolver,
            &unit.interner,
            &mut imported_namespace_info,
        );
        for sibling in &siblings {
            let Some(binding_name) = sibling.producer_binding.as_deref() else {
                continue;
            };
            let Some(binding) = unit.interner.lookup(binding_name) else {
                continue;
            };
            register_transitive_sibling_type_paths(
                &unit.interner,
                &bridge,
                binding,
                sibling,
                &mut imported_namespace_info.type_paths,
                &mut imported_namespace_info.enum_variants,
            );
        }
        collect_carried_package_sibling_nominals(
            idx,
            package,
            &unit.artifact.hir,
            &unit.artifact.resolver,
            &unit.interner,
            &slots,
            &source_to_index,
            &siblings,
            &relocations,
            &mut unit.types,
            &mut imported_namespace_info.imported_nominals,
            &mut imported_namespace_info.struct_field_defaults,
        );
        apply_package_borrow_plans(
            &unit,
            &siblings,
            &borrow_plans,
            &mut imported_function_params,
            &mut imported_namespace_info,
        );

        let generated_module =
            (!is_entry && !module.segments.is_empty()).then(|| module.segments.join("::"));
        let mut policy_identity_codegen =
            RustCodegen::new_with_types(&unit.artifact.hir, &unit.interner, &unit.types);
        policy_identity_codegen
            .set_imported_namespace_type_paths(imported_namespace_info.type_paths.clone());
        let mut provider_impls_to_emit = Vec::new();
        for provider_impl in &unit.tensor_edge_policies.provider_impls {
            let Some(key) = policy_identity_codegen.tensor_edge_policy_provider_key(
                provider_impl,
                &unit.types,
                generated_module.as_deref(),
            )?
            else {
                continue;
            };
            if emitted_tensor_policy_providers.insert(key) {
                provider_impls_to_emit.push(*provider_impl);
            }
        }

        let function_facts = map_failable_facts(&unit.failable_facts);
        let returned_borrow_origins =
            map_returned_borrow_origins(&unit.artifact.capability_provenance);
        let shape_obligations = map_shape_obligations(&unit.shape_obligations);
        let gpu_builtins = map_gpu_builtins(&unit.artifact.gpu_builtins);
        let callback_identities = imported_tensor_edge_policy_callback_identities(
            &unit.artifact.resolver,
            &unit.interner,
        );
        let console_sinks =
            rust_console_sinks(&unit.artifact.resolver, &unit.interner, &unit.artifact.hir);
        let _used_imports = used_import_defs(&unit.artifact.resolved_uses);

        let owned_hir;
        let module_hir = if is_entry && options.omit_entry && unit.artifact.hir.entry.is_some() {
            let mut cloned = unit.artifact.hir.clone();
            cloned.entry = None;
            owned_hir = cloned;
            &owned_hir
        } else {
            &unit.artifact.hir
        };

        let emitted = crate::module::generate_with_package_shared_collections(
            ModuleGenerationRequest {
                hir: module_hir,
                types: &unit.types,
                interner: &unit.interner,
                libraries: &unit.artifact.libraries,
                test_selection: options.test_selection.clone(),
                host_worker_count: options.host_worker_count,
                function_facts: Some(&function_facts),
                returned_borrow_origins: Some(&returned_borrow_origins),
                shape_obligations: Some(&shape_obligations),
                tensor_edge_policies: Some(&unit.tensor_edge_policies),
                tensor_edge_policy_provider_impls_to_emit: Some(&provider_impls_to_emit),
                tensor_edge_policy_callback_identities: &callback_identities,
                module_mode: !is_entry,
                package_borrow_plan: borrow_plans.get(&module.segments),
                cli_program: is_entry.then_some(unit.cli_program.as_ref()).flatten(),
                imported_function_params: Some(imported_function_params),
                imported_namespace_info: Some(imported_namespace_info),
                gpu_builtins: &gpu_builtins,
                field_name_policy,
                static_route_table: is_entry.then(|| static_routes.clone()),
                display_tokens: Some(unit.display_tokens.clone()),
                console_sinks,
            },
            shared_collections[idx],
        )?;

        if emitted.code.contains("unresolved_def") {
            return Err(CodegenError {
                message: format!(
                    "package module `{}` produced unresolved Rust backend names",
                    module.source
                ),
                args: vec![
                    DiagnosticArg::new("issue", "rust_package_unresolved_def"),
                    DiagnosticArg::new("module", module.source.clone()),
                ],
            }
            .into());
        }

        if is_entry {
            entry_code = Some(emitted.code);
        } else {
            module_tree.insert(&module.segments, emitted.code);
        }

        slots[idx] = Some(unit);
    }

    emit_package_provider_modules(
        package,
        &slots,
        &relocations,
        field_name_policy,
        options,
        &mut emitted_tensor_policy_providers,
        &mut module_tree,
        &external_plan,
        &collection_plan.providers,
    )?;

    let entry_code = entry_code.unwrap_or_else(|| LIBRARY_PACKAGE_HARNESS_ENTRY.to_owned());
    let assembled = assemble_crate(&entry_code, &module_tree.render(0));
    let code = resolve_exit_on_trap_slot(&assembled);
    Ok(RustOutput { code })
}

pub(crate) type NormaModuleRelocations = BTreeMap<String, String>;

fn is_norma_console(provider: &EmitterProvider) -> bool {
    provider.provider == "norma" && provider.module.len() == 1 && provider.module[0] == "console"
}

pub(crate) fn canonical_provider(owner: &str) -> &str {
    if owner == "faber" { "norma" } else { owner }
}

pub(crate) fn provider_module_segments(
    provider: &EmitterProvider,
    relocations: &NormaModuleRelocations,
) -> Vec<String> {
    let mut segments = provider.module.clone();
    if canonical_provider(&provider.provider) == "norma"
        && let Some(first) = segments.first_mut()
        && let Some(relocated) = relocations.get(first.as_str())
    {
        *first = relocated.clone();
    }
    segments
}

fn paths_overlap(a: &[String], b: &[String]) -> bool {
    a.starts_with(b) || b.starts_with(a)
}

fn collect_norma_provider_paths_recursive(
    provider: &LoadedProvider,
    visited: &mut FxHashSet<*const LoadedProvider>,
    out: &mut BTreeSet<Vec<String>>,
) {
    if !visited.insert(std::ptr::from_ref(provider)) {
        return;
    }
    let no_relocations = NormaModuleRelocations::new();
    for (key, entry) in &provider.nested {
        let LoadedProviderEntry::Unit(nested) = entry else {
            continue;
        };
        let (owner, _) = key.split_once(':').unwrap_or(("", key.as_str()));
        if canonical_provider(owner) == "norma" {
            let segments = nested_provider_module_segments(key, &no_relocations);
            if !segments.is_empty() {
                out.insert(segments);
            }
        }
        collect_norma_provider_paths_recursive(nested, visited, out);
    }
}

fn collect_provider_roots_recursive(
    provider: &LoadedProvider,
    visited: &mut FxHashSet<*const LoadedProvider>,
    out: &mut BTreeSet<String>,
) {
    if !visited.insert(std::ptr::from_ref(provider)) {
        return;
    }
    let no_relocations = NormaModuleRelocations::new();
    for (key, entry) in &provider.nested {
        let LoadedProviderEntry::Unit(nested) = entry else {
            continue;
        };
        let segments = nested_provider_module_segments(key, &no_relocations);
        if let Some(root) = segments.first() {
            out.insert(root.clone());
        }
        collect_provider_roots_recursive(nested, visited, out);
    }
}

/// Relocate `norma:`/`faber:` provider root segments away from colliding local
/// package modules (and keep relocating `norma:console` whenever any other
/// module or provider occupies `console`).
fn norma_module_relocations(
    package: &EmitterPackage,
    units: &[LoadedUnit],
) -> NormaModuleRelocations {
    let providers = || package.modules.iter().flat_map(|m| m.providers.iter());
    let local_modules: Vec<&[String]> = package
        .modules
        .iter()
        .filter(|m| package.entry.as_deref() != Some(m.source.as_str()))
        .filter(|m| !m.segments.is_empty())
        .map(|m| m.segments.as_slice())
        .collect();

    let mut norma_paths = BTreeSet::new();
    let mut visited_norma = FxHashSet::default();
    let mut provider_roots = BTreeSet::new();
    let mut visited_roots = FxHashSet::default();
    for (module, unit) in package.modules.iter().zip(units) {
        for provider in &module.providers {
            if let Some(root) = provider.module.first() {
                provider_roots.insert(root.clone());
            }
            if canonical_provider(&provider.provider) == "norma" && !provider.module.is_empty() {
                norma_paths.insert(provider.module.clone());
            }
            if let Some(carried) = find_carried_provider(&unit.provider_units, provider) {
                collect_norma_provider_paths_recursive(
                    carried,
                    &mut visited_norma,
                    &mut norma_paths,
                );
                collect_provider_roots_recursive(carried, &mut visited_roots, &mut provider_roots);
            }
        }
    }

    let mut colliding_roots = BTreeSet::new();
    if providers().any(|p| p.binding == CONSOLE_IMPORT) {
        let console_occupied = package.modules.iter().any(|m| {
            m.segments
                .first()
                .is_some_and(|segment| segment == "console")
        }) || providers().any(|p| {
            !is_norma_console(p) && p.module.first().is_some_and(|segment| segment == "console")
        });
        if console_occupied {
            colliding_roots.insert("console".to_owned());
        }
    }
    for path in &norma_paths {
        if let Some(root) = path.first()
            && local_modules.iter().any(|local| paths_overlap(local, path))
        {
            colliding_roots.insert(root.clone());
        }
    }

    let mut relocations = NormaModuleRelocations::new();
    if colliding_roots.is_empty() {
        return relocations;
    }

    let mut used_targets = BTreeSet::new();
    let is_occupied = |name: &str, used_targets: &BTreeSet<String>| {
        used_targets.contains(name)
            || provider_roots.contains(name)
            || package.modules.iter().enumerate().any(|(idx, m)| {
                m.segments.first().is_some_and(|segment| segment == name)
                    || units[idx].interner.lookup(name).is_some()
            })
    };
    for root in colliding_roots {
        let target = (0usize..usize::MAX)
            .map(|index| format!("__faber_compat_{root}_{index}"))
            .find(|name| !is_occupied(name, &used_targets))
            .expect("unoccupied compatibility module name");
        used_targets.insert(target.clone());
        relocations.insert(root, target);
    }
    relocations
}

fn provider_lookup_keys(provider: &EmitterProvider) -> Vec<String> {
    let mut keys = vec![
        format!("{}:{}", provider.provider, provider.module.join(":")),
        format!("{}:{}", provider.provider, provider.module.join("/")),
    ];
    // The manifest carries the canonical builtin identity, while the carried
    // unit retains the spelling used by the source import.
    if provider.provider == "norma" {
        keys.push(format!("faber:{}", provider.module.join(":")));
        keys.push(format!("faber:{}", provider.module.join("/")));
    }
    keys.push(provider.binding.clone());
    keys
}

pub(crate) fn find_carried_provider<'a>(
    provider_units: &'a BTreeMap<String, LoadedProviderEntry>,
    provider: &EmitterProvider,
) -> Option<&'a LoadedProvider> {
    find_carried_provider_by_keys(provider_units, &provider_lookup_keys(provider))
}

pub(crate) fn find_carried_provider_by_keys<'a>(
    provider_units: &'a BTreeMap<String, LoadedProviderEntry>,
    keys: &[String],
) -> Option<&'a LoadedProvider> {
    for key in keys {
        if let Some(LoadedProviderEntry::Unit(unit)) = provider_units.get(key) {
            return Some(unit.as_ref());
        }
    }
    for entry in provider_units.values() {
        if let LoadedProviderEntry::Unit(unit) = entry
            && let Some(found) = find_carried_provider_by_keys(&unit.nested, keys)
        {
            return Some(found);
        }
    }
    None
}

fn import_binding_symbol_and_def_id(
    hir: &radix_hir::HirModule,
    interner: &radix_lexer::Interner,
    binding_name: &str,
) -> Option<(Symbol, DefId)> {
    hir.items.iter().find_map(|item| {
        let HirItemKind::Import(import) = &item.kind else {
            return None;
        };
        import.items.iter().find_map(|import_item| {
            let binding = import_item.alias.unwrap_or(import_item.name);
            (interner.resolve(binding) == binding_name).then_some((binding, import_item.def_id))
        })
    })
}

fn deprecated_io_console_binding(
    resolver: &radix_hir_fhir::artifact::ResolverSnapshot,
    interner: &radix_lexer::Interner,
) -> Option<(Symbol, DefId)> {
    let sym = interner.lookup(CONSOLE_DEPRECATED_NAMESPACE)?;
    let def_id = resolver
        .module_bindings
        .iter()
        .find_map(|(def_id, binding_sym)| (*binding_sym == sym).then_some(*def_id))?;
    Some((sym, def_id))
}

fn register_provider_type_paths(
    binding: Symbol,
    module_segments: &[String],
    interner: &radix_lexer::Interner,
    bridge: &ResolverSnapshotBridge<'_>,
    info: &mut ImportedNamespaceInfo<'_>,
) {
    let variants_by_enum: FxHashMap<DefId, Vec<_>> = {
        let mut map: FxHashMap<DefId, Vec<_>> = FxHashMap::default();
        for variant in bridge.imported_file_enum_variants(binding) {
            map.entry(variant.enum_def).or_default().push(variant);
        }
        map
    };
    for export in bridge.imported_file_type_exports(binding) {
        let mut path = String::from("crate");
        for segment in module_segments {
            path.push_str("::");
            path.push_str(segment);
        }
        path.push_str("::");
        let member =
            interner.resolve(bridge.namespace_file_canonical_export_name(binding, export.member));
        path.push_str(&crate::import_params::rust_nominal_export_path(member));
        if let Some(variants) = variants_by_enum.get(&export.def_id) {
            for variant in variants {
                let variant_name = interner.resolve(variant.name);
                info.type_paths
                    .insert(variant.variant_def, format!("{path}::{variant_name}"));
                let commune_fields: Vec<Symbol> =
                    variant.commune_fields.iter().map(|f| f.name).collect();
                info.enum_variants.insert(
                    variant.variant_def,
                    ImportedEnumVariantInfo {
                        enum_def: export.def_id,
                        fields: variant
                            .commune_fields
                            .iter()
                            .chain(variant.fields.iter())
                            .map(|f| f.name)
                            .collect(),
                        field_types: variant
                            .commune_fields
                            .iter()
                            .chain(variant.fields.iter())
                            .map(|f| f.ty)
                            .collect(),
                        commune_fields,
                    },
                );
            }
        }
        info.type_paths.insert(export.def_id, path);
    }
}

fn function_contains_direct_ad(func: &HirFunction) -> bool {
    struct Visitor {
        found: bool,
    }

    impl HirVisitor for Visitor {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Route { .. }) {
                self.found = true;
            }
            walk_expr(self, expr);
        }
    }

    let Some(body) = &func.body else {
        return false;
    };
    let mut visitor = Visitor { found: false };
    visitor.visit_block(body);
    visitor.found
}

#[allow(clippy::too_many_arguments)]
fn extend_provider_namespaces_for_unit(
    module: &EmitterModule,
    hir: &radix_hir::HirModule,
    resolver: &radix_hir_fhir::artifact::ResolverSnapshot,
    interner: &radix_lexer::Interner,
    provider_units: &BTreeMap<String, LoadedProviderEntry>,
    entry_types: &mut radix_types::TypeTable,
    bridge: &ResolverSnapshotBridge<'_>,
    relocations: &NormaModuleRelocations,
    info: &mut ImportedNamespaceInfo<'_>,
) {
    for provider_spec in &module.providers {
        let module_segments = provider_module_segments(provider_spec, relocations);
        let carried = find_carried_provider(provider_units, provider_spec);
        let direct = import_binding_symbol_and_def_id(hir, interner, &provider_spec.binding)
            .or_else(|| {
                (provider_spec.binding == CONSOLE_IMPORT)
                    .then(|| deprecated_io_console_binding(resolver, interner))
                    .flatten()
            });

        let Some((binding_sym, namespace_def_id)) = direct else {
            if let Some(binding_sym) = interner.lookup(&provider_spec.binding) {
                register_provider_type_paths(binding_sym, &module_segments, interner, bridge, info);
                if let Some(carried) = carried {
                    crate::carried_nominals::collect_carried_provider_nominals_and_defaults_recursive(
                        interner,
                        resolver,
                        binding_sym,
                        carried,
                        Some(&module_segments),
                        &|nested_key, _, _| {
                            Some(nested_provider_module_segments(nested_key, relocations))
                        },
                        entry_types,
                        &mut info.imported_nominals,
                        &mut info.struct_field_defaults,
                        &mut info.type_paths,
                        &mut info.enum_variants,
                    );
                    let nominal_defs = collect_sibling_nominal_def_map(
                        interner,
                        bridge,
                        binding_sym,
                        &carried.artifact.hir,
                        &carried.interner,
                    );
                    collect_sibling_struct_methods(
                        interner,
                        bridge,
                        binding_sym,
                        &carried.artifact.hir,
                        &carried.interner,
                        &carried.types,
                        entry_types,
                        &nominal_defs,
                        &mut info.struct_methods,
                        &mut info.failable_method_defs,
                        &mut info.async_method_defs,
                        &mut info.method_return_types,
                        &mut info.method_err_types,
                        &mut info.method_params,
                    );
                    collect_sibling_mut_self_methods(
                        interner,
                        bridge,
                        binding_sym,
                        &carried.artifact.hir,
                        &carried.interner,
                        &carried.types,
                        &mut info.mut_self_method_defs,
                    );
                }
            }
            continue;
        };

        info.modules
            .insert(namespace_def_id, module_segments.clone());
        for surface_sym in bridge.namespace_file_export_names(binding_sym) {
            if provider_spec.binding == CONSOLE_IMPORT {
                info.exports
                    .entry(namespace_def_id)
                    .or_default()
                    .insert(interner.resolve(surface_sym).to_owned());
            }
            let canonical_sym =
                bridge.namespace_file_canonical_export_name(binding_sym, surface_sym);
            let surface = interner.resolve(surface_sym);
            let canonical = interner.resolve(canonical_sym);
            if surface != canonical {
                info.canonical_members
                    .entry(namespace_def_id)
                    .or_default()
                    .insert(surface.to_owned(), canonical.to_owned());
            }
        }
        if let Some(carried) = carried {
            crate::carried_nominals::collect_carried_provider_nominals_and_defaults_recursive(
                interner,
                resolver,
                binding_sym,
                carried,
                Some(&module_segments),
                &|nested_key, _, _| Some(nested_provider_module_segments(nested_key, relocations)),
                entry_types,
                &mut info.imported_nominals,
                &mut info.struct_field_defaults,
                &mut info.type_paths,
                &mut info.enum_variants,
            );
            // The installed file interface already expresses transitive
            // nominal errors in the consumer's type table. Remapping only
            // the provider's own declarations cannot resolve a third
            // module's error type and can alias an unrelated consumer def.
            let interface_errors =
                crate::import_params::file_interface_error_types(bridge, interner, binding_sym);
            let nominal_defs = collect_sibling_nominal_def_map(
                interner,
                bridge,
                binding_sym,
                &carried.artifact.hir,
                &carried.interner,
            );
            info.specialized_nominals
                .extend(crate::import_params::specialized_sibling_nominals(
                    &carried.artifact.hir,
                    &nominal_defs,
                ));
            collect_sibling_struct_methods(
                interner,
                bridge,
                binding_sym,
                &carried.artifact.hir,
                &carried.interner,
                &carried.types,
                entry_types,
                &nominal_defs,
                &mut info.struct_methods,
                &mut info.failable_method_defs,
                &mut info.async_method_defs,
                &mut info.method_return_types,
                &mut info.method_err_types,
                &mut info.method_params,
            );
            collect_sibling_mut_self_methods(
                interner,
                bridge,
                binding_sym,
                &carried.artifact.hir,
                &carried.interner,
                &carried.types,
                &mut info.mut_self_method_defs,
            );
            let failable_names =
                crate::provider_failable_export_names(&carried.artifact.hir, &carried.interner);
            for item in &carried.artifact.hir.items {
                let HirItemKind::Function(func) = &item.kind else {
                    continue;
                };
                let name = carried.interner.resolve(func.name).to_owned();
                info.function_params.insert(
                    (namespace_def_id, name.clone()),
                    remap_function_param_info(
                        func,
                        entry_types,
                        &carried.types,
                        &carried.interner,
                        interner,
                        &nominal_defs,
                    ),
                );
                info.function_effects.insert(
                    (namespace_def_id, name.clone()),
                    ImportedNamespaceFunctionEffects {
                        policy_specialized: crate::module::is_policy_specialized(func),
                        is_failable: failable_names.contains(&name)
                            || function_contains_direct_ad(func),
                        is_async: func.is_async,
                        ret_ty: func.ret_ty.map(|ty| {
                            remap_type_id_with_nominal_defs(
                                ty,
                                &carried.types,
                                entry_types,
                                &nominal_defs,
                                &carried.interner,
                                interner,
                            )
                        }),
                        err_ty: provider_error_type(&interface_errors, &name, || {
                            func.err_ty.map(|ty| {
                                remap_type_id_with_nominal_defs(
                                    ty,
                                    &carried.types,
                                    entry_types,
                                    &nominal_defs,
                                    &carried.interner,
                                    interner,
                                )
                            })
                        }),
                    },
                );
            }
        }
        register_provider_type_paths(binding_sym, &module_segments, interner, bridge, info);
    }
}

/// Prefer the consumer's installed interface over a provider-local remap.
pub(crate) fn provider_error_type(
    interface_errors: &FxHashMap<String, radix_types::TypeId>,
    name: &str,
    remap: impl FnOnce() -> Option<radix_types::TypeId>,
) -> Option<radix_types::TypeId> {
    interface_errors.get(name).copied().or_else(remap)
}

pub(crate) fn provider_generates_rust_module(provider: &LoadedProvider) -> bool {
    provider.artifact.hir.items.iter().any(|item| {
        matches!(
            item.kind,
            HirItemKind::Function(_)
                | HirItemKind::Struct(_)
                | HirItemKind::Enum(_)
                | HirItemKind::TypeAlias(_)
                | HirItemKind::Constant(_)
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_package_provider_modules(
    package: &EmitterPackage,
    slots: &[Option<LoadedUnit>],
    relocations: &NormaModuleRelocations,
    field_name_policy: RustFieldNamePolicy,
    options: &EmitOptions,
    emitted_tensor_policy_providers: &mut FxHashSet<String>,
    module_tree: &mut ModuleNode,
    external_plan: &external_norma::Plan,
    provider_shared_collections: &BTreeMap<Vec<String>, bool>,
) -> Result<(), CodegenError> {
    let mut seen_segments: BTreeSet<Vec<String>> = BTreeSet::new();

    for (idx, module) in package.modules.iter().enumerate() {
        let Some(unit) = slots.get(idx).and_then(Option::as_ref) else {
            continue;
        };
        for provider_spec in &module.providers {
            let segments = provider_module_segments(provider_spec, relocations);
            if segments.is_empty() || !seen_segments.insert(segments.clone()) {
                continue;
            }
            let Some(carried) = find_carried_provider(&unit.provider_units, provider_spec) else {
                continue;
            };
            emit_carried_provider_recursive(
                carried,
                &segments,
                relocations,
                field_name_policy,
                options,
                &unit.display_tokens,
                emitted_tensor_policy_providers,
                &mut seen_segments,
                module_tree,
                external_plan,
                provider_shared_collections,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_carried_provider_recursive(
    provider: &LoadedProvider,
    segments: &[String],
    relocations: &NormaModuleRelocations,
    field_name_policy: RustFieldNamePolicy,
    options: &EmitOptions,
    display_tokens: &radix_runtime_contract::display_tokens::DisplayTokens,
    emitted_tensor_policy_providers: &mut FxHashSet<String>,
    seen_segments: &mut BTreeSet<Vec<String>>,
    module_tree: &mut ModuleNode,
    external_plan: &external_norma::Plan,
    provider_shared_collections: &BTreeMap<Vec<String>, bool>,
) -> Result<(), CodegenError> {
    // Emit nested carried providers first if they generate Rust modules.
    for (nested_key, entry) in &provider.nested {
        let LoadedProviderEntry::Unit(nested) = entry else {
            continue;
        };
        let nested_segments = nested_provider_module_segments(nested_key, relocations);
        if nested_segments.is_empty() || !seen_segments.insert(nested_segments.clone()) {
            continue;
        }
        emit_carried_provider_recursive(
            nested,
            &nested_segments,
            relocations,
            field_name_policy,
            options,
            display_tokens,
            emitted_tensor_policy_providers,
            seen_segments,
            module_tree,
            external_plan,
            provider_shared_collections,
        )?;
    }

    if let Some(canonical) = external_plan.get(segments) {
        module_tree.insert(
            segments,
            format!("pub use faber_gen_norma::{}::*;\n", canonical.join("::")),
        );
        return Ok(());
    }

    if !provider_generates_rust_module(provider) {
        return Ok(());
    }

    let hir = &provider.artifact.hir;
    let mut types = enrich_provider_contract_roles(provider);
    let mut namespace_info = file_namespaces(
        &provider.artifact.resolver,
        &provider.interner,
        hir,
        &provider.nested,
        &mut types,
    );
    rewrite_nested_provider_namespaces(
        hir,
        &provider.interner,
        &provider.nested,
        relocations,
        &mut namespace_info,
    );
    let callback_identities = imported_tensor_edge_policy_callback_identities(
        &provider.artifact.resolver,
        &provider.interner,
    );
    let generated_module = segments.join("::");
    let mut policy_identity_codegen = RustCodegen::new_with_types(hir, &provider.interner, &types);
    policy_identity_codegen.set_imported_namespace_type_paths(namespace_info.type_paths.clone());
    let mut provider_emit_rows = Vec::new();
    for provider_impl in &provider.tensor_edge_policies.provider_impls {
        let Some(key) = policy_identity_codegen.tensor_edge_policy_provider_key(
            provider_impl,
            &types,
            Some(&generated_module),
        )?
        else {
            continue;
        };
        if emitted_tensor_policy_providers.insert(key) {
            provider_emit_rows.push(*provider_impl);
        }
    }
    let shape_obligations = map_shape_obligations(&provider.shape_obligations);
    let provider_hir = hir.without_unavailable_declarations(&provider.interner);
    let console_sinks = rust_console_sinks(
        &provider.artifact.resolver,
        &provider.interner,
        &provider_hir,
    );
    let libraries = LibraryRegistry::default();
    let borrow_codegen = RustCodegen::new_with_library_registry_test_selection_and_types(
        &provider_hir,
        &provider.interner,
        &libraries,
        None,
        Some(&types),
    );
    let borrow_plan = borrow_codegen.infer_inlined_library_borrow_plan(&types);

    let shared_collections = provider_shared_collections
        .get(segments)
        .copied()
        .unwrap_or(false);
    let module_out = crate::module::generate_with_package_shared_collections(
        ModuleGenerationRequest {
            hir: &provider_hir,
            types: &types,
            interner: &provider.interner,
            libraries: &libraries,
            test_selection: options.test_selection.clone(),
            host_worker_count: options.host_worker_count,
            function_facts: None,
            returned_borrow_origins: None,
            shape_obligations: Some(&shape_obligations),
            tensor_edge_policies: Some(&provider.tensor_edge_policies),
            tensor_edge_policy_provider_impls_to_emit: Some(&provider_emit_rows),
            tensor_edge_policy_callback_identities: &callback_identities,
            module_mode: true,
            package_borrow_plan: Some(&borrow_plan),
            cli_program: None,
            imported_function_params: None,
            imported_namespace_info: Some(namespace_info),
            gpu_builtins: &[],
            field_name_policy,
            static_route_table: None,
            display_tokens: Some(display_tokens.clone()),
            console_sinks,
        },
        shared_collections,
    )?;

    module_tree.insert(segments, module_out.code);
    Ok(())
}

pub(crate) fn nested_provider_module_segments(
    nested_key: &str,
    relocations: &NormaModuleRelocations,
) -> Vec<String> {
    let (owner, rest) = nested_key.split_once(':').unwrap_or(("", nested_key));
    let mut segments: Vec<String> = rest
        .split([':', '/'])
        .filter(|part| !part.is_empty())
        .map(|part| part.replace('-', "_"))
        .collect();
    if canonical_provider(owner) == "norma"
        && let Some(first) = segments.first_mut()
        && let Some(relocated) = relocations.get(first.as_str())
    {
        *first = relocated.clone();
    }
    segments
}

/// Align nested provider import paths with the `pub mod` tree built by
/// `emit_carried_provider_recursive` (e.g. `norma:json/solve` imported as
/// `parser` resolves to `crate::json::solve`, not `crate::parser`).
fn rewrite_nested_provider_namespaces(
    hir: &radix_hir::HirModule,
    interner: &radix_lexer::Interner,
    nested: &BTreeMap<String, LoadedProviderEntry>,
    relocations: &NormaModuleRelocations,
    info: &mut ImportedNamespaceInfo<'_>,
) {
    let present: BTreeSet<String> = nested
        .iter()
        .filter_map(|(key, entry)| {
            matches!(entry, LoadedProviderEntry::Unit(_)).then(|| key.clone())
        })
        .collect();
    rewrite_nested_provider_namespaces_for_keys(hir, interner, &present, relocations, info);
}

pub(crate) fn rewrite_nested_provider_namespaces_for_keys(
    hir: &radix_hir::HirModule,
    interner: &radix_lexer::Interner,
    present_keys: &BTreeSet<String>,
    relocations: &NormaModuleRelocations,
    info: &mut ImportedNamespaceInfo<'_>,
) {
    let mut rewrites = Vec::new();
    for item in &hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.selective {
            continue;
        }
        let import_path = interner.resolve(import.path);
        if !present_keys.contains(import_path) {
            continue;
        }
        let nested_segments = nested_provider_module_segments(import_path, relocations);
        if nested_segments.is_empty() {
            continue;
        }
        let new_prefix = format!("crate::{}::", nested_segments.join("::"));
        for import_item in &import.items {
            let Some(old_segments) = info
                .modules
                .insert(import_item.def_id, nested_segments.clone())
            else {
                continue;
            };
            let old_prefix = format!("crate::{}::", old_segments.join("::"));
            if old_prefix == new_prefix {
                continue;
            }
            rewrites.push((old_prefix, new_prefix.clone()));
        }
    }
    // Match against each original path only once: a replacement can itself
    // start with another import's old prefix (e.g. `wire` -> `ir::wire` while
    // `ir` -> `lir::ir`). Chaining those rewrites changes module ownership.
    for path in info.type_paths.values_mut() {
        let replacement = rewrites
            .iter()
            .filter_map(|(old, new)| {
                path.strip_prefix(old.as_str())
                    .map(|rest| (old.len(), new, rest))
            })
            .max_by_key(|(len, _, _)| *len)
            .map(|(_, new, rest)| format!("{new}{rest}"));
        if let Some(replacement) = replacement {
            *path = replacement;
        }
    }
}

fn exported_names_for_unit(unit: &LoadedUnit) -> Vec<String> {
    let mut names = Vec::new();
    for item in &unit.artifact.hir.items {
        let sym = match &item.kind {
            HirItemKind::Function(f) => Some(f.name),
            HirItemKind::Struct(s) => Some(s.name),
            HirItemKind::Enum(e) => Some(e.name),
            HirItemKind::Interface(i) => Some(i.name),
            HirItemKind::Constant(c) => Some(c.name),
            HirItemKind::TypeAlias(t) => Some(t.name),
            HirItemKind::Import(_) | HirItemKind::Schema(_) | HirItemKind::Space(_) => None,
        };
        if let Some(sym) = sym {
            names.push(unit.interner.resolve(sym).to_owned());
        }
    }
    names
}

pub(crate) fn find_local_import_edge<'a>(
    module: &'a EmitterModule,
    import: &radix_hir::HirImport,
    interner: &radix_lexer::Interner,
) -> Option<&'a EmitterImport> {
    if import.target.is_some() {
        return None;
    }
    let import_path = interner.resolve(import.path);
    module
        .imports
        .iter()
        .find(|edge| {
            edge.binding == import_path
                || (!import.selective
                    && import.items.iter().any(|entry| {
                        interner.resolve(entry.alias.unwrap_or(entry.name)) == edge.binding
                    }))
        })
        .or_else(|| {
            let import_key = local_import_module_key(import_path);
            module
                .imports
                .iter()
                .find(|edge| local_import_module_key(&edge.binding) == import_key)
        })
}

fn build_siblings_for_unit<'a>(
    unit_idx: usize,
    unit: &LoadedUnit,
    package: &EmitterPackage,
    slots: &'a [Option<LoadedUnit>],
    source_to_index: &FxHashMap<&str, usize>,
) -> Vec<SiblingModuleExports<'a>> {
    let module = &package.modules[unit_idx];
    let mut siblings = Vec::new();
    let mut seen_keys = FxHashSet::default();
    let mut visited_targets = FxHashSet::default();
    visited_targets.insert(unit_idx);

    let mut queue: VecDeque<(usize, Option<String>)> = VecDeque::new();

    // Direct local imports from this unit's HIR + EmitterModule::imports edges.
    for item in &unit.artifact.hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let import_path = unit.interner.resolve(import.path);
        let Some(edge) = find_local_import_edge(module, import, &unit.interner) else {
            continue;
        };
        let Some(&target_idx) = source_to_index.get(edge.source.as_str()) else {
            continue;
        };
        let Some(target_unit) = slots.get(target_idx).and_then(Option::as_ref) else {
            continue;
        };
        let module_key = local_import_module_key(import_path);
        if seen_keys.insert(module_key.clone()) {
            siblings.push(SiblingModuleExports {
                module_key,
                module_path: package.modules[target_idx].segments.clone(),
                hir: &target_unit.artifact.hir,
                interner: &target_unit.interner,
                types: &target_unit.types,
                failable_defs: Some(&target_unit.failable_facts.failable),
                exports: exported_names_for_unit(target_unit),
                producer_binding: None,
            });
        }
        if visited_targets.insert(target_idx) {
            queue.push_back((target_idx, None));
        }
    }

    // Transitive local imports reachable through direct siblings (for types
    // mentioned in sibling signatures without a direct HIR import in `unit`).
    while let Some((current_idx, _)) = queue.pop_front() {
        for edge in &package.modules[current_idx].imports {
            let Some(&next_idx) = source_to_index.get(edge.source.as_str()) else {
                continue;
            };
            if !visited_targets.insert(next_idx) {
                continue;
            }
            let Some(target_unit) = slots.get(next_idx).and_then(Option::as_ref) else {
                continue;
            };
            let module_key = local_import_module_key(&edge.binding);
            if seen_keys.insert(module_key.clone()) {
                siblings.push(SiblingModuleExports {
                    module_key,
                    module_path: package.modules[next_idx].segments.clone(),
                    hir: &target_unit.artifact.hir,
                    interner: &target_unit.interner,
                    types: &target_unit.types,
                    failable_defs: Some(&target_unit.failable_facts.failable),
                    exports: exported_names_for_unit(target_unit),
                    producer_binding: Some(edge.binding.clone()),
                });
            }
            queue.push_back((next_idx, Some(edge.binding.clone())));
        }
    }

    siblings
}

fn collect_package_static_routes(
    package: &EmitterPackage,
    units: &[LoadedUnit],
) -> Vec<StaticRouteEntry> {
    let mut routes = Vec::new();
    let mut seen_routes = BTreeSet::new();
    for (idx, module) in package.modules.iter().enumerate() {
        let unit = &units[idx];
        let is_entry = package.entry.as_deref() == Some(module.source.as_str());
        let codegen = RustCodegen::new_with_types(&unit.artifact.hir, &unit.interner, &unit.types);
        for mut entry in ad_serve::local_route_entries(&codegen, &unit.artifact.hir) {
            if !is_entry && !module.segments.is_empty() {
                entry.adapter_path = format!(
                    "crate::{}::{}",
                    module.segments.join("::"),
                    entry.adapter_path
                );
            }
            if seen_routes.insert(entry.route.clone()) {
                routes.push(entry);
            }
        }
    }
    routes.sort_by(|a, b| a.route.cmp(&b.route));
    routes
}

fn compute_package_borrow_plans(
    package: &EmitterPackage,
    units: &[LoadedUnit],
    source_to_index: &FxHashMap<&str, usize>,
    bootstrap: bool,
) -> BTreeMap<Vec<String>, ParamBorrowPlan> {
    let mut plans: BTreeMap<Vec<String>, ParamBorrowPlan> = package
        .modules
        .iter()
        .enumerate()
        .map(|(idx, module)| {
            let unit = &units[idx];
            let codegen = RustCodegen::new_with_library_registry_test_selection_and_types(
                &unit.artifact.hir,
                &unit.interner,
                &unit.artifact.libraries,
                None,
                Some(&unit.types),
            );
            (
                module.segments.clone(),
                codegen.package_borrow_plan_for(&unit.types, bootstrap),
            )
        })
        .collect();

    // Exclude any sibling function used as a first-class callable value by an importer.
    for (idx, module) in package.modules.iter().enumerate() {
        let unit = &units[idx];
        let mut uses = ImportedValueUses::default();
        uses.visit_program(&unit.artifact.hir);
        for item in &unit.artifact.hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            let Some(edge) = find_local_import_edge(module, import, &unit.interner) else {
                continue;
            };
            let Some(&target_idx) = source_to_index.get(edge.source.as_str()) else {
                continue;
            };
            let Some(plan) = plans.get_mut(&package.modules[target_idx].segments) else {
                continue;
            };
            for binding in &import.items {
                let Some(members) = uses.as_value.get(&binding.def_id) else {
                    continue;
                };
                for member in members {
                    if let Some(member) = member {
                        plan.exclude_function(unit.interner.resolve(*member));
                    } else if import.selective {
                        plan.exclude_function(unit.interner.resolve(binding.name));
                    } else {
                        *plan = ParamBorrowPlan::default();
                    }
                }
            }
        }
    }

    plans
}

#[derive(Default)]
struct ImportedValueUses {
    direct: FxHashSet<HirId>,
    as_value: FxHashMap<DefId, Vec<Option<Symbol>>>,
}

impl HirVisitor for ImportedValueUses {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Call(callee, ..) => {
                self.direct.insert(callee.id);
                if let HirExpressionKind::Field(receiver, _) = &callee.kind {
                    self.direct.insert(receiver.id);
                }
            }
            HirExpressionKind::MethodCall(receiver, ..) => {
                self.direct.insert(receiver.id);
            }
            HirExpressionKind::Field(receiver, member) if !self.direct.contains(&expr.id) => {
                if let HirExpressionKind::Path(def_id) = receiver.kind {
                    self.direct.insert(receiver.id);
                    self.as_value.entry(def_id).or_default().push(Some(*member));
                }
            }
            HirExpressionKind::Path(def_id) if !self.direct.contains(&expr.id) => {
                self.as_value.entry(*def_id).or_default().push(None);
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

fn apply_package_borrow_plans(
    unit: &LoadedUnit,
    siblings: &[SiblingModuleExports<'_>],
    plans: &BTreeMap<Vec<String>, ParamBorrowPlan>,
    params: &mut ImportedFunctionParams<'_>,
    namespaces: &mut ImportedNamespaceInfo<'_>,
) {
    for item in &unit.artifact.hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let key = local_import_module_key(unit.interner.resolve(import.path));
        let Some(plan) = siblings
            .iter()
            .find(|sibling| sibling.module_key == key)
            .and_then(|sibling| plans.get(&sibling.module_path))
        else {
            continue;
        };
        for binding in &import.items {
            let name = unit.interner.resolve(binding.name);
            if let Some(imported) = params.get_mut(&binding.def_id) {
                plan.apply_imported_params(name, imported);
            }
            for ((namespace, member), imported) in &mut namespaces.function_params {
                if *namespace == binding.def_id {
                    plan.apply_imported_params(member, imported);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_carried_package_sibling_nominals(
    unit_idx: usize,
    package: &EmitterPackage,
    hir: &radix_hir::HirModule,
    resolver: &radix_hir_fhir::artifact::ResolverSnapshot,
    interner: &radix_lexer::Interner,
    slots: &[Option<LoadedUnit>],
    source_to_index: &FxHashMap<&str, usize>,
    siblings: &[SiblingModuleExports<'_>],
    relocations: &NormaModuleRelocations,
    entry_types: &mut radix_types::TypeTable,
    imported_nominals: &mut FxHashMap<DefId, crate::carried_nominals::ImportedNominalDeclaration>,
    struct_field_defaults: &mut FxHashMap<
        DefId,
        Vec<crate::carried_defaults::CarriedStructFieldDefault>,
    >,
) {
    let module = &package.modules[unit_idx];
    let iface_for_binding = |binding: Symbol| {
        resolver
            .file_interfaces
            .iter()
            .find(|(ns, _)| *ns == binding)
            .map(|(_, iface)| iface)
    };
    let consumer_iface_for_source =
        |target_idx: usize| -> Option<&radix_hir_fhir::artifact::FileInterfaceSnapshot> {
            let target_source = package.modules[target_idx].source.as_str();
            for item in &hir.items {
                let HirItemKind::Import(import) = &item.kind else {
                    continue;
                };
                let Some(edge) = find_local_import_edge(module, import, interner) else {
                    continue;
                };
                if source_to_index.get(edge.source.as_str()).copied() != Some(target_idx) {
                    continue;
                }
                if import.selective {
                    if let Some(iface) = iface_for_binding(import.path) {
                        return Some(iface);
                    }
                } else {
                    for entry in &import.items {
                        if let Some(iface) = iface_for_binding(entry.alias.unwrap_or(entry.name)) {
                            return Some(iface);
                        }
                    }
                }
            }
            let target_segments = &package.modules[target_idx].segments;
            siblings
                .iter()
                .filter(|sibling| {
                    sibling.module_path == *target_segments
                        || package.modules.get(target_idx).is_some_and(|m| {
                            m.source == target_source && m.segments == sibling.module_path
                        })
                })
                .find_map(|sibling| {
                    let binding_name = sibling.producer_binding.as_deref()?;
                    let binding = interner.lookup(binding_name)?;
                    iface_for_binding(binding)
                })
        };

    for sibling in siblings {
        let Some(target_idx) = package
            .modules
            .iter()
            .enumerate()
            .find(|(idx, candidate)| *idx != unit_idx && candidate.segments == sibling.module_path)
            .map(|(idx, _)| idx)
        else {
            continue;
        };
        let Some(target_unit) = slots.get(target_idx).and_then(Option::as_ref) else {
            continue;
        };
        let Some(c_iface) = consumer_iface_for_source(target_idx) else {
            continue;
        };
        let mut nominal_defs = crate::carried_nominals::build_provider_nominal_def_map(
            interner,
            resolver,
            c_iface,
            &target_unit.artifact.hir,
            &target_unit.interner,
            &target_unit.artifact.resolver,
        );
        let mut imported_type_paths: FxHashMap<DefId, String> = FxHashMap::default();
        let mut imported_structs = Vec::new();
        let mut imported_enums = Vec::new();
        for edge in &package.modules[target_idx].imports {
            let Some(&dep_idx) = source_to_index.get(edge.source.as_str()) else {
                continue;
            };
            let Some(p_binding) = target_unit.interner.lookup(&edge.binding) else {
                continue;
            };
            let Some((_, p_iface)) = target_unit
                .artifact
                .resolver
                .file_interfaces
                .iter()
                .find(|(ns, _)| *ns == p_binding)
            else {
                continue;
            };
            if let Some(dep_unit) = slots.get(dep_idx).and_then(Option::as_ref) {
                let dep_segments = &package.modules[dep_idx].segments;
                collect_external_exports_for_iface(
                    p_iface,
                    &target_unit.interner,
                    &dep_unit.artifact.hir,
                    &dep_unit.interner,
                    &dep_unit.types,
                    dep_segments,
                    &mut imported_type_paths,
                    &mut imported_structs,
                    &mut imported_enums,
                );
            }
            let Some(dep_c_iface) = consumer_iface_for_source(dep_idx) else {
                continue;
            };
            crate::carried_nominals::map_interface_exports_by_name(
                p_iface,
                &target_unit.interner,
                dep_c_iface,
                interner,
                &mut nominal_defs,
            );
        }
        for provider_spec in &package.modules[target_idx].providers {
            let Some(LoadedProviderEntry::Unit(prov_unit)) =
                target_unit.provider_units.get(&provider_spec.provider)
            else {
                continue;
            };
            let Some(p_binding) = target_unit.interner.lookup(&provider_spec.binding) else {
                continue;
            };
            let Some((_, p_iface)) = target_unit
                .artifact
                .resolver
                .file_interfaces
                .iter()
                .find(|(ns, _)| *ns == p_binding)
            else {
                continue;
            };
            let dep_segments = provider_module_segments(provider_spec, relocations);
            collect_external_exports_for_iface(
                p_iface,
                &target_unit.interner,
                &prov_unit.artifact.hir,
                &prov_unit.interner,
                &prov_unit.types,
                &dep_segments,
                &mut imported_type_paths,
                &mut imported_structs,
                &mut imported_enums,
            );
        }
        crate::carried_nominals::collect_carried_nominal_declarations(
            &target_unit.artifact.hir,
            &target_unit.interner,
            &target_unit.types,
            &nominal_defs,
            entry_types,
            interner,
            imported_nominals,
        );
        let (variant_defs, enum_variants) = crate::carried_defaults::collect_carried_variant_maps(
            &target_unit.artifact.hir,
            &target_unit.interner,
            &nominal_defs,
            resolver,
            interner,
        );
        let external = crate::carried_defaults::build_producer_external_lookup_from_module(
            &target_unit.artifact.hir,
            &target_unit.interner,
            &target_unit.types,
            Some(&package.modules[target_idx].segments),
            &imported_type_paths,
            imported_structs,
            imported_enums,
        );
        crate::carried_defaults::collect_carried_struct_field_defaults(
            &target_unit.artifact.hir,
            &target_unit.interner,
            &target_unit.types,
            &nominal_defs,
            &variant_defs,
            &enum_variants,
            &external,
            entry_types,
            interner,
            struct_field_defaults,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_external_exports_for_iface<'a>(
    iface: &radix_hir_fhir::artifact::FileInterfaceSnapshot,
    consumer_interner: &radix_lexer::Interner,
    dep_hir: &'a radix_hir::HirModule,
    dep_interner: &'a radix_lexer::Interner,
    dep_types: &'a radix_types::TypeTable,
    dep_segments: &[String],
    imported_type_paths: &mut FxHashMap<DefId, String>,
    imported_structs: &mut Vec<(
        DefId,
        &'a radix_hir::HirStruct,
        &'a radix_types::TypeTable,
        &'a radix_lexer::Interner,
        &'a radix_hir::HirModule,
    )>,
    imported_enums: &mut Vec<(DefId, Vec<(DefId, String)>)>,
) {
    let prefix = if dep_segments.is_empty() {
        "crate".to_owned()
    } else {
        format!("crate::{}", dep_segments.join("::"))
    };
    let mut struct_by_name = FxHashMap::default();
    for item in &dep_hir.items {
        if let HirItemKind::Struct(strukt) = &item.kind {
            struct_by_name.insert(dep_interner.resolve(strukt.name), strukt);
        }
    }
    for (member, export) in &iface.exports {
        let canonical = crate::carried_nominals::canonical_export_name(iface, *member);
        let name = consumer_interner.resolve(canonical);
        match export {
            radix_hir_fhir::artifact::FileExportSnapshot::Struct { def_id, .. } => {
                if let Some(strukt) = struct_by_name.get(name) {
                    imported_type_paths.insert(
                        *def_id,
                        format!("{prefix}::{}", crate::ident::rust_ident(name)),
                    );
                    imported_structs.push((*def_id, *strukt, dep_types, dep_interner, dep_hir));
                }
            }
            radix_hir_fhir::artifact::FileExportSnapshot::Enum {
                def_id, variants, ..
            } => {
                imported_type_paths.insert(
                    *def_id,
                    format!("{prefix}::{}", crate::ident::rust_ident(name)),
                );
                let mapped_variants = variants
                    .iter()
                    .map(|v| {
                        (
                            v.def_id,
                            crate::ident::rust_ident(consumer_interner.resolve(v.name))
                                .into_owned(),
                        )
                    })
                    .collect();
                imported_enums.push((*def_id, mapped_variants));
            }
            _ => {}
        }
    }
}

#[cfg(test)]
#[path = "package_omit_local_test.rs"]
mod omit_local_test;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assemble_crate_inserts_modules_after_leading_inner_attributes() {
        let entry = "// header\n#![allow(dead_code)]\n\nfn main() {}\n";
        let mut tree = ModuleNode::default();
        tree.insert(
            &["math".to_owned()],
            "pub fn add(a: i64, b: i64) -> i64 { a + b }".to_owned(),
        );
        let assembled = assemble_crate(entry, &tree.render(0));
        let attr_pos = assembled.find("#![allow(dead_code)]").unwrap();
        let mod_pos = assembled.find("pub mod math {").unwrap();
        let main_pos = assembled.find("fn main()").unwrap();
        assert!(attr_pos < mod_pos && mod_pos < main_pos, "{assembled}");
    }

    #[test]
    fn manifest_field_name_policy_parses_build_table() {
        assert_eq!(
            manifest_field_name_policy(None).unwrap(),
            RustFieldNamePolicy::Preserve
        );
        assert_eq!(
            manifest_field_name_policy(Some("[build]\nrust_field_names = \"snake_case\"\n"))
                .unwrap(),
            RustFieldNamePolicy::SnakeCase
        );
        assert!(
            manifest_field_name_policy(Some("[build]\nrust_field_names = \"bogus\"\n")).is_err()
        );
    }

    #[test]
    fn library_harness_places_crate_allows_before_nested_modules() {
        let mut tree = ModuleNode::default();
        tree.insert(
            &["leaf".to_owned()],
            "pub fn leaf_as_str() -> String { \"fs\".to_string() }".to_owned(),
        );
        let assembled = assemble_crate(LIBRARY_PACKAGE_HARNESS_ENTRY, &tree.render(0));
        let attr_pos = assembled.find("#![allow(").unwrap();
        let mod_pos = assembled.find("pub mod leaf {").unwrap();
        assert!(attr_pos < mod_pos, "{assembled}");
        assert!(assembled.contains("clippy::pedantic"), "{assembled}");
    }

    #[test]
    fn read_confined_file_rejects_parent_escape() {
        let dir = tempfile::tempdir().unwrap();
        let root = fs::canonicalize(dir.path()).unwrap();
        let err = read_confined_file(&root, "../etc/passwd");
        assert!(err.is_err());
    }
}
