//! Carried-provider graph expansion for source-less portable HIR entries.
//!
//! When an IR-only `.fab` entry carries transitive `ProviderUnit`s in its
//! portable HIR artifact, package analysis expands those carried units into
//! synthetic `AnalyzedProgramNode` entries, module-graph edges, and explicit
//! `carried_links` bindings without reading provider source files from disk.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use radix_module::diagnostics::Diagnostic;
use radix_module::driver::{AnalyzedModule, CarriedProviderUnit};
use radix_module::lexer::Interner;

use super::{AnalyzedProgramNode, ModuleGraph, ModuleId};
use crate::discovery::PackageSpec;
use crate::modules::module_segments_for_file;
use crate::paths::normalize_path;
use radix_module::semantic::passes::visibility_annotation::VisibilityTier;

/// Derive a deterministic virtual filesystem path for a carried provider unit.
pub(crate) fn carried_provider_virtual_path(
    parent_path: &Path,
    import_path: &str,
    source_root: &Path,
) -> PathBuf {
    if import_path.starts_with("./") || import_path.starts_with("../") {
        let base = parent_path.parent().unwrap_or(source_root);
        let mut path = base.join(import_path);
        if path.extension().is_none() {
            path.set_extension("fab");
        }
        normalize_path(&path)
    } else {
        let sanitized: String = import_path
            .chars()
            .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
            .collect();
        normalize_path(
            &source_root
                .join(".carried")
                .join(format!("{sanitized}.fab")),
        )
    }
}

/// Collect the explicit top-level export surface of a carried provider HIR unit.
fn carried_provider_export_surface(
    hir: &radix_module::hir::HirModule,
    interner: &Interner,
) -> BTreeMap<String, VisibilityTier> {
    let mut exports = BTreeMap::new();
    for item in &hir.items {
        let Some(tier) =
            radix_module::semantic::passes::visibility_annotation::hir_item_export_tier(
                &item.annotations,
                interner,
            )
        else {
            continue;
        };
        let name = match &item.kind {
            radix_module::hir::HirItemKind::Function(function) => Some(function.name),
            radix_module::hir::HirItemKind::Struct(structure) => Some(structure.name),
            radix_module::hir::HirItemKind::Enum(enum_item) => Some(enum_item.name),
            radix_module::hir::HirItemKind::Interface(interface) => Some(interface.name),
            radix_module::hir::HirItemKind::TypeAlias(alias) => Some(alias.name),
            radix_module::hir::HirItemKind::Constant(constant) => Some(constant.name),
            radix_module::hir::HirItemKind::Space(space) => Some(space.name),
            radix_module::hir::HirItemKind::Schema(_)
            | radix_module::hir::HirItemKind::Import(_) => None,
        };
        if let Some(symbol) = name {
            exports.insert(interner.resolve(symbol).to_owned(), tier);
        }
    }
    exports
}

/// Shared mutable state while recursively expanding carried provider units into
/// package graph nodes and explicit link edges.
pub(crate) struct CarriedExpandCtx<'a> {
    pub(crate) spec: &'a PackageSpec,
    pub(crate) provider_path: Option<fn(&Path, &str, &Path) -> PathBuf>,
    pub(crate) package_name: Option<&'a String>,
    pub(crate) locale_pack: Option<&'a radix_module::locale::LocalePack>,
    pub(crate) nodes: &'a mut BTreeMap<ModuleId, AnalyzedProgramNode>,
    pub(crate) real_nodes: &'a BTreeMap<ModuleId, PathBuf>,
    pub(crate) imports: &'a mut ModuleGraph,
    pub(crate) carried_links: &'a mut BTreeMap<PathBuf, BTreeMap<String, PathBuf>>,
    pub(crate) visited: &'a mut BTreeSet<PathBuf>,
}

/// Recursively expand carried `provider_units` from a loaded portable HIR entry
/// into package graph nodes and explicit link edges without touching disk.
pub(crate) fn expand_carried_provider_nodes(
    ctx: &mut CarriedExpandCtx<'_>,
    parent_id: &ModuleId,
    parent_path: &Path,
    parent_analysis: &AnalyzedModule,
) -> Result<BTreeMap<String, BTreeMap<String, VisibilityTier>>, Vec<Diagnostic>> {
    let mut parent_namespace_exports = BTreeMap::new();
    let mut unit_links = BTreeMap::new();
    use radix_module::semantic::deprecated_io::CONSOLE;
    let edges = parent_analysis
        .hir
        .items
        .iter()
        .filter_map(|item| {
            let radix_module::hir::HirItemKind::Import(import) = &item.kind else {
                return None;
            };
            if import.target.is_some() {
                return None;
            }
            let interner = &parent_analysis.interner;
            let path = interner.resolve(import.path);
            let bindings = if import.selective {
                vec![path]
            } else {
                import
                    .items
                    .iter()
                    .map(|item| interner.resolve(item.alias.unwrap_or(item.name)))
                    .collect()
            };
            Some((path, bindings, true))
        })
        .chain(
            parent_analysis
                .resolver
                .deprecated_io_console(&parent_analysis.interner)
                .map(|_| (CONSOLE, vec![CONSOLE], false)),
        );
    for (import_path, bindings, authored) in edges {
        let Some(carried) = parent_analysis.provider_units.get(import_path) else {
            return Err(vec![
                crate::package_diagnostic_error(format!(
                    "missing carried provider `{import_path}` in portable HIR entry"
                ))
                .with_file(parent_path.display().to_string()),
            ]);
        };
        let mut provider_analysis = match carried.lock_unit() {
            Some(guard) => AnalyzedModule::from_carried_provider(
                &guard,
                parent_analysis.display_tokens.clone(),
            ),
            None => {
                let message = match carried {
                    CarriedProviderUnit::Failed { message } => message.as_str(),
                    CarriedProviderUnit::Unit(_) => "unavailable carried provider unit",
                };
                return Err(vec![
                    crate::package_diagnostic_error(format!(
                        "carried provider `{import_path}` failed: {message}"
                    ))
                    .with_file(parent_path.display().to_string()),
                ]);
            }
        };
        let provider_path = ctx.provider_path.unwrap_or(carried_provider_virtual_path)(
            parent_path,
            import_path,
            &ctx.spec.source_root,
        );
        let mut provider_segments = if ctx.provider_path.is_some() {
            crate::modules::module_segments_for_virtual_file(&ctx.spec.source_root, &provider_path)
        } else {
            module_segments_for_file(
                &ctx.spec.source_root,
                &provider_path,
                None,
                &ctx.spec.templates,
            )
        };
        if provider_segments.is_empty() {
            provider_segments = vec![
                import_path
                    .chars()
                    .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
                    .collect(),
            ];
        }
        let provider_id = if ctx.provider_path.is_some() {
            ModuleId {
                package: parent_id.package.clone(),
                segments: provider_segments.clone(),
            }
        } else {
            ModuleId::for_spec(ctx.spec, provider_segments.clone())
        };
        if let Some(real_path) = ctx.real_nodes.get(&provider_id) {
            return Err(vec![
                crate::package_diagnostic_error(format!(
                    "carried provider `{import_path}` collides with package module `{}`",
                    real_path.display()
                ))
                .with_file(parent_path.display().to_string())
                .with_arg("issue", "carried_provider_module_collision"),
            ]);
        }
        let provider_export_surface =
            carried_provider_export_surface(&provider_analysis.hir, &provider_analysis.interner);
        for binding in &bindings {
            unit_links.insert((*binding).to_owned(), provider_path.clone());
            if authored {
                parent_namespace_exports
                    .insert((*binding).to_owned(), provider_export_surface.clone());
            }
            ctx.imports.insert_local(
                parent_id.clone(),
                (*binding).to_owned(),
                provider_id.clone(),
            );
        }
        if ctx.visited.insert(provider_path.clone()) {
            let nested_exports = expand_carried_provider_nodes(
                ctx,
                &provider_id,
                &provider_path,
                &provider_analysis,
            )?;
            let provider_export_names: Vec<String> =
                provider_export_surface.keys().cloned().collect();
            // Virtual paths are graph addresses, not nominal identities. Provider-form edges
            // already carry the actual module identity in the consumer's file interface.
            let identity = if authored {
                bindings
                    .iter()
                    .copied()
                    .chain(std::iter::once(import_path))
                    .find_map(|name| {
                        parent_analysis
                            .interner
                            .lookup(name)
                            .and_then(|binding| {
                                parent_analysis.resolver.namespace_file_identity(binding)
                            })
                            .cloned()
                    })
            } else {
                parent_analysis
                    .interner
                    .lookup(radix_module::semantic::deprecated_io::CONSOLE_NAMESPACE)
                    .and_then(|binding| parent_analysis.resolver.namespace_file_identity(binding))
                    .cloned()
            }
            .or_else(|| {
                import_path.split_once(':').map(|(provider, module)| {
                    let canonical_provider = if provider == "faber" {
                        "norma"
                    } else {
                        provider
                    };
                    radix_module::file_interface::InterfaceLibraryIdentity {
                        provider: canonical_provider.to_owned(),
                        package: None,
                        module_path: module.split('/').map(str::to_owned).collect(),
                    }
                })
            });
            let export_identity = if let Some(identity) = identity {
                provider_analysis.module_identity = Some(identity.clone());
                crate::file_interface::ExportIdentityContext {
                    provider: identity.provider,
                    package: identity.package,
                    module_path: identity.module_path,
                }
            } else {
                crate::file_interface::ExportIdentityContext {
                    provider: "package".to_owned(),
                    package: ctx.package_name.cloned(),
                    module_path: provider_segments.clone(),
                }
            };
            let provider_interface = crate::file_interface::extract_file_interface_with_identity(
                &provider_analysis,
                &provider_export_names,
                &provider_path.display().to_string(),
                Some(&export_identity),
            )
            .map_err(|diag| vec![diag])?;
            ctx.nodes.insert(
                provider_id,
                AnalyzedProgramNode {
                    path: provider_path,
                    module_segments: provider_segments,
                    is_entry: false,
                    analysis: provider_analysis,
                    file_interface: provider_interface,
                    export_names: provider_export_names,
                    namespace_exports: nested_exports,
                    portable_hir_import_digests: None,
                    expanded_library_imports: Vec::new(),
                    locale_pack: ctx.locale_pack.cloned(),
                },
            );
        }
    }
    ctx.carried_links
        .insert(parent_path.to_path_buf(), unit_links);
    Ok(parent_namespace_exports)
}

/// Recreate the carried import edges of one reconstructed single-file entry.
/// This probe expects a fresh graph, without any ambient source discovery.
///
/// # Errors
/// Rejects missing or ambiguous entry units and unresolved provider links.
#[doc(hidden)]
pub fn link_snapshot_entry(graph: &mut super::AnalyzedProgram) -> Result<(), Vec<Diagnostic>> {
    let Some(id) = graph
        .entry
        .clone()
        .filter(|id| graph.nodes.len() == 1 && graph.nodes.contains_key(id))
    else {
        return Err(vec![crate::package_diagnostic_error(
            "expected one loaded entry",
        )]);
    };
    let mut node = graph.nodes.remove(&id).unwrap();
    let mut edges = BTreeMap::new();
    node.namespace_exports = expand_carried_provider_nodes(
        &mut CarriedExpandCtx {
            spec: &graph.spec,
            provider_path: None,
            package_name: None,
            locale_pack: node.locale_pack.as_ref(),
            nodes: &mut graph.nodes,
            real_nodes: &BTreeMap::from([(id.clone(), node.path.clone())]),
            imports: &mut graph.imports,
            carried_links: &mut edges,
            visited: &mut BTreeSet::from([node.path.clone()]),
        },
        &id,
        &node.path,
        &node.analysis,
    )?;
    graph.nodes.insert(id, node);
    graph.carried_links = Some(edges);
    graph.routes = crate::route_table::local_route_table(
        graph
            .nodes
            .values()
            .map(|n| (n.path.as_path(), &n.analysis)),
        None,
    )?;
    Ok(())
}

#[cfg(test)]
#[path = "analyze_carried_test.rs"]
mod analyze_carried_test;
