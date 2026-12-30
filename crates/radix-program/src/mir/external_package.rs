//! Capture validated package MIR while each unit still owns its original arenas.

use super::*;
use radix_module::file_interface::InterfaceLibraryIdentity;
use std::collections::BTreeSet;

/// Arena-bearing MIR for the local graph and its linked provider closure.
pub struct ExternalMirPackage {
    /// Local documents keyed by the analyzed module's source path.
    pub modules: BTreeMap<PathBuf, ExternalMirUnit>,
    /// Provider documents keyed by their compiler-internal path (not a wire identity).
    pub providers: BTreeMap<PathBuf, ExternalMirProvider>,
    /// Non-error diagnostics produced during MIR preparation.
    pub diagnostics: Vec<Diagnostic>,
}

/// A source-backed provider module, identified by its import coordinates.
pub struct ExternalMirProvider {
    pub provider: String,
    pub segments: Vec<String>,
    pub unit: ExternalMirUnit,
}

/// One independently decodable MIR document and its cross-document call edges.
pub struct ExternalMirUnit {
    pub text: String,
    /// Caller-arena definition to the owning unit and body. Ordinary local definitions and
    /// runtime/foreign calls keep their meaning in the document's validation context.
    pub links: BTreeMap<u32, ExternalMirLink>,
    /// Local imported nominal/variant definitions to their defining unit and source ID.
    pub nominals: BTreeMap<u32, ExternalMirNominal>,
}

/// A package link resolved without equating definitions or arena handles from different units.
pub struct ExternalMirLink {
    pub path: PathBuf,
    pub definition: u32,
    pub function: u32,
}

/// Identity of a nominal or variant in the document that declares it.
pub struct ExternalMirNominal {
    pub path: PathBuf,
    pub definition: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct NominalKey {
    home: InterfaceLibraryIdentity,
    kind: InterfaceNominalKind,
    name: String,
    variant: Option<String>,
}

#[derive(Default)]
struct NominalIdentities {
    declared: HashMap<DefId, NominalKey>,
    imported: HashMap<DefId, NominalKey>,
}

impl NominalIdentities {
    fn capture(analysis: &AnalyzedModule) -> Self {
        let mut identities = Self::default();
        if let Some(home) = &analysis.module_identity {
            for item in &analysis.hir.items {
                let (kind, name) = match &item.kind {
                    HirItemKind::Struct(item) => (InterfaceNominalKind::Struct, item.name),
                    HirItemKind::Enum(item) => (InterfaceNominalKind::Enum, item.name),
                    HirItemKind::Interface(item) => (InterfaceNominalKind::Interface, item.name),
                    _ => continue,
                };
                let key = NominalKey {
                    home: home.clone(),
                    kind,
                    name: analysis.interner.resolve(name).to_owned(),
                    variant: None,
                };
                if let HirItemKind::Enum(item) = &item.kind {
                    for variant in &item.variants {
                        identities.declared.insert(
                            variant.def_id,
                            NominalKey {
                                variant: Some(analysis.interner.resolve(variant.name).to_owned()),
                                ..key.clone()
                            },
                        );
                    }
                }
                identities.declared.insert(item.def_id, key);
            }
        }
        for (def, kind, home, name) in analysis.resolver.imported_nominal_identities() {
            // Recursive imports can expose a local declaration under its own canonical key.
            if !identities.declared.contains_key(&def) {
                identities.imported.insert(
                    def,
                    NominalKey {
                        home: home.clone(),
                        kind,
                        name: analysis.interner.resolve(name).to_owned(),
                        variant: None,
                    },
                );
            }
        }
        for (variant, parent) in analysis.resolver.variant_parents_all() {
            if let Some(key) = identities.imported.get(&parent).cloned()
                && let Some(symbol) = analysis.resolver.get_symbol(variant)
            {
                identities.imported.insert(
                    variant,
                    NominalKey {
                        variant: Some(analysis.interner.resolve(symbol.name).to_owned()),
                        ..key
                    },
                );
            }
        }
        identities
    }
}

struct CapturedUnit {
    text: String,
    bodies: HashMap<DefId, Vec<MirFunctionId>>,
    references: BTreeSet<u32>,
    method_aliases: HashMap<DefId, DefId>,
    templates: HashSet<DefId>,
    nominals: NominalIdentities,
}

impl CapturedUnit {
    fn encode(
        lowered: &LoweredMirUnit<'_>,
        path: &Path,
        aliases: Vec<((PathBuf, DefId), DefId)>,
        nominals: NominalIdentities,
    ) -> Result<Self, Vec<Diagnostic>> {
        let program = lowered.validated.program();
        let context = lowered.validated.validation();
        let text = radix_mir::sexp::serde_codec::encode_arena_document(program, context)
            .map_err(|error| vec![mir_diag(path, error.to_string())])?;
        let mut bodies: HashMap<_, Vec<_>> = HashMap::new();
        let mut references = BTreeSet::new();
        for function in &program.functions {
            if let Some(source) = function.source {
                bodies.entry(source).or_default().push(function.id);
            }
            references.extend(
                scan_mir_function_body_references(function)
                    .definitions
                    .into_iter()
                    .map(|def| def.0),
            );
        }
        Ok(Self {
            text,
            bodies,
            references,
            templates: lowered
                .generic_templates
                .iter()
                .filter_map(|function| function.source)
                .collect(),
            nominals,
            method_aliases: aliases
                .into_iter()
                .map(|((_, source), target)| (source, target))
                .collect(),
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn capture_units(
    entry: &mut AnalyzedProgramNode,
    siblings: &mut BTreeMap<ModuleId, AnalyzedProgramNode>,
    links: &PackageMirLinks,
    resolver: &LibraryResolver,
    cache: &mut LibraryInterfaceCache,
    cli_plan: &CliPackagePlan,
    no_fuse: bool,
    kernel_lowering: KernelLowering,
    infer_kernel_helpers: bool,
    air_plan: &super::super::air_backward::AirImportPlan,
    source_rewrites: &SourceRewrites,
    entry_params: &ImportedParams,
    sibling_params: &HashMap<PathBuf, ImportedParams>,
    library_params: &HashMap<PathBuf, ImportedParams>,
    entry_space_methods: &ImportedSpaceMethods,
    sibling_space_methods: &HashMap<PathBuf, ImportedSpaceMethods>,
    library_space_methods: &HashMap<PathBuf, ImportedSpaceMethods>,
    library_referenced_synthetics: &HashSet<DefId>,
) -> Result<ExternalMirPackage, Vec<Diagnostic>> {
    use super::super::air_backward;

    let empty_params = ImportedParams::default();
    let empty_space_methods = ImportedSpaceMethods::default();
    let mut captured = BTreeMap::new();
    for (unit, params, space_methods) in std::iter::once((entry, entry_params, entry_space_methods))
        .chain(siblings.values_mut().map(|unit| {
            let params = sibling_params.get(&unit.path).unwrap_or(&empty_params);
            let space_methods = sibling_space_methods
                .get(&unit.path)
                .unwrap_or(&empty_space_methods);
            (unit, params, space_methods)
        }))
    {
        let path = unit.path.clone();
        let nominals = NominalIdentities::capture(&unit.analysis);
        let aliases = imported_method_source_rewrites(&unit.analysis, &path, &links.method_targets);
        let air = air_backward::materialize_for_caller(
            &path,
            &mut unit.analysis,
            air_plan,
            source_rewrites,
        )
        .map_err(|message| vec![mir_lowering_diag(&path, message)])?;
        let lowered = lower_unit_with_air_imports(
            unit,
            &cli_plan.entry_records,
            no_fuse,
            kernel_lowering,
            infer_kernel_helpers,
            params,
            space_methods,
            &air,
            &air_backward::forward_roots(&path, air_plan),
            None,
            &HashMap::new(),
            true,
        )?;
        captured.insert(
            path.clone(),
            CapturedUnit::encode(&lowered, &path, aliases, nominals)?,
        );
    }

    for library in &links.libraries {
        let path = &library.path;
        let params = library_params.get(path).unwrap_or(&empty_params);
        let space_methods = library_space_methods
            .get(path)
            .unwrap_or(&empty_space_methods);
        let document =
            with_library_cached_analysis_mut(&library.import, resolver, cache, |analysis, _| {
                let nominals = NominalIdentities::capture(analysis);
                let aliases =
                    imported_method_source_rewrites(analysis, path, &links.method_targets);
                let air = match air_backward::materialize_for_caller(
                    path,
                    analysis,
                    air_plan,
                    source_rewrites,
                ) {
                    Ok(air) => air,
                    Err(message) => return Ok(Err(vec![mir_lowering_diag(path, message)])),
                };
                let bundle = match air_backward::prepare_with_roots(
                    analysis,
                    &air,
                    &air_backward::forward_roots(path, air_plan),
                ) {
                    Ok(bundle) => bundle,
                    Err(message) => return Ok(Err(vec![mir_lowering_diag(path, message)])),
                };
                let removed =
                    crate::mir::air_specialize::take_unused_numeric_host_templates_in_analysis(
                        path,
                        analysis,
                        links,
                        library_referenced_synthetics,
                    );
                let result = (|| {
                    let mut lowered = lower_library_unit(
                        analysis,
                        path,
                        kernel_lowering,
                        infer_kernel_helpers,
                        params,
                        space_methods,
                        bundle.as_ref(),
                    )?;
                    if let Some(bundle) = bundle {
                        lowered = air_backward::apply(lowered, bundle, analysis, no_fuse)
                            .map_err(|message| vec![mir_lowering_diag(path, message)])?;
                    }
                    CapturedUnit::encode(&lowered, path, aliases, nominals)
                })();
                crate::mir::air_specialize::restore_numeric_host_templates(
                    &mut analysis.hir.items,
                    removed,
                );
                Ok(result)
            })
            .map_err(|diagnostic| vec![diagnostic])??;
        captured.insert(path.clone(), document);
    }

    let mut sources = HashMap::new();
    for (source, &synthetic) in source_rewrites {
        if sources.insert(synthetic, source).is_some() {
            return Err(vec![mir_diag(
                &source.0,
                format!(
                    "package MIR definition {} has more than one owner",
                    synthetic.0,
                ),
            )]);
        }
    }
    let mut resolved = BTreeMap::new();
    for (path, unit) in &captured {
        let mut imports = BTreeMap::new();
        for &reference in &unit.references {
            let reference = DefId(reference);
            // A materialized local body wins over a link (e.g. an imported AIR companion).
            if unit.bodies.contains_key(&reference) {
                continue;
            }
            let synthetic = unit
                .method_aliases
                .get(&reference)
                .copied()
                .unwrap_or(reference);
            let Some((owner, definition)) = sources.get(&synthetic).copied() else {
                if synthetic.is_package_mir_synthetic()
                    && synthetic.0 < radix_types::PROVIDER_DEF_ID_BASE
                {
                    return Err(vec![mir_diag(
                        path,
                        format!("unresolved package MIR definition {}", synthetic.0,),
                    )]);
                }
                continue;
            };
            let Some([body]) = captured
                .get(owner)
                // A template may have an unrelated local instance with the same source ID.
                .filter(|u| !u.templates.contains(definition))
                .and_then(|u| u.bodies.get(definition))
                .map(Vec::as_slice)
            else {
                return Err(vec![mir_diag(
                    path,
                    format!(
                        "package MIR definition {} has no unique lowered body in `{}`",
                        definition.0,
                        owner.display(),
                    ),
                )]);
            };
            imports.insert(
                reference.0,
                ExternalMirLink {
                    path: owner.clone(),
                    definition: definition.0,
                    function: body.0,
                },
            );
        }
        resolved.insert(path.clone(), imports);
    }
    let mut nominal_owners: HashMap<_, Vec<_>> = HashMap::new();
    for (path, unit) in &captured {
        for (def, key) in &unit.nominals.declared {
            nominal_owners
                .entry(key.clone())
                .or_default()
                .push((path.clone(), *def));
        }
    }
    let mut modules = BTreeMap::new();
    for (path, unit) in captured {
        let links = resolved.remove(&path).unwrap_or_default();
        let mut nominals = BTreeMap::new();
        for (import, key) in unit.nominals.imported {
            match nominal_owners.get(&key).map(Vec::as_slice) {
                Some([(owner, definition)]) => {
                    nominals.insert(
                        import.0,
                        ExternalMirNominal {
                            path: owner.clone(),
                            definition: definition.0,
                        },
                    );
                }
                Some(_) => {
                    return Err(vec![mir_diag(
                        &path,
                        format!(
                            "package MIR nominal `{}` has ambiguous ownership in `{}`",
                            key.name,
                            key.home.display_key()
                        ),
                    )]);
                }
                None => {}
            }
        }
        modules.insert(
            path,
            ExternalMirUnit {
                text: unit.text,
                links,
                nominals,
            },
        );
    }
    let mut providers = BTreeMap::new();
    for library in &links.libraries {
        let unit = modules
            .remove(&library.path)
            .ok_or_else(|| vec![mir_diag(&library.path, "missing provider MIR document")])?;
        providers.insert(
            library.path.clone(),
            ExternalMirProvider {
                provider: library.import.module.package.clone(),
                segments: library.import.module.module_path.clone(),
                unit,
            },
        );
    }
    Ok(ExternalMirPackage {
        modules,
        providers,
        diagnostics: Vec::new(),
    })
}

#[cfg(test)]
#[path = "external_package_test.rs"]
mod tests;
