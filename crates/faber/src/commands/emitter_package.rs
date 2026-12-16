//! Per-module portable IR transport for external package emitters.
//!
//! A plugin is invoked as `emit <directory>` with empty stdin. `package.json`
//! contains the source manifest text, entry module, and a list of modules. Each
//! module has a package-relative source identity, module segments, a document
//! path relative to the transport directory, local import bindings and provider
//! coordinates. Each module document contains the requested host tiers. When KIR
//! is requested, `device` names a package-wide KIR document associated with all
//! host modules. Documents are IR-only `.fab` files, never source. The directory
//! is private and exists only for the duration of the plugin invocation. KIR-only
//! packages retain the original single-document stdin contract instead.
//!
//! `package.json` version 1 has `manifest` (original TOML text or null), `entry`
//! (source identity), `modules`, and `device` (relative document path or null).
//! Module records contain `source`, `segments`, `document`, `imports` (binding
//! and target source), and `providers` (binding, selectivity, provider, module
//! segments, and visibility). `device` belongs to the entire package, not to a
//! single source arena.
//!
//! Package MIR is schema 4 (`decode_self_contained`); single-input plugins may
//! explicitly request schema 4 or retain legacy program-only schema 2. A
//! descriptor declares the exact schema for the route it accepts. A Racket
//! consumer also requests the exact HIR schema and reads the entry HIR CLI
//! program; HIR and MIR identities belong to their respective unit arenas.
//! Older hosts reject single-input schema 4; missing or incompatible readers
//! fail closed. A compatible reader must request the compiler's exact HIR
//! version (161 in tree 1680812f0aa9cf608ce7c7e02df868ea40d1829d) and MIR 4;
//! no reader distribution or released compiler compatibility is established here.
//! File paths use this transport to retain provider links. Stdin uses a single bundle.
//! Each MIR section embeds its own types, layouts, symbols and validation facts.
//! Type, definition, symbol and function handles are not shared between files.
//! For MIR packages, `mir_providers` lists source-backed provider modules as
//! `provider`, `module` (segments) and `document`; their MIR-only documents
//! carry lowered bodies, including private dependencies. Match them to the
//! provider coordinates in each host module's `providers` list. No absolute
//! provider source paths are needed to consume the package.
//! Each local module and MIR provider record has `mir_links`, an object keyed
//! by the caller's decimal MIR definition ID. Each value names `document`,
//! `definition` (the owning unit's source ID) and `function` (its body ID).
//! Resolve these definition-based edges before considering external identities
//! embedded in the caller's validation metadata; native leaves need no provider
//! document. Direct function references remain local to their own document.
//! `mir_nominals` maps local imported nominal and variant definition IDs to
//! `document` and `definition` of their declaration, without equating equal
//! short names or arena indexes across files.

use super::emitter_plugin::{self, Failure, Tier};
use std::path::Path;

fn source_error(message: impl Into<String>) -> Failure {
    Failure::new(faber_cli::exit_status::DATA_ERROR, message)
}

fn diagnostics(errors: Vec<radix::module::diagnostics::Diagnostic>) -> Failure {
    Failure::new(
        faber_cli::exit_status::status_for_compile_failure(&errors),
        errors
            .iter()
            .map(radix::module::diagnostics::render_plain)
            .collect::<Vec<_>>()
            .join("\n"),
    )
}

struct ModuleDocument {
    #[cfg(feature = "run")]
    path: std::path::PathBuf,
    name: String,
    record: serde_json::Value,
    tiers: Vec<(Tier, String)>,
}

pub(super) fn prepare(
    input: &str,
    library_home: Option<&Path>,
    hir: bool,
    host_float_widen: bool,
    mir_omit_edge_guard: Option<bool>,
    kir: Option<String>,
    build_output: Option<&Path>,
    browser_output: Option<&Path>,
    allow_entryless: bool,
    target: &str,
    supports_rational: bool,
) -> Result<tempfile::TempDir, Failure> {
    let input = faber_cli::package::absolutize_path(Path::new(input));
    // Analyze in the portable, target-neutral posture; backend qualification can
    // otherwise specialize or prune the HIR before it reaches the plugin.
    let mut config = faber_cli::package::apply_manifest_check_budgets(
        faber_cli::package::product_locale_base()
            .with_target(radix::module::codegen::Target::HirFhir),
        &input,
        None,
        None,
    );
    if let Some(home) = library_home {
        config = config.with_library_home(faber_cli::package::absolutize_path(home));
    }
    faber_cli::package::discover_package(&input).map_err(|diagnostic| {
        let status = if diagnostic.issue() == Some("package_path_missing") {
            faber_cli::exit_status::NO_INPUT
        } else {
            faber_cli::exit_status::DATA_ERROR
        };
        Failure::new(
            status,
            radix::module::diagnostics::render_plain(&diagnostic),
        )
    })?;
    let (mut package, library_cache) =
        radix::program::analyze::analyze_package_retaining_library_cache(
            &config,
            &input,
            &faber_cli::package::faber_analysis_seams(),
        )
        .map_err(diagnostics)?;
    #[cfg(feature = "mir-clif")]
    if target == "rust" {
        radix::program::qualify::evaluate_emitter_initializers(&mut package, &config)
            .map_err(diagnostics)?;
    }
    if !supports_rational {
        use radix::module::codegen::input::CodegenAnalysis;
        for node in package.nodes.values() {
            node.analysis
                .reject_rational_route(target, false)
                .map_err(emitter_plugin::rational_failure)?;
        }
    }
    for diagnostic in &package.diagnostics {
        eprintln!("{}", radix::module::diagnostics::render_plain(diagnostic));
    }
    for output in [build_output, browser_output].into_iter().flatten() {
        for node in package.nodes.values() {
            emitter_plugin::check_build_collision(output, &node.path)?;
            for binding in &node.expanded_library_imports {
                emitter_plugin::check_build_collision(output, &binding.module.interface_path)?;
            }
        }
    }
    let root = &package.spec.package_root;
    let relative = |path: &Path| -> Result<String, Failure> {
        let path = path
            .strip_prefix(root)
            .map_err(|_| source_error("package module is outside the package root"))?;
        path.components()
            .map(|component| match component {
                std::path::Component::Normal(part) => part
                    .to_str()
                    .ok_or_else(|| source_error("package module path is not UTF-8")),
                _ => Err(source_error("invalid package module path")),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|parts| parts.join("/"))
    };
    let entry = match package.entry.as_ref() {
        Some(entry) => Some(relative(
            &package
                .nodes
                .get(entry)
                .ok_or_else(|| source_error("package entry is missing"))?
                .path,
        )?),
        None if allow_entryless
            && package.spec.manifest_backed
            && !package.spec.explicit_file_input =>
        {
            let manifest = faber_cli::package::read_manifest(&root.join("faber.toml")).map_err(
                |diagnostic| source_error(radix::module::diagnostics::render_plain(&diagnostic)),
            )?;
            if manifest.build.kind != "lib" || manifest.paths.entry.is_some() {
                return Err(source_error("package has no entry module"));
            }
            None
        }
        None => return Err(source_error("package has no entry module")),
    };
    let manifest = if package.spec.manifest_backed {
        Some(
            std::fs::read_to_string(root.join("faber.toml"))
                .map_err(|e| source_error(format!("cannot read package manifest: {e}")))?,
        )
    } else {
        None
    };
    let mut modules = Vec::new();
    for (index, (id, node)) in package.nodes.iter().enumerate() {
        let source = relative(&node.path)?;
        let document = format!("module-{index}.fab");
        let mut tiers = Vec::new();
        #[cfg(feature = "hir-fhir")]
        if hir || !supports_rational {
            let text = radix::services::encode_portable_hir_package_document(
                &source,
                &node.analysis,
                &config,
                host_float_widen,
            )
            .map_err(diagnostics)?;
            if !supports_rational {
                emitter_plugin::reject_document_rational(Tier::Hir, &text, target)?;
            }
            if hir {
                tiers.push((Tier::Hir, text));
            }
        }
        #[cfg(not(feature = "hir-fhir"))]
        if hir {
            return Err(Failure::new(
                faber_cli::exit_status::UNAVAILABLE,
                "HIR preparation is unavailable",
            ));
        }
        let mut imports = Vec::new();
        for (binding, target) in package.imports.local_edges(id) {
            let target_node = package
                .nodes
                .get(target)
                .ok_or_else(|| source_error("package import target is missing"))?;
            imports.push(
                serde_json::json!({"binding": binding, "source": relative(&target_node.path)?}),
            );
        }
        let providers = node
            .expanded_library_imports
            .iter()
            .map(|binding| {
                serde_json::json!({
                    "binding": binding.binding, "selective": binding.selective,
                    "provider": binding.module.package, "module": binding.module.module_path,
                    "visibility": match binding.visibility {
                        radix::module::syntax::Visibility::Private => "private",
                        radix::module::syntax::Visibility::Public => "public",
                    },
                })
            })
            .collect::<Vec<_>>();
        modules.push(ModuleDocument {
            #[cfg(feature = "run")]
            path: node.path.clone(),
            record: serde_json::json!({
                "source": source, "segments": id.segments,
                "document": document, "imports": imports, "providers": providers,
            }),
            name: document,
            tiers,
        });
    }

    let temp = tempfile::tempdir().map_err(|e| transport_error("create", e))?;
    #[cfg(feature = "run")]
    let mir_providers = mir_omit_edge_guard
        .map(|omit| {
            let mir = radix::program::mir::prepare_external_mir_package(
                package,
                &config,
                library_cache,
                omit,
            )
            .map_err(diagnostics)?;
            for diagnostic in &mir.diagnostics {
                eprintln!("{}", radix::module::diagnostics::render_plain(diagnostic));
            }
            add_mir_documents(temp.path(), &mut modules, mir, target, supports_rational)
        })
        .transpose()?;
    #[cfg(not(feature = "run"))]
    let mir_providers: Option<Vec<serde_json::Value>> = {
        drop(library_cache);
        if mir_omit_edge_guard.is_some() {
            return Err(Failure::new(
                faber_cli::exit_status::UNAVAILABLE,
                "package MIR preparation is unavailable",
            ));
        }
        None
    };
    let mut module_records = Vec::new();
    for module in modules {
        write_document(temp.path(), &module.name, &module.tiers)?;
        module_records.push(module.record);
    }
    let device = if let Some(kir) = kir {
        write_document(temp.path(), "device.fab", &[(Tier::Kir, kir)])?;
        Some("device.fab")
    } else {
        None
    };
    let mut metadata = serde_json::json!({"version": 1, "manifest": manifest,
        "entry": entry, "modules": module_records, "device": device});
    if let Some(providers) = mir_providers {
        metadata["mir_providers"] = providers.into();
    }
    let envelope: radix_hir_fhir::emitter_package::EmitterPackage =
        serde_json::from_value(metadata.clone()).map_err(|e| source_error(e.to_string()))?;
    envelope.validate().map_err(source_error)?;
    std::fs::write(temp.path().join("package.json"), metadata.to_string())
        .map_err(|e| transport_error("write", e))?;
    Ok(temp)
}

fn transport_error(operation: &str, error: std::io::Error) -> Failure {
    Failure::new(
        faber_cli::exit_status::CANT_CREATE,
        format!("cannot {operation} package transport: {error}"),
    )
}

fn write_document(root: &Path, document: &str, tiers: &[(Tier, String)]) -> Result<(), Failure> {
    let text = emitter_plugin::bundle(tiers).map_err(Failure::from)?;
    std::fs::write(root.join(document), text).map_err(|e| transport_error("write", e))
}

#[cfg(feature = "run")]
fn add_mir_documents(
    root: &Path,
    modules: &mut [ModuleDocument],
    mir: radix::program::mir::ExternalMirPackage,
    target: &str,
    supports_rational: bool,
) -> Result<Vec<serde_json::Value>, Failure> {
    use std::collections::BTreeMap;
    let radix::program::mir::ExternalMirPackage {
        modules: mut mir_modules,
        providers,
        ..
    } = mir;
    if !supports_rational {
        for unit in mir_modules
            .values()
            .chain(providers.values().map(|provider| &provider.unit))
        {
            emitter_plugin::reject_document_rational(
                Tier::Mir,
                &format!("+++ sexp mir\n{}\n", unit.text),
                target,
            )?;
        }
    }
    let names = modules
        .iter()
        .map(|module| (module.path.clone(), module.name.clone()))
        .chain(
            providers
                .keys()
                .enumerate()
                .map(|(index, path)| (path.clone(), format!("provider-{index}.fab"))),
        )
        .collect::<BTreeMap<_, _>>();
    let target_document = |path: &Path| {
        names
            .get(path)
            .ok_or_else(|| source_error("package MIR link target is missing"))
    };
    let nominal_records = |unit: &radix::program::mir::ExternalMirUnit| {
        unit.nominals
            .iter()
            .map(|(definition, link)| {
                Ok((
                    definition.to_string(),
                    serde_json::json!({
                        "document": target_document(&link.path)?, "definition": link.definition,
                    }),
                ))
            })
            .collect::<Result<serde_json::Map<_, _>, Failure>>()
    };
    let link_records = |unit: &radix::program::mir::ExternalMirUnit| {
        unit.links.iter().map(|(definition, link)| {
            Ok((definition.to_string(), serde_json::json!({
                "document": target_document(&link.path)?, "definition": link.definition, "function": link.function,
            })))
        }).collect::<Result<serde_json::Map<_, _>, Failure>>()
    };
    for module in modules {
        let unit = mir_modules
            .remove(&module.path)
            .ok_or_else(|| source_error("package module MIR is missing"))?;
        module.record["mir_links"] = link_records(&unit)?.into();
        module.record["mir_nominals"] = nominal_records(&unit)?.into();
        module
            .tiers
            .push((Tier::Mir, format!("+++ sexp mir\n{}\n", unit.text)));
    }
    let mut records = Vec::new();
    for (path, provider) in providers {
        let document = target_document(&path)?;
        let links = link_records(&provider.unit)?;
        write_document(
            root,
            document,
            &[(Tier::Mir, format!("+++ sexp mir\n{}\n", provider.unit.text))],
        )?;
        records.push(
            serde_json::json!({"provider": provider.provider, "module": provider.segments,
            "document": document, "mir_links": links, "mir_nominals": nominal_records(&provider.unit)?}),
        );
    }
    Ok(records)
}
