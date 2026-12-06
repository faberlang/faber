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
//! single source arena. MIR packages are refused until their arenas and provider
//! bodies can be transported.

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

pub(super) fn prepare(
    input: &str,
    library_home: Option<&Path>,
    hir: bool,
    host_float_widen: bool,
    kir: Option<String>,
) -> Result<tempfile::TempDir, Failure> {
    let input = faber_cli::package::absolutize_path(Path::new(input));
    // Analyze in the portable, target-neutral posture; backend qualification can
    // otherwise specialize or prune the HIR before it reaches the plugin.
    let mut config = faber_cli::package::product_locale_base()
        .with_target(radix::module::codegen::Target::HirFhir);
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
    let package = radix::program::analyze::analyze_package(
        &config,
        &input,
        &faber_cli::package::faber_analysis_seams(),
    )
    .map_err(diagnostics)?;
    for diagnostic in &package.diagnostics {
        eprintln!("{}", radix::module::diagnostics::render_plain(diagnostic));
    }
    let root = &package.spec.package_root;
    let entry = package
        .entry
        .as_ref()
        .ok_or_else(|| source_error("package has no entry module"))?;
    let entry_node = package
        .nodes
        .get(entry)
        .ok_or_else(|| source_error("package entry is missing"))?;
    let relative = |path: &Path| -> Result<String, Failure> {
        let path = path
            .strip_prefix(root)
            .map_err(|_| source_error("package module is outside the package root"))?;
        path.to_str()
            .map(str::to_owned)
            .ok_or_else(|| source_error("package module path is not UTF-8"))
    };
    let temp = tempfile::tempdir()
        .map_err(|e| Failure::from(format!("cannot create package transport: {e}")))?;
    let mut modules = Vec::new();
    for (index, (id, node)) in package.nodes.iter().enumerate() {
        let source = relative(&node.path)?;
        let document = format!("module-{index}.fab");
        let mut tiers = Vec::new();
        #[cfg(feature = "hir-fhir")]
        if hir {
            let text = radix::services::encode_package_portable_hir_document(
                &source,
                &node.analysis,
                &config,
                host_float_widen,
            )
            .map_err(diagnostics)?;
            tiers.push((Tier::Hir, text));
        }
        #[cfg(not(feature = "hir-fhir"))]
        if hir {
            return Err(Failure::new(
                faber_cli::exit_status::UNAVAILABLE,
                "HIR preparation is unavailable",
            ));
        }
        let text = emitter_plugin::bundle(&tiers).map_err(Failure::from)?;
        std::fs::write(temp.path().join(&document), text)
            .map_err(|e| Failure::from(format!("cannot write package transport: {e}")))?;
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
        modules.push(
            serde_json::json!({"source": source, "segments": id.segments,
            "document": document, "imports": imports, "providers": providers}),
        );
    }
    let manifest = if package.spec.manifest_backed {
        Some(
            std::fs::read_to_string(root.join("faber.toml"))
                .map_err(|e| source_error(format!("cannot read package manifest: {e}")))?,
        )
    } else {
        None
    };
    let device = if let Some(kir) = kir {
        let text = emitter_plugin::bundle(&[(Tier::Kir, kir)]).map_err(Failure::from)?;
        std::fs::write(temp.path().join("device.fab"), text)
            .map_err(|e| Failure::from(format!("cannot write package transport: {e}")))?;
        Some("device.fab")
    } else {
        None
    };
    let metadata = serde_json::json!({"version": 1, "manifest": manifest,
        "entry": relative(&entry_node.path)?, "modules": modules, "device": device});
    std::fs::write(temp.path().join("package.json"), metadata.to_string())
        .map_err(|e| Failure::from(format!("cannot write package transport: {e}")))?;
    Ok(temp)
}
