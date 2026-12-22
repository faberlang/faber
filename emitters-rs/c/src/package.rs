//! Multi-module C translation-unit assembly over
//! `radix_hir_fhir::emitter_package::EmitterPackage`.
//!
//! Consumes the version 1 external emitter package transport (`package.json` +
//! per-module `+++ sexp hir` documents) prepared by `faber`, resolves local
//! package namespace calls into importer-local signature facts and exporter C
//! symbols, checks export-symbol and translation-unit filename collisions,
//! coordinates the package-wide hidden arena parameter ABI across all units,
//! and emits one `.c` translation unit per module.

use crate::document::{DocumentError, EmitError, check_c_admission, configure_codegen};
use crate::{CImportedFunction, CImportedParam, namespace_function_uses, sanitize_export_name};
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::names::NameCatalog;
use radix_diagnostics::DiagnosticArg;
use radix_hir::{DefId, HirModule};
use radix_hir_fhir::artifact::{FileExportSnapshot, FileInterfaceSnapshot};
use radix_hir_fhir::emitter_package::{EmitterModule, EmitterPackage, load_units};
use radix_hir_fhir::loaded::LoadedUnit;
use radix_lexer::Symbol;
use radix_types::FuncSig;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// One emitted C translation unit belonging to a package build.
#[derive(Debug, Clone)]
pub struct CPackageUnitSource {
    /// Target `.c` basename (`main.c` for the entry, `<module>.c` for siblings).
    pub file: String,
    /// Original package-relative source path from `EmitterPackage`.
    pub source: String,
    /// Whether this unit is the selected package entry point.
    pub is_entry: bool,
    /// Complete generated C translation unit text.
    pub code: String,
}

/// Complete multi-module C source emission for an `EmitterPackage`.
#[derive(Debug, Clone)]
pub struct CPackageOutput {
    /// Emitted translation units in envelope order.
    pub units: Vec<CPackageUnitSource>,
}

impl CPackageOutput {
    /// Render all translation units into one displayable C stream for `emit`.
    #[must_use]
    pub fn render_combined(&self) -> String {
        if self.units.len() == 1 {
            return self.units[0].code.clone();
        }
        let mut out = String::new();
        for (index, unit) in self.units.iter().enumerate() {
            if index > 0 {
                out.push('\n');
            }
            out.push_str("/* === ");
            out.push_str(&unit.file);
            out.push_str(" === */\n");
            out.push_str(&unit.code);
            if !unit.code.ends_with('\n') {
                out.push('\n');
            }
        }
        out
    }
}

struct UnitPlan {
    file: String,
    is_entry: bool,
    exports: FxHashSet<String>,
    facts: FxHashMap<(DefId, Symbol), CImportedFunction>,
    module_bindings: FxHashSet<DefId>,
}

fn package_error(issue: &str, message: impl Into<String>) -> CodegenError {
    CodegenError {
        message: message.into(),
        args: vec![DiagnosticArg {
            name: "issue",
            value: issue.to_owned(),
        }],
    }
}

/// Load a version 1 external emitter package transport directory with strict
/// path confinement.
pub(crate) fn load_c_package_dir(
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

/// Load and emit all C translation units for a version 1 package transport directory.
///
/// # Errors
///
/// Returns `EmitError` if transport files fail confinement/validation/decoding,
/// or if any module fails C admission, cross-unit planning, or code generation.
pub fn emit_c_package_dir(dir: &Path) -> Result<CPackageOutput, EmitError> {
    let (package, units) = load_c_package_dir(dir)?;
    emit_c_package(&package, &units)
}

/// Emit all C translation units from a validated `EmitterPackage` and its decoded units.
///
/// # Errors
///
/// Returns `EmitError` if the package has no entry, has filename or export-symbol
/// collisions, references missing local export homes, or fails C admission/codegen.
pub fn emit_c_package(
    package: &EmitterPackage,
    units: &[LoadedUnit],
) -> Result<CPackageOutput, EmitError> {
    package.validate().map_err(DocumentError::Codec)?;
    if package.modules.len() != units.len() {
        return Err(DocumentError::Codec(format!(
            "emitter package has {} module records but {} loaded units",
            package.modules.len(),
            units.len()
        ))
        .into());
    }

    let mut pruned_hirs = Vec::with_capacity(units.len());
    for unit in units {
        pruned_hirs.push(check_c_admission(unit)?);
    }

    let plans = build_unit_plans(package, units, &pruned_hirs)?;
    reject_unit_file_collisions(package, &plans)?;

    let has_entry = plans.iter().any(|plan| plan.is_entry);
    if !has_entry {
        return Err(package_error(
            "package_c_entry_missing",
            "package C build requires exactly one entry unit",
        )
        .into());
    }

    // Package-wide arena decision: translation units must agree on the hidden
    // arena parameter ABI, so every unit emits once and re-emits when any allocates.
    let mut emitted_code = Vec::with_capacity(units.len());
    let mut allocates = false;
    for idx in 0..units.len() {
        let (code, unit_allocates) =
            emit_one_unit(&pruned_hirs[idx], &units[idx], &plans[idx], false)?;
        allocates |= unit_allocates;
        emitted_code.push(code);
    }
    if allocates {
        emitted_code.clear();
        for idx in 0..units.len() {
            let (code, _) = emit_one_unit(&pruned_hirs[idx], &units[idx], &plans[idx], true)?;
            emitted_code.push(code);
        }
    }

    let output_units = package
        .modules
        .iter()
        .enumerate()
        .map(|(idx, module)| CPackageUnitSource {
            file: plans[idx].file.clone(),
            source: module.source.clone(),
            is_entry: plans[idx].is_entry,
            code: emitted_code[idx].clone(),
        })
        .collect();

    Ok(CPackageOutput {
        units: output_units,
    })
}

fn build_unit_plans(
    package: &EmitterPackage,
    units: &[LoadedUnit],
    pruned_hirs: &[HirModule],
) -> Result<Vec<UnitPlan>, CodegenError> {
    let mut exporter_exports: BTreeMap<usize, FxHashSet<String>> = BTreeMap::new();
    let mut symbol_owners: BTreeMap<String, String> = BTreeMap::new();
    let mut plans = Vec::with_capacity(package.modules.len());

    for (idx, module) in package.modules.iter().enumerate() {
        let unit = &units[idx];
        let hir = &pruned_hirs[idx];
        let is_entry = package.entry.as_deref() == Some(module.source.as_str());
        let mut plan = UnitPlan {
            file: unit_file_name(module, is_entry),
            is_entry,
            exports: FxHashSet::default(),
            facts: FxHashMap::default(),
            module_bindings: FxHashSet::default(),
        };

        let module_bindings_map: FxHashMap<DefId, Symbol> = unit
            .artifact
            .resolver
            .module_bindings
            .iter()
            .copied()
            .collect();
        let file_interfaces: FxHashMap<Symbol, &FileInterfaceSnapshot> = unit
            .artifact
            .resolver
            .file_interfaces
            .iter()
            .map(|(sym, iface)| (*sym, iface))
            .collect();

        for (binding, member) in namespace_function_uses(hir) {
            let resolved_ns = module_bindings_map.get(&binding).copied();
            let Some(namespace) =
                resolved_ns.or_else(|| namespace_symbol_by_spelling(hir, unit, binding))
            else {
                continue;
            };
            let Some(interface) = file_interfaces.get(&namespace).copied() else {
                if resolved_ns.is_some() {
                    plan.module_bindings.insert(binding);
                }
                continue;
            };
            let Some(signature) = lookup_canonical_function(interface, member) else {
                if resolved_ns.is_some() {
                    plan.module_bindings.insert(binding);
                }
                continue;
            };

            let identity = interface
                .identity
                .as_ref()
                .filter(|id| id.provider == "package");
            let Some(identity) = identity else {
                plan.module_bindings.insert(binding);
                continue;
            };

            let Some(exporter_idx) = package
                .modules
                .iter()
                .position(|candidate| candidate.segments == identity.module_path)
            else {
                return Err(package_error(
                    "package_c_export_home_missing",
                    format!(
                        "the interface for `{}` names no unit of this package",
                        identity.module_path.join("/")
                    ),
                ));
            };

            let export_name = unit.interner.resolve(member).to_owned();
            let c_name = sanitize_export_name(&export_name);
            let exporter_key = module_key_of(&package.modules[exporter_idx]);
            if let Some(owner) = symbol_owners.get(&c_name)
                && owner != &exporter_key
            {
                return Err(CodegenError {
                    message: format!(
                        "the exported function `{export_name}` spells the C symbol `{c_name}` in two units ({owner} and {exporter_key})"
                    ),
                    args: vec![
                        DiagnosticArg {
                            name: "issue",
                            value: "package_c_export_collision".to_owned(),
                        },
                        DiagnosticArg {
                            name: "symbol",
                            value: c_name,
                        },
                    ],
                });
            }
            symbol_owners.insert(c_name.clone(), exporter_key);

            let unsupported_reason = if signature.is_async {
                Some("imported async function")
            } else if signature.is_generator {
                Some("imported generator function")
            } else if !signature.type_params.is_empty() {
                Some("imported generic function")
            } else {
                None
            };

            plan.facts.insert(
                (binding, member),
                CImportedFunction {
                    c_name,
                    params: signature
                        .params
                        .iter()
                        .map(|param| CImportedParam {
                            ty: param.ty,
                            mode: param.mode,
                            optional: param.optional,
                        })
                        .collect(),
                    ret: Some(signature.ret),
                    err: signature.err,
                    is_static: signature.is_static,
                    unsupported_reason,
                },
            );
            exporter_exports
                .entry(exporter_idx)
                .or_default()
                .insert(export_name);
        }

        plans.push(plan);
    }

    for (exporter_idx, exports) in exporter_exports {
        if let Some(plan) = plans.get_mut(exporter_idx) {
            plan.exports = exports;
        }
    }

    Ok(plans)
}

fn namespace_symbol_by_spelling(
    hir: &HirModule,
    unit: &LoadedUnit,
    binding: DefId,
) -> Option<Symbol> {
    let catalog = NameCatalog::new(hir, &unit.interner);
    let spelling = catalog.resolve_def(binding).ok()?;
    unit.interner.lookup(spelling)
}

fn lookup_canonical_function(
    interface: &FileInterfaceSnapshot,
    canonical: Symbol,
) -> Option<&FuncSig> {
    let export_key = interface
        .canonical_exports
        .iter()
        .find_map(|(canon, key)| (*canon == canonical).then_some(*key))
        .unwrap_or(canonical);
    let is_unavailable = interface.unavailable.iter().any(|(sym, gates)| {
        *sym == export_key
            && gates
                .iter()
                .any(|gate| gate.target.is_none() || gate.target.as_deref() == Some("c"))
    });
    if is_unavailable {
        return None;
    }
    interface.exports.iter().find_map(|(sym, export)| {
        if *sym != export_key {
            return None;
        }
        match export {
            FileExportSnapshot::Function(sig) => Some(sig),
            _ => None,
        }
    })
}

fn emit_one_unit(
    hir: &HirModule,
    unit: &LoadedUnit,
    plan: &UnitPlan,
    arena: bool,
) -> Result<(String, bool), CodegenError> {
    let mut emitter = configure_codegen(hir, unit);
    emitter.set_package_emission();
    if !plan.is_entry {
        emitter.set_module_only(true);
    }
    if !plan.exports.is_empty() {
        emitter.set_exported_functions(plan.exports.clone());
    }
    if !plan.facts.is_empty() {
        emitter.set_imported_functions(plan.facts.clone());
    }
    if !plan.module_bindings.is_empty() {
        emitter.set_module_bindings(plan.module_bindings.clone());
    }
    if plan.is_entry
        && let Some(cli) = &unit.cli_program
    {
        let command_def = |command: &radix_codegen_shared::cli_ir::CliCommand| {
            hir.items.iter().find_map(|item| match &item.kind {
                radix_hir::HirItemKind::Function(func) if func.name == command.function_symbol => {
                    Some(item.def_id)
                }
                _ => None,
            })
        };
        emitter.set_cli_plan(crate::build_cli_plan(cli, &command_def)?);
        let output = emitter.generate_cli_unit(hir, &unit.types)?;
        return Ok((output.code, true));
    }
    let output = emitter.generate_package_unit(hir, &unit.types, arena)?;
    Ok((output.code, output.allocates))
}

fn reject_unit_file_collisions(
    package: &EmitterPackage,
    plans: &[UnitPlan],
) -> Result<(), CodegenError> {
    let mut owners: BTreeMap<String, &str> = BTreeMap::new();
    for (idx, plan) in plans.iter().enumerate() {
        let source = package.modules[idx].source.as_str();
        let collision_key = plan.file.to_ascii_lowercase();
        if let Some(first) = owners.get(&collision_key) {
            return Err(CodegenError {
                message: format!(
                    "the units {first} and {source} both write the C unit {}",
                    plan.file
                ),
                args: vec![
                    DiagnosticArg {
                        name: "issue",
                        value: "package_c_unit_file_collision".to_owned(),
                    },
                    DiagnosticArg {
                        name: "unit_file",
                        value: plan.file.clone(),
                    },
                    DiagnosticArg {
                        name: "other_unit",
                        value: (*first).to_owned(),
                    },
                ],
            });
        }
        owners.insert(collision_key, source);
    }
    Ok(())
}

fn unit_file_name(module: &EmitterModule, is_entry: bool) -> String {
    if is_entry {
        "main.c".to_owned()
    } else {
        format!("{}.c", module_key_of(module))
    }
}

fn module_key_of(module: &EmitterModule) -> String {
    if module.segments.is_empty() {
        "lib".to_owned()
    } else {
        radix_codegen_shared::ident::sanitize_rust_module_ident(&module.segments.join("_"))
    }
}
