//! Portable export contracts extracted from one successfully analyzed module.
//!
//! Package analysis in `analyze` and library caching in `library` supply an `AnalyzedModule`,
//! its public export names, and optional library identity. The HIR, resolver, type arena, interner,
//! annotation registry, and function-policy tables must all belong to that same analysis. This
//! module snapshots signatures, nominal declarations, defaults, and route metadata into owned
//! `FileInterface` values. The portable schema and type conversion are exposed through
//! `radix_module::file_interface`; import binding and re-export expansion live elsewhere.
//!
//! Export names select declarations; this module does not enforce visibility annotations itself.
//! Package analysis and library caching supply that selection from their export surfaces. Routes
//! are collected independently, and synthetic backward companions come from resolver metadata
//! because they have no HIR item. Function bodies are not copied: body-channel and eligibility
//! records describe availability/proofs, not executable payloads. Struct field defaults are the
//! exception to signature-only data: their restricted HIR uses snapshot-local type/text slots
//! while retaining producer node IDs and spans. `extract_callable_contracts` also retains each
//! free function's module-local definition ID and span for binding consumers.
//!
//! Snapshotting requires finite type/index graphs and matching arenas; it is not a second
//! typecheck or an ID-ownership validator. Extraction borrows analysis without filesystem/process
//! effects or rewriting HIR. Unrepresentable selected exports fail with an analysis diagnostic and
//! no returned interface. Missing synthetic companion signatures are skipped, and unsupported
//! implemented-contract references are omitted rather than invented. Consumers install successful
//! snapshots through the resolver's file-interface import APIs with their own arenas; retained
//! HIR IDs/spans must not be treated as consumer-local identities.

use crate as radix_module;
use radix_module::diagnostics::{Diagnostic, DiagnosticId, DiagnosticPhase};
use radix_module::driver::AnalyzedModule;
use radix_module::file_interface::{
    FileExport, FileExportKind, FileInterface, FileInterfaceError, InterfaceAliasExport, InterfaceAnnotationContract,
    InterfaceAnnotationContractField, InterfaceBodyChannel, InterfaceDeviceContract, InterfaceDeviceRole,
    InterfaceDeviceVisibility, InterfaceEligibilityContract, InterfaceEligibilityProof, InterfaceEnumVariant,
    InterfaceFieldDefault, InterfaceFieldWalkTemplate, InterfaceGenericParam, InterfaceLibraryIdentity,
    InterfaceMethodExport, InterfaceNominalExport, InterfaceQualifiedIdentity, InterfaceSpaceAxis,
    InterfaceSpaceExport, InterfaceSpaceMethod, InterfaceStructExport, InterfaceStructField,
    InterfaceTensorEdgePolicyRequirement, InterfaceUnavailable, snapshot_interface_callable_with_identity,
    snapshot_interface_type_param_constraint_with_identity, snapshot_interface_type_with_identity,
    snapshot_space_domain_with_identity,
};
use radix_module::hir::{
    DefId, HirConst, HirEnum, HirFunction, HirInterface, HirInterfaceMethod, HirItemKind, HirParam, HirParamMode,
    HirSpaceDecl, HirStruct, HirTypeAlias, HirTypeParam,
};
use radix_module::semantic::passes::visibility_annotation::hir_member_visibility;
use radix_module::semantic::{FuncSig, ParamType, SemanticParamMode, Type};
use radix_module::syntax::MemberVisibility;
use std::collections::{BTreeMap, BTreeSet};

/// Caller-supplied provenance for portable nominal and annotation-contract identities.
///
/// Importers compare provider/package/module/export identities rather than module-local `DefId`
/// values. Extraction copies these strings as supplied; it does not validate or discover them.
/// The context qualifies home-module references when the resolver supplies no imported identity;
/// it does not rewrite an imported nominal's existing provider identity or add import aliases.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportIdentityContext {
    /// Identity domain, such as `package`, used by the interface's qualified references.
    pub provider: String,
    /// Package identity when known; `None` preserves the absence of package qualification.
    pub package: Option<String>,
    /// Ordered logical module segments, not a filesystem path; empty denotes the root module.
    pub module_path: Vec<String>,
}

/// An exported top-level function's portable signature together with its source-analysis identity.
///
/// The callable is owned, but `def_id` and `span` must still be interpreted in the originating
/// module. Consumers that inspect or lower the definition must keep that analysis available;
/// the signature cannot reconstruct its resolver/type tables. This record does not carry
/// executable code or establish target support.
#[derive(Debug, Clone, PartialEq)]
pub struct AnalyzedCallableContract {
    /// Definition in the originating analysis's resolver, not a cross-module identifier.
    pub def_id: radix_module::hir::DefId,
    /// Item byte range in the source body used to produce the originating HIR.
    pub span: radix_module::lexer::Span,
    /// Export spelling resolved with the originating interner.
    pub name: String,
    /// Owned signature with axis, device, tensor-policy, and any closed scalar-f32 proof facts.
    /// Body channels record availability only; this snapshot contains no function body.
    pub callable: radix_module::file_interface::InterfaceCallable,
    /// Whether the source HIR contains a body; `false` is a declaration, not an extraction error.
    pub has_body: bool,
    /// Whether the source function is a kernel (`@ nucleum`).
    pub is_kernel: bool,
}

/// Extract selected top-level function contracts in HIR item order for binding inspection.
///
/// `analysis` must contain coherent, successfully analyzed HIR and companion tables. `export_names`
/// supplies the visibility decision: duplicate names have no extra effect, unmatched names and
/// non-functions are ignored, and an empty selection yields an empty vector. Synthetic backward
/// companions are not included because they have no HIR function item. No export identity context
/// is supplied to signature snapshotting, though the resolver can still supply identities for
/// imported nominals. `file_label` labels diagnostics only; no file is opened. Function parameter
/// order, access modes, optionality, generic descriptors, and exits are preserved; value-parameter
/// names and default expressions are not part of the constructed semantic `FuncSig`.
///
/// # Errors
///
/// Returns the first diagnostic for a missing resolved return type, unrepresentable signature,
/// or unsupported tensor-edge policy requirement. Bodyless functions are allowed and have
/// `has_body == false`. Analysis is not mutated.
///
/// # Panics
///
/// Panics if a visited symbol, type ID, or type-level index ID is out of range in its companion
/// arena. Coherent, finite analyzed state is a caller precondition; foreign but in-range IDs
/// cannot be detected by these lookups and may produce an unrelated snapshot.
pub fn extract_callable_contracts(
    analysis: &AnalyzedModule,
    export_names: &[String],
    file_label: &str,
) -> Result<Vec<AnalyzedCallableContract>, Diagnostic> {
    let public_exports = export_names.iter().collect::<BTreeSet<_>>();
    let pure_static_helpers = radix_module::semantic::passes::kernel_eligibility::pure_static_helpers(
        &analysis.hir,
        &analysis.types,
        &analysis.kernel_eligibility,
    );
    let scalar_helpers = radix_module::semantic::passes::kernel_eligibility::scalar_f32_helpers(
        &analysis.hir,
        &analysis.types,
        &analysis.kernel_eligibility,
    );
    analysis
        .hir
        .items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Function(function) = &item.kind else {
                return None;
            };
            let name = analysis.interner.resolve(function.name).to_owned();
            if !public_exports.contains(&name) {
                return None;
            }
            Some(
                snapshot_function(
                    item.def_id,
                    function,
                    &item.annotations,
                    analysis,
                    file_label,
                    item.span,
                    None,
                    &scalar_helpers,
                    &pure_static_helpers,
                )
                .map(|callable| AnalyzedCallableContract {
                    def_id: item.def_id,
                    span: item.span,
                    name,
                    callable,
                    has_body: function.body.is_some(),
                    is_kernel: function.is_kernel,
                }),
            )
        })
        .collect()
}

/// Build the selected declaration interface, synthetic companion signatures, and all module routes.
///
/// The caller supplies coherent analyzed state and the names already judged public. Duplicate
/// selection names have no extra effect; unmatched names, imports, and schemas add no export.
/// Naming a private declaration explicitly still selects it: visibility filtering is the caller's
/// responsibility, not a check performed here. Exports are keyed by name in a `BTreeMap`, so
/// iteration is lexical rather than HIR declaration order.
/// `export_identity` qualifies locally defined types and annotation contracts; `None` leaves out
/// that supplied provenance rather than inferring a package. `file_label` is diagnostic text only.
/// An empty selection can still return routes and, when supplied, a library identity.
///
/// Selected synthetic backward companions are included only when their resolver symbol has a
/// function type. Struct members retain visibility and availability metadata rather than being
/// filtered out here. Re-export namespaces are added later by package/library orchestration.
/// Constants retain a type even when no portable folded value is available; that value is `None`,
/// not an extraction error or permission to use the constant in compile-time evaluation.
/// No free-function or method body is included. Struct default expressions retain producer
/// HIR IDs/spans but replace admitted arena references with portable snapshots; consumers must
/// use `InterfaceFieldDefault::import`, not insert producer references into their own arenas.
/// Axis bits are restored for declared callables, but device, scalar-body eligibility, and
/// tensor-policy requirements are attached only by the free-function snapshot path.
///
/// # Errors
///
/// Returns the first analysis diagnostic for an unresolved required function/constant type,
/// unrepresentable type/signature/default, unsupported tensor policy requirement, or route
/// snapshot failure. Unsupported implemented-contract references
/// are omitted instead of failing extraction; missing synthetic companion symbols/types are
/// skipped. No partial interface is returned on error, and the analysis is never mutated.
///
/// # Panics
///
/// Panics if a visited symbol, type ID, or type-level index ID is out of range in its companion
/// arena. Coherent, finite analyzed state is a caller precondition; foreign but in-range IDs
/// cannot be detected by these lookups and may produce an unrelated snapshot.
pub fn extract_file_interface_with_identity(
    analysis: &AnalyzedModule,
    export_names: &[String],
    file_label: &str,
    export_identity: Option<&ExportIdentityContext>,
) -> Result<FileInterface, Diagnostic> {
    let public_exports = export_names.iter().collect::<BTreeSet<_>>();
    let mut interface = FileInterface::new();
    if let Some(ctx) = export_identity {
        interface.identity = Some(InterfaceLibraryIdentity {
            provider: ctx.provider.clone(),
            package: ctx.package.clone(),
            module_path: ctx.module_path.clone(),
        });
    }

    insert_file_export_items(analysis, &public_exports, export_identity, file_label, &mut interface)?;

    // Backward companions have no HIR item. Their signatures must come from the resolver's
    // companion metadata so importers receive the same callable shape as local callers.
    for (_, backward) in analysis.radix_lanes.iter_backward() {
        let name = analysis
            .interner
            .resolve(backward.companion_name)
            .to_owned();
        if !public_exports.contains(&name) {
            continue;
        }
        let Some(symbol) = analysis.resolver.get_symbol(backward.companion_def_id) else {
            continue;
        };
        let Some(ty) = symbol.ty else {
            continue;
        };
        let Type::Func(sig) = analysis.types.get(ty) else {
            continue;
        };
        let callable = snapshot_interface_callable_with_identity(
            sig,
            &analysis.types,
            &analysis.interner,
            &analysis.resolver,
            export_identity.map(identity_for).as_ref(),
        )
        // A synthetic backward companion has no HIR item, so no declaration span exists.
        .map_err(|err| interface_error(file_label, &name, &err, None))?;
        interface.insert(FileExport { name, kind: FileExportKind::Function(callable) });
    }

    // `@ ad` routes are program-wide facts, not export-filtered: a private handler can still
    // serve a route needed by an importer.
    interface.routes = radix_module::semantic::passes::routes::route_exports_with_context(
        &analysis.hir,
        &analysis.types,
        &analysis.interner,
        &analysis.resolver,
        export_identity.map(identity_for).as_ref(),
    )
    .map_err(|err| {
        let mut diagnostic = interface_error(file_label, &err.route, &err.error, Some(err.span))
            .with_arg("member", err.handler)
            .with_arg("type", display_semantic_type(err.ty, analysis));
        if let Some(parameter) = err.parameter {
            diagnostic = diagnostic.with_arg("parameter", parameter);
        }
        diagnostic
    })?;

    interface.comparable_type_params = collect_exported_comparable_type_params(analysis, &public_exports);
    interface.function_param_names = collect_exported_function_param_names(analysis, &public_exports);
    interface.unbound_size_params = radix_module::codegen::collect_ts_unbound_size_params(
        &analysis.hir,
        &analysis.types,
        &analysis.interner,
        &public_exports,
    );
    let mut import_namespaces: handroll::FxHashMap<radix_module::hir::DefId, radix_module::lexer::Symbol> =
        handroll::FxHashMap::default();
    for item in &analysis.hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.selective {
            continue;
        }
        for import_item in &import.items {
            let binding = import_item.alias.unwrap_or(import_item.name);
            import_namespaces.insert(import_item.def_id, binding);
        }
    }
    let module_word_policies = radix_module::hir::module_word_policy_params(
        &analysis.hir,
        &analysis.types,
        &analysis.interner,
        |namespace_def, member| {
            let binding = *import_namespaces.get(&namespace_def)?;
            analysis
                .resolver
                .namespace_file_function_word_policy_params(binding, member)
        },
    );
    for item in &analysis.hir.items {
        let HirItemKind::Function(func) = &item.kind else {
            continue;
        };
        let name = analysis.interner.resolve(func.name);
        if !public_exports.contains(&name.to_owned()) {
            continue;
        }
        if let Some(params) = module_word_policies.get(&item.def_id) {
            interface.word_policy_params.insert(
                name.to_owned(),
                params
                    .iter()
                    .map(|&(index, sym, slot)| (index, analysis.interner.resolve(sym).to_owned(), slot))
                    .collect(),
            );
        }
    }
    interface.shader_contract_roles = collect_exported_shader_contract_roles(analysis, &public_exports);
    interface.module_deprecation = analysis
        .deprecations
        .module
        .as_ref()
        .map(|dep| radix_module::file_interface::InterfaceDeprecation::from_hir(dep, &analysis.interner));
    collect_exported_deprecations(analysis, &public_exports, &mut interface);

    Ok(interface)
}

/// Populate `FileInterface::{deprecated, deprecated_members}` from exported HIR items and members.
fn collect_exported_deprecations(
    analysis: &AnalyzedModule,
    public_exports: &BTreeSet<&String>,
    interface: &mut FileInterface,
) {
    use radix_module::file_interface::InterfaceDeprecation;
    use radix_module::hir::HirItemKind;

    for item in &analysis.hir.items {
        let item_name = match &item.kind {
            HirItemKind::Function(f) => analysis.interner.resolve(f.name),
            HirItemKind::Struct(s) => analysis.interner.resolve(s.name),
            HirItemKind::Enum(e) => analysis.interner.resolve(e.name),
            HirItemKind::Interface(i) => analysis.interner.resolve(i.name),
            HirItemKind::TypeAlias(t) => analysis.interner.resolve(t.name),
            HirItemKind::Constant(c) => analysis.interner.resolve(c.name),
            HirItemKind::Space(s) => analysis.interner.resolve(s.name),
            HirItemKind::Schema(s) => analysis.interner.resolve(s.name),
            HirItemKind::Import(_) => continue,
        };
        if !public_exports.contains(&item_name.to_owned()) {
            continue;
        }
        if let Some(dep) = analysis.deprecations.def(item.def_id) {
            interface
                .deprecated
                .insert(item_name.to_owned(), InterfaceDeprecation::from_hir(dep, &analysis.interner));
        }
        for (owner_def, member_sym, dep) in &analysis.deprecations.members {
            if *owner_def == item.def_id {
                interface.deprecated_members.insert(
                    (item_name.to_owned(), analysis.interner.resolve(*member_sym).to_owned()),
                    InterfaceDeprecation::from_hir(dep, &analysis.interner),
                );
            }
        }
    }
}

/// Copy `@ shader_contract "<role>"` annotations of selected exported functions.
///
/// The role is exporter metadata keyed by export name; malformed or unknown role spellings are
/// omitted here because the defining unit already diagnoses them during analysis.
fn collect_exported_shader_contract_roles(
    analysis: &AnalyzedModule,
    public_exports: &BTreeSet<&String>,
) -> BTreeMap<String, String> {
    let mut roles = BTreeMap::new();
    for item in &analysis.hir.items {
        let radix_module::hir::HirItemKind::Function(function) = &item.kind else {
            continue;
        };
        let name = analysis.interner.resolve(function.name).to_owned();
        if !public_exports.contains(&name) {
            continue;
        }
        let role = item.annotations.iter().find_map(|annotation| {
            annotation
                .shader_contract_role(&analysis.interner)
                .map(|symbol| analysis.interner.resolve(symbol).to_owned())
        });
        if let Some(role) = role {
            roles.insert(name, role);
        }
    }
    roles
}

fn collect_exported_comparable_type_params(
    analysis: &AnalyzedModule,
    public_exports: &BTreeSet<&String>,
) -> BTreeMap<String, Vec<bool>> {
    let mut imported = radix_module::hir::comparable_keys::ImportedComparableParams {
        nominals: analysis.resolver.imported_comparable_nominals().clone(),
        ..Default::default()
    };
    for item in &analysis.hir.items {
        let radix_module::hir::HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if import.selective {
            for import_item in &import.items {
                if let Some(flags) = analysis
                    .resolver
                    .namespace_file_function_comparable_canonical(import.path, import_item.name)
                {
                    imported.nominals.insert(import_item.def_id, flags.to_vec());
                }
                if let Some(names) = analysis
                    .resolver
                    .namespace_file_function_param_names_canonical(import.path, import_item.name)
                {
                    imported
                        .def_func_param_names
                        .insert(import_item.def_id, names.to_vec());
                }
            }
            continue;
        }
        let Some(ns_sym) = analysis.resolver.get_symbol(item.def_id) else {
            continue;
        };
        if ns_sym.kind != radix_module::semantic::SymbolKind::Module {
            continue;
        }
        for member in analysis.resolver.namespace_file_export_names(ns_sym.name) {
            if let Some(flags) = analysis
                .resolver
                .namespace_file_function_comparable_canonical(ns_sym.name, member)
            {
                imported.funcs.insert((item.def_id, member), flags.to_vec());
            }
            if let Some(names) = analysis
                .resolver
                .namespace_file_function_param_names_canonical(ns_sym.name, member)
            {
                imported
                    .ns_func_param_names
                    .insert((item.def_id, member), names.to_vec());
            }
        }
    }
    let comparable_map =
        radix_module::hir::comparable_keys::collect_comparable_type_params(&analysis.hir, &analysis.types, &imported);
    let mut out = BTreeMap::new();
    for item in &analysis.hir.items {
        let name_sym = match &item.kind {
            radix_module::hir::HirItemKind::Function(func) => func.name,
            radix_module::hir::HirItemKind::Struct(strukt) => strukt.name,
            radix_module::hir::HirItemKind::Enum(enum_item) => enum_item.name,
            radix_module::hir::HirItemKind::Interface(iface) => iface.name,
            radix_module::hir::HirItemKind::TypeAlias(alias) => alias.name,
            radix_module::hir::HirItemKind::Space(space) => space.name,
            _ => continue,
        };
        let name = analysis.interner.resolve(name_sym).to_owned();
        if !public_exports.contains(&name) {
            continue;
        }
        if let Some(flags) = comparable_map.get(&item.def_id)
            && flags.iter().any(|flag| *flag)
        {
            out.insert(name, flags.clone());
        }
    }
    out
}

fn collect_exported_function_param_names(
    analysis: &AnalyzedModule,
    public_exports: &BTreeSet<&String>,
) -> BTreeMap<String, Vec<String>> {
    let mut out = BTreeMap::new();
    for item in &analysis.hir.items {
        let radix_module::hir::HirItemKind::Function(func) = &item.kind else {
            continue;
        };
        if func.params.is_empty() {
            continue;
        }
        let name = analysis.interner.resolve(func.name).to_owned();
        if !public_exports.contains(&name) {
            continue;
        }
        let param_names = func
            .params
            .iter()
            .map(|param| analysis.interner.resolve(param.name).to_owned())
            .collect();
        out.insert(name, param_names);
    }
    out
}

/// Populate selected named declarations, keeping member visibility and availability for importers.
///
/// Schemas and import statements are not declaration snapshots. This helper may have inserted
/// earlier exports when an error occurs; its caller owns the temporary interface and discards it.
fn insert_file_export_items(
    analysis: &AnalyzedModule,
    public_exports: &BTreeSet<&String>,
    export_identity: Option<&ExportIdentityContext>,
    file_label: &str,
    interface: &mut FileInterface,
) -> Result<(), Diagnostic> {
    // The portable proof is narrower than general kernel eligibility. Project
    // and close local helper dependencies once so individual exports cannot
    // claim a proof merely from a positive row for a broader function shape.
    let pure_static_helpers = radix_module::semantic::passes::kernel_eligibility::pure_static_helpers(
        &analysis.hir,
        &analysis.types,
        &analysis.kernel_eligibility,
    );
    let scalar_helpers = radix_module::semantic::passes::kernel_eligibility::scalar_f32_helpers(
        &analysis.hir,
        &analysis.types,
        &analysis.kernel_eligibility,
    );
    let family_spaces = family_surface_ids(&analysis.hir);
    for item in &analysis.hir.items {
        let Some(name) = hir_item_name(&item.kind, analysis) else {
            continue;
        };
        if !public_exports.contains(&name) {
            continue;
        }

        let kind = match &item.kind {
            HirItemKind::Function(func) => FileExportKind::Function(snapshot_function(
                item.def_id,
                func,
                &item.annotations,
                analysis,
                file_label,
                item.span,
                export_identity,
                &scalar_helpers,
                &pure_static_helpers,
            )?),
            HirItemKind::TypeAlias(alias) => {
                FileExportKind::TypeAlias(snapshot_alias(alias, analysis, file_label, item.span, export_identity)?)
            }
            HirItemKind::Struct(strukt) => FileExportKind::Struct(snapshot_struct(
                strukt,
                &item.annotations,
                analysis,
                file_label,
                &name,
                item.def_id,
                export_identity,
            )?),
            HirItemKind::Enum(enm) => {
                FileExportKind::Enum(snapshot_enum(enm, analysis, file_label, item.span, export_identity)?)
            }
            HirItemKind::Interface(interface_decl) => {
                let mut nominal = snapshot_interface(interface_decl, analysis, file_label, &name, export_identity)?;
                // Contract recognition crosses import boundaries by the annotation's role,
                // not by a coincidentally matching interface name. Portable HIR decoding
                // drops `HirAnnotation::raw_args`, so fall back to the serialized contract
                // role identities preserved on `analysis.types`.
                nominal.radix_contract =
                    radix_module::semantic::radix_contract::role_from_hir(&item.annotations, &analysis.interner)
                        .or_else(|| {
                            if analysis.types.ordering_contract == Some(item.def_id) {
                                Some(radix_module::semantic::radix_contract::RadixContractRole::Ordering)
                            } else if analysis.types.closing_contract == Some(item.def_id) {
                                Some(radix_module::semantic::radix_contract::RadixContractRole::Closing)
                            } else if analysis.types.sinking_contract == Some(item.def_id) {
                                Some(radix_module::semantic::radix_contract::RadixContractRole::Sinking)
                            } else {
                                None
                            }
                        })
                        .map(|role| role.as_str().to_owned());
                FileExportKind::Interface(nominal)
            }
            HirItemKind::Constant(konst) => {
                let ty = snapshot_const(konst, analysis, file_label, item.span, &name, export_identity)?;
                // Extraction consumes post-analysis HIR, so constant folding has already had
                // its opportunity to turn the initializer into a portable literal value.
                let value = radix_module::semantic::passes::statics::export_value(
                    &konst.value,
                    konst.ty.or(konst.value.ty),
                    &analysis.types,
                    &analysis.interner,
                );
                FileExportKind::Const(ty, value)
            }
            HirItemKind::Space(space) => {
                if family_spaces.contains(&item.def_id)
                    && analysis.types.space_family(item.def_id).is_none()
                    && analysis.types.space_binder(item.def_id).is_none()
                {
                    return Err(interface_error(
                        file_label,
                        &name,
                        &FileInterfaceError::FamilyWitnessUnsupported,
                        Some(item.span),
                    ));
                }
                FileExportKind::Space(snapshot_space(
                    item.def_id,
                    space,
                    analysis,
                    file_label,
                    item.span,
                    export_identity,
                )?)
            }
            HirItemKind::Schema(_) | HirItemKind::Import(_) => continue,
        };

        // Retain unavailable free functions so importers resolve their identity and diagnose
        // a refused use, rather than treating the declaration as an unknown name.
        if let HirItemKind::Function(func) = &item.kind {
            if func.field_walk_template {
                let template = InterfaceFieldWalkTemplate::snapshot(
                    func,
                    &item.annotations,
                    &analysis.types,
                    &analysis.interner,
                    &analysis.resolver,
                    export_identity.map(identity_for).as_ref(),
                )
                .ok();
                interface
                    .field_walk_templates
                    .insert(name.clone(), template);
            }
            if analysis.radix_lanes.lane_for(item.def_id) == Some(radix_module::semantic::RadixLane::Air) {
                interface.air_callables.insert(name.clone());
            }
            let availability: Vec<_> = item
                .annotations
                .iter()
                .filter_map(|annotation| {
                    radix_module::semantic::try_parse_nondum_annotation(annotation, &analysis.interner)
                })
                .collect();
            if !availability.is_empty() {
                interface.unavailable.insert(
                    name.clone(),
                    InterfaceUnavailable::from_availability(&availability, &analysis.interner),
                );
            }
        }
        if matches!(&item.kind, HirItemKind::Struct(_)) {
            if let Some(rows) = analysis
                .resolver
                .snapshot_assoc_size_supplies(item.def_id, &analysis.interner)
            {
                interface.assoc_size_supplies.insert(name.clone(), rows);
            }
        }
        if let HirItemKind::Interface(decl) = &item.kind {
            interface.assoc_size_requirements.insert(
                name.clone(),
                decl.sizes
                    .iter()
                    .map(|size| analysis.interner.resolve(size.name).to_owned())
                    .collect(),
            );
        }
        interface.insert(FileExport { name, kind });
    }
    Ok(())
}

/// Preserve an alias's ordered generic declarations and portable body without expanding its name.
fn snapshot_alias(
    alias: &HirTypeAlias,
    analysis: &AnalyzedModule,
    file_label: &str,
    span: radix_module::lexer::Span,
    export_identity: Option<&ExportIdentityContext>,
) -> Result<InterfaceAliasExport, Diagnostic> {
    let name = analysis.interner.resolve(alias.name).to_owned();
    let def_id = analysis.resolver.lookup(alias.name);
    Ok(InterfaceAliasExport {
        name: name.clone(),
        params: interface_generic_params(def_id, &alias.type_params, analysis, export_identity),
        body: snapshot_interface_type_with_identity(
            alias.ty,
            &analysis.types,
            &analysis.interner,
            &analysis.resolver,
            export_identity.map(identity_for).as_ref(),
        )
        .map_err(|err| interface_error(file_label, &name, &err, Some(span)))?,
    })
}

/// Ordered declaration parameters for an exported type, preserving resolved
/// defaults and scoped policy domains from `resolver.generic_param_descriptors`.
fn interface_generic_params(
    def_id: Option<DefId>,
    params: &[HirTypeParam],
    analysis: &AnalyzedModule,
    export_identity: Option<&ExportIdentityContext>,
) -> Vec<InterfaceGenericParam> {
    if let Some(descriptors) = def_id.and_then(|id| analysis.resolver.generic_param_descriptors(id))
        && descriptors.len() == params.len()
        && let Ok(snapshotted) = radix_module::semantic::file_interface::snapshot_interface_generic_params_with_identity(
            descriptors,
            &analysis.types,
            &analysis.interner,
            &analysis.resolver,
            export_identity.map(identity_for).as_ref(),
        )
    {
        return snapshotted;
    }
    let descriptors = HirTypeParam::descriptors(params);
    radix_module::semantic::file_interface::snapshot_interface_generic_params_with_identity(
        &descriptors,
        &analysis.types,
        &analysis.interner,
        &analysis.resolver,
        export_identity.map(identity_for).as_ref(),
    )
    .unwrap_or_else(|_| {
        params
            .iter()
            .map(|param| InterfaceGenericParam::new(analysis.interner.resolve(param.name), param.kind))
            .collect()
    })
}

/// Snapshot interface methods as public callable requirements; there are no enum payloads here.
/// The caller adds any annotated contract role after constructing the nominal export.
fn snapshot_interface(
    interface: &HirInterface,
    analysis: &AnalyzedModule,
    file_label: &str,
    name: &str,
    export_identity: Option<&ExportIdentityContext>,
) -> Result<InterfaceNominalExport, Diagnostic> {
    let methods = interface
        .methods
        .iter()
        .map(|method| {
            Ok(InterfaceMethodExport {
                name: analysis.interner.resolve(method.name).to_owned(),
                callable: snapshot_interface_method(method, analysis, file_label, name, export_identity)?,
                visibility: MemberVisibility::Public,
                unavailable: Vec::new(),
            })
        })
        .collect::<Result<Vec<_>, Diagnostic>>()?;

    Ok(InterfaceNominalExport {
        name: analysis.interner.resolve(interface.name).to_owned(),
        params: interface_generic_params(
            analysis.resolver.lookup(interface.name),
            &interface.type_params,
            analysis,
            export_identity,
        ),
        methods,
        variants: Vec::new(),
        shared_fields: Vec::new(),
        radix_contract: None,
    })
}

/// Preserve enum variant order, payload fields, and shared fields for imported construction.
/// Enum fields are represented as required public fields without defaults; methods are empty.
/// Payload refusals name the enum as the export and the carrying variant as the member,
/// from the enum declaration's span.
fn snapshot_enum(
    enm: &HirEnum,
    analysis: &AnalyzedModule,
    file_label: &str,
    span: radix_module::lexer::Span,
    export_identity: Option<&ExportIdentityContext>,
) -> Result<InterfaceNominalExport, Diagnostic> {
    let name = analysis.interner.resolve(enm.name).to_owned();
    let variants = enm
        .variants
        .iter()
        .map(|variant| {
            let variant_name = analysis.interner.resolve(variant.name);
            let fields = variant
                .fields
                .iter()
                .map(|field| {
                    snapshot_public_field(
                        field.name,
                        field.ty,
                        analysis,
                        file_label,
                        span,
                        &name,
                        Some(variant_name),
                        export_identity,
                    )
                })
                .collect::<Result<Vec<_>, Diagnostic>>()?;
            Ok(InterfaceEnumVariant { name: variant_name.to_owned(), fields })
        })
        .collect::<Result<Vec<_>, Diagnostic>>()?;
    let shared_fields = enm
        .commune_fields
        .iter()
        .map(|field| {
            snapshot_public_field(field.name, field.ty, analysis, file_label, span, &name, None, export_identity)
        })
        .collect::<Result<Vec<_>, Diagnostic>>()?;
    Ok(InterfaceNominalExport {
        name,
        params: interface_generic_params(
            analysis.resolver.lookup(enm.name),
            &enm.type_params,
            analysis,
            export_identity,
        ),
        methods: Vec::new(),
        variants,
        shared_fields,
        radix_contract: None,
    })
}

/// Snapshot one public payload field shared by enum variants and communes.
/// `span` is the enclosing declaration's span; `label` names the exported
/// declaration (the `export` fact) and `member` the carrying variant, when any.
fn snapshot_public_field(
    field_name: radix_module::lexer::Symbol,
    field_ty: radix_module::semantic::TypeId,
    analysis: &AnalyzedModule,
    file_label: &str,
    span: radix_module::lexer::Span,
    label: &str,
    member: Option<&str>,
    export_identity: Option<&ExportIdentityContext>,
) -> Result<InterfaceStructField, Diagnostic> {
    snapshot_interface_type_with_identity(
        field_ty,
        &analysis.types,
        &analysis.interner,
        &analysis.resolver,
        export_identity.map(identity_for).as_ref(),
    )
    .map(|ty| InterfaceStructField {
        name: analysis.interner.resolve(field_name).to_owned(),
        ty,
        optional: false,
        required: true,
        default: None,
        modifier: None,
        visibility: MemberVisibility::Public,
    })
    .map_err(|err| {
        let mut diagnostic = interface_error(file_label, label, &err, Some(span));
        if let Some(member) = member {
            diagnostic = diagnostic.with_arg("member", member.to_owned());
        }
        diagnostic
    })
}

/// Copy provenance into the schema carrier; no filesystem or identity lookup is involved.
fn identity_for(ctx: &ExportIdentityContext) -> InterfaceLibraryIdentity {
    InterfaceLibraryIdentity {
        provider: ctx.provider.clone(),
        package: ctx.package.clone(),
        module_path: ctx.module_path.clone(),
    }
}

/// Construct an interface-method signature, using `vacuum` when no return type is present.
/// Interface requirements are snapshotted as non-async, non-generator callables with no generics;
/// axis parameters are restored separately because semantic parameter modes do not encode them.
fn snapshot_interface_method(
    method: &HirInterfaceMethod,
    analysis: &AnalyzedModule,
    file_label: &str,
    interface_name: &str,
    export_identity: Option<&ExportIdentityContext>,
) -> Result<radix_module::file_interface::InterfaceCallable, Diagnostic> {
    let ret = method.ret_ty.unwrap_or_else(|| {
        analysis
            .types
            .primitive(radix_module::semantic::Primitive::Void)
    });
    let sig = FuncSig {
        type_params: Vec::new(),
        params: method
            .params
            .iter()
            .map(|param| ParamType {
                ty: param.ty,
                mode: param_mode(param.mode),
                optional: param.optional,
                sponte: param.sponte,
            })
            .collect(),
        ret,
        err: method.err_ty,
        is_async: false,
        is_generator: false,
        is_capturing: method.is_capturing,
        is_pure: method.is_pure,
        is_readonly: method.is_readonly,
        is_static: method.is_static,
    };
    let mut callable = snapshot_interface_callable_with_identity(
        &sig,
        &analysis.types,
        &analysis.interner,
        &analysis.resolver,
        export_identity.map(identity_for).as_ref(),
    )
    .map_err(|err| {
        callable_signature_error(
            &sig,
            &method.params,
            method.span,
            file_label,
            interface_name,
            Some(analysis.interner.resolve(method.name)),
            &err,
            analysis,
            export_identity,
        )
    })?;
    callable.set_axis_params(
        &method
            .params
            .iter()
            .map(|param| param.mode == HirParamMode::Axis)
            .collect::<Vec<_>>(),
    );
    callable.set_default_params(
        &method
            .params
            .iter()
            .map(|param| param.default.is_some())
            .collect::<Vec<_>>(),
    );
    Ok(callable)
}

/// Preserve struct construction and member contracts, including non-public members' visibility.
/// A `sponte` field is optional; otherwise a field is required only if it has no initializer.
/// Default snapshot errors fail extraction, while unrepresentable `implements` entries are dropped.
/// Defaults are restricted to definition-free HIR by `InterfaceFieldDefault::snapshot`; this
/// does not serialize arbitrary initializer code or evaluate it. Member declaration order survives.
fn snapshot_struct(
    strukt: &HirStruct,
    annotations: &[radix_module::hir::HirAnnotation],
    analysis: &AnalyzedModule,
    file_label: &str,
    name: &str,
    def_id: DefId,
    export_identity: Option<&ExportIdentityContext>,
) -> Result<InterfaceStructExport, Diagnostic> {
    let fields = strukt
        .fields
        .iter()
        .filter(|field| {
            !analysis
                .resolver
                .is_forwarded_assoc_size(def_id, field.name)
        })
        .map(|field| {
            let field_name = analysis.interner.resolve(field.name).to_owned();
            Ok(InterfaceStructField {
                name: field_name.clone(),
                ty: snapshot_interface_type_with_identity(
                    field.ty,
                    &analysis.types,
                    &analysis.interner,
                    &analysis.resolver,
                    export_identity.map(identity_for).as_ref(),
                )
                .map_err(|err| interface_error(file_label, name, &err, Some(field.span)))?,
                optional: field.sponte,
                required: !field.sponte && field.init.is_none(),
                default: field
                    .init
                    .as_ref()
                    .map(|init| {
                        snapshot_field_default(field.ty, init, analysis, export_identity)
                            .map_err(|err| field_default_error(file_label, name, &field_name, &err, field.span))
                    })
                    .transpose()?,
                modifier: field.modifier,
                visibility: hir_member_visibility(&field.annotations, &analysis.interner),
            })
        })
        .collect::<Result<Vec<_>, Diagnostic>>()?;

    let annotation_contract = annotation_contract_export(analysis, def_id, name, export_identity);

    // Imported receiver-write evidence seeds the local fixed point: a method that
    // calls an imported mutator on a receiver field is itself a mutator, and local
    // siblings calling it inherit that fact in the same scan. An unknown imported
    // summary seeds as mutating, matching the importer's fail-closed reading.
    let mut imported_writes = radix_module::semantic::passes::MutatingMethods::default();
    for (def, _fields, methods, _) in analysis.resolver.imported_file_structs() {
        for method in methods {
            if method.mutates_receiver.unwrap_or(true) {
                imported_writes.insert((def, method.name));
                imported_writes.insert((def, method.surface_name));
            }
        }
    }
    let receiver_writes = radix_module::semantic::passes::collect_receiver_mutations_with_seed(
        &analysis.hir,
        &analysis.types,
        &analysis.interner,
        &imported_writes,
    );
    let methods = strukt
        .methods
        .iter()
        .map(|method| {
            Ok(InterfaceMethodExport {
                name: analysis.interner.resolve(method.func.name).to_owned(),
                callable: {
                    let mut callable = snapshot_struct_method(method, analysis, file_label, name, export_identity)?;
                    callable.mutates_receiver = if receiver_writes.contains(&(def_id, method.func.name)) {
                        Some(true)
                    } else if radix_module::semantic::passes::proves_no_receiver_mutation(&method.func) {
                        Some(false)
                    } else {
                        None
                    };
                    callable
                },
                visibility: hir_member_visibility(&method.annotations, &analysis.interner),
                unavailable: InterfaceUnavailable::from_availability(
                    &method
                        .annotations
                        .iter()
                        .filter_map(|annotation| {
                            radix_module::semantic::try_parse_nondum_annotation(annotation, &analysis.interner)
                        })
                        .collect::<Vec<_>>(),
                    &analysis.interner,
                ),
            })
        })
        .collect::<Result<Vec<_>, Diagnostic>>()?;

    // A contract with no portable form is dropped: the importer then refuses
    // the genus for that slot (fail closed) instead of guessing.
    let implements = strukt
        .implements
        .iter()
        .filter_map(|contract| {
            radix_module::file_interface::snapshot_contract_ref_with_identity(
                contract,
                &analysis.types,
                &analysis.interner,
                &analysis.resolver,
                export_identity.map(identity_for).as_ref(),
            )
            .ok()
        })
        .collect();

    Ok(InterfaceStructExport {
        is_json: annotations
            .iter()
            .any(|annotation| analysis.interner.resolve(annotation.family) == "json"),
        implements,
        name: analysis.interner.resolve(strukt.name).to_owned(),
        params: interface_generic_params(Some(def_id), &strukt.type_params, analysis, export_identity),
        fields,
        methods,
        annotation_contract,
    })
}

/// Snapshot a struct field's default initializer into a portable `InterfaceFieldDefault`.
///
/// `InterfaceFieldDefault::snapshot` intentionally refuses `Path` expressions so raw unresolved
/// `DefId`s never cross a module boundary. For source-preserving analyses (such as portable HIR
/// or FHIR builds), a field default referencing an immutable, already checked, same-module
/// signed-integer `HirConst` stays a `Path(def_id)` even though the constant's own initializer
/// has been folded to a literal. Inline that folded integer literal here, retargeted to the field
/// type while retaining the field initializer's node identity and span.
fn snapshot_field_default(
    field_ty: radix_module::semantic::TypeId,
    init: &radix_module::hir::HirExpression,
    analysis: &AnalyzedModule,
    export_identity: Option<&ExportIdentityContext>,
) -> Result<InterfaceFieldDefault, FileInterfaceError> {
    let resolved = resolve_same_module_int_const_default(field_ty, init, analysis);
    let expr = resolved.as_ref().unwrap_or(init);
    InterfaceFieldDefault::snapshot(
        expr,
        &analysis.types,
        &analysis.interner,
        &analysis.resolver,
        export_identity.map(identity_for).as_ref(),
    )
}

/// Resolve `Path(def_id)` to a definition-free integer literal (or negated integer literal) when
/// `def_id` denotes an immutable, already checked, same-module signed-integer `HirConst` whose
/// type matches `field_ty` and whose value is already folded.
fn resolve_same_module_int_const_default(
    field_ty: radix_module::semantic::TypeId,
    init: &radix_module::hir::HirExpression,
    analysis: &AnalyzedModule,
) -> Option<radix_module::hir::HirExpression> {
    use radix_module::hir::{HirExpression, HirExpressionKind, HirLiteral, HirUnOp};

    let HirExpressionKind::Path(def_id) = init.kind else {
        return None;
    };
    let konst = analysis
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Constant(konst) if item.def_id == def_id => Some(konst),
            _ => None,
        })?;
    if konst.mutable || konst.is_await || konst.statica.is_none() {
        return None;
    }
    let const_ty = konst.ty?;
    let init_ty = init.ty?;
    let value_ty = konst.value.ty?;
    if !is_signed_int_type(&analysis.types, const_ty)
        || !analysis.types.equals(const_ty, field_ty)
        || !analysis.types.equals(init_ty, field_ty)
        || !analysis.types.equals(value_ty, const_ty)
    {
        return None;
    }
    let symbol = analysis.resolver.get_symbol(def_id)?;
    if symbol.mutable || symbol.kind != radix_module::semantic::SymbolKind::Local {
        return None;
    }
    if let Some(sym_ty) = symbol.ty
        && !analysis.types.equals(sym_ty, const_ty)
    {
        return None;
    }
    let kind = match &konst.value.kind {
        HirExpressionKind::Literal(lit @ (HirLiteral::Int(_) | HirLiteral::BigInt(_))) => {
            HirExpressionKind::Literal(lit.clone())
        }
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => match &inner.kind {
            HirExpressionKind::Literal(lit @ (HirLiteral::Int(_) | HirLiteral::BigInt(_))) => HirExpressionKind::Unary(
                HirUnOp::Neg,
                Box::new(HirExpression {
                    id: inner.id,
                    kind: HirExpressionKind::Literal(lit.clone()),
                    ty: Some(field_ty),
                    span: init.span,
                }),
            ),
            _ => return None,
        },
        _ => return None,
    };
    Some(HirExpression { id: init.id, kind, ty: Some(field_ty), span: init.span })
}

/// Whether `ty` is a signed-integer type (bare `signed`/`int` or a fixed signed width),
/// peeling acyclic type aliases.
fn is_signed_int_type(types: &radix_module::semantic::TypeTable, mut ty: radix_module::semantic::TypeId) -> bool {
    let mut seen = BTreeSet::new();
    while seen.insert(ty.0) {
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::Primitive(radix_module::semantic::Primitive::Int | radix_module::semantic::Primitive::Signed) => {
                return true;
            }
            Type::SizedNumeric(radix_module::semantic::Primitive::Int, width) => return width.is_signed_int(),
            _ => return false,
        }
    }
    false
}

/// Snapshot a method's explicit parameters, generics, exits, async/generator flags, and axis bits.
/// As with interface methods, an absent HIR return annotation is represented as `vacuum`.
fn snapshot_struct_method(
    method: &radix_module::hir::HirMethod,
    analysis: &AnalyzedModule,
    file_label: &str,
    struct_name: &str,
    export_identity: Option<&ExportIdentityContext>,
) -> Result<radix_module::file_interface::InterfaceCallable, Diagnostic> {
    let ret = method.func.ret_ty.unwrap_or_else(|| {
        analysis
            .types
            .primitive(radix_module::semantic::Primitive::Void)
    });
    let sig = FuncSig {
        type_params: analysis
            .resolver
            .generic_param_descriptors(method.def_id)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| HirTypeParam::descriptors(&method.func.type_params)),
        params: method
            .func
            .params
            .iter()
            .map(|param| ParamType {
                ty: param.ty,
                mode: param_mode(param.mode),
                optional: param.optional,
                sponte: param.sponte,
            })
            .collect(),
        ret,
        err: method.func.err_ty,
        is_async: method.func.is_async,
        is_generator: method.func.is_generator,
        is_capturing: method.func.is_capturing,
        is_pure: method.func.is_pure,
        is_readonly: method.func.is_readonly,
        is_static: method.func.is_static,
    };
    let mut callable = snapshot_interface_callable_with_identity(
        &sig,
        &analysis.types,
        &analysis.interner,
        &analysis.resolver,
        export_identity.map(identity_for).as_ref(),
    )
    .map_err(|err| {
        callable_signature_error(
            &sig,
            &method.func.params,
            method.span,
            file_label,
            struct_name,
            Some(analysis.interner.resolve(method.func.name)),
            &err,
            analysis,
            export_identity,
        )
    })?;
    callable.set_axis_params(
        &method
            .func
            .params
            .iter()
            .map(|param| param.mode == HirParamMode::Axis)
            .collect::<Vec<_>>(),
    );
    callable.set_default_params(
        &method
            .func
            .params
            .iter()
            .map(|param| param.default.is_some())
            .collect::<Vec<_>>(),
    );
    Ok(callable)
}

/// Find annotation-contract metadata by definition, falling back to its resolved export name.
/// `None` means no matching registry entry. Portable qualification is attached only when the caller
/// supplied an identity context; field order and optionality come from the analyzed registry.
fn annotation_contract_export(
    analysis: &AnalyzedModule,
    def_id: DefId,
    export_name: &str,
    export_identity: Option<&ExportIdentityContext>,
) -> Option<InterfaceAnnotationContract> {
    let contract = analysis
        .annotation_contracts
        .registry
        .get(def_id)
        .or_else(|| {
            analysis
                .annotation_contracts
                .registry
                .iter()
                .find(|contract| analysis.interner.resolve(contract.name) == export_name)
        })?;

    let fields = contract
        .fields
        .iter()
        .map(|field| InterfaceAnnotationContractField {
            name: analysis.interner.resolve(field.name).to_owned(),
            ty: field.ty.as_str().to_owned(),
            optional: field.optional,
        })
        .collect();

    let qualified_identity = export_identity.map(|ctx| InterfaceQualifiedIdentity {
        provider: ctx.provider.clone(),
        package: ctx.package.clone(),
        module_path: ctx.module_path.clone(),
        export_name: export_name.to_owned(),
    });

    Some(InterfaceAnnotationContract { target: contract.target.as_str().to_owned(), fields, qualified_identity })
}

/// Snapshot a free function with its resolved return type and analyzed device/tensor requirements.
/// Unlike method snapshotting, an absent return type is an error, not an implicit `vacuum`.
/// `fn_span` is the declaration's source span, used when a signature piece has none of its own.
#[allow(clippy::too_many_arguments)]
fn snapshot_function(
    def_id: DefId,
    func: &HirFunction,
    annotations: &[radix_module::hir::HirAnnotation],
    analysis: &AnalyzedModule,
    file_label: &str,
    fn_span: radix_module::lexer::Span,
    export_identity: Option<&ExportIdentityContext>,
    scalar_helpers: &handroll::FxHashSet<DefId>,
    pure_static_helpers: &handroll::FxHashSet<DefId>,
) -> Result<radix_module::file_interface::InterfaceCallable, Diagnostic> {
    let name = analysis.interner.resolve(func.name);
    let ret = match func.ret_ty {
        Some(ty) => ty,
        None if func.field_walk_template => analysis
            .types
            .primitive(radix_module::semantic::Primitive::Void),
        None => {
            return Err(Diagnostic::from_id_bridged_with_message(
                DiagnosticId::PackageBuildFailed,
                format!("public export `{name}` in `{file_label}` does not have a resolved return type"),
            )
            .with_phase(DiagnosticPhase::Analysis)
            .with_file(file_label.to_owned())
            .with_span(fn_span));
        }
    };
    let sig = FuncSig {
        type_params: analysis
            .resolver
            .generic_param_descriptors(def_id)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| HirTypeParam::descriptors(&func.type_params)),
        params: func
            .params
            .iter()
            .map(|param| ParamType {
                ty: param.ty,
                mode: param_mode(param.mode),
                optional: param.optional,
                sponte: param.sponte,
            })
            .collect(),
        ret,
        err: func.err_ty,
        is_async: func.is_async,
        is_generator: func.is_generator,
        is_capturing: func.is_capturing,
        is_pure: func.is_pure,
        is_readonly: func.is_readonly,
        is_static: func.is_static,
    };
    let mut callable = snapshot_interface_callable_with_identity(
        &sig,
        &analysis.types,
        &analysis.interner,
        &analysis.resolver,
        export_identity.map(identity_for).as_ref(),
    )
    .map_err(|err| {
        callable_signature_error(
            &sig,
            &func.params,
            fn_span,
            file_label,
            name,
            None,
            &err,
            analysis,
            export_identity,
        )
    })?;
    callable.set_axis_params(
        &func
            .params
            .iter()
            .map(|param| param.mode == HirParamMode::Axis)
            .collect::<Vec<_>>(),
    );
    callable.set_default_params(
        &func
            .params
            .iter()
            .map(|param| param.default.is_some())
            .collect::<Vec<_>>(),
    );
    // Device role, launch visibility, and body availability must travel with the signature.
    // Otherwise an importer cannot distinguish a device declaration from an ordinary callable.
    if let Some(contract) = device_contract_from_hir(func, annotations, &analysis.interner) {
        callable.device = Some(contract);
    }
    // Only analyzed, closed ordinary bodies establish a portable positive
    // proof. Imported or generic dependencies remain absent until discharged.
    if !func.is_kernel
        && func.body.is_some()
        && func.type_params.is_empty()
        && (scalar_helpers.contains(&def_id) || pure_static_helpers.contains(&def_id))
    {
        callable.eligibility = Some(InterfaceEligibilityContract {
            proof: if pure_static_helpers.contains(&def_id) {
                InterfaceEligibilityProof::PureStaticV1
            } else {
                InterfaceEligibilityProof::ScalarF32V1
            },
            body: InterfaceBodyChannel::Source,
        });
    }
    // FuncSig alone has no body-policy obligations. Carry these analyzed facts
    // explicitly so an importer cannot accept a signature while losing a required policy slot.
    callable.tensor_edge_policy_requirements = analysis
        .tensor_edge_policies
        .function_requirements
        .get(&def_id)
        .into_iter()
        .flatten()
        .map(|requirement| {
            // The portable requirement names a generic policy parameter, not a concrete policy.
            // Peel aliases before checking that shape so an alias does not hide the parameter.
            let mut policy_type = requirement.policy_type;
            while let Type::Alias(_, inner) = analysis.types.get(policy_type) {
                policy_type = *inner;
            }
            let Type::Param(policy_param) = analysis.types.get(policy_type) else {
                return Err(interface_error(
                    file_label,
                    name,
                    &FileInterfaceError::TensorEdgePolicyRequirementUnsupported,
                    Some(fn_span),
                ));
            };
            Ok(InterfaceTensorEdgePolicyRequirement {
                policy_param: analysis.interner.resolve(*policy_param).to_owned(),
                element_type: snapshot_interface_type_with_identity(
                    requirement.element_type,
                    &analysis.types,
                    &analysis.interner,
                    &analysis.resolver,
                    export_identity.map(identity_for).as_ref(),
                )
                .map_err(|err| interface_error(file_label, name, &err, Some(fn_span)))?,
                rank: requirement.rank,
            })
        })
        .collect::<Result<Vec<_>, Diagnostic>>()?;
    if !callable.eligibility_contract_valid() {
        callable.eligibility = None;
    }
    Ok(callable)
}

/// Device contract for a nucleum declaration; `None` means there is no nucleum role.
///
/// `@ publica` grants public launch visibility; otherwise the device function is private. A
/// present HIR body yields `Source`, not serialized body contents; an absent body yields `Missing`.
fn device_contract_from_hir(
    func: &HirFunction,
    annotations: &[radix_module::hir::HirAnnotation],
    interner: &radix_module::lexer::Interner,
) -> Option<InterfaceDeviceContract> {
    if !func.is_kernel {
        return None;
    }
    let visibility = if annotations
        .iter()
        .any(|annotation| interner.resolve(annotation.family) == "publica")
    {
        InterfaceDeviceVisibility::Public
    } else {
        InterfaceDeviceVisibility::Private
    };
    let body = if func.body.is_some() {
        InterfaceBodyChannel::Source
    } else {
        InterfaceBodyChannel::Missing
    };
    Some(InterfaceDeviceContract { role: InterfaceDeviceRole::Kernel, visibility, body })
}

/// Snapshot the declared constant type, falling back to the analyzed initializer's type.
fn snapshot_const(
    konst: &HirConst,
    analysis: &AnalyzedModule,
    file_label: &str,
    span: radix_module::lexer::Span,
    name: &str,
    export_identity: Option<&ExportIdentityContext>,
) -> Result<radix_module::file_interface::InterfaceTypeSnapshot, Diagnostic> {
    let ty = konst.ty.or(konst.value.ty).ok_or_else(|| {
        Diagnostic::from_id_bridged_with_message(
            DiagnosticId::PackageBuildFailed,
            format!("public export `{name}` in `{file_label}` does not have a resolved constant type"),
        )
        .with_phase(DiagnosticPhase::Analysis)
        .with_file(file_label.to_owned())
        .with_span(span)
    })?;
    snapshot_interface_type_with_identity(
        ty,
        &analysis.types,
        &analysis.interner,
        &analysis.resolver,
        export_identity.map(identity_for).as_ref(),
    )
    .map_err(|err| interface_error(file_label, name, &err, Some(span)))
}

/// Translate access modes; axis parameters use owned semantics plus a separate per-parameter flag.
fn param_mode(mode: HirParamMode) -> SemanticParamMode {
    match mode {
        HirParamMode::Owned | HirParamMode::Axis => SemanticParamMode::Owned,
        HirParamMode::Ref => SemanticParamMode::Ref,
        HirParamMode::Mut => SemanticParamMode::MutRef,
        HirParamMode::From => SemanticParamMode::Move,
    }
}

/// Snapshot one computational space declaration with ordered axes and zero-arg methods.
fn snapshot_space(
    item_def_id: DefId,
    space: &HirSpaceDecl,
    analysis: &AnalyzedModule,
    file_label: &str,
    span: radix_module::lexer::Span,
    export_identity: Option<&ExportIdentityContext>,
) -> Result<InterfaceSpaceExport, Diagnostic> {
    let name = analysis.interner.resolve(space.name).to_owned();
    let def_id = analysis.resolver.lookup(space.name);
    let mut axes = Vec::with_capacity(space.axes.len());
    for axis in &space.axes {
        let axis_name = analysis.interner.resolve(axis.name).to_owned();
        let ty = snapshot_interface_type_with_identity(
            axis.ty,
            &analysis.types,
            &analysis.interner,
            &analysis.resolver,
            export_identity.map(identity_for).as_ref(),
        )
        .map_err(|err| interface_error(file_label, &format!("{name}.{axis_name}"), &err, Some(span)))?;
        axes.push(InterfaceSpaceAxis { name: axis_name, ty });
    }
    let mut methods = Vec::with_capacity(space.methods.len());
    for method in &space.methods {
        let method_name = analysis.interner.resolve(method.name).to_owned();
        let ret = snapshot_interface_type_with_identity(
            method.ret_ty,
            &analysis.types,
            &analysis.interner,
            &analysis.resolver,
            export_identity.map(identity_for).as_ref(),
        )
        .map_err(|err| interface_error(file_label, &format!("{name}.{method_name}"), &err, Some(method.span)))?;
        methods.push(InterfaceSpaceMethod { name: method_name, ret });
    }
    let domain = analysis
        .types
        .space_domain(item_def_id)
        .map(|spec| {
            snapshot_space_domain_with_identity(
                spec,
                &analysis.types,
                &analysis.interner,
                &analysis.resolver,
                export_identity.map(identity_for).as_ref(),
            )
            .map_err(|err| interface_error(file_label, &name, &err, Some(span)))
        })
        .transpose()?;
    let mapping = analysis
        .types
        .space_mapping(item_def_id)
        .map(|spec| {
            let identity = export_identity.map(identity_for);
            let snapshot = |reference| {
                radix_module::file_interface::snapshot_space_ref(
                    reference,
                    &analysis.types,
                    &analysis.interner,
                    Some(&analysis.resolver),
                    identity.as_ref(),
                )
            };
            Ok::<_, radix_module::file_interface::FileInterfaceError>(
                radix_module::file_interface::InterfaceSpaceMapping {
                    type_param_names: spec
                        .type_param_names
                        .iter()
                        .map(|name| analysis.interner.resolve(*name).to_owned())
                        .collect(),
                    domain: snapshot(&spec.domain)?,
                    codomain: snapshot(&spec.codomain)?,
                    alias: spec.alias.as_ref().map(snapshot).transpose()?,
                },
            )
        })
        .transpose()
        .map_err(|err| interface_error(file_label, &name, &err, Some(span)))?;
    let relation = analysis
        .types
        .space_relation(item_def_id)
        .map(|reference| {
            radix_module::file_interface::snapshot_space_ref(
                reference,
                &analysis.types,
                &analysis.interner,
                Some(&analysis.resolver),
                export_identity.map(identity_for).as_ref(),
            )
        })
        .transpose()
        .map_err(|err| interface_error(file_label, &name, &err, Some(span)))?;
    let identity_ref = export_identity.map(identity_for);
    let space_param_defs: Vec<DefId> = space.type_params.iter().map(|param| param.def_id).collect();
    let mut value_params = Vec::with_capacity(space.value_params.len());
    for param in &space.value_params {
        let param_name = analysis.interner.resolve(param.name).to_owned();
        let ty = radix_module::file_interface::snapshot_interface_type_with_params(
            param.ty,
            &analysis.types,
            &analysis.interner,
            &analysis.resolver,
            identity_ref.as_ref(),
            &space_param_defs,
        )
        .map_err(|err| interface_error(file_label, &format!("{name}({param_name})"), &err, Some(param.span)))?;
        let used = analysis
            .types
            .space_family(item_def_id)
            .and_then(|spec| {
                spec.value_params
                    .iter()
                    .find(|vp| vp.def_id == param.def_id)
            })
            .is_some_and(|vp| vp.used);
        value_params.push(radix_module::file_interface::InterfaceSpaceValueParam { name: param_name, ty, used });
    }
    let family = analysis
        .types
        .space_family(item_def_id)
        .map(|spec| {
            radix_module::file_interface::snapshot_space_family_with_identity(
                spec,
                &analysis.types,
                &analysis.interner,
                &analysis.resolver,
                identity_ref.as_ref(),
            )
            .map_err(|err| interface_error(file_label, &name, &err, Some(span)))
        })
        .transpose()?;
    let binder = analysis
        .types
        .space_binder(item_def_id)
        .map(|spec| {
            radix_module::file_interface::snapshot_space_binder_with_identity(
                spec,
                &analysis.types,
                &analysis.interner,
                &analysis.resolver,
                identity_ref.as_ref(),
            )
            .map_err(|err| interface_error(file_label, &name, &err, Some(span)))
        })
        .transpose()?;
    Ok(InterfaceSpaceExport {
        name,
        params: interface_generic_params(def_id, &space.type_params, analysis, export_identity),
        witness_kinds: space.witness_kinds.clone(),
        value_params,
        axes,
        methods,
        is_derived: space.derived.is_some(),
        domain,
        mapping,
        relation,
        family,
        binder,
    })
}

/// Family binders are not represented by the current file-interface schema.
/// Follow derived operands so a partial alias cannot escape as an ordinary space.
pub(super) fn family_surface_ids(hir: &radix_module::hir::HirModule) -> handroll::FxHashSet<DefId> {
    use radix_module::hir::{HirSpaceExpr, HirSpaceExprKind};
    fn dependencies(expr: &HirSpaceExpr, pending: &mut Vec<DefId>) -> bool {
        match &expr.kind {
            HirSpaceExprKind::Named { def_id: Some(id), .. } => pending.push(*id),
            HirSpaceExprKind::Named { def_id: None, .. } => {}
            HirSpaceExprKind::Apply { .. } | HirSpaceExprKind::Binder { .. } => return true,
            HirSpaceExprKind::Paren(inner)
            | HirSpaceExprKind::Specialize { base: inner, .. }
            | HirSpaceExprKind::Refine { base: inner, .. } => return dependencies(inner, pending),
            HirSpaceExprKind::Binary { left, right, .. }
            | HirSpaceExprKind::Relation { left, right }
            | HirSpaceExprKind::Mapping { domain: left, codomain: right } => {
                return dependencies(left, pending) || dependencies(right, pending);
            }
        }
        false
    }
    let mut dependents: handroll::FxHashMap<DefId, Vec<DefId>> = handroll::FxHashMap::default();
    let mut pending = Vec::new();
    for item in &hir.items {
        let HirItemKind::Space(space) = &item.kind else {
            continue;
        };
        let mut refs = Vec::new();
        let applied = space
            .derived
            .as_ref()
            .is_some_and(|expr| dependencies(expr, &mut refs));
        if applied || !space.value_params.is_empty() || space.witness_kinds.iter().any(Option::is_some) {
            pending.push(item.def_id);
        }
        for dependency in refs {
            dependents.entry(dependency).or_default().push(item.def_id);
        }
    }
    let mut families = handroll::FxHashSet::default();
    while let Some(id) = pending.pop() {
        if families.insert(id)
            && let Some(next) = dependents.get(&id)
        {
            pending.extend(next.iter().copied());
        }
    }
    families
}

/// Resolve a declaration's name with its own interner; schemas and imports have no export here.
fn hir_item_name(item: &HirItemKind, analysis: &AnalyzedModule) -> Option<String> {
    let name = match item {
        HirItemKind::Function(func) => analysis.interner.resolve(func.name),
        HirItemKind::Struct(strukt) => analysis.interner.resolve(strukt.name),
        HirItemKind::Enum(enm) => analysis.interner.resolve(enm.name),
        HirItemKind::Interface(interface) => analysis.interner.resolve(interface.name),
        HirItemKind::TypeAlias(alias) => analysis.interner.resolve(alias.name),
        HirItemKind::Space(space) => analysis.interner.resolve(space.name),
        HirItemKind::Schema(_) | HirItemKind::Import(_) => return None,
        HirItemKind::Constant(konst) => analysis.interner.resolve(konst.name),
    };
    Some(name.to_owned())
}

/// Build the E1754 diagnostic for one failed struct field-default snapshot.
///
/// Reuses `interface_error` for the diagnostic identity, file, span, `export`,
/// and structured `reason`, adds the field spelling as `member` and the empty
/// `field_default` presence marker (matching `W0036`'s `rename` marker) so
/// locale packs append initializer-specific guidance without interpolating an
/// internal identifier or raw `FileInterfaceError` `Debug` output into prose.
fn field_default_error(
    file_label: &str,
    export_name: &str,
    field_name: &str,
    err: &FileInterfaceError,
    span: radix_module::lexer::Span,
) -> Diagnostic {
    let mut diagnostic = interface_error(file_label, export_name, err, Some(span))
        .with_arg("member", field_name.to_owned())
        .with_arg("field_default", "");
    diagnostic.message = format!(
        "public export `{export_name}` member `{field_name}` in `{file_label}` has a default initializer that cannot be represented in a file interface"
    );
    diagnostic
}

/// Snapshot the declared constant type/// Describe a portable-schema failure with stable issue/export/reason arguments and file context.
///
/// `span` is the offending declaration's (or member's, or parameter's) source span in the
/// originating analysis; every caller in this file has one, so `None` is only for synthetic
/// companions that have no HIR item.
fn interface_error(
    file_label: &str,
    export_name: &str,
    err: &FileInterfaceError,
    span: Option<radix_module::lexer::Span>,
) -> Diagnostic {
    // An issue-bearing package diagnostic without a matching locale row renders as a compact
    // header. This issue has no row, so keep it uncoded to show the explanation even without a
    // pack. Named arguments retain its machine-readable identity.
    let mut diagnostic = Diagnostic::from_id_bridged_with_message(
        radix_module::diagnostics::DiagnosticId::InterfaceExportUnrepresentable,
        format!("public export `{export_name}` in `{file_label}` cannot be represented in a file interface: {err:?}"),
    )
    .with_phase(DiagnosticPhase::Analysis)
    .with_file(file_label.to_owned())
    .with_arg("export", export_name.to_owned())
    .with_arg("reason", format!("{err:?}"));
    if let Some(span) = span {
        diagnostic = diagnostic.with_span(span);
    }
    diagnostic
}

/// The identified unrepresentable piece of a failed callable signature.
struct SignatureOffender {
    /// Most precise source span available: the offending parameter's own span when identified,
    /// otherwise the callable declaration's span.
    span: radix_module::lexer::Span,
    /// Offending value-parameter or generic-parameter name, when the piece is a parameter.
    param: Option<String>,
    /// Offending type's display spelling, when known. A `mut` or `ref` value parameter carries
    /// its source access marker so the diagnostic names the modifier with the type.
    ty: Option<String>,
}

/// Name one definition from the originating analysis, falling back to its raw definition number.
fn def_display_name(def_id: DefId, analysis: &AnalyzedModule) -> String {
    analysis.resolver.get_symbol(def_id).map_or_else(
        || format!("def{}", def_id.0),
        |symbol| analysis.interner.resolve(symbol.name).to_owned(),
    )
}

/// Display the originating analysis's spelling of one semantic type for the E1754 facts.
fn display_semantic_type(ty: radix_module::semantic::TypeId, analysis: &AnalyzedModule) -> String {
    radix_module::semantic::format_faber_type(ty, &analysis.types, &analysis.interner, &|def_id| {
        def_display_name(def_id, analysis)
    })
}

/// Display a generic parameter's implemented-contract bound. A refusing OneOf names its failing
/// option through the type probe instead; the other constraint shapes never refuse.
fn constraint_display(constraint: &radix_types::TypeParamConstraint, analysis: &AnalyzedModule) -> Option<String> {
    match constraint {
        radix_types::TypeParamConstraint::Implements(bounds) => Some(
            bounds
                .iter()
                .map(|bound| def_display_name(bound.contract, analysis))
                .collect::<Vec<_>>()
                .join(" ∩ "),
        ),
        _ => None,
    }
}

/// Source access marker of one parameter mode, as written in a declaration head.
fn param_mode_prefix(mode: HirParamMode) -> &'static str {
    match mode {
        HirParamMode::Mut => "mut ",
        HirParamMode::Ref => "ref ",
        HirParamMode::Owned | HirParamMode::Axis | HirParamMode::From => "",
    }
}

/// Identify the first unrepresentable piece of a failed callable signature.
///
/// Probes the signature in the same order `snapshot_interface_callable_inner` walks it —
/// generic-parameter constraints and defaults, value parameters, return type, alternate exit —
/// so the reported piece is the one that failed. Every probe re-runs the read-only snapshot
/// conversion over the originating analysis; identification never mutates anything. `params`
/// are the HIR declarations the signature was built from, in the same order as `sig.params`;
/// their names and spans are not part of a `FuncSig`.
fn callable_signature_offender(
    sig: &FuncSig,
    params: &[HirParam],
    declaration_span: radix_module::lexer::Span,
    analysis: &AnalyzedModule,
    export_identity: Option<&ExportIdentityContext>,
) -> SignatureOffender {
    let identity = export_identity.map(identity_for);
    let probe = |ty: radix_module::semantic::TypeId| {
        snapshot_interface_type_with_identity(
            ty,
            &analysis.types,
            &analysis.interner,
            &analysis.resolver,
            identity.as_ref(),
        )
    };
    for descriptor in &sig.type_params {
        // Probe the constraint through the same portable conversion the callable snapshot
        // walks — an `implet` bound and a OneOf option that refuses the type snapshot both
        // reject here — instead of matching one variant; the generic-param probe still
        // covers unportable defaults.
        let constraint_refuses = snapshot_interface_type_param_constraint_with_identity(
            &descriptor.constraint,
            &analysis.types,
            &analysis.interner,
            &analysis.resolver,
            identity.as_ref(),
        )
        .is_err();
        let default_unportable =
            radix_module::semantic::file_interface::snapshot_interface_generic_params_with_identity(
                std::slice::from_ref(descriptor),
                &analysis.types,
                &analysis.interner,
                &analysis.resolver,
                identity.as_ref(),
            )
            .is_err();
        if constraint_refuses || default_unportable {
            // A refusing OneOf names the option that fails the type probe; an `implet`
            // bound names the required contract. A constraint that passes leaves a
            // refusing type default as the offender.
            let ty = if constraint_refuses {
                match &descriptor.constraint {
                    radix_types::TypeParamConstraint::OneOf(options) => options
                        .iter()
                        .find(|option| probe(**option).is_err())
                        .map(|option| display_semantic_type(*option, analysis)),
                    constraint => constraint_display(constraint, analysis),
                }
            } else {
                match &descriptor.default {
                    Some(radix_types::SemanticGenericParamDefault::Type(default)) => {
                        Some(display_semantic_type(*default, analysis))
                    }
                    _ => None,
                }
            };
            return SignatureOffender {
                span: declaration_span,
                param: Some(analysis.interner.resolve(descriptor.name).to_owned()),
                ty,
            };
        }
    }
    for (param_type, hir_param) in sig.params.iter().zip(params) {
        if probe(param_type.ty).is_err() {
            return SignatureOffender {
                span: hir_param.span,
                param: Some(analysis.interner.resolve(hir_param.name).to_owned()),
                ty: Some(format!(
                    "{}{}",
                    param_mode_prefix(hir_param.mode),
                    display_semantic_type(param_type.ty, analysis)
                )),
            };
        }
    }
    if probe(sig.ret).is_err() {
        return SignatureOffender {
            span: declaration_span,
            param: None,
            ty: Some(display_semantic_type(sig.ret, analysis)),
        };
    }
    if let Some(err_ty) = sig.err
        && probe(err_ty).is_err()
    {
        return SignatureOffender {
            span: declaration_span,
            param: None,
            ty: Some(display_semantic_type(err_ty, analysis)),
        };
    }
    SignatureOffender { span: declaration_span, param: None, ty: None }
}

/// Build the E1754 diagnostic for one failed callable signature.
///
/// Names the exported declaration, the offending member and parameter/type when identified,
/// and points at the most precise source span available. `member` is the method name when the
/// callable belongs to a struct or interface export rather than being the export itself.
fn callable_signature_error(
    sig: &FuncSig,
    params: &[HirParam],
    declaration_span: radix_module::lexer::Span,
    file_label: &str,
    export_name: &str,
    member: Option<&str>,
    err: &FileInterfaceError,
    analysis: &AnalyzedModule,
    export_identity: Option<&ExportIdentityContext>,
) -> Diagnostic {
    let offender = callable_signature_offender(sig, params, declaration_span, analysis, export_identity);
    let mut diagnostic = interface_error(file_label, export_name, err, Some(offender.span));
    if let Some(member) = member {
        diagnostic = diagnostic.with_arg("member", member.to_owned());
    }
    // The argument is named `parameter`, not `param`: packs bind the keyword
    // `param`, and an optional placeholder would fall back to it when absent.
    if let Some(param) = offender.param {
        diagnostic = diagnostic.with_arg("parameter", param);
    }
    if let Some(ty) = offender.ty {
        diagnostic = diagnostic.with_arg("type", ty);
    }
    diagnostic
}

/// Verify the compatibility entry points before admitting a required console dependency.
/// The caller supplies a snapshot from successful provider analysis, not a syntax probe.
pub fn validate_deprecated_console_interface(interface: &FileInterface) -> Result<(), &'static str> {
    use radix_module::file_interface::{InterfaceAppliedArg, InterfaceTypeSnapshot as Snapshot};
    use radix_module::semantic::Primitive;

    let lookup = |name: &str| interface.exports.get(name).map(|export| &export.kind);
    let text = Snapshot::Primitive(Primitive::String);
    let Some(FileExportKind::Function(read)) = lookup("read_line") else {
        return Err("Norma console must export read_line()");
    };
    if !read.params.is_empty()
        || !read.type_params.is_empty()
        || read.is_async
        || read.is_generator
        || read.err.is_some()
        || *read.ret != Snapshot::Option(Box::new(text.clone()))
    {
        return Err("Norma console read_line() must return optional text");
    }
    for member in ["out", "err"] {
        let Some(FileExportKind::Const(Snapshot::Nominal(nominal), _)) = lookup(member) else {
            return Err("Norma console must export out and err sink constants");
        };
        let Some(FileExportKind::Struct(sink)) = lookup(&nominal.name) else {
            return Err("Norma console constant must name an exported sink struct");
        };
        if !sink.implements.iter().any(|contract| {
            matches!(contract, Snapshot::Applied(base, args)
                if matches!(base.as_ref(), Snapshot::Nominal(owner)
                    if owner.identity.as_ref().is_some_and(|id| id.module_path == ["sink"]
                        && (id.provider == "norma" || (id.provider == "package" && id.package.as_deref() == Some("norma"))))
                        && owner.name == "Sink")
                    && args.as_slice() == [InterfaceAppliedArg::Type(text.clone())])
        }) || !sink.methods.iter().any(|method| {
            let callable = &method.callable;
            method.name == "sink"
                && matches!(callable.params.as_slice(), [item] if item.ty == text)
                && *callable.ret == Snapshot::Primitive(Primitive::Void)
                && callable.err.is_some()
                && !callable.is_async
        }) {
            return Err("Norma console out and err must implement the failable Sink<string> contract");
        }
    }
    Ok(())
}

/// Map a parsed built-in type head without arguments onto its portable primitive snapshot.
pub(super) fn interface_primitive_from_head(
    head: radix_types::BuiltinTypeHead,
) -> Option<radix_module::semantic::Primitive> {
    use radix_module::semantic::Primitive;
    match head {
        radix_types::BuiltinTypeHead::Primitive(prim)
            if matches!(
                prim,
                Primitive::Ascii
                    | Primitive::String
                    | Primitive::Int
                    | Primitive::Float
                    | Primitive::Bool
                    | Primitive::None
                    | Primitive::Void
                    | Primitive::Never
                    | Primitive::Json
                    | Primitive::Value
                    | Primitive::Instant
                    | Primitive::Signed
                    | Primitive::Unsigned
                    | Primitive::Decimal
            ) =>
        {
            Some(prim)
        }
        radix_types::BuiltinTypeHead::Signed => Some(Primitive::Signed),
        radix_types::BuiltinTypeHead::Unsigned => Some(Primitive::Unsigned),
        radix_types::BuiltinTypeHead::Decimal => Some(Primitive::Decimal),
        _ => None,
    }
}

#[cfg(test)]
#[path = "interface_snapshot_test.rs"]
mod tests;
