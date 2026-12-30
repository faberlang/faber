//! Adapter from decoded `radix_hir_fhir::loaded::LoadedUnit` to Rust HIR emission.
//!
//! Translates the portable `+++ sexp hir` arenas, resolver snapshot, and persisted
//! semantic side tables into `RustCodegen` / `ModuleGenerationRequest` without
//! depending on `radix-semantic`, `radix-module`, or any compiler frontend crate.

use crate::shape_boundary::{
    RuntimeSizeBinding, RustShapeObligations, ShapeRelation, ShapeRelationBoundary,
};
use crate::{
    ConsoleSink, GpuBuiltin, ImportedEnumVariantExport, ImportedNamespaceInfo,
    ImportedStructFieldInfo, ImportedTypeExport, ModuleGenerationRequest, NamespaceImportLookup,
    RustCodegen, RustFailableFacts, RustFieldNamePolicy, RustOutput, TestSelection,
    build_file_import_namespaces, generate_with_library_registry_test_selection_and_imports,
};
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::{Codegen, CodegenError, HostWorkerCount};
use radix_diagnostics::DiagnosticArg;
use radix_hir::shape_obligations::{
    ShapeObligationTable, ShapeRelation as HirShapeRelation,
    ShapeRelationBoundary as HirShapeRelationBoundary,
};
use radix_hir::visit::HirVisitor;
use radix_hir::{
    DefId, FailableFacts, HirExpression, HirExpressionKind, HirItemKind, HirModule, LibraryRegistry,
};
use radix_hir_fhir::artifact::{
    FileExportSnapshot, FileInterfaceSnapshot, FunctionProvenanceTableWire, GpuBuiltinWire,
    InterfaceLibraryIdentityWire, ResolvedUseWire, ResolverSnapshot, ReturnedBorrowWire,
};
use radix_hir_fhir::loaded::{LoadedProvider, LoadedProviderEntry, LoadedUnit};
use radix_lexer::{Interner, Symbol};
use radix_target::Target;
use radix_types::{NumericWidth, ReturnedBorrowProvenance, Type, TypeId, TypeTable};
use std::collections::{BTreeMap, BTreeSet};

/// Emission options for a single decoded `LoadedUnit`.
#[derive(Debug, Clone, Default)]
pub struct EmitOptions {
    /// Optional worker count for emitted lane launches (`None` keeps runtime default).
    pub host_worker_count: Option<HostWorkerCount>,
    /// Field-naming policy (`Preserve` by default).
    pub field_name_policy: RustFieldNamePolicy,
    /// Optional test selection filter (`None` emits all or default tests).
    pub test_selection: Option<TestSelection>,
    /// Emit as a library crate, omitting any `main` entry point.
    pub omit_entry: bool,
}

pub(crate) fn reject_space_types_in_unit(unit: &LoadedUnit) -> Result<(), CodegenError> {
    radix_codegen_shared::reject_space_loop(
        &unit.artifact.hir,
        &unit.types,
        radix_target::Target::HirRust,
    )?;
    fn visit(
        hir: &HirModule,
        interner: &Interner,
        providers: &BTreeMap<String, LoadedProviderEntry>,
    ) -> Result<(), CodegenError> {
        for item in &hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            if let Some(LoadedProviderEntry::Unit(provider)) =
                providers.get(interner.resolve(import.path))
            {
                radix_codegen_shared::reject_space_loop(
                    &provider.artifact.hir,
                    &provider.types,
                    radix_target::Target::HirRust,
                )?;
                visit(&provider.artifact.hir, &provider.interner, &provider.nested)?;
            }
        }
        Ok(())
    }
    visit(&unit.artifact.hir, &unit.interner, &unit.provider_units)
}

/// Emit Rust source from a decoded and validated `LoadedUnit`.
///
/// Mirrors the single-module dispatch previously performed by `radix-module`:
/// checks Rust target type admission, emits carried provider modules recursively,
/// installs semantic side-table facts, emits the primary module, and splices
/// provider modules after leading `#![...]` crate attributes.
///
/// # Errors
///
/// Returns `CodegenError` when HIR contains recovery errors, uses Rust-unsupported
/// types, references an uncarried/failed provider module, or hits a Rust emitter refusal.
pub fn emit_loaded_unit(
    unit: &LoadedUnit,
    options: &EmitOptions,
) -> Result<RustOutput, CodegenError> {
    let owned_hir;
    let hir = if options.omit_entry && unit.artifact.hir.entry.is_some() {
        let mut cloned = unit.artifact.hir.clone();
        cloned.entry = None;
        owned_hir = cloned;
        &owned_hir
    } else {
        &unit.artifact.hir
    };
    radix_codegen_shared::reject_hir_errors(hir)?;
    reject_space_types_in_unit(unit)?;
    reject_rust_unsupported_types(&unit.types)?;

    let mut types = unit.types.clone();
    let mut namespace_info = file_namespaces(
        &unit.artifact.resolver,
        &unit.interner,
        hir,
        &unit.provider_units,
        &mut types,
    );
    let callback_identities =
        imported_tensor_edge_policy_callback_identities(&unit.artifact.resolver, &unit.interner);

    // Reserve consumer-owned policy keys before visiting providers so an implementation
    // shared by both is emitted once while each provider still uses its own type arena.
    let mut emitted_tensor_policy_providers = FxHashSet::default();
    let mut policy_identity_codegen = RustCodegen::new_with_types(hir, &unit.interner, &unit.types);
    policy_identity_codegen.set_imported_namespace_type_paths(namespace_info.type_paths.clone());
    for provider in &unit.tensor_edge_policies.provider_impls {
        if let Some(key) =
            policy_identity_codegen.tensor_edge_policy_provider_key(provider, &unit.types, None)?
        {
            emitted_tensor_policy_providers.insert(key);
        }
    }

    let provider_modules = emit_provider_modules(
        hir,
        &unit.interner,
        &unit.artifact.resolver,
        &unit.provider_units,
        &mut emitted_tensor_policy_providers,
        options.host_worker_count,
        &unit.display_tokens,
    )?;

    let gpu_builtins = map_gpu_builtins(&unit.artifact.gpu_builtins);
    let function_facts = map_failable_facts(&unit.failable_facts);
    let returned_borrow_origins = map_returned_borrow_origins(&unit.artifact.capability_provenance);
    let shape_obligations = map_shape_obligations(&unit.shape_obligations);
    let used_imports = used_import_defs(&unit.artifact.resolved_uses);
    let console_sinks = rust_console_sinks(&unit.artifact.resolver, &unit.interner, hir);

    // Provider-emitted signatures decide importer call-site unwrapping: an `ad`-verb
    // provider function emits `Result` even without a declared alternate-exit channel.
    let mut provider_failable_exports: FxHashMap<&str, &BTreeSet<String>> = FxHashMap::default();
    for (name, _, failable_exports) in &provider_modules {
        provider_failable_exports
            .entry(name.as_str())
            .or_insert(failable_exports);
    }
    for ((def_id, member), effects) in &mut namespace_info.function_effects {
        let Some(modules) = namespace_info.modules.get(def_id) else {
            continue;
        };
        if let Some(failable_exports) = modules
            .iter()
            .find_map(|segment| provider_failable_exports.get(segment.as_str()))
            && failable_exports.contains(member)
        {
            effects.is_failable = true;
        }
    }

    let mut codegen = RustCodegen::new_with_library_registry_test_selection_and_types(
        hir,
        &unit.interner,
        &unit.artifact.libraries,
        options.test_selection.clone(),
        Some(&types),
    );
    codegen.set_display_tokens(unit.display_tokens.clone());
    codegen.set_field_name_policy(options.field_name_policy);
    codegen.set_shape_obligations(shape_obligations);
    codegen.set_tensor_edge_policy_table(Some(&unit.tensor_edge_policies));
    codegen.set_tensor_edge_policy_callback_identities(callback_identities.iter().cloned());
    codegen.set_function_facts(&function_facts);
    codegen.set_returned_borrow_origins(&returned_borrow_origins);
    codegen.set_gpu_builtins(&gpu_builtins);
    codegen.set_used_import_defs(&used_imports);
    codegen.set_imported_namespace_info(namespace_info);
    codegen.set_console_sinks(console_sinks);
    if let Some(count) = options.host_worker_count {
        codegen.set_host_worker_count(count);
    }

    let mut output = if let Some(cli) = &unit.cli_program {
        codegen.generate_cli(hir, &types, cli)?
    } else {
        codegen.generate(hir, &types, &unit.interner)?
    };

    if !provider_modules.is_empty() {
        let mut module_block = String::new();
        for (module_name, module_code, _failable) in &provider_modules {
            module_block.push_str("pub mod ");
            module_block.push_str(module_name);
            module_block.push_str(" {\n");
            module_block.push_str(module_code);
            if !module_code.ends_with('\n') {
                module_block.push('\n');
            }
            module_block.push_str("}\n\n");
        }
        output.code = insert_modules_after_leading_crate_attributes(&output.code, &module_block);
    }

    Ok(output)
}

/// Reject types that have no Rust target representation.
///
/// # Errors
///
/// Returns `CodegenError` when the type table contains a half-width policy float
/// (`f16` / `bf16`) or another Rust-unsupported type.
pub fn reject_rust_unsupported_types(types: &TypeTable) -> Result<(), CodegenError> {
    radix_codegen_shared::reject_unbounded_integer(types, Target::HirRust)?;
    for index in 0..types.type_count() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        let ty = TypeId(index as u32);
        if let Type::PolicyFloat(_, width) = types.get(ty)
            && matches!(width, NumericWidth::F16 | NumericWidth::BF16)
        {
            let issue = match width {
                NumericWidth::F16 => "rust_target_fractus_f16_unsupported",
                _ => "rust_target_fractus_bf16_unsupported",
            };
            return Err(CodegenError::not_yet(
                format!(
                    "Rust target does not support {} until a half-float runtime representation exists",
                    width.faber_marker()
                ),
                vec![DiagnosticArg::new("issue", issue)],
            ));
        }
    }
    Ok(())
}

/// Convert neutral `FailableFacts` into `RustFailableFacts`.
pub fn map_failable_facts(facts: &FailableFacts) -> RustFailableFacts {
    RustFailableFacts {
        failable: facts.failable.clone(),
        async_defs: facts.async_defs.clone(),
    }
}

/// Convert portable wire provenance records into `ReturnedBorrowProvenance` map.
pub fn map_returned_borrow_origins(
    table: &FunctionProvenanceTableWire,
) -> FxHashMap<DefId, ReturnedBorrowProvenance> {
    let mut origins = FxHashMap::default();
    for row in &table.functions {
        origins
            .entry(row.function)
            .or_insert_with(|| match &row.returned_borrow {
                ReturnedBorrowWire::None => ReturnedBorrowProvenance::None,
                ReturnedBorrowWire::Parameter(def) => ReturnedBorrowProvenance::Parameter(*def),
                ReturnedBorrowWire::Parameters(defs) => {
                    ReturnedBorrowProvenance::Parameters(defs.clone())
                }
                ReturnedBorrowWire::Definition(def) => ReturnedBorrowProvenance::Definition(*def),
                ReturnedBorrowWire::Receiver(def) => ReturnedBorrowProvenance::Receiver(*def),
                ReturnedBorrowWire::ReceiverAndParameters {
                    receiver,
                    parameters,
                } => ReturnedBorrowProvenance::ReceiverAndParameters {
                    receiver: *receiver,
                    parameters: parameters.clone(),
                },
            });
    }
    origins
}

/// Convert HIR `ShapeObligationTable` into `RustShapeObligations`.
pub fn map_shape_obligations(obligations: &ShapeObligationTable) -> RustShapeObligations {
    RustShapeObligations {
        calls: obligations
            .calls
            .iter()
            .map(|(site, relations)| {
                (
                    *site,
                    relations.iter().map(to_rust_shape_relation).collect(),
                )
            })
            .collect(),
        call_size_bindings: obligations
            .call_size_bindings
            .iter()
            .map(|(site, bindings)| {
                (
                    *site,
                    bindings
                        .iter()
                        .map(|b| RuntimeSizeBinding {
                            parameter: b.parameter,
                            witness: b.witness,
                            span: b.span,
                        })
                        .collect(),
                )
            })
            .collect(),
        functions: obligations
            .functions
            .iter()
            .map(|(function, relations)| {
                (
                    *function,
                    relations.iter().map(to_rust_shape_relation).collect(),
                )
            })
            .collect(),
        function_size_bindings: obligations
            .function_size_bindings
            .iter()
            .map(|(function, bindings)| {
                (
                    *function,
                    bindings
                        .iter()
                        .map(|b| RuntimeSizeBinding {
                            parameter: b.parameter,
                            witness: b.witness,
                            span: b.span,
                        })
                        .collect(),
                )
            })
            .collect(),
    }
}

fn to_rust_shape_relation(relation: &HirShapeRelation) -> ShapeRelation {
    ShapeRelation {
        left: relation.left,
        right: relation.right,
        span: relation.span,
        boundary: match relation.boundary {
            HirShapeRelationBoundary::Call => ShapeRelationBoundary::Call,
            HirShapeRelationBoundary::FunctionEntry => ShapeRelationBoundary::FunctionEntry,
            HirShapeRelationBoundary::FunctionReturn | HirShapeRelationBoundary::Store => {
                ShapeRelationBoundary::FunctionReturn
            }
        },
    }
}

/// Translate portable `GpuBuiltinWire` tags into `GpuBuiltin`.
pub fn map_gpu_builtins(builtins: &[(DefId, GpuBuiltinWire)]) -> Vec<(DefId, GpuBuiltin)> {
    builtins
        .iter()
        .map(|(def_id, builtin)| {
            let mapped = match builtin {
                GpuBuiltinWire::GlobalInvocationX => GpuBuiltin::GlobalInvocationX,
                GpuBuiltinWire::GlobalInvocationY => GpuBuiltin::GlobalInvocationY,
                GpuBuiltinWire::GlobalInvocationZ => GpuBuiltin::GlobalInvocationZ,
                GpuBuiltinWire::GlobalInvocationId => GpuBuiltin::GlobalInvocationId,
                GpuBuiltinWire::WorkgroupIdX => GpuBuiltin::WorkgroupIdX,
                GpuBuiltinWire::WorkgroupIdY => GpuBuiltin::WorkgroupIdY,
                GpuBuiltinWire::WorkgroupIdZ => GpuBuiltin::WorkgroupIdZ,
                GpuBuiltinWire::WorkgroupId => GpuBuiltin::WorkgroupId,
                GpuBuiltinWire::LocalInvocationIdX => GpuBuiltin::LocalInvocationIdX,
                GpuBuiltinWire::LocalInvocationIdY => GpuBuiltin::LocalInvocationIdY,
                GpuBuiltinWire::LocalInvocationIdZ => GpuBuiltin::LocalInvocationIdZ,
                GpuBuiltinWire::LocalInvocationId => GpuBuiltin::LocalInvocationId,
                GpuBuiltinWire::WorkgroupSizeX => GpuBuiltin::WorkgroupSizeX,
                GpuBuiltinWire::WorkgroupSizeY => GpuBuiltin::WorkgroupSizeY,
                GpuBuiltinWire::WorkgroupSizeZ => GpuBuiltin::WorkgroupSizeZ,
            };
            (*def_id, mapped)
        })
        .collect()
}

/// Collect unit-local definition IDs referenced by resolved-use rows.
pub fn used_import_defs(resolved_uses: &[ResolvedUseWire]) -> FxHashSet<DefId> {
    resolved_uses.iter().filter_map(|row| row.local).collect()
}

/// Borrowed HIR + interner view for a resolved local sibling unit when local
/// providers are omitted from `unit.provider_units`.
pub(crate) type LocalImportLookup<'a> =
    dyn Fn(&radix_hir::HirImport) -> Option<(&'a HirModule, &'a Interner)> + 'a;

/// Adapter exposing `ResolverSnapshot` (and carried provider interfaces) through `NamespaceImportLookup`.
pub struct ResolverSnapshotBridge<'a> {
    pub resolver: &'a ResolverSnapshot,
    pub interface_methods: Vec<(DefId, Vec<Symbol>)>,
}

impl<'a> ResolverSnapshotBridge<'a> {
    pub fn new(
        resolver: &'a ResolverSnapshot,
        interner: &Interner,
        hir: &HirModule,
        provider_units: &BTreeMap<String, LoadedProviderEntry>,
    ) -> Self {
        Self::new_with_local_lookup(resolver, interner, hir, provider_units, None)
    }

    pub(crate) fn new_with_local_lookup<'u>(
        resolver: &'a ResolverSnapshot,
        interner: &Interner,
        hir: &HirModule,
        provider_units: &BTreeMap<String, LoadedProviderEntry>,
        local_lookup: Option<&LocalImportLookup<'u>>,
    ) -> Self {
        let interface_methods = collect_carried_interface_methods(
            resolver,
            interner,
            hir,
            provider_units,
            local_lookup,
        );
        Self {
            resolver,
            interface_methods,
        }
    }

    fn interface(&self, namespace: Symbol) -> Option<&'a FileInterfaceSnapshot> {
        self.resolver
            .file_interfaces
            .iter()
            .find(|(ns, _)| *ns == namespace)
            .map(|(_, iface)| iface)
    }

    fn canonical_name(iface: &FileInterfaceSnapshot, surface: Symbol) -> Symbol {
        iface
            .canonical_exports
            .iter()
            .find(|(_, visible)| *visible == surface)
            .map_or(surface, |(canonical, _)| *canonical)
    }
}

fn collect_carried_interface_methods<'u>(
    resolver: &ResolverSnapshot,
    interner: &Interner,
    hir: &HirModule,
    provider_units: &BTreeMap<String, LoadedProviderEntry>,
    local_lookup: Option<&LocalImportLookup<'u>>,
) -> Vec<(DefId, Vec<Symbol>)> {
    let mut surfaces = Vec::new();
    let mut seen = FxHashSet::default();
    for item in &hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let import_path = interner.resolve(import.path);
        let (target_hir, target_interner) = match provider_units.get(import_path) {
            Some(LoadedProviderEntry::Unit(provider)) => {
                (&provider.artifact.hir, &provider.interner)
            }
            Some(LoadedProviderEntry::Failed { .. }) => continue,
            None => {
                let Some(found) = local_lookup.and_then(|lookup| lookup(import)) else {
                    continue;
                };
                found
            }
        };
        let mut provider_interfaces: FxHashMap<&str, Vec<&str>> = FxHashMap::default();
        for pitem in &target_hir.items {
            if let HirItemKind::Interface(iface) = &pitem.kind {
                let name = target_interner.resolve(iface.name);
                let methods: Vec<&str> = iface
                    .methods
                    .iter()
                    .map(|m| target_interner.resolve(m.name))
                    .collect();
                provider_interfaces.insert(name, methods);
            }
        }
        if provider_interfaces.is_empty() {
            continue;
        }
        let mut candidate_namespaces: Vec<Symbol> = import
            .items
            .iter()
            .map(|entry| entry.alias.unwrap_or(entry.name))
            .collect();
        candidate_namespaces.push(import.path);
        for ns in candidate_namespaces {
            let Some((_, iface_snap)) = resolver.file_interfaces.iter().find(|(k, _)| *k == ns)
            else {
                continue;
            };
            for (member, export) in &iface_snap.exports {
                let FileExportSnapshot::Type {
                    def_id: Some(def_id),
                    ..
                } = export
                else {
                    continue;
                };
                let canonical = ResolverSnapshotBridge::canonical_name(iface_snap, *member);
                let canonical_name = interner.resolve(canonical);
                let Some(method_names) = provider_interfaces.get(canonical_name) else {
                    continue;
                };
                if !seen.insert(*def_id) {
                    continue;
                }
                let methods: Vec<Symbol> = method_names
                    .iter()
                    .filter_map(|name| interner.lookup(name))
                    .collect();
                surfaces.push((*def_id, methods));
            }
        }
    }
    surfaces
}

impl NamespaceImportLookup for ResolverSnapshotBridge<'_> {
    fn imported_file_structs_for_namespace(
        &self,
        namespace: Symbol,
    ) -> Vec<(DefId, Vec<ImportedStructFieldInfo>)> {
        let Some(iface) = self.interface(namespace) else {
            return Vec::new();
        };
        iface
            .exports
            .iter()
            .filter_map(|(_, export)| match export {
                FileExportSnapshot::Struct {
                    def_id,
                    type_params,
                    fields,
                    ..
                } => Some((
                    *def_id,
                    fields
                        .iter()
                        .map(|field| ImportedStructFieldInfo {
                            name: field.name,
                            ty: field.ty,
                            optional: field.optional,
                            type_params: type_params.clone(),
                            init: field.init.clone(),
                        })
                        .collect(),
                )),
                _ => None,
            })
            .collect()
    }

    fn imported_file_type_exports(&self, namespace: Symbol) -> Vec<ImportedTypeExport> {
        let Some(iface) = self.interface(namespace) else {
            return Vec::new();
        };
        iface
            .exports
            .iter()
            .filter_map(|(member, export)| match export {
                FileExportSnapshot::Struct { def_id, .. }
                | FileExportSnapshot::Enum { def_id, .. }
                | FileExportSnapshot::Type {
                    def_id: Some(def_id),
                    ..
                } => Some(ImportedTypeExport {
                    member: *member,
                    def_id: *def_id,
                }),
                FileExportSnapshot::Function(_)
                | FileExportSnapshot::Space { .. }
                | FileExportSnapshot::Type { def_id: None, .. } => None,
            })
            .collect()
    }

    fn imported_file_enum_variants(&self, namespace: Symbol) -> Vec<ImportedEnumVariantExport> {
        let Some(iface) = self.interface(namespace) else {
            return Vec::new();
        };
        iface
            .exports
            .iter()
            .filter_map(|(_, export)| match export {
                FileExportSnapshot::Enum {
                    def_id: enum_def,
                    variants,
                    shared_fields,
                    ..
                } => {
                    let commune_fields: Vec<ImportedStructFieldInfo> = shared_fields
                        .iter()
                        .map(|field| ImportedStructFieldInfo {
                            name: field.name,
                            ty: field.ty,
                            optional: false,
                            type_params: Vec::new(),
                            init: None,
                        })
                        .collect();
                    Some(variants.iter().map(move |variant| {
                        ImportedEnumVariantExport {
                            enum_def: *enum_def,
                            variant_def: variant.def_id,
                            name: variant.name,
                            fields: variant
                                .fields
                                .iter()
                                .map(|field| ImportedStructFieldInfo {
                                    name: field.name,
                                    ty: field.ty,
                                    optional: field.optional,
                                    type_params: Vec::new(),
                                    init: None,
                                })
                                .collect(),
                            commune_fields: commune_fields.clone(),
                        }
                    }))
                }
                _ => None,
            })
            .flatten()
            .collect()
    }

    fn imported_file_interface_methods(&self) -> Vec<(DefId, Vec<Symbol>)> {
        self.interface_methods.clone()
    }

    fn namespace_has_file_interface(&self, namespace: Symbol) -> bool {
        self.interface(namespace).is_some()
    }

    fn namespace_file_export_names(&self, namespace: Symbol) -> Vec<Symbol> {
        if let Some((_, names)) = self
            .resolver
            .namespace_exports
            .iter()
            .find(|(ns, _)| *ns == namespace)
        {
            return names.clone();
        }
        self.interface(namespace)
            .map(|iface| iface.exports.iter().map(|(member, _)| *member).collect())
            .unwrap_or_default()
    }

    fn namespace_file_function_exports(
        &self,
        namespace: Symbol,
    ) -> Vec<(Symbol, radix_types::FuncSig)> {
        let Some(iface) = self.interface(namespace) else {
            return Vec::new();
        };
        iface
            .exports
            .iter()
            .filter_map(|(member, export)| match export {
                FileExportSnapshot::Function(sig) => Some((*member, sig.clone())),
                _ => None,
            })
            .collect()
    }

    fn namespace_file_canonical_export_name(&self, namespace: Symbol, surface: Symbol) -> Symbol {
        let Some(iface) = self.interface(namespace) else {
            return surface;
        };
        Self::canonical_name(iface, surface)
    }
}

pub(crate) fn extend_resolver_struct_methods(
    resolver: &ResolverSnapshot,
    interner: &Interner,
    info: &mut ImportedNamespaceInfo<'_>,
) {
    for (_, iface) in &resolver.file_interfaces {
        for (_, export) in &iface.exports {
            if let FileExportSnapshot::Struct {
                def_id, methods, ..
            } = export
            {
                for method in methods {
                    let canonical = interner.resolve(method.name).to_owned();
                    let surface = interner.resolve(method.surface_name).to_owned();
                    for key_name in [canonical, surface] {
                        info.struct_methods
                            .entry((*def_id, key_name.clone()))
                            .or_insert(method.def_id);
                        if let Some(err_ty) = method.sig.err {
                            info.failable_method_defs
                                .insert((*def_id, key_name.clone()));
                            info.method_err_types
                                .entry((*def_id, key_name.clone()))
                                .or_insert(err_ty);
                        }
                        if method.sig.is_async {
                            info.async_method_defs.insert((*def_id, key_name.clone()));
                        }
                        info.method_return_types
                            .entry((*def_id, key_name))
                            .or_insert(method.sig.ret);
                    }
                }
            }
        }
    }
}

pub(crate) fn file_namespaces(
    resolver: &ResolverSnapshot,
    interner: &Interner,
    hir: &HirModule,
    provider_units: &BTreeMap<String, LoadedProviderEntry>,
    types: &mut TypeTable,
) -> ImportedNamespaceInfo<'static> {
    let bridge = ResolverSnapshotBridge::new(resolver, interner, hir, provider_units);
    let mut info = build_file_import_namespaces(hir, interner, &bridge);
    extend_resolver_struct_methods(resolver, interner, &mut info);
    // Carried provider methods have owned signatures. Remap their parameter
    // types into this unit so method calls use the same ABI as declarations.
    for item in &hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let Some(LoadedProviderEntry::Unit(provider)) =
            provider_units.get(interner.resolve(import.path))
        else {
            continue;
        };
        let bindings: Vec<_> = if import.selective {
            vec![import.path]
        } else {
            import
                .items
                .iter()
                .map(|binding| binding.alias.unwrap_or(binding.name))
                .collect()
        };
        for name in bindings {
            let module_name = interner.resolve(name).replace('-', "_");
            let provider_segments = [module_name];
            crate::carried_nominals::collect_carried_provider_nominals_and_defaults_recursive(
                interner,
                resolver,
                name,
                provider,
                Some(&provider_segments),
                &loaded_nested_provider_segments,
                types,
                &mut info.imported_nominals,
                &mut info.struct_field_defaults,
                &mut info.type_paths,
                &mut info.enum_variants,
            );
            let nominal_defs = crate::module::collect_sibling_nominal_def_map(
                interner,
                &bridge,
                name,
                &provider.artifact.hir,
                &provider.interner,
            );
            crate::module::collect_sibling_struct_methods(
                interner,
                &bridge,
                name,
                &provider.artifact.hir,
                &provider.interner,
                &provider.types,
                types,
                &nominal_defs,
                &mut info.struct_methods,
                &mut info.failable_method_defs,
                &mut info.async_method_defs,
                &mut info.method_return_types,
                &mut info.method_err_types,
                &mut info.method_params,
            );
        }
    }
    register_norma_sink_types(resolver, interner, hir, provider_units, types, &mut info);
    info
}

fn loaded_nested_provider_segments(
    nested_key: &str,
    provider_hir: &HirModule,
    provider_interner: &Interner,
) -> Option<Vec<String>> {
    for item in &provider_hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if provider_interner.resolve(import.path) != nested_key {
            continue;
        }
        if let Some(entry) = import.items.first() {
            let binding = entry.alias.unwrap_or(entry.name);
            let seg = provider_interner.resolve(binding).replace('-', "_");
            return Some(vec![seg]);
        }
    }
    nested_key
        .rsplit([':', '/'])
        .next()
        .filter(|s| !s.is_empty())
        .map(|s| vec![s.replace('-', "_")])
}

/// Sink is also installed as an implicit provider. Its interface uses the
/// provider path as its key, even when the source imports it under an alias.
pub(crate) fn register_norma_sink_types(
    resolver: &ResolverSnapshot,
    interner: &Interner,
    hir: &HirModule,
    provider_units: &BTreeMap<String, LoadedProviderEntry>,
    types: &mut TypeTable,
    info: &mut ImportedNamespaceInfo<'_>,
) {
    let bridge = ResolverSnapshotBridge::new(resolver, interner, hir, provider_units);
    register_norma_sink_types_with_bridge(
        resolver,
        interner,
        hir,
        provider_units,
        &bridge,
        types,
        info,
    );
}

pub(crate) fn register_norma_sink_types_with_bridge(
    resolver: &ResolverSnapshot,
    interner: &Interner,
    hir: &HirModule,
    provider_units: &BTreeMap<String, LoadedProviderEntry>,
    bridge: &ResolverSnapshotBridge<'_>,
    types: &mut TypeTable,
    info: &mut ImportedNamespaceInfo<'_>,
) {
    let provider = crate::package::find_carried_provider_by_keys(
        provider_units,
        &["norma:sink".to_owned(), "faber:sink".to_owned()],
    );
    let explicit_bindings = hir
        .items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Import(import) = &item.kind else {
                return None;
            };
            matches!(interner.resolve(import.path), "norma:sink" | "faber:sink").then_some(import)
        })
        .flat_map(|import| {
            import
                .items
                .iter()
                .map(|item| item.alias.unwrap_or(item.name))
        });
    for binding in explicit_bindings
        .chain(interner.lookup("norma:sink"))
        .chain(interner.lookup("faber:sink"))
    {
        let Some((_, iface)) = resolver
            .file_interfaces
            .iter()
            .find(|(name, _)| *name == binding)
        else {
            continue;
        };
        for (member, export) in &iface.exports {
            let def_id = match export {
                FileExportSnapshot::Struct { def_id, .. }
                | FileExportSnapshot::Enum { def_id, .. }
                | FileExportSnapshot::Type {
                    def_id: Some(def_id),
                    ..
                } => *def_id,
                FileExportSnapshot::Function(_)
                | FileExportSnapshot::Space { .. }
                | FileExportSnapshot::Type { def_id: None, .. } => {
                    continue;
                }
            };
            let name = ResolverSnapshotBridge::canonical_name(iface, *member);
            info.type_paths
                .insert(def_id, format!("crate::sink::{}", interner.resolve(name)));
        }
        if let Some(provider) = provider {
            let sink_segments = ["sink".to_owned()];
            crate::carried_nominals::collect_carried_provider_nominals_and_defaults_recursive(
                interner,
                resolver,
                binding,
                provider,
                Some(&sink_segments),
                &loaded_nested_provider_segments,
                types,
                &mut info.imported_nominals,
                &mut info.struct_field_defaults,
                &mut info.type_paths,
                &mut info.enum_variants,
            );
            crate::import_params::collect_sibling_mut_self_methods(
                interner,
                bridge,
                binding,
                &provider.artifact.hir,
                &provider.interner,
                &provider.types,
                &mut info.mut_self_method_defs,
            );
        }
    }
}

pub(crate) fn imported_tensor_edge_policy_callback_identities(
    resolver: &ResolverSnapshot,
    interner: &Interner,
) -> Vec<(DefId, DefId, String, String)> {
    let mut out = Vec::new();
    for (namespace, iface) in &resolver.file_interfaces {
        let ns_str = interner.resolve(*namespace);
        for (member, export) in &iface.exports {
            let FileExportSnapshot::Struct {
                def_id: owner,
                methods,
                ..
            } = export
            else {
                continue;
            };
            let owner_sym = ResolverSnapshotBridge::canonical_name(iface, *member);
            let owner_name = interner.resolve(owner_sym);
            for method in methods {
                let method_name = interner.resolve(method.name).to_owned();
                out.push((
                    method.def_id,
                    *owner,
                    format!("{ns_str}::{owner_name}::{method_name}"),
                    method_name,
                ));
            }
        }
    }
    out
}

fn is_console_module(import_path: &str, identity: Option<&InterfaceLibraryIdentityWire>) -> bool {
    if import_path == "norma:console" {
        return true;
    }
    identity.is_some_and(|id| {
        id.provider == "norma" && id.module_path.len() == 1 && id.module_path[0] == "console"
    })
}

pub(crate) fn rust_console_sinks(
    resolver: &ResolverSnapshot,
    interner: &Interner,
    hir: &HirModule,
) -> FxHashMap<(DefId, Symbol), ConsoleSink> {
    fn import_path_for_module(hir: &HirModule, module: DefId) -> Option<Symbol> {
        hir.items.iter().find_map(|item| {
            let HirItemKind::Import(import) = &item.kind else {
                return None;
            };
            import
                .items
                .iter()
                .any(|entry| entry.def_id == module)
                .then_some(import.path)
        })
    }

    struct Reads<'a> {
        resolver: &'a ResolverSnapshot,
        interner: &'a Interner,
        hir: &'a HirModule,
        found: FxHashMap<(DefId, Symbol), ConsoleSink>,
    }

    impl HirVisitor for Reads<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            let sink = match &expr.kind {
                HirExpressionKind::SinkInto { sink, .. } => Some(sink.as_ref()),
                HirExpressionKind::MethodCall(receiver, method, _, args, _)
                    if matches!(self.interner.resolve(*method), "sink" | "flush")
                        && (args.len() == 1 && self.interner.resolve(*method) == "sink"
                            || args.is_empty() && self.interner.resolve(*method) == "flush") =>
                {
                    Some(receiver.as_ref())
                }
                _ => None,
            };
            if let Some(sink) = sink
                && let HirExpressionKind::Field(object, member) = &sink.kind
                && let HirExpressionKind::Path(module) = &object.kind
                && let Some(&(_, namespace_sym)) = self
                    .resolver
                    .module_bindings
                    .iter()
                    .find(|(def_id, _)| def_id == module)
                && let Some(import_path) = import_path_for_module(self.hir, *module)
                    .map(|path| self.interner.resolve(path))
                    .or_else(|| {
                        let ns = self.interner.resolve(namespace_sym);
                        (ns == "console" || ns == "norma:console#deprecated-io")
                            .then_some("norma:console")
                    })
                && let Some((_, iface)) = self
                    .resolver
                    .file_interfaces
                    .iter()
                    .find(|(ns, _)| *ns == namespace_sym)
                && is_console_module(import_path, iface.identity.as_ref())
                && iface.const_members.contains(member)
            {
                let canonical = ResolverSnapshotBridge::canonical_name(iface, *member);
                let kind = match self.interner.resolve(canonical) {
                    "out" => Some(ConsoleSink::Out),
                    "err" => Some(ConsoleSink::Err),
                    _ => None,
                };
                if let Some(kind) = kind {
                    self.found.insert((*module, *member), kind);
                }
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }

    let mut reads = Reads {
        resolver,
        interner,
        hir,
        found: FxHashMap::default(),
    };
    radix_hir::visit::walk_program(&mut reads, hir);
    reads.found
}

/// A namespace used exclusively as a native console sink needs no provider
/// code. Any other reference still requires normal provider emission.
fn sink_only_modules(
    hir: &HirModule,
    sinks: &FxHashMap<(DefId, Symbol), ConsoleSink>,
) -> FxHashSet<DefId> {
    struct Uses<'a> {
        sinks: &'a FxHashMap<(DefId, Symbol), ConsoleSink>,
        candidates: FxHashSet<DefId>,
    }
    impl HirVisitor for Uses<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::SinkInto { sink, item } = &expr.kind
                && let HirExpressionKind::Field(object, member) = &sink.kind
                && let HirExpressionKind::Path(module) = object.kind
                && self.sinks.contains_key(&(module, *member))
            {
                self.visit_expr(item);
                return;
            }
            // Method calls use the concrete Norma type and need the
            // provider module, unlike the native SinkInto fast path.
            if let HirExpressionKind::Path(module) = expr.kind {
                self.candidates.remove(&module);
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut uses = Uses {
        sinks,
        candidates: sinks.keys().map(|(id, _)| *id).collect(),
    };
    if !uses.candidates.is_empty() {
        radix_hir::visit::walk_program(&mut uses, hir);
    }
    uses.candidates
}

fn emit_provider_modules(
    hir: &HirModule,
    interner: &Interner,
    resolver: &ResolverSnapshot,
    provider_units: &BTreeMap<String, LoadedProviderEntry>,
    emitted_tensor_policy_providers: &mut FxHashSet<String>,
    host_worker_count: Option<HostWorkerCount>,
    display_tokens: &radix_runtime_contract::display_tokens::DisplayTokens,
) -> Result<Vec<(String, String, BTreeSet<String>)>, CodegenError> {
    let mut modules = BTreeMap::new();
    map_provider_modules(
        hir,
        interner,
        resolver,
        provider_units,
        emitted_tensor_policy_providers,
        host_worker_count,
        display_tokens,
        &mut modules,
    )?;
    Ok(modules
        .into_iter()
        .map(|(name, (code, failable))| (name, code, failable))
        .collect())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn map_provider_modules(
    hir: &HirModule,
    interner: &Interner,
    resolver: &ResolverSnapshot,
    provider_units: &BTreeMap<String, LoadedProviderEntry>,
    emitted_tensor_policy_providers: &mut FxHashSet<String>,
    host_worker_count: Option<HostWorkerCount>,
    display_tokens: &radix_runtime_contract::display_tokens::DisplayTokens,
    modules: &mut BTreeMap<String, (String, BTreeSet<String>)>,
) -> Result<(), CodegenError> {
    let bridge = ResolverSnapshotBridge::new(resolver, interner, hir, provider_units);
    let native_sinks = sink_only_modules(hir, &rust_console_sinks(resolver, interner, hir));
    for item in &hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let import_path = interner.resolve(import.path);
        let namespaces = import.items.iter().filter_map(|entry| {
            if native_sinks.contains(&entry.def_id) {
                return None;
            }
            let binding = entry.alias.unwrap_or(entry.name);
            bridge
                .namespace_has_file_interface(binding)
                .then(|| interner.resolve(binding).replace('-', "_"))
        });
        let sink = (import.selective && import_path == "norma:sink").then(|| "sink".to_owned());
        for module_name in namespaces.chain(sink) {
            if modules.contains_key(&module_name) {
                continue;
            }
            let provider = match provider_units.get(import_path) {
                None => {
                    return Err(CodegenError {
                        message: format!(
                            "cannot resolve provider import `{import_path}` for Rust module emission: \
                             no analyzed provider unit is carried for this import"
                        ),
                        args: vec![
                            DiagnosticArg::new("issue", "provider_import_resolution_failed"),
                            DiagnosticArg::new("import_path", import_path),
                        ],
                    });
                }
                Some(LoadedProviderEntry::Failed { message }) => {
                    return Err(CodegenError {
                        message: format!("provider module `{module_name}` {message}"),
                        args: vec![
                            DiagnosticArg::new("issue", "provider_module_analysis_failed"),
                            DiagnosticArg::new("module", module_name.clone()),
                        ],
                    });
                }
                Some(LoadedProviderEntry::Unit(provider)) => provider.as_ref(),
            };
            map_provider_modules(
                &provider.artifact.hir,
                &provider.interner,
                &provider.artifact.resolver,
                &provider.nested,
                emitted_tensor_policy_providers,
                host_worker_count,
                display_tokens,
                modules,
            )?;
            emit_provider_module_code(
                provider,
                &module_name,
                emitted_tensor_policy_providers,
                host_worker_count,
                display_tokens,
                modules,
            )?;
        }
    }
    Ok(())
}

/// Reconstruct compiler contract roles (`sinking_contract`, `ordering_contract`, and their
/// selective import bindings) on a carried provider's `TypeTable`, since `ProviderUnitWire`
/// does not serialize `contract_roles` separately.
pub(crate) fn enrich_provider_contract_roles(provider: &LoadedProvider) -> radix_types::TypeTable {
    let mut types = provider.types.clone();
    let hir = &provider.artifact.hir;
    let interner = &provider.interner;
    let resolver = &provider.artifact.resolver;
    for item in &hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        if !import.selective {
            continue;
        }
        let path = interner.resolve(import.path);
        let is_sink = path == "norma:sink";
        let is_ord = path == "norma:ord" || path == "norma:order";
        if !is_sink && !is_ord {
            continue;
        }
        let iface = resolver
            .file_interfaces
            .iter()
            .find(|(ns, _)| *ns == import.path)
            .map(|(_, iface)| iface);
        for entry in &import.items {
            if is_sink {
                types.sinking_contract_bindings.insert(entry.def_id);
                if let Some(iface) = iface {
                    let canonical = ResolverSnapshotBridge::canonical_name(iface, entry.name);
                    if let Some((
                        _,
                        FileExportSnapshot::Type {
                            def_id: Some(def_id),
                            ..
                        },
                    )) = iface.exports.iter().find(|(member, _)| {
                        ResolverSnapshotBridge::canonical_name(iface, *member) == canonical
                    }) {
                        types.sinking_contract.get_or_insert(*def_id);
                    }
                }
            }
            if is_ord {
                types.ordering_contract_bindings.insert(entry.def_id);
                if let Some(iface) = iface {
                    let canonical = ResolverSnapshotBridge::canonical_name(iface, entry.name);
                    if let Some((
                        _,
                        FileExportSnapshot::Type {
                            def_id: Some(def_id),
                            ..
                        },
                    )) = iface.exports.iter().find(|(member, _)| {
                        ResolverSnapshotBridge::canonical_name(iface, *member) == canonical
                    }) {
                        types.ordering_contract.get_or_insert(*def_id);
                    }
                }
            }
        }
    }
    types
}

fn emit_provider_module_code(
    provider: &LoadedProvider,
    module_name: &str,
    emitted_tensor_policy_providers: &mut FxHashSet<String>,
    host_worker_count: Option<HostWorkerCount>,
    display_tokens: &radix_runtime_contract::display_tokens::DisplayTokens,
    modules: &mut BTreeMap<String, (String, BTreeSet<String>)>,
) -> Result<(), CodegenError> {
    let hir = &provider.artifact.hir;
    let mut types = enrich_provider_contract_roles(provider);
    let namespace_info = file_namespaces(
        &provider.artifact.resolver,
        &provider.interner,
        hir,
        &provider.nested,
        &mut types,
    );
    let callback_identities = imported_tensor_edge_policy_callback_identities(
        &provider.artifact.resolver,
        &provider.interner,
    );
    let mut policy_identity_codegen = RustCodegen::new_with_types(hir, &provider.interner, &types);
    policy_identity_codegen.set_imported_namespace_type_paths(namespace_info.type_paths.clone());
    let mut provider_emit_rows = Vec::new();
    for provider_impl in &provider.tensor_edge_policies.provider_impls {
        let Some(key) = policy_identity_codegen.tensor_edge_policy_provider_key(
            provider_impl,
            &types,
            Some(module_name),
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

    let module_out =
        generate_with_library_registry_test_selection_and_imports(ModuleGenerationRequest {
            hir: &provider_hir,
            types: &types,
            interner: &provider.interner,
            libraries: &libraries,
            test_selection: None,
            host_worker_count,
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
            field_name_policy: RustFieldNamePolicy::Preserve,
            static_route_table: None,
            display_tokens: Some(display_tokens.clone()),
            console_sinks,
        })?;

    let failable_exports = crate::provider_failable_export_names(hir, &provider.interner);
    modules.insert(module_name.to_owned(), (module_out.code, failable_exports));
    Ok(())
}

/// Splice provider modules after leading `#![...]` crate attributes, comments, and blank lines.
fn insert_modules_after_leading_crate_attributes(entry: &str, modules: &str) -> String {
    let mut insert_at = 0usize;
    let mut scanned = 0usize;
    for line in entry.lines() {
        let trimmed = line.trim();
        scanned += line.len() + 1;
        if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with("#![") {
            insert_at = scanned;
            continue;
        }
        break;
    }
    let insert_at = insert_at.min(entry.len());
    let mut assembled = String::with_capacity(entry.len() + modules.len());
    assembled.push_str(&entry[..insert_at]);
    assembled.push_str(modules);
    assembled.push_str(&entry[insert_at..]);
    assembled
}
