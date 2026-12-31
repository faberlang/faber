//! Cross-module function parameter metadata for package entry call lowering.
//!
//! Package entry units import sibling functions as `ignotum` receivers during
//! typecheck. Codegen still needs callee parameter types so literals coerce to
//! owned `String`, `Valor`, and other target-native shapes at call sites.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Concrete Fx hash types are the leaf contract at this seam.
// Long emitters stay single-scan by design.
#![allow(clippy::implicit_hasher, clippy::too_many_lines)]
pub use crate::carried_nominals::ImportedNominalDeclaration;
use crate::carried_nominals::collect_carried_nominal_declarations;
use crate::module::{CallableGenerics, FunctionParamInfo, ImportedDefaultLiteral, RustCodegen};
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::names::NameCatalog;
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirLiteral, HirModule,
    HirUnOp,
};
use radix_lexer::Interner;
use radix_syntax::GenericParamKind;
use radix_types::{
    AppliedArg, GenericParamSort, IndexExpr, IndexId, Primitive, Type, TypeId, TypeTable,
};
use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;

/// Sibling module exports keyed by normalized import path (`a/util` for `./a/util`).
pub struct SiblingModuleExports<'a> {
    pub module_key: String,
    pub module_path: Vec<String>,
    pub hir: &'a HirModule,
    pub interner: &'a Interner,
    pub types: &'a TypeTable,
    /// Provider-owned effect facts used to emit the sibling's Rust signatures.
    pub failable_defs: Option<&'a FxHashSet<DefId>>,
    pub exports: Vec<String>,
    /// Namespace binding the importing module uses for this sibling. Set for
    /// transitive local-import leaves (MRL-4), where the consumer has no HIR
    /// import binding and emit-side registration resolves the namespace
    /// through the producer's binding instead.
    pub producer_binding: Option<String>,
}

/// Package-local file namespace exports keyed by the importing file's namespace binding.
pub struct ImportedNamespaceInfo<'a> {
    /// Importer-local definitions of genera emitted with finite policy specializations.
    pub specialized_nominals: FxHashSet<DefId>,
    pub modules: FxHashMap<DefId, Vec<String>>,
    pub function_params: FxHashMap<(DefId, String), Vec<FunctionParamInfo<'a>>>,
    pub word_policy_params:
        FxHashMap<(DefId, String), Vec<(usize, radix_lexer::Symbol, radix_hir::WordPolicySlot)>>,
    pub function_effects: FxHashMap<(DefId, String), ImportedNamespaceFunctionEffects>,
    pub exports: FxHashMap<DefId, FxHashSet<String>>,
    pub type_paths: FxHashMap<DefId, String>,
    /// Consumer-locale surface → canonical export, keyed by import binding `DefId`.
    pub canonical_members: FxHashMap<DefId, FxHashMap<String, String>>,
    pub struct_fields: FxHashMap<DefId, Vec<ImportedStructFieldInfo>>,
    /// Carried producer-side struct field defaults and voluntary fields keyed
    /// by importer-local struct `DefId`.
    pub struct_field_defaults:
        FxHashMap<DefId, Vec<crate::carried_defaults::CarriedStructFieldDefault>>,
    /// Carried producer-side nominal declaration field types remapped into the
    /// importer's `TypeTable` arena, keyed by importer-local nominal `DefId`.
    ///
    /// Snapshot-only metadata (`struct_fields`, `enum_variants`) never populates
    /// this map.
    pub imported_nominals: FxHashMap<DefId, ImportedNominalDeclaration>,
    /// Imported genus methods: (entry-unit type `DefId`, method name) → method `DefId`.
    pub struct_methods: FxHashMap<(DefId, String), DefId>,
    /// Receiver-qualified imported methods that declare an alternate-exit channel.
    pub failable_method_defs: FxHashSet<(DefId, String)>,
    /// Receiver-qualified imported methods that are `fiet` (their call is awaited).
    pub async_method_defs: FxHashSet<(DefId, String)>,
    /// Receiver-qualified imported methods emitted with `&mut self`.
    pub mut_self_method_defs: FxHashSet<(DefId, String)>,
    /// Return types for imported methods, keyed by importer-local receiver and name.
    pub method_return_types: FxHashMap<(DefId, String), TypeId>,
    /// Declared `⇥` for imported methods, remapped into the importer's `TypeTable`.
    ///
    /// `failable_method_defs` is only the boolean. Fac typing needs the payload
    /// the same way namespace calls read `function_effects.err_ty`.
    pub method_err_types: FxHashMap<(DefId, String), TypeId>,
    /// Parameter metadata for imported methods (de/in borrow modes), receiver-qualified.
    pub method_params: FxHashMap<(DefId, String), Vec<FunctionParamInfo<'a>>>,
    /// Surface method names of imported interface contracts, keyed by the
    /// consumer-local contract `DefId`.
    ///
    /// Impl synthesis for a genus's `implet` clause reads the contract's method
    /// surface from this module's own HIR. A contract declared by an imported
    /// library module has no local interface item, so its installed surface is
    /// carried here instead.
    pub interface_methods: FxHashMap<DefId, Vec<radix_lexer::Symbol>>,
    /// Imported enum/union variants keyed by the importer-local variant `DefId`.
    ///
    /// Typecheck installs these identities; local HIR `NameCatalog` /
    /// `variant_info` walks do not visit them. Emit must register both the
    /// parent enum path and the variant name or `resolve_def` reports
    /// CODEGEN001.
    pub enum_variants: FxHashMap<DefId, ImportedEnumVariantInfo>,
}

pub(crate) fn specialized_sibling_nominals(
    hir: &HirModule,
    defs: &FxHashMap<DefId, DefId>,
) -> FxHashSet<DefId> {
    hir.items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Struct(strukt) = &item.kind else {
                return None;
            };
            crate::module::has_finite_policies(&strukt.type_params)
                .then(|| defs.get(&item.def_id).copied())
                .flatten()
        })
        .collect()
}

/// Emit facts for one imported enum/union variant.
#[derive(Clone, Debug)]
pub struct ImportedEnumVariantInfo {
    pub enum_def: DefId,
    pub fields: Vec<radix_lexer::Symbol>,
    pub field_types: Vec<TypeId>,
    pub commune_fields: Vec<radix_lexer::Symbol>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImportedNamespaceFunctionEffects {
    pub policy_specialized: bool,
    pub is_failable: bool,
    pub is_async: bool,
    pub err_ty: Option<TypeId>,
    pub ret_ty: Option<TypeId>,
}

#[derive(Debug, Clone)]
pub struct ImportedStructFieldInfo {
    pub name: radix_lexer::Symbol,
    pub ty: TypeId,
    pub optional: bool,
    /// Generic parameter names in declaration order, including size parameters.
    pub type_params: Vec<radix_lexer::Symbol>,
    /// Producer-side compile-time initializer, when the field has one.
    pub init: Option<HirExpression>,
}

/// Leaf-local view of resolver import metadata used by namespace emission.
///
/// Package `radix` implements this for its `Resolver` at the façade boundary.
pub trait NamespaceImportLookup {
    fn imported_file_structs_for_namespace(
        &self,
        namespace: radix_lexer::Symbol,
    ) -> Vec<(DefId, Vec<ImportedStructFieldInfo>)>;

    fn imported_file_type_exports(&self, namespace: radix_lexer::Symbol)
    -> Vec<ImportedTypeExport>;

    /// Importer-local enum/union variants exported by this namespace.
    ///
    /// Default empty so test stubs stay small. The Resolver impl returns the
    /// consumer `DefIds` typecheck already installed; rust emit must register
    /// them or `resolve_def` reports CODEGEN001.
    fn imported_file_enum_variants(
        &self,
        _namespace: radix_lexer::Symbol,
    ) -> Vec<ImportedEnumVariantExport> {
        Vec::new()
    }

    /// Surface method names of every imported interface contract this module's
    /// imports installed, keyed by the consumer-local contract `DefId`.
    ///
    /// Default empty so test stubs stay small; the Rust resolver bridge supplies
    /// the installed contracts. Contracts with no methods are omitted.
    fn imported_file_interface_methods(&self) -> Vec<(DefId, Vec<radix_lexer::Symbol>)> {
        Vec::new()
    }

    fn namespace_has_file_interface(&self, namespace: radix_lexer::Symbol) -> bool;

    fn namespace_file_export_names(
        &self,
        namespace: radix_lexer::Symbol,
    ) -> Vec<radix_lexer::Symbol>;

    fn namespace_file_function_exports(
        &self,
        namespace: radix_lexer::Symbol,
    ) -> Vec<(radix_lexer::Symbol, radix_types::FuncSig)>;

    /// Forwarded word policies installed for a namespace function.
    fn namespace_file_function_word_policy_params(
        &self,
        _namespace: radix_lexer::Symbol,
        _member: radix_lexer::Symbol,
    ) -> Vec<(usize, radix_lexer::Symbol, radix_hir::WordPolicySlot)> {
        Vec::new()
    }

    /// Canonical library export for a consumer-locale surface spelling.
    /// Identity when the surface is already the source name.
    fn namespace_file_canonical_export_name(
        &self,
        _namespace: radix_lexer::Symbol,
        surface: radix_lexer::Symbol,
    ) -> radix_lexer::Symbol {
        surface
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ImportedTypeExport {
    pub member: radix_lexer::Symbol,
    pub def_id: DefId,
}

/// One imported enum/union variant, keyed for rust emit by the consumer `DefId`.
#[derive(Debug, Clone)]
pub struct ImportedEnumVariantExport {
    pub enum_def: DefId,
    pub variant_def: DefId,
    pub name: radix_lexer::Symbol,
    pub fields: Vec<ImportedStructFieldInfo>,
    pub commune_fields: Vec<ImportedStructFieldInfo>,
}

/// Emit def table: local `NameCatalog` ∪ library items ∪ imported type-paths
/// ∪ locale-pack `TypeAlias` defs.
///
/// This is the set `RustCodegen::can_resolve_def` consults. Check compares
/// resolved references against it without running codegen. Pack `[types]`
/// surfaces are resolver builtins, not HIR items or import paths.
#[must_use]
pub fn generate_def_table(
    hir: &HirModule,
    interner: &Interner,
    library_item_defs: impl IntoIterator<Item = DefId>,
    imported_type_paths: &FxHashMap<DefId, String>,
    locale_pack_type_aliases: impl IntoIterator<Item = DefId>,
) -> FxHashSet<DefId> {
    let names = NameCatalog::new(hir, interner);
    let mut defs = names.registered_defs().collect::<FxHashSet<_>>();
    defs.extend(library_item_defs);
    defs.extend(imported_type_paths.keys().copied());
    defs.extend(locale_pack_type_aliases);
    defs
}

/// Map package-local import `DefId`s to parameter metadata remapped into `entry_types`.
pub fn build_local_import_function_params<'entry>(
    entry_hir: &'entry HirModule,
    entry_interner: &Interner,
    entry_types: &mut TypeTable,
    siblings: &[SiblingModuleExports<'entry>],
) -> FxHashMap<DefId, Vec<FunctionParamInfo<'entry>>> {
    // A sibling's function table and type table are inserted together, so
    // one index cannot resolve one without the other.
    // Keep function names borrowed from the sibling interner; the index is
    // scoped to this call and does not need owned copies of each name.
    let mut siblings_by_key = FxHashMap::default();
    for sibling in siblings {
        let mut functions = FxHashMap::default();
        for item in &sibling.hir.items {
            let HirItemKind::Function(func) = &item.kind else {
                continue;
            };
            let name = sibling.interner.resolve(func.name);
            functions.insert(name, func);
        }
        siblings_by_key.insert(
            sibling.module_key.as_str(),
            (functions, sibling.types, sibling.interner),
        );
    }

    let mut params = FxHashMap::default();
    for item in &entry_hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let module_key = local_import_module_key(entry_interner.resolve(import.path));
        let Some((functions, sibling_types, sibling_interner)) =
            siblings_by_key.get(module_key.as_str())
        else {
            continue;
        };
        for import_item in &import.items {
            let imported_name = entry_interner.resolve(import_item.name);
            let Some(func) = functions.get(imported_name) else {
                continue;
            };
            params.insert(
                import_item.def_id,
                remap_function_param_info(
                    func,
                    entry_types,
                    sibling_types,
                    sibling_interner,
                    entry_interner,
                    &FxHashMap::default(),
                ),
            );
        }
    }
    params
}

pub fn build_local_import_namespaces<'entry>(
    entry_hir: &'entry HirModule,
    entry_interner: &Interner,
    entry_types: &mut TypeTable,
    resolver: &impl NamespaceImportLookup,
    siblings: &[SiblingModuleExports<'entry>],
) -> ImportedNamespaceInfo<'entry> {
    // Borrow the already-owned sibling keys. Namespace emission is a hot
    // probe, so cloning every key into a second index only adds allocation;
    // the borrowed-key index keeps the same O(1) lookup without duplicating
    // the strings.
    let siblings_by_key = siblings
        .iter()
        .map(|sibling| (sibling.module_key.as_str(), sibling))
        .collect::<FxHashMap<_, _>>();

    let mut modules = FxHashMap::default();
    let mut function_params = FxHashMap::default();
    let mut word_policy_params = FxHashMap::default();
    let mut function_effects = FxHashMap::default();
    let mut exports = FxHashMap::default();
    let mut type_paths = FxHashMap::default();
    let mut canonical_members = FxHashMap::default();
    let mut struct_fields = FxHashMap::default();
    let mut struct_field_defaults = FxHashMap::default();
    let mut imported_nominals = FxHashMap::default();
    let mut specialized_nominals = FxHashSet::default();
    let mut struct_methods = FxHashMap::default();
    let mut failable_method_defs = FxHashSet::default();
    let mut async_method_defs = FxHashSet::default();
    let mut mut_self_method_defs = FxHashSet::default();
    let mut method_return_types = FxHashMap::default();
    let mut method_err_types = FxHashMap::default();
    let mut method_params = FxHashMap::default();
    let mut enum_variants = FxHashMap::default();
    for item in &entry_hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let module_key = local_import_module_key(entry_interner.resolve(import.path));
        // D22.5: a selective import that binds a type needs the same nominal
        // emit facts (type paths, fields, methods) a namespace import records,
        // keyed through the import path the resolver installed the interface
        // under. Recorded once per import; the selective binding itself stays
        // a non-namespace.
        if import.selective
            && import
                .items
                .iter()
                .any(|item| selective_item_names_type(resolver, import.path, item.name))
        {
            collect_imported_struct_fields(resolver, import.path, &mut struct_fields);
            if let Some(sibling) = siblings_by_key.get(module_key.as_str()).copied() {
                let nominal_defs = collect_sibling_nominal_def_map(
                    entry_interner,
                    resolver,
                    import.path,
                    sibling.hir,
                    sibling.interner,
                );
                specialized_nominals
                    .extend(specialized_sibling_nominals(sibling.hir, &nominal_defs));
                collect_carried_nominal_declarations(
                    sibling.hir,
                    sibling.interner,
                    sibling.types,
                    &nominal_defs,
                    entry_types,
                    entry_interner,
                    &mut imported_nominals,
                );
                crate::carried_defaults::collect_sibling_struct_defaults(
                    sibling,
                    &nominal_defs,
                    resolver,
                    import.path,
                    entry_types,
                    entry_interner,
                    &mut struct_field_defaults,
                );
                collect_sibling_type_paths(
                    entry_interner,
                    resolver,
                    import.path,
                    sibling,
                    &mut type_paths,
                    &mut enum_variants,
                );
                collect_sibling_struct_methods(
                    entry_interner,
                    resolver,
                    import.path,
                    sibling.hir,
                    sibling.interner,
                    sibling.types,
                    entry_types,
                    &nominal_defs,
                    &mut struct_methods,
                    &mut failable_method_defs,
                    &mut async_method_defs,
                    &mut method_return_types,
                    &mut method_err_types,
                    &mut method_params,
                );
                collect_sibling_mut_self_methods(
                    entry_interner,
                    resolver,
                    import.path,
                    sibling.hir,
                    sibling.interner,
                    sibling.types,
                    &mut mut_self_method_defs,
                );
            } else {
                collect_current_module_type_paths(
                    entry_interner,
                    resolver,
                    import.path,
                    &mut type_paths,
                    &mut enum_variants,
                );
            }
        }
        for import_item in &import.items {
            // EOT-2W: selective bindings are caller-owned value locals, never
            // namespaces — no module/export/type-path/canonical-member
            // metadata may be recorded against them. Direct-call param and
            // effect facts for the bound value are registered so failable and
            // async propagation matches the equivalent namespace member call.
            if import.selective {
                if let Some(sibling) = siblings_by_key.get(module_key.as_str()).copied() {
                    record_selective_value_facts(
                        entry_interner,
                        import_item,
                        sibling,
                        entry_types,
                        &file_interface_error_types(resolver, entry_interner, import.path),
                        &mut function_params,
                        &mut function_effects,
                    );
                }
                continue;
            }
            let binding = import_item.alias.unwrap_or(import_item.name);
            collect_word_policy_params(
                resolver,
                entry_interner,
                binding,
                import_item.def_id,
                &mut word_policy_params,
            );
            collect_imported_struct_fields(resolver, binding, &mut struct_fields);
            record_namespace_canonical_members(
                resolver,
                entry_interner,
                binding,
                import_item.def_id,
                &mut canonical_members,
            );
            let Some(sibling) = siblings_by_key.get(module_key.as_str()).copied() else {
                collect_current_module_type_paths(
                    entry_interner,
                    resolver,
                    binding,
                    &mut type_paths,
                    &mut enum_variants,
                );
                continue;
            };
            modules.insert(import_item.def_id, sibling.module_path.clone());
            exports.insert(
                import_item.def_id,
                sibling.exports.iter().cloned().collect(),
            );
            // Nominal types referenced by sibling metadata (params, effects,
            // method returns) must compare as the importer-local defs the
            // entry's typecheck registered for the same exported types.
            // Raw sibling def ids collide with unrelated entry-local defs and
            // break type equality across the package boundary.
            let nominal_defs = collect_sibling_nominal_def_map(
                entry_interner,
                resolver,
                binding,
                sibling.hir,
                sibling.interner,
            );
            specialized_nominals.extend(specialized_sibling_nominals(sibling.hir, &nominal_defs));
            collect_carried_nominal_declarations(
                sibling.hir,
                sibling.interner,
                sibling.types,
                &nominal_defs,
                entry_types,
                entry_interner,
                &mut imported_nominals,
            );
            crate::carried_defaults::collect_sibling_struct_defaults(
                sibling,
                &nominal_defs,
                resolver,
                binding,
                entry_types,
                entry_interner,
                &mut struct_field_defaults,
            );
            collect_namespace_function_params(
                import_item.def_id,
                sibling,
                entry_interner,
                entry_types,
                &nominal_defs,
                &file_interface_error_types(resolver, entry_interner, binding),
                &mut function_params,
                &mut function_effects,
            );
            collect_sibling_type_paths(
                entry_interner,
                resolver,
                binding,
                sibling,
                &mut type_paths,
                &mut enum_variants,
            );
            collect_sibling_struct_methods(
                entry_interner,
                resolver,
                binding,
                sibling.hir,
                sibling.interner,
                sibling.types,
                entry_types,
                &nominal_defs,
                &mut struct_methods,
                &mut failable_method_defs,
                &mut async_method_defs,
                &mut method_return_types,
                &mut method_err_types,
                &mut method_params,
            );
            collect_sibling_mut_self_methods(
                entry_interner,
                resolver,
                binding,
                sibling.hir,
                sibling.interner,
                sibling.types,
                &mut mut_self_method_defs,
            );
        }
    }

    ImportedNamespaceInfo {
        specialized_nominals,
        modules,
        function_params,
        word_policy_params,
        function_effects,
        exports,
        type_paths,
        canonical_members,
        struct_fields,
        struct_field_defaults,
        imported_nominals,
        interface_methods: resolver
            .imported_file_interface_methods()
            .into_iter()
            .collect(),
        struct_methods,
        failable_method_defs,
        async_method_defs,
        mut_self_method_defs,
        method_return_types,
        method_err_types,
        method_params,
        enum_variants,
    }
}

fn collect_word_policy_params(
    resolver: &impl NamespaceImportLookup,
    interner: &Interner,
    binding: radix_lexer::Symbol,
    def_id: DefId,
    result: &mut FxHashMap<
        (DefId, String),
        Vec<(usize, radix_lexer::Symbol, radix_hir::WordPolicySlot)>,
    >,
) {
    for (member, _) in resolver.namespace_file_function_exports(binding) {
        let policies = resolver.namespace_file_function_word_policy_params(binding, member);
        if !policies.is_empty() {
            let canonical = resolver.namespace_file_canonical_export_name(binding, member);
            result.insert(
                (def_id, interner.resolve(member).to_owned()),
                policies.clone(),
            );
            result.insert((def_id, interner.resolve(canonical).to_owned()), policies);
        }
    }
}

/// Whether a selective import member names a type export of `path` (D22.5).
fn selective_item_names_type(
    resolver: &impl NamespaceImportLookup,
    path: radix_lexer::Symbol,
    member: radix_lexer::Symbol,
) -> bool {
    let canonical = resolver.namespace_file_canonical_export_name(path, member);
    resolver
        .imported_file_type_exports(path)
        .iter()
        .any(|export| {
            resolver.namespace_file_canonical_export_name(path, export.member) == canonical
        })
}

fn rust_export_ident(
    resolver: &impl NamespaceImportLookup,
    entry_interner: &Interner,
    binding: radix_lexer::Symbol,
    member: radix_lexer::Symbol,
) -> String {
    entry_interner
        .resolve(resolver.namespace_file_canonical_export_name(binding, member))
        .to_owned()
}

/// Imported nominal exports can retain a qualified Faber name such as
/// `program.Program`. Rust uses `::` between the segments of a type path.
pub(crate) fn rust_nominal_export_path(name: &str) -> String {
    name.replace('.', "::")
}

fn record_namespace_canonical_members(
    resolver: &impl NamespaceImportLookup,
    entry_interner: &Interner,
    binding: radix_lexer::Symbol,
    namespace_def_id: DefId,
    canonical_members: &mut FxHashMap<DefId, FxHashMap<String, String>>,
) {
    let mut map = FxHashMap::default();
    for surface_sym in resolver.namespace_file_export_names(binding) {
        let canonical_sym = resolver.namespace_file_canonical_export_name(binding, surface_sym);
        let surface = entry_interner.resolve(surface_sym);
        let canonical = entry_interner.resolve(canonical_sym);
        if surface != canonical {
            map.insert(surface.to_owned(), canonical.to_owned());
        }
    }
    if !map.is_empty() {
        canonical_members.insert(namespace_def_id, map);
    }
}

fn collect_imported_struct_fields(
    resolver: &impl NamespaceImportLookup,
    binding: radix_lexer::Symbol,
    struct_fields: &mut FxHashMap<DefId, Vec<ImportedStructFieldInfo>>,
) {
    for (def_id, fields) in resolver.imported_file_structs_for_namespace(binding) {
        struct_fields.insert(def_id, fields);
    }
}

fn collect_current_module_type_paths(
    entry_interner: &Interner,
    resolver: &impl NamespaceImportLookup,
    binding: radix_lexer::Symbol,
    type_paths: &mut FxHashMap<DefId, String>,
    enum_variants: &mut FxHashMap<DefId, ImportedEnumVariantInfo>,
) {
    for export in resolver.imported_file_type_exports(binding) {
        let path = rust_nominal_export_path(&rust_export_ident(
            resolver,
            entry_interner,
            binding,
            export.member,
        ));
        record_imported_enum_variants(
            entry_interner,
            resolver,
            binding,
            export.def_id,
            &path,
            type_paths,
            enum_variants,
        );
        type_paths.insert(export.def_id, path);
    }
}

/// Register emit type paths for a transitive local-import leaf (MRL-4).
///
/// The semantic layer installs sibling module interfaces so cross-module
/// generic-element field types (`list<attribute.BufferAttribute>`) remap;
/// those nominals have no consumer HIR import binding, so
/// [`build_local_import_namespaces`] never sees them. This registers their
/// emit paths through the sibling's real crate module path — the local
/// analog of the transitive library-leaf registration.
pub fn register_transitive_sibling_type_paths(
    entry_interner: &Interner,
    resolver: &impl NamespaceImportLookup,
    binding: radix_lexer::Symbol,
    sibling: &SiblingModuleExports<'_>,
    type_paths: &mut FxHashMap<DefId, String>,
    enum_variants: &mut FxHashMap<DefId, ImportedEnumVariantInfo>,
) {
    collect_sibling_type_paths(
        entry_interner,
        resolver,
        binding,
        sibling,
        type_paths,
        enum_variants,
    );
}

fn collect_sibling_type_paths(
    entry_interner: &Interner,
    resolver: &impl NamespaceImportLookup,
    binding: radix_lexer::Symbol,
    sibling: &SiblingModuleExports<'_>,
    type_paths: &mut FxHashMap<DefId, String>,
    enum_variants: &mut FxHashMap<DefId, ImportedEnumVariantInfo>,
) {
    for export in resolver.imported_file_type_exports(binding) {
        let mut path = String::from("crate");
        for segment in &sibling.module_path {
            path.push_str("::");
            path.push_str(segment);
        }
        path.push_str("::");
        path.push_str(&rust_nominal_export_path(&rust_export_ident(
            resolver,
            entry_interner,
            binding,
            export.member,
        )));
        record_imported_enum_variants(
            entry_interner,
            resolver,
            binding,
            export.def_id,
            &path,
            type_paths,
            enum_variants,
        );
        type_paths.insert(export.def_id, path);
    }
}

fn record_imported_enum_variants(
    entry_interner: &Interner,
    resolver: &impl NamespaceImportLookup,
    binding: radix_lexer::Symbol,
    enum_def: DefId,
    type_path: &str,
    type_paths: &mut FxHashMap<DefId, String>,
    enum_variants: &mut FxHashMap<DefId, ImportedEnumVariantInfo>,
) {
    for variant in resolver.imported_file_enum_variants(binding) {
        if variant.enum_def != enum_def {
            continue;
        }
        let name = entry_interner.resolve(variant.name);
        type_paths.insert(variant.variant_def, format!("{type_path}::{name}"));
        enum_variants.insert(
            variant.variant_def,
            ImportedEnumVariantInfo {
                enum_def,
                fields: variant
                    .commune_fields
                    .iter()
                    .chain(variant.fields.iter())
                    .map(|field| field.name)
                    .collect(),
                field_types: variant
                    .commune_fields
                    .iter()
                    .chain(variant.fields.iter())
                    .map(|field| field.ty)
                    .collect(),
                commune_fields: variant
                    .commune_fields
                    .iter()
                    .map(|field| field.name)
                    .collect(),
            },
        );
    }
}

/// Register direct-call param/effect facts for one selective value binding.
///
/// EOT-2W: a selective binding's `DefId` is the caller-owned local, so the
/// facts are keyed under that def with both the exported spelling and the
/// local alias. The nominal-def remap stays empty for the same reason
/// [`build_local_import_function_params`] keeps it empty: the binding is not
/// a namespace key the resolver can answer for.
fn record_selective_value_facts<'a>(
    entry_interner: &Interner,
    import_item: &radix_hir::HirImportItem,
    sibling: &SiblingModuleExports<'a>,
    entry_types: &mut TypeTable,
    interface_errs: &FxHashMap<String, TypeId>,
    function_params: &mut FxHashMap<(DefId, String), Vec<FunctionParamInfo<'a>>>,
    function_effects: &mut FxHashMap<(DefId, String), ImportedNamespaceFunctionEffects>,
) {
    let exported = entry_interner.resolve(import_item.name).to_owned();
    for item in &sibling.hir.items {
        let HirItemKind::Function(func) = &item.kind else {
            continue;
        };
        if sibling.interner.resolve(func.name) != exported {
            continue;
        }
        let params = remap_function_param_info(
            func,
            entry_types,
            sibling.types,
            sibling.interner,
            entry_interner,
            &FxHashMap::default(),
        );
        let effects = ImportedNamespaceFunctionEffects {
            policy_specialized: crate::module::is_policy_specialized(func),
            is_failable: func.err_ty.is_some()
                || sibling
                    .failable_defs
                    .is_some_and(|defs| defs.contains(&item.def_id)),
            is_async: func.is_async,
            ret_ty: func.ret_ty.map(|ty| {
                remap_type_id_with_nominal_defs(
                    ty,
                    sibling.types,
                    entry_types,
                    &FxHashMap::default(),
                    sibling.interner,
                    entry_interner,
                )
            }),
            err_ty: interface_errs.get(&exported).copied().or_else(|| {
                func.err_ty.map(|ty| {
                    remap_type_id_with_nominal_defs(
                        ty,
                        sibling.types,
                        entry_types,
                        &FxHashMap::default(),
                        sibling.interner,
                        entry_interner,
                    )
                })
            }),
        };
        for key in [
            import_item.name,
            import_item.alias.unwrap_or(import_item.name),
        ] {
            let member = entry_interner.resolve(key).to_owned();
            function_params.insert((import_item.def_id, member.clone()), params.clone());
            function_effects.insert((import_item.def_id, member), effects);
        }
        break;
    }
}

fn collect_namespace_function_params<'a>(
    namespace_def_id: DefId,
    sibling: &SiblingModuleExports<'a>,
    entry_interner: &Interner,
    entry_types: &mut TypeTable,
    nominal_defs: &FxHashMap<DefId, DefId>,
    interface_errs: &FxHashMap<String, TypeId>,
    params: &mut FxHashMap<(DefId, String), Vec<FunctionParamInfo<'a>>>,
    effects: &mut FxHashMap<(DefId, String), ImportedNamespaceFunctionEffects>,
) {
    for item in &sibling.hir.items {
        let HirItemKind::Function(func) = &item.kind else {
            continue;
        };
        let name = sibling.interner.resolve(func.name).to_owned();
        params.insert(
            (namespace_def_id, name.clone()),
            remap_function_param_info(
                func,
                entry_types,
                sibling.types,
                sibling.interner,
                entry_interner,
                nominal_defs,
            ),
        );
        let err_ty = interface_errs.get(&name).copied().or_else(|| {
            func.err_ty.map(|ty| {
                remap_type_id_with_nominal_defs(
                    ty,
                    sibling.types,
                    entry_types,
                    nominal_defs,
                    sibling.interner,
                    entry_interner,
                )
            })
        });
        effects.insert(
            (namespace_def_id, name),
            ImportedNamespaceFunctionEffects {
                policy_specialized: crate::module::is_policy_specialized(func),
                is_failable: func.err_ty.is_some()
                    || sibling
                        .failable_defs
                        .is_some_and(|defs| defs.contains(&item.def_id)),
                is_async: func.is_async,
                ret_ty: func.ret_ty.map(|ty| {
                    remap_type_id_with_nominal_defs(
                        ty,
                        sibling.types,
                        entry_types,
                        nominal_defs,
                        sibling.interner,
                        entry_interner,
                    )
                }),
                err_ty,
            },
        );
    }
}

/// Declared `⇥` types of a namespace's exported functions, as the importer's
/// typecheck installed them (canonical export name to error type).
///
/// A sibling's own type table names an error type it imported from a third
/// module by the sibling's def id, which no def map built from the sibling's
/// own items can translate: the raw id then aliases an unrelated entry-local
/// def. The file interface carries the same signature already expressed in the
/// importer's type table, so it is the authority for the error type when the
/// namespace has one.
pub(crate) fn file_interface_error_types(
    resolver: &impl NamespaceImportLookup,
    entry_interner: &Interner,
    namespace: radix_lexer::Symbol,
) -> FxHashMap<String, TypeId> {
    let mut errs = FxHashMap::default();
    if !resolver.namespace_has_file_interface(namespace) {
        return errs;
    }
    for (member, sig) in resolver.namespace_file_function_exports(namespace) {
        let Some(err) = sig.err else {
            continue;
        };
        let canonical = resolver.namespace_file_canonical_export_name(namespace, member);
        errs.insert(entry_interner.resolve(canonical).to_owned(), err);
    }
    errs
}

/// Record sibling genus methods emitted with `&mut self`, keyed by importer-local
/// receiver `DefId` and canonical method name.
pub fn collect_sibling_mut_self_methods(
    entry_interner: &Interner,
    resolver: &impl NamespaceImportLookup,
    binding: radix_lexer::Symbol,
    sibling_hir: &HirModule,
    sibling_interner: &Interner,
    sibling_types: &TypeTable,
    mut_self_method_defs: &mut FxHashSet<(DefId, String)>,
) {
    let type_exports = resolver.imported_file_type_exports(binding);
    let sibling_codegen = RustCodegen::new_with_types(sibling_hir, sibling_interner, sibling_types);
    let mut sibling_structs_by_name = FxHashMap::default();
    for item in &sibling_hir.items {
        let HirItemKind::Struct(strukt) = &item.kind else {
            continue;
        };
        let name = sibling_interner.resolve(strukt.name);
        sibling_structs_by_name.insert(name.to_owned(), (item.def_id, strukt));
    }
    for export in type_exports {
        let canonical = resolver.namespace_file_canonical_export_name(binding, export.member);
        let name = entry_interner.resolve(canonical);
        let Some(&(struct_def, strukt)) = sibling_structs_by_name.get(name) else {
            continue;
        };
        let siblings: Vec<_> = strukt.methods.iter().collect();
        for method in &strukt.methods {
            if crate::decl::trait_method_receiver(&sibling_codegen, struct_def, method, &siblings)
                == "&mut self"
            {
                let method_name = sibling_interner.resolve(method.func.name).to_owned();
                mut_self_method_defs.insert((export.def_id, method_name));
            }
        }
    }
}

pub fn collect_sibling_struct_methods(
    entry_interner: &Interner,
    resolver: &impl NamespaceImportLookup,
    binding: radix_lexer::Symbol,
    sibling_hir: &HirModule,
    sibling_interner: &Interner,
    sibling_types: &TypeTable,
    entry_types: &mut TypeTable,
    nominal_defs: &FxHashMap<DefId, DefId>,
    struct_methods: &mut FxHashMap<(DefId, String), DefId>,
    failable_method_defs: &mut FxHashSet<(DefId, String)>,
    async_method_defs: &mut FxHashSet<(DefId, String)>,
    method_return_types: &mut FxHashMap<(DefId, String), TypeId>,
    method_err_types: &mut FxHashMap<(DefId, String), TypeId>,
    method_params: &mut FxHashMap<(DefId, String), Vec<FunctionParamInfo<'_>>>,
) {
    // Map entry-unit type DefIds (from import typecheck) onto sibling genus methods
    // so cross-unit `value.method()` resolves return types for Option wrapping.
    let type_exports = resolver.imported_file_type_exports(binding);
    let mut sibling_structs_by_name = FxHashMap::default();
    for item in &sibling_hir.items {
        let HirItemKind::Struct(strukt) = &item.kind else {
            continue;
        };
        let name = sibling_interner.resolve(strukt.name);
        sibling_structs_by_name.insert(name.to_owned(), strukt);
    }
    for export in type_exports {
        // `export.member` is the consumer-locale surface spelling; the
        // sibling HIR keeps the canonical struct name.
        let canonical = resolver.namespace_file_canonical_export_name(binding, export.member);
        let name = entry_interner.resolve(canonical);
        let Some(strukt) = sibling_structs_by_name.get(name) else {
            continue;
        };
        // The genus's declared parameters, in the importer's symbols: a method
        // signature that says `T` means the receiver's type argument for `T`.
        let genus = GenericNames::new(sibling_interner, entry_interner)
            .entry_symbols(strukt.type_params.iter().map(|param| param.name));
        for method in &strukt.methods {
            // Key the method under its resolved name: symbol indices are
            // per-unit, so the sibling's raw symbol would never match the
            // entry's lookup symbol for the same method name.
            let method_name = sibling_interner.resolve(method.func.name).to_owned();
            let method_key = (export.def_id, method_name.clone());
            struct_methods.insert(method_key.clone(), method.def_id);
            if method.func.is_async && !method.func.is_generator {
                async_method_defs.insert(method_key.clone());
            }
            if let Some(err_ty) = method.func.err_ty {
                failable_method_defs.insert(method_key.clone());
                method_err_types.insert(
                    method_key.clone(),
                    remap_type_id_with_nominal_defs(
                        err_ty,
                        sibling_types,
                        entry_types,
                        nominal_defs,
                        sibling_interner,
                        entry_interner,
                    ),
                );
            }
            if let Some(ret_ty) = method.func.ret_ty {
                method_return_types.insert(
                    method_key.clone(),
                    remap_type_id_with_nominal_defs(
                        ret_ty,
                        sibling_types,
                        entry_types,
                        nominal_defs,
                        sibling_interner,
                        entry_interner,
                    ),
                );
            }
            method_params.insert(
                method_key,
                remap_callable_param_info(
                    &method.func,
                    genus.clone(),
                    entry_types,
                    sibling_types,
                    sibling_interner,
                    entry_interner,
                    nominal_defs,
                ),
            );
        }
    }
}

/// Build the sibling-nominal-def → importer-local-def map for one namespace
/// import binding.
///
/// Sibling units allocate their own `DefId` space; the entry unit's typecheck
/// registers the imported types under importer-local ids exposed by the
/// resolver's type exports. Nominal types remapped with raw sibling ids would
/// alias unrelated entry-local definitions, so cross-unit type remapping
/// consults this name-keyed map.
pub fn collect_sibling_nominal_def_map(
    entry_interner: &Interner,
    resolver: &impl NamespaceImportLookup,
    binding: radix_lexer::Symbol,
    sibling_hir: &HirModule,
    sibling_interner: &Interner,
) -> FxHashMap<DefId, DefId> {
    let mut sibling_def_by_name = FxHashMap::default();
    for item in &sibling_hir.items {
        let name = match &item.kind {
            HirItemKind::Struct(strukt) => sibling_interner.resolve(strukt.name),
            HirItemKind::Enum(enum_item) => sibling_interner.resolve(enum_item.name),
            HirItemKind::Interface(interface) => sibling_interner.resolve(interface.name),
            _ => continue,
        };
        sibling_def_by_name.insert(name.to_owned(), item.def_id);
    }
    let mut map = FxHashMap::default();
    for export in resolver.imported_file_type_exports(binding) {
        let canonical = resolver.namespace_file_canonical_export_name(binding, export.member);
        let name = entry_interner.resolve(canonical);
        if let Some(sibling_def) = sibling_def_by_name.get(name) {
            map.insert(*sibling_def, export.def_id);
        }
    }
    map
}

#[must_use]
pub fn local_import_module_key(raw: &str) -> String {
    let trimmed = raw.trim_start_matches("./").trim_start_matches('/');
    let path = Path::new(trimmed);
    let without_extension = path.with_extension("");
    without_extension
        .components()
        .filter_map(|component| component.as_os_str().to_str())
        .filter(|segment| !segment.is_empty())
        .collect::<Vec<_>>()
        .join("/")
}

/// Build namespace emit metadata for file-interface provider imports (e.g. `triga:triga`).
///
/// Maps the import binding `DefId` to a Rust module path segment list so calls
/// become `crate::triga::vector3` and types become `crate::triga::Vector3`.
pub fn build_file_import_namespaces(
    entry_hir: &HirModule,
    entry_interner: &Interner,
    resolver: &impl NamespaceImportLookup,
) -> ImportedNamespaceInfo<'static> {
    let mut modules = FxHashMap::default();
    let mut function_params = FxHashMap::default();
    let mut word_policy_params = FxHashMap::default();
    let mut function_effects = FxHashMap::default();
    let mut exports = FxHashMap::default();
    let mut type_paths = FxHashMap::default();
    let mut canonical_members = FxHashMap::default();
    let mut struct_fields = FxHashMap::default();
    let mut enum_variants = FxHashMap::default();

    for item in &entry_hir.items {
        let HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        // Selective provider imports can introduce nominal definitions and
        // variants through the interface, even though their bindings are not
        // namespaces. Register the same importer-local type facts as local imports.
        if import.selective {
            if import
                .items
                .iter()
                .any(|item| selective_item_names_type(resolver, import.path, item.name))
            {
                collect_imported_struct_fields(resolver, import.path, &mut struct_fields);
                collect_current_module_type_paths(
                    entry_interner,
                    resolver,
                    import.path,
                    &mut type_paths,
                    &mut enum_variants,
                );
            }
            continue;
        }
        for import_item in &import.items {
            let binding = import_item.alias.unwrap_or(import_item.name);
            if !resolver.namespace_has_file_interface(binding) {
                continue;
            }
            collect_word_policy_params(
                resolver,
                entry_interner,
                binding,
                import_item.def_id,
                &mut word_policy_params,
            );
            collect_imported_struct_fields(resolver, binding, &mut struct_fields);

            // The interner owns the spelling for the duration of emission;
            // borrow it until the target-safe identifier is built instead of
            // allocating an intermediate module-name String.
            let rust_ident = rust_module_ident(entry_interner.resolve(binding));
            record_namespace_canonical_members(
                resolver,
                entry_interner,
                binding,
                import_item.def_id,
                &mut canonical_members,
            );

            let mut export_names = FxHashSet::default();
            for name_sym in resolver.namespace_file_export_names(binding) {
                export_names.insert(entry_interner.resolve(name_sym).to_owned());
            }
            for export in resolver.imported_file_type_exports(binding) {
                let member = rust_nominal_export_path(&rust_export_ident(
                    resolver,
                    entry_interner,
                    binding,
                    export.member,
                ));
                let path = format!("crate::{rust_ident}::{member}");
                record_imported_enum_variants(
                    entry_interner,
                    resolver,
                    binding,
                    export.def_id,
                    &path,
                    &mut type_paths,
                    &mut enum_variants,
                );
                type_paths.insert(export.def_id, path);
            }

            for (member_sym, sig) in resolver.namespace_file_function_exports(binding) {
                let member = entry_interner.resolve(member_sym).to_owned();
                // The interface was installed into the importer's tables, so its
                // parameter types and its declared parameters already share the
                // importer's symbols.
                let generics = CallableGenerics {
                    genus: Arc::from([]),
                    own: sig.type_params.iter().map(|param| param.name).collect(),
                    sizes: sig
                        .type_params
                        .iter()
                        .filter(|param| param.sort == GenericParamSort::Size)
                        .map(|param| param.name)
                        .collect(),
                    ret: Some(sig.ret),
                };
                let params = sig
                    .params
                    .iter()
                    .map(|param| FunctionParamInfo {
                        def_id: DefId(0),
                        ty: param.ty,
                        mode: hir_param_mode(param.mode),
                        inferred_borrow: Some(false),
                        // Only a `sponte` slot is an `Option` in the callee; a
                        // merely defaulted slot is a plain `T` whose default the
                        // signature does not carry.
                        optional: param.sponte,
                        default: None,
                        default_literal: None,
                        default_uncarried: param.optional && !param.sponte,
                        generics: generics.clone(),
                    })
                    .collect::<Vec<_>>();
                let effects = ImportedNamespaceFunctionEffects {
                    policy_specialized: sig
                        .type_params
                        .iter()
                        .any(|param| param.sort == GenericParamSort::Policy)
                        && sig.type_params.iter().all(|param| {
                            param.sort != GenericParamSort::Policy || param.domain.is_some()
                        }),
                    is_failable: sig.err.is_some(),
                    is_async: sig.is_async,
                    err_ty: sig.err,
                    ret_ty: Some(sig.ret),
                };
                // HIR records canonical library export names, so key the
                // metadata under the canonical spelling as well as the
                // consumer-locale surface; the emit path looks up by the HIR
                // member name.
                let canonical = entry_interner
                    .resolve(resolver.namespace_file_canonical_export_name(binding, member_sym));
                function_params.insert((import_item.def_id, member.clone()), params.clone());
                function_effects.insert((import_item.def_id, member.clone()), effects);
                if canonical != member {
                    function_params.insert((import_item.def_id, canonical.to_owned()), params);
                    function_effects.insert((import_item.def_id, canonical.to_owned()), effects);
                }
            }

            modules.insert(import_item.def_id, vec![rust_ident.into_owned()]);
            exports.insert(import_item.def_id, export_names);
        }
    }

    ImportedNamespaceInfo {
        specialized_nominals: FxHashSet::default(),
        modules,
        function_params,
        word_policy_params,
        function_effects,
        exports,
        type_paths,
        canonical_members,
        struct_fields,
        struct_field_defaults: FxHashMap::default(),
        imported_nominals: FxHashMap::default(),
        interface_methods: resolver
            .imported_file_interface_methods()
            .into_iter()
            .collect(),
        struct_methods: FxHashMap::default(),
        failable_method_defs: FxHashSet::default(),
        async_method_defs: FxHashSet::default(),
        mut_self_method_defs: FxHashSet::default(),
        method_return_types: FxHashMap::default(),
        method_err_types: FxHashMap::default(),
        method_params: FxHashMap::default(),
        enum_variants,
    }
}

fn rust_module_ident(binding: &str) -> Cow<'_, str> {
    // Provider bindings are already Rust-safe identifiers (triga, norma, …),
    // so keep that common path borrowed. Only a binding that needs sanitation
    // pays for a replacement allocation.
    if binding.contains('-') {
        Cow::Owned(binding.replace('-', "_"))
    } else {
        Cow::Borrowed(binding)
    }
}

fn hir_param_mode(mode: radix_types::SemanticParamMode) -> radix_hir::HirParamMode {
    match mode {
        radix_types::SemanticParamMode::Owned => radix_hir::HirParamMode::Owned,
        radix_types::SemanticParamMode::Ref => radix_hir::HirParamMode::Ref,
        radix_types::SemanticParamMode::MutRef => radix_hir::HirParamMode::Mut,
        radix_types::SemanticParamMode::Move => radix_hir::HirParamMode::From,
    }
}

/// Remap a sibling function's parameter metadata, carrying each `vel` default
/// as an owned literal decoded with the sibling interner so a call that omits
/// the argument emits the sibling's value, not an importer-local symbol.
///
/// A `vel` default cannot be borrowed from `func` (the sibling HIR does not
/// outlive the metadata), so the `default` expression field stays empty. A
/// default that is not a literal marks the slot `default_uncarried`: the callee
/// slot is a plain `T`, never the optional wrapper a `sponte` slot takes.
///
/// Each parameter keeps its generic identity: `T` in the sibling signature is
/// the importer's `T` in the remapped type, and the function's declared
/// parameters ride along in [`FunctionParamInfo::generics`] so a call site can
/// bind them.
pub fn remap_function_param_info<'entry>(
    func: &HirFunction,
    entry_types: &mut TypeTable,
    sibling_types: &TypeTable,
    sibling_interner: &Interner,
    entry_interner: &Interner,
    nominal_defs: &FxHashMap<DefId, DefId>,
) -> Vec<FunctionParamInfo<'entry>> {
    remap_callable_param_info(
        func,
        Arc::from([]),
        entry_types,
        sibling_types,
        sibling_interner,
        entry_interner,
        nominal_defs,
    )
}

/// [`remap_function_param_info`] for a genus method: `genus` is the importer's
/// spelling of the declaring genus's parameters, bound at a call by the
/// receiver's type arguments.
fn remap_callable_param_info<'entry>(
    func: &HirFunction,
    genus: Arc<[radix_lexer::Symbol]>,
    entry_types: &mut TypeTable,
    sibling_types: &TypeTable,
    sibling_interner: &Interner,
    entry_interner: &Interner,
    nominal_defs: &FxHashMap<DefId, DefId>,
) -> Vec<FunctionParamInfo<'entry>> {
    let names = GenericNames::new(sibling_interner, entry_interner);
    let generics = CallableGenerics {
        genus,
        own: names.entry_symbols(func.type_params.iter().map(|param| param.name)),
        sizes: names.entry_symbols(
            func.type_params
                .iter()
                .filter(|param| param.kind == GenericParamKind::Size)
                .map(|param| param.name),
        ),
        ret: func.ret_ty.map(|ret| {
            remap_type_id_with_nominal_defs(
                ret,
                sibling_types,
                entry_types,
                nominal_defs,
                sibling_interner,
                entry_interner,
            )
        }),
    };
    func.params
        .iter()
        .map(|param| {
            let default_literal = param.default.as_ref().and_then(|default| {
                imported_default_literal(default, sibling_types, sibling_interner)
            });
            FunctionParamInfo {
                def_id: param.def_id,
                ty: remap_type_id_with_nominal_defs(
                    param.ty,
                    sibling_types,
                    entry_types,
                    nominal_defs,
                    sibling_interner,
                    entry_interner,
                ),
                mode: param.mode,
                inferred_borrow: Some(false),
                optional: param.optional,
                default: None,
                default_uncarried: param.default.is_some() && default_literal.is_none(),
                default_literal,
                generics: generics.clone(),
            }
        })
        .collect()
}

/// Decode a sibling `vel` default into an owned literal.
///
/// Returns `None` for a default the importer cannot carry without the sibling
/// `Symbol`/`TypeId` space (non-literal expressions and payloads such as
/// big integers, byte strings, regexes, and JSON trees).
fn imported_default_literal(
    default: &HirExpression,
    _sibling_types: &TypeTable,
    sibling_interner: &Interner,
) -> Option<ImportedDefaultLiteral> {
    // `HirLiteral::Int`/`Float` are magnitudes: the parser keeps the sign as
    // `Unary(Neg, Literal(..))`. Carry it rather than dropping the default.
    if let HirExpressionKind::Unary(HirUnOp::Neg, operand) = &default.kind {
        return match &operand.kind {
            HirExpressionKind::Literal(HirLiteral::Int(magnitude)) => (*magnitude
                <= i64::MAX as u64 + 1)
                .then_some(ImportedDefaultLiteral::NegativeInt(*magnitude)),
            HirExpressionKind::Literal(HirLiteral::Infinity) => {
                Some(ImportedDefaultLiteral::NegativeFloat(f64::INFINITY))
            }
            HirExpressionKind::Literal(HirLiteral::Float(value)) => {
                Some(ImportedDefaultLiteral::NegativeFloat(*value))
            }
            HirExpressionKind::Literal(HirLiteral::FloatText { value, text, .. }) => {
                Some(ImportedDefaultLiteral::NegativeFloatText {
                    value: *value,
                    text: sibling_interner.resolve(*text).to_owned(),
                })
            }
            _ => None,
        };
    }
    let HirExpressionKind::Literal(literal) = &default.kind else {
        return None;
    };
    match literal {
        HirLiteral::Int(value) => Some(ImportedDefaultLiteral::Int(*value)),
        HirLiteral::Infinity => Some(ImportedDefaultLiteral::Float(f64::INFINITY)),
        HirLiteral::NaN => Some(ImportedDefaultLiteral::Float(f64::NAN)),
        HirLiteral::Float(value) => Some(ImportedDefaultLiteral::Float(*value)),
        HirLiteral::FloatText { value, text, .. } => Some(ImportedDefaultLiteral::FloatText {
            value: *value,
            text: sibling_interner.resolve(*text).to_owned(),
        }),
        HirLiteral::String(symbol) => Some(ImportedDefaultLiteral::Text(
            radix_lexer::string_literal::decode_textus_literal(sibling_interner.resolve(*symbol)),
        )),
        HirLiteral::Bool(value) => Some(ImportedDefaultLiteral::Boolean(*value)),
        HirLiteral::Nil => Some(ImportedDefaultLiteral::None),
        _ => None,
    }
}

/// Names that let a remap carry generic identity between two units.
///
/// A type parameter is an interner symbol, and symbols are unit-local: the
/// sibling's `T` is the importer's `T` only by spelling. The importer's
/// interner is read-only at every caller, so a parameter crosses by looking
/// its spelling up in the importer's table. The importer's own typecheck
/// interned every parameter of every interface it installed, so a signature
/// the importer can call always resolves.
#[derive(Clone, Copy)]
pub(crate) struct GenericNames<'a> {
    pub(crate) sibling: &'a Interner,
    pub(crate) entry: &'a Interner,
}

impl<'a> GenericNames<'a> {
    pub(crate) fn new(sibling: &'a Interner, entry: &'a Interner) -> Self {
        Self { sibling, entry }
    }

    /// The importer's symbol for a sibling-declared parameter name.
    pub(crate) fn entry_symbol(
        self,
        sibling_symbol: radix_lexer::Symbol,
    ) -> Option<radix_lexer::Symbol> {
        self.entry.lookup(self.sibling.resolve(sibling_symbol))
    }

    /// A sibling callable's or genus's declared parameters, as the importer's
    /// symbols. Arguments bind to a declaration by position, so a declaration
    /// the importer cannot name in full binds nothing rather than binding
    /// misaligned: the importer never interned a parameter no call of it can
    /// mention.
    pub(crate) fn entry_symbols(
        self,
        declared: impl IntoIterator<Item = radix_lexer::Symbol>,
    ) -> Arc<[radix_lexer::Symbol]> {
        declared
            .into_iter()
            .map(|symbol| self.entry_symbol(symbol))
            .collect::<Option<Arc<[_]>>>()
            .unwrap_or_else(|| Arc::from([]))
    }
}

/// How a sibling unit's type vocabulary maps into the importer's: nominal
/// definitions through the resolver's export table, generic parameters
/// through [`GenericNames`]. `names` is `None` only for a remap with no
/// importer table to name a parameter in (such a parameter becomes
/// `ignotum`).
struct TypeRemap<'a> {
    nominal_defs: &'a FxHashMap<DefId, DefId>,
    names: Option<GenericNames<'a>>,
}

/// Remap a sibling-unit type into the entry unit's `TypeTable` (no nominal
/// def translation, no generic names). Prefer
/// [`remap_type_id_with_nominal_defs`] when a sibling→importer def map and the
/// two interners are available.
pub fn remap_type_id(from_ty: TypeId, from_types: &TypeTable, to_types: &mut TypeTable) -> TypeId {
    let remap = TypeRemap {
        nominal_defs: &FxHashMap::default(),
        names: None,
    };
    remap_type(from_ty, from_types, to_types, &remap)
}

/// Remap a sibling-unit type into the entry unit's `TypeTable`.
///
/// Nominal types (struct/enum/interface) carry sibling-unit def ids. Copying
/// those raw ids into the entry table aliases unrelated entry-local
/// definitions, breaking both type equality and rendering for cross-module
/// metadata (parameter types, failable error types, method returns).
/// `nominal_defs` translates each sibling nominal def to the importer-local
/// def the entry's typecheck registered for the same exported type; ids
/// absent from the map keep the raw copy (status quo for unexported types).
/// Generic parameters keep their identity: each is renamed into the importer's
/// symbol through `names`.
pub fn remap_type_id_with_nominal_defs(
    from_ty: TypeId,
    from_types: &TypeTable,
    to_types: &mut TypeTable,
    nominal_defs: &FxHashMap<DefId, DefId>,
    sibling_interner: &Interner,
    entry_interner: &Interner,
) -> TypeId {
    let remap = TypeRemap {
        nominal_defs,
        names: Some(GenericNames::new(sibling_interner, entry_interner)),
    };
    remap_type(from_ty, from_types, to_types, &remap)
}

fn remap_type(
    from_ty: TypeId,
    from_types: &TypeTable,
    to_types: &mut TypeTable,
    remap: &TypeRemap<'_>,
) -> TypeId {
    match from_types.get(from_ty) {
        Type::Space(def) => to_types.space(*remap.nominal_defs.get(def).unwrap_or(def)),
        Type::Point(space) => {
            let space = remap_space_ref(space, from_types, to_types, remap);
            to_types.point(space)
        }
        Type::Field {
            domain,
            element,
            layout,
        } => {
            let domain = remap_space_ref(domain, from_types, to_types, remap);
            let element = remap_type(*element, from_types, to_types, remap);
            to_types.intern(Type::Field {
                domain,
                element,
                layout: *layout,
            })
        }
        Type::TensorEdgePolicy(policy) => to_types.tensor_edge_policy(*policy),
        Type::Primitive(primitive) => to_types.primitive(*primitive),
        Type::SizedNumeric(primitive, width) => to_types.sized_numeric(*primitive, *width),
        Type::ModularWord(width) => to_types.intern(Type::ModularWord(*width)),
        Type::RangedInt {
            policy,
            width,
            lo,
            hi,
        } => to_types.ranged_int(*policy, *width, *lo, *hi),
        Type::WitnessRangedInt {
            policy,
            width,
            lo,
            hi,
        } => {
            let lo = remap_index_id(*lo, from_types, to_types, remap);
            let hi = remap_index_id(*hi, from_types, to_types, remap);
            to_types.witness_ranged_int(*policy, *width, lo, hi)
        }
        Type::Bits(width) => to_types.bits(*width),
        Type::SaturatingWord(width) => to_types.intern(Type::SaturatingWord(*width)),
        Type::SymbolicFloat { sign, exp, mant } => {
            let sign = remap_index_id(*sign, from_types, to_types, remap);
            let exp = remap_index_id(*exp, from_types, to_types, remap);
            let mant = remap_index_id(*mant, from_types, to_types, remap);
            to_types.symbolic_float(sign, exp, mant)
        }
        Type::SymbolicSigned { width } => {
            let width = remap_index_id(*width, from_types, to_types, remap);
            to_types.symbolic_signed(width)
        }
        Type::SymbolicUnsigned { width } => {
            let width = remap_index_id(*width, from_types, to_types, remap);
            to_types.symbolic_unsigned(width)
        }
        Type::SymbolicBits { width } => {
            let width = remap_index_id(*width, from_types, to_types, remap);
            to_types.symbolic_bits(width)
        }
        Type::SymbolicDecimal { width, scale } => {
            let width = remap_index_id(*width, from_types, to_types, remap);
            let scale = remap_index_id(*scale, from_types, to_types, remap);
            to_types.symbolic_decimal(width, scale)
        }
        Type::PolicyFloat(policy, width) => to_types.intern(Type::PolicyFloat(*policy, *width)),
        Type::RangedFloat {
            policy,
            width,
            lo,
            hi,
            hi_inclusive,
        } => to_types.ranged_float(
            *policy,
            *width,
            f64::from_bits(*lo),
            f64::from_bits(*hi),
            *hi_inclusive,
        ),
        Type::SizedInstant(precision) => to_types.sized_instans(*precision),
        Type::Array(inner) => {
            let remapped = remap_type(*inner, from_types, to_types, remap);
            to_types.array(remapped)
        }
        Type::Map(key, value) => {
            let remapped_key = remap_type(*key, from_types, to_types, remap);
            let remapped_value = remap_type(*value, from_types, to_types, remap);
            to_types.map(remapped_key, remapped_value)
        }
        Type::Ledger(key, value) => {
            let remapped_key = remap_type(*key, from_types, to_types, remap);
            let remapped_value = remap_type(*value, from_types, to_types, remap);
            to_types.ledger(remapped_key, remapped_value)
        }
        Type::Set(inner) => {
            let remapped = remap_type(*inner, from_types, to_types, remap);
            to_types.set(remapped)
        }
        Type::Option(inner) => {
            let remapped = remap_type(*inner, from_types, to_types, remap);
            to_types.intern(Type::Option(remapped))
        }
        Type::Union(variants) => {
            let mut remapped = Vec::with_capacity(variants.len());
            for variant in variants {
                remapped.push(remap_type(*variant, from_types, to_types, remap));
            }
            to_types.intern(Type::Union(remapped))
        }
        Type::Intersection(members) => {
            let mut remapped = Vec::with_capacity(members.len());
            for member in members {
                remapped.push(remap_type(*member, from_types, to_types, remap));
            }
            to_types.intern(Type::Intersection(remapped))
        }
        Type::Alias(_, inner) => remap_type(*inner, from_types, to_types, remap),
        Type::BoundedArray { element, capacity } => {
            let remapped = remap_type(*element, from_types, to_types, remap);
            let remapped_cap = remap_index_id(*capacity, from_types, to_types, remap);
            to_types.bounded_array(remapped, remapped_cap)
        }
        Type::RangedArray { element, min, max } => {
            let remapped = remap_type(*element, from_types, to_types, remap);
            to_types.ranged_array(remapped, *min, *max)
        }
        Type::BoundedQueue { element, capacity } => {
            let remapped = remap_type(*element, from_types, to_types, remap);
            let remapped_cap = remap_index_id(*capacity, from_types, to_types, remap);
            to_types.bounded_queue(remapped, remapped_cap)
        }
        Type::BoundedStack { element, capacity } => {
            let remapped = remap_type(*element, from_types, to_types, remap);
            let remapped_cap = remap_index_id(*capacity, from_types, to_types, remap);
            to_types.bounded_stack(remapped, remapped_cap)
        }
        Type::Heap {
            element,
            capacity,
            direction,
        } => {
            let element = remap_type(*element, from_types, to_types, remap);
            let capacity =
                capacity.map(|capacity| remap_index_id(capacity, from_types, to_types, remap));
            to_types.heap(element, capacity, *direction)
        }
        Type::BoundedString { capacity } => {
            let remapped_cap = remap_index_id(*capacity, from_types, to_types, remap);
            to_types.bounded_textus(remapped_cap)
        }
        Type::BoundedAscii { capacity } => {
            let remapped_cap = remap_index_id(*capacity, from_types, to_types, remap);
            to_types.bounded_ascii(remapped_cap)
        }
        Type::BoundedBytes { capacity } => {
            let remapped_cap = remap_index_id(*capacity, from_types, to_types, remap);
            to_types.bounded_octeti(remapped_cap)
        }
        Type::Pages { count } => {
            let remapped_count = remap_index_id(*count, from_types, to_types, remap);
            to_types.pages(remapped_count)
        }
        Type::Tensor(elem, shape) => {
            let remapped = remap_type(*elem, from_types, to_types, remap);
            let remapped_shape = remap_index_id(*shape, from_types, to_types, remap);
            to_types.tensor_with_shape(remapped, remapped_shape)
        }
        Type::Vector(elem, width) => {
            let remapped = remap_type(*elem, from_types, to_types, remap);
            let remapped_width = remap_index_id(*width, from_types, to_types, remap);
            to_types.vector_with_width(remapped, remapped_width)
        }
        Type::Matrix(elem, shape) => {
            let remapped = remap_type(*elem, from_types, to_types, remap);
            let remapped_shape = remap_index_id(*shape, from_types, to_types, remap);
            to_types.matrix_with_shape(remapped, remapped_shape)
        }
        Type::Sparse(elem, shape) => {
            let remapped = remap_type(*elem, from_types, to_types, remap);
            let remapped_shape = remap_index_id(*shape, from_types, to_types, remap);
            to_types.sparsa_with_shape(remapped, remapped_shape)
        }
        Type::Atomic(elem) => {
            let remapped = remap_type(*elem, from_types, to_types, remap);
            to_types.atomic(remapped)
        }
        Type::Cursor(inner) => {
            let remapped = remap_type(*inner, from_types, to_types, remap);
            to_types.cursor(remapped)
        }
        Type::Queue(inner) => {
            let remapped = remap_type(*inner, from_types, to_types, remap);
            to_types.queue(remapped)
        }
        Type::Stack(inner) => {
            let remapped = remap_type(*inner, from_types, to_types, remap);
            to_types.stack(remapped)
        }
        Type::Promise(inner) => {
            let remapped = remap_type(*inner, from_types, to_types, remap);
            to_types.promissum(remapped)
        }
        Type::PromiseFailable(success, alternate) => {
            let success = remap_type(*success, from_types, to_types, remap);
            let alternate = remap_type(*alternate, from_types, to_types, remap);
            to_types.promissum_failable(success, alternate)
        }
        Type::AsyncCursor(item, alternate) => {
            let item = remap_type(*item, from_types, to_types, remap);
            let alternate = remap_type(*alternate, from_types, to_types, remap);
            to_types.async_cursor(item, alternate)
        }
        Type::Range(inner, _) => {
            let remapped = remap_type(*inner, from_types, to_types, remap);
            to_types.intervallum(remapped)
        }
        Type::Func(sig) => {
            let mut params = Vec::with_capacity(sig.params.len());
            for param in &sig.params {
                params.push(radix_types::ParamType {
                    ty: remap_type(param.ty, from_types, to_types, remap),
                    mode: param.mode,
                    optional: param.optional,
                    sponte: param.sponte,
                });
            }
            let ret = remap_type(sig.ret, from_types, to_types, remap);
            let err = sig
                .err
                .map(|err| remap_type(err, from_types, to_types, remap));
            to_types.function(radix_types::FuncSig {
                type_params: sig.type_params.clone(),
                params,
                ret,
                err,
                is_async: sig.is_async,
                is_generator: sig.is_generator,
                is_capturing: sig.is_capturing,
                is_pure: sig.is_pure,
                is_readonly: sig.is_readonly,
                is_static: sig.is_static,
            })
        }
        Type::Struct(def_id) => to_types.intern(Type::Struct(
            *remap.nominal_defs.get(def_id).unwrap_or(def_id),
        )),
        Type::Enum(def_id) => to_types.intern(Type::Enum(
            *remap.nominal_defs.get(def_id).unwrap_or(def_id),
        )),
        Type::Interface(def_id) => to_types.intern(Type::Interface(
            *remap.nominal_defs.get(def_id).unwrap_or(def_id),
        )),
        Type::Record(fields) => {
            let mut remapped = handroll::FxHashMap::default();
            for (name, ty) in fields {
                remapped.insert(*name, remap_type(*ty, from_types, to_types, remap));
            }
            to_types.intern(Type::Record(remapped))
        }
        Type::Ref(mutability, inner) => {
            let remapped = remap_type(*inner, from_types, to_types, remap);
            to_types.reference(*mutability, remapped)
        }
        Type::Tuple(elements) => {
            let remapped = remap_type_ids(elements, from_types, to_types, remap);
            to_types.tuple(remapped)
        }
        Type::Complex(inner) => {
            let remapped = remap_type(*inner, from_types, to_types, remap);
            to_types.complex(remapped)
        }
        Type::Rational => to_types.intern(Type::Rational),
        Type::Applied(base, args) => {
            let base = remap_type(*base, from_types, to_types, remap);
            let args = remap_applied_args(args, from_types, to_types, remap);
            to_types.intern(Type::Applied(base, args))
        }
        Type::Error => to_types.intern(Type::Error),
        // A parameter stays a parameter: it is renamed into the importer's
        // symbol so a call site can bind it. Only a remap with no importer
        // table to name it in (or a name the importer never interned, which
        // no call can mention) falls back to `ignotum`.
        Type::Param(symbol) => match remap.names.and_then(|names| names.entry_symbol(*symbol)) {
            Some(symbol) => to_types.intern(Type::Param(symbol)),
            None => to_types.primitive(Primitive::Unknown),
        },
        // Inference holes are not part of a signature.
        Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. } => {
            to_types.primitive(Primitive::Unknown)
        }
    }
}

fn remap_space_ref(
    space: &radix_types::SpaceRef,
    from_types: &TypeTable,
    to_types: &mut TypeTable,
    remap: &TypeRemap<'_>,
) -> radix_types::SpaceRef {
    use radix_types::SpaceRef;
    match space {
        SpaceRef::Named(def) => SpaceRef::Named(*remap.nominal_defs.get(def).unwrap_or(def)),
        SpaceRef::Specialize { base, args } => SpaceRef::Specialize {
            base: Box::new(remap_space_ref(base, from_types, to_types, remap)),
            args: remap_applied_args(args, from_types, to_types, remap),
        },
        SpaceRef::Refine { base, span } => SpaceRef::Refine {
            base: Box::new(remap_space_ref(base, from_types, to_types, remap)),
            span: *span,
        },
        SpaceRef::Apply { base, span } => SpaceRef::Apply {
            base: Box::new(remap_space_ref(base, from_types, to_types, remap)),
            span: *span,
        },
        SpaceRef::Binder {
            op,
            domain,
            body,
            span,
        } => SpaceRef::Binder {
            op: *op,
            domain: Box::new(remap_space_ref(domain, from_types, to_types, remap)),
            body: Box::new(remap_space_ref(body, from_types, to_types, remap)),
            span: *span,
        },
        SpaceRef::Mapping { domain, codomain } => SpaceRef::Mapping {
            domain: Box::new(remap_space_ref(domain, from_types, to_types, remap)),
            codomain: Box::new(remap_space_ref(codomain, from_types, to_types, remap)),
        },
        SpaceRef::Relation { left, right } => SpaceRef::Relation {
            left: Box::new(remap_space_ref(left, from_types, to_types, remap)),
            right: Box::new(remap_space_ref(right, from_types, to_types, remap)),
        },
        SpaceRef::Binary { left, op, right } => SpaceRef::Binary {
            left: Box::new(remap_space_ref(left, from_types, to_types, remap)),
            op: *op,
            right: Box::new(remap_space_ref(right, from_types, to_types, remap)),
        },
    }
}

fn remap_type_ids(
    from: &[TypeId],
    from_types: &TypeTable,
    to_types: &mut TypeTable,
    remap: &TypeRemap<'_>,
) -> Vec<TypeId> {
    from.iter()
        .map(|ty| remap_type(*ty, from_types, to_types, remap))
        .collect()
}

fn remap_applied_args(
    from: &[AppliedArg],
    from_types: &TypeTable,
    to_types: &mut TypeTable,
    remap: &TypeRemap<'_>,
) -> Vec<AppliedArg> {
    from.iter()
        .map(|arg| match arg {
            AppliedArg::Type(ty) => AppliedArg::Type(remap_type(*ty, from_types, to_types, remap)),
            AppliedArg::Size(size) => {
                AppliedArg::Size(remap_index_id(*size, from_types, to_types, remap))
            }
            AppliedArg::Policy(policy) => AppliedArg::Policy(*policy),
        })
        .collect()
}

fn remap_index_id(
    from_index: IndexId,
    from_types: &TypeTable,
    to_types: &mut TypeTable,
    remap: &TypeRemap<'_>,
) -> IndexId {
    let remapped = match from_types.get_index(from_index) {
        IndexExpr::Literal(value) => IndexExpr::Literal(*value),
        IndexExpr::Param(symbol) => match remap.names {
            None => IndexExpr::Param(*symbol),
            Some(names) => names
                .entry_symbol(*symbol)
                .map_or(IndexExpr::Unspecified, IndexExpr::Param),
        },
        IndexExpr::Runtime(source) => IndexExpr::Runtime(source.clone()),
        IndexExpr::LengthRange {
            min,
            max,
            inclusive,
        } => IndexExpr::LengthRange {
            min: *min,
            max: *max,
            inclusive: *inclusive,
        },
        IndexExpr::Affine { base, offset } => IndexExpr::Affine {
            base: remap_index_id(*base, from_types, to_types, remap),
            offset: *offset,
        },
        IndexExpr::Add { lhs, rhs } => IndexExpr::Add {
            lhs: remap_index_id(*lhs, from_types, to_types, remap),
            rhs: remap_index_id(*rhs, from_types, to_types, remap),
        },
        IndexExpr::Subtract { lhs, rhs } => IndexExpr::Subtract {
            lhs: remap_index_id(*lhs, from_types, to_types, remap),
            rhs: remap_index_id(*rhs, from_types, to_types, remap),
        },
        IndexExpr::Scale { base, factor } => IndexExpr::Scale {
            base: remap_index_id(*base, from_types, to_types, remap),
            factor: *factor,
        },
        IndexExpr::Divide { numerator, divisor } => IndexExpr::Divide {
            numerator: remap_index_id(*numerator, from_types, to_types, remap),
            divisor: *divisor,
        },
        IndexExpr::Tuple(dims) => {
            let remapped_dims = dims
                .iter()
                .map(|dim| remap_index_id(*dim, from_types, to_types, remap))
                .collect();
            IndexExpr::Tuple(remapped_dims)
        }
        IndexExpr::Infer(var) => IndexExpr::Infer(*var),
        IndexExpr::Unspecified => IndexExpr::Unspecified,
    };
    to_types.intern_index(remapped)
}

#[cfg(test)]
#[path = "import_params_test.rs"]
mod import_params_tests;

#[cfg(test)]
#[path = "selective_provider_test.rs"]
mod selective_provider_test;
