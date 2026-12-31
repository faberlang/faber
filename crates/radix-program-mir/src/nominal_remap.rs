//! Cross-analysis nominal and enum-variant identity remapping for package MIR linking.
//!
//! During package MIR merging, each sibling unit and transitively linked library module brings its
//! own `TypeTable`, `Resolver`, and `DefId` namespace. Types exported from the same home module
//! (`InterfaceLibraryIdentity`) must unify to one entry-table `TypeId`, while distinct modules
//! exporting identically named nominal declarations must remain separate definitions.

use super::{
    BTreeSet, DefId, HashMap, HirItemKind, InterfaceLibraryIdentity, InterfaceNominalKind,
    Interner, Resolver, Symbol, SymbolKind, Type, TypeId, TypeTable,
};
use radix_module::driver::AnalyzedModule;
use radix_module::file_interface::{FileExportKind, FileInterface};
use radix_module::hir::HirModule;
use std::collections::HashSet;

/// Module-qualified key for cross-unit nominal sharing during package MIR linking.
///
/// Including `Option<InterfaceLibraryIdentity>` prevents distinct modules that export same-named
/// structs, enums, interfaces, or spaces from colliding into one merged `DefId`.
pub(super) type SharedNominalKey = (
    Option<InterfaceLibraryIdentity>,
    InterfaceNominalKind,
    String,
);

/// The variant remap tables one source unit contributes to a package link.
#[derive(Default)]
pub(super) struct VariantRemaps {
    /// Source variant definition to destination; unmapped variants are absent.
    pub variants: HashMap<DefId, DefId>,
    /// Source enum definition to destination, for every parent that resolved.
    pub enums: HashMap<DefId, DefId>,
    /// Source variant definition to its parent and `(enum spelling, variant spelling)`.
    pub names: HashMap<DefId, (DefId, String, String)>,
}

/// Collect nominal export names for the source-module identity fallback.
///
/// Struct, enum, interface, and space exports participate; aliases, functions, and constants do not.
/// The sorted, deduplicated names do not themselves prove that an export is declared in this file:
/// callers combine them with the resolver's per-nominal home identity.
pub(super) fn exported_nominal_names(interface: &FileInterface) -> BTreeSet<String> {
    interface
        .exports
        .values()
        .filter_map(|export| match &export.kind {
            FileExportKind::Struct(_)
            | FileExportKind::Enum(_)
            | FileExportKind::Interface(_)
            | FileExportKind::Space(_) => Some(export.name.clone()),
            FileExportKind::Function(_)
            | FileExportKind::TypeAlias(_)
            | FileExportKind::Const(..) => None,
        })
        .collect()
}

/// The struct, enum, interface, and space definitions a module declares itself, read from HIR.
///
/// Imported nominals are absent: they have no item in the importing module's HIR.
pub(super) fn declared_nominal_defs(hir: &HirModule) -> HashSet<DefId> {
    hir.items
        .iter()
        .filter(|item| {
            matches!(
                item.kind,
                HirItemKind::Struct(_)
                    | HirItemKind::Enum(_)
                    | HirItemKind::Interface(_)
                    | HirItemKind::Space(_)
            )
        })
        .map(|item| item.def_id)
        .collect()
}

fn canonical_identities_by_def(resolver: &Resolver) -> HashMap<DefId, InterfaceLibraryIdentity> {
    resolver
        .imported_nominal_identities()
        .map(|(def_id, _, identity, _)| (def_id, identity.clone()))
        .collect()
}

fn resolve_nominal_home_identity(
    resolver: &Resolver,
    canonical_identities: &HashMap<DefId, InterfaceLibraryIdentity>,
    def_id: DefId,
    name_text: &str,
    source_identity: Option<&InterfaceLibraryIdentity>,
    source_exports: &BTreeSet<String>,
) -> Option<InterfaceLibraryIdentity> {
    canonical_identities
        .get(&def_id)
        .cloned()
        .or_else(|| resolver.nominal_module_identity(def_id))
        .or_else(|| {
            source_exports
                .contains(name_text)
                .then(|| source_identity.cloned())
                .flatten()
        })
}

fn entry_candidate_compatible_with_home(
    entry: &AnalyzedModule,
    entry_canonical: &HashMap<DefId, InterfaceLibraryIdentity>,
    entry_declared: &HashSet<DefId>,
    cand_def: DefId,
    home_identity: Option<&InterfaceLibraryIdentity>,
) -> bool {
    let cand_identity = entry_canonical
        .get(&cand_def)
        .cloned()
        .or_else(|| entry.resolver.nominal_module_identity(cand_def))
        .or_else(|| {
            entry_declared
                .contains(&cand_def)
                .then(|| entry.module_identity.clone())
                .flatten()
        });
    match (home_identity, cand_identity.as_ref()) {
        (Some(src), Some(cand)) => src == cand,
        (Some(_), None) => !entry_declared.contains(&cand_def),
        (None, Some(_)) => false,
        (None, None) => true,
    }
}

/// Find a target nominal when nested field/error types lack a directly imported module identity.
///
/// `name` is a lookup symbol from the entry interner or its extended lookup clone; `name_text` is
/// used for the type-table scan. Prefer an unambiguous name-keyed imported nominal, otherwise
/// accept exactly one same-kind type-table entry whose resolver symbol has that text and whose
/// module provenance does not conflict with `home_identity`. `None` means absent, ambiguous, or
/// provenance-incompatible, not a canonical match.
fn fallback_entry_nominal_type(
    entry: &AnalyzedModule,
    entry_canonical: &HashMap<DefId, InterfaceLibraryIdentity>,
    entry_declared: &HashSet<DefId>,
    kind: InterfaceNominalKind,
    name: Symbol,
    name_text: &str,
    home_identity: Option<&InterfaceLibraryIdentity>,
) -> Option<TypeId> {
    if !entry
        .resolver
        .imported_nominal_type_is_ambiguous(kind, name)
        && let Some(ty) = entry.resolver.imported_nominal_type(kind, name)
    {
        let cand_def = match (kind, entry.types.get(ty)) {
            (InterfaceNominalKind::Struct, Type::Struct(def_id))
            | (InterfaceNominalKind::Enum, Type::Enum(def_id))
            | (InterfaceNominalKind::Interface, Type::Interface(def_id))
            | (InterfaceNominalKind::Space, Type::Space(def_id)) => Some(*def_id),
            _ => None,
        };
        if cand_def.is_some_and(|def_id| {
            entry_candidate_compatible_with_home(
                entry,
                entry_canonical,
                entry_declared,
                def_id,
                home_identity,
            )
        }) {
            return Some(ty);
        }
    }
    let expected = match kind {
        InterfaceNominalKind::Struct => SymbolKind::Struct,
        InterfaceNominalKind::Enum => SymbolKind::Enum,
        InterfaceNominalKind::Interface => SymbolKind::Interface,
        InterfaceNominalKind::Space => SymbolKind::Space,
    };
    let mut found = None;
    for index in 0..entry.types.type_count() {
        let ty = TypeId(u32::try_from(index).unwrap_or(u32::MAX));
        let def_id = match (kind, entry.types.get(ty)) {
            (InterfaceNominalKind::Struct, Type::Struct(def_id))
            | (InterfaceNominalKind::Enum, Type::Enum(def_id))
            | (InterfaceNominalKind::Interface, Type::Interface(def_id))
            | (InterfaceNominalKind::Space, Type::Space(def_id)) => *def_id,
            _ => continue,
        };
        let Some(symbol) = entry.resolver.get_symbol(def_id) else {
            continue;
        };
        if symbol.kind != expected {
            continue;
        }
        if entry.interner.resolve(symbol.name) != name_text {
            continue;
        }
        if !entry_candidate_compatible_with_home(
            entry,
            entry_canonical,
            entry_declared,
            def_id,
            home_identity,
        ) {
            continue;
        }
        if found.is_some_and(|existing| existing != ty) {
            return None;
        }
        found = Some(ty);
    }
    found
}

/// Build source nominal `DefId` to entry `TypeId` mappings before source lowering.
///
/// Inputs must describe one source analysis; `source_identity == None` means no module identity is
/// available. Resolver-owned home identities take precedence over the source identity, which is
/// used only for names in `source_exports`. Lookup tries the canonical imported key, the
/// provenance-compatible entry fallback, then `shared_nominals`. Missing source symbols and
/// unmatched unknown-module nominals are omitted, leaving later importing to use its definition
/// remap or unchanged-definition fallback. The entry interner is cloned for lookup, so neither
/// analysis is mutated.
///
/// # Errors
/// Returns a message if all lookups fail for a nominal whose home identity the entry resolver
/// knows. `lower` turns this into a `package_mir_nominal_identity_unknown` diagnostic. A successful
/// map may be partial; it does not prove that every nominal resolved by a canonical key.
///
/// `source_declared` names the nominals the source module declares itself (see
/// [`declared_nominal_defs`]). One of those that the module does not export is private to it: no
/// other module can name it, so it never maps by name to a same-named nominal elsewhere and keeps
/// its own identity. An empty set leaves every nominal eligible for the name fallbacks.
pub(super) fn build_nominal_remap(
    source_types: &TypeTable,
    source_interner: &Interner,
    source_resolver: &Resolver,
    source_identity: Option<&InterfaceLibraryIdentity>,
    source_exports: &BTreeSet<String>,
    source_declared: &HashSet<DefId>,
    entry: &AnalyzedModule,
    shared_nominals: &HashMap<SharedNominalKey, TypeId>,
) -> Result<HashMap<DefId, TypeId>, String> {
    let mut map = HashMap::new();
    let mut target_interner = entry.interner.clone();
    let source_canonical = canonical_identities_by_def(source_resolver);
    let entry_canonical = canonical_identities_by_def(&entry.resolver);
    let entry_declared = declared_nominal_defs(&entry.hir);
    for index in 0..source_types.type_count() {
        let type_index = u32::try_from(index).unwrap_or(u32::MAX);
        let kind = match source_types.get(TypeId(type_index)) {
            Type::Struct(def_id) => Some((*def_id, InterfaceNominalKind::Struct)),
            Type::Enum(def_id) => Some((*def_id, InterfaceNominalKind::Enum)),
            Type::Interface(def_id) => Some((*def_id, InterfaceNominalKind::Interface)),
            Type::Space(def_id) => Some((*def_id, InterfaceNominalKind::Space)),
            _ => None,
        };
        let Some((def_id, kind)) = kind else {
            continue;
        };
        if map.contains_key(&def_id) {
            continue;
        }
        let Some(symbol) = source_resolver.get_symbol(def_id) else {
            continue;
        };
        // Enum variants are interned as `Type::Struct(variant_def)` for type checks,
        // yet carry `SymbolKind::Variant` with no module-qualified nominal identity.
        // Remapping them here collides distinct unions sharing a variant spelling
        // (such as `Ty.I32` and `ScalarTy.I32`) under `(None, Struct, name)`; they
        // must travel through `variant_remap`, which keys by parent enum identity.
        if symbol.kind == SymbolKind::Variant {
            continue;
        }
        let name_text = source_interner.resolve(symbol.name);
        if source_declared.contains(&def_id) && !source_exports.contains(name_text) {
            continue;
        }
        let name = target_interner.intern(name_text);
        let home_identity = resolve_nominal_home_identity(
            source_resolver,
            &source_canonical,
            def_id,
            name_text,
            source_identity,
            source_exports,
        );
        if let Some(entry_ty) = entry
            .resolver
            .imported_nominal_type_by_identity(kind, home_identity.as_ref(), name)
            .or_else(|| {
                fallback_entry_nominal_type(
                    entry,
                    &entry_canonical,
                    &entry_declared,
                    kind,
                    name,
                    name_text,
                    home_identity.as_ref(),
                )
            })
            .or_else(|| {
                shared_nominals
                    .get(&(home_identity.clone(), kind, name_text.to_owned()))
                    .copied()
            })
        {
            map.insert(def_id, entry_ty);
        } else if home_identity
            .as_ref()
            .is_some_and(|identity| entry.resolver.canonical_identity_known(identity))
        {
            return Err(format!(
                "identity-bearing nominal `{name_text}` (kind {kind:?}) from module `{}` is not known to the entry analysis; it must not retain a source-local identity",
                home_identity
                    .as_ref()
                    .map(InterfaceLibraryIdentity::display_key)
                    .unwrap_or_default(),
            ));
        }
    }
    Ok(map)
}

/// Build source-to-entry enum-variant `DefId` mappings through their parent enums.
///
/// Resolve each parent by module identity and export name, then by the provenance-compatible
/// entry/shared fallback; resolve its child in the entry resolver by variant name. A parent that
/// only the shared-nominal fallback knows has no resolver children, so its child resolves through
/// `shared_variants` instead (see [`record_shared_variants`]), keeping one destination per
/// `(home_identity, enum, variant)` across every unit that interns that enum. Source symbols and
/// resolver must agree, and shared type IDs must belong to `entry.types`. Missing symbols or
/// unmatched enums with unknown home identities are omitted. Lookups clone the entry interner and
/// do not mutate either analysis.
///
/// # Errors
/// Returns a message when a known home identity cannot resolve the parent enum or its named child.
/// `lower` reports it as `package_mir_variant_identity_unknown`; success may still be a partial
/// map.
///
/// The second map carries each resolved parent enum's source `DefId` to the entry's. An enum that
/// the source analysis never interned as a type has no `nominal_map` entry, yet its variants'
/// parent metadata still has to land on the entry's enum. The third map carries each source
/// variant's parent and `(enum spelling, variant spelling)` for the shared-variant record.
pub(super) fn build_variant_remap(
    source_interner: &Interner,
    source_resolver: &Resolver,
    source_identity: Option<&InterfaceLibraryIdentity>,
    source_exports: &BTreeSet<String>,
    entry: &AnalyzedModule,
    shared_nominals: &HashMap<SharedNominalKey, TypeId>,
    shared_variants: &HashMap<(SharedNominalKey, String), DefId>,
) -> Result<VariantRemaps, String> {
    let mut remaps = VariantRemaps::default();
    let mut target_interner = entry.interner.clone();
    let source_canonical = canonical_identities_by_def(source_resolver);
    let entry_canonical = canonical_identities_by_def(&entry.resolver);
    let entry_declared = declared_nominal_defs(&entry.hir);
    for (variant_def, enum_def) in source_resolver.variant_parents_all() {
        let Some(variant_symbol) = source_resolver.get_symbol(variant_def) else {
            continue;
        };
        let Some(enum_symbol) = source_resolver.get_symbol(enum_def) else {
            continue;
        };
        let enum_name_text = source_interner.resolve(enum_symbol.name);
        let variant_name_text = source_interner.resolve(variant_symbol.name);
        remaps.names.insert(
            variant_def,
            (
                enum_def,
                enum_name_text.to_owned(),
                variant_name_text.to_owned(),
            ),
        );
        let enum_name = target_interner.intern(enum_name_text);
        let enum_home = resolve_nominal_home_identity(
            source_resolver,
            &source_canonical,
            enum_def,
            enum_name_text,
            source_identity,
            source_exports,
        );
        let identity_known = enum_home
            .as_ref()
            .is_some_and(|identity| entry.resolver.canonical_identity_known(identity));
        // `true` only when the shared-nominal fallback supplied the parent: such a parent
        // has no resolver children, so the child comes from the shared-variant record.
        let (entry_enum_def, shared_parent) = match entry
            .resolver
            .imported_nominal_def_id(InterfaceNominalKind::Enum, enum_home.as_ref(), enum_name)
            .or_else(|| {
                fallback_entry_nominal_type(
                    entry,
                    &entry_canonical,
                    &entry_declared,
                    InterfaceNominalKind::Enum,
                    enum_name,
                    enum_name_text,
                    enum_home.as_ref(),
                )
                .and_then(|ty| match entry.types.get(ty) {
                    Type::Enum(def) => Some(*def),
                    _ => None,
                })
            }) {
            Some(def) => (def, false),
            None => {
                let Some(def) = shared_nominals
                    .get(&(
                        enum_home.clone(),
                        InterfaceNominalKind::Enum,
                        enum_name_text.to_owned(),
                    ))
                    .copied()
                    .and_then(|ty| match entry.types.get(ty) {
                        Type::Enum(def) => Some(*def),
                        _ => None,
                    })
                else {
                    if identity_known {
                        return Err(format!(
                            "identity-bearing enum `{enum_name_text}` (module `{}`) is not known to the entry analysis; variant `{variant_name_text}` must not retain a source-local identity",
                            enum_home
                                .as_ref()
                                .map(InterfaceLibraryIdentity::display_key)
                                .unwrap_or_default(),
                        ));
                    }
                    continue;
                };
                (def, true)
            }
        };
        let variant_name = target_interner.intern(variant_name_text);
        let entry_variant_def = entry
            .resolver
            .variant_child(entry_enum_def, variant_name)
            .or_else(|| {
                shared_parent
                    .then(|| {
                        shared_variants
                            .get(&(
                                (
                                    enum_home.clone(),
                                    InterfaceNominalKind::Enum,
                                    enum_name_text.to_owned(),
                                ),
                                variant_name_text.to_owned(),
                            ))
                            .copied()
                    })
                    .flatten()
            });
        if let Some(entry_variant_def) = entry_variant_def {
            remaps.variants.insert(variant_def, entry_variant_def);
            remaps.enums.insert(enum_def, entry_enum_def);
        } else if identity_known {
            return Err(format!(
                "identity-bearing enum `{enum_name_text}` variant `{variant_name_text}` is not resolvable in the consumer analysis; it must not retain a source-local identity",
            ));
        }
    }
    Ok(remaps)
}

/// Remember destination variant identities by module-qualified `(enum, variant)` key.
///
/// `source_names` and `names` describe the same source, and `variant_remap` is that unit's
/// completed remap: every destination is already final. Only variants whose parent enum is a
/// recordable shared nominal are kept, so a private enum never shares its variants by name.
/// Existing entries win, mirroring [`record_shared_nominals`].
pub(super) fn record_shared_variants(
    source_names: &HashMap<DefId, SharedNominalKey>,
    names: &HashMap<DefId, (DefId, String, String)>,
    variant_remap: &HashMap<DefId, DefId>,
    shared: &mut HashMap<(SharedNominalKey, String), DefId>,
) {
    for (variant_def, (enum_def, _enum_name, variant_name)) in names {
        let Some(parent_key) = source_names.get(enum_def) else {
            continue;
        };
        let Some(dest) = variant_remap.get(variant_def) else {
            continue;
        };
        shared
            .entry((parent_key.clone(), variant_name.clone()))
            .or_insert(*dest);
    }
}

/// Remember imported nominal types by module-qualified key for later source analyses.
///
/// `source_names` and `source_types` describe the same source; rewrite destinations belong to the
/// shared target table. Nominals with a key and a rewrite are recorded; space types with an
/// unchanged imported ID are also recorded. Existing entries win within each key.
pub(super) fn record_shared_nominals(
    source_names: &HashMap<DefId, SharedNominalKey>,
    source_types: &TypeTable,
    type_rewrites: &[(TypeId, TypeId)],
    shared: &mut HashMap<SharedNominalKey, TypeId>,
) {
    for index in 0..source_types.type_count() {
        let source_ty = TypeId(u32::try_from(index).unwrap_or(u32::MAX));
        let def_id = match source_types.get(source_ty) {
            Type::Struct(def_id)
            | Type::Enum(def_id)
            | Type::Interface(def_id)
            | Type::Space(def_id) => *def_id,
            _ => continue,
        };
        let Some(key) = source_names.get(&def_id) else {
            continue;
        };
        let entry_ty = type_rewrites
            .iter()
            .find_map(|(from, to)| (*from == source_ty).then_some(*to))
            .or_else(|| matches!(source_types.get(source_ty), Type::Space(_)).then_some(source_ty));
        if let Some(entry_ty) = entry_ty {
            shared.entry(key.clone()).or_insert(entry_ty);
        }
    }
}

/// Collect source nominal definitions with their module-qualified identity, kind, and name.
///
/// All inputs must belong to one analysis. Struct, enum, interface, and space rows participate;
/// rows without resolver symbols are skipped. The first row for each definition wins, and an
/// empty map means no named nominal rows were found. Neither arena is mutated.
///
/// A nominal the module declares (`source_declared`) and does not export (`source_exports`) is
/// left out: it is private to the module, so it must never unify by name with a shared nominal
/// from another module, nor be recorded as one.
pub(super) fn source_nominal_names(
    source_types: &TypeTable,
    source_interner: &Interner,
    source_resolver: &Resolver,
    source_identity: Option<&InterfaceLibraryIdentity>,
    source_declared: &HashSet<DefId>,
    source_exports: &BTreeSet<String>,
) -> HashMap<DefId, SharedNominalKey> {
    let mut names = HashMap::new();
    let source_canonical = canonical_identities_by_def(source_resolver);
    for index in 0..source_types.type_count() {
        let ty = TypeId(u32::try_from(index).unwrap_or(u32::MAX));
        let (kind, def_id) = match source_types.get(ty) {
            Type::Struct(def_id) => (InterfaceNominalKind::Struct, *def_id),
            Type::Enum(def_id) => (InterfaceNominalKind::Enum, *def_id),
            Type::Interface(def_id) => (InterfaceNominalKind::Interface, *def_id),
            Type::Space(def_id) => (InterfaceNominalKind::Space, *def_id),
            _ => continue,
        };
        let Some(symbol) = source_resolver.get_symbol(def_id) else {
            continue;
        };
        // Exclude enum variants so `record_shared_nominals` never records a variant
        // under an unqualified `(None, Struct, name)` key that collides across unions.
        if symbol.kind == SymbolKind::Variant {
            continue;
        }
        let name = source_interner.resolve(symbol.name);
        if source_declared.contains(&def_id) && !source_exports.contains(name) {
            continue;
        }
        let home_identity = resolve_nominal_home_identity(
            source_resolver,
            &source_canonical,
            def_id,
            name,
            source_identity,
            source_exports,
        );
        names
            .entry(def_id)
            .or_insert_with(|| (home_identity, kind, name.to_owned()));
    }
    names
}
