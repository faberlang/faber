//! Carried producer-side nominal declaration facts and fail-closed remapping.
//!
//! WHY: Imported `genus` / `discretio` types are lowered in the producer unit's
//! arena, while downstream carriers in an importing unit need to know whether
//! every field of an imported nominal supports `PartialEq`. Snapshot-only metadata
//! (`struct_fields`, `enum_variants`, `FileInterfaceSnapshot`) can be partial or
//! omit unmapped fields, so it must never authorize `PartialEq`. Only carried
//! producer HIR declarations whose every field maps faithfully into the
//! importer's `TypeTable` may be recorded here.

use handroll::{FxHashMap, FxHashSet};
use radix_hir::{DefId, HirItemKind, HirModule};
use radix_hir_fhir::artifact::{
    FileExportSnapshot, FileInterfaceSnapshot, InterfaceLibraryIdentityWire, ResolverSnapshot,
};
use radix_hir_fhir::loaded::{LoadedProvider, LoadedProviderEntry};
use radix_lexer::{Interner, Symbol};
use radix_types::{AppliedArg, IndexExpr, IndexId, Type, TypeId, TypeTable};

pub(crate) fn canonical_export_name(iface: &FileInterfaceSnapshot, surface: Symbol) -> Symbol {
    iface
        .canonical_exports
        .iter()
        .find(|(_, visible)| *visible == surface)
        .map_or(surface, |(canonical, _)| *canonical)
}

/// Carried producer-side struct/enum field types remapped into the importer's
/// [`TypeTable`] arena, keyed by importer-local nominal `DefId`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportedNominalDeclaration {
    Struct { fields: Vec<TypeId> },
    Enum { fields: Vec<TypeId> },
}

fn export_def_id(export: &FileExportSnapshot) -> Option<DefId> {
    match export {
        FileExportSnapshot::Struct { def_id, .. }
        | FileExportSnapshot::Enum { def_id, .. }
        | FileExportSnapshot::Type {
            def_id: Some(def_id),
            ..
        } => Some(*def_id),
        FileExportSnapshot::Function(_)
        | FileExportSnapshot::Space { .. }
        | FileExportSnapshot::Type { def_id: None, .. } => None,
    }
}

fn find_interface<'a>(
    resolver: &'a ResolverSnapshot,
    binding: Symbol,
) -> Option<&'a FileInterfaceSnapshot> {
    resolver
        .file_interfaces
        .iter()
        .find(|(ns, _)| *ns == binding)
        .map(|(_, iface)| iface)
}

fn normalized_provider_owner(owner: &str) -> &str {
    if owner == "faber" { "norma" } else { owner }
}

fn interface_provider_key(identity: &InterfaceLibraryIdentityWire) -> Option<(&str, &[String])> {
    let provider = match (&*identity.provider, &identity.package) {
        ("package", Some(package)) => package.as_str(),
        (provider, None) if provider != "package" => normalized_provider_owner(provider),
        _ => return None,
    };
    Some((provider, identity.module_path.as_slice()))
}

fn parse_provider_key(key: &str) -> Option<(&str, Vec<String>)> {
    let (owner, rest) = key.split_once(':')?;
    let module_path: Vec<String> = rest
        .split([':', '/'])
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect();
    if module_path.is_empty() {
        return None;
    }
    Some((normalized_provider_owner(owner), module_path))
}

fn find_interface_by_provider_key<'a>(
    resolver: &'a ResolverSnapshot,
    key: &str,
) -> Option<&'a FileInterfaceSnapshot> {
    let (owner, module_path) = parse_provider_key(key)?;
    resolver.file_interfaces.iter().find_map(|(_, iface)| {
        let identity = iface.identity.as_ref()?;
        let (iface_owner, iface_path) = interface_provider_key(identity)?;
        (iface_owner == owner && iface_path == module_path.as_slice()).then_some(iface)
    })
}

/// Fail-closed remap of a carried producer field type into `to_types`.
///
/// Returns `None` if the type (or any nested type/index component) contains an
/// unmapped nominal definition, a `Type::Param` / `IndexExpr::Param`, an
/// inference hole, an error sentinel, or a record key missing from `to_interner`.
pub(crate) fn try_remap_carried_field_type(
    from_ty: TypeId,
    from_types: &TypeTable,
    to_types: &mut TypeTable,
    nominal_defs: &FxHashMap<DefId, DefId>,
    from_interner: &Interner,
    to_interner: &Interner,
) -> Option<TypeId> {
    let child = |ty: TypeId, to_types: &mut TypeTable| {
        try_remap_carried_field_type(
            ty,
            from_types,
            to_types,
            nominal_defs,
            from_interner,
            to_interner,
        )
    };
    let remapped = match from_types.get(from_ty) {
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
            let lo = try_remap_index_id(*lo, from_types, to_types)?;
            let hi = try_remap_index_id(*hi, from_types, to_types)?;
            to_types.witness_ranged_int(*policy, *width, lo, hi)
        }
        Type::Bits(width) => to_types.bits(*width),
        Type::SaturatingWord(width) => to_types.intern(Type::SaturatingWord(*width)),
        Type::SymbolicFloat { sign, exp, mant } => {
            let sign = try_remap_index_id(*sign, from_types, to_types)?;
            let exp = try_remap_index_id(*exp, from_types, to_types)?;
            let mant = try_remap_index_id(*mant, from_types, to_types)?;
            to_types.symbolic_float(sign, exp, mant)
        }
        Type::SymbolicSigned { width } => {
            let width = try_remap_index_id(*width, from_types, to_types)?;
            to_types.symbolic_signed(width)
        }
        Type::SymbolicUnsigned { width } => {
            let width = try_remap_index_id(*width, from_types, to_types)?;
            to_types.symbolic_unsigned(width)
        }
        Type::SymbolicBits { width } => {
            let width = try_remap_index_id(*width, from_types, to_types)?;
            to_types.symbolic_bits(width)
        }
        Type::SymbolicDecimal { width, scale } => {
            let width = try_remap_index_id(*width, from_types, to_types)?;
            let scale = try_remap_index_id(*scale, from_types, to_types)?;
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
            let inner = child(*inner, to_types)?;
            to_types.array(inner)
        }
        Type::Map(key, value) => {
            let key = child(*key, to_types)?;
            let value = child(*value, to_types)?;
            to_types.map(key, value)
        }
        Type::Ledger(key, value) => {
            let key = child(*key, to_types)?;
            let value = child(*value, to_types)?;
            to_types.ledger(key, value)
        }
        Type::Set(inner) => {
            let inner = child(*inner, to_types)?;
            to_types.set(inner)
        }
        Type::Option(inner) => {
            let inner = child(*inner, to_types)?;
            to_types.intern(Type::Option(inner))
        }
        Type::Union(variants) => {
            let mut remapped = Vec::with_capacity(variants.len());
            for variant in variants {
                remapped.push(child(*variant, to_types)?);
            }
            to_types.intern(Type::Union(remapped))
        }
        Type::Intersection(members) => {
            let mut remapped = Vec::with_capacity(members.len());
            for member in members {
                remapped.push(child(*member, to_types)?);
            }
            to_types.intern(Type::Intersection(remapped))
        }
        Type::Alias(_, inner) => child(*inner, to_types)?,
        Type::BoundedArray { element, capacity } => {
            let element = child(*element, to_types)?;
            let capacity = try_remap_index_id(*capacity, from_types, to_types)?;
            to_types.bounded_array(element, capacity)
        }
        Type::RangedArray { element, min, max } => {
            let element = child(*element, to_types)?;
            to_types.ranged_array(element, *min, *max)
        }
        Type::BoundedQueue { element, capacity } => {
            let element = child(*element, to_types)?;
            let capacity = try_remap_index_id(*capacity, from_types, to_types)?;
            to_types.bounded_queue(element, capacity)
        }
        Type::BoundedStack { element, capacity } => {
            let element = child(*element, to_types)?;
            let capacity = try_remap_index_id(*capacity, from_types, to_types)?;
            to_types.bounded_stack(element, capacity)
        }
        Type::Heap {
            element,
            capacity,
            direction,
        } => {
            let element = child(*element, to_types)?;
            let capacity = match capacity {
                Some(capacity) => Some(try_remap_index_id(*capacity, from_types, to_types)?),
                None => None,
            };
            to_types.heap(element, capacity, *direction)
        }
        Type::BoundedString { capacity } => {
            let capacity = try_remap_index_id(*capacity, from_types, to_types)?;
            to_types.bounded_textus(capacity)
        }
        Type::BoundedAscii { capacity } => {
            let capacity = try_remap_index_id(*capacity, from_types, to_types)?;
            to_types.bounded_ascii(capacity)
        }
        Type::BoundedBytes { capacity } => {
            let capacity = try_remap_index_id(*capacity, from_types, to_types)?;
            to_types.bounded_octeti(capacity)
        }
        Type::Pages { count } => {
            let count = try_remap_index_id(*count, from_types, to_types)?;
            to_types.pages(count)
        }
        Type::Tensor(elem, shape) => {
            let elem = child(*elem, to_types)?;
            let shape = try_remap_index_id(*shape, from_types, to_types)?;
            to_types.tensor_with_shape(elem, shape)
        }
        Type::Vector(elem, width) => {
            let elem = child(*elem, to_types)?;
            let width = try_remap_index_id(*width, from_types, to_types)?;
            to_types.vector_with_width(elem, width)
        }
        Type::Matrix(elem, shape) => {
            let elem = child(*elem, to_types)?;
            let shape = try_remap_index_id(*shape, from_types, to_types)?;
            to_types.matrix_with_shape(elem, shape)
        }
        Type::Sparse(elem, shape) => {
            let elem = child(*elem, to_types)?;
            let shape = try_remap_index_id(*shape, from_types, to_types)?;
            to_types.sparsa_with_shape(elem, shape)
        }
        Type::Atomic(elem) => {
            let elem = child(*elem, to_types)?;
            to_types.atomic(elem)
        }
        Type::Cursor(inner) => {
            let inner = child(*inner, to_types)?;
            to_types.cursor(inner)
        }
        Type::Queue(inner) => {
            let inner = child(*inner, to_types)?;
            to_types.queue(inner)
        }
        Type::Stack(inner) => {
            let inner = child(*inner, to_types)?;
            to_types.stack(inner)
        }
        Type::Promise(inner) => {
            let inner = child(*inner, to_types)?;
            to_types.promissum(inner)
        }
        Type::PromiseFailable(success, alternate) => {
            let success = child(*success, to_types)?;
            let alternate = child(*alternate, to_types)?;
            to_types.promissum_failable(success, alternate)
        }
        Type::AsyncCursor(item, alternate) => {
            let item = child(*item, to_types)?;
            let alternate = child(*alternate, to_types)?;
            to_types.async_cursor(item, alternate)
        }
        Type::Range(inner, _) => {
            let inner = child(*inner, to_types)?;
            to_types.intervallum(inner)
        }
        Type::Func(sig) => {
            if !sig.type_params.is_empty() {
                return None;
            }
            let mut params = Vec::with_capacity(sig.params.len());
            for param in &sig.params {
                params.push(radix_types::ParamType {
                    ty: child(param.ty, to_types)?,
                    mode: param.mode,
                    optional: param.optional,
                    sponte: param.sponte,
                });
            }
            let ret = child(sig.ret, to_types)?;
            let err = match sig.err {
                Some(err) => Some(child(err, to_types)?),
                None => None,
            };
            to_types.function(radix_types::FuncSig {
                type_params: Vec::new(),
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
        Type::Struct(def_id) => to_types.intern(Type::Struct(*nominal_defs.get(def_id)?)),
        Type::Enum(def_id) => to_types.intern(Type::Enum(*nominal_defs.get(def_id)?)),
        Type::Interface(def_id) => to_types.intern(Type::Interface(*nominal_defs.get(def_id)?)),
        Type::Record(fields) => {
            let mut remapped = FxHashMap::default();
            for (name, ty) in fields {
                let mapped_name = to_interner.lookup(from_interner.resolve(*name))?;
                let mapped_ty = child(*ty, to_types)?;
                remapped.insert(mapped_name, mapped_ty);
            }
            to_types.intern(Type::Record(remapped))
        }
        Type::Ref(mutability, inner) => {
            let inner = child(*inner, to_types)?;
            to_types.reference(*mutability, inner)
        }
        Type::Tuple(elements) => {
            let mut remapped = Vec::with_capacity(elements.len());
            for elem in elements {
                remapped.push(child(*elem, to_types)?);
            }
            to_types.tuple(remapped)
        }
        Type::Complex(inner) => {
            let inner = child(*inner, to_types)?;
            to_types.complex(inner)
        }
        Type::Rational => to_types.intern(Type::Rational),
        Type::Applied(base, args) => {
            let base = child(*base, to_types)?;
            let mut remapped_args = Vec::with_capacity(args.len());
            for arg in args {
                let mapped = match arg {
                    AppliedArg::Type(ty) => AppliedArg::Type(child(*ty, to_types)?),
                    AppliedArg::Size(size) => {
                        AppliedArg::Size(try_remap_index_id(*size, from_types, to_types)?)
                    }
                    AppliedArg::Policy(policy) => AppliedArg::Policy(*policy),
                };
                remapped_args.push(mapped);
            }
            to_types.intern(Type::Applied(base, remapped_args))
        }
        // Fail closed on unmappable generic parameters, inference holes, and error sentinels.
        Type::Space(_)
        | Type::Point(_)
        | Type::Field { .. }
        | Type::Param(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Error => return None,
    };
    Some(remapped)
}

fn try_remap_index_id(
    from_index: IndexId,
    from_types: &TypeTable,
    to_types: &mut TypeTable,
) -> Option<IndexId> {
    let remapped = match from_types.get_index(from_index) {
        IndexExpr::Literal(value) => IndexExpr::Literal(*value),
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
            base: try_remap_index_id(*base, from_types, to_types)?,
            offset: *offset,
        },
        IndexExpr::Add { lhs, rhs } => IndexExpr::Add {
            lhs: try_remap_index_id(*lhs, from_types, to_types)?,
            rhs: try_remap_index_id(*rhs, from_types, to_types)?,
        },
        IndexExpr::Subtract { lhs, rhs } => IndexExpr::Subtract {
            lhs: try_remap_index_id(*lhs, from_types, to_types)?,
            rhs: try_remap_index_id(*rhs, from_types, to_types)?,
        },
        IndexExpr::Scale { base, factor } => IndexExpr::Scale {
            base: try_remap_index_id(*base, from_types, to_types)?,
            factor: *factor,
        },
        IndexExpr::Divide { numerator, divisor } => IndexExpr::Divide {
            numerator: try_remap_index_id(*numerator, from_types, to_types)?,
            divisor: *divisor,
        },
        IndexExpr::Tuple(dims) => {
            let mut remapped_dims = Vec::with_capacity(dims.len());
            for dim in dims {
                remapped_dims.push(try_remap_index_id(*dim, from_types, to_types)?);
            }
            IndexExpr::Tuple(remapped_dims)
        }
        IndexExpr::Param(_) | IndexExpr::Infer(_) | IndexExpr::Unspecified => return None,
    };
    Some(to_types.intern_index(remapped))
}

/// Record carried producer-side struct/enum declarations whose every field maps
/// faithfully into `importer_types` via `nominal_defs`.
pub(crate) fn collect_carried_nominal_declarations(
    producer_hir: &HirModule,
    producer_interner: &Interner,
    producer_types: &TypeTable,
    nominal_defs: &FxHashMap<DefId, DefId>,
    importer_types: &mut TypeTable,
    importer_interner: &Interner,
    out: &mut FxHashMap<DefId, ImportedNominalDeclaration>,
) {
    for item in &producer_hir.items {
        let Some(&importer_def) = nominal_defs.get(&item.def_id) else {
            continue;
        };
        match &item.kind {
            HirItemKind::Struct(strukt) => {
                let Some(fields) = strukt
                    .fields
                    .iter()
                    .filter(|field| !field.is_static())
                    .map(|field| {
                        try_remap_carried_field_type(
                            field.ty,
                            producer_types,
                            importer_types,
                            nominal_defs,
                            producer_interner,
                            importer_interner,
                        )
                    })
                    .collect::<Option<Vec<_>>>()
                else {
                    continue;
                };
                out.insert(importer_def, ImportedNominalDeclaration::Struct { fields });
            }
            HirItemKind::Enum(enum_item) => {
                let Some(fields) = enum_item
                    .commune_fields
                    .iter()
                    .map(|field| field.ty)
                    .chain(
                        enum_item
                            .variants
                            .iter()
                            .flat_map(|variant| variant.fields.iter().map(|field| field.ty)),
                    )
                    .map(|ty| {
                        try_remap_carried_field_type(
                            ty,
                            producer_types,
                            importer_types,
                            nominal_defs,
                            producer_interner,
                            importer_interner,
                        )
                    })
                    .collect::<Option<Vec<_>>>()
                else {
                    continue;
                };
                out.insert(importer_def, ImportedNominalDeclaration::Enum { fields });
            }
            _ => {}
        }
    }
}

pub(crate) fn map_interface_exports_by_name(
    producer_iface: &FileInterfaceSnapshot,
    producer_interner: &Interner,
    consumer_iface: &FileInterfaceSnapshot,
    consumer_interner: &Interner,
    nominal_defs: &mut FxHashMap<DefId, DefId>,
) {
    let mut consumer_defs = FxHashMap::default();
    for (member, export) in &consumer_iface.exports {
        let Some(c_def) = export_def_id(export) else {
            continue;
        };
        let canonical = canonical_export_name(consumer_iface, *member);
        consumer_defs.insert(consumer_interner.resolve(canonical), c_def);
    }
    for (member, export) in &producer_iface.exports {
        let Some(p_def) = export_def_id(export) else {
            continue;
        };
        let canonical = canonical_export_name(producer_iface, *member);
        let name = producer_interner.resolve(canonical);
        if let Some(&c_def) = consumer_defs.get(name) {
            nominal_defs.entry(p_def).or_insert(c_def);
        }
    }
}

/// Build `producer_def -> consumer_def` across a producer's own declared
/// nominals and any transitive provider interfaces matched by library identity.
pub(crate) fn build_provider_nominal_def_map(
    consumer_interner: &Interner,
    consumer_resolver: &ResolverSnapshot,
    consumer_iface: &FileInterfaceSnapshot,
    producer_hir: &HirModule,
    producer_interner: &Interner,
    producer_resolver: &ResolverSnapshot,
) -> FxHashMap<DefId, DefId> {
    let mut producer_defs_by_name = FxHashMap::default();
    for item in &producer_hir.items {
        let name = match &item.kind {
            HirItemKind::Struct(strukt) => producer_interner.resolve(strukt.name),
            HirItemKind::Enum(enum_item) => producer_interner.resolve(enum_item.name),
            HirItemKind::Interface(interface) => producer_interner.resolve(interface.name),
            _ => continue,
        };
        producer_defs_by_name.insert(name, item.def_id);
    }

    let mut nominal_defs = FxHashMap::default();
    for (member, export) in &consumer_iface.exports {
        let Some(c_def) = export_def_id(export) else {
            continue;
        };
        let canonical = canonical_export_name(consumer_iface, *member);
        let name = consumer_interner.resolve(canonical);
        if let Some(&p_def) = producer_defs_by_name.get(name) {
            nominal_defs.insert(p_def, c_def);
        }
    }

    // Also translate nominals the producer imported from upstream providers
    // (e.g. `norma:lir/types.LaneTy` referenced inside `norma:isa/ir.ScalarTy`)
    // via matching library identities in the consumer's `file_interfaces`.
    for (_, p_iface) in &producer_resolver.file_interfaces {
        let Some(p_identity) = p_iface.identity.as_ref() else {
            continue;
        };
        let Some((_, c_iface)) = consumer_resolver
            .file_interfaces
            .iter()
            .find(|(_, iface)| iface.identity.as_ref() == Some(p_identity))
        else {
            continue;
        };
        map_interface_exports_by_name(
            p_iface,
            producer_interner,
            c_iface,
            consumer_interner,
            &mut nominal_defs,
        );
    }

    nominal_defs
}

/// Collect both carried producer declaration types (`PartialEq` proofs) and
/// carried struct field defaults across a `LoadedProvider` and its nested providers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_carried_provider_nominals_and_defaults_recursive(
    consumer_interner: &Interner,
    consumer_resolver: &ResolverSnapshot,
    consumer_binding: Symbol,
    provider: &LoadedProvider,
    provider_segments: Option<&[String]>,
    nested_mount_segments: &dyn Fn(&str, &HirModule, &Interner) -> Option<Vec<String>>,
    importer_types: &mut TypeTable,
    out: &mut FxHashMap<DefId, ImportedNominalDeclaration>,
    defaults_out: &mut FxHashMap<DefId, Vec<crate::carried_defaults::CarriedStructFieldDefault>>,
    type_paths: &mut FxHashMap<DefId, String>,
    enum_variants: &mut FxHashMap<DefId, crate::import_params::ImportedEnumVariantInfo>,
) {
    let mut visited = FxHashSet::default();
    let Some(c_iface) = find_interface(consumer_resolver, consumer_binding) else {
        return;
    };
    collect_provider_with_interface(
        consumer_interner,
        consumer_resolver,
        c_iface,
        provider,
        provider_segments,
        nested_mount_segments,
        importer_types,
        out,
        defaults_out,
        type_paths,
        enum_variants,
        &mut visited,
    );
}

#[allow(clippy::too_many_arguments)]
fn collect_provider_with_interface(
    consumer_interner: &Interner,
    consumer_resolver: &ResolverSnapshot,
    consumer_iface: &FileInterfaceSnapshot,
    provider: &LoadedProvider,
    provider_segments: Option<&[String]>,
    nested_mount_segments: &dyn Fn(&str, &HirModule, &Interner) -> Option<Vec<String>>,
    importer_types: &mut TypeTable,
    out: &mut FxHashMap<DefId, ImportedNominalDeclaration>,
    defaults_out: &mut FxHashMap<DefId, Vec<crate::carried_defaults::CarriedStructFieldDefault>>,
    type_paths: &mut FxHashMap<DefId, String>,
    enum_variants: &mut FxHashMap<DefId, crate::import_params::ImportedEnumVariantInfo>,
    visited: &mut FxHashSet<*const LoadedProvider>,
) {
    if !visited.insert(std::ptr::from_ref(provider)) {
        return;
    }
    if let Some(segments) = provider_segments
        && !segments.is_empty()
    {
        let prefix = format!("crate::{}", segments.join("::"));
        for (member, export) in &consumer_iface.exports {
            let canonical = canonical_export_name(consumer_iface, *member);
            let name = consumer_interner.resolve(canonical);
            let rust_name = crate::ident::rust_ident(name);
            match export {
                FileExportSnapshot::Struct { def_id, .. }
                | FileExportSnapshot::Type {
                    def_id: Some(def_id),
                    ..
                } => {
                    type_paths
                        .entry(*def_id)
                        .or_insert_with(|| format!("{prefix}::{rust_name}"));
                }
                FileExportSnapshot::Enum {
                    def_id,
                    variants,
                    shared_fields,
                    ..
                } => {
                    let enum_path = format!("{prefix}::{rust_name}");
                    type_paths
                        .entry(*def_id)
                        .or_insert_with(|| enum_path.clone());
                    let commune_fields: Vec<_> = shared_fields.iter().map(|f| f.name).collect();
                    for variant in variants {
                        let v_name =
                            crate::ident::rust_ident(consumer_interner.resolve(variant.name));
                        type_paths
                            .entry(variant.def_id)
                            .or_insert_with(|| format!("{enum_path}::{v_name}"));
                        enum_variants.entry(variant.def_id).or_insert_with(|| {
                            crate::import_params::ImportedEnumVariantInfo {
                                enum_def: *def_id,
                                fields: variant.fields.iter().map(|f| f.name).collect(),
                                field_types: variant.fields.iter().map(|f| f.ty).collect(),
                                commune_fields: commune_fields.clone(),
                            }
                        });
                    }
                }
                FileExportSnapshot::Function(_)
                | FileExportSnapshot::Space { .. }
                | FileExportSnapshot::Type { def_id: None, .. } => {}
            }
        }
    }
    let nominal_defs = build_provider_nominal_def_map(
        consumer_interner,
        consumer_resolver,
        consumer_iface,
        &provider.artifact.hir,
        &provider.interner,
        &provider.artifact.resolver,
    );
    collect_carried_nominal_declarations(
        &provider.artifact.hir,
        &provider.interner,
        &provider.types,
        &nominal_defs,
        importer_types,
        consumer_interner,
        out,
    );
    let (variant_defs, mapped_enum_variants) =
        crate::carried_defaults::collect_carried_variant_maps(
            &provider.artifact.hir,
            &provider.interner,
            &nominal_defs,
            consumer_resolver,
            consumer_interner,
        );
    let external = crate::carried_defaults::collect_provider_external_structs(
        &provider.artifact.hir,
        &provider.interner,
        &provider.types,
        &provider.artifact.resolver,
        &provider.nested,
        provider_segments,
        nested_mount_segments,
    );
    crate::carried_defaults::collect_carried_struct_field_defaults(
        &provider.artifact.hir,
        &provider.interner,
        &provider.types,
        &nominal_defs,
        &variant_defs,
        &mapped_enum_variants,
        &external,
        importer_types,
        consumer_interner,
        defaults_out,
    );
    for (nested_key, entry) in &provider.nested {
        let LoadedProviderEntry::Unit(nested) = entry else {
            continue;
        };
        let Some(nested_iface) = find_interface_by_provider_key(consumer_resolver, nested_key)
        else {
            continue;
        };
        let nested_segments =
            nested_mount_segments(nested_key, &provider.artifact.hir, &provider.interner);
        collect_provider_with_interface(
            consumer_interner,
            consumer_resolver,
            nested_iface,
            nested,
            nested_segments.as_deref(),
            nested_mount_segments,
            importer_types,
            out,
            defaults_out,
            type_paths,
            enum_variants,
            visited,
        );
    }
}

#[cfg(test)]
#[path = "carried_nominals_test.rs"]
mod tests;
