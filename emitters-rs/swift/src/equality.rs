//! Structural equality for `genus` values and `Hashable` synthesis for
//! `discretio` values.
//!
//! A Swift `class` compares by identity unless it conforms to `Equatable`, and
//! `==` on a `list`, `tabula`, option or tuple of classes needs the element
//! conformance. A genus whose instance fields all have Swift `Equatable`
//! carriers therefore gets an `Equatable` extension comparing every field in
//! declaration order. A genus holding a field with no `Equatable` carrier (a
//! callable, a tensor, a protocol payload, a dynamic value) stays without one:
//! comparing such values is not an operation this backend could emit anyway.
//!
//! A Swift `enum` with associated values does not automatically synthesize
//! `Equatable` or `Hashable` unless it declares conformance, so a `discretio`
//! whose payload fields are all `Hashable` gets an `extension E: Hashable {}`
//! (or conditional `where` conformance when generic).

use crate::SwiftCodegen;
use handroll::FxHashSet;
use radix_codegen_shared::CodeWriter;
use radix_hir::{DefId, HirEnum, HirStruct, HirTypeParam};
use radix_types::{AppliedArg, Primitive, SemanticMutability, Type, TypeId};

/// Largest tuple arity for which Swift defines `==`.
const MAX_EQUATABLE_TUPLE: usize = 6;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Conformance {
    Equatable,
    Hashable,
}

/// Whether the Swift carrier of `ty` conforms to `conformance`. `visiting`
/// holds active declarations and already-checked genera for this query. A
/// self-referential type is assumed conformant while its fields are checked.
fn carrier_conforms(
    codegen: &SwiftCodegen<'_>,
    ty: TypeId,
    visiting: &mut FxHashSet<DefId>,
    conformance: Conformance,
    allow_type_params: bool,
) -> bool {
    match codegen.ty(ty) {
        Type::Primitive(prim) => matches!(
            prim,
            Primitive::Int
                | Primitive::Float
                | Primitive::Bool
                | Primitive::String
                | Primitive::Ascii
                | Primitive::Bytes
                | Primitive::Instant
        ),
        Type::Bits(_)
        | Type::SizedNumeric(..)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::PolicyFloat(..)
        | Type::BoundedAscii { .. }
        | Type::BoundedString { .. }
        | Type::SizedInstant(_) => true,
        Type::Param(_) => allow_type_params,
        Type::Alias(_, inner) => {
            carrier_conforms(codegen, *inner, visiting, conformance, allow_type_params)
        }
        Type::Ref(marker, inner) => {
            // A standalone `mut` reference is a `FaberRef` box, which has no
            // conformance.
            *marker != SemanticMutability::Mutable
                && carrier_conforms(codegen, *inner, visiting, conformance, allow_type_params)
        }
        Type::Struct(def_id) => {
            conformance == Conformance::Equatable
                && genus_conforms(codegen, *def_id, visiting, conformance)
        }
        Type::Enum(def_id) => enum_conforms(codegen, *def_id, visiting, conformance, false),
        Type::Applied(base, args) => {
            let base_ok = match codegen.ty(*base) {
                Type::Enum(def_id) => enum_conforms(codegen, *def_id, visiting, conformance, true),
                _ => false,
            };
            base_ok
                && args.iter().all(|arg| match arg {
                    AppliedArg::Type(arg_ty) => {
                        carrier_conforms(codegen, *arg_ty, visiting, conformance, allow_type_params)
                    }
                    AppliedArg::Policy(_) => true,
                    AppliedArg::Size(_) => false,
                })
        }
        Type::Array(elem)
        | Type::Queue(elem)
        | Type::Stack(elem)
        | Type::BoundedArray { element: elem, .. }
        | Type::BoundedQueue { element: elem, .. }
        | Type::BoundedStack { element: elem, .. }
        | Type::Vector(elem, _)
        | Type::Sparse(elem, _)
        | Type::Option(elem) => {
            carrier_conforms(codegen, *elem, visiting, conformance, allow_type_params)
        }
        Type::Matrix(elem, _) => {
            conformance == Conformance::Equatable
                && carrier_conforms(codegen, *elem, visiting, conformance, allow_type_params)
        }
        Type::Map(_, value) => {
            carrier_conforms(codegen, *value, visiting, conformance, allow_type_params)
        }
        Type::Set(_) => true,
        Type::Range(bound, _) => {
            conformance == Conformance::Equatable
                && carrier_conforms(codegen, *bound, visiting, conformance, allow_type_params)
        }
        Type::Tuple(elems) => {
            conformance == Conformance::Equatable
                && elems.len() <= MAX_EQUATABLE_TUPLE
                && elems.iter().all(|elem| {
                    carrier_conforms(codegen, *elem, visiting, conformance, allow_type_params)
                })
        }
        Type::Union(members) => {
            let mut real = members
                .iter()
                .filter(|member| !matches!(codegen.ty(**member), Type::Primitive(Primitive::None)));
            members.len() == 2
                && real.clone().count() == 1
                && real.next().is_some_and(|member| {
                    carrier_conforms(codegen, *member, visiting, conformance, allow_type_params)
                })
        }
        _ => false,
    }
}

fn enum_fields_hashable(
    codegen: &SwiftCodegen<'_>,
    def_id: DefId,
    item: &HirEnum,
    visiting: &mut FxHashSet<DefId>,
    allow_type_params: bool,
) -> bool {
    if visiting.contains(&def_id) {
        return true;
    }
    if !allow_type_params
        && HirTypeParam::typus_params(&item.type_params)
            .next()
            .is_some()
    {
        return false;
    }
    visiting.insert(def_id);
    let hashable = item
        .commune_fields
        .iter()
        .chain(
            item.variants
                .iter()
                .flat_map(|variant| variant.fields.iter()),
        )
        .all(|field| {
            carrier_conforms(
                codegen,
                field.ty,
                visiting,
                Conformance::Hashable,
                allow_type_params,
            )
        });
    visiting.remove(&def_id);
    hashable
}

fn enum_conforms(
    codegen: &SwiftCodegen<'_>,
    def_id: DefId,
    visiting: &mut FxHashSet<DefId>,
    _conformance: Conformance,
    allow_type_params: bool,
) -> bool {
    codegen.enum_item(def_id).is_some_and(|item| {
        let payload_free = item.commune_fields.is_empty()
            && item
                .variants
                .iter()
                .all(|variant| variant.fields.is_empty());
        payload_free || enum_fields_hashable(codegen, def_id, item, visiting, allow_type_params)
    })
}

fn genus_conforms(
    codegen: &SwiftCodegen<'_>,
    def_id: DefId,
    visiting: &mut FxHashSet<DefId>,
    conformance: Conformance,
) -> bool {
    // Every genus field must conform; a failed child ends the whole query.
    // Keep successful genera in the set so shared fields don't revisit a DAG.
    if !visiting.insert(def_id) {
        return true;
    }
    if codegen.generic_genus(def_id) {
        return false;
    }
    let Some(fields) = codegen.struct_instance_fields(def_id) else {
        return false;
    };
    fields
        .iter()
        .all(|(_, ty, _)| carrier_conforms(codegen, *ty, visiting, conformance, false))
}

/// Whether a genus gets a synthesized `Equatable` conformance.
pub(crate) fn genus_is_equatable(codegen: &SwiftCodegen<'_>, def_id: DefId) -> bool {
    genus_conforms(
        codegen,
        def_id,
        &mut FxHashSet::default(),
        Conformance::Equatable,
    )
}

/// The `==` member of a genus whose fields all compare, spelled in the scope
/// that declares the conformance.
pub(crate) fn genus_equality_member(
    codegen: &SwiftCodegen<'_>,
    strukt: &HirStruct,
    self_name: &str,
) -> String {
    let access = if codegen.is_library_mode() {
        "public "
    } else {
        ""
    };
    let comparisons: Vec<String> = strukt
        .fields
        .iter()
        .filter(|field| !field.is_static())
        .map(|field| {
            let field = codegen.resolve_ident(field.name);
            format!("lhs.{field} == rhs.{field}")
        })
        .collect();
    let body = if comparisons.is_empty() {
        "true".to_owned()
    } else {
        comparisons.join(" && ")
    };
    format!(
        "{access}static func == (lhs: {self_name}, rhs: {self_name}) -> Bool {{ return {body} }}"
    )
}

/// Emit the `Equatable` extension of a genus after its class, when its fields
/// all compare.
pub(crate) fn write_genus_equality(
    codegen: &SwiftCodegen<'_>,
    def_id: DefId,
    strukt: &HirStruct,
    writer: &mut CodeWriter,
) {
    if !genus_is_equatable(codegen, def_id) {
        return;
    }
    let name = codegen.resolve_ident(strukt.name);
    let file_scope = codegen.file_scope_type_name(&name);
    let member = genus_equality_member(codegen, strukt, &file_scope);
    let mut extension = CodeWriter::new();
    extension.newline();
    extension.writeln(&format!("extension {file_scope}: Equatable {{"));
    extension.writeln(&format!("    {member}"));
    extension.writeln("}");
    codegen.emit_extension(writer, &extension.finish());
}

/// Emit a synthesized `Hashable` extension for a `discretio` with associated
/// values when all of its variant fields are `Hashable`. Payload-free enums
/// already conform to `Hashable` in Swift and need no extension.
pub(crate) fn write_discretio_hashable(
    codegen: &SwiftCodegen<'_>,
    def_id: DefId,
    enum_item: &HirEnum,
    writer: &mut CodeWriter,
) {
    let payload_free = enum_item.commune_fields.is_empty()
        && enum_item
            .variants
            .iter()
            .all(|variant| variant.fields.is_empty());
    if payload_free {
        return;
    }
    let param_names: Vec<String> = HirTypeParam::typus_params(&enum_item.type_params)
        .map(|param| codegen.resolve_ident(param.name).into_owned())
        .collect();
    let allow_type_params = !param_names.is_empty();
    if !enum_fields_hashable(
        codegen,
        def_id,
        enum_item,
        &mut FxHashSet::default(),
        allow_type_params,
    ) {
        return;
    }
    let name = codegen.resolve_ident(enum_item.name);
    let file_scope = codegen.file_scope_type_name(&name);
    let mut extension = CodeWriter::new();
    extension.newline();
    if param_names.is_empty() {
        extension.writeln(&format!("extension {file_scope}: Hashable {{}}"));
    } else {
        let eq_where: Vec<String> = param_names
            .iter()
            .map(|param| format!("{param}: Equatable"))
            .collect();
        let hash_where: Vec<String> = param_names
            .iter()
            .map(|param| format!("{param}: Hashable"))
            .collect();
        extension.writeln(&format!(
            "extension {file_scope}: Equatable where {} {{}}",
            eq_where.join(", ")
        ));
        extension.writeln(&format!(
            "extension {file_scope}: Hashable where {} {{}}",
            hash_where.join(", ")
        ));
    }
    codegen.emit_extension(writer, &extension.finish());
}
