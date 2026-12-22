//! Pure Rust-backend predicates over semantic type shapes.
//!
//! These helpers keep alias unwrapping and dynamic/optional policy consistent
//! across statement, declaration, and expression emission.

use radix_types::{Primitive, Type, TypeId, TypeTable};

pub(super) fn type_from_id(type_id: TypeId, types: &TypeTable) -> Type {
    match types.get(type_id) {
        Type::Alias(_, resolved) => type_from_id(*resolved, types),
        // N7e & #509: a float cell (unranged or ranged) is the bare float of its width
        // in every type-driven lookup; only the store and conversion nodes tell them apart.
        Type::PolicyFloat(_, width) | Type::RangedFloat { width, .. } => {
            Type::SizedNumeric(Primitive::Float, *width)
        }
        ty => ty.clone(),
    }
}

/// Whether a type, including a transparent alias/reference application, has
/// a map carrier. Rust shared-handle selection must see through generic aliases
/// just as method emission does.
pub(super) fn type_id_is_map(type_id: TypeId, types: &TypeTable) -> bool {
    match types.get(type_id) {
        Type::Map(_, _) => true,
        Type::Alias(_, inner) | Type::Ref(_, inner) => type_id_is_map(*inner, types),
        Type::Applied(base, _) => type_id_is_map(*base, types),
        _ => false,
    }
}

/// Whether a type is an unresolved promise (`promissum<T>` / `promissum<T ⇥ E>`),
/// including transparent alias wrappers.
pub(super) fn type_id_is_promise(type_id: TypeId, types: &TypeTable) -> bool {
    matches!(
        type_from_id(type_id, types),
        Type::Promise(_) | Type::PromiseFailable(_, _)
    )
}

/// Whether a type has a map/set carrier, including transparent alias wrappers.
pub(super) fn type_id_is_shared_collection(type_id: TypeId, types: &TypeTable) -> bool {
    match types.get(type_id) {
        Type::Map(_, _) | Type::Set(_) => true,
        Type::Alias(_, inner) | Type::Ref(_, inner) => type_id_is_shared_collection(*inner, types),
        Type::Applied(base, _) => type_id_is_shared_collection(*base, types),
        _ => false,
    }
}

#[must_use]
pub fn type_id_is_option(type_id: TypeId, types: &TypeTable) -> bool {
    optional_value_type(type_id, types).is_some()
}

#[must_use]
pub fn type_is_option_or_none(type_id: TypeId, types: &TypeTable) -> bool {
    optional_value_type(type_id, types).is_some()
        || matches!(
            type_from_id(type_id, types),
            Type::Primitive(Primitive::None)
        )
}

pub(super) fn optional_value_type(type_id: TypeId, types: &TypeTable) -> Option<TypeId> {
    match type_from_id(type_id, types) {
        Type::Option(inner) => Some(inner),
        Type::Union(variants) => nullable_union_value_type(&variants, types),
        _ => None,
    }
}

/// Payload borrowed by a read-only local cursor over optional storage.
/// The local carries `Option<&T>`, not a borrow of the option wrapper.
pub(super) fn optional_ref_value_type(type_id: TypeId, types: &TypeTable) -> Option<TypeId> {
    let (marker, payload) = types.peel_access_marker(type_id);
    (marker == Some(radix_types::AccessMarker::Ref))
        .then(|| optional_value_type(payload, types))
        .flatten()
}

#[must_use]
pub fn option_inner_or_self(type_id: TypeId, types: &TypeTable) -> TypeId {
    optional_value_type(type_id, types).unwrap_or(type_id)
}

#[must_use]
pub fn type_id_is_dynamic_value(type_id: TypeId, types: &TypeTable) -> bool {
    match type_from_id(type_id, types) {
        Type::Primitive(Primitive::Unknown) => true,
        Type::Union(variants) => {
            nullable_union_value_type(&variants, types).is_none()
                && !variants.is_empty()
                // Nominal unions are sealed wrapper enums (U2), not dynamic
                // value storage.
                && !crate::heritage::union_is_nominal(&variants, types)
        }
        _ => false,
    }
}

pub(super) fn type_id_is_value(type_id: TypeId, types: &TypeTable) -> bool {
    matches!(
        type_from_id(type_id, types),
        Type::Primitive(Primitive::Value)
    )
}

/// Map a Faber type to the `Valor` variant name it boxes into, for `est` tag
/// checks. Returns `None` for types that don't correspond to a `Valor` variant
/// (e.g. `vacuum`, `numquam`, `regex`, `octeti`, `ascii` — callers reject these).
///
/// Inner type parameters are intentionally ignored: `lista<numerus>` and
/// `lista<valor>` both map to `Lista` because `Valor::Lista(Vec<Valor>)` erases
/// the element type at boxing time. See `docs/factory/est-variant-check/goal.md`
/// ("Why inner types and widths are not recoverable").
pub(super) fn value_variant_name(type_id: TypeId, types: &TypeTable) -> Option<&'static str> {
    match type_from_id(type_id, types) {
        Type::Primitive(Primitive::None) => Some("Nihil"),
        Type::Primitive(Primitive::Bool) => Some("Bivalens"),
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned) => {
            Some("Numerus")
        }
        Type::Primitive(Primitive::Float) => Some("Fractus"),
        Type::Primitive(Primitive::String) | Type::BoundedString { .. } => Some("Textus"),
        Type::Primitive(Primitive::Instant) => Some("Instans"),
        Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } => Some("Lista"),
        Type::Map(_, _) => Some("Tabula"),
        _ => None,
    }
}

/// The `Valor` tags an `est <type>` test accepts, for the tag-check emitter
/// (`pattern.rs` keeps the single-variant [`valor_variant_name`]).
///
/// Integer targets follow the runner's tag law: `inf` holds every integer
/// (`Numerus` or `Magnus`); `int` and `int<w>` hold only `Numerus` (an integer
/// inside `i64`; widths are erased exactly as in `valor ↦ int<w>`). A
/// `Magnus` is outside `i64` by construction, so it never matches them.
pub(super) fn value_tag_variants(type_id: TypeId, types: &TypeTable) -> Option<Vec<&'static str>> {
    match type_from_id(type_id, types) {
        Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded() => {
            Some(vec!["Numerus", "Magnus"])
        }
        Type::SizedNumeric(Primitive::Int, width) if width.integer_range().is_some() => {
            Some(vec!["Numerus"])
        }
        _ => value_variant_name(type_id, types).map(|variant| vec![variant]),
    }
}

/// True when `type_to_rust` lowers the type to dynamic `faber::Valor` storage.
pub(super) fn type_is_dynamic_value_storage(type_id: TypeId, types: &TypeTable) -> bool {
    match type_from_id(type_id, types) {
        Type::Primitive(Primitive::Unknown | Primitive::Value) => true,
        Type::Union(variants) => {
            !variants.is_empty() && !crate::heritage::union_is_nominal(&variants, types)
        }
        _ => false,
    }
}

fn nullable_union_value_type(variants: &[TypeId], types: &TypeTable) -> Option<TypeId> {
    let mut value_ty = None;
    let mut has_nil = false;
    for variant in variants {
        if matches!(
            type_from_id(*variant, types),
            Type::Primitive(Primitive::None)
        ) {
            has_nil = true;
        } else if value_ty.replace(*variant).is_some() {
            return None;
        }
    }
    has_nil.then_some(value_ty).flatten()
}

#[cfg(test)]
#[path = "type_shape_test.rs"]
mod tests;
