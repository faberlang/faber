//! Shared priority heap signature validation for both type lowering paths.

use radix_lexer::Interner;
use radix_syntax::{GenericArgExpr, LiftExtent, ShapeExpr};
use radix_types::{
    AppliedArg, CollectionKind, GenericParamDescriptor, HeapDirection, IndexExpr, Primitive, Type,
    TypeId, TypeTable,
};

pub(crate) fn slots<'a>(
    args: &'a [GenericArgExpr],
    interner: &Interner,
) -> Result<(&'a GenericArgExpr, Option<&'a ShapeExpr>, HeapDirection), &'static str> {
    if !CollectionKind::Heap.accepts_arity(args.len()) {
        return Err("heap_arity");
    }
    let [element, rest @ ..] = args else {
        unreachable!()
    };
    if !matches!(element, GenericArgExpr::Type(_)) {
        return Err(if rest.is_empty() {
            "heap_arity"
        } else {
            "heap_generic_order"
        });
    }
    let mut capacity = None;
    let mut direction = None;
    for arg in rest {
        match arg {
            GenericArgExpr::Size(shape) => {
                if capacity.is_some() || direction.is_some() {
                    return Err("heap_generic_order");
                }
                if !matches!(shape, ShapeExpr::Lift(extent) if matches!(&**extent, LiftExtent::Literal(_) | LiftExtent::Name(_)))
                {
                    return Err("bounded_capacity_not_natural");
                }
                capacity = Some(shape);
            }
            GenericArgExpr::Policy { name, .. } if direction.is_none() => {
                direction = Some(
                    HeapDirection::from_name(interner.resolve(name.name))
                        .ok_or("heap_direction")?,
                );
            }
            GenericArgExpr::Type(_) => return Err("heap_generic_order"),
            _ => return Err("heap_arity"),
        }
    }
    Ok((
        element,
        capacity,
        direction.unwrap_or(HeapDirection::Ascending),
    ))
}

pub(crate) fn orderable(types: &TypeTable, element: TypeId) -> bool {
    let (access, element) = types.peel_access_marker(element);
    access.is_none()
        && match types.get(element) {
            Type::Primitive(primitive) | Type::SizedNumeric(primitive, _) => matches!(
                primitive,
                Primitive::Int
                    | Primitive::Signed
                    | Primitive::Unsigned
                    | Primitive::Float
                    | Primitive::Decimal
                    | Primitive::Bool
                    | Primitive::Ascii
                    | Primitive::String
                    | Primitive::Char
                    | Primitive::Instant
            ),
            // The instantiated alias carrier is checked when the type is finalized.
            Type::Applied(base, _) => matches!(types.get(*base), Type::Alias(..)),
            Type::Error
            | Type::Param(_)
            | Type::Infer(_)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicFloat { .. }
            | Type::SymbolicDecimal { .. }
            | Type::SizedInstant(_)
            | Type::RangedFloat { .. }
            | Type::PolicyFloat(..)
            | Type::BoundedAscii { .. }
            | Type::BoundedString { .. } => true,
            _ => false,
        }
}

/// Apply imported heap alias arguments by declaration identity, never by position in the carrier.
pub(crate) fn apply_alias(
    types: &mut TypeTable,
    body: TypeId,
    descriptors: &[GenericParamDescriptor],
    args: &[AppliedArg],
) -> Option<TypeId> {
    let Type::Heap {
        element,
        capacity,
        direction,
    } = *types.get(body)
    else {
        return None;
    };
    if descriptors.len() != args.len() {
        return None;
    }
    let mut elements = handroll::FxHashMap::default();
    let mut capacities = handroll::FxHashMap::default();
    for (param, arg) in descriptors.iter().zip(args) {
        match arg {
            AppliedArg::Type(ty) => {
                elements.insert(param.name, *ty);
            }
            AppliedArg::Size(index) => {
                capacities.insert(param.name, *index);
            }
            AppliedArg::Policy(_) => {}
        }
    }
    let element = crate::index::substitute_alias_params(types, element, &elements);
    let capacity = capacity.map(|index| match types.get_index(index) {
        IndexExpr::Param(name) => capacities.get(name).copied().unwrap_or(index),
        _ => index,
    });
    Some(types.heap(element, capacity, direction))
}
