//! Resource cell types shared by target lowering and dispatch binding.

use crate::KernelUnit;
use radix_kir::ScalarType;
use radix_types::{FloatPolicy, NumericWidth, Primitive, Type, TypeId, TypeTable};
use std::collections::BTreeMap;

/// The native scalar storage types supported by resource binding.
pub fn resource_scalar(types: &TypeTable, mut ty: TypeId) -> Option<ScalarType> {
    while let Type::Alias(_, inner) = types.get(ty) {
        ty = *inner;
    }
    match types.get(ty) {
        Type::Primitive(Primitive::Bool) => Some(ScalarType::Bool),
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Some(ScalarType::F64),
        Type::Primitive(Primitive::Int | Primitive::Signed)
        | Type::SizedNumeric(Primitive::Int, NumericWidth::I64 | NumericWidth::D64)
        | Type::ModularWord(NumericWidth::I64)
        | Type::SaturatingWord(NumericWidth::I64)
        | Type::RangedInt { width: NumericWidth::I64, .. }
        | Type::WitnessRangedInt { width: NumericWidth::I64, .. }
        // A `d64` cell is its `i64` mantissa; a wrapping word its own bits.
        => Some(ScalarType::I64),
        Type::ModularWord(NumericWidth::I32)
        | Type::SaturatingWord(NumericWidth::I32)
        | Type::RangedInt { width: NumericWidth::I32, .. }
        | Type::WitnessRangedInt { width: NumericWidth::I32, .. }
        | Type::SizedNumeric(Primitive::Int, NumericWidth::I32) => Some(ScalarType::I32),
        Type::ModularWord(NumericWidth::U8)
        | Type::SaturatingWord(NumericWidth::U8)
        | Type::RangedInt { width: NumericWidth::U8, .. }
        | Type::WitnessRangedInt { width: NumericWidth::U8, .. }
        | Type::SizedNumeric(Primitive::Int, NumericWidth::U8)
        | Type::Bits(radix_types::BitsWidth::B8) => Some(ScalarType::U8),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I16)
        | Type::ModularWord(NumericWidth::I16)
        | Type::SaturatingWord(NumericWidth::I16)
        | Type::RangedInt { width: NumericWidth::I16, .. }
        | Type::WitnessRangedInt { width: NumericWidth::I16, .. } => Some(ScalarType::I16),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U16)
        | Type::ModularWord(NumericWidth::U16)
        | Type::SaturatingWord(NumericWidth::U16)
        | Type::RangedInt { width: NumericWidth::U16, .. }
        | Type::WitnessRangedInt { width: NumericWidth::U16, .. } => Some(ScalarType::U16),
        Type::ModularWord(NumericWidth::U32)
        | Type::SaturatingWord(NumericWidth::U32)
        | Type::RangedInt { width: NumericWidth::U32, .. }
        | Type::WitnessRangedInt { width: NumericWidth::U32, .. }
        | Type::SizedNumeric(Primitive::Int, NumericWidth::U32)
        | Type::Bits(radix_types::BitsWidth::B32) => Some(ScalarType::U32),
        Type::ModularWord(NumericWidth::U64)
        | Type::SaturatingWord(NumericWidth::U64)
        | Type::RangedInt { width: NumericWidth::U64, .. }
        | Type::WitnessRangedInt { width: NumericWidth::U64, .. }
        | Type::SizedNumeric(Primitive::Int, NumericWidth::U64)
        | Type::Bits(radix_types::BitsWidth::B64) => Some(ScalarType::U64),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F16) => Some(ScalarType::F16),
        Type::SizedNumeric(Primitive::Float, NumericWidth::BF16) => Some(ScalarType::Bf16),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
        | Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32) => Some(ScalarType::F32),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8)
        | Type::RangedInt { width: NumericWidth::I8, .. }
        | Type::WitnessRangedInt { width: NumericWidth::I8, .. } => Some(ScalarType::I8),
        _ => None,
    }
}

/// The KIR element type of each of `unit`'s resources with a scalar cell, by
/// MIR binding: the scalar representation of the bound cell, so the
/// printed program and the bound bytes agree. A vector or record cell has
/// no entry, and a row operand without one is refused by the recipe.
pub fn resource_elems(unit: &KernelUnit, types: &TypeTable) -> BTreeMap<u32, ScalarType> {
    elems(unit, types, false)
}

/// As [`resource_elems`], with a vector cell named by its lane type: the lane
/// kernel lowering holds a tensor of vectors as a buffer of lane cells (the
/// dispatcher's packed layout), `width` per element.
pub fn lane_resource_elems(unit: &KernelUnit, types: &TypeTable) -> BTreeMap<u32, ScalarType> {
    elems(unit, types, true)
}

fn elems(unit: &KernelUnit, types: &TypeTable, vector_lanes: bool) -> BTreeMap<u32, ScalarType> {
    unit.resources
        .iter()
        .filter_map(|resource| {
            let ty = resource.version.element_ty.semantic_id();
            let elem = match types.get(ty) {
                Type::Vector(lane, width) if vector_lanes => {
                    let width = radix_mir::vector_width::literal_vector_width(*width, types)?;
                    let lane = resource_scalar(types, *lane)?;
                    if !matches!(width, 2..=4)
                        || (width == 3 && lane.size_bytes() != 4)
                        || matches!(lane, ScalarType::F16 | ScalarType::Bf16)
                    {
                        return None;
                    }
                    lane
                }
                _ => resource_scalar(types, ty)?,
            };
            Some((resource.binding.binding, elem))
        })
        .collect()
}

#[cfg(test)]
#[path = "profile_resources_test.rs"]
mod profile_resources_test;
