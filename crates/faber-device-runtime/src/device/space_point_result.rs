//! Reconstruct a typed point from a winning dense-space position.

#[cfg(test)]
use radix::module::lexer::Interner;
use radix_mir_values::Value;
use radix_types::{
    DensePosition, NumericWidth, Primitive, SpaceAxisValue, SpaceDecodeError, SpaceDenseLayout,
    SpaceDomainSpec, Type, TypeId, TypeTable,
};
use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum SpacePointResultError {
    Decode(SpaceDecodeError),
    Excluded,
    UnsupportedAxis { index: usize },
}

#[derive(Debug, Clone)]
enum AxisCarrier {
    Bool,
    Float32,
    Float64,
    Integer {
        min: i128,
        max: i128,
        unsigned_carrier: bool,
    },
}

/// Concrete point-result metadata retained with a device image.
/// No arena-backed type table is needed after construction.
#[derive(Debug, Clone)]
pub struct VirtualPointResult {
    spec: SpaceDomainSpec,
    layout: SpaceDenseLayout,
    carriers: Vec<AxisCarrier>,
}

impl VirtualPointResult {
    pub(super) fn matches_extents(&self, extents: &[u64]) -> bool {
        self.layout.extents == extents
    }

    pub(super) fn new(
        spec: &SpaceDomainSpec,
        types: &TypeTable,
    ) -> Result<Self, SpacePointResultError> {
        let layout = spec
            .dense_layout(types)
            .map_err(SpacePointResultError::Decode)?;
        let spec = spec
            .resolve_concrete(types)
            .map_err(SpacePointResultError::Decode)?;
        let carriers = spec
            .axes
            .iter()
            .enumerate()
            .map(|(index, axis)| {
                axis_carrier(types, axis.ty).ok_or(SpacePointResultError::UnsupportedAxis { index })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            spec,
            layout,
            carriers,
        })
    }

    pub(super) fn reconstruct(&self, ordinal: u128) -> Result<Value, SpacePointResultError> {
        let indices = self
            .layout
            .decode_indices(DensePosition(ordinal))
            .map_err(SpacePointResultError::Decode)?;
        let coords = radix_types::space::decode_axis_indices_with_optional_types(
            &self.spec.axes,
            &indices,
            None,
        )
        .map_err(SpacePointResultError::Decode)?;
        if !self.spec.eval_predicate(&coords).map_err(|error| {
            SpacePointResultError::Decode(SpaceDecodeError::from_predicate_error(error))
        })? {
            return Err(SpacePointResultError::Excluded);
        }
        let values = self
            .carriers
            .iter()
            .zip(&coords)
            .enumerate()
            .map(|(index, (carrier, value))| {
                carrier_value(carrier, value)
                    .ok_or(SpacePointResultError::UnsupportedAxis { index })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Value::Tuple(values))
    }
}

#[cfg(test)]
pub(super) fn reconstruct_space_point(
    spec: &SpaceDomainSpec,
    types: &TypeTable,
    _interner: &Interner,
    ordinal: u128,
) -> Result<Value, SpacePointResultError> {
    VirtualPointResult::new(spec, types)?.reconstruct(ordinal)
}

fn axis_carrier(types: &TypeTable, mut ty: TypeId) -> Option<AxisCarrier> {
    let mut visited = HashSet::new();
    while let Type::Alias(_, inner) = types.get(ty) {
        if !visited.insert(ty) {
            return None;
        }
        ty = *inner;
    }
    match types.get(ty) {
        Type::Primitive(Primitive::Bool) => Some(AxisCarrier::Bool),
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Some(AxisCarrier::Float64),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => Some(AxisCarrier::Float32),
        Type::Primitive(Primitive::Int | Primitive::Signed) => Some(AxisCarrier::Integer {
            min: i64::MIN.into(),
            max: i64::MAX.into(),
            unsigned_carrier: false,
        }),
        Type::Primitive(Primitive::Unsigned) => Some(AxisCarrier::Integer {
            min: 0,
            max: u64::MAX.into(),
            unsigned_carrier: true,
        }),
        Type::SizedNumeric(Primitive::Int, width)
            if width.is_fixed_int() && !width.is_wide_int() =>
        {
            let (min, max) = width.integer_range()?;
            Some(AxisCarrier::Integer {
                min,
                max,
                unsigned_carrier: *width == NumericWidth::U64,
            })
        }
        _ => None,
    }
}

fn carrier_value(carrier: &AxisCarrier, value: &SpaceAxisValue) -> Option<Value> {
    match (carrier, value) {
        (AxisCarrier::Bool, SpaceAxisValue::Bool(value)) => Some(Value::Bool(*value)),
        (AxisCarrier::Float64, SpaceAxisValue::FloatBits(bits)) => {
            let value = f64::from_bits(*bits);
            value.is_finite().then_some(Value::Float(value))
        }
        (AxisCarrier::Float32, SpaceAxisValue::FloatBits(bits)) => {
            let value = f64::from_bits(*bits) as f32;
            value.is_finite().then_some(Value::Float(f64::from(value)))
        }
        (
            AxisCarrier::Integer {
                min,
                max,
                unsigned_carrier,
            },
            SpaceAxisValue::Int(value),
        ) if (*min..=*max).contains(value) => {
            if *unsigned_carrier {
                u64::try_from(*value).ok().map(Value::UInt)
            } else {
                i64::try_from(*value).ok().map(Value::Int)
            }
        }
        _ => None,
    }
}

#[cfg(test)]
#[path = "space_point_result_test.rs"]
mod tests;
