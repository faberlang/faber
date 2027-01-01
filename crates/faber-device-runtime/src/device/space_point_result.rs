//! Reconstruct a typed point from a winning dense-space position.

#[cfg(test)]
use radix_lexer::Interner;
use radix_mir_values::Value;
use radix_types::space::{EXACT_COUNT_BUDGET, MAX_NESTED_SPACE_DEPTH};
use radix_types::{
    DensePosition, NumericWidth, Primitive, SpaceAxisDomain, SpaceAxisValue, SpaceDecodeError,
    SpaceDenseLayout, SpaceDomainSpec, SpacePointValue, SpaceRef, SpaceSpecializeError, Type,
    TypeId, TypeTable,
};
use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpacePointResultError {
    Decode(SpaceDecodeError),
    Excluded,
    UnsupportedAxis {
        index: usize,
    },
    ExtentMismatch {
        expected: Vec<u64>,
        actual: Vec<u64>,
    },
}

#[derive(Debug, Clone)]
struct NestedAxisPoint {
    /// Declared coordinate domain identity (Ruling 5 `axis.ty` when present,
    /// otherwise the source domain from `SpaceAxisDomain::Space`).
    space: SpaceRef,
    /// Self-contained decoder for the inner ordinary space.
    inner: Box<VirtualPointResult>,
    /// For a filtered inner space, compact ordinal `i` maps to the `i`-th
    /// admitted dense position in `inner` (preserving original inner positions
    /// and skipping inner holes per Ruling 3). `None` means unconstrained
    /// (compact ordinal equals inner dense position).
    member_positions: Option<Vec<u128>>,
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
    Nested(NestedAxisPoint),
}

/// Decoded winner carrying the runtime tuple value, compact outer axis indices,
/// and typed nested coordinate identity.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ReconstructedSpacePoint {
    pub(super) value: Value,
    pub(super) outer_indices: Vec<u64>,
    /// Original dense position inside each inner domain (`None` for flat axes).
    pub(super) inner_positions: Vec<Option<u128>>,
    pub(super) point: SpacePointValue,
}

/// Concrete point-result metadata retained with a device image.
/// No arena-backed type table is needed after construction.
#[derive(Debug, Clone)]
pub struct VirtualPointResult {
    #[cfg(test)]
    space: SpaceRef,
    spec: SpaceDomainSpec,
    layout: SpaceDenseLayout,
    carriers: Vec<AxisCarrier>,
}

impl VirtualPointResult {
    pub(super) fn matches_extents(&self, extents: &[u64]) -> bool {
        self.layout.extents == extents
    }

    #[cfg(test)]
    pub(super) fn new(
        spec: &SpaceDomainSpec,
        types: &TypeTable,
    ) -> Result<Self, SpacePointResultError> {
        Self::new_for_space(spec, SpaceRef::Named(spec.space_def_id), types)
    }

    /// Build a concrete point-result decoder for `space` without retaining an arena type table.
    ///
    /// # Errors
    /// Returns [`SpacePointResultError`] if the domain is symbolic, cyclic, or has an unsupported axis carrier.
    pub fn new_for_space(
        spec: &SpaceDomainSpec,
        space: SpaceRef,
        types: &TypeTable,
    ) -> Result<Self, SpacePointResultError> {
        let mut visited = HashSet::new();
        Self::new_with_visited(spec, space, types, &mut visited)
    }

    fn new_with_visited(
        spec: &SpaceDomainSpec,
        #[cfg_attr(not(test), allow(unused_variables))] space: SpaceRef,
        types: &TypeTable,
        visited: &mut HashSet<SpaceRef>,
    ) -> Result<Self, SpacePointResultError> {
        let layout = spec
            .dense_layout(types)
            .map_err(SpacePointResultError::Decode)?;
        let spec = spec
            .resolve_concrete(types)
            .map_err(SpacePointResultError::Decode)?;
        let mut carriers = Vec::with_capacity(spec.axes.len());
        for (index, axis) in spec.axes.iter().enumerate() {
            let carrier = match &axis.domain {
                SpaceAxisDomain::Values(_) | SpaceAxisDomain::IntRange { .. } => {
                    axis_carrier(types, axis.ty)
                        .ok_or(SpacePointResultError::UnsupportedAxis { index })?
                }
                SpaceAxisDomain::Space(source_ref) => {
                    let outer_extent = layout.extents[index];
                    let nested = build_nested_axis(
                        index,
                        axis.ty,
                        source_ref,
                        outer_extent,
                        types,
                        visited,
                    )?;
                    AxisCarrier::Nested(nested)
                }
            };
            carriers.push(carrier);
        }
        Ok(Self {
            #[cfg(test)]
            space,
            spec,
            layout,
            carriers,
        })
    }

    pub(super) fn reconstruct(&self, ordinal: u128) -> Result<Value, SpacePointResultError> {
        self.decode_position(ordinal).map(|(value, _, _, _)| value)
    }

    /// Reconstruct a winning point after confirming the domain extents match `expected_extents`.
    ///
    /// # Errors
    /// Returns [`SpacePointResultError`] if extents mismatch, `ordinal` is excluded, or decoding fails.
    pub fn reconstruct_checked(
        &self,
        expected_extents: &[u64],
        ordinal: u128,
    ) -> Result<Value, SpacePointResultError> {
        if !self.matches_extents(expected_extents) {
            return Err(SpacePointResultError::ExtentMismatch {
                expected: expected_extents.to_vec(),
                actual: self.layout.extents.clone(),
            });
        }
        self.reconstruct(ordinal)
    }

    #[cfg(test)]
    pub(super) fn reconstruct_detailed(
        &self,
        ordinal: u128,
    ) -> Result<ReconstructedSpacePoint, SpacePointResultError> {
        let (value, outer_indices, inner_positions, coordinates) = self.decode_position(ordinal)?;
        Ok(ReconstructedSpacePoint {
            value,
            outer_indices,
            inner_positions,
            point: SpacePointValue {
                space: self.space.clone(),
                coordinates,
            },
        })
    }

    fn decode_position(
        &self,
        ordinal: u128,
    ) -> Result<(Value, Vec<u64>, Vec<Option<u128>>, Vec<SpaceAxisValue>), SpacePointResultError>
    {
        let indices = self
            .layout
            .decode_indices(DensePosition(ordinal))
            .map_err(SpacePointResultError::Decode)?;
        let mut coords = Vec::with_capacity(self.spec.axes.len());
        let mut values = Vec::with_capacity(self.spec.axes.len());
        let mut inner_positions = Vec::with_capacity(self.spec.axes.len());
        for (index, ((axis, carrier), &axis_index)) in self
            .spec
            .axes
            .iter()
            .zip(&self.carriers)
            .zip(&indices)
            .enumerate()
        {
            match carrier {
                AxisCarrier::Nested(nested) => {
                    let inner_pos = match &nested.member_positions {
                        Some(members) => {
                            let slot = usize::try_from(axis_index).map_err(|_| {
                                SpacePointResultError::Decode(
                                    SpaceDecodeError::AxisIndexOutOfRange {
                                        axis_order: axis.order,
                                        index: axis_index,
                                        extent: u64::try_from(members.len()).unwrap_or(u64::MAX),
                                    },
                                )
                            })?;
                            *members.get(slot).ok_or(SpacePointResultError::Decode(
                                SpaceDecodeError::AxisIndexOutOfRange {
                                    axis_order: axis.order,
                                    index: axis_index,
                                    extent: u64::try_from(members.len()).unwrap_or(u64::MAX),
                                },
                            ))?
                        }
                        None => u128::from(axis_index),
                    };
                    let (inner_value, _, _, inner_coords) = nested
                        .inner
                        .decode_position(inner_pos)
                        .map_err(|error| match error {
                            SpacePointResultError::UnsupportedAxis { .. } => {
                                SpacePointResultError::UnsupportedAxis { index }
                            }
                            other => other,
                        })?;
                    coords.push(SpaceAxisValue::Point(SpacePointValue {
                        space: nested.space.clone(),
                        coordinates: inner_coords,
                    }));
                    values.push(inner_value);
                    inner_positions.push(Some(inner_pos));
                }
                _ => {
                    let mut decoded = radix_types::space::decode_axis_indices_with_optional_types(
                        std::slice::from_ref(axis),
                        &[axis_index],
                        None,
                    )
                    .map_err(SpacePointResultError::Decode)?;
                    let coord = decoded.pop().ok_or(SpacePointResultError::Decode(
                        SpaceDecodeError::RankMismatch {
                            expected: 1,
                            actual: 0,
                        },
                    ))?;
                    let value = carrier_value(carrier, &coord)
                        .ok_or(SpacePointResultError::UnsupportedAxis { index })?;
                    coords.push(coord);
                    values.push(value);
                    inner_positions.push(None);
                }
            }
        }
        if !self.spec.eval_predicate(&coords).map_err(|error| {
            SpacePointResultError::Decode(SpaceDecodeError::from_predicate_error(error))
        })? {
            return Err(SpacePointResultError::Excluded);
        }
        Ok((Value::Tuple(values), indices, inner_positions, coords))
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

fn build_nested_axis(
    index: usize,
    axis_ty: TypeId,
    source_ref: &SpaceRef,
    outer_extent: u64,
    types: &TypeTable,
    visited: &mut HashSet<SpaceRef>,
) -> Result<NestedAxisPoint, SpacePointResultError> {
    if radix_types::space_mapping::is_mapping_ref(source_ref, types) {
        return Err(SpacePointResultError::UnsupportedAxis { index });
    }
    let Some(dest_space) = point_axis_space_ref(types, axis_ty) else {
        return Err(SpacePointResultError::UnsupportedAxis { index });
    };
    let compatible = types.space_refs_equal(source_ref, &dest_space)
        || types.space_ref_subset(source_ref, &dest_space) == Some(true);
    if !compatible {
        return Err(SpacePointResultError::UnsupportedAxis { index });
    }
    if visited.len() >= MAX_NESTED_SPACE_DEPTH || !visited.insert(source_ref.clone()) {
        return Err(SpacePointResultError::Decode(
            SpaceDecodeError::UnsupportedNestedDomain,
        ));
    }
    let result = (|| {
        let inner_spec = match types.resolve_space_ref_domain_readonly(source_ref) {
            Ok(Some(spec)) => spec,
            Ok(None) => {
                return Err(SpacePointResultError::Decode(
                    SpaceDecodeError::UnsupportedNestedDomain,
                ));
            }
            Err(
                SpaceSpecializeError::Arithmetic { error, .. }
                | SpaceSpecializeError::PredicateArithmetic(error),
            ) => {
                return Err(SpacePointResultError::Decode(SpaceDecodeError::Arithmetic(
                    error,
                )));
            }
            Err(_) => {
                return Err(SpacePointResultError::Decode(
                    SpaceDecodeError::SymbolicDomain,
                ));
            }
        };
        if !inner_spec.type_param_names.is_empty() {
            return Err(SpacePointResultError::Decode(
                SpaceDecodeError::SymbolicDomain,
            ));
        }
        let inner =
            VirtualPointResult::new_with_visited(&inner_spec, source_ref.clone(), types, visited)?;
        let member_positions = match inner.spec.predicate.constant_bool(Some(types)) {
            Some(true) => {
                if inner.layout.capacity() != u128::from(outer_extent) {
                    return Err(SpacePointResultError::ExtentMismatch {
                        expected: vec![outer_extent],
                        actual: vec![u64::try_from(inner.layout.capacity()).unwrap_or(u64::MAX)],
                    });
                }
                None
            }
            Some(false) => {
                if outer_extent != 0 {
                    return Err(SpacePointResultError::ExtentMismatch {
                        expected: vec![outer_extent],
                        actual: vec![0],
                    });
                }
                Some(Vec::new())
            }
            None => {
                if inner.spec.predicate.has_unbound_size_param(Some(types)) {
                    return Err(SpacePointResultError::Decode(
                        SpaceDecodeError::SymbolicDomain,
                    ));
                }
                let capacity = inner.layout.capacity();
                if capacity > EXACT_COUNT_BUDGET {
                    return Err(SpacePointResultError::Decode(
                        SpaceDecodeError::BudgetExceeded {
                            bound: capacity,
                            limit: EXACT_COUNT_BUDGET,
                        },
                    ));
                }
                // Enumerate compact inner ordinals through the public host codec so
                // inner hole exclusion and nested decoding stay identical to host rules.
                let codec = inner_spec
                    .coordinate_codec(types)
                    .map_err(SpacePointResultError::Decode)?;
                let mut members = Vec::with_capacity(usize::try_from(outer_extent).unwrap_or(0));
                for pos in 0..capacity {
                    let decoded = codec
                        .decode_position(DensePosition(pos))
                        .map_err(SpacePointResultError::Decode)?;
                    if decoded.is_member {
                        members.push(pos);
                    }
                }
                if u64::try_from(members.len()).ok() != Some(outer_extent) {
                    return Err(SpacePointResultError::ExtentMismatch {
                        expected: vec![outer_extent],
                        actual: vec![u64::try_from(members.len()).unwrap_or(u64::MAX)],
                    });
                }
                Some(members)
            }
        };
        Ok(NestedAxisPoint {
            space: dest_space,
            inner: Box::new(inner),
            member_positions,
        })
    })();
    visited.remove(source_ref);
    result
}

fn point_axis_space_ref(types: &TypeTable, ty: TypeId) -> Option<SpaceRef> {
    let (_, mut current) = types.peel_access_marker(ty);
    let mut visited = HashSet::new();
    while let Type::Alias(_, inner) = types.get(current) {
        if !visited.insert(current) {
            return None;
        }
        current = types.peel_access_marker(*inner).1;
    }
    match types.get(current) {
        Type::Point(space_ref) => Some(space_ref.clone()),
        _ => None,
    }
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
