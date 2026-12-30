//! Exact row-major layout and coordinate codec for spaces of any concrete capacity.

use super::*;

/// A rectangular row-major position, including points excluded by a predicate.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct WideDensePosition(pub SpaceCount);

/// A compact ordinal counting only members satisfying the predicate.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct WideMemberOrdinal(pub SpaceCount);

/// Errors from exact space indexing. Narrow-domain errors retain their original detail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WideSpaceDecodeError {
    /// Error in axis arithmetic, predicate evaluation, or bounded enumeration.
    Decode(SpaceDecodeError),
    /// Position is outside the rectangular capacity.
    PositionOutOfRange {
        position: WideDensePosition,
        capacity: SpaceCount,
    },
    /// Ordinal is outside the member cardinality.
    OrdinalOutOfRange {
        ordinal: WideMemberOrdinal,
        cardinality: SpaceCount,
    },
    /// A constrained rectangle exceeds the enumeration budget.
    BudgetExceeded { bound: SpaceCount, limit: u128 },
}

impl From<SpaceDecodeError> for WideSpaceDecodeError {
    fn from(value: SpaceDecodeError) -> Self {
        Self::Decode(value)
    }
}

/// Row-major layout with exact suffix products. Memory is proportional to rank and
/// the bit widths of the suffix products, independent of the number of points.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpaceWideDenseLayout {
    /// Axis extents in declaration order.
    pub extents: Vec<u64>,
    /// Exact row-major suffix products.
    pub strides: Vec<SpaceCount>,
    /// Exact product of all extents.
    pub capacity: SpaceCount,
}

impl SpaceWideDenseLayout {
    /// Construct an exact layout without materializing any points.
    #[must_use]
    pub fn from_extents(extents: Vec<u64>) -> Self {
        let mut strides = vec![SpaceCount::ZERO; extents.len()];
        let mut running = SpaceCount::ONE;
        for i in (0..extents.len()).rev() {
            strides[i] = running.clone();
            running = &running * &SpaceCount::from(u128::from(extents[i]));
        }
        Self {
            extents,
            strides,
            capacity: running,
        }
    }

    /// Construct an exact layout from a concrete space.
    ///
    /// # Errors
    /// Returns an error for symbolic or invalid extents.
    pub fn from_spec(spec: &SpaceDomainSpec, types: &TypeTable) -> Result<Self, SpaceDecodeError> {
        let mut visited = FxHashSet::default();
        let mut memo = FxHashMap::default();
        Self::from_spec_with_budget_visited(
            spec,
            types,
            EXACT_COUNT_BUDGET,
            &mut visited,
            &mut memo,
        )
    }

    pub(super) fn from_spec_with_budget_visited(
        spec: &SpaceDomainSpec,
        types: &TypeTable,
        budget: u128,
        visited: &mut FxHashSet<SpaceRef>,
        memo: &mut FxHashMap<SpaceRef, AxisExtentResult>,
    ) -> Result<Self, SpaceDecodeError> {
        let shape = spec
            .shape_with_budget_visited(types, budget, visited, memo)
            .map_err(SpaceDecodeError::from)?;
        let extents = shape
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or(SpaceDecodeError::SymbolicDomain)?;
        Ok(Self::from_extents(extents))
    }

    /// Decode a rectangular position into axis indices.
    ///
    /// # Errors
    /// Returns an error for an empty layout or an out-of-range position.
    pub fn decode_indices(
        &self,
        pos: &WideDensePosition,
    ) -> Result<Vec<u64>, WideSpaceDecodeError> {
        if self.capacity == SpaceCount::ZERO {
            return Err(SpaceDecodeError::EmptyDomain.into());
        }
        if pos.0 >= self.capacity {
            return Err(WideSpaceDecodeError::PositionOutOfRange {
                position: pos.clone(),
                capacity: self.capacity.clone(),
            });
        }
        let mut rem = pos.0.clone();
        let mut indices = Vec::with_capacity(self.extents.len());
        for stride in &self.strides {
            let (q, r) = rem.div_rem(stride).ok_or(SpaceDecodeError::Overflow)?;
            indices.push(
                q.to_u128()
                    .and_then(|n| u64::try_from(n).ok())
                    .ok_or(SpaceDecodeError::Overflow)?,
            );
            rem = r;
        }
        Ok(indices)
    }

    /// Encode axis indices into an exact rectangular position.
    ///
    /// # Errors
    /// Returns an error on rank mismatch or out-of-range index.
    pub fn encode_indices(&self, indices: &[u64]) -> Result<WideDensePosition, SpaceDecodeError> {
        if indices.len() != self.extents.len() {
            return Err(SpaceDecodeError::RankMismatch {
                expected: self.extents.len(),
                actual: indices.len(),
            });
        }
        let mut pos = SpaceCount::ZERO;
        for (i, ((&index, &extent), stride)) in indices
            .iter()
            .zip(&self.extents)
            .zip(&self.strides)
            .enumerate()
        {
            if index >= extent {
                return Err(SpaceDecodeError::AxisIndexOutOfRange {
                    axis_order: u32::try_from(i).map_err(|_| SpaceDecodeError::Overflow)?,
                    index,
                    extent,
                });
            }
            pos = &pos + &(&SpaceCount::from(u128::from(index)) * stride);
        }
        Ok(WideDensePosition(pos))
    }
}

/// A point decoded through an exact layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WideDecodedSpacePoint {
    /// Rectangular position.
    pub dense_position: WideDensePosition,
    /// Zero-based axis indices.
    pub axis_indices: Vec<u64>,
    /// Typed coordinates.
    pub coordinates: Vec<SpaceAxisValue>,
    /// Whether the predicate accepts the point.
    pub is_member: bool,
}

/// Reusable exact codec. Rectangular lookups perform work proportional to rank
/// and operand widths; constrained ordinal lookups use bounded enumeration.
#[derive(Clone)]
pub struct SpaceWideCoordinateCodec<'a> {
    spec: &'a SpaceDomainSpec,
    types: &'a TypeTable,
    /// Precomputed exact layout.
    pub layout: SpaceWideDenseLayout,
}

impl<'a> SpaceWideCoordinateCodec<'a> {
    /// Build a codec for a concrete domain.
    ///
    /// # Errors
    /// Returns an error if extents are symbolic or invalid.
    pub fn new(spec: &'a SpaceDomainSpec, types: &'a TypeTable) -> Result<Self, SpaceDecodeError> {
        let mut visited = FxHashSet::default();
        Self::new_with_budget_visited(spec, types, EXACT_COUNT_BUDGET, &mut visited)
    }

    pub(super) fn new_with_budget_visited(
        spec: &'a SpaceDomainSpec,
        types: &'a TypeTable,
        budget: u128,
        visited: &mut FxHashSet<SpaceRef>,
    ) -> Result<Self, SpaceDecodeError> {
        let mut memo = FxHashMap::default();
        Ok(Self {
            spec,
            types,
            layout: SpaceWideDenseLayout::from_spec_with_budget_visited(
                spec, types, budget, visited, &mut memo,
            )?,
        })
    }

    /// Decode a position and evaluate membership.
    ///
    /// # Errors
    /// Returns an error if the position, coordinates, or predicate are invalid.
    pub fn decode_position(
        &self,
        pos: &WideDensePosition,
    ) -> Result<WideDecodedSpacePoint, WideSpaceDecodeError> {
        let mut visited = FxHashSet::default();
        self.decode_position_with_visited(pos, EXACT_COUNT_BUDGET, &mut visited)
    }

    pub(super) fn decode_position_with_visited(
        &self,
        pos: &WideDensePosition,
        budget: u128,
        visited: &mut FxHashSet<SpaceRef>,
    ) -> Result<WideDecodedSpacePoint, WideSpaceDecodeError> {
        let axis_indices = self.layout.decode_indices(pos)?;
        let coordinates = decode_axis_indices_impl_with_budget_visited(
            &self.spec.axes,
            &axis_indices,
            Some(self.types),
            budget,
            visited,
        )?;
        let is_member = self
            .spec
            .eval_predicate_with_types(&coordinates, self.types)
            .map_err(SpaceDecodeError::from_predicate_error)?;
        Ok(WideDecodedSpacePoint {
            dense_position: pos.clone(),
            axis_indices,
            coordinates,
            is_member,
        })
    }

    /// Encode typed coordinates to a rectangular position.
    ///
    /// # Errors
    /// Returns an error for invalid or symbolic coordinates.
    pub fn encode_coordinates(
        &self,
        coords: &[SpaceAxisValue],
    ) -> Result<WideDensePosition, SpaceDecodeError> {
        let mut visited = FxHashSet::default();
        self.encode_coordinates_with_visited(coords, EXACT_COUNT_BUDGET, &mut visited)
    }

    pub(super) fn encode_coordinates_with_visited(
        &self,
        coords: &[SpaceAxisValue],
        budget: u128,
        visited: &mut FxHashSet<SpaceRef>,
    ) -> Result<WideDensePosition, SpaceDecodeError> {
        let indices = encode_coordinates_impl_with_budget_visited(
            &self.spec.axes,
            coords,
            Some(self.types),
            budget,
            visited,
        )?;
        self.layout.encode_indices(&indices)
    }

    /// Convert a rectangular position to a compact ordinal using a bounded scan only for filtered spaces.
    ///
    /// # Errors
    /// Returns an error for an invalid position, symbolic domain, or exceeded budget.
    pub fn dense_position_to_member_ordinal(
        &self,
        pos: &WideDensePosition,
        budget: u128,
    ) -> Result<Option<WideMemberOrdinal>, WideSpaceDecodeError> {
        let mut visited = FxHashSet::default();
        self.dense_position_to_member_ordinal_with_visited(pos, budget, &mut visited)
    }

    pub(super) fn dense_position_to_member_ordinal_with_visited(
        &self,
        pos: &WideDensePosition,
        budget: u128,
        visited: &mut FxHashSet<SpaceRef>,
    ) -> Result<Option<WideMemberOrdinal>, WideSpaceDecodeError> {
        if self.layout.capacity == SpaceCount::ZERO {
            return Err(SpaceDecodeError::EmptyDomain.into());
        }
        if pos.0 >= self.layout.capacity {
            return Err(WideSpaceDecodeError::PositionOutOfRange {
                position: pos.clone(),
                capacity: self.layout.capacity.clone(),
            });
        }
        ensure_all_axis_values_concrete_visited(&self.spec.axes, Some(self.types), visited)?;
        match self.spec.predicate.constant_bool(Some(self.types)) {
            Some(true) => return Ok(Some(WideMemberOrdinal(pos.0.clone()))),
            Some(false) => return Ok(None),
            None => {}
        }
        if self.spec.predicate.has_unbound_size_param(Some(self.types)) {
            return Err(SpaceDecodeError::SymbolicDomain.into());
        }
        if self.layout.capacity > SpaceCount::from(budget) {
            return Err(WideSpaceDecodeError::BudgetExceeded {
                bound: self.layout.capacity.clone(),
                limit: budget,
            });
        }
        let narrow = SpaceDenseLayout::from_extents(self.layout.extents.clone())?;
        let raw = pos.0.to_u128().ok_or(SpaceDecodeError::Overflow)?;
        Ok(dense_position_to_member_ordinal_impl_visited(
            self.spec,
            &narrow,
            DensePosition(raw),
            Some(self.types),
            budget,
            visited,
        )?
        .map(|n| WideMemberOrdinal(SpaceCount::from(n.0))))
    }

    /// Convert a compact ordinal to a rectangular position using a bounded scan only for filtered spaces.
    ///
    /// # Errors
    /// Returns an error for an invalid ordinal, symbolic domain, or exceeded budget.
    pub fn member_ordinal_to_dense_position(
        &self,
        ordinal: &WideMemberOrdinal,
        budget: u128,
    ) -> Result<WideDensePosition, WideSpaceDecodeError> {
        let mut visited = FxHashSet::default();
        self.member_ordinal_to_dense_position_with_visited(ordinal, budget, &mut visited)
    }

    pub(super) fn member_ordinal_to_dense_position_with_visited(
        &self,
        ordinal: &WideMemberOrdinal,
        budget: u128,
        visited: &mut FxHashSet<SpaceRef>,
    ) -> Result<WideDensePosition, WideSpaceDecodeError> {
        if self.layout.capacity == SpaceCount::ZERO {
            return Err(SpaceDecodeError::EmptyDomain.into());
        }
        ensure_all_axis_values_concrete_visited(&self.spec.axes, Some(self.types), visited)?;
        match self.spec.predicate.constant_bool(Some(self.types)) {
            Some(true) if ordinal.0 < self.layout.capacity => {
                return Ok(WideDensePosition(ordinal.0.clone()));
            }
            Some(true) => {
                return Err(WideSpaceDecodeError::OrdinalOutOfRange {
                    ordinal: ordinal.clone(),
                    cardinality: self.layout.capacity.clone(),
                });
            }
            Some(false) => {
                return Err(WideSpaceDecodeError::OrdinalOutOfRange {
                    ordinal: ordinal.clone(),
                    cardinality: SpaceCount::ZERO,
                });
            }
            None => {}
        }
        if self.spec.predicate.has_unbound_size_param(Some(self.types)) {
            return Err(SpaceDecodeError::SymbolicDomain.into());
        }
        if self.layout.capacity > SpaceCount::from(budget) {
            return Err(WideSpaceDecodeError::BudgetExceeded {
                bound: self.layout.capacity.clone(),
                limit: budget,
            });
        }
        let narrow = SpaceDenseLayout::from_extents(self.layout.extents.clone())?;
        // Any ordinal above the rectangle is certainly out of range; calculate the exact
        // cardinality via the existing bounded path to report it precisely.
        let raw = ordinal.0.to_u128().unwrap_or(u128::MAX);
        match member_ordinal_to_dense_position_impl_visited(
            self.spec,
            &narrow,
            MemberOrdinal(raw),
            Some(self.types),
            budget,
            visited,
        ) {
            Ok(pos) => Ok(WideDensePosition(SpaceCount::from(pos.0))),
            Err(SpaceDecodeError::MemberOrdinalOutOfRange { cardinality, .. }) => {
                Err(WideSpaceDecodeError::OrdinalOutOfRange {
                    ordinal: ordinal.clone(),
                    cardinality: SpaceCount::from(cardinality),
                })
            }
            Err(err) => Err(err.into()),
        }
    }
}
