//! Reusable lowering-side coordinate, stride, and membership descriptor over [`SpaceDomainSpec`].
//!
//! Host and device space traversal passes in MIR lowering consume [`SpaceLoweringDescriptor`]
//! from [`SpaceDomainSpec`] and [`TypeTable`] without materializing a product table.
//! All rectangular layout, checked row-major strides, axis-index decoding/encoding,
//! pre-body predicate membership testing, and compact member-ordinal conversion delegate directly
//! to [`radix_types::space`].

use radix_hir::DefId;
use radix_semantic::analyzed_application::AnalyzedModuleApplicationView;
use radix_types::space::{
    decode_axis_indices_with_optional_types, dense_position_to_member_ordinal_with_layout,
    encode_coordinates_with_optional_types, member_ordinal_to_dense_position_with_layout,
};
use radix_types::{
    DecodedSpacePoint, DensePosition, EXACT_COUNT_BUDGET, MemberOrdinal, SpaceAxisValue, SpaceDecodeError,
    SpaceDenseLayout, SpaceDomainSpec, SpaceRef, SpaceSpecializeError, TypeTable,
};

/// Failure while resolving and building a [`SpaceLoweringDescriptor`] from a [`SpaceRef`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceLoweringRefError {
    /// Specializing a parameterized space reference failed.
    Specialize(SpaceSpecializeError),
    /// Building the concrete checked layout or resolving symbolic expressions failed.
    Decode(SpaceDecodeError),
}

impl From<SpaceSpecializeError> for SpaceLoweringRefError {
    fn from(err: SpaceSpecializeError) -> Self {
        Self::Specialize(err)
    }
}

impl From<SpaceDecodeError> for SpaceLoweringRefError {
    fn from(err: SpaceDecodeError) -> Self {
        Self::Decode(err)
    }
}

/// Reusable lowering-side descriptor for a concrete [`SpaceDomainSpec`].
///
/// Captures the declaration identity, concrete-resolved axis domains and predicate, precomputed
/// `O(rank)` [`SpaceDenseLayout`], and static predicate classification so host and device
/// lowering consumers can reuse checked coordinate decoding and membership checks without
/// materializing a product table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceLoweringDescriptor {
    /// Defining space declaration identity (or derived space identity).
    pub space_def_id: DefId,
    /// Concrete-resolved domain specification (axes, methods, normalized predicate).
    pub spec: SpaceDomainSpec,
    /// Precomputed `O(rank)` row-major bounding layout (extents, checked strides, capacity).
    pub layout: SpaceDenseLayout,
    /// `true` when the normalized predicate statically folds to `true` (every dense position is
    /// a member, so [`DensePosition`] and [`MemberOrdinal`] coincide in `O(1)`).
    pub is_unconstrained: bool,
    /// `true` when the normalized predicate statically folds to `false` (zero members).
    pub is_constantly_false: bool,
}

impl SpaceLoweringDescriptor {
    /// Build a lowering descriptor from a checked [`SpaceDomainSpec`] and matching [`TypeTable`].
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if any axis or predicate remains symbolic or if computing
    /// checked strides or capacity overflows `u128`.
    pub fn from_spec(spec: &SpaceDomainSpec, types: &TypeTable) -> Result<Self, SpaceDecodeError> {
        let layout = SpaceDenseLayout::from_spec(spec, types)?;
        let resolved_spec = spec.resolve_concrete(types)?;
        let const_pred = resolved_spec.predicate.constant_bool(None);
        Ok(Self {
            space_def_id: resolved_spec.space_def_id,
            spec: resolved_spec,
            layout,
            is_unconstrained: const_pred == Some(true),
            is_constantly_false: const_pred == Some(false),
        })
    }

    /// Look up `space_def_id` in `types` and build its [`SpaceLoweringDescriptor`], if registered.
    pub fn from_space_def(space_def_id: DefId, types: &TypeTable) -> Option<Result<Self, SpaceDecodeError>> {
        types
            .space_domain(space_def_id)
            .map(|spec| Self::from_spec(spec, types))
    }

    /// Look up `space_def_id` in an [`AnalyzedModuleApplicationView`] and build its
    /// [`SpaceLoweringDescriptor`], if registered.
    pub fn from_analyzed_unit(
        unit: AnalyzedModuleApplicationView<'_>,
        space_def_id: DefId,
    ) -> Option<Result<Self, SpaceDecodeError>> {
        Self::from_space_def(space_def_id, unit.types)
    }

    /// Resolve a [`SpaceRef`] against `types` and build its [`SpaceLoweringDescriptor`], returning
    /// `Ok(None)` when the reference resolves to no single registered concrete domain (e.g. a
    /// binary space algebra node or imported space without local domain metadata).
    ///
    /// # Errors
    /// Returns [`SpaceLoweringRefError`] if specialization or concrete layout construction fails.
    pub fn from_space_ref(space: &SpaceRef, types: &mut TypeTable) -> Result<Option<Self>, SpaceLoweringRefError> {
        let Some(spec) = types.resolve_space_ref_domain(space)? else {
            return Ok(None);
        };
        Self::from_spec(&spec, types).map(Some).map_err(Into::into)
    }

    /// Number of coordinate axes (`rank`) in declaration order.
    pub fn rank(&self) -> usize {
        self.layout.rank()
    }

    /// Concrete per-axis extents in declaration order.
    pub fn extents(&self) -> &[u64] {
        &self.layout.extents
    }

    /// Checked row-major dense strides in declaration order.
    pub fn dense_strides(&self) -> &[u128] {
        &self.layout.strides
    }

    /// Checked rectangular bounding capacity (`∏ extents`).
    pub const fn capacity(&self) -> u128 {
        self.layout.capacity()
    }

    /// Return `true` when the rectangular bounding box is empty (`capacity == 0`).
    pub const fn is_empty(&self) -> bool {
        self.layout.is_empty()
    }

    /// Return `true` when a traversal over the rectangular dense box must guard user code with
    /// a membership predicate check (`!self.is_unconstrained`).
    pub const fn requires_membership_guard(&self) -> bool {
        !self.is_unconstrained
    }

    /// First dense position (`DensePosition(0)`), or `None` when the rectangular box is empty.
    pub const fn first_position(&self) -> Option<DensePosition> {
        self.layout.first_position()
    }

    /// Last dense position (`DensePosition(capacity - 1)`), or `None` when the rectangular box
    /// is empty.
    pub const fn last_position(&self) -> Option<DensePosition> {
        self.layout.last_position()
    }

    /// Decode a dense linear position (`0..capacity`) into zero-based axis indices in
    /// declaration order.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the domain is empty or `pos >= capacity`.
    pub fn decode_dense_indices(&self, pos: DensePosition) -> Result<Vec<u64>, SpaceDecodeError> {
        self.layout.decode_indices(pos)
    }

    /// Encode zero-based axis indices in declaration order into a dense linear position
    /// (`0..capacity`).
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if rank mismatches or any index exceeds its axis extent.
    pub fn encode_dense_indices(&self, indices: &[u64]) -> Result<DensePosition, SpaceDecodeError> {
        self.layout.encode_indices(indices)
    }

    /// Decode zero-based axis indices in declaration order into typed [`SpaceAxisValue`]
    /// coordinates.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if rank mismatches or any index exceeds its axis extent.
    pub fn decode_axis_indices(&self, indices: &[u64]) -> Result<Vec<SpaceAxisValue>, SpaceDecodeError> {
        decode_axis_indices_with_optional_types(&self.spec.axes, indices, None)
    }

    /// Encode typed coordinates in declaration order into their dense linear position
    /// (`0..capacity`).
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if rank mismatches or any coordinate is absent from its axis
    /// domain.
    pub fn encode_coordinates(&self, coords: &[SpaceAxisValue]) -> Result<DensePosition, SpaceDecodeError> {
        let indices = encode_coordinates_with_optional_types(&self.spec.axes, coords, None)?;
        self.layout.encode_indices(&indices)
    }

    /// Decode a dense linear position into zero-based axis indices, typed coordinates, and
    /// checked membership (`is_member`) before executing user code.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the domain is empty, `pos >= capacity`, or evaluating
    /// the membership predicate fails.
    pub fn decode_dense_position(&self, pos: DensePosition) -> Result<DecodedSpacePoint, SpaceDecodeError> {
        let axis_indices = self.decode_dense_indices(pos)?;
        let coordinates = self.decode_axis_indices(&axis_indices)?;
        let is_member = self
            .spec
            .eval_predicate(&coordinates)
            .map_err(SpaceDecodeError::from_predicate_error)?;
        Ok(DecodedSpacePoint { dense_position: pos, axis_indices, coordinates, is_member })
    }

    /// Check whether zero-based axis indices lie within their axis extents and satisfy the
    /// space's normalized membership predicate.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if rank mismatches, any index is out of range, or predicate
    /// evaluation fails.
    pub fn check_membership_indices(&self, indices: &[u64]) -> Result<bool, SpaceDecodeError> {
        let coords = self.decode_axis_indices(indices)?;
        self.spec
            .eval_predicate(&coords)
            .map_err(SpaceDecodeError::from_predicate_error)
    }

    /// Check whether typed coordinates belong to their axis domains and satisfy the space's
    /// normalized membership predicate.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if rank mismatches, any coordinate is absent from its axis
    /// domain, or predicate evaluation fails.
    pub fn check_membership_coords(&self, coords: &[SpaceAxisValue]) -> Result<bool, SpaceDecodeError> {
        let _ = encode_coordinates_with_optional_types(&self.spec.axes, coords, None)?;
        self.spec
            .eval_predicate(coords)
            .map_err(SpaceDecodeError::from_predicate_error)
    }

    /// Convert a rectangular [`DensePosition`] into its compact [`MemberOrdinal`] using
    /// [`EXACT_COUNT_BUDGET`].
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the domain is empty, `pos >= capacity`, a constrained
    /// domain exceeds `EXACT_COUNT_BUDGET`, or predicate evaluation fails.
    pub fn dense_position_to_member_ordinal(
        &self,
        pos: DensePosition,
    ) -> Result<Option<MemberOrdinal>, SpaceDecodeError> {
        self.dense_position_to_member_ordinal_with_budget(pos, EXACT_COUNT_BUDGET)
    }

    /// Convert a rectangular [`DensePosition`] into its compact [`MemberOrdinal`] with an
    /// explicit iteration `budget` for constrained domains.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] under the same conditions as
    /// [`Self::dense_position_to_member_ordinal`].
    pub fn dense_position_to_member_ordinal_with_budget(
        &self,
        pos: DensePosition,
        budget: u128,
    ) -> Result<Option<MemberOrdinal>, SpaceDecodeError> {
        dense_position_to_member_ordinal_with_layout(&self.spec, &self.layout, pos, None, budget)
    }

    /// Convert a compact [`MemberOrdinal`] into its rectangular [`DensePosition`] using
    /// [`EXACT_COUNT_BUDGET`].
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the domain is empty, `ordinal >= cardinality`, a
    /// constrained domain exceeds `EXACT_COUNT_BUDGET`, or predicate evaluation fails.
    pub fn member_ordinal_to_dense_position(&self, ordinal: MemberOrdinal) -> Result<DensePosition, SpaceDecodeError> {
        self.member_ordinal_to_dense_position_with_budget(ordinal, EXACT_COUNT_BUDGET)
    }

    /// Convert a compact [`MemberOrdinal`] into its rectangular [`DensePosition`] with an
    /// explicit iteration `budget` for constrained domains.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] under the same conditions as
    /// [`Self::member_ordinal_to_dense_position`].
    pub fn member_ordinal_to_dense_position_with_budget(
        &self,
        ordinal: MemberOrdinal,
        budget: u128,
    ) -> Result<DensePosition, SpaceDecodeError> {
        member_ordinal_to_dense_position_with_layout(&self.spec, &self.layout, ordinal, None, budget)
    }
}

#[cfg(test)]
#[path = "space_test.rs"]
mod tests;
