//! Host-local binding of a concrete space to an owner namespace.
//!
//! This layer calculates keys only: it allocates no entries and runs no factory.
//! Revision tokens identify an immutable admitted snapshot, not a portable digest.
use crate::agent_address::RuntimeId;
use radix_types::space::{
    SpaceAxisValue, SpaceCardinality, SpaceCardinalityUnknownReason, SpaceDecodeError,
    SpaceDomainSpec, SpaceWideCoordinateCodec, WideSpaceDecodeError,
};
use radix_types::space_count::SpaceCount;
use radix_types::{SpaceRef, TypeTable};

/// A key is scoped to its owner and pinned domain snapshot.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OwnerKey {
    owner: RuntimeId,
    revision: RuntimeId,
    ordinal: SpaceCount,
}

impl OwnerKey {
    /// Owner namespace bound to this key.
    #[must_use]
    pub fn owner(&self) -> &RuntimeId {
        &self.owner
    }

    /// Pinned domain snapshot revision bound to this key.
    #[must_use]
    pub fn revision(&self) -> &RuntimeId {
        &self.revision
    }

    pub fn ordinal(&self) -> &SpaceCount {
        &self.ordinal
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum OwnerKeyError {
    IdentityUnavailable,
    UnresolvedDomain,
    DomainMismatch,
    InvalidPoint,
    Unaffordable,
}

/// Immutable borrow pins all compiler metadata used to interpret this snapshot.
/// No transport representation is promised by this host-local API.
pub struct OwnerDomain<'a> {
    types: &'a TypeTable,
    domain: SpaceRef,
    spec: SpaceDomainSpec,
    owner: RuntimeId,
    revision: RuntimeId,
    budget: u128,
}

impl<'a> OwnerDomain<'a> {
    pub fn new(
        types: &'a TypeTable,
        domain: SpaceRef,
        budget: u128,
    ) -> Result<Self, OwnerKeyError> {
        let spec = types
            .resolve_space_ref_domain_readonly(&domain)
            .map_err(|_| OwnerKeyError::UnresolvedDomain)?
            .ok_or(OwnerKeyError::UnresolvedDomain)?;
        SpaceWideCoordinateCodec::new(&spec, types).map_err(|_| OwnerKeyError::UnresolvedDomain)?;
        match spec.cardinality_with_budget(types, budget) {
            Ok(SpaceCardinality::Exact(_))
            | Ok(SpaceCardinality::Unknown {
                reason: SpaceCardinalityUnknownReason::BudgetExceeded { .. },
            }) => {}
            _ => return Err(OwnerKeyError::UnresolvedDomain),
        }
        Ok(Self {
            types,
            domain,
            spec,
            owner: RuntimeId::generate().map_err(|_| OwnerKeyError::IdentityUnavailable)?,
            revision: RuntimeId::generate().map_err(|_| OwnerKeyError::IdentityUnavailable)?,
            budget,
        })
    }

    /// Exact member count if it can be determined within the budget.
    pub fn len(&self) -> Result<SpaceCount, OwnerKeyError> {
        match self
            .spec
            .cardinality_with_budget(self.types, self.budget)
            .map_err(|_| OwnerKeyError::UnresolvedDomain)?
        {
            SpaceCardinality::Exact(count) => Ok(count),
            SpaceCardinality::Unknown { .. } => Err(OwnerKeyError::Unaffordable),
        }
    }

    /// Check the source membership and normalize a proven subset into this owner.
    pub fn key(
        &self,
        source: &SpaceRef,
        coordinates: &[SpaceAxisValue],
    ) -> Result<OwnerKey, OwnerKeyError> {
        if self.types.space_ref_subset(source, &self.domain) != Some(true) {
            return Err(OwnerKeyError::DomainMismatch);
        }
        let source_spec = self
            .types
            .resolve_space_ref_domain_readonly(source)
            .map_err(|_| OwnerKeyError::UnresolvedDomain)?
            .ok_or(OwnerKeyError::UnresolvedDomain)?;
        checked_ordinal(&source_spec, self.types, coordinates, self.budget)?;
        let ordinal = checked_ordinal(&self.spec, self.types, coordinates, self.budget)?;
        Ok(OwnerKey {
            owner: self.owner.clone(),
            revision: self.revision.clone(),
            ordinal,
        })
    }
}

fn checked_ordinal(
    spec: &SpaceDomainSpec,
    types: &TypeTable,
    coordinates: &[SpaceAxisValue],
    budget: u128,
) -> Result<SpaceCount, OwnerKeyError> {
    let codec =
        SpaceWideCoordinateCodec::new(spec, types).map_err(|_| OwnerKeyError::UnresolvedDomain)?;
    let pos = codec
        .encode_coordinates(coordinates)
        .map_err(|_| OwnerKeyError::InvalidPoint)?;
    codec
        .dense_position_to_member_ordinal(&pos, budget)
        .map_err(|e| match e {
            WideSpaceDecodeError::BudgetExceeded { .. }
            | WideSpaceDecodeError::Decode(SpaceDecodeError::BudgetExceeded { .. }) => {
                OwnerKeyError::Unaffordable
            }
            _ => OwnerKeyError::InvalidPoint,
        })?
        .map(|ordinal| ordinal.0)
        .ok_or(OwnerKeyError::InvalidPoint)
}

#[cfg(test)]
#[path = "owner_key_test.rs"]
mod tests;
