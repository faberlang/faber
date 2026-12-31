//! Host-local binding of a concrete space to an owner namespace.
//!
//! This layer calculates keys only: it allocates no entries and runs no factory.
//! Revision tokens identify an immutable admitted snapshot, not a portable digest.
use crate::agent_address::RuntimeId;
use radix_types::space::{
    SpaceAxisValue, SpaceCardinality, SpaceCardinalityUnknownReason, SpaceDecodeError,
    SpaceDomainSpec, SpaceWideCoordinateCodec, WideDensePosition, WideSpaceDecodeError,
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
    pub(crate) fn new(owner: RuntimeId, revision: RuntimeId, ordinal: SpaceCount) -> Self {
        Self {
            owner,
            revision,
            ordinal,
        }
    }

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
        Ok(self.make_key(ordinal))
    }

    pub(crate) fn owner(&self) -> &RuntimeId {
        &self.owner
    }

    pub(crate) fn revision(&self) -> &RuntimeId {
        &self.revision
    }

    pub(crate) fn make_key(&self, ordinal: SpaceCount) -> OwnerKey {
        OwnerKey {
            owner: self.owner.clone(),
            revision: self.revision.clone(),
            ordinal,
        }
    }
}

/// Entry cleanup error recorded during reverse-order eager rollback.
#[derive(Debug, PartialEq, Eq)]
pub struct RollbackError<C> {
    pub key: OwnerKey,
    pub error: C,
}

/// Failure returned by [`EagerOwner::init`]; no usable partial owner is exposed.
#[derive(Debug, PartialEq, Eq)]
pub enum EagerInitError<E, C> {
    /// Domain or affordability check failed before any factory call ran.
    Domain(OwnerKeyError),
    /// Domain coordinate decoding failed mid-initialization; earlier entries were rolled back.
    DecodeFailed {
        cause: OwnerKeyError,
        rollback_errors: Vec<RollbackError<C>>,
    },
    /// A factory call failed; earlier ready entries were rolled back in LIFO order.
    InitFailed {
        failed_key: OwnerKey,
        cause: E,
        rollback_errors: Vec<RollbackError<C>>,
    },
}

/// Atomically published eager collection keyed by checked [`OwnerKey`]s.
///
/// Entries live in compact member-ordinal order (domain order with holes skipped).
/// No mutation or shutdown API is exposed here; those belong to downstream lifecycle work.
pub struct EagerOwner<'a, T> {
    domain: OwnerDomain<'a>,
    entries: Vec<T>,
}

impl<'a, T> EagerOwner<'a, T> {
    /// Construct one instance per admitted point in domain order.
    ///
    /// On factory failure, earlier ready entries are passed to `destroy` once in
    /// reverse creation order (LIFO), all cleanup errors are preserved, and no
    /// partial owner is returned.
    pub fn init<F, D, E, C>(
        domain: OwnerDomain<'a>,
        mut create: F,
        mut destroy: D,
    ) -> Result<Self, EagerInitError<E, C>>
    where
        F: FnMut(&OwnerKey, &[SpaceAxisValue]) -> Result<T, E>,
        D: FnMut(&OwnerKey, T) -> Result<(), C>,
    {
        let count = domain.len().map_err(EagerInitError::Domain)?;
        if count == SpaceCount::ZERO {
            return Ok(Self {
                domain,
                entries: Vec::new(),
            });
        }
        let codec = SpaceWideCoordinateCodec::new(&domain.spec, domain.types)
            .map_err(|_| EagerInitError::Domain(OwnerKeyError::UnresolvedDomain))?;
        let capacity = codec
            .layout
            .capacity
            .to_u128()
            .ok_or(EagerInitError::Domain(OwnerKeyError::Unaffordable))?;
        if capacity > domain.budget {
            return Err(EagerInitError::Domain(OwnerKeyError::Unaffordable));
        }
        let count_u128 = count
            .to_u128()
            .ok_or(EagerInitError::Domain(OwnerKeyError::Unaffordable))?;
        if usize::try_from(count_u128).is_err() {
            return Err(EagerInitError::Domain(OwnerKeyError::Unaffordable));
        }

        let mut entries = Vec::new();
        for pos in 0_u128..capacity {
            let point = match codec.decode_position(&WideDensePosition(SpaceCount::from(pos))) {
                Ok(point) => point,
                Err(_) => {
                    let rollback_errors = rollback_entries(&domain, &mut entries, &mut destroy);
                    return Err(EagerInitError::DecodeFailed {
                        cause: OwnerKeyError::InvalidPoint,
                        rollback_errors,
                    });
                }
            };
            if !point.is_member {
                continue;
            }
            let key = domain.make_key(SpaceCount::from(entries.len() as u128));
            match create(&key, &point.coordinates) {
                Ok(value) => entries.push(value),
                Err(cause) => {
                    let rollback_errors = rollback_entries(&domain, &mut entries, &mut destroy);
                    return Err(EagerInitError::InitFailed {
                        failed_key: key,
                        cause,
                        rollback_errors,
                    });
                }
            }
        }

        Ok(Self { domain, entries })
    }

    /// Number of live admitted instances held by this owner.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether this owner holds zero admitted instances.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Validate `source` membership and normalize a proven subset key into this owner.
    pub fn key(
        &self,
        source: &SpaceRef,
        coordinates: &[SpaceAxisValue],
    ) -> Result<OwnerKey, OwnerKeyError> {
        self.domain.key(source, coordinates)
    }

    /// Resolve a checked key to its single published instance without invoking any factory.
    pub fn get(&self, key: &OwnerKey) -> Result<&T, OwnerKeyError> {
        if key.owner != self.domain.owner || key.revision != self.domain.revision {
            return Err(OwnerKeyError::DomainMismatch);
        }
        let raw = key.ordinal.to_u128().ok_or(OwnerKeyError::Unaffordable)?;
        let index = usize::try_from(raw).map_err(|_| OwnerKeyError::Unaffordable)?;
        self.entries.get(index).ok_or(OwnerKeyError::InvalidPoint)
    }

    pub(crate) fn into_parts(self) -> (OwnerDomain<'a>, Vec<T>) {
        (self.domain, self.entries)
    }
}

fn rollback_entries<T, D, C>(
    domain: &OwnerDomain<'_>,
    entries: &mut Vec<T>,
    destroy: &mut D,
) -> Vec<RollbackError<C>>
where
    D: FnMut(&OwnerKey, T) -> Result<(), C>,
{
    let mut rollback_errors = Vec::new();
    while let Some(value) = entries.pop() {
        let key = domain.make_key(SpaceCount::from(entries.len() as u128));
        if let Err(error) = destroy(&key, value) {
            rollback_errors.push(RollbackError { key, error });
        }
    }
    rollback_errors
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
