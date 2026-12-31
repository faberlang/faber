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
mod tests {
    use super::*;
    use radix_lexer::Symbol;
    use radix_types::space::{
        SpaceAxisDomain, SpaceAxisSpec, SpacePredicateBinOp, SpacePredicateExpr,
    };
    use radix_types::{DefId, IndexExpr, Primitive};

    fn fixture() -> (TypeTable, SpaceRef, SpaceRef, SpaceRef, SpaceRef) {
        let mut types = TypeTable::new();
        let extent = types.intern_index(IndexExpr::Literal(4));
        let axis = SpaceAxisSpec {
            def_id: DefId(100),
            origin: None,
            name: Symbol(1),
            order: 0,
            ty: types.primitive(Primitive::Int),
            domain: SpaceAxisDomain::Values((0..4).map(SpaceAxisValue::Int).collect()),
            extent,
            requires_runtime_uniqueness_check: false,
        };
        let mut spec = SpaceDomainSpec {
            space_def_id: DefId(1),
            type_param_names: vec![],
            axes: vec![axis],
            methods: vec![],
            predicate: SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::NotEq,
                lhs: Box::new(SpacePredicateExpr::Axis(0)),
                rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(1))),
            },
        };
        types.register_space_domain(DefId(1), spec.clone());
        spec.space_def_id = DefId(2);
        spec.axes[0].def_id = DefId(200);
        types.register_space_domain(DefId(2), spec.clone());
        spec.space_def_id = DefId(3);
        spec.predicate = SpacePredicateExpr::bool(false);
        types.register_space_domain(DefId(3), spec);
        let parent = SpaceRef::Named(DefId(1));
        let subset = SpaceRef::Refine {
            base: Box::new(parent.clone()),
            span: (1, 2),
        };
        types.register_space_refinement(
            (1, 2),
            SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::Eq,
                lhs: Box::new(SpacePredicateExpr::Axis(0)),
                rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(2))),
            },
        );
        (
            types,
            parent,
            subset,
            SpaceRef::Named(DefId(2)),
            SpaceRef::Named(DefId(3)),
        )
    }

    #[test]
    fn owner_key_normalizes_and_rejects() {
        let (types, parent, subset, unrelated, empty) = fixture();
        let a = OwnerDomain::new(&types, parent.clone(), 10).unwrap();
        let b = OwnerDomain::new(&types, parent.clone(), 10).unwrap();
        let coords = [SpaceAxisValue::Int(2)];
        let key = a.key(&parent, &coords).unwrap();
        assert_eq!(key, a.key(&subset, &coords).unwrap());
        assert_eq!(key, a.key(&parent, &coords).unwrap());
        assert_ne!(key, b.key(&parent, &coords).unwrap());
        assert_eq!(a.len().unwrap(), SpaceCount::from(3_u128));
        assert_eq!(
            a.key(&parent, &[SpaceAxisValue::Int(1)]),
            Err(OwnerKeyError::InvalidPoint)
        );
        assert_eq!(
            a.key(&subset, &[SpaceAxisValue::Int(3)]),
            Err(OwnerKeyError::InvalidPoint)
        );
        assert_eq!(
            a.key(&unrelated, &coords),
            Err(OwnerKeyError::DomainMismatch)
        );
        let empty_owner = OwnerDomain::new(&types, empty.clone(), 10).unwrap();
        assert_eq!(empty_owner.len().unwrap(), SpaceCount::ZERO);
        assert_eq!(
            empty_owner.key(&empty, &coords),
            Err(OwnerKeyError::InvalidPoint)
        );
        let limited = OwnerDomain::new(&types, parent.clone(), 1).unwrap();
        assert_eq!(
            limited.key(&parent, &coords),
            Err(OwnerKeyError::Unaffordable)
        );
    }
}
