use super::*;
use crate::owner_key::OwnerDomain;
use radix_lexer::Symbol;
use radix_types::space::{
    SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpacePredicateBinOp,
    SpacePredicateExpr,
};
use radix_types::{DefId, IndexExpr, Primitive, SpaceRef, TypeTable};

fn sample_owner(suffix: u8) -> OwnerId {
    OwnerId::parse(&format!("00000000-0000-4000-8000-0000000000{suffix:02x}")).unwrap()
}

fn sample_domain_rev(parts: &[&[u8]]) -> DomainRevision {
    DomainRevision::digest_parts(parts).unwrap()
}

fn sample_owner_key() -> OwnerKey {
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
    let spec = SpaceDomainSpec {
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
    types.register_space_domain(DefId(1), spec);
    let domain = OwnerDomain::new(&types, SpaceRef::Named(DefId(1)), 10).unwrap();
    domain
        .key(&SpaceRef::Named(DefId(1)), &[SpaceAxisValue::Int(2)])
        .unwrap()
}

#[test]
fn round_trips_address_across_relocation_and_rejects_stale_or_reordered() {
    let owner = sample_owner(1);
    let rev_ab = sample_domain_rev(&[b"axis:team:4", b"axis:slot:8"]);
    let rev_ba = sample_domain_rev(&[b"axis:slot:8", b"axis:team:4"]);
    assert_ne!(rev_ab, rev_ba);

    let address = OwnerAddress::new(
        owner.clone(),
        rev_ab.clone(),
        CanonicalKey::Ordinal(SpaceCount::from(17_u128)),
    )
    .unwrap();
    let wire_before = address.encode().unwrap();
    let decoded_before = OwnerAddress::decode(&wire_before).unwrap();
    assert_eq!(decoded_before, address);

    let mut resolver = MockOwnerResolver::new();
    resolver.register_owner(owner.clone(), rev_ab).unwrap();
    let initial_meta = PlacementMetadata::new("node-a", Some("slot-0".into())).unwrap();
    let epoch0 = resolver.bind(&address, initial_meta.clone()).unwrap();
    assert_eq!(epoch0, PlacementEpoch::INITIAL);
    assert_eq!(resolver.write(&address, epoch0, "v1".into()), Ok(epoch0));
    assert_eq!(resolver.read_state(&address), Some("v1"));
    assert_eq!(resolver.write_count(&address), 1);

    // Relocate binding: routing metadata changes, epoch advances, logical key stays identical.
    let next_meta = PlacementMetadata::new("node-b", Some("slot-7".into())).unwrap();
    let epoch1 = resolver.relocate(&address, next_meta.clone()).unwrap();
    assert_eq!(epoch1, PlacementEpoch::new(1));

    let wire_after = address.encode().unwrap();
    assert_eq!(wire_before, wire_after);
    let decoded_after = OwnerAddress::decode(&wire_after).unwrap();
    assert_eq!(decoded_after, address);
    assert_eq!(
        resolver.resolve(&decoded_after, epoch1),
        ResolveResult::Bound {
            metadata: next_meta,
            current_epoch: epoch1,
        }
    );
    assert_eq!(resolver.read_state(&decoded_after), Some("v1"));

    // Delayed write targeting previous epoch is rejected without touching state.
    assert_eq!(
        resolver.write(&decoded_after, epoch0, "stale".into()),
        Err(ResolveResult::StaleEpoch {
            expected: epoch0,
            current: epoch1,
        })
    );
    assert_eq!(
        resolver.resolve(&decoded_after, epoch0),
        ResolveResult::StaleEpoch {
            expected: epoch0,
            current: epoch1,
        }
    );
    assert_eq!(resolver.read_state(&decoded_after), Some("v1"));
    assert_eq!(resolver.write_count(&decoded_after), 1);

    // Reordered domain revision is rejected without touching state.
    let reordered_address = OwnerAddress::new(
        owner,
        rev_ba.clone(),
        CanonicalKey::Ordinal(SpaceCount::from(17_u128)),
    )
    .unwrap();
    let reordered_wire = reordered_address.encode().unwrap();
    let reordered_decoded = OwnerAddress::decode(&reordered_wire).unwrap();
    assert_eq!(
        resolver.write(&reordered_decoded, epoch1, "reordered".into()),
        Err(ResolveResult::DomainRevisionMismatch {
            expected: address.domain_rev().clone(),
            actual: rev_ba.clone(),
        })
    );
    assert_eq!(
        resolver.resolve(&reordered_decoded, epoch1),
        ResolveResult::DomainRevisionMismatch {
            expected: address.domain_rev().clone(),
            actual: rev_ba,
        }
    );
    assert_eq!(resolver.read_state(&address), Some("v1"));
    assert_eq!(resolver.write_count(&address), 1);
}

#[test]
fn bridges_owner_key_and_routed_address_wire_separation() {
    let key = sample_owner_key();
    let address = OwnerAddress::from_owner_key(&key).unwrap();
    assert_eq!(address.owner().as_str(), key.owner().as_str());
    assert!(address.domain_rev().as_str().starts_with(SNAPSHOT_PREFIX));
    assert_eq!(address.key(), &CanonicalKey::Ordinal(key.ordinal().clone()));

    let addr_wire = address.encode().unwrap();
    let addr_json: Value = serde_json::from_slice(&addr_wire).unwrap();
    let obj = addr_json.as_object().unwrap();
    assert_eq!(obj.len(), 4);
    for forbidden in [
        "epoch", "endpoint", "slot", "def_id", "type_id", "index_id", "symbol", "arena", "pointer",
        "handle", "session",
    ] {
        assert!(!obj.contains_key(forbidden), "unexpected field {forbidden}");
    }

    let routed = RoutedAddress {
        address: address.clone(),
        epoch: PlacementEpoch::new(3),
    };
    let routed_wire = routed.encode().unwrap();
    let decoded = RoutedAddress::decode(&routed_wire).unwrap();
    assert_eq!(decoded, routed);
    let routed_json: Value = serde_json::from_slice(&routed_wire).unwrap();
    assert_eq!(routed_json.as_object().unwrap().len(), 3);
    assert!(routed_json["address"].get("epoch").is_none());
    assert_eq!(routed_json["epoch"], json!(3));
}

#[test]
fn rejects_unversioned_extra_fields_and_non_canonical_keys() {
    let owner = sample_owner(2);
    let rev = sample_domain_rev(&[b"axis:x:3"]);
    let address = OwnerAddress::new(
        owner.clone(),
        rev.clone(),
        CanonicalKey::Coordinates(vec![
            CanonicalCoord::Int(-42),
            CanonicalCoord::Bool(true),
            CanonicalCoord::Text("lane-a".into()),
            CanonicalCoord::FloatBits(1.5_f64.to_bits()),
            CanonicalCoord::Nil,
            CanonicalCoord::Point(vec![CanonicalCoord::Int(7)]),
        ]),
    )
    .unwrap();
    let wire = address.encode().unwrap();
    assert_eq!(OwnerAddress::decode(&wire).unwrap(), address);

    // Unversioned bare ordinal is rejected.
    assert_eq!(
        OwnerAddress::decode(b"17"),
        Err(AddressError::InvalidWireFormat)
    );

    // Wrong version rejected.
    let mut bad: Value = serde_json::from_slice(&wire).unwrap();
    bad["version"] = json!(2);
    assert_eq!(
        OwnerAddress::decode(&serde_json::to_vec(&bad).unwrap()),
        Err(AddressError::UnsupportedVersion)
    );

    // Extra forbidden fields rejected.
    for extra in ["def_id", "arena_ptr", "handle", "epoch", "endpoint"] {
        let mut with_extra: Value = serde_json::from_slice(&wire).unwrap();
        with_extra
            .as_object_mut()
            .unwrap()
            .insert(extra.to_owned(), json!(1));
        assert_eq!(
            OwnerAddress::decode(&serde_json::to_vec(&with_extra).unwrap()),
            Err(AddressError::InvalidWireFormat)
        );
    }

    // Raw snapshot/digest confusion rejected.
    assert_eq!(
        DomainRevision::parse("DefId(42)"),
        Err(AddressError::InvalidDomainRevision)
    );
    assert_eq!(
        DomainRevision::parse("sha256:0000"),
        Err(AddressError::InvalidDomainRevision)
    );
    assert_eq!(
        DomainRevision::parse("snap:not-a-uuid"),
        Err(AddressError::InvalidDomainRevision)
    );

    // Non-canonical ordinal strings rejected.
    for bad_ord in ["01", "+1", "-1", " 1", ""] {
        let payload = json!({
            "version": ADDRESS_VERSION,
            "owner": owner.as_str(),
            "domain_rev": rev.as_str(),
            "key": { "kind": "ordinal", "value": bad_ord },
        });
        assert_eq!(
            OwnerAddress::decode(&serde_json::to_vec(&payload).unwrap()),
            Err(AddressError::InvalidCanonicalKey)
        );
    }

    // Non-canonical float bits (-0.0, NaN, Inf) rejected.
    for bad_bits in [
        (-0.0_f64).to_bits(),
        f64::NAN.to_bits(),
        f64::INFINITY.to_bits(),
    ] {
        assert_eq!(
            OwnerAddress::new(
                owner.clone(),
                rev.clone(),
                CanonicalKey::Coordinates(vec![CanonicalCoord::FloatBits(bad_bits)]),
            ),
            Err(AddressError::InvalidCanonicalKey)
        );
    }
    assert_eq!(
        OwnerAddress::decode(&vec![b' '; MAX_ADDRESS_BYTES + 1]),
        Err(AddressError::EnvelopeTooLarge)
    );
}

#[test]
fn reports_unavailable_closed_and_epoch_overflow() {
    let owner = sample_owner(3);
    let rev = sample_domain_rev(&[b"axis:id:2"]);
    let address = OwnerAddress::new(
        owner.clone(),
        rev.clone(),
        CanonicalKey::Ordinal(SpaceCount::ZERO),
    )
    .unwrap();
    let mut resolver = MockOwnerResolver::new();

    // Unregistered owner is Unavailable.
    assert_eq!(
        resolver.resolve(&address, PlacementEpoch::INITIAL),
        ResolveResult::Unavailable
    );

    // Registered owner without binding is Unavailable.
    resolver.register_owner(owner.clone(), rev.clone()).unwrap();
    assert_eq!(
        resolver.register_owner(owner.clone(), rev),
        Err(AddressError::OwnerAlreadyRegistered)
    );
    assert_eq!(
        resolver.resolve(&address, PlacementEpoch::INITIAL),
        ResolveResult::Unavailable
    );

    // Bind, test checked epoch overflow, unbind -> Unavailable, close -> OwnerClosed.
    let meta = PlacementMetadata::new("node-c", None).unwrap();
    resolver.bind(&address, meta.clone()).unwrap();
    resolver
        .set_epoch_for_test(&address, PlacementEpoch::new(u64::MAX))
        .unwrap();
    assert_eq!(
        resolver.relocate(&address, meta.clone()),
        Err(AddressError::EpochOverflow)
    );
    resolver.unbind(&address).unwrap();
    assert_eq!(
        resolver.resolve(&address, PlacementEpoch::INITIAL),
        ResolveResult::Unavailable
    );
    resolver.close_owner(&owner).unwrap();
    assert_eq!(
        resolver.resolve(&address, PlacementEpoch::INITIAL),
        ResolveResult::OwnerClosed
    );
    assert_eq!(
        resolver.write(&address, PlacementEpoch::INITIAL, "after-close".into()),
        Err(ResolveResult::OwnerClosed)
    );
    assert_eq!(
        resolver.bind(&address, meta),
        Err(AddressError::OwnerClosed)
    );
}
