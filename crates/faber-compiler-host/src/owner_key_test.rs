use super::*;
use radix_lexer::Symbol;
use radix_types::space::{SpaceAxisDomain, SpaceAxisSpec, SpacePredicateBinOp, SpacePredicateExpr};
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

#[derive(Debug, PartialEq, Eq)]
struct FixtureInstance {
    id: u64,
    coord: i128,
}

fn fixture_with_holes() -> (TypeTable, SpaceRef, SpaceRef, SpaceRef) {
    let mut types = TypeTable::new();
    let extent = types.intern_index(IndexExpr::Literal(6));
    let axis = SpaceAxisSpec {
        def_id: DefId(10),
        origin: None,
        name: Symbol(1),
        order: 0,
        ty: types.primitive(Primitive::Int),
        domain: SpaceAxisDomain::Values((0..6).map(SpaceAxisValue::Int).collect()),
        extent,
        requires_runtime_uniqueness_check: false,
    };
    // Admit [0, 2, 3, 5]; holes at 1 and 4.
    let spec = SpaceDomainSpec {
        space_def_id: DefId(1),
        type_param_names: vec![],
        axes: vec![axis],
        methods: vec![],
        predicate: SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::And,
            lhs: Box::new(SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::NotEq,
                lhs: Box::new(SpacePredicateExpr::Axis(0)),
                rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(1))),
            }),
            rhs: Box::new(SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::NotEq,
                lhs: Box::new(SpacePredicateExpr::Axis(0)),
                rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(4))),
            }),
        },
    };
    types.register_space_domain(DefId(1), spec);
    let parent = SpaceRef::Named(DefId(1));
    let subset = SpaceRef::Refine {
        base: Box::new(parent.clone()),
        span: (10, 11),
    };
    types.register_space_refinement(
        (10, 11),
        SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::Eq,
            lhs: Box::new(SpacePredicateExpr::Axis(0)),
            rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(3))),
        },
    );
    let mut empty_spec = types
        .resolve_space_ref_domain_readonly(&parent)
        .unwrap()
        .unwrap();
    empty_spec.space_def_id = DefId(2);
    empty_spec.axes[0].def_id = DefId(20);
    empty_spec.predicate = SpacePredicateExpr::bool(false);
    types.register_space_domain(DefId(2), empty_spec);
    (types, parent, subset, SpaceRef::Named(DefId(2)))
}

fn zero_axis_fixture() -> (TypeTable, SpaceRef) {
    let mut types = TypeTable::new();
    let extent = types.intern_index(IndexExpr::Literal(0));
    let axis = SpaceAxisSpec {
        def_id: DefId(30),
        origin: None,
        name: Symbol(1),
        order: 0,
        ty: types.primitive(Primitive::Int),
        domain: SpaceAxisDomain::Values(vec![]),
        extent,
        requires_runtime_uniqueness_check: false,
    };
    let spec = SpaceDomainSpec {
        space_def_id: DefId(3),
        type_param_names: vec![],
        axes: vec![axis],
        methods: vec![],
        predicate: SpacePredicateExpr::bool(true),
    };
    types.register_space_domain(DefId(3), spec);
    (types, SpaceRef::Named(DefId(3)))
}

fn grid_with_holes_fixture() -> (TypeTable, SpaceRef) {
    let mut types = TypeTable::new();
    let team_extent = types.intern_index(IndexExpr::Literal(2));
    let slot_extent = types.intern_index(IndexExpr::Literal(3));
    let team = SpaceAxisSpec {
        def_id: DefId(40),
        origin: None,
        name: Symbol(1),
        order: 0,
        ty: types.primitive(Primitive::Int),
        domain: SpaceAxisDomain::Values((0..2).map(SpaceAxisValue::Int).collect()),
        extent: team_extent,
        requires_runtime_uniqueness_check: false,
    };
    let slot = SpaceAxisSpec {
        def_id: DefId(41),
        origin: None,
        name: Symbol(2),
        order: 1,
        ty: types.primitive(Primitive::Int),
        domain: SpaceAxisDomain::Values((0..3).map(SpaceAxisValue::Int).collect()),
        extent: slot_extent,
        requires_runtime_uniqueness_check: false,
    };
    // Admit (0,1), (0,2), (1,0), (1,2); holes at (0,0) and (1,1).
    let spec = SpaceDomainSpec {
        space_def_id: DefId(4),
        type_param_names: vec![],
        axes: vec![team, slot],
        methods: vec![],
        predicate: SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::NotEq,
            lhs: Box::new(SpacePredicateExpr::Axis(0)),
            rhs: Box::new(SpacePredicateExpr::Axis(1)),
        },
    };
    types.register_space_domain(DefId(4), spec);
    (types, SpaceRef::Named(DefId(4)))
}

fn int_coord(coords: &[SpaceAxisValue]) -> i128 {
    match coords {
        [SpaceAxisValue::Int(v)] => *v,
        _ => panic!("expected single int coordinate"),
    }
}

#[test]
fn eager_owner_creates_in_domain_order_and_reuses_entries() {
    let (types, parent, subset, _) = fixture_with_holes();
    let domain = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    // Domain inspection performs zero factory calls.
    assert_eq!(domain.len().unwrap(), SpaceCount::from(4_u128));

    let mut created = Vec::new();
    let mut destroyed = Vec::new();
    let mut next_id = 0_u64;
    let owner = EagerOwner::init(
        domain,
        |key, coords| {
            let coord = int_coord(coords);
            created.push((key.ordinal().clone(), coord));
            let id = next_id;
            next_id += 1;
            Ok::<_, ()>(FixtureInstance { id, coord })
        },
        |key, instance| {
            destroyed.push((key.ordinal().clone(), instance.coord));
            Ok::<(), ()>(())
        },
    )
    .unwrap();

    assert_eq!(
        created,
        vec![
            (SpaceCount::from(0_u128), 0),
            (SpaceCount::from(1_u128), 2),
            (SpaceCount::from(2_u128), 3),
            (SpaceCount::from(3_u128), 5),
        ]
    );
    assert!(destroyed.is_empty());
    assert_eq!(owner.len(), 4);
    assert!(!owner.is_empty());

    // Repeated endpoint resolutions (including via proven subset) return the exact same instance.
    let key_parent = owner.key(&parent, &[SpaceAxisValue::Int(3)]).unwrap();
    let key_subset = owner.key(&subset, &[SpaceAxisValue::Int(3)]).unwrap();
    assert_eq!(key_parent, key_subset);
    assert_eq!(key_parent.ordinal(), &SpaceCount::from(2_u128));

    let first = owner.get(&key_parent).unwrap();
    let second = owner.get(&key_subset).unwrap();
    let third = owner.get(&key_parent).unwrap();
    assert!(std::ptr::eq(first, second));
    assert!(std::ptr::eq(second, third));
    assert_eq!(first, &FixtureInstance { id: 2, coord: 3 });

    // Holes and out-of-range ordinals are rejected.
    assert_eq!(
        owner.key(&parent, &[SpaceAxisValue::Int(1)]),
        Err(OwnerKeyError::InvalidPoint)
    );
    assert_eq!(
        owner.key(&parent, &[SpaceAxisValue::Int(4)]),
        Err(OwnerKeyError::InvalidPoint)
    );

    // An independent second owner gets its own isolated namespace and instances.
    let domain_b = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let mut created_b = 0_usize;
    let owner_b = EagerOwner::init(
        domain_b,
        |_key, coords| {
            created_b += 1;
            Ok::<_, ()>(FixtureInstance {
                id: 100 + created_b as u64,
                coord: int_coord(coords),
            })
        },
        |_key, _inst| Ok::<(), ()>(()),
    )
    .unwrap();
    assert_eq!(created_b, 4);
    assert_eq!(owner_b.get(&key_parent), Err(OwnerKeyError::DomainMismatch));
    let key_b = owner_b.key(&parent, &[SpaceAxisValue::Int(3)]).unwrap();
    assert_eq!(owner.get(&key_b), Err(OwnerKeyError::DomainMismatch));
    assert_eq!(owner_b.get(&key_b).unwrap().id, 103);
}

#[test]
fn eager_owner_zero_members_skips_factory() {
    let (types, _, _, empty_filtered) = fixture_with_holes();
    let mut calls = 0_usize;
    let domain = OwnerDomain::new(&types, empty_filtered.clone(), 16).unwrap();
    let owner = EagerOwner::init(
        domain,
        |_key, _coords| {
            calls += 1;
            Ok::<_, ()>(())
        },
        |_key, _inst| Ok::<(), ()>(()),
    )
    .unwrap();
    assert_eq!(calls, 0);
    assert_eq!(owner.len(), 0);
    assert!(owner.is_empty());
    assert_eq!(
        owner.key(&empty_filtered, &[SpaceAxisValue::Int(0)]),
        Err(OwnerKeyError::InvalidPoint)
    );

    let (zero_types, zero_axis) = zero_axis_fixture();
    let mut zero_calls = 0_usize;
    let zero_domain = OwnerDomain::new(&zero_types, zero_axis, 16).unwrap();
    let zero_owner = EagerOwner::init(
        zero_domain,
        |_key, _coords| {
            zero_calls += 1;
            Ok::<_, ()>(())
        },
        |_key, _inst| Ok::<(), ()>(()),
    )
    .unwrap();
    assert_eq!(zero_calls, 0);
    assert_eq!(zero_owner.len(), 0);
    assert!(zero_owner.is_empty());
}

#[test]
fn eager_owner_rolls_back_lifo_on_third_key_failure_preserving_cleanup_errors() {
    let (types, parent, _, _) = fixture_with_holes();
    let domain = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let third_key = domain.key(&parent, &[SpaceAxisValue::Int(3)]).unwrap();
    let second_key = domain.key(&parent, &[SpaceAxisValue::Int(2)]).unwrap();
    let first_key = domain.key(&parent, &[SpaceAxisValue::Int(0)]).unwrap();

    let mut created = Vec::new();
    let mut destroyed = Vec::new();
    let result = EagerOwner::init(
        domain,
        |key, coords| {
            let coord = int_coord(coords);
            created.push((key.ordinal().clone(), coord));
            if key.ordinal() == &SpaceCount::from(2_u128) {
                return Err("boom-at-third");
            }
            Ok(FixtureInstance {
                id: created.len() as u64,
                coord,
            })
        },
        |key, instance| {
            destroyed.push((key.ordinal().clone(), instance.coord));
            if instance.coord == 2 {
                return Err("cleanup-failed-second");
            }
            if instance.coord == 0 {
                return Err("cleanup-failed-first");
            }
            Ok(())
        },
    );

    // Creation attempted strictly in domain order, skipping hole 1, stopping at 3rd admitted key (coord 3).
    assert_eq!(
        created,
        vec![
            (SpaceCount::from(0_u128), 0),
            (SpaceCount::from(1_u128), 2),
            (SpaceCount::from(2_u128), 3),
        ]
    );
    // Cleanup ran in strict LIFO reverse creation order for every earlier ready entry despite errors.
    assert_eq!(
        destroyed,
        vec![(SpaceCount::from(1_u128), 2), (SpaceCount::from(0_u128), 0),]
    );
    // Failed construction returns no partial owner and preserves exact failed key, cause, and cleanup errors.
    assert_eq!(
        result.err(),
        Some(EagerInitError::InitFailed {
            failed_key: third_key,
            cause: "boom-at-third",
            rollback_errors: vec![
                RollbackError {
                    key: second_key,
                    error: "cleanup-failed-second",
                },
                RollbackError {
                    key: first_key,
                    error: "cleanup-failed-first",
                },
            ],
        })
    );
}

#[test]
fn eager_owner_refuses_unaffordable_domain_before_factory() {
    let (types, parent, _, _) = fixture_with_holes();
    let domain = OwnerDomain::new(&types, parent, 3).unwrap();
    let mut calls = 0_usize;
    let result = EagerOwner::init(
        domain,
        |_key, _coords| {
            calls += 1;
            Ok::<_, ()>(())
        },
        |_key, _inst| Ok::<(), ()>(()),
    );
    assert_eq!(calls, 0);
    assert_eq!(
        result.err(),
        Some(EagerInitError::Domain(OwnerKeyError::Unaffordable))
    );

    // Unfiltered domain where cardinality is exact (6) but exceeds budget (3).
    let mut uf_types = TypeTable::new();
    let extent = uf_types.intern_index(IndexExpr::Literal(6));
    uf_types.register_space_domain(
        DefId(5),
        SpaceDomainSpec {
            space_def_id: DefId(5),
            type_param_names: vec![],
            axes: vec![SpaceAxisSpec {
                def_id: DefId(50),
                origin: None,
                name: Symbol(1),
                order: 0,
                ty: uf_types.primitive(Primitive::Int),
                domain: SpaceAxisDomain::Values((0..6).map(SpaceAxisValue::Int).collect()),
                extent,
                requires_runtime_uniqueness_check: false,
            }],
            methods: vec![],
            predicate: SpacePredicateExpr::bool(true),
        },
    );
    let uf_domain = OwnerDomain::new(&uf_types, SpaceRef::Named(DefId(5)), 3).unwrap();
    assert_eq!(uf_domain.len().unwrap(), SpaceCount::from(6_u128));
    let mut uf_calls = 0_usize;
    let uf_result = EagerOwner::init(
        uf_domain,
        |_key, _coords| {
            uf_calls += 1;
            Ok::<_, ()>(())
        },
        |_key, _inst| Ok::<(), ()>(()),
    );
    assert_eq!(uf_calls, 0);
    assert_eq!(
        uf_result.err(),
        Some(EagerInitError::Domain(OwnerKeyError::Unaffordable))
    );
}

#[test]
fn eager_owner_grid_with_holes_rolls_back_in_row_major_reverse_order() {
    let (types, grid) = grid_with_holes_fixture();
    let domain = OwnerDomain::new(&types, grid.clone(), 16).unwrap();
    assert_eq!(domain.len().unwrap(), SpaceCount::from(4_u128));

    let mut created = Vec::new();
    let mut destroyed = Vec::new();
    let result = EagerOwner::init(
        domain,
        |key, coords| {
            let pair = match coords {
                [SpaceAxisValue::Int(t), SpaceAxisValue::Int(s)] => (*t, *s),
                _ => panic!("expected 2D int coordinates"),
            };
            created.push((key.ordinal().clone(), pair));
            if key.ordinal() == &SpaceCount::from(2_u128) {
                return Err("grid-fail");
            }
            Ok(pair)
        },
        |key, pair| {
            destroyed.push((key.ordinal().clone(), pair));
            Ok::<(), ()>(())
        },
    );

    assert_eq!(
        created,
        vec![
            (SpaceCount::from(0_u128), (0, 1)),
            (SpaceCount::from(1_u128), (0, 2)),
            (SpaceCount::from(2_u128), (1, 0)),
        ]
    );
    assert_eq!(
        destroyed,
        vec![
            (SpaceCount::from(1_u128), (0, 2)),
            (SpaceCount::from(0_u128), (0, 1)),
        ]
    );
    assert!(matches!(
        result,
        Err(EagerInitError::InitFailed {
            cause: "grid-fail",
            rollback_errors,
            ..
        }) if rollback_errors.is_empty()
    ));
}
