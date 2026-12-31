use super::*;
use crate::space::{
    SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceMappingSpec, SpacePredicateExpr,
};
use crate::{Primitive, TypeTable};

fn domain(types: &mut TypeTable, id: u32, count: u64) -> SpaceRef {
    let extent = types.intern_index(IndexExpr::Literal(count));
    let axis = SpaceAxisSpec {
        def_id: DefId(id + 100),
        origin: None,
        name: Symbol(id),
        order: 0,
        ty: types.primitive(Primitive::Int),
        domain: SpaceAxisDomain::IntRange {
            start: SpaceAxisValue::Int(0),
            end: SpaceAxisValue::Int(i128::from(count)),
            inclusive: false,
            step: 1,
        },
        extent,
        requires_runtime_uniqueness_check: false,
    };
    types.register_space_domain(
        DefId(id),
        SpaceDomainSpec {
            space_def_id: DefId(id),
            type_param_names: vec![],
            axes: vec![axis],
            methods: vec![],
            predicate: SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
        },
    );
    SpaceRef::Named(DefId(id))
}

fn exact(count: Option<SpaceMemberCount>, arena: &SpaceExprArena) -> Option<SpaceCount> {
    match count {
        Some(SpaceMemberCount::Exact(id)) => arena.materialize(id, 4096),
        Some(SpaceMemberCount::UnknownPredicate) | None => None,
    }
}

#[test]
fn space_mapping_member_counts_holes_and_empty_laws() {
    let mut types = TypeTable::new();
    let three = domain(&mut types, 1, 3);
    let two = domain(&mut types, 2, 2);
    let zero = domain(&mut types, 3, 0);
    let one = domain(&mut types, 4, 1);
    let mut arena = SpaceExprArena::default();
    let mapping = |domain: SpaceRef, codomain: SpaceRef| SpaceRef::Mapping {
        domain: Box::new(domain),
        codomain: Box::new(codomain),
    };
    for (d, c, expected) in [
        (three.clone(), two.clone(), 8),
        (zero.clone(), zero.clone(), 1),
        (one.clone(), zero.clone(), 0),
        (three.clone(), one.clone(), 1),
    ] {
        assert_eq!(
            exact(
                member_count(&mapping(d, c), &mut types, &mut arena).unwrap(),
                &arena
            ),
            Some(SpaceCount::from(expected))
        );
    }
    let mut hole = types.space_domain(DefId(1)).unwrap().clone();
    hole.space_def_id = DefId(5);
    hole.predicate = SpacePredicateExpr::InList {
        value: Box::new(SpacePredicateExpr::Axis(0)),
        elements: vec![
            SpacePredicateExpr::Value(SpaceAxisValue::Int(0)),
            SpacePredicateExpr::Value(SpaceAxisValue::Int(2)),
        ],
        negated: false,
    };
    types.register_space_domain(DefId(5), hole);
    assert_eq!(
        exact(
            member_count(
                &mapping(SpaceRef::Named(DefId(5)), two),
                &mut types,
                &mut arena
            )
            .unwrap(),
            &arena
        ),
        Some(SpaceCount::from(4))
    );
}

#[test]
fn space_mapping_generic_substitution_recomputes_cardinality() {
    let mut types = TypeTable::new();
    let n = Symbol(99);
    let param = types.intern_index(IndexExpr::Param(n));
    let axis = SpaceAxisSpec {
        def_id: DefId(120),
        origin: None,
        name: Symbol(20),
        order: 0,
        ty: types.primitive(Primitive::Int),
        domain: SpaceAxisDomain::IntRange {
            start: SpaceAxisValue::Int(0),
            end: SpaceAxisValue::SizeExpr(param),
            inclusive: false,
            step: 1,
        },
        extent: param,
        requires_runtime_uniqueness_check: false,
    };
    types.register_space_domain(
        DefId(20),
        SpaceDomainSpec {
            space_def_id: DefId(20),
            type_param_names: vec![n],
            axes: vec![axis],
            methods: vec![],
            predicate: SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
        },
    );
    let bit = domain(&mut types, 21, 2);
    types.register_space_mapping(
        DefId(22),
        SpaceMappingSpec {
            alias: None,
            type_param_names: vec![n],
            domain: SpaceRef::Specialize {
                base: Box::new(SpaceRef::Named(DefId(20))),
                args: vec![AppliedArg::Size(param)],
            },
            codomain: bit,
        },
    );
    let mut arena = SpaceExprArena::default();
    let symbolic = member_count(&SpaceRef::Named(DefId(22)), &mut types, &mut arena).unwrap();
    let Some(SpaceMemberCount::Exact(id)) = symbolic else {
        panic!("expected symbolic count");
    };
    assert!(arena.render(id, 100).unwrap().contains("size#99"));
    let affine = types.intern_index(IndexExpr::Affine {
        base: param,
        offset: 1,
    });
    types.register_space_mapping(
        DefId(23),
        SpaceMappingSpec {
            alias: None,
            type_param_names: vec![n],
            domain: SpaceRef::Specialize {
                base: Box::new(SpaceRef::Named(DefId(20))),
                args: vec![AppliedArg::Size(affine)],
            },
            codomain: SpaceRef::Named(DefId(21)),
        },
    );
    let three = types.intern_index(IndexExpr::Literal(3));
    let affine_specialized = SpaceRef::Specialize {
        base: Box::new(SpaceRef::Named(DefId(23))),
        args: vec![AppliedArg::Size(three)],
    };
    assert_eq!(
        exact(
            member_count(&affine_specialized, &mut types, &mut arena).unwrap(),
            &arena
        ),
        Some(SpaceCount::from(16))
    );
    let specialized = SpaceRef::Specialize {
        base: Box::new(SpaceRef::Named(DefId(22))),
        args: vec![AppliedArg::Size(three)],
    };
    assert_eq!(
        exact(
            member_count(&specialized, &mut types, &mut arena).unwrap(),
            &arena
        ),
        Some(SpaceCount::from(8))
    );
}

#[test]
fn space_mapping_unknown_predicates_and_cycles() {
    let mut types = TypeTable::new();
    let a = domain(&mut types, 1, 3);
    let mut constrained = types.space_domain(DefId(1)).unwrap().clone();
    constrained.space_def_id = DefId(2);
    constrained.predicate = SpacePredicateExpr::Axis(0);
    types.register_space_domain(DefId(2), constrained);
    let mut arena = SpaceExprArena::default();
    assert_eq!(
        member_count(&SpaceRef::Named(DefId(2)), &mut types, &mut arena).unwrap(),
        Some(SpaceMemberCount::UnknownPredicate)
    );
    assert!(!count_at_least(&SpaceRef::Named(DefId(2)), &mut types, 1));
    let missing = SpaceRef::Refine {
        base: Box::new(a.clone()),
        span: (3, 8),
    };
    assert_eq!(
        member_count(&missing, &mut types, &mut arena).unwrap(),
        None
    );
    assert!(
        types
            .resolve_space_ref_domain_readonly(&missing)
            .unwrap()
            .is_none()
    );
    assert!(types.resolve_space_ref_domain(&missing).unwrap().is_none());
    assert!(!count_at_least(&missing, &mut types, 1));
    types.register_space_mapping(
        DefId(9),
        SpaceMappingSpec {
            alias: None,
            type_param_names: vec![],
            domain: SpaceRef::Named(DefId(9)),
            codomain: a,
        },
    );
    assert_eq!(
        member_count(&SpaceRef::Named(DefId(9)), &mut types, &mut arena),
        Err(MappingCountError::Recursion)
    );
}

#[test]
fn space_mapping_generic_inline_refinement_has_scoped_substitution() {
    use crate::space::SpacePredicateBinOp;
    let mut types = TypeTable::new();
    let inputs = domain(&mut types, 31, 3);
    let outputs = domain(&mut types, 32, 2);
    let param = types.intern_index(IndexExpr::Param(Symbol(101)));
    let predicate = SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::Lt,
        lhs: Box::new(SpacePredicateExpr::Axis(0)),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::SizeExpr(param))),
    };
    let span = (10, 20);
    types.register_space_refinement(span, predicate.clone());
    types.register_space_mapping(
        DefId(33),
        SpaceMappingSpec {
            alias: None,
            type_param_names: vec![Symbol(101)],
            domain: SpaceRef::Refine {
                base: Box::new(inputs),
                span,
            },
            codomain: outputs,
        },
    );
    types.register_space_mapping(
        DefId(34),
        SpaceMappingSpec {
            alias: Some(SpaceRef::Specialize {
                base: Box::new(SpaceRef::Named(DefId(33))),
                args: vec![AppliedArg::Size(param)],
            }),
            type_param_names: vec![Symbol(101)],
            domain: SpaceRef::Named(DefId(31)),
            codomain: SpaceRef::Named(DefId(32)),
        },
    );
    let mut arena = SpaceExprArena::default();
    assert_eq!(
        member_count(&SpaceRef::Named(DefId(33)), &mut types, &mut arena).unwrap(),
        Some(SpaceMemberCount::UnknownPredicate)
    );
    for (arg, expected) in [(0, 1), (2, 4), (3, 8)] {
        let index = types.intern_index(IndexExpr::Literal(arg));
        let reference = SpaceRef::Specialize {
            base: Box::new(SpaceRef::Named(DefId(33))),
            args: vec![AppliedArg::Size(index)],
        };
        assert_eq!(
            exact(
                member_count(&reference, &mut types, &mut arena).unwrap(),
                &arena
            ),
            Some(SpaceCount::from(expected))
        );
        let alias = SpaceRef::Specialize {
            base: Box::new(SpaceRef::Named(DefId(34))),
            args: vec![AppliedArg::Size(index)],
        };
        assert_eq!(
            exact(
                member_count(&alias, &mut types, &mut arena).unwrap(),
                &arena
            ),
            Some(SpaceCount::from(expected))
        );
        let operands = mapping_operands(&alias, &mut types).unwrap().unwrap();
        assert!(matches!(operands.domain, SpaceRef::Refine { .. }));
        assert!(operands.refinements.contains_key(&span));
        assert_eq!(types.space_refinement(span), Some(&predicate));
    }
}

#[test]
fn space_mapping_numeric_budget_distinguishes_unresolved_and_wide() {
    let mut types = TypeTable::new();
    let input = domain(&mut types, 41, 65_535);
    let over = domain(&mut types, 42, 131_072);
    let bit = domain(&mut types, 43, 2);
    let mapping = |domain: SpaceRef| SpaceRef::Mapping {
        domain: Box::new(domain),
        codomain: Box::new(bit.clone()),
    };
    assert_eq!(
        numeric_count(&mapping(input), &mut types).map(|count| count.bit_len()),
        Ok(65_536)
    );
    assert_eq!(
        numeric_count(&mapping(over), &mut types),
        Err(MappingNumericError::BudgetExceeded)
    );
    let mut symbolic = types.space_domain(DefId(41)).unwrap().clone();
    symbolic.space_def_id = DefId(44);
    symbolic.axes[0].extent = types.intern_index(IndexExpr::Param(Symbol(77)));
    types.register_space_domain(DefId(44), symbolic);
    assert_eq!(
        numeric_count(&mapping(SpaceRef::Named(DefId(44))), &mut types),
        Err(MappingNumericError::Unresolved)
    );
}

#[test]
fn refinement_reservations_are_monotonic_past_65536_and_seeded_after_restore() {
    let mut types = TypeTable::new();
    let retained = SpaceRef::Mapping {
        domain: Box::new(SpaceRef::Refine {
            base: Box::new(SpaceRef::Named(DefId(1))),
            span: (u32::MAX, u32::MAX),
        }),
        codomain: Box::new(SpaceRef::Named(DefId(2))),
    };
    types.point(retained);
    types.register_space_mapping(
        DefId(3),
        SpaceMappingSpec {
            type_param_names: vec![],
            domain: SpaceRef::Refine {
                base: Box::new(SpaceRef::Named(DefId(1))),
                span: (u32::MAX - 2, u32::MAX - 2),
            },
            codomain: SpaceRef::Named(DefId(2)),
            alias: None,
        },
    );
    assert_eq!(
        types.reserve_imported_space_refinement(),
        Some((u32::MAX - 1, u32::MAX - 1))
    );
    let mut last = None;
    for _ in 0..65536 {
        last = types.reserve_imported_space_refinement();
    }
    assert_eq!(last, Some((u32::MAX - 65538, u32::MAX - 65538)));
    let mut restored = TypeTable::from_snapshot(types.snapshot()).expect("restore");
    assert_eq!(
        restored.reserve_imported_space_refinement(),
        Some((u32::MAX - 1, u32::MAX - 1))
    );
}

#[test]
fn mapping_axis_extent_computes_exact_or_leaves_wide_unspecified() {
    let mut types = TypeTable::new();
    let worker = domain(&mut types, 51, 2);
    let slot = domain(&mut types, 52, 3);
    let bit = domain(&mut types, 53, 2);

    // Small mapping: Slot^Worker = 3^2 = 9.
    types.register_space_mapping(
        DefId(54),
        SpaceMappingSpec {
            alias: None,
            type_param_names: vec![],
            domain: worker.clone(),
            codomain: slot.clone(),
        },
    );
    // Nested output mapping: (Bit^Slot)^Worker = (2^3)^2 = 64.
    types.register_space_mapping(
        DefId(55),
        SpaceMappingSpec {
            alias: None,
            type_param_names: vec![],
            domain: worker.clone(),
            codomain: SpaceRef::Mapping {
                domain: Box::new(slot.clone()),
                codomain: Box::new(bit.clone()),
            },
        },
    );
    // Wide mapping: Bit^224 exceeds u64, stays unspecified without expanding or overflowing.
    let link = domain(&mut types, 56, 224);
    types.register_space_mapping(
        DefId(57),
        SpaceMappingSpec {
            alias: None,
            type_param_names: vec![],
            domain: link,
            codomain: bit.clone(),
        },
    );

    assert!(!is_mapping_ref(&worker, &types));
    assert!(is_mapping_ref(&SpaceRef::Named(DefId(54)), &types));
    assert!(is_mapping_ref(&SpaceRef::Named(DefId(55)), &types));
    assert!(is_mapping_ref(&SpaceRef::Named(DefId(57)), &types));
    assert!(is_mapping_ref(
        &SpaceRef::Mapping {
            domain: Box::new(worker),
            codomain: Box::new(slot),
        },
        &types
    ));

    let placement_extent = SpaceAxisDomain::Space(SpaceRef::Named(DefId(54)))
        .compute_extent(&mut types)
        .expect("placement extent");
    assert_eq!(*types.get_index(placement_extent), IndexExpr::Literal(9));

    let nested_extent = SpaceAxisDomain::Space(SpaceRef::Named(DefId(55)))
        .compute_extent(&mut types)
        .expect("nested extent");
    assert_eq!(*types.get_index(nested_extent), IndexExpr::Literal(64));

    let topology_extent = SpaceAxisDomain::Space(SpaceRef::Named(DefId(57)))
        .compute_extent(&mut types)
        .expect("topology extent");
    assert_eq!(*types.get_index(topology_extent), IndexExpr::Unspecified);
}

#[test]
fn configuration_counts_retain_mapping_extents_empty_deferred_and_cycles() {
    let mut types = TypeTable::new();
    let bit = domain(&mut types, 60, 2);
    let triple = domain(&mut types, 61, 8);
    let cell = domain(&mut types, 62, 8);
    let worker = domain(&mut types, 63, 32);
    let link = domain(&mut types, 64, 224);
    let all_pairs = domain(&mut types, 65, 1024);
    let empty = domain(&mut types, 66, 0);

    let register_map = |types: &mut TypeTable, id: u32, dom: SpaceRef, cod: SpaceRef| {
        types.register_space_mapping(
            DefId(id),
            SpaceMappingSpec {
                alias: None,
                type_param_names: vec![],
                domain: dom,
                codomain: cod,
            },
        );
        SpaceRef::Named(DefId(id))
    };
    let register_config =
        |types: &mut TypeTable, id: u32, axes: Vec<SpaceRef>, pred: SpacePredicateExpr| {
            let mut spec_axes = Vec::with_capacity(axes.len());
            for (order, source) in axes.into_iter().enumerate() {
                let axis_domain = SpaceAxisDomain::Space(source.clone());
                let extent = axis_domain.compute_extent(types).expect("axis extent");
                spec_axes.push(SpaceAxisSpec {
                    def_id: DefId(id * 10 + order as u32 + 1000),
                    origin: None,
                    name: Symbol(id * 10 + order as u32),
                    order: order as u32,
                    ty: types.point(source),
                    domain: axis_domain,
                    extent,
                    requires_runtime_uniqueness_check: false,
                });
            }
            types.register_space_domain(
                DefId(id),
                SpaceDomainSpec {
                    space_def_id: DefId(id),
                    type_param_names: vec![],
                    axes: spec_axes,
                    methods: vec![],
                    predicate: pred,
                },
            );
            SpaceRef::Named(DefId(id))
        };

    // 1. 256-rule × 256-board = 65536.
    let rule = register_map(&mut types, 70, triple, bit.clone());
    let board = register_map(&mut types, 71, cell, bit.clone());
    let automaton = register_config(
        &mut types,
        72,
        vec![rule, board],
        SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
    );
    let auto_metrics = types
        .space_domain(DefId(72))
        .unwrap()
        .metrics(&types)
        .unwrap();
    assert_eq!(auto_metrics.rank, 2);
    assert_eq!(auto_metrics.shape, vec![Some(256), Some(256)]);
    assert_eq!(auto_metrics.capacity, Some(SpaceCount::from(65_536)));
    assert_eq!(
        auto_metrics.cardinality,
        SpaceCardinality::Exact(SpaceCount::from(65_536))
    );
    let mut arena = SpaceExprArena::default();
    assert_eq!(
        exact(
            member_count(&automaton, &mut types, &mut arena).unwrap(),
            &arena
        ),
        Some(SpaceCount::from(65_536))
    );

    // 2. 32-worker × 2^224 topology = 2^229, even though shape[1] is None.
    let topology = register_map(&mut types, 73, link, bit.clone());
    let config = register_config(
        &mut types,
        74,
        vec![worker.clone(), topology.clone()],
        SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
    );
    let cfg_metrics = types
        .space_domain(DefId(74))
        .unwrap()
        .metrics(&types)
        .unwrap();
    assert_eq!(cfg_metrics.rank, 2);
    assert_eq!(cfg_metrics.shape, vec![Some(32), None]);
    assert_eq!(cfg_metrics.capacity, None);
    let expected_cfg = SpaceCount::from_magnus(handroll::Magnus::one().shl(229).unwrap()).unwrap();
    assert_eq!(
        exact(
            member_count(&config, &mut types, &mut arena).unwrap(),
            &arena
        ),
        Some(expected_cfg.clone())
    );
    assert_eq!(numeric_count(&config, &mut types), Ok(expected_cfg));
    assert!(count_at_least(&config, &mut types, 1_u128 << 64));

    // 3. Direct count_domain with wide mapping axis retains exact factored count.
    let cfg_spec = types.space_domain(DefId(74)).unwrap().clone();
    assert_eq!(
        exact(
            count_domain(&cfg_spec, &mut types, &mut arena).unwrap(),
            &arena
        ),
        Some(SpaceCount::from_magnus(handroll::Magnus::one().shl(229).unwrap()).unwrap())
    );

    // 4. Nested exponent beyond NUMERIC_COUNT_BITS stays factored without expanding.
    let big_topo = register_map(&mut types, 75, all_pairs, bit.clone());
    let hyper_topo = register_map(&mut types, 76, big_topo, bit.clone());
    let hyper_cfg = register_config(
        &mut types,
        77,
        vec![worker.clone(), hyper_topo],
        SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
    );
    let Some(SpaceMemberCount::Exact(hyper_id)) =
        member_count(&hyper_cfg, &mut types, &mut arena).unwrap()
    else {
        panic!("expected exact factored expression");
    };
    assert!(arena.is_concrete(hyper_id));
    let rendered = arena.render(hyper_id, 4096).unwrap();
    assert!(rendered.starts_with("(32 × (2 ^ "), "{rendered}");
    assert_eq!(
        numeric_count(&hyper_cfg, &mut types),
        Err(MappingNumericError::BudgetExceeded)
    );
    assert!(count_at_least(&hyper_cfg, &mut types, 1_u128 << 64));

    // 5. Empty operands: 2^0 = 1, 0^32 = 0, and 0 × 2^224 = 0.
    let empty_map = register_map(&mut types, 78, empty.clone(), bit.clone());
    let no_map = register_map(&mut types, 79, worker.clone(), empty.clone());
    let with_empty_map = register_config(
        &mut types,
        80,
        vec![worker.clone(), empty_map],
        SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
    );
    let with_no_map = register_config(
        &mut types,
        81,
        vec![worker.clone(), no_map],
        SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
    );
    let with_empty_topo = register_config(
        &mut types,
        82,
        vec![empty.clone(), topology.clone()],
        SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
    );
    assert_eq!(
        numeric_count(&with_empty_map, &mut types),
        Ok(SpaceCount::from(32))
    );
    assert_eq!(
        numeric_count(&with_no_map, &mut types),
        Ok(SpaceCount::ZERO)
    );
    assert_eq!(
        numeric_count(&with_empty_topo, &mut types),
        Ok(SpaceCount::ZERO)
    );

    // 6. Deferred filtered counts stay deferred (both outer filter and inner mapping filter).
    let filtered_cfg = register_config(
        &mut types,
        83,
        vec![worker.clone(), topology.clone()],
        SpacePredicateExpr::Axis(0),
    );
    assert_eq!(
        member_count(&filtered_cfg, &mut types, &mut arena).unwrap(),
        Some(SpaceMemberCount::UnknownPredicate)
    );
    assert_eq!(
        numeric_count(&filtered_cfg, &mut types),
        Err(MappingNumericError::DeferredPredicate)
    );
    let mut deferred_inner = types.space_domain(DefId(65)).unwrap().clone();
    deferred_inner.space_def_id = DefId(84);
    deferred_inner.predicate = SpacePredicateExpr::Axis(0);
    types.register_space_domain(DefId(84), deferred_inner);
    let deferred_map = register_map(&mut types, 85, SpaceRef::Named(DefId(84)), bit.clone());
    let with_deferred_map = register_config(
        &mut types,
        86,
        vec![worker, deferred_map.clone()],
        SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
    );
    assert_eq!(
        member_count(&with_deferred_map, &mut types, &mut arena).unwrap(),
        Some(SpaceMemberCount::UnknownPredicate)
    );
    let empty_with_deferred_map = register_config(
        &mut types,
        87,
        vec![empty, deferred_map],
        SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
    );
    assert_eq!(
        member_count(&empty_with_deferred_map, &mut types, &mut arena).unwrap(),
        Some(SpaceMemberCount::UnknownPredicate)
    );

    // 7. Mixed ordinary/mapping cycles report Recursion cleanly without hanging.
    let cyc_map = register_map(&mut types, 88, SpaceRef::Named(DefId(89)), bit);
    let cyc_space = register_config(
        &mut types,
        89,
        vec![cyc_map],
        SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
    );
    assert_eq!(
        member_count(&cyc_space, &mut types, &mut arena),
        Err(MappingCountError::Recursion)
    );

    // 8. Diamond DAG of wide mapping-backed spaces stays memoized and fast.
    let mut prev = topology;
    for step in 0..20_u32 {
        prev = register_config(
            &mut types,
            200 + step,
            vec![prev.clone(), prev],
            SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
        );
    }
    let Some(SpaceMemberCount::Exact(diamond_id)) =
        member_count(&prev, &mut types, &mut arena).unwrap()
    else {
        panic!("expected exact diamond DAG count");
    };
    assert!(arena.is_concrete(diamond_id));
    assert!(arena.proves_at_least(diamond_id, 1_u128 << 64));
}

#[test]
fn relation_operands_and_member_counts_preserve_order_and_budget() {
    let mut types = TypeTable::new();
    let three = domain(&mut types, 301, 3);
    let two = domain(&mut types, 302, 2);
    let zero = domain(&mut types, 303, 0);
    let big = domain(&mut types, 304, 5000);
    let rel_3x2 = SpaceRef::Relation {
        left: Box::new(three.clone()),
        right: Box::new(two.clone()),
    };
    types.register_space_relation(DefId(310), rel_3x2.clone());
    types.register_space_relation(DefId(311), SpaceRef::Named(DefId(310)));

    // Ordered endpoint resolution follows named relation aliases and rejects non-relations.
    let ops = relation_operands(&SpaceRef::Named(DefId(311)), &mut types)
        .unwrap()
        .expect("relation alias resolves");
    assert_eq!(ops.left, three);
    assert_eq!(ops.right, two);
    assert!(ops.refinements.is_empty());

    let map_over_rel = SpaceRef::Mapping {
        domain: Box::new(two.clone()),
        codomain: Box::new(rel_3x2.clone()),
    };
    assert!(
        relation_operands(&map_over_rel, &mut types)
            .unwrap()
            .is_none()
    );
    assert!(relation_operands(&three, &mut types).unwrap().is_none());

    // Exact 3 × 2 relation count = 2^6 = 64.
    let mut arena = SpaceExprArena::default();
    assert_eq!(
        exact(
            member_count(&SpaceRef::Named(DefId(311)), &mut types, &mut arena).unwrap(),
            &arena
        ),
        Some(SpaceCount::from(64))
    );

    // Filtered self-relation over 2 admitted members = 2^(2×2) = 16.
    let mut filtered = types.space_domain(DefId(301)).unwrap().clone();
    filtered.space_def_id = DefId(312);
    filtered.predicate = SpacePredicateExpr::InList {
        value: Box::new(SpacePredicateExpr::Axis(0)),
        elements: vec![
            SpacePredicateExpr::Value(SpaceAxisValue::Int(0)),
            SpacePredicateExpr::Value(SpaceAxisValue::Int(2)),
        ],
        negated: false,
    };
    types.register_space_domain(DefId(312), filtered);
    let filtered_self = SpaceRef::Relation {
        left: Box::new(SpaceRef::Named(DefId(312))),
        right: Box::new(SpaceRef::Named(DefId(312))),
    };
    assert_eq!(
        exact(
            member_count(&filtered_self, &mut types, &mut arena).unwrap(),
            &arena
        ),
        Some(SpaceCount::from(16))
    );

    // Either side empty yields 1 even when the other side has a deferred predicate or huge count.
    let mut deferred = types.space_domain(DefId(301)).unwrap().clone();
    deferred.space_def_id = DefId(313);
    deferred.predicate = SpacePredicateExpr::Axis(0);
    types.register_space_domain(DefId(313), deferred);
    let huge_map = SpaceRef::Mapping {
        domain: Box::new(big),
        codomain: Box::new(two.clone()),
    };
    for (left, right) in [
        (zero.clone(), SpaceRef::Named(DefId(313))),
        (SpaceRef::Named(DefId(313)), zero.clone()),
        (zero.clone(), huge_map.clone()),
        (huge_map.clone(), zero),
    ] {
        let rel = SpaceRef::Relation {
            left: Box::new(left),
            right: Box::new(right),
        };
        assert_eq!(
            exact(member_count(&rel, &mut types, &mut arena).unwrap(), &arena),
            Some(SpaceCount::ONE)
        );
    }

    // Huge relation counts remain factored and refuse numeric materialization.
    let huge_rel = SpaceRef::Relation {
        left: Box::new(huge_map.clone()),
        right: Box::new(huge_map),
    };
    let Some(SpaceMemberCount::Exact(huge_id)) =
        member_count(&huge_rel, &mut types, &mut arena).unwrap()
    else {
        panic!("expected exact factored huge relation count");
    };
    assert_eq!(
        arena.render(huge_id, 128).unwrap(),
        "(2 ^ ((2 ^ 5000) × (2 ^ 5000)))"
    );
    assert_eq!(
        numeric_count(&huge_rel, &mut types),
        Err(MappingNumericError::BudgetExceeded)
    );

    // Mapping over a relation counts as 2^(64 × ...): Bit → (3×2) = 64^2 = 4096.
    let rel_codomain = SpaceRef::Mapping {
        domain: Box::new(two),
        codomain: Box::new(rel_3x2),
    };
    assert_eq!(
        exact(
            member_count(&rel_codomain, &mut types, &mut arena).unwrap(),
            &arena
        ),
        Some(SpaceCount::from(4096))
    );

    // Cyclic relation aliases report Recursion cleanly.
    types.register_space_relation(DefId(314), SpaceRef::Named(DefId(315)));
    types.register_space_relation(DefId(315), SpaceRef::Named(DefId(314)));
    assert_eq!(
        relation_operands(&SpaceRef::Named(DefId(314)), &mut types).unwrap_err(),
        MappingCountError::Recursion
    );
    assert_eq!(
        member_count(&SpaceRef::Named(DefId(314)), &mut types, &mut arena),
        Err(MappingCountError::Recursion)
    );

    // Direct relation classification excludes mappings over relations and cycles.
    assert!(is_direct_relation_ref(&SpaceRef::Named(DefId(310)), &types));
    assert!(is_direct_relation_ref(&SpaceRef::Named(DefId(311)), &types));
    assert!(!is_direct_relation_ref(&rel_codomain, &types));
    assert!(!is_direct_relation_ref(
        &SpaceRef::Named(DefId(314)),
        &types
    ));
    assert!(!is_direct_relation_ref(&three, &types));
    assert!(!is_mapping_ref(&SpaceRef::Named(DefId(310)), &types));
}
