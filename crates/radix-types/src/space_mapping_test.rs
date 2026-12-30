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
