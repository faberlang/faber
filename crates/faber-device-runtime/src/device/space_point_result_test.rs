use super::*;
use radix::module::lexer::Symbol;
use radix_types::{
    DefId, IndexExpr, SpaceAxisDomain, SpaceAxisSpec, SpacePredicateBinOp, SpacePredicateExpr,
    SpacePredicateProjectionStep,
};

fn sample() -> (SpaceDomainSpec, TypeTable, Interner) {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let signed = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let unsigned = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let axes = [
        (signed, "signed_axis", vec![-5, 7]),
        (unsigned, "unsigned_axis", vec![3, i128::from(u64::MAX)]),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, (ty, name, values))| {
        let extent = types.intern_index(IndexExpr::Literal(values.len() as u64));
        SpaceAxisSpec {
            def_id: DefId(100 + index as u32),
            origin: None,
            name: interner.intern(name),
            order: index as u32,
            ty,
            domain: SpaceAxisDomain::Values(values.into_iter().map(SpaceAxisValue::Int).collect()),
            extent,
            requires_runtime_uniqueness_check: false,
        }
    })
    .collect();
    let axis_equal = |axis, value| SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::Eq,
        lhs: Box::new(SpacePredicateExpr::Axis(axis)),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(value))),
    };
    let predicate =
        SpacePredicateExpr::not(SpacePredicateExpr::and(axis_equal(0, 7), axis_equal(1, 3)));
    (
        SpaceDomainSpec {
            space_def_id: DefId(1),
            type_param_names: Vec::new(),
            axes,
            methods: Vec::new(),
            predicate,
        },
        types,
        interner,
    )
}

fn nested_link_sample(
    constrain_outer: bool,
) -> (SpaceDomainSpec, SpaceRef, SpaceRef, TypeTable, Interner) {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let id_name = interner.intern("id");
    let worker_id = DefId(10);
    let worker_ref = SpaceRef::Named(worker_id);
    let worker_extent = types.intern_index(IndexExpr::Literal(3));
    let worker_spec = SpaceDomainSpec {
        space_def_id: worker_id,
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(100),
            origin: None,
            name: id_name,
            order: 0,
            ty: u32_ty,
            domain: SpaceAxisDomain::Values(vec![
                SpaceAxisValue::Int(0),
                SpaceAxisValue::Int(1),
                SpaceAxisValue::Int(2),
            ]),
            extent: worker_extent,
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::not(SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::Eq,
            lhs: Box::new(SpacePredicateExpr::Axis(0)),
            rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(1))),
        }),
    };
    types.register_space_domain(worker_id, worker_spec);

    let worker_point_ty = types.intern(Type::Point(worker_ref.clone()));
    let link_id = DefId(20);
    let link_ref = SpaceRef::Named(link_id);
    let compact_extent = types.intern_index(IndexExpr::Literal(2));
    let predicate = if constrain_outer {
        SpacePredicateExpr::not(SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::Eq,
            lhs: Box::new(SpacePredicateExpr::Projection {
                axis: 0,
                steps: vec![SpacePredicateProjectionStep::Axis {
                    order: 0,
                    name: id_name,
                }],
                ty: u32_ty,
            }),
            rhs: Box::new(SpacePredicateExpr::Projection {
                axis: 1,
                steps: vec![SpacePredicateProjectionStep::Axis {
                    order: 0,
                    name: id_name,
                }],
                ty: u32_ty,
            }),
        })
    } else {
        SpacePredicateExpr::bool(true)
    };
    let link_spec = SpaceDomainSpec {
        space_def_id: link_id,
        type_param_names: Vec::new(),
        axes: vec![
            SpaceAxisSpec {
                def_id: DefId(200),
                origin: None,
                name: interner.intern("sender"),
                order: 0,
                ty: worker_point_ty,
                domain: SpaceAxisDomain::Space(worker_ref.clone()),
                extent: compact_extent,
                requires_runtime_uniqueness_check: false,
            },
            SpaceAxisSpec {
                def_id: DefId(201),
                origin: None,
                name: interner.intern("receiver"),
                order: 1,
                ty: worker_point_ty,
                domain: SpaceAxisDomain::Space(worker_ref.clone()),
                extent: compact_extent,
                requires_runtime_uniqueness_check: false,
            },
        ],
        methods: Vec::new(),
        predicate,
    };
    types.register_space_domain(link_id, link_spec.clone());
    (link_spec, link_ref, worker_ref, types, interner)
}

#[test]
fn winning_dense_position_decodes_nonconsecutive_mixed_signedness_axes() {
    let (spec, types, interner) = sample();
    assert_eq!(
        reconstruct_space_point(&spec, &types, &interner, 0),
        Ok(Value::Tuple(vec![Value::Int(-5), Value::UInt(3)]))
    );
    assert_eq!(
        reconstruct_space_point(&spec, &types, &interner, 1),
        Ok(Value::Tuple(vec![Value::Int(-5), Value::UInt(u64::MAX)]))
    );
    assert_eq!(
        reconstruct_space_point(&spec, &types, &interner, 3),
        Ok(Value::Tuple(vec![Value::Int(7), Value::UInt(u64::MAX)]))
    );
}

#[test]
fn rejects_holes_out_of_range_and_symbolic_domains() {
    let (mut spec, mut types, interner) = sample();
    assert_eq!(
        reconstruct_space_point(&spec, &types, &interner, 2),
        Err(SpacePointResultError::Excluded)
    );
    assert!(matches!(
        reconstruct_space_point(&spec, &types, &interner, 4),
        Err(SpacePointResultError::Decode(_))
    ));
    spec.axes[0].extent = types.intern_index(IndexExpr::Param(Symbol(0)));
    assert!(matches!(
        reconstruct_space_point(&spec, &types, &interner, 0),
        Err(SpacePointResultError::Decode(
            SpaceDecodeError::SymbolicDomain
        ))
    ));
}

#[test]
fn rejects_unsupported_or_unrepresentable_axis_carriers() {
    let (mut spec, mut types, interner) = sample();
    spec.axes[0].ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    assert_eq!(
        reconstruct_space_point(&spec, &types, &interner, 0),
        Err(SpacePointResultError::UnsupportedAxis { index: 0 })
    );
    spec.axes[0].ty = types.primitive(Primitive::String);
    assert_eq!(
        reconstruct_space_point(&spec, &types, &interner, 0),
        Err(SpacePointResultError::UnsupportedAxis { index: 0 })
    );
}

#[test]
fn nested_filtered_inner_domain_preserves_compact_order_and_inner_positions() {
    let (link_spec, link_ref, worker_ref, types, _interner) = nested_link_sample(false);
    let result = VirtualPointResult::new_for_space(&link_spec, link_ref.clone(), &types)
        .expect("nested virtual point result");
    let codec = link_spec.coordinate_codec(&types).expect("host codec");
    assert!(result.matches_extents(&[2, 2]));
    assert!(!result.matches_extents(&[3, 3]));
    assert_eq!(
        result.reconstruct_checked(&[3, 3], 0),
        Err(SpacePointResultError::ExtentMismatch {
            expected: vec![3, 3],
            actual: vec![2, 2],
        })
    );
    let expected = [
        (0_u128, [0, 0], [Some(0), Some(0)], 0_u64, 0_u64),
        (1, [0, 1], [Some(0), Some(2)], 0, 2),
        (2, [1, 0], [Some(2), Some(0)], 2, 0),
        (3, [1, 1], [Some(2), Some(2)], 2, 2),
    ];
    for (pos, outer_idx, inner_pos, s_id, r_id) in expected {
        let host = codec
            .decode_position(DensePosition(pos))
            .expect("host decode");
        assert!(host.is_member);
        let decoded = result.reconstruct_detailed(pos).expect("reconstruct");
        assert_eq!(decoded.outer_indices, outer_idx);
        assert_eq!(decoded.inner_positions, inner_pos);
        assert_eq!(decoded.point.space, link_ref);
        assert_eq!(decoded.point.coordinates, host.coordinates);
        assert_eq!(
            decoded.point.coordinates,
            vec![
                SpaceAxisValue::Point(SpacePointValue {
                    space: worker_ref.clone(),
                    coordinates: vec![SpaceAxisValue::Int(i128::from(s_id))],
                }),
                SpaceAxisValue::Point(SpacePointValue {
                    space: worker_ref.clone(),
                    coordinates: vec![SpaceAxisValue::Int(i128::from(r_id))],
                }),
            ]
        );
        assert_eq!(
            decoded.value,
            Value::Tuple(vec![
                Value::Tuple(vec![Value::Int(s_id as i64)]),
                Value::Tuple(vec![Value::Int(r_id as i64)]),
            ])
        );
    }
    assert!(matches!(
        result.reconstruct(4),
        Err(SpacePointResultError::Decode(_))
    ));
}

#[test]
fn nested_outer_filter_excludes_holes_and_preserves_first_admitted_winner() {
    let (link_spec, link_ref, _worker_ref, types, _interner) = nested_link_sample(true);
    let result = VirtualPointResult::new_for_space(&link_spec, link_ref, &types)
        .expect("constrained nested virtual point result");
    assert_eq!(result.reconstruct(0), Err(SpacePointResultError::Excluded));
    assert_eq!(result.reconstruct(3), Err(SpacePointResultError::Excluded));
    assert_eq!(
        result.reconstruct_checked(&[2, 2], 1),
        Ok(Value::Tuple(vec![
            Value::Tuple(vec![Value::Int(0)]),
            Value::Tuple(vec![Value::Int(2)]),
        ]))
    );
    assert_eq!(
        result.reconstruct_checked(&[2, 2], 2),
        Ok(Value::Tuple(vec![
            Value::Tuple(vec![Value::Int(2)]),
            Value::Tuple(vec![Value::Int(0)]),
        ]))
    );
}

#[test]
fn nested_ruling5_widened_axis_preserves_declared_type_and_rejects_narrow_axis() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let id_name = interner.intern("id");
    let worker_id = DefId(30);
    let senior_id = DefId(31);
    let worker_ref = SpaceRef::Named(worker_id);
    let senior_ref = SpaceRef::Named(senior_id);
    let worker_extent = types.intern_index(IndexExpr::Literal(4));
    let worker_spec = SpaceDomainSpec {
        space_def_id: worker_id,
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(300),
            origin: None,
            name: id_name,
            order: 0,
            ty: u32_ty,
            domain: SpaceAxisDomain::IntRange {
                start: SpaceAxisValue::Int(0),
                end: SpaceAxisValue::Int(4),
                inclusive: false,
                step: 1,
            },
            extent: worker_extent,
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    let mut senior_spec = worker_spec.clone();
    senior_spec.space_def_id = senior_id;
    senior_spec.predicate = SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::GtEq,
        lhs: Box::new(SpacePredicateExpr::Axis(0)),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(2))),
    };
    types.register_space_domain(worker_id, worker_spec);
    types.register_space_domain(senior_id, senior_spec);

    let worker_point_ty = types.intern(Type::Point(worker_ref.clone()));
    let senior_point_ty = types.intern(Type::Point(senior_ref.clone()));
    let senior_extent = types.intern_index(IndexExpr::Literal(2));

    let widened = SpaceDomainSpec {
        space_def_id: DefId(32),
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(320),
            origin: None,
            name: interner.intern("supervisor"),
            order: 0,
            ty: worker_point_ty,
            domain: SpaceAxisDomain::Space(senior_ref.clone()),
            extent: senior_extent,
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    let ok = VirtualPointResult::new_for_space(&widened, SpaceRef::Named(DefId(32)), &types)
        .expect("widened axis type must succeed");
    let first = ok.reconstruct_detailed(0).expect("first senior");
    assert_eq!(first.inner_positions, vec![Some(2)]);
    assert_eq!(
        first.point.coordinates,
        vec![SpaceAxisValue::Point(SpacePointValue {
            space: worker_ref.clone(),
            coordinates: vec![SpaceAxisValue::Int(2)],
        })]
    );
    assert_eq!(
        first.value,
        Value::Tuple(vec![Value::Tuple(vec![Value::Int(2)])])
    );

    let narrowed = SpaceDomainSpec {
        space_def_id: DefId(33),
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(330),
            origin: None,
            name: interner.intern("bad"),
            order: 0,
            ty: senior_point_ty,
            domain: SpaceAxisDomain::Space(worker_ref),
            extent: worker_extent,
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    assert_eq!(
        VirtualPointResult::new(&narrowed, &types).unwrap_err(),
        SpacePointResultError::UnsupportedAxis { index: 0 }
    );
}

#[test]
fn nested_rejects_empty_mapping_cyclic_symbolic_oversized_and_unknown_carriers() {
    // Empty filtered inner domain produces extent 0 and refuses reconstruction.
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let empty_id = DefId(40);
    let empty_ref = SpaceRef::Named(empty_id);
    let extent_two = types.intern_index(IndexExpr::Literal(2));
    types.register_space_domain(
        empty_id,
        SpaceDomainSpec {
            space_def_id: empty_id,
            type_param_names: Vec::new(),
            axes: vec![SpaceAxisSpec {
                def_id: DefId(400),
                origin: None,
                name: interner.intern("id"),
                order: 0,
                ty: u32_ty,
                domain: SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(2),
                    inclusive: false,
                    step: 1,
                },
                extent: extent_two,
                requires_runtime_uniqueness_check: false,
            }],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::bool(false),
        },
    );
    let empty_point_ty = types.intern(Type::Point(empty_ref.clone()));
    let outer_empty = SpaceDomainSpec {
        space_def_id: DefId(41),
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(410),
            origin: None,
            name: interner.intern("e"),
            order: 0,
            ty: empty_point_ty,
            domain: SpaceAxisDomain::Space(empty_ref.clone()),
            extent: types.intern_index(IndexExpr::Literal(0)),
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    let built = VirtualPointResult::new(&outer_empty, &types).expect("empty nested result");
    assert!(built.matches_extents(&[0]));
    assert_eq!(
        built.reconstruct(0),
        Err(SpacePointResultError::Decode(SpaceDecodeError::EmptyDomain))
    );

    // Mapping axis is rejected as unsupported.
    let mapping_ref = SpaceRef::Mapping {
        domain: Box::new(empty_ref.clone()),
        codomain: Box::new(empty_ref.clone()),
    };
    let mapping_point_ty = types.intern(Type::Point(mapping_ref.clone()));
    let mapping_outer = SpaceDomainSpec {
        space_def_id: DefId(42),
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(420),
            origin: None,
            name: interner.intern("m"),
            order: 0,
            ty: mapping_point_ty,
            domain: SpaceAxisDomain::Space(mapping_ref),
            extent: types.intern_index(IndexExpr::Literal(1)),
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    assert_eq!(
        VirtualPointResult::new(&mapping_outer, &types).unwrap_err(),
        SpacePointResultError::Decode(SpaceDecodeError::UnsupportedNestedDomain)
    );

    // Non-point axis type on SpaceAxisDomain::Space is rejected cleanly.
    let mut wrong_ty = outer_empty.clone();
    wrong_ty.axes[0].ty = u32_ty;
    assert_eq!(
        VirtualPointResult::new(&wrong_ty, &types).unwrap_err(),
        SpacePointResultError::UnsupportedAxis { index: 0 }
    );

    // Cyclic nested domain is rejected cleanly.
    let cycle_id = DefId(43);
    let cycle_ref = SpaceRef::Named(cycle_id);
    let cycle_point_ty = types.intern(Type::Point(cycle_ref.clone()));
    let cycle_spec = SpaceDomainSpec {
        space_def_id: cycle_id,
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(430),
            origin: None,
            name: interner.intern("self_axis"),
            order: 0,
            ty: cycle_point_ty,
            domain: SpaceAxisDomain::Space(cycle_ref),
            extent: types.intern_index(IndexExpr::Literal(1)),
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    types.register_space_domain(cycle_id, cycle_spec.clone());
    assert!(VirtualPointResult::new(&cycle_spec, &types).is_err());

    // Unsupported inner axis carrier (string) is rejected cleanly.
    let str_id = DefId(44);
    let str_ref = SpaceRef::Named(str_id);
    let str_ty = types.primitive(Primitive::String);
    let str_extent = types.intern_index(IndexExpr::Literal(1));
    types.register_space_domain(
        str_id,
        SpaceDomainSpec {
            space_def_id: str_id,
            type_param_names: Vec::new(),
            axes: vec![SpaceAxisSpec {
                def_id: DefId(440),
                origin: None,
                name: interner.intern("label"),
                order: 0,
                ty: str_ty,
                domain: SpaceAxisDomain::Values(vec![SpaceAxisValue::Text(interner.intern("a"))]),
                extent: str_extent,
                requires_runtime_uniqueness_check: false,
            }],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::bool(true),
        },
    );
    let str_point_ty = types.intern(Type::Point(str_ref.clone()));
    let str_outer = SpaceDomainSpec {
        space_def_id: DefId(45),
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(450),
            origin: None,
            name: interner.intern("s"),
            order: 0,
            ty: str_point_ty,
            domain: SpaceAxisDomain::Space(str_ref),
            extent: types.intern_index(IndexExpr::Literal(1)),
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    assert_eq!(
        VirtualPointResult::new(&str_outer, &types).unwrap_err(),
        SpacePointResultError::UnsupportedAxis { index: 0 }
    );

    // Oversized filtered inner domain exceeds EXACT_COUNT_BUDGET and is refused.
    let big_id = DefId(46);
    let big_ref = SpaceRef::Named(big_id);
    let big_extent = types.intern_index(IndexExpr::Literal(70_000));
    types.register_space_domain(
        big_id,
        SpaceDomainSpec {
            space_def_id: big_id,
            type_param_names: Vec::new(),
            axes: vec![SpaceAxisSpec {
                def_id: DefId(460),
                origin: None,
                name: interner.intern("i"),
                order: 0,
                ty: u32_ty,
                domain: SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(70_000),
                    inclusive: false,
                    step: 1,
                },
                extent: big_extent,
                requires_runtime_uniqueness_check: false,
            }],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::NotEq,
                lhs: Box::new(SpacePredicateExpr::Axis(0)),
                rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(5))),
            },
        },
    );
    let big_point_ty = types.intern(Type::Point(big_ref.clone()));
    let big_outer = SpaceDomainSpec {
        space_def_id: DefId(47),
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(470),
            origin: None,
            name: interner.intern("b"),
            order: 0,
            ty: big_point_ty,
            domain: SpaceAxisDomain::Space(big_ref),
            extent: types.intern_index(IndexExpr::Literal(69_999)),
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    assert!(matches!(
        VirtualPointResult::new(&big_outer, &types).unwrap_err(),
        SpacePointResultError::Decode(
            SpaceDecodeError::BudgetExceeded { .. } | SpaceDecodeError::SymbolicDomain
        )
    ));
}
