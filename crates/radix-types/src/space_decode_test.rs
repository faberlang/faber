use crate::space::{
    DecodedSpacePoint, DensePosition, EXACT_COUNT_BUDGET, MemberOrdinal, SpaceAxisDomain,
    SpaceAxisSpec, SpaceAxisValue, SpaceCoordinateCodec, SpaceDecodeError, SpaceDenseLayout,
    SpaceDomainSpec, SpaceMemberOrigin, SpaceMethodSpec, SpacePredicateBinOp,
    SpacePredicateEvalError, SpacePredicateExpr, SpacePredicateUnOp,
};
use crate::{DefId, IndexExpr, Primitive, TypeTable};
use radix_lexer::Symbol;

#[test]
fn space_domain_methods_serde_compatibility() {
    let types = TypeTable::new();
    let domain = SpaceDomainSpec {
        space_def_id: DefId(1),
        type_param_names: vec![],
        axes: vec![],
        methods: vec![SpaceMethodSpec {
            def_id: DefId(2),
            origin: None,
            name: Symbol(3),
            order: 0,
            return_ty: types.primitive(Primitive::Int),
            axis_deps: vec![DefId(4)],
            size_bindings: vec![],
        }],
        predicate: SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
    };
    let mut payload = serde_json::to_value(&domain).unwrap();
    let round_trip: SpaceDomainSpec = serde_json::from_value(payload.clone()).unwrap();
    assert_eq!(round_trip, domain);

    payload.as_object_mut().unwrap().remove("methods");
    let legacy: SpaceDomainSpec = serde_json::from_value(payload).unwrap();
    assert!(legacy.methods.is_empty());
    assert_eq!(
        legacy,
        SpaceDomainSpec {
            methods: vec![],
            ..domain
        }
    );
}

#[test]
fn space_metadata_symbol_rehoming_preserves_origins_and_indices() {
    let mut types = TypeTable::new();
    let axis = make_int_values_axis(&mut types, 0, vec![2, 4]);
    let extent = axis.extent;
    let origin = SpaceMemberOrigin {
        provider: "p".to_owned(),
        package: None,
        module_path: vec!["m".to_owned()],
        space: "Grid".to_owned(),
        member: "x".to_owned(),
    };
    let mut axis = axis;
    axis.origin = Some(origin.clone());
    axis.domain = SpaceAxisDomain::Values(vec![SpaceAxisValue::Text(Symbol(4))]);
    let predicate = SpacePredicateExpr::InList {
        value: Box::new(SpacePredicateExpr::Axis(0)),
        elements: vec![SpacePredicateExpr::Value(SpaceAxisValue::Text(Symbol(5)))],
        negated: false,
    };
    let domain = SpaceDomainSpec {
        space_def_id: DefId(1),
        type_param_names: vec![Symbol(2)],
        axes: vec![axis],
        methods: vec![SpaceMethodSpec {
            def_id: DefId(3),
            origin: Some(origin.clone()),
            name: Symbol(3),
            order: 0,
            return_ty: types.primitive(Primitive::Int),
            axis_deps: vec![DefId(100)],
            size_bindings: vec![(Symbol(2), extent)],
        }],
        predicate: predicate.clone(),
    };
    types.register_space_domain(DefId(1), domain);
    types.register_space_refinement((8, 12), predicate);
    types.remap_space_metadata_symbols(|symbol| Symbol(symbol.0 + 10));
    let domain = types.space_domain(DefId(1)).unwrap();
    assert_eq!(domain.type_param_names, [Symbol(12)]);
    assert_eq!(domain.axes[0].name, Symbol(11));
    assert_eq!(domain.axes[0].origin, Some(origin.clone()));
    assert_eq!(domain.axes[0].extent, extent);
    assert_eq!(
        domain.axes[0].domain,
        SpaceAxisDomain::Values(vec![SpaceAxisValue::Text(Symbol(14))])
    );
    assert_eq!(domain.methods[0].name, Symbol(13));
    assert_eq!(domain.methods[0].origin, Some(origin));
    assert_eq!(domain.methods[0].size_bindings, [(Symbol(12), extent)]);
    let expected = SpacePredicateExpr::InList {
        value: Box::new(SpacePredicateExpr::Axis(0)),
        elements: vec![SpacePredicateExpr::Value(SpaceAxisValue::Text(Symbol(15)))],
        negated: false,
    };
    assert_eq!(domain.predicate, expected);
    assert_eq!(types.space_refinement((8, 12)), Some(&expected));
}

fn make_int_values_axis(types: &mut TypeTable, order: u32, values: Vec<i128>) -> SpaceAxisSpec {
    let extent = types.intern_index(IndexExpr::Literal(values.len() as u64));
    SpaceAxisSpec {
        def_id: DefId(100 + order),
        origin: None,
        name: Symbol(order + 1),
        order,
        ty: types.primitive(Primitive::Int),
        domain: SpaceAxisDomain::Values(values.into_iter().map(SpaceAxisValue::Int).collect()),
        extent,
        requires_runtime_uniqueness_check: false,
    }
}

fn make_int_range_axis(
    types: &mut TypeTable,
    order: u32,
    start: i128,
    end: i128,
    inclusive: bool,
    step: u64,
) -> SpaceAxisSpec {
    let domain = SpaceAxisDomain::IntRange {
        start: SpaceAxisValue::Int(start),
        end: SpaceAxisValue::Int(end),
        inclusive,
        step,
    };
    let extent = domain.compute_extent(types).expect("range extent");
    SpaceAxisSpec {
        def_id: DefId(200 + order),
        origin: None,
        name: Symbol(order + 1),
        order,
        ty: types.primitive(Primitive::Int),
        domain,
        extent,
        requires_runtime_uniqueness_check: false,
    }
}

fn patch16_spec(types: &mut TypeTable) -> SpaceDomainSpec {
    let edge = make_int_values_axis(types, 0, vec![2, 4, 8]);
    let channels = make_int_values_axis(types, 1, vec![1, 2, 4]);
    let without_center = SpacePredicateExpr::not(SpacePredicateExpr::and(
        SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::Eq,
            lhs: Box::new(SpacePredicateExpr::Axis(0)),
            rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(4))),
        },
        SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::Eq,
            lhs: Box::new(SpacePredicateExpr::Axis(1)),
            rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(2))),
        },
    ));
    let side_bound = SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::LtEq,
        lhs: Box::new(SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::Mul,
            lhs: Box::new(SpacePredicateExpr::Axis(0)),
            rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(2))),
        }),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(16))),
    };
    SpaceDomainSpec {
        space_def_id: DefId(1),
        type_param_names: Vec::new(),
        axes: vec![edge, channels],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::and(without_center, side_bound),
    }
}

#[test]
fn point_widening_memo_tracks_domain_updates() {
    let mut types = TypeTable::new();
    let source_def = DefId(1001);
    let parent_def = DefId(1002);
    let source = types.point(crate::SpaceRef::Named(source_def));
    let parent = types.point(crate::SpaceRef::Named(parent_def));
    let source_optional = types.option(source);
    let parent_optional = types.option(parent);
    assert!(!types.is_assignable(source, parent));
    assert!(!types.is_assignable(source_optional, parent_optional));
    let mut source_spec = patch16_spec(&mut types);
    source_spec.space_def_id = source_def;
    let equal_def = DefId(1003);
    let equal = types.point(crate::SpaceRef::Named(equal_def));
    let mut equal_spec = source_spec.clone();
    equal_spec.space_def_id = equal_def;
    let mut parent_spec = source_spec.clone();
    parent_spec.space_def_id = parent_def;
    parent_spec.predicate = SpacePredicateExpr::bool(true);
    types.register_space_domain(source_def, source_spec);
    types.register_space_domain(parent_def, parent_spec.clone());
    types.register_space_domain(equal_def, equal_spec);
    assert!(
        !types.equals(source, equal),
        "equal membership does not imply type identity"
    );
    assert!(types.is_assignable(source, equal));
    assert!(types.is_assignable(equal, source));
    assert!(types.is_assignable(source, parent));
    let extent = types.intern_index(IndexExpr::Literal(9));
    let tensor = types.tensor_with_shape(types.primitive(Primitive::Unsigned), extent);
    assert!(!types.is_assignable(tensor, parent));
    assert!(!types.is_assignable(parent, tensor));
    assert!(types.is_assignable(source_optional, parent_optional));
    assert!(!types.is_assignable(parent, source));
    parent_spec.predicate = SpacePredicateExpr::bool(false);
    types.register_space_domain(parent_def, parent_spec);
    assert!(!types.is_assignable(source, parent));
    assert!(!types.is_assignable(source_optional, parent_optional));
    let refined = types.point(crate::SpaceRef::Refine {
        base: Box::new(crate::SpaceRef::Named(source_def)),
        span: (10, 20),
    });
    assert!(!types.is_assignable(source, refined));
    types.register_space_refinement((10, 20), SpacePredicateExpr::bool(true));
    assert!(types.is_assignable(source, refined));
    types.register_space_refinement((10, 20), SpacePredicateExpr::bool(false));
    assert!(!types.is_assignable(source, refined));
    types.remove_space_domain(parent_def);
    assert!(!types.is_assignable(source, parent));
}

#[test]
fn patch16_dense_decoding_membership_and_compact_member_ordinals() {
    let mut types = TypeTable::new();
    let spec = patch16_spec(&mut types);
    let codec = SpaceCoordinateCodec::new(&spec, &types).expect("Patch16 codec");

    assert_eq!(codec.extents(), &[3, 3]);
    assert_eq!(codec.strides(), &[3, 1]);
    assert_eq!(codec.capacity(), 9);
    assert!(!codec.is_empty());

    // Reference oracle for every dense position 0..9 in Patch<size 16>:
    // (dense_pos, [idx0, idx1], [edge, channels], is_member, compact_member_ordinal)
    let oracle: [(u128, [u64; 2], [i128; 2], bool, Option<u128>); 9] = [
        (0, [0, 0], [2, 1], true, Some(0)),
        (1, [0, 1], [2, 2], true, Some(1)),
        (2, [0, 2], [2, 4], true, Some(2)),
        (3, [1, 0], [4, 1], true, Some(3)),
        (4, [1, 1], [4, 2], false, None),
        (5, [1, 2], [4, 4], true, Some(4)),
        (6, [2, 0], [8, 1], true, Some(5)),
        (7, [2, 1], [8, 2], true, Some(6)),
        (8, [2, 2], [8, 4], true, Some(7)),
    ];

    for (raw_pos, exp_indices, exp_coords, exp_member, exp_ordinal) in oracle {
        let pos = DensePosition(raw_pos);
        let decoded = spec
            .decode_dense_position(pos, &types)
            .expect("decode dense position");
        let expected_coords = vec![
            SpaceAxisValue::Int(exp_coords[0]),
            SpaceAxisValue::Int(exp_coords[1]),
        ];
        assert_eq!(
            decoded,
            DecodedSpacePoint {
                dense_position: pos,
                axis_indices: exp_indices.to_vec(),
                coordinates: expected_coords.clone(),
                is_member: exp_member,
            }
        );

        assert_eq!(spec.decode_dense_indices(pos, &types).unwrap(), exp_indices);
        assert_eq!(
            spec.encode_dense_indices(&exp_indices, &types).unwrap(),
            pos
        );
        assert_eq!(
            spec.decode_axis_indices(&exp_indices, &types).unwrap(),
            expected_coords
        );
        assert_eq!(
            spec.encode_coordinates(&expected_coords, &types).unwrap(),
            pos
        );
        assert_eq!(
            spec.check_membership_indices(&exp_indices, &types).unwrap(),
            exp_member
        );
        assert_eq!(
            spec.check_membership_coords(&expected_coords, &types)
                .unwrap(),
            exp_member
        );

        let actual_ordinal = spec
            .dense_position_to_member_ordinal(pos, &types)
            .expect("dense_position_to_member_ordinal");
        assert_eq!(actual_ordinal, exp_ordinal.map(MemberOrdinal));

        if let Some(ord) = exp_ordinal {
            assert_eq!(
                spec.member_ordinal_to_dense_position(MemberOrdinal(ord), &types)
                    .unwrap(),
                pos
            );
        }
    }

    // Specific #3036 check: dense position 5 -> [1, 2] -> (4, 4), compact ordinal 4 != 5.
    let pos5 = codec.decode_position(DensePosition(5)).unwrap();
    assert_eq!(pos5.axis_indices, vec![1, 2]);
    assert_eq!(
        pos5.coordinates,
        vec![SpaceAxisValue::Int(4), SpaceAxisValue::Int(4)]
    );
    assert!(pos5.is_member);
    assert_eq!(
        codec
            .dense_position_to_member_ordinal(DensePosition(5))
            .unwrap(),
        Some(MemberOrdinal(4))
    );
    assert_eq!(
        codec
            .dense_position_to_member_ordinal(DensePosition(4))
            .unwrap(),
        None
    );

    // First and last coordinates.
    assert_eq!(
        codec.first_point().unwrap().unwrap().dense_position,
        DensePosition(0)
    );
    assert_eq!(
        codec.last_point().unwrap().unwrap().dense_position,
        DensePosition(8)
    );

    // Member ordinal out of range (cardinality is 8).
    assert_eq!(
        spec.member_ordinal_to_dense_position(MemberOrdinal(8), &types),
        Err(SpaceDecodeError::MemberOrdinalOutOfRange {
            ordinal: MemberOrdinal(8),
            cardinality: 8,
        })
    );
}

#[test]
fn nonconsecutive_and_descending_value_lists_preserve_authored_order() {
    let mut types = TypeTable::new();
    let x = make_int_values_axis(&mut types, 0, vec![10, 3, -5]);
    let y = make_int_values_axis(&mut types, 1, vec![100, -2]);
    let spec = SpaceDomainSpec {
        space_def_id: DefId(2),
        type_param_names: Vec::new(),
        axes: vec![x.clone(), y.clone()],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };

    assert_eq!(spec.dense_strides(&types).unwrap(), vec![2, 1]);

    // Check authored order is preserved, not sorted.
    assert_eq!(x.decode_index(0, &types).unwrap(), SpaceAxisValue::Int(10));
    assert_eq!(x.decode_index(1, &types).unwrap(), SpaceAxisValue::Int(3));
    assert_eq!(x.decode_index(2, &types).unwrap(), SpaceAxisValue::Int(-5));
    assert_eq!(x.encode_value(&SpaceAxisValue::Int(10), &types).unwrap(), 0);
    assert_eq!(x.encode_value(&SpaceAxisValue::Int(3), &types).unwrap(), 1);
    assert_eq!(x.encode_value(&SpaceAxisValue::Int(-5), &types).unwrap(), 2);

    let expected = [
        (0_u128, [0_u64, 0], [10_i128, 100]),
        (1, [0, 1], [10, -2]),
        (2, [1, 0], [3, 100]),
        (3, [1, 1], [3, -2]),
        (4, [2, 0], [-5, 100]),
        (5, [2, 1], [-5, -2]),
    ];

    for (raw_pos, exp_idx, exp_coords) in expected {
        let pos = DensePosition(raw_pos);
        let point = spec.decode_dense_position(pos, &types).unwrap();
        assert_eq!(point.axis_indices, exp_idx);
        assert_eq!(
            point.coordinates,
            vec![
                SpaceAxisValue::Int(exp_coords[0]),
                SpaceAxisValue::Int(exp_coords[1]),
            ]
        );
        assert!(point.is_member);
        assert_eq!(
            spec.encode_coordinates(&point.coordinates, &types).unwrap(),
            pos
        );
        assert_eq!(
            spec.dense_position_to_member_ordinal(pos, &types).unwrap(),
            Some(MemberOrdinal(raw_pos))
        );
        assert_eq!(
            spec.member_ordinal_to_dense_position(MemberOrdinal(raw_pos), &types)
                .unwrap(),
            pos
        );
    }

    // Float -0.0 canonicalization and non-integer value lists.
    let f_extent = types.intern_index(IndexExpr::Literal(2));
    let float_axis = SpaceAxisSpec {
        def_id: DefId(300),
        origin: None,
        name: Symbol(10),
        order: 0,
        ty: types.primitive(Primitive::Float),
        domain: SpaceAxisDomain::Values(vec![
            SpaceAxisValue::FloatBits(SpaceAxisValue::canonical_f64_bits(0.0)),
            SpaceAxisValue::FloatBits(SpaceAxisValue::canonical_f64_bits(-2.5)),
        ]),
        extent: f_extent,
        requires_runtime_uniqueness_check: false,
    };
    assert_eq!(
        float_axis
            .encode_value(&SpaceAxisValue::FloatBits((-0.0_f64).to_bits()), &types)
            .unwrap(),
        0
    );
    assert_eq!(
        float_axis.encode_value(&SpaceAxisValue::Int(0), &types),
        Err(SpaceDecodeError::CoordinateNotInDomain {
            axis_order: 0,
            value: SpaceAxisValue::Int(0),
        })
    );
}

#[test]
fn int_range_step_and_negative_bounds_round_trip() {
    let mut types = TypeTable::new();
    // [-10, -7, -4, -1, 2, 5, 8] (note: 10 is NOT aligned to step 3)
    let range_axis = make_int_range_axis(&mut types, 0, -10, 10, true, 3);
    assert_eq!(range_axis.concrete_extent(&types).unwrap(), Some(7));

    let expected_vals = [-10_i128, -7, -4, -1, 2, 5, 8];
    for (idx, &val) in expected_vals.iter().enumerate() {
        let idx_u64 = idx as u64;
        assert_eq!(
            range_axis.decode_index(idx_u64, &types).unwrap(),
            SpaceAxisValue::Int(val)
        );
        assert_eq!(
            range_axis
                .encode_value(&SpaceAxisValue::Int(val), &types)
                .unwrap(),
            idx_u64
        );
    }

    assert_eq!(
        range_axis.encode_value(&SpaceAxisValue::Int(10), &types),
        Err(SpaceDecodeError::CoordinateNotInDomain {
            axis_order: 0,
            value: SpaceAxisValue::Int(10),
        })
    );
    assert_eq!(
        range_axis.encode_value(&SpaceAxisValue::Int(-11), &types),
        Err(SpaceDecodeError::CoordinateNotInDomain {
            axis_order: 0,
            value: SpaceAxisValue::Int(-11),
        })
    );
}

#[test]
fn empty_extents_out_of_range_and_checked_overflow_errors() {
    let mut types = TypeTable::new();

    // 1. Empty extent (0..0 x [1, 2, 3]).
    let empty_x = make_int_range_axis(&mut types, 0, 0, 0, false, 1);
    let y = make_int_values_axis(&mut types, 1, vec![1, 2, 3]);
    let empty_spec = SpaceDomainSpec {
        space_def_id: DefId(3),
        type_param_names: Vec::new(),
        axes: vec![empty_x.clone(), y],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    let empty_codec = empty_spec.coordinate_codec(&types).unwrap();
    assert!(empty_codec.is_empty());
    assert_eq!(empty_codec.capacity(), 0);
    assert_eq!(empty_codec.layout().first_position(), None);
    assert_eq!(empty_codec.layout().last_position(), None);
    assert_eq!(empty_codec.first_point().unwrap(), None);
    assert_eq!(empty_codec.last_point().unwrap(), None);
    assert_eq!(
        empty_spec.decode_dense_indices(DensePosition(0), &types),
        Err(SpaceDecodeError::EmptyDomain)
    );
    assert_eq!(
        empty_spec.decode_dense_position(DensePosition(0), &types),
        Err(SpaceDecodeError::EmptyDomain)
    );
    assert_eq!(
        empty_spec.dense_position_to_member_ordinal(DensePosition(0), &types),
        Err(SpaceDecodeError::EmptyDomain)
    );
    assert_eq!(
        empty_spec.member_ordinal_to_dense_position(MemberOrdinal(0), &types),
        Err(SpaceDecodeError::EmptyDomain)
    );
    assert_eq!(
        empty_x.decode_index(0, &types),
        Err(SpaceDecodeError::AxisIndexOutOfRange {
            axis_order: 0,
            index: 0,
            extent: 0,
        })
    );
    assert_eq!(
        empty_x.encode_value(&SpaceAxisValue::Int(0), &types),
        Err(SpaceDecodeError::CoordinateNotInDomain {
            axis_order: 0,
            value: SpaceAxisValue::Int(0),
        })
    );

    // 2. Non-empty domain out-of-range checks.
    let p16 = patch16_spec(&mut types);
    assert_eq!(
        p16.decode_dense_position(DensePosition(9), &types),
        Err(SpaceDecodeError::DensePositionOutOfRange {
            position: DensePosition(9),
            capacity: 9,
        })
    );
    assert_eq!(
        p16.encode_dense_indices(&[0, 3], &types),
        Err(SpaceDecodeError::AxisIndexOutOfRange {
            axis_order: 1,
            index: 3,
            extent: 3,
        })
    );
    assert_eq!(
        p16.encode_dense_indices(&[0], &types),
        Err(SpaceDecodeError::RankMismatch {
            expected: 2,
            actual: 1,
        })
    );
    assert_eq!(
        p16.decode_axis_indices(&[0, 1, 2], &types),
        Err(SpaceDecodeError::RankMismatch {
            expected: 2,
            actual: 3,
        })
    );
    assert_eq!(
        p16.check_membership_indices(&[3, 0], &types),
        Err(SpaceDecodeError::AxisIndexOutOfRange {
            axis_order: 0,
            index: 3,
            extent: 3,
        })
    );
    assert_eq!(
        p16.check_membership_coords(&[SpaceAxisValue::Int(16), SpaceAxisValue::Int(1)], &types),
        Err(SpaceDecodeError::CoordinateNotInDomain {
            axis_order: 0,
            value: SpaceAxisValue::Int(16),
        })
    );

    // 3. Checked extent multiplication overflow (u64::MAX^3 > u128::MAX).
    let huge = make_int_range_axis(&mut types, 0, 0, i128::from(u64::MAX), false, 1);
    let huge1 = make_int_range_axis(&mut types, 1, 0, i128::from(u64::MAX), false, 1);
    let huge2 = make_int_range_axis(&mut types, 2, 0, i128::from(u64::MAX), false, 1);
    let overflow_spec = SpaceDomainSpec {
        space_def_id: DefId(4),
        type_param_names: Vec::new(),
        axes: vec![huge.clone(), huge1.clone(), huge2.clone()],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    assert_eq!(
        overflow_spec.dense_strides(&types),
        Err(SpaceDecodeError::Overflow)
    );
    assert_eq!(
        SpaceDenseLayout::from_extents(vec![u64::MAX, u64::MAX, u64::MAX]),
        Err(SpaceDecodeError::Overflow)
    );

    // Adding a 0-extent axis collapses capacity to 0 without overflow.
    let zero_box_spec = SpaceDomainSpec {
        space_def_id: DefId(5),
        type_param_names: Vec::new(),
        axes: vec![empty_x, huge, huge1, huge2],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    let zero_layout = zero_box_spec.dense_layout(&types).unwrap();
    assert_eq!(zero_layout.capacity, 0);
    assert!(zero_layout.is_empty());

    // 4. Budget-bounded member ordinal vs O(1) unconstrained on large domains.
    let large_axis0 = make_int_range_axis(&mut types, 0, 0, 1000, false, 1);
    let large_axis1 = make_int_range_axis(&mut types, 1, 0, 1000, false, 1);
    let large_unconstrained = SpaceDomainSpec {
        space_def_id: DefId(6),
        type_param_names: Vec::new(),
        axes: vec![large_axis0.clone(), large_axis1.clone()],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    assert_eq!(
        large_unconstrained
            .dense_position_to_member_ordinal(DensePosition(999_999), &types)
            .unwrap(),
        Some(MemberOrdinal(999_999))
    );
    assert_eq!(
        large_unconstrained
            .member_ordinal_to_dense_position(MemberOrdinal(999_999), &types)
            .unwrap(),
        DensePosition(999_999)
    );

    let large_constrained = SpaceDomainSpec {
        space_def_id: DefId(7),
        type_param_names: Vec::new(),
        axes: vec![large_axis0, large_axis1],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::Eq,
            lhs: Box::new(SpacePredicateExpr::Axis(0)),
            rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(0))),
        },
    };
    assert_eq!(
        large_constrained.dense_position_to_member_ordinal(DensePosition(0), &types),
        Err(SpaceDecodeError::BudgetExceeded {
            bound: 1_000_000,
            limit: EXACT_COUNT_BUDGET,
        })
    );
    assert_eq!(
        large_constrained.member_ordinal_to_dense_position(MemberOrdinal(0), &types),
        Err(SpaceDecodeError::BudgetExceeded {
            bound: 1_000_000,
            limit: EXACT_COUNT_BUDGET,
        })
    );
    // Single-point O(rank) decoding still succeeds on huge constrained domains!
    let pt = large_constrained
        .decode_dense_position(DensePosition(1_005), &types)
        .unwrap();
    assert_eq!(pt.axis_indices, vec![1, 5]);
    assert!(!pt.is_member);

    // 5. Symbolic domain and predicate divide-by-zero error.
    let sym_param = types.intern_index(IndexExpr::Param(Symbol(99)));
    let sym_axis = SpaceAxisSpec {
        def_id: DefId(400),
        origin: None,
        name: Symbol(1),
        order: 0,
        ty: types.primitive(Primitive::Unsigned),
        domain: SpaceAxisDomain::IntRange {
            start: SpaceAxisValue::Int(0),
            end: SpaceAxisValue::SizeExpr(sym_param),
            inclusive: false,
            step: 1,
        },
        extent: sym_param,
        requires_runtime_uniqueness_check: false,
    };
    assert_eq!(
        sym_axis.decode_index(0, &types),
        Err(SpaceDecodeError::SymbolicDomain)
    );

    let div_axis = make_int_values_axis(&mut types, 0, vec![0, 2]);
    let div_zero = SpaceDomainSpec {
        space_def_id: DefId(8),
        type_param_names: Vec::new(),
        axes: vec![div_axis],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::Eq,
            lhs: Box::new(SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::Mod,
                lhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(8))),
                rhs: Box::new(SpacePredicateExpr::Axis(0)),
            }),
            rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(0))),
        },
    };
    assert_eq!(
        div_zero.decode_dense_position(DensePosition(0), &types),
        Err(SpaceDecodeError::PredicateError(
            SpacePredicateEvalError::DivideByZero
        ))
    );
    assert_eq!(
        div_zero
            .decode_dense_position(DensePosition(1), &types)
            .unwrap()
            .is_member,
        true
    );
    let _ = SpacePredicateUnOp::Not;
}

#[test]
fn wide_space_round_trips_1024_bit_positions() {
    use crate::space::{
        SpaceWideCoordinateCodec, WideDensePosition, WideMemberOrdinal, WideSpaceDecodeError,
    };
    use crate::space_count::SpaceCount;

    let mut types = TypeTable::new();
    let axes = (0..32)
        .map(|i| make_int_range_axis(&mut types, i, 3, 3 + 2 * (1_i128 << 32), false, 2))
        .collect();
    let spec = SpaceDomainSpec {
        space_def_id: DefId(55),
        type_param_names: vec![],
        axes,
        methods: vec![],
        predicate: SpacePredicateExpr::bool(true),
    };
    let codec = SpaceWideCoordinateCodec::new(&spec, &types).unwrap();
    let two128 = "340282366920938463463374607431768211456"
        .parse::<SpaceCount>()
        .unwrap();
    let max1024 = codec.layout.capacity.checked_sub(&SpaceCount::ONE).unwrap();
    for value in [
        SpaceCount::ZERO,
        SpaceCount::from(u128::MAX),
        two128,
        max1024.clone(),
    ] {
        let ordinal = WideMemberOrdinal(value.clone());
        let pos = codec.member_ordinal_to_dense_position(&ordinal, 0).unwrap();
        let point = codec.decode_position(&pos).unwrap();
        assert!(point.is_member);
        assert_eq!(codec.encode_coordinates(&point.coordinates).unwrap(), pos);
        assert_eq!(
            codec.dense_position_to_member_ordinal(&pos, 0).unwrap(),
            Some(ordinal)
        );
    }
    let last = codec.decode_position(&WideDensePosition(max1024)).unwrap();
    assert_eq!(last.axis_indices, vec![(1_u64 << 32) - 1; 32]);
    assert_eq!(
        last.coordinates,
        vec![SpaceAxisValue::Int(3 + 2 * ((1_i128 << 32) - 1)); 32]
    );
    let one_past = WideMemberOrdinal(codec.layout.capacity.clone());
    assert!(matches!(
        codec.member_ordinal_to_dense_position(&one_past, 0),
        Err(WideSpaceDecodeError::OrdinalOutOfRange { .. })
    ));
    // This upper bound counts bits held in each suffix and the capacity, independent of
    // the 2^1024 points. Vec/newtype and allocator metadata are additional O(rank) bytes.
    let payload_bits: u64 = codec
        .layout
        .strides
        .iter()
        .map(SpaceCount::bit_len)
        .sum::<u64>()
        + codec.layout.capacity.bit_len();
    assert_eq!(payload_bits, 16_929);
}

#[test]
fn wide_space_empty_order_and_filtered_holes() {
    use crate::space::{
        SpaceWideCoordinateCodec, SpaceWideDenseLayout, WideDensePosition, WideMemberOrdinal,
        WideSpaceDecodeError,
    };
    use crate::space_count::SpaceCount;

    let empty = SpaceWideDenseLayout::from_extents(vec![0, u64::MAX, u64::MAX, u64::MAX]);
    assert_eq!(empty.capacity, SpaceCount::ZERO);
    assert_eq!(
        empty.decode_indices(&WideDensePosition(SpaceCount::ZERO)),
        Err(WideSpaceDecodeError::Decode(SpaceDecodeError::EmptyDomain))
    );
    let layout = SpaceWideDenseLayout::from_extents(vec![2, 3, 4]);
    assert_eq!(
        layout.strides,
        vec![SpaceCount::from(12), SpaceCount::from(4), SpaceCount::ONE]
    );
    assert_eq!(
        layout
            .decode_indices(&WideDensePosition(SpaceCount::from(17)))
            .unwrap(),
        vec![1, 1, 1]
    );
    assert_eq!(
        layout.encode_indices(&[1, 1, 1]).unwrap(),
        WideDensePosition(SpaceCount::from(17))
    );

    let mut types = TypeTable::new();
    let spec = patch16_spec(&mut types);
    let codec = SpaceWideCoordinateCodec::new(&spec, &types).unwrap();
    for n in 0..9_u128 {
        let pos = WideDensePosition(SpaceCount::from(n));
        let narrow = spec
            .dense_position_to_member_ordinal(DensePosition(n), &types)
            .unwrap();
        let wide = codec.dense_position_to_member_ordinal(&pos, 9).unwrap();
        assert_eq!(
            wide,
            narrow.map(|x| WideMemberOrdinal(SpaceCount::from(x.0)))
        );
        if let Some(ordinal) = wide {
            assert_eq!(
                codec.member_ordinal_to_dense_position(&ordinal, 9).unwrap(),
                pos
            );
        }
    }
}

#[test]
fn nested_space_axis_domain_declines_decode_and_encode_explicitly() {
    let types = TypeTable::new();
    let domain = SpaceAxisDomain::Space(crate::SpaceRef::Named(DefId(7)));
    assert!(!domain.has_symbolic_list_values());
    assert_eq!(domain.find_static_duplicate(&types), None);
    assert_eq!(
        domain.resolve_concrete(&types),
        Err(SpaceDecodeError::UnsupportedNestedDomain)
    );
    assert_eq!(
        domain.decode_index(0, 0, Some(&types)),
        Err(SpaceDecodeError::UnsupportedNestedDomain)
    );
    assert_eq!(
        domain.contains_value_static(&SpaceAxisValue::Int(0), Some(&types)),
        Ok(None)
    );
    assert_eq!(
        domain.encode_value(0, &SpaceAxisValue::Int(0), Some(&types)),
        Err(SpaceDecodeError::UnsupportedNestedDomain)
    );
}

#[test]
fn projection_predicate_offsets_outer_axis_only_and_declines_eval() {
    use crate::space::{SpacePredicateBinOp, SpacePredicateProjectionStep};

    let mut types = TypeTable::new();
    let u_ty = types.primitive(Primitive::Unsigned);
    let worker_def = DefId(400);
    let worker_pt = types.point(crate::SpaceRef::Named(worker_def));
    let tag_def = DefId(401);
    let link_def = DefId(402);

    let team_sym = Symbol(10);
    let slot_sym = Symbol(11);
    let key_sym = Symbol(12);
    let tag_sym = Symbol(13);
    let sender_sym = Symbol(14);
    let receiver_sym = Symbol(15);

    let sender_team = SpacePredicateExpr::Projection {
        axis: 0,
        steps: vec![SpacePredicateProjectionStep::Axis {
            order: 0,
            name: team_sym,
        }],
        ty: u_ty,
    };
    let receiver_team = SpacePredicateExpr::Projection {
        axis: 1,
        steps: vec![SpacePredicateProjectionStep::Axis {
            order: 0,
            name: team_sym,
        }],
        ty: u_ty,
    };
    let sender_slot = SpacePredicateExpr::Projection {
        axis: 0,
        steps: vec![SpacePredicateProjectionStep::Axis {
            order: 1,
            name: slot_sym,
        }],
        ty: u_ty,
    };
    let receiver_slot = SpacePredicateExpr::Projection {
        axis: 1,
        steps: vec![SpacePredicateProjectionStep::Axis {
            order: 1,
            name: slot_sym,
        }],
        ty: u_ty,
    };
    let sender_key = SpacePredicateExpr::Projection {
        axis: 0,
        steps: vec![SpacePredicateProjectionStep::Method {
            order: 0,
            name: key_sym,
        }],
        ty: u_ty,
    };

    assert!(sender_team.mentions_axis());
    assert!(!sender_team.has_unbound_size_param(Some(&types)));
    assert_eq!(sender_team.constant_bool(Some(&types)), None);
    // Projection is conservatively treated as potentially trapping so constant folding never
    // silently drops an un-evaluable nested constraint behind `&& false`.
    assert_eq!(
        SpacePredicateExpr::and(sender_team.clone(), SpacePredicateExpr::bool(false))
            .constant_bool(Some(&types)),
        None
    );
    assert_eq!(sender_team.eval_partial(&[None, None], Some(&types)), None);
    assert_eq!(sender_key.eval_partial(&[None, None], Some(&types)), None);

    let same_team = SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::Eq,
        lhs: Box::new(sender_team),
        rhs: Box::new(receiver_team),
    };
    let distinct_slot = SpacePredicateExpr::not(SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::Eq,
        lhs: Box::new(sender_slot),
        rhs: Box::new(receiver_slot),
    });

    let tag_spec = SpaceDomainSpec {
        space_def_id: tag_def,
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(500),
            origin: None,
            name: tag_sym,
            order: 0,
            ty: u_ty,
            domain: SpaceAxisDomain::IntRange {
                start: SpaceAxisValue::Int(0),
                end: SpaceAxisValue::Int(2),
                inclusive: false,
                step: 1,
            },
            extent: types.intern_index(IndexExpr::Literal(2)),
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    let link_spec = SpaceDomainSpec {
        space_def_id: link_def,
        type_param_names: Vec::new(),
        axes: vec![
            SpaceAxisSpec {
                def_id: DefId(501),
                origin: None,
                name: sender_sym,
                order: 0,
                ty: worker_pt,
                domain: SpaceAxisDomain::Space(crate::SpaceRef::Named(worker_def)),
                extent: types.intern_index(IndexExpr::Literal(32)),
                requires_runtime_uniqueness_check: false,
            },
            SpaceAxisSpec {
                def_id: DefId(502),
                origin: None,
                name: receiver_sym,
                order: 1,
                ty: worker_pt,
                domain: SpaceAxisDomain::Space(crate::SpaceRef::Named(worker_def)),
                extent: types.intern_index(IndexExpr::Literal(32)),
                requires_runtime_uniqueness_check: false,
            },
        ],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::and(same_team, distinct_slot),
    };

    assert_eq!(
        link_spec.eval_predicate(&[SpaceAxisValue::Int(0), SpaceAxisValue::Int(1)]),
        Err(SpacePredicateEvalError::UnsupportedDomain)
    );

    let tagged = tag_spec.product(&link_spec).expect("Tag × Link product");
    assert_eq!(tagged.rank(), 3);
    assert_eq!(
        tagged.predicate,
        SpacePredicateExpr::and(
            SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::Eq,
                lhs: Box::new(SpacePredicateExpr::Projection {
                    axis: 1,
                    steps: vec![SpacePredicateProjectionStep::Axis {
                        order: 0,
                        name: team_sym,
                    }],
                    ty: u_ty,
                }),
                rhs: Box::new(SpacePredicateExpr::Projection {
                    axis: 2,
                    steps: vec![SpacePredicateProjectionStep::Axis {
                        order: 0,
                        name: team_sym,
                    }],
                    ty: u_ty,
                }),
            },
            SpacePredicateExpr::not(SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::Eq,
                lhs: Box::new(SpacePredicateExpr::Projection {
                    axis: 1,
                    steps: vec![SpacePredicateProjectionStep::Axis {
                        order: 1,
                        name: slot_sym,
                    }],
                    ty: u_ty,
                }),
                rhs: Box::new(SpacePredicateExpr::Projection {
                    axis: 2,
                    steps: vec![SpacePredicateProjectionStep::Axis {
                        order: 1,
                        name: slot_sym,
                    }],
                    ty: u_ty,
                }),
            }),
        )
    );

    types.register_space_domain(link_def, link_spec);
    types.remap_space_metadata_symbols(|sym| Symbol(sym.0 + 100));
    let remapped = types.space_domain(link_def).expect("remapped Link");
    let SpacePredicateExpr::Binary { lhs, .. } = &remapped.predicate else {
        panic!("expected conjunction");
    };
    let SpacePredicateExpr::Binary { lhs: s_team, .. } = lhs.as_ref() else {
        panic!("expected equality");
    };
    assert_eq!(
        s_team.as_ref(),
        &SpacePredicateExpr::Projection {
            axis: 0,
            steps: vec![SpacePredicateProjectionStep::Axis {
                order: 0,
                name: Symbol(110),
            }],
            ty: u_ty,
        }
    );
}
