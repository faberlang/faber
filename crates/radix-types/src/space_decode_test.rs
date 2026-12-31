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
        Err(SpacePredicateEvalError::TypeMismatch)
    );
    let mut method_link = link_spec.clone();
    method_link.predicate = sender_key;
    assert_eq!(
        method_link.eval_predicate(&[
            SpaceAxisValue::Point(crate::SpacePointValue {
                space: crate::SpaceRef::Named(worker_def),
                coordinates: vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(1)],
            }),
            SpaceAxisValue::Point(crate::SpacePointValue {
                space: crate::SpaceRef::Named(worker_def),
                coordinates: vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(2)],
            }),
        ]),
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

#[test]
fn nested_link_224_oracle_round_trips_both_codecs() {
    use crate::SpaceRef;
    use crate::space::{
        SpaceCardinality, SpaceCardinalityUnknownReason, SpacePointValue,
        SpacePredicateProjectionStep, SpaceWideCoordinateCodec, WideDensePosition,
        WideMemberOrdinal, WideSpaceDecodeError,
    };
    use crate::space_count::SpaceCount;

    let mut types = TypeTable::new();
    let u_ty = types.primitive(Primitive::Unsigned);
    let worker_def = DefId(900);
    let worker_ref = SpaceRef::Named(worker_def);
    let worker_pt = types.point(worker_ref.clone());
    let link_def = DefId(901);

    let team_sym = Symbol(20);
    let slot_sym = Symbol(21);
    let sender_sym = Symbol(22);
    let receiver_sym = Symbol(23);

    let worker_spec = SpaceDomainSpec {
        space_def_id: worker_def,
        type_param_names: Vec::new(),
        axes: vec![
            SpaceAxisSpec {
                def_id: DefId(910),
                origin: None,
                name: team_sym,
                order: 0,
                ty: u_ty,
                domain: SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(4),
                    inclusive: false,
                    step: 1,
                },
                extent: types.intern_index(IndexExpr::Literal(4)),
                requires_runtime_uniqueness_check: false,
            },
            SpaceAxisSpec {
                def_id: DefId(911),
                origin: None,
                name: slot_sym,
                order: 1,
                ty: u_ty,
                domain: SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(8),
                    inclusive: false,
                    step: 1,
                },
                extent: types.intern_index(IndexExpr::Literal(8)),
                requires_runtime_uniqueness_check: false,
            },
        ],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    types.register_space_domain(worker_def, worker_spec.clone());

    let proj = |axis, order, name| SpacePredicateExpr::Projection {
        axis,
        steps: vec![SpacePredicateProjectionStep::Axis { order, name }],
        ty: u_ty,
    };
    let same_team = SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::Eq,
        lhs: Box::new(proj(0, 0, team_sym)),
        rhs: Box::new(proj(1, 0, team_sym)),
    };
    let distinct_slot = SpacePredicateExpr::not(SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::Eq,
        lhs: Box::new(proj(0, 1, slot_sym)),
        rhs: Box::new(proj(1, 1, slot_sym)),
    });
    let extent_32 = types.intern_index(IndexExpr::Literal(32));
    let link_spec = SpaceDomainSpec {
        space_def_id: link_def,
        type_param_names: Vec::new(),
        axes: vec![
            SpaceAxisSpec {
                def_id: DefId(912),
                origin: None,
                name: sender_sym,
                order: 0,
                ty: worker_pt,
                domain: SpaceAxisDomain::Space(worker_ref.clone()),
                extent: extent_32,
                requires_runtime_uniqueness_check: false,
            },
            SpaceAxisSpec {
                def_id: DefId(913),
                origin: None,
                name: receiver_sym,
                order: 1,
                ty: worker_pt,
                domain: SpaceAxisDomain::Space(worker_ref.clone()),
                extent: extent_32,
                requires_runtime_uniqueness_check: false,
            },
        ],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::and(same_team, distinct_slot),
    };

    let metrics = link_spec.metrics(&types).expect("Link metrics");
    assert_eq!(metrics.rank, 2);
    assert_eq!(metrics.shape, vec![Some(32), Some(32)]);
    assert_eq!(metrics.capacity, Some(SpaceCount::from(1024_u128)));
    assert_eq!(
        metrics.cardinality,
        SpaceCardinality::Exact(SpaceCount::from(224_u128))
    );

    // Budget boundary around 1024.
    assert_eq!(
        link_spec
            .metrics_with_budget(&types, 1023)
            .expect("budget 1023")
            .cardinality,
        SpaceCardinality::Unknown {
            reason: SpaceCardinalityUnknownReason::BudgetExceeded {
                bound: SpaceCount::from(1024_u128),
                limit: 1023,
            }
        }
    );
    assert_eq!(
        link_spec
            .metrics_with_budget(&types, 1024)
            .expect("budget 1024")
            .cardinality,
        SpaceCardinality::Exact(SpaceCount::from(224_u128))
    );

    // Build independent row-major oracle of all 224 links.
    let mut oracle = Vec::new();
    for team in 0_i128..4 {
        for s_slot in 0_i128..8 {
            for r_slot in 0_i128..8 {
                if s_slot == r_slot {
                    continue;
                }
                let s_idx = (team * 8 + s_slot) as u64;
                let r_idx = (team * 8 + r_slot) as u64;
                let dense = u128::from(s_idx) * 32 + u128::from(r_idx);
                oracle.push((dense, [s_idx, r_idx], team, s_slot, r_slot));
            }
        }
    }
    assert_eq!(oracle.len(), 224);

    let narrow = SpaceCoordinateCodec::new(&link_spec, &types).expect("narrow Link codec");
    let wide = SpaceWideCoordinateCodec::new(&link_spec, &types).expect("wide Link codec");

    for (ord, &(exp_dense, exp_indices, team, s_slot, r_slot)) in oracle.iter().enumerate() {
        let ord_u128 = ord as u128;
        let exp_coords = vec![
            SpaceAxisValue::Point(SpacePointValue {
                space: worker_ref.clone(),
                coordinates: vec![SpaceAxisValue::Int(team), SpaceAxisValue::Int(s_slot)],
            }),
            SpaceAxisValue::Point(SpacePointValue {
                space: worker_ref.clone(),
                coordinates: vec![SpaceAxisValue::Int(team), SpaceAxisValue::Int(r_slot)],
            }),
        ];

        let dense = narrow
            .member_ordinal_to_dense_position(MemberOrdinal(ord_u128))
            .expect("narrow ordinal->dense");
        assert_eq!(dense, DensePosition(exp_dense));
        let pt = narrow.decode_position(dense).expect("narrow decode");
        assert!(pt.is_member);
        assert_eq!(pt.axis_indices, exp_indices);
        assert_eq!(pt.coordinates, exp_coords);
        assert_eq!(narrow.encode_coordinates(&pt.coordinates).unwrap(), dense);
        assert_eq!(
            narrow.dense_position_to_member_ordinal(dense).unwrap(),
            Some(MemberOrdinal(ord_u128))
        );

        let w_ord = WideMemberOrdinal(SpaceCount::from(ord_u128));
        let w_dense = wide
            .member_ordinal_to_dense_position(&w_ord, 1024)
            .expect("wide ordinal->dense");
        assert_eq!(w_dense, WideDensePosition(SpaceCount::from(exp_dense)));
        let w_pt = wide.decode_position(&w_dense).expect("wide decode");
        assert!(w_pt.is_member);
        assert_eq!(w_pt.axis_indices, exp_indices);
        assert_eq!(w_pt.coordinates, exp_coords);
        assert_eq!(wide.encode_coordinates(&w_pt.coordinates).unwrap(), w_dense);
        assert_eq!(
            wide.dense_position_to_member_ordinal(&w_dense, 1024)
                .unwrap(),
            Some(w_ord)
        );
    }

    // Spec table anchors: Link[0], Link[56], and last legal ordinal Link[223].
    let link0 = narrow.decode_position(DensePosition(1)).unwrap();
    assert_eq!(link0.axis_indices, vec![0, 1]);
    let link56 = narrow
        .decode_position(
            narrow
                .member_ordinal_to_dense_position(MemberOrdinal(56))
                .unwrap(),
        )
        .unwrap();
    assert_eq!(link56.axis_indices, vec![8, 9]);
    assert_eq!(link56.dense_position, DensePosition(265));
    let link223 = narrow
        .decode_position(
            narrow
                .member_ordinal_to_dense_position(MemberOrdinal(223))
                .unwrap(),
        )
        .unwrap();
    assert_eq!(link223.axis_indices, vec![31, 30]);
    assert_eq!(link223.dense_position, DensePosition(1022));

    // Excluded outer positions and out-of-range ordinals/positions.
    for excluded in [0_u128, 8, 33, 231, 1023] {
        assert!(
            !narrow
                .decode_position(DensePosition(excluded))
                .unwrap()
                .is_member
        );
        assert_eq!(
            narrow
                .dense_position_to_member_ordinal(DensePosition(excluded))
                .unwrap(),
            None
        );
    }
    assert_eq!(
        narrow.member_ordinal_to_dense_position(MemberOrdinal(224)),
        Err(SpaceDecodeError::MemberOrdinalOutOfRange {
            ordinal: MemberOrdinal(224),
            cardinality: 224,
        })
    );
    assert_eq!(
        wide.member_ordinal_to_dense_position(&WideMemberOrdinal(SpaceCount::from(224_u128)), 1024),
        Err(WideSpaceDecodeError::OrdinalOutOfRange {
            ordinal: WideMemberOrdinal(SpaceCount::from(224_u128)),
            cardinality: SpaceCount::from(224_u128),
        })
    );
    assert_eq!(
        narrow.decode_position(DensePosition(1024)),
        Err(SpaceDecodeError::DensePositionOutOfRange {
            position: DensePosition(1024),
            capacity: 1024,
        })
    );
    assert_eq!(
        worker_spec.encode_coordinates(&[SpaceAxisValue::Int(3), SpaceAxisValue::Int(7)], &types),
        Ok(DensePosition(31))
    );
}

#[test]
fn nested_filtered_inner_domain_compacts_outer_and_handles_empty() {
    use crate::SpaceRef;
    use crate::space::{SpaceCardinality, SpacePointValue, SpacePredicateProjectionStep};
    use crate::space_count::SpaceCount;

    let mut types = TypeTable::new();
    let u_ty = types.primitive(Primitive::Unsigned);
    let id_sym = Symbol(30);

    // Case A: Worker IDs [0, 1, 2] with middle ID 1 excluded.
    let worker_def = DefId(920);
    let worker_ref = SpaceRef::Named(worker_def);
    let worker_pt = types.point(worker_ref.clone());
    let worker_spec = SpaceDomainSpec {
        space_def_id: worker_def,
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(921),
            origin: None,
            name: id_sym,
            order: 0,
            ty: u_ty,
            domain: SpaceAxisDomain::Values(vec![
                SpaceAxisValue::Int(0),
                SpaceAxisValue::Int(1),
                SpaceAxisValue::Int(2),
            ]),
            extent: types.intern_index(IndexExpr::Literal(3)),
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::not(SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::Eq,
            lhs: Box::new(SpacePredicateExpr::Axis(0)),
            rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(1))),
        }),
    };
    types.register_space_domain(worker_def, worker_spec.clone());

    let ext_2 = types.intern_index(IndexExpr::Literal(2));
    let worker_codec = SpaceCoordinateCodec::new(&worker_spec, &types).unwrap();
    let link_def = DefId(922);
    let link_spec = SpaceDomainSpec {
        space_def_id: link_def,
        type_param_names: Vec::new(),
        axes: vec![
            SpaceAxisSpec {
                def_id: DefId(923),
                origin: None,
                name: Symbol(31),
                order: 0,
                ty: worker_pt,
                domain: SpaceAxisDomain::Space(worker_ref.clone()),
                extent: ext_2,
                requires_runtime_uniqueness_check: false,
            },
            SpaceAxisSpec {
                def_id: DefId(924),
                origin: None,
                name: Symbol(32),
                order: 1,
                ty: worker_pt,
                domain: SpaceAxisDomain::Space(worker_ref.clone()),
                extent: ext_2,
                requires_runtime_uniqueness_check: false,
            },
        ],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    let metrics = link_spec.metrics(&types).unwrap();
    assert_eq!(metrics.shape, vec![Some(2), Some(2)]);
    assert_eq!(metrics.capacity, Some(SpaceCount::from(4_u128)));
    assert_eq!(
        metrics.cardinality,
        SpaceCardinality::Exact(SpaceCount::from(4_u128))
    );

    let link_codec = SpaceCoordinateCodec::new(&link_spec, &types).unwrap();
    let p3 = link_codec.decode_position(DensePosition(3)).unwrap();
    assert_eq!(p3.axis_indices, vec![1, 1]);
    for coord in &p3.coordinates {
        let SpaceAxisValue::Point(pt) = coord else {
            panic!("expected point coordinate");
        };
        assert_eq!(pt.space, worker_ref);
        assert_eq!(pt.coordinates, vec![SpaceAxisValue::Int(2)]);
        // Original Worker position is 2; compact Worker ordinal is 1.
        let inner_dense = worker_codec.encode_coordinates(&pt.coordinates).unwrap();
        assert_eq!(inner_dense, DensePosition(2));
        assert_eq!(worker_codec.decode_indices(inner_dense).unwrap(), vec![2]);
        assert_eq!(
            worker_codec
                .dense_position_to_member_ordinal(inner_dense)
                .unwrap(),
            Some(MemberOrdinal(1))
        );
    }
    assert_eq!(
        link_codec.encode_coordinates(&p3.coordinates),
        Ok(DensePosition(3))
    );

    // Excluded inner point (id = 1) must be rejected when encoding into Link.
    let excluded_worker = SpaceAxisValue::Point(SpacePointValue {
        space: worker_ref.clone(),
        coordinates: vec![SpaceAxisValue::Int(1)],
    });
    assert!(matches!(
        link_codec.encode_coordinates(&[excluded_worker.clone(), excluded_worker]),
        Err(SpaceDecodeError::CoordinateNotInDomain { axis_order: 0, .. })
    ));

    // Outer constraint on top of compact inner axes: without sender.id == receiver.id.
    let mut link_filtered = link_spec.clone();
    link_filtered.predicate = SpacePredicateExpr::not(SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::Eq,
        lhs: Box::new(SpacePredicateExpr::Projection {
            axis: 0,
            steps: vec![SpacePredicateProjectionStep::Axis {
                order: 0,
                name: id_sym,
            }],
            ty: u_ty,
        }),
        rhs: Box::new(SpacePredicateExpr::Projection {
            axis: 1,
            steps: vec![SpacePredicateProjectionStep::Axis {
                order: 0,
                name: id_sym,
            }],
            ty: u_ty,
        }),
    });
    let lf_metrics = link_filtered.metrics(&types).unwrap();
    assert_eq!(lf_metrics.shape, vec![Some(2), Some(2)]);
    assert_eq!(lf_metrics.capacity, Some(SpaceCount::from(4_u128)));
    assert_eq!(
        lf_metrics.cardinality,
        SpaceCardinality::Exact(SpaceCount::from(2_u128))
    );
    let lf_codec = SpaceCoordinateCodec::new(&link_filtered, &types).unwrap();
    assert_eq!(
        lf_codec
            .dense_position_to_member_ordinal(DensePosition(0))
            .unwrap(),
        None
    );
    assert_eq!(
        lf_codec
            .dense_position_to_member_ordinal(DensePosition(3))
            .unwrap(),
        None
    );
    let lf0 = lf_codec
        .decode_position(
            lf_codec
                .member_ordinal_to_dense_position(MemberOrdinal(0))
                .unwrap(),
        )
        .unwrap();
    assert_eq!(lf0.axis_indices, vec![0, 1]);
    let lf1 = lf_codec
        .decode_position(
            lf_codec
                .member_ordinal_to_dense_position(MemberOrdinal(1))
                .unwrap(),
        )
        .unwrap();
    assert_eq!(lf1.axis_indices, vec![1, 0]);

    // Case B: [10, 20, 30] with middle 20 excluded.
    let inner_b_def = DefId(925);
    let inner_b_ref = SpaceRef::Named(inner_b_def);
    let inner_b_spec = SpaceDomainSpec {
        space_def_id: inner_b_def,
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(926),
            origin: None,
            name: id_sym,
            order: 0,
            ty: u_ty,
            domain: SpaceAxisDomain::Values(vec![
                SpaceAxisValue::Int(10),
                SpaceAxisValue::Int(20),
                SpaceAxisValue::Int(30),
            ]),
            extent: types.intern_index(IndexExpr::Literal(3)),
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::not(SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::Eq,
            lhs: Box::new(SpacePredicateExpr::Axis(0)),
            rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(20))),
        }),
    };
    types.register_space_domain(inner_b_def, inner_b_spec.clone());
    let inner_b_pt = types.point(inner_b_ref.clone());
    let unspec = types.unspecified_shape();
    let outer_b = SpaceDomainSpec {
        space_def_id: DefId(927),
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(928),
            origin: None,
            name: Symbol(33),
            order: 0,
            ty: inner_b_pt,
            domain: SpaceAxisDomain::Space(inner_b_ref.clone()),
            extent: unspec,
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    let inner_b_codec = SpaceCoordinateCodec::new(&inner_b_spec, &types).unwrap();
    assert_eq!(outer_b.shape(&types).unwrap(), vec![Some(2)]);
    let outer_b_codec = SpaceCoordinateCodec::new(&outer_b, &types).unwrap();
    let outer_b_1 = outer_b_codec.decode_position(DensePosition(1)).unwrap();
    let SpaceAxisValue::Point(member_30) = &outer_b_1.coordinates[0] else {
        panic!("expected point");
    };
    assert_eq!(member_30.coordinates, vec![SpaceAxisValue::Int(30)]);
    let inner_dense_30 = inner_b_codec
        .encode_coordinates(&member_30.coordinates)
        .unwrap();
    assert_eq!(inner_dense_30, DensePosition(2));
    assert_eq!(
        inner_b_codec
            .dense_position_to_member_ordinal(inner_dense_30)
            .unwrap(),
        Some(MemberOrdinal(1))
    );
    assert_eq!(
        outer_b_codec.encode_coordinates(&outer_b_1.coordinates),
        Ok(DensePosition(1))
    );

    // Case C: Empty inner domain collapses outer extent, capacity, and length to 0.
    let empty_def = DefId(929);
    let empty_ref = SpaceRef::Named(empty_def);
    let empty_spec = SpaceDomainSpec {
        space_def_id: empty_def,
        type_param_names: Vec::new(),
        axes: vec![make_int_range_axis(&mut types, 0, 0, 4, false, 1)],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(false),
    };
    types.register_space_domain(empty_def, empty_spec);
    let over_empty = SpaceDomainSpec {
        space_def_id: DefId(930),
        type_param_names: Vec::new(),
        axes: vec![
            SpaceAxisSpec {
                def_id: DefId(931),
                origin: None,
                name: Symbol(34),
                order: 0,
                ty: types.point(empty_ref.clone()),
                domain: SpaceAxisDomain::Space(empty_ref),
                extent: types.unspecified_shape(),
                requires_runtime_uniqueness_check: false,
            },
            make_int_values_axis(&mut types, 1, vec![0, 1]),
        ],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    let em = over_empty.metrics(&types).unwrap();
    assert_eq!(em.shape, vec![Some(0), Some(2)]);
    assert_eq!(em.capacity, Some(SpaceCount::ZERO));
    assert_eq!(em.cardinality, SpaceCardinality::Exact(SpaceCount::ZERO));
    assert_eq!(
        over_empty.decode_dense_position(DensePosition(0), &types),
        Err(SpaceDecodeError::EmptyDomain)
    );
    assert_eq!(
        over_empty.member_ordinal_to_dense_position(MemberOrdinal(0), &types),
        Err(SpaceDecodeError::EmptyDomain)
    );
    assert_eq!(
        over_empty.axes[0].decode_index(0, &types),
        Err(SpaceDecodeError::AxisIndexOutOfRange {
            axis_order: 0,
            index: 0,
            extent: 0,
        })
    );
}

#[test]
fn nested_wider_coordinate_type_round_trips_source_ordinal_ruling_5() {
    use crate::SpaceRef;
    use crate::space::{SpaceCardinality, SpacePointValue, SpacePredicateProjectionStep};
    use crate::space_count::SpaceCount;

    let mut types = TypeTable::new();
    let u_ty = types.primitive(Primitive::Unsigned);
    let id_sym = Symbol(40);

    let worker_def = DefId(940);
    let worker_ref = SpaceRef::Named(worker_def);
    let worker_pt = types.point(worker_ref.clone());
    let worker_spec = SpaceDomainSpec {
        space_def_id: worker_def,
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(941),
            origin: None,
            name: id_sym,
            order: 0,
            ty: u_ty,
            domain: SpaceAxisDomain::IntRange {
                start: SpaceAxisValue::Int(0),
                end: SpaceAxisValue::Int(8),
                inclusive: false,
                step: 1,
            },
            extent: types.intern_index(IndexExpr::Literal(8)),
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    types.register_space_domain(worker_def, worker_spec.clone());

    let senior_def = DefId(942);
    let senior_ref = SpaceRef::Named(senior_def);
    let mut senior_spec = worker_spec.clone();
    senior_spec.space_def_id = senior_def;
    senior_spec.predicate = SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::GtEq,
        lhs: Box::new(SpacePredicateExpr::Axis(0)),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(4))),
    };
    types.register_space_domain(senior_def, senior_spec);

    let other_def = DefId(943);
    let other_ref = SpaceRef::Named(other_def);
    let other_spec = SpaceDomainSpec {
        space_def_id: other_def,
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(944),
            origin: None,
            name: id_sym,
            order: 0,
            ty: u_ty,
            domain: SpaceAxisDomain::IntRange {
                start: SpaceAxisValue::Int(0),
                end: SpaceAxisValue::Int(8),
                inclusive: false,
                step: 1,
            },
            extent: types.intern_index(IndexExpr::Literal(8)),
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    types.register_space_domain(other_def, other_spec);

    // Ruling 5: declared coordinate type point<Worker> over narrower axis domain Senior.
    let supervisor_spec = SpaceDomainSpec {
        space_def_id: DefId(945),
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(946),
            origin: None,
            name: Symbol(41),
            order: 0,
            ty: worker_pt,
            domain: SpaceAxisDomain::Space(senior_ref.clone()),
            extent: types.intern_index(IndexExpr::Literal(4)),
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    let m = supervisor_spec.metrics(&types).unwrap();
    assert_eq!(m.rank, 1);
    assert_eq!(m.shape, vec![Some(4)]);
    assert_eq!(m.capacity, Some(SpaceCount::from(4_u128)));
    assert_eq!(
        m.cardinality,
        SpaceCardinality::Exact(SpaceCount::from(4_u128))
    );

    let sup_codec = SpaceCoordinateCodec::new(&supervisor_spec, &types).unwrap();
    let worker_codec = SpaceCoordinateCodec::new(&worker_spec, &types).unwrap();
    for ord in 0..4_u128 {
        let pt = sup_codec.decode_position(DensePosition(ord)).unwrap();
        let SpaceAxisValue::Point(val) = &pt.coordinates[0] else {
            panic!("expected point");
        };
        // Projects declared type (Worker) while carrying Senior's coordinate value (4..8).
        assert_eq!(val.space, worker_ref);
        assert_eq!(val.coordinates, vec![SpaceAxisValue::Int(4 + ord as i128)]);
        // Encodes back to the source (Senior) ordinal 0..4, never Worker ordinal 4..8.
        assert_eq!(
            sup_codec.encode_coordinates(&pt.coordinates),
            Ok(DensePosition(ord))
        );
        // In Worker itself, the same coordinate has ordinal 4..8.
        assert_eq!(
            worker_codec.encode_coordinates(&val.coordinates),
            Ok(DensePosition(4 + ord))
        );
    }

    // Source-typed Senior point also encodes to Senior ordinal 1 (id = 5).
    let senior_5 = SpaceAxisValue::Point(SpacePointValue {
        space: senior_ref,
        coordinates: vec![SpaceAxisValue::Int(5)],
    });
    assert_eq!(
        sup_codec.encode_coordinates(&[senior_5]),
        Ok(DensePosition(1))
    );

    // Excluded Worker[2], out-of-range id=99, and unrelated Other[5] all fail.
    for bad in [
        SpacePointValue {
            space: worker_ref.clone(),
            coordinates: vec![SpaceAxisValue::Int(2)],
        },
        SpacePointValue {
            space: worker_ref,
            coordinates: vec![SpaceAxisValue::Int(99)],
        },
        SpacePointValue {
            space: other_ref,
            coordinates: vec![SpaceAxisValue::Int(5)],
        },
    ] {
        assert!(matches!(
            sup_codec.encode_coordinates(&[SpaceAxisValue::Point(bad)]),
            Err(SpaceDecodeError::CoordinateNotInDomain { axis_order: 0, .. })
        ));
    }

    // Outer projection predicate filters on declared Worker axis id >= 6 -> ids 6, 7.
    let mut filtered_sup = supervisor_spec;
    filtered_sup.predicate = SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::GtEq,
        lhs: Box::new(SpacePredicateExpr::Projection {
            axis: 0,
            steps: vec![SpacePredicateProjectionStep::Axis {
                order: 0,
                name: id_sym,
            }],
            ty: u_ty,
        }),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(6))),
    };
    assert_eq!(
        filtered_sup.metrics(&types).unwrap().cardinality,
        SpaceCardinality::Exact(SpaceCount::from(2_u128))
    );
    assert_eq!(
        filtered_sup.member_ordinal_to_dense_position(MemberOrdinal(0), &types),
        Ok(DensePosition(2))
    );
    assert_eq!(
        filtered_sup.member_ordinal_to_dense_position(MemberOrdinal(1), &types),
        Ok(DensePosition(3))
    );
}

#[test]
fn nested_bounded_budget_defers_count_and_guards_cycles() {
    use crate::SpaceRef;
    use crate::space::{
        SpaceCardinality, SpaceCardinalityUnknownReason, SpacePredicateProjectionStep,
    };
    use crate::space_count::SpaceCount;

    let mut types = TypeTable::new();
    let u_ty = types.primitive(Primitive::Unsigned);
    let id_sym = Symbol(50);

    // 1. Huge outer cross-product (1000 x 1000 = 1_000_000 > EXACT_COUNT_BUDGET) stays deferred
    //    without allocating the cross product, while O(rank) single-point decode succeeds.
    let big_def = DefId(950);
    let big_ref = SpaceRef::Named(big_def);
    let big_pt = types.point(big_ref.clone());
    let big_spec = SpaceDomainSpec {
        space_def_id: big_def,
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(951),
            origin: None,
            name: id_sym,
            order: 0,
            ty: u_ty,
            domain: SpaceAxisDomain::IntRange {
                start: SpaceAxisValue::Int(0),
                end: SpaceAxisValue::Int(1000),
                inclusive: false,
                step: 1,
            },
            extent: types.intern_index(IndexExpr::Literal(1000)),
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    types.register_space_domain(big_def, big_spec);
    let proj = |axis| SpacePredicateExpr::Projection {
        axis,
        steps: vec![SpacePredicateProjectionStep::Axis {
            order: 0,
            name: id_sym,
        }],
        ty: u_ty,
    };
    let ext_1000 = types.intern_index(IndexExpr::Literal(1000));
    let big_pairs = SpaceDomainSpec {
        space_def_id: DefId(952),
        type_param_names: Vec::new(),
        axes: vec![
            SpaceAxisSpec {
                def_id: DefId(953),
                origin: None,
                name: Symbol(51),
                order: 0,
                ty: big_pt,
                domain: SpaceAxisDomain::Space(big_ref.clone()),
                extent: ext_1000,
                requires_runtime_uniqueness_check: false,
            },
            SpaceAxisSpec {
                def_id: DefId(954),
                origin: None,
                name: Symbol(52),
                order: 1,
                ty: big_pt,
                domain: SpaceAxisDomain::Space(big_ref),
                extent: ext_1000,
                requires_runtime_uniqueness_check: false,
            },
        ],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::NotEq,
            lhs: Box::new(proj(0)),
            rhs: Box::new(proj(1)),
        },
    };
    let m = big_pairs.metrics(&types).unwrap();
    assert_eq!(m.capacity, Some(SpaceCount::from(1_000_000_u128)));
    assert_eq!(
        m.cardinality,
        SpaceCardinality::Unknown {
            reason: SpaceCardinalityUnknownReason::BudgetExceeded {
                bound: SpaceCount::from(1_000_000_u128),
                limit: EXACT_COUNT_BUDGET,
            }
        }
    );
    assert_eq!(
        big_pairs.member_ordinal_to_dense_position(MemberOrdinal(0), &types),
        Err(SpaceDecodeError::BudgetExceeded {
            bound: 1_000_000,
            limit: EXACT_COUNT_BUDGET,
        })
    );
    let pt = big_pairs
        .decode_dense_position(DensePosition(1005), &types)
        .unwrap();
    assert_eq!(pt.axis_indices, vec![1, 5]);
    assert!(pt.is_member);

    // 2. Inner filtered domain over budget propagates BudgetExceeded instead of Symbolic.
    let fbig_def = DefId(955);
    let fbig_ref = SpaceRef::Named(fbig_def);
    let fbig_spec = SpaceDomainSpec {
        space_def_id: fbig_def,
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(956),
            origin: None,
            name: id_sym,
            order: 0,
            ty: u_ty,
            domain: SpaceAxisDomain::IntRange {
                start: SpaceAxisValue::Int(0),
                end: SpaceAxisValue::Int(1000),
                inclusive: false,
                step: 1,
            },
            extent: ext_1000,
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::not(SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::Eq,
            lhs: Box::new(SpacePredicateExpr::Axis(0)),
            rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(500))),
        }),
    };
    types.register_space_domain(fbig_def, fbig_spec);
    let over_fbig = SpaceDomainSpec {
        space_def_id: DefId(957),
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(958),
            origin: None,
            name: Symbol(53),
            order: 0,
            ty: types.point(fbig_ref.clone()),
            domain: SpaceAxisDomain::Space(fbig_ref),
            extent: types.unspecified_shape(),
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    assert_eq!(
        over_fbig
            .metrics_with_budget(&types, 999)
            .unwrap()
            .cardinality,
        SpaceCardinality::Unknown {
            reason: SpaceCardinalityUnknownReason::BudgetExceeded {
                bound: SpaceCount::from(1000_u128),
                limit: 999,
            }
        }
    );

    // 3. Synthetically constructed cyclic domain declines without stack overflow.
    let cyc_def = DefId(959);
    let cyc_ref = SpaceRef::Named(cyc_def);
    let cyc_spec = SpaceDomainSpec {
        space_def_id: cyc_def,
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(960),
            origin: None,
            name: Symbol(54),
            order: 0,
            ty: types.point(cyc_ref.clone()),
            domain: SpaceAxisDomain::Space(cyc_ref),
            extent: types.unspecified_shape(),
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    types.register_space_domain(cyc_def, cyc_spec.clone());
    assert!(cyc_spec.metrics(&types).unwrap().cardinality.is_unknown());
    assert_eq!(
        cyc_spec.axes[0].domain.resolve_concrete(&types),
        Err(SpaceDecodeError::UnsupportedNestedDomain)
    );
}

#[test]
fn nested_branching_dag_memoizes_extents_and_depth_limit_declines() {
    use crate::SpaceRef;
    use crate::space::{SpaceCardinality, SpaceCardinalityUnknownReason};
    use crate::space_count::SpaceCount;

    let mut types = TypeTable::new();
    let unspec = types.unspecified_shape();

    // 1. 20-level binary DAG: S_k has two axes over S_{k-1}.
    //    Without per-call memoization this performs 2^20 recursive metrics evaluations.
    let base_def = DefId(1000);
    let base_spec = SpaceDomainSpec {
        space_def_id: base_def,
        type_param_names: Vec::new(),
        axes: vec![make_int_values_axis(&mut types, 0, vec![0])],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    types.register_space_domain(base_def, base_spec);

    let mut prev_def = base_def;
    for level in 1_u32..=20 {
        let prev_ref = SpaceRef::Named(prev_def);
        let prev_pt = types.point(prev_ref.clone());
        let def_id = DefId(1000 + level);
        let spec = SpaceDomainSpec {
            space_def_id: def_id,
            type_param_names: Vec::new(),
            axes: vec![
                SpaceAxisSpec {
                    def_id: DefId(1100 + level * 2),
                    origin: None,
                    name: Symbol(60),
                    order: 0,
                    ty: prev_pt,
                    domain: SpaceAxisDomain::Space(prev_ref.clone()),
                    extent: unspec,
                    requires_runtime_uniqueness_check: false,
                },
                SpaceAxisSpec {
                    def_id: DefId(1101 + level * 2),
                    origin: None,
                    name: Symbol(61),
                    order: 1,
                    ty: prev_pt,
                    domain: SpaceAxisDomain::Space(prev_ref),
                    extent: unspec,
                    requires_runtime_uniqueness_check: false,
                },
            ],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::bool(true),
        };
        types.register_space_domain(def_id, spec);
        prev_def = def_id;
    }

    let top = types.space_domain(prev_def).expect("S_20").clone();
    let metrics = top.metrics(&types).expect("S_20 metrics");
    assert_eq!(metrics.rank, 2);
    assert_eq!(metrics.shape, vec![Some(1), Some(1)]);
    assert_eq!(metrics.capacity, Some(SpaceCount::ONE));
    assert_eq!(
        metrics.cardinality,
        SpaceCardinality::Exact(SpaceCount::ONE)
    );

    let computed_extent = top.axes[0]
        .domain
        .compute_extent(&mut types)
        .expect("S_20 axis extent");
    assert_eq!(*types.get_index(computed_extent), IndexExpr::Literal(1));

    // 2. Linear chain exceeding MAX_NESTED_SPACE_DEPTH (64) declines cleanly without overflow.
    let deep_base_def = DefId(2000);
    let deep_base_spec = SpaceDomainSpec {
        space_def_id: deep_base_def,
        type_param_names: Vec::new(),
        axes: vec![make_int_values_axis(&mut types, 0, vec![0])],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    types.register_space_domain(deep_base_def, deep_base_spec);

    let mut deep_prev = deep_base_def;
    for level in 1_u32..=65 {
        let prev_ref = SpaceRef::Named(deep_prev);
        let prev_pt = types.point(prev_ref.clone());
        let def_id = DefId(2000 + level);
        let spec = SpaceDomainSpec {
            space_def_id: def_id,
            type_param_names: Vec::new(),
            axes: vec![SpaceAxisSpec {
                def_id: DefId(2200 + level),
                origin: None,
                name: Symbol(62),
                order: 0,
                ty: prev_pt,
                domain: SpaceAxisDomain::Space(prev_ref),
                extent: unspec,
                requires_runtime_uniqueness_check: false,
            }],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::bool(true),
        };
        types.register_space_domain(def_id, spec);
        deep_prev = def_id;
    }

    let deep_top = types.space_domain(deep_prev).expect("D_65");
    assert_eq!(
        deep_top.metrics(&types).expect("D_65 metrics").cardinality,
        SpaceCardinality::Unknown {
            reason: SpaceCardinalityUnknownReason::PredicateError(
                SpacePredicateEvalError::UnsupportedDomain
            )
        }
    );
    assert_eq!(
        deep_top.axes[0].domain.resolve_concrete(&types),
        Err(SpaceDecodeError::UnsupportedNestedDomain)
    );
}

#[test]
fn register_space_domain_reserves_nested_axis_refinement_spans() {
    use crate::{SpacePredicateProjectionStep, SpaceRef, USER_DEF_ID_BASE};

    let mut types = TypeTable::new();
    let inner_def = DefId(USER_DEF_ID_BASE + 700);
    let outer_def = DefId(USER_DEF_ID_BASE + 701);
    let inline_span = (u32::MAX, u32::MAX);
    let nested_ref = SpaceRef::Refine {
        base: Box::new(SpaceRef::Named(inner_def)),
        span: inline_span,
    };
    let axis_ty = types.point(nested_ref.clone());
    let u_ty = types.primitive(Primitive::Unsigned);
    let outer_spec = SpaceDomainSpec {
        space_def_id: outer_def,
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(USER_DEF_ID_BASE + 702),
            origin: None,
            name: Symbol(1),
            order: 0,
            ty: axis_ty,
            domain: SpaceAxisDomain::Space(nested_ref),
            extent: types.intern_index(IndexExpr::Literal(4)),
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::Projection {
            axis: 0,
            steps: vec![SpacePredicateProjectionStep::Axis {
                order: 0,
                name: Symbol(2),
            }],
            ty: u_ty,
        },
    };
    types.register_space_domain(outer_def, outer_spec);
    let reserved = types
        .reserve_imported_space_refinement()
        .expect("imported refinement span");
    assert_ne!(
        reserved, inline_span,
        "imported witness id must not collide with nested axis domain refinement span"
    );
}

#[test]
fn wide_extent_layout_round_trips_small_ring_and_224_bit_mapping_products() {
    use crate::USER_DEF_ID_BASE;
    use crate::space::{
        SpaceMappingSpec, SpaceWideExtentLayout, WideDensePosition, WideSpaceDecodeError,
    };
    use crate::space_count::SpaceCount;

    // Small ring product: exhaust all 16 * 3 = 48 states.
    let small =
        SpaceWideExtentLayout::from_extents(vec![SpaceCount::from(16), SpaceCount::from(3)]);
    assert_eq!(small.capacity, SpaceCount::from(48));
    assert_eq!(small.strides, vec![SpaceCount::from(3), SpaceCount::ONE]);
    for ord in 0..48_u128 {
        let pos = WideDensePosition(SpaceCount::from(ord));
        let digits = small.decode_indices(&pos).unwrap();
        assert_eq!(digits[0], SpaceCount::from(ord / 3));
        assert_eq!(digits[1], SpaceCount::from(ord % 3));
        assert_eq!(small.encode_indices(&digits).unwrap(), pos);
    }
    assert_eq!(
        small.decode_indices(&WideDensePosition(SpaceCount::from(48))),
        Err(WideSpaceDecodeError::PositionOutOfRange {
            position: WideDensePosition(SpaceCount::from(48)),
            capacity: SpaceCount::from(48),
        })
    );
    assert_eq!(
        small.encode_indices(&[SpaceCount::from(16), SpaceCount::ZERO]),
        Err(WideSpaceDecodeError::AxisIndexOutOfRange {
            axis_order: 0,
            index: SpaceCount::from(16),
            extent: SpaceCount::from(16),
        })
    );
    assert_eq!(
        small.encode_indices(&[SpaceCount::ZERO, SpaceCount::from(3)]),
        Err(WideSpaceDecodeError::AxisIndexOutOfRange {
            axis_order: 1,
            index: SpaceCount::from(3),
            extent: SpaceCount::from(3),
        })
    );

    // Wide 224-bit mapping digit × small second axis (4 * 2^224).
    let two_224 = SpaceCount::from_magnus(handroll::Magnus::one().shl(224).unwrap()).unwrap();
    let two_223 = SpaceCount::from_magnus(handroll::Magnus::one().shl(223).unwrap()).unwrap();
    let two_128 = SpaceCount::from_magnus(handroll::Magnus::one().shl(128).unwrap()).unwrap();
    let four = SpaceCount::from(4);
    let wide = SpaceWideExtentLayout::from_extents(vec![two_224.clone(), four.clone()]);
    let cap = &two_224 * &four;
    assert_eq!(wide.capacity, cap);
    assert_eq!(wide.strides, vec![four.clone(), SpaceCount::ONE]);

    let samples = [
        SpaceCount::ZERO,
        SpaceCount::ONE,
        SpaceCount::from(3),
        &(&(&two_128 + &SpaceCount::ONE) * &four) + &SpaceCount::ONE,
        &(&two_223 * &four) + &SpaceCount::from(2),
        cap.checked_sub(&SpaceCount::ONE).unwrap(),
    ];
    for ord in samples {
        let pos = WideDensePosition(ord.clone());
        let digits = wide.decode_indices(&pos).unwrap();
        assert_eq!(wide.encode_indices(&digits).unwrap(), pos);
    }
    assert!(matches!(
        wide.decode_indices(&WideDensePosition(cap.clone())),
        Err(WideSpaceDecodeError::PositionOutOfRange { .. })
    ));
    assert!(matches!(
        wide.encode_indices(&[two_224.clone(), SpaceCount::ZERO]),
        Err(WideSpaceDecodeError::AxisIndexOutOfRange { axis_order: 0, .. })
    ));

    // Reversed axis order [4, 2^224] preserves row-major strides [2^224, 1].
    let rev = SpaceWideExtentLayout::from_extents(vec![four.clone(), two_224.clone()]);
    assert_eq!(rev.strides, vec![two_224.clone(), SpaceCount::ONE]);
    let rev_pos =
        WideDensePosition(&(&SpaceCount::from(2) * &two_224) + &(&two_223 + &SpaceCount::ONE));
    let rev_digits = rev.decode_indices(&rev_pos).unwrap();
    assert_eq!(rev_digits[0], SpaceCount::from(2));
    assert_eq!(rev_digits[1], &two_223 + &SpaceCount::ONE);
    assert_eq!(rev.encode_indices(&rev_digits).unwrap(), rev_pos);

    // Empty operand produces capacity 0 and rejects decoding.
    let empty = SpaceWideExtentLayout::from_extents(vec![SpaceCount::ZERO, two_224.clone()]);
    assert_eq!(empty.capacity, SpaceCount::ZERO);
    assert_eq!(
        empty.decode_indices(&WideDensePosition(SpaceCount::ZERO)),
        Err(WideSpaceDecodeError::Decode(SpaceDecodeError::EmptyDomain))
    );

    // `from_spec` resolves a mapping-backed space axis directly via numeric_count.
    let mut types = TypeTable::new();
    let bit_def = DefId(USER_DEF_ID_BASE + 800);
    let bool_ty = types.primitive(Primitive::Bool);
    let ext_2 = types.intern_index(IndexExpr::Literal(2));
    types.register_space_domain(
        bit_def,
        SpaceDomainSpec {
            space_def_id: bit_def,
            type_param_names: Vec::new(),
            axes: vec![SpaceAxisSpec {
                def_id: DefId(USER_DEF_ID_BASE + 801),
                origin: None,
                name: Symbol(1),
                order: 0,
                ty: bool_ty,
                domain: SpaceAxisDomain::Values(vec![
                    SpaceAxisValue::Bool(false),
                    SpaceAxisValue::Bool(true),
                ]),
                extent: ext_2,
                requires_runtime_uniqueness_check: false,
            }],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::bool(true),
        },
    );
    let dom_def = DefId(USER_DEF_ID_BASE + 802);
    let u_ty = types.primitive(Primitive::Unsigned);
    let ext_224 = types.intern_index(IndexExpr::Literal(224));
    types.register_space_domain(
        dom_def,
        SpaceDomainSpec {
            space_def_id: dom_def,
            type_param_names: Vec::new(),
            axes: vec![SpaceAxisSpec {
                def_id: DefId(USER_DEF_ID_BASE + 803),
                origin: None,
                name: Symbol(2),
                order: 0,
                ty: u_ty,
                domain: SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(224),
                    inclusive: false,
                    step: 1,
                },
                extent: ext_224,
                requires_runtime_uniqueness_check: false,
            }],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::bool(true),
        },
    );
    let map_def = DefId(USER_DEF_ID_BASE + 804);
    let map_ref = crate::SpaceRef::Named(map_def);
    types.register_space_mapping(
        map_def,
        SpaceMappingSpec {
            type_param_names: Vec::new(),
            domain: crate::SpaceRef::Named(dom_def),
            codomain: crate::SpaceRef::Named(bit_def),
            alias: None,
        },
    );
    let cfg_def = DefId(USER_DEF_ID_BASE + 805);
    let map_pt = types.point(map_ref.clone());
    let cfg_spec = SpaceDomainSpec {
        space_def_id: cfg_def,
        type_param_names: Vec::new(),
        axes: vec![
            SpaceAxisSpec {
                def_id: DefId(USER_DEF_ID_BASE + 806),
                origin: None,
                name: Symbol(3),
                order: 0,
                ty: map_pt,
                domain: SpaceAxisDomain::Space(map_ref),
                extent: types.unspecified_shape(),
                requires_runtime_uniqueness_check: false,
            },
            SpaceAxisSpec {
                def_id: DefId(USER_DEF_ID_BASE + 807),
                origin: None,
                name: Symbol(4),
                order: 1,
                ty: u_ty,
                domain: SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(4),
                    inclusive: false,
                    step: 1,
                },
                extent: types.intern_index(IndexExpr::Literal(4)),
                requires_runtime_uniqueness_check: false,
            },
        ],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    assert!(SpaceWideExtentLayout::has_mapping_axis(&cfg_spec, &types));
    let resolved = SpaceWideExtentLayout::from_spec(&cfg_spec, &types).unwrap();
    assert_eq!(resolved.extents, vec![two_224, four]);
    assert_eq!(resolved.capacity, cap);
    assert!(resolved.try_to_dense().is_none());
}

#[test]
fn field_translation_maps_subset_ordinal_and_preserves_nested_domains() {
    use crate::space::{FieldAddress, FieldTranslateError, MemberOrdinal, SpacePointValue};
    use crate::{FieldLayout, SpaceRef, USER_DEF_ID_BASE};

    let mut types = TypeTable::new();
    let u_ty = types.primitive(Primitive::Unsigned);
    let id_sym = Symbol(700);
    let who_sym = Symbol(701);

    let worker_def = DefId(USER_DEF_ID_BASE + 900);
    let worker_ref = SpaceRef::Named(worker_def);
    let worker_pt = types.point(worker_ref.clone());
    let worker_spec = SpaceDomainSpec {
        space_def_id: worker_def,
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(USER_DEF_ID_BASE + 901),
            origin: None,
            name: id_sym,
            order: 0,
            ty: u_ty,
            domain: SpaceAxisDomain::Values(vec![
                SpaceAxisValue::Int(10),
                SpaceAxisValue::Int(20),
                SpaceAxisValue::Int(30),
            ]),
            extent: types.intern_index(IndexExpr::Literal(3)),
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    types.register_space_domain(worker_def, worker_spec.clone());

    let senior_def = DefId(USER_DEF_ID_BASE + 902);
    let senior_ref = SpaceRef::Named(senior_def);
    let mut senior_spec = worker_spec.clone();
    senior_spec.space_def_id = senior_def;
    senior_spec.predicate = SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::NotEq,
        lhs: Box::new(SpacePredicateExpr::Axis(0)),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(20))),
    };
    types.register_space_domain(senior_def, senior_spec.clone());

    // Equal-sized distinct domain with identical coordinate values [10, 20, 30].
    let other_def = DefId(USER_DEF_ID_BASE + 903);
    let other_ref = SpaceRef::Named(other_def);
    let mut other_spec = worker_spec.clone();
    other_spec.space_def_id = other_def;
    other_spec.axes[0].def_id = DefId(USER_DEF_ID_BASE + 904);
    types.register_space_domain(other_def, other_spec);

    // Filtered subdomain local ordinal 1 (id = 30) translates to parent position 2, never 1.
    assert_eq!(
        types.translate_field_key_ordinal(
            &senior_ref,
            MemberOrdinal(0),
            &worker_ref,
            FieldLayout::Compact,
        ),
        Ok(FieldAddress::CompactOrdinal(MemberOrdinal(0)))
    );
    assert_eq!(
        types.translate_field_key_ordinal(
            &senior_ref,
            MemberOrdinal(1),
            &worker_ref,
            FieldLayout::Compact,
        ),
        Ok(FieldAddress::CompactOrdinal(MemberOrdinal(2)))
    );
    assert_eq!(
        types.translate_field_key_ordinal(
            &senior_ref,
            MemberOrdinal(1),
            &worker_ref,
            FieldLayout::Masked,
        ),
        Ok(FieldAddress::MaskedPosition {
            dense_position: DensePosition(2),
            axis_indices: vec![2],
        })
    );

    // Excluded member (id = 20) and out-of-range local ordinal (2) are rejected.
    assert_eq!(
        types.translate_field_coords(
            &senior_ref,
            &[SpaceAxisValue::Int(20)],
            &worker_ref,
            FieldLayout::Compact,
        ),
        Err(FieldTranslateError::InvalidMembership)
    );
    assert_eq!(
        types.translate_field_key_ordinal(
            &senior_ref,
            MemberOrdinal(2),
            &worker_ref,
            FieldLayout::Compact,
        ),
        Err(FieldTranslateError::InvalidMembership)
    );

    // Same-sized unrelated domain is rejected as IncompatibleDomain.
    assert_eq!(
        types.prove_field_key_domain(&other_ref, &worker_ref),
        Err(FieldTranslateError::IncompatibleDomain)
    );
    assert_eq!(
        types.translate_field_key_ordinal(
            &other_ref,
            MemberOrdinal(1),
            &worker_ref,
            FieldLayout::Compact,
        ),
        Err(FieldTranslateError::IncompatibleDomain)
    );

    // Compatible parent-to-subset transport without proof is rejected as UnprovedTransport.
    assert_eq!(
        types.prove_field_key_domain(&worker_ref, &senior_ref),
        Err(FieldTranslateError::UnprovedTransport)
    );

    // Nested axis carrying a point<Worker> coordinate preserves its original domain.
    let outer_def = DefId(USER_DEF_ID_BASE + 905);
    let outer_ref = SpaceRef::Named(outer_def);
    let outer_spec = SpaceDomainSpec {
        space_def_id: outer_def,
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(USER_DEF_ID_BASE + 906),
            origin: None,
            name: who_sym,
            order: 0,
            ty: worker_pt,
            domain: SpaceAxisDomain::Space(worker_ref.clone()),
            extent: types.intern_index(IndexExpr::Literal(3)),
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    types.register_space_domain(outer_def, outer_spec.clone());

    // Valid subset nested coordinate (Senior, id = 30) translates to Worker slot 2.
    let valid_nested = SpaceAxisValue::Point(SpacePointValue {
        space: senior_ref.clone(),
        coordinates: vec![SpaceAxisValue::Int(30)],
    });
    assert_eq!(
        types.translate_field_coords(
            &outer_ref,
            std::slice::from_ref(&valid_nested),
            &outer_ref,
            FieldLayout::Compact,
        ),
        Ok(FieldAddress::CompactOrdinal(MemberOrdinal(2)))
    );

    // Nested coordinate excluded in its original Senior domain (id = 20) must NOT
    // launder through parent Worker in either field translation or codec encoding.
    let laundered_nested = SpaceAxisValue::Point(SpacePointValue {
        space: senior_ref,
        coordinates: vec![SpaceAxisValue::Int(20)],
    });
    assert_eq!(
        types.translate_field_coords(
            &outer_ref,
            std::slice::from_ref(&laundered_nested),
            &outer_ref,
            FieldLayout::Compact,
        ),
        Err(FieldTranslateError::InvalidMembership)
    );
    assert!(matches!(
        outer_spec.encode_coordinates(&[laundered_nested], &types),
        Err(SpaceDecodeError::CoordinateNotInDomain { axis_order: 0, .. })
    ));

    // Same-sized unrelated nested domain is rejected without losing domain identity.
    let wrong_nested = SpaceAxisValue::Point(SpacePointValue {
        space: other_ref,
        coordinates: vec![SpaceAxisValue::Int(30)],
    });
    assert_eq!(
        types.translate_field_coords(
            &outer_ref,
            std::slice::from_ref(&wrong_nested),
            &outer_ref,
            FieldLayout::Compact,
        ),
        Err(FieldTranslateError::NestedDomainMismatch { axis_order: 0 })
    );
}
