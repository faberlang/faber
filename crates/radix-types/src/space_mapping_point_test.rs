use super::*;

fn count(value: u128) -> SpaceCount {
    SpaceCount::from(value)
}

#[test]
fn three_binary_outputs_follow_last_input_fastest() {
    for ordinal in 0..8 {
        assert!(contains_ordinal(&count(3), &count(2), &count(ordinal)));
        for input in 0..3 {
            let expected = (ordinal >> (2 - input)) & 1;
            assert_eq!(
                output_ordinal(&count(3), &count(2), &count(ordinal), &count(input)),
                Ok(count(expected))
            );
        }
    }
    assert_eq!(
        output_ordinal(&count(3), &count(2), &count(8), &count(0)),
        Err(MappingPointError::MappingOutOfBounds)
    );
    assert_eq!(
        output_ordinal(&count(3), &count(2), &count(0), &count(3)),
        Err(MappingPointError::InputOutOfBounds)
    );
}

#[test]
fn empty_domain_and_empty_codomain_obey_function_count() {
    assert!(contains_ordinal(&count(0), &count(0), &count(0)));
    assert!(!contains_ordinal(&count(0), &count(2), &count(1)));
    assert!(!contains_ordinal(&count(1), &count(0), &count(0)));
    assert_eq!(
        output_ordinal(&count(0), &count(2), &count(0), &count(0)),
        Err(MappingPointError::InputOutOfBounds)
    );
}

#[test]
fn wide_register_and_huge_symbolic_count_need_only_the_ordinal() {
    let mut high = count(1);
    for _ in 0..1023 {
        high = &high * &count(2);
    }
    let ordinal = &high + &count(1);
    assert_eq!(
        output_ordinal(&count(1024), &count(2), &ordinal, &count(0)),
        Ok(count(1))
    );
    assert_eq!(
        output_ordinal(&count(1024), &count(2), &ordinal, &count(1023)),
        Ok(count(1))
    );
    assert_eq!(
        output_ordinal(&count(1024), &count(2), &ordinal, &count(1)),
        Ok(count(0))
    );
    let huge: SpaceCount = "30000000000000000000000000000000000000000000000000000000000"
        .parse()
        .unwrap();
    assert!(contains_ordinal(&huge, &count(2), &count(7)));
    assert_eq!(
        output_ordinal(&huge, &count(2), &count(7), &count(0)),
        Ok(count(0))
    );
}

#[test]
fn relation_points_roundtrip_all_64_against_curried_boolean_oracle() {
    let left_n = count(3);
    let right_n = count(2);
    let four = count(4);
    let two = count(2);
    for ordinal in 0..64 {
        let ord = count(ordinal);
        assert!(relation_contains_ordinal(&left_n, &right_n, &ord));
        for i in 0..3 {
            let row = output_ordinal(&left_n, &four, &ord, &count(i)).unwrap();
            for j in 0..2 {
                let expected = output_ordinal(&right_n, &two, &row, &count(j)).unwrap() == count(1);
                assert_eq!(
                    relation_pair_ordinal(&left_n, &right_n, &count(i), &count(j)),
                    Ok(count(i * 2 + j))
                );
                assert_eq!(
                    relation_contains_pair(&left_n, &right_n, &ord, &count(i), &count(j)),
                    Ok(expected),
                    "ordinal={ordinal} i={i} j={j}"
                );
            }
        }
    }
    assert!(!relation_contains_ordinal(&left_n, &right_n, &count(64)));
    assert_eq!(
        relation_contains_pair(&left_n, &right_n, &count(64), &count(0), &count(0)),
        Err(MappingPointError::MappingOutOfBounds)
    );
    assert_eq!(
        relation_contains_pair(&left_n, &right_n, &count(0), &count(3), &count(0)),
        Err(MappingPointError::InputOutOfBounds)
    );
    assert_eq!(
        relation_contains_pair(&left_n, &right_n, &count(0), &count(0), &count(2)),
        Err(MappingPointError::InputOutOfBounds)
    );
}

#[test]
fn relation_points_handle_empty_wide_and_asymmetric_self_domains() {
    let huge: SpaceCount = "30000000000000000000000000000000000000000000000000000000000"
        .parse()
        .unwrap();
    for (m, n) in [
        (count(0), count(3)),
        (count(3), count(0)),
        (count(0), count(0)),
        (count(0), huge.clone()),
    ] {
        assert!(relation_contains_ordinal(&m, &n, &count(0)));
        assert!(!relation_contains_ordinal(&m, &n, &count(1)));
        assert_eq!(
            relation_pair_ordinal(&m, &n, &count(0), &count(0)),
            Err(MappingPointError::InputOutOfBounds)
        );
    }

    // Asymmetric 3x3 self-relation: (0, 1) and (1, 0) are distinct pair ordinals.
    let three = count(3);
    let r_01 = count(1 << (8 - 1));
    let r_10 = count(1 << (8 - 3));
    assert_eq!(
        relation_contains_pair(&three, &three, &r_01, &count(0), &count(1)),
        Ok(true)
    );
    assert_eq!(
        relation_contains_pair(&three, &three, &r_01, &count(1), &count(0)),
        Ok(false)
    );
    assert_eq!(
        relation_contains_pair(&three, &three, &r_10, &count(0), &count(1)),
        Ok(false)
    );
    assert_eq!(
        relation_contains_pair(&three, &three, &r_10, &count(1), &count(0)),
        Ok(true)
    );

    // Wide 32x32 (1024 pairs) high digit 2^1023 + 1 without materializing 2^1024.
    let side = count(32);
    let mut msb = count(1);
    for _ in 0..1023 {
        msb = &msb * &count(2);
    }
    let wide = &msb + &count(1);
    let out_of_bounds = &msb * &count(2);
    assert!(relation_contains_ordinal(&side, &side, &wide));
    assert!(!relation_contains_ordinal(&side, &side, &out_of_bounds));
    assert_eq!(
        relation_contains_pair(&side, &side, &wide, &count(0), &count(0)),
        Ok(true)
    );
    assert_eq!(
        relation_contains_pair(&side, &side, &wide, &count(0), &count(1)),
        Ok(false)
    );
    assert_eq!(
        relation_contains_pair(&side, &side, &wide, &count(31), &count(30)),
        Ok(false)
    );
    assert_eq!(
        relation_contains_pair(&side, &side, &wide, &count(31), &count(31)),
        Ok(true)
    );
    assert!(relation_contains_ordinal(&huge, &count(2), &count(7)));
    assert_eq!(
        relation_contains_pair(&huge, &count(2), &count(7), &count(0), &count(0)),
        Ok(false)
    );
}

#[test]
fn relation_space_refs_equal_resolves_ordered_aliases_only() {
    use crate::{DefId, SpaceRef, TypeTable};

    let mut types = TypeTable::new();
    let left = SpaceRef::Named(DefId(1));
    let right = SpaceRef::Named(DefId(2));
    let same_len = SpaceRef::Named(DefId(3));
    let rel_inline = SpaceRef::Relation {
        left: Box::new(left.clone()),
        right: Box::new(right.clone()),
    };
    let rev_inline = SpaceRef::Relation {
        left: Box::new(right.clone()),
        right: Box::new(left.clone()),
    };
    let other_inline = SpaceRef::Relation {
        left: Box::new(same_len.clone()),
        right: Box::new(right.clone()),
    };
    let curried = SpaceRef::Mapping {
        domain: Box::new(left.clone()),
        codomain: Box::new(right.clone()),
    };
    types.register_space_relation(DefId(10), rel_inline.clone());
    types.register_space_relation(DefId(11), SpaceRef::Named(DefId(10)));
    types.register_space_relation(DefId(12), rev_inline.clone());
    types.register_space_relation(DefId(13), SpaceRef::Named(DefId(14)));
    types.register_space_relation(DefId(14), SpaceRef::Named(DefId(13)));

    assert!(types.space_refs_equal(&SpaceRef::Named(DefId(10)), &SpaceRef::Named(DefId(11))));
    assert!(types.space_refs_equal(&SpaceRef::Named(DefId(10)), &rel_inline));
    assert!(types.space_refs_equal(&SpaceRef::Named(DefId(12)), &rev_inline));
    assert!(!types.space_refs_equal(&SpaceRef::Named(DefId(10)), &SpaceRef::Named(DefId(12))));
    assert!(!types.space_refs_equal(&rel_inline, &other_inline));
    assert!(!types.space_refs_equal(&SpaceRef::Named(DefId(10)), &curried));
    assert!(
        types
            .direct_relation_endpoints(&SpaceRef::Named(DefId(13)))
            .is_none()
    );
}

#[test]
fn direct_relation_subset_resolves_aliases_and_rejects_distinct_domains() {
    use crate::{DefId, SpaceRef, TypeTable};

    let mut types = TypeTable::new();
    let a = SpaceRef::Named(DefId(1));
    let b = SpaceRef::Named(DefId(2));
    let c = SpaceRef::Named(DefId(3));
    let ab = SpaceRef::Relation {
        left: Box::new(a.clone()),
        right: Box::new(b.clone()),
    };
    let ba = SpaceRef::Relation {
        left: Box::new(b.clone()),
        right: Box::new(a.clone()),
    };
    let cb = SpaceRef::Relation {
        left: Box::new(c.clone()),
        right: Box::new(b.clone()),
    };
    let ab_alias = DefId(10);
    let ab_alias2 = DefId(11);
    let nested_id = DefId(12);
    types.register_space_relation(ab_alias, ab.clone());
    types.register_space_relation(ab_alias2, SpaceRef::Named(ab_alias));
    types.register_space_relation(
        nested_id,
        SpaceRef::Relation {
            left: Box::new(SpaceRef::Named(ab_alias)),
            right: Box::new(c.clone()),
        },
    );

    assert_eq!(
        types.direct_relation_endpoints(&SpaceRef::Named(ab_alias2)),
        Some((&a, &b))
    );
    assert_eq!(
        types.space_ref_subset(&ab, &SpaceRef::Named(ab_alias)),
        Some(true)
    );
    assert_eq!(
        types.space_ref_subset(&SpaceRef::Named(ab_alias2), &ab),
        Some(true)
    );
    assert_eq!(types.space_ref_subset(&ab, &ba), None);
    assert_eq!(types.space_ref_subset(&ab, &cb), None);
    assert_eq!(
        types.space_ref_subset(&SpaceRef::Named(nested_id), &ab),
        None
    );
}

#[test]
fn bounded_mapping_point_element_selects_existing_dense_carriers() {
    use crate::space::SpaceMappingSpec;
    use crate::{
        BitsWidth, DefId, NumericWidth, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue,
        SpaceDomainSpec, SpacePredicateExpr, SpaceRef,
    };
    use radix_lexer::Interner;

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let u16_ty = types.sized_numeric(Primitive::Int, NumericWidth::U16);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let unsigned_ty = types.primitive(Primitive::Unsigned);
    let b8_ty = types.bits(BitsWidth::B8);

    let mut register_axis_space = |id: u32, name: &str, count_val: u64| {
        let extent = types.intern_index(crate::IndexExpr::Literal(count_val));
        types.register_space_domain(
            DefId(id),
            SpaceDomainSpec {
                space_def_id: DefId(id),
                type_param_names: vec![],
                axes: vec![SpaceAxisSpec {
                    name: interner.intern(name),
                    def_id: DefId(id + 1000),
                    origin: None,
                    order: 0,
                    ty: int_ty,
                    domain: SpaceAxisDomain::IntRange {
                        start: SpaceAxisValue::Int(0),
                        end: SpaceAxisValue::Int(i128::from(count_val)),
                        inclusive: false,
                        step: 1,
                    },
                    extent,
                    requires_runtime_uniqueness_check: false,
                }],
                predicate: SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
                methods: vec![],
            },
        );
        SpaceRef::Named(DefId(id))
    };

    let empty = register_axis_space(1, "empty", 0);
    let one = register_axis_space(2, "one", 1);
    let bit = register_axis_space(3, "bit", 2);
    let ternary = register_axis_space(4, "tri", 3);
    let cell = register_axis_space(5, "cell", 8);
    let nine = register_axis_space(6, "nine", 9);
    let thirty_two = register_axis_space(7, "n32", 32);
    let forty = register_axis_space(8, "n40", 40);
    let sixty_four = register_axis_space(9, "n64", 64);
    let sixty_five = register_axis_space(10, "n65", 65);

    let mut register_map = |id: u32, dom: SpaceRef, cod: SpaceRef| {
        types.register_space_mapping(
            DefId(id),
            SpaceMappingSpec {
                type_param_names: vec![],
                domain: dom,
                codomain: cod,
                alias: None,
            },
        );
        types.intern(Type::Point(SpaceRef::Named(DefId(id))))
    };

    let board_pt = register_map(100, cell.clone(), bit.clone());
    let tri_pt = register_map(101, ternary.clone(), ternary.clone());
    let nine_pt = register_map(102, nine, bit.clone());
    let full_u32_pt = register_map(103, thirty_two, bit.clone());
    let u64_partial_pt = register_map(104, forty, bit.clone());
    let full_u64_pt = register_map(105, sixty_four, bit.clone());
    let singleton_pt = register_map(106, ternary, one);
    let empty_pt = register_map(107, cell, empty);
    let oversized_pt = register_map(108, sixty_five, bit);
    drop(register_map);

    // Board = Cell -> Bit (2^8 = 256 members): exact full u8, no unused bit patterns.
    let board = bounded_mapping_point_element(&types, board_pt).expect("board mapping");
    assert_eq!(board.cardinality, 256);
    assert_eq!(board.carrier, MappingPointCarrier::U8);
    assert!(!board.has_unused_bit_patterns());
    assert_eq!(board.validation_cardinality_limit(), 0);
    assert!(board.is_canonical_ordinal(0));
    assert!(board.is_canonical_ordinal(255));
    assert!(!board.is_canonical_ordinal(256));

    // TriMap = Ternary -> Ternary (3^3 = 27 members): u8 with unused bit patterns 27..=255.
    let tri = bounded_mapping_point_element(&types, tri_pt).expect("tri mapping");
    assert_eq!(tri.cardinality, 27);
    assert_eq!(tri.carrier, MappingPointCarrier::U8);
    assert!(tri.has_unused_bit_patterns());
    assert_eq!(tri.validation_cardinality_limit(), 27);
    assert!(tri.is_canonical_ordinal(26));
    assert!(!tri.is_canonical_ordinal(27));
    assert!(!tri.is_canonical_ordinal(255));

    // 2^9 = 512 members widens u16 -> existing dense u32 carrier.
    let nine_elem = bounded_mapping_point_element(&types, nine_pt).expect("512-member mapping");
    assert_eq!(nine_elem.cardinality, 512);
    assert_eq!(nine_elem.carrier, MappingPointCarrier::U32);
    assert!(nine_elem.has_unused_bit_patterns());
    assert_eq!(nine_elem.validation_cardinality_limit(), 512);

    // 2^32 fits u32 densely with no unused bit patterns.
    let full_u32 = bounded_mapping_point_element(&types, full_u32_pt).expect("2^32 mapping");
    assert_eq!(full_u32.cardinality, 1_u128 << 32);
    assert_eq!(full_u32.carrier, MappingPointCarrier::U32);
    assert!(!full_u32.has_unused_bit_patterns());
    assert_eq!(full_u32.validation_cardinality_limit(), 0);

    // 2^40 uses u64 with unused bit patterns.
    let u64_partial = bounded_mapping_point_element(&types, u64_partial_pt).expect("2^40 mapping");
    assert_eq!(u64_partial.cardinality, 1_u128 << 40);
    assert_eq!(u64_partial.carrier, MappingPointCarrier::U64);
    assert!(u64_partial.has_unused_bit_patterns());
    assert_eq!(u64_partial.validation_cardinality_limit(), 1_u64 << 40);

    // 2^64 fits full u64 with no unused bit patterns.
    let full_u64 = bounded_mapping_point_element(&types, full_u64_pt).expect("2^64 mapping");
    assert_eq!(full_u64.cardinality, 1_u128 << 64);
    assert_eq!(full_u64.carrier, MappingPointCarrier::U64);
    assert!(!full_u64.has_unused_bit_patterns());
    assert_eq!(full_u64.validation_cardinality_limit(), 0);
    assert!(full_u64.is_canonical_ordinal(u64::MAX));

    // Singleton (1^3 = 1) packs into u8 with limit 1 (only ordinal 0 is canonical).
    let singleton = bounded_mapping_point_element(&types, singleton_pt).expect("singleton");
    assert_eq!(singleton.cardinality, 1);
    assert_eq!(singleton.carrier, MappingPointCarrier::U8);
    assert_eq!(singleton.validation_cardinality_limit(), 1);
    assert!(singleton.is_canonical_ordinal(0));
    assert!(!singleton.is_canonical_ordinal(1));

    // Empty (0^8 = 0), oversized (2^65), and non-mapping axis points are refused.
    assert_eq!(bounded_mapping_point_element(&types, empty_pt), None);
    assert_eq!(bounded_mapping_point_element(&types, oversized_pt), None);
    let axis_pt = types.intern(Type::Point(SpaceRef::Named(DefId(3))));
    assert_eq!(bounded_mapping_point_element(&types, axis_pt), None);

    // Carrier type matching stays exact and rejects bitstrings, u16, signed, and wrong widths.
    assert!(is_exact_mapping_carrier_type(
        &types,
        u8_ty,
        MappingPointCarrier::U8
    ));
    assert!(!is_exact_mapping_carrier_type(
        &types,
        b8_ty,
        MappingPointCarrier::U8
    ));
    assert!(!is_exact_mapping_carrier_type(
        &types,
        u16_ty,
        MappingPointCarrier::U32
    ));
    assert!(is_exact_mapping_carrier_type(
        &types,
        u32_ty,
        MappingPointCarrier::U32
    ));
    assert!(is_exact_mapping_carrier_type(
        &types,
        u64_ty,
        MappingPointCarrier::U64
    ));
    assert!(is_exact_mapping_carrier_type(
        &types,
        unsigned_ty,
        MappingPointCarrier::U64
    ));
    assert!(!is_exact_mapping_carrier_type(
        &types,
        int_ty,
        MappingPointCarrier::U64
    ));
}
