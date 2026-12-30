use super::*;
use crate::space::{
    SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpaceMappingSpec,
    SpacePredicateBinOp, SpacePredicateExpr,
};
use crate::space_mapping::numeric_count;
use crate::{AppliedArg, DefId, IndexExpr, Primitive, TypeTable};
use radix_lexer::Symbol;

fn range_domain(types: &mut TypeTable, id: u32, count: u64) -> SpaceRef {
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

fn mapping(domain: SpaceRef, codomain: SpaceRef) -> SpaceRef {
    SpaceRef::Mapping {
        domain: Box::new(domain),
        codomain: Box::new(codomain),
    }
}

fn deferred_domain(types: &mut TypeTable, id: u32, dense_count: u64) -> SpaceRef {
    let extent = types.intern_index(IndexExpr::Literal(dense_count));
    let axis = SpaceAxisSpec {
        def_id: DefId(id + 100),
        origin: None,
        name: Symbol(id),
        order: 0,
        ty: types.primitive(Primitive::Int),
        domain: SpaceAxisDomain::IntRange {
            start: SpaceAxisValue::Int(0),
            end: SpaceAxisValue::Int(i128::from(dense_count)),
            inclusive: false,
            step: 1,
        },
        extent,
        requires_runtime_uniqueness_check: false,
    };
    // Predicate over a dense extent above the exact-count budget yields UnknownPredicate.
    let predicate = SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::Lt,
        lhs: Box::new(SpacePredicateExpr::Axis(0)),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(10))),
    };
    types.register_space_domain(
        DefId(id),
        SpaceDomainSpec {
            space_def_id: DefId(id),
            type_param_names: vec![],
            axes: vec![axis],
            methods: vec![],
            predicate,
        },
    );
    SpaceRef::Named(DefId(id))
}

fn symbolic_domain(types: &mut TypeTable, id: u32, param_symbol: u32) -> SpaceRef {
    let name = Symbol(param_symbol);
    let extent = types.intern_index(IndexExpr::Param(name));
    let axis = SpaceAxisSpec {
        def_id: DefId(id + 100),
        origin: None,
        name: Symbol(id),
        order: 0,
        ty: types.primitive(Primitive::Int),
        domain: SpaceAxisDomain::IntRange {
            start: SpaceAxisValue::Int(0),
            end: SpaceAxisValue::SizeExpr(extent),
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
            type_param_names: vec![name],
            axes: vec![axis],
            methods: vec![],
            predicate: SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
        },
    );
    SpaceRef::Named(DefId(id))
}

#[test]
fn boolean_rule_and_eight_cell_board_classify_as_u8_ordinal_tables() {
    let mut types = TypeTable::new();
    let bit = range_domain(&mut types, 1, 2);
    let cell8 = range_domain(&mut types, 2, 8);

    let bool_rule = mapping(bit.clone(), bit.clone());
    let bool_class = classify_mapping(&bool_rule, MappingSource::OrdinalTable, &types);
    assert_eq!(
        bool_class,
        MappingDeviceClass::BoundedOrdinalTable(BoundedMappingLayout {
            input_count: 2,
            output_radix: 2,
            cardinality: 4,
            carrier: MappingCarrierWidth::U8,
            digit_order: MappingDigitOrder::LastInputFastest,
        })
    );
    assert!(bool_class.is_bounded_ordinal_table());
    assert_eq!(bool_class.carrier(), Some(MappingCarrierWidth::U8));
    assert_eq!(
        bool_class.digit_order(),
        Some(MappingDigitOrder::LastInputFastest)
    );
    assert_eq!(bool_class.cardinality(), Some(4));

    let board = mapping(cell8, bit);
    let board_class = classify_mapping(&board, MappingSource::OrdinalTable, &types);
    assert_eq!(
        board_class,
        MappingDeviceClass::BoundedOrdinalTable(BoundedMappingLayout {
            input_count: 8,
            output_radix: 2,
            cardinality: 256,
            carrier: MappingCarrierWidth::U8,
            digit_order: MappingDigitOrder::LastInputFastest,
        })
    );
    assert_eq!(board_class.carrier(), Some(MappingCarrierWidth::U8));
    assert_eq!(
        board_class.cardinality(),
        Some(MappingCarrierWidth::U8.max_cardinality())
    );
    assert_eq!(MappingCarrierWidth::U8.max_ordinal(), 255);

    // Folded counts stay ordinary integers matching the classified cardinality.
    let mut scratch = types.clone();
    assert_eq!(
        numeric_count(&bool_rule, &mut scratch),
        Ok(SpaceCount::from(4))
    );
    assert_eq!(
        numeric_count(&board, &mut scratch),
        Ok(SpaceCount::from(256))
    );
}

#[test]
fn non_power_of_two_radix_and_width_boundaries_select_minimal_carrier() {
    let mut types = TypeTable::new();
    let three = range_domain(&mut types, 10, 3);
    let four = range_domain(&mut types, 11, 4);
    let ternary4 = mapping(four, three);
    let class = classify_mapping(&ternary4, MappingSource::OrdinalTable, &types);
    assert_eq!(
        class,
        MappingDeviceClass::BoundedOrdinalTable(BoundedMappingLayout {
            input_count: 4,
            output_radix: 3,
            cardinality: 81,
            carrier: MappingCarrierWidth::U8,
            digit_order: MappingDigitOrder::LastInputFastest,
        })
    );
    let mut scratch = types.clone();
    assert_eq!(
        numeric_count(&ternary4, &mut scratch),
        Ok(SpaceCount::from(81))
    );

    assert_eq!(
        classify_mapping_counts(&SpaceCount::from(6), &SpaceCount::from(3)).carrier(),
        Some(MappingCarrierWidth::U16)
    );
    assert_eq!(
        classify_mapping_counts(&SpaceCount::from(16), &SpaceCount::from(2)).carrier(),
        Some(MappingCarrierWidth::U16)
    );
    assert_eq!(
        classify_mapping_counts(&SpaceCount::from(17), &SpaceCount::from(2)).carrier(),
        Some(MappingCarrierWidth::U32)
    );
    assert_eq!(
        classify_mapping_counts(&SpaceCount::from(32), &SpaceCount::from(2)).carrier(),
        Some(MappingCarrierWidth::U32)
    );
    assert_eq!(
        classify_mapping_counts(&SpaceCount::from(33), &SpaceCount::from(2)).carrier(),
        Some(MappingCarrierWidth::U64)
    );
    assert_eq!(
        classify_mapping_counts(&SpaceCount::from(40), &SpaceCount::from(3)),
        MappingDeviceClass::BoundedOrdinalTable(BoundedMappingLayout {
            input_count: 40,
            output_radix: 3,
            cardinality: 3_u128.pow(40),
            carrier: MappingCarrierWidth::U64,
            digit_order: MappingDigitOrder::LastInputFastest,
        })
    );
    assert_eq!(
        classify_mapping_counts(&SpaceCount::from(64), &SpaceCount::from(2)),
        MappingDeviceClass::BoundedOrdinalTable(BoundedMappingLayout {
            input_count: 64,
            output_radix: 2,
            cardinality: MAX_DEVICE_MAPPING_CARDINALITY,
            carrier: MappingCarrierWidth::U64,
            digit_order: MappingDigitOrder::LastInputFastest,
        })
    );
    assert_eq!(
        classify_mapping_counts(&SpaceCount::from(1), &SpaceCount::from(1_u128 << 64)).carrier(),
        Some(MappingCarrierWidth::U64)
    );
    assert_eq!(
        classify_mapping_counts(&SpaceCount::from(2), &SpaceCount::from(1_u128 << 32)).carrier(),
        Some(MappingCarrierWidth::U64)
    );
}

#[test]
fn oversized_ordinals_decline_without_allocating() {
    let mut types = TypeTable::new();
    let link = range_domain(&mut types, 20, 224);
    let bit = range_domain(&mut types, 21, 2);

    let topology = mapping(link, bit.clone());
    assert_eq!(
        classify_mapping(&topology, MappingSource::OrdinalTable, &types),
        MappingDeviceClass::OversizedCarrier {
            input_count: Some(SpaceCount::from(224)),
            output_radix: Some(SpaceCount::from(2)),
            digit_order: MappingDigitOrder::LastInputFastest,
        }
    );
    assert_eq!(
        classify_mapping_counts(&SpaceCount::from(41), &SpaceCount::from(3)),
        MappingDeviceClass::OversizedCarrier {
            input_count: Some(SpaceCount::from(41)),
            output_radix: Some(SpaceCount::from(3)),
            digit_order: MappingDigitOrder::LastInputFastest,
        }
    );
    assert_eq!(
        classify_mapping_counts(&SpaceCount::from(65), &SpaceCount::from(2)),
        MappingDeviceClass::OversizedCarrier {
            input_count: Some(SpaceCount::from(65)),
            output_radix: Some(SpaceCount::from(2)),
            digit_order: MappingDigitOrder::LastInputFastest,
        }
    );
    assert_eq!(
        classify_mapping_counts(&SpaceCount::from(3), &SpaceCount::from(1_u128 << 32)),
        MappingDeviceClass::OversizedCarrier {
            input_count: Some(SpaceCount::from(3)),
            output_radix: Some(SpaceCount::from(1_u128 << 32)),
            digit_order: MappingDigitOrder::LastInputFastest,
        }
    );
    assert_eq!(
        classify_mapping_counts(&SpaceCount::from(1), &SpaceCount::from((1_u128 << 64) + 1)),
        MappingDeviceClass::OversizedCarrier {
            input_count: Some(SpaceCount::from(1)),
            output_radix: Some(SpaceCount::from((1_u128 << 64) + 1)),
            digit_order: MappingDigitOrder::LastInputFastest,
        }
    );

    // Astronomical concrete domain: classified without materializing input count or power.
    let huge = range_domain(&mut types, 22, 1024);
    let huge_map = mapping(huge.clone(), bit.clone());
    let tower = mapping(huge_map, bit);
    let class = classify_mapping(&tower, MappingSource::OrdinalTable, &types);
    assert_eq!(
        class,
        MappingDeviceClass::OversizedCarrier {
            input_count: None,
            output_radix: Some(SpaceCount::from(2)),
            digit_order: MappingDigitOrder::LastInputFastest,
        }
    );
    assert!(!class.is_bounded_ordinal_table());
    assert_eq!(class.carrier(), None);
    assert_eq!(class.cardinality(), None);
}

#[test]
fn unknown_symbolic_and_deferred_predicate_counts_decline() {
    let mut types = TypeTable::new();
    let bit = range_domain(&mut types, 30, 2);
    let unit = range_domain(&mut types, 31, 1);
    let sym = symbolic_domain(&mut types, 32, 999);
    let deferred = deferred_domain(&mut types, 33, 1_000_000);

    assert_eq!(
        classify_mapping(
            &mapping(sym.clone(), bit.clone()),
            MappingSource::OrdinalTable,
            &types
        ),
        MappingDeviceClass::UnknownExtent
    );
    assert_eq!(
        classify_mapping(
            &mapping(deferred.clone(), bit),
            MappingSource::OrdinalTable,
            &types
        ),
        MappingDeviceClass::UnknownExtent
    );
    // Singleton codomain dominates unknown predicate counts: 1^d = 1.
    assert_eq!(
        classify_mapping(
            &mapping(deferred, unit),
            MappingSource::OrdinalTable,
            &types
        ),
        MappingDeviceClass::Singleton {
            input_count: None,
            output_radix: Some(SpaceCount::ONE),
            digit_order: MappingDigitOrder::LastInputFastest,
        }
    );
    // Symbolic domain still yields UnknownExtent when codomain is not singleton.
    assert_eq!(
        classify_mapping(
            &mapping(sym, range_domain(&mut types, 34, 0)),
            MappingSource::OrdinalTable,
            &types
        ),
        MappingDeviceClass::UnknownExtent
    );
}

#[test]
fn closure_backed_mapping_is_never_classified_as_ordinal_table() {
    let mut types = TypeTable::new();
    let bit = range_domain(&mut types, 40, 2);
    let bool_rule = mapping(bit.clone(), bit);

    let class = classify_mapping(&bool_rule, MappingSource::Closure, &types);
    assert_eq!(class, MappingDeviceClass::ClosureBacked);
    assert!(!class.is_bounded_ordinal_table());
    assert_eq!(class.carrier(), None);
    assert_eq!(class.digit_order(), None);
    assert_eq!(class.cardinality(), None);
}

#[test]
fn empty_and_singleton_outcomes_follow_finite_function_laws() {
    let mut types = TypeTable::new();
    let empty = range_domain(&mut types, 50, 0);
    let unit = range_domain(&mut types, 51, 1);
    let bit = range_domain(&mut types, 52, 2);
    let cell8 = range_domain(&mut types, 53, 8);
    let deferred = deferred_domain(&mut types, 54, 1_000_000);

    // Empty input domain: c^0 = 1 (singleton outcome).
    let empty_to_bit = classify_mapping(
        &mapping(empty.clone(), bit.clone()),
        MappingSource::OrdinalTable,
        &types,
    );
    assert_eq!(
        empty_to_bit,
        MappingDeviceClass::Singleton {
            input_count: Some(SpaceCount::ZERO),
            output_radix: Some(SpaceCount::from(2)),
            digit_order: MappingDigitOrder::LastInputFastest,
        }
    );
    assert_eq!(empty_to_bit.cardinality(), Some(1));
    assert!(!empty_to_bit.is_bounded_ordinal_table());

    // 0^0 = 1.
    assert_eq!(
        classify_mapping(
            &mapping(empty.clone(), empty.clone()),
            MappingSource::OrdinalTable,
            &types
        ),
        MappingDeviceClass::Singleton {
            input_count: Some(SpaceCount::ZERO),
            output_radix: Some(SpaceCount::ZERO),
            digit_order: MappingDigitOrder::LastInputFastest,
        }
    );

    // Empty domain with deferred predicate codomain still has cardinality 1.
    assert_eq!(
        classify_mapping(
            &mapping(empty.clone(), deferred),
            MappingSource::OrdinalTable,
            &types
        ),
        MappingDeviceClass::Singleton {
            input_count: Some(SpaceCount::ZERO),
            output_radix: None,
            digit_order: MappingDigitOrder::LastInputFastest,
        }
    );

    // Singleton output domain: 1^d = 1 (singleton outcome).
    let any_to_unit = classify_mapping(&mapping(cell8, unit), MappingSource::OrdinalTable, &types);
    assert_eq!(
        any_to_unit,
        MappingDeviceClass::Singleton {
            input_count: Some(SpaceCount::from(8)),
            output_radix: Some(SpaceCount::ONE),
            digit_order: MappingDigitOrder::LastInputFastest,
        }
    );
    assert_eq!(any_to_unit.cardinality(), Some(1));

    // Empty output with non-empty input: 0^d = 0 (empty mapping space).
    let bit_to_empty = classify_mapping(
        &mapping(bit, empty.clone()),
        MappingSource::OrdinalTable,
        &types,
    );
    assert_eq!(
        bit_to_empty,
        MappingDeviceClass::Empty {
            input_count: Some(SpaceCount::from(2)),
        }
    );
    assert_eq!(bit_to_empty.cardinality(), Some(0));
    assert_eq!(bit_to_empty.carrier(), None);

    // Huge concrete input with empty output stays Empty without allocating the count.
    let huge = range_domain(&mut types, 55, 1024);
    let huge_map = mapping(huge, range_domain(&mut types, 56, 2));
    assert_eq!(
        classify_mapping(
            &mapping(huge_map, empty),
            MappingSource::OrdinalTable,
            &types
        ),
        MappingDeviceClass::Empty { input_count: None }
    );
}

#[test]
fn named_specialized_and_unresolved_mappings_classify_cleanly() {
    let mut types = TypeTable::new();
    let bit = range_domain(&mut types, 60, 2);
    let sym = symbolic_domain(&mut types, 61, 888);
    let param_sym = Symbol(888);
    let param_idx = types.intern_index(IndexExpr::Param(param_sym));
    let generic_map = DefId(62);
    types.register_space_mapping(
        generic_map,
        SpaceMappingSpec {
            type_param_names: vec![param_sym],
            domain: SpaceRef::Specialize {
                base: Box::new(sym),
                args: vec![AppliedArg::Size(param_idx)],
            },
            codomain: bit.clone(),
            alias: None,
        },
    );
    let four = types.intern_index(IndexExpr::Literal(4));
    let specialized = SpaceRef::Specialize {
        base: Box::new(SpaceRef::Named(generic_map)),
        args: vec![AppliedArg::Size(four)],
    };
    let original_indices = types.index_count();
    assert_eq!(
        classify_mapping(&specialized, MappingSource::OrdinalTable, &types),
        MappingDeviceClass::BoundedOrdinalTable(BoundedMappingLayout {
            input_count: 4,
            output_radix: 2,
            cardinality: 16,
            carrier: MappingCarrierWidth::U8,
            digit_order: MappingDigitOrder::LastInputFastest,
        })
    );
    // Immutable wrapper must not mutate the caller's type table.
    assert_eq!(types.index_count(), original_indices);

    // Non-mapping and refined spaces decline as UnresolvedOperands.
    assert_eq!(
        classify_mapping(&bit, MappingSource::OrdinalTable, &types),
        MappingDeviceClass::UnresolvedOperands
    );
    let refined = SpaceRef::Refine {
        base: Box::new(specialized),
        span: (1, 2),
    };
    assert_eq!(
        classify_mapping(&refined, MappingSource::OrdinalTable, &types),
        MappingDeviceClass::UnresolvedOperands
    );
}

#[test]
fn digit_strategy_and_cardinality_limit_cover_all_carriers_without_overflow() {
    // Bit -> Bit (2^2 = 4, u8)
    let bit_bit = classify_mapping_counts(&SpaceCount::from(2), &SpaceCount::from(2));
    assert!(bit_bit.is_admitted_device_ordinal_table());
    let MappingDeviceClass::BoundedOrdinalTable(layout) = bit_bit else {
        panic!("expected bounded table");
    };
    assert_eq!(layout.cardinality_limit_u64(), Some(4));
    assert_eq!(
        layout.digit_strategy(),
        MappingDigitStrategy::PowerOfTwo {
            bits_per_digit: 1,
            mask: 1
        }
    );

    // Cell8 -> Bit (2^8 = 256, u8)
    let MappingDeviceClass::BoundedOrdinalTable(layout) =
        classify_mapping_counts(&SpaceCount::from(8), &SpaceCount::from(2))
    else {
        panic!("expected bounded table");
    };
    assert_eq!(layout.cardinality_limit_u64(), Some(256));
    assert_eq!(
        layout.digit_strategy(),
        MappingDigitStrategy::PowerOfTwo {
            bits_per_digit: 1,
            mask: 1
        }
    );

    // 4-input base-4 (4^4 = 256, u8)
    let MappingDeviceClass::BoundedOrdinalTable(layout) =
        classify_mapping_counts(&SpaceCount::from(4), &SpaceCount::from(4))
    else {
        panic!("expected bounded table");
    };
    assert_eq!(layout.cardinality_limit_u64(), Some(256));
    assert_eq!(
        layout.digit_strategy(),
        MappingDigitStrategy::PowerOfTwo {
            bits_per_digit: 2,
            mask: 3
        }
    );

    // 64-input binary (2^64, u64): every u64 fits; max shift = 63
    let MappingDeviceClass::BoundedOrdinalTable(layout) =
        classify_mapping_counts(&SpaceCount::from(64), &SpaceCount::from(2))
    else {
        panic!("expected bounded table");
    };
    assert_eq!(layout.cardinality_limit_u64(), None);
    assert_eq!(
        layout.digit_strategy(),
        MappingDigitStrategy::PowerOfTwo {
            bits_per_digit: 1,
            mask: 1
        }
    );

    // Single-input 2^64 codomain (Direct avoids shift/div by 2^64)
    let MappingDeviceClass::BoundedOrdinalTable(layout) =
        classify_mapping_counts(&SpaceCount::from(1), &SpaceCount::from(1_u128 << 64))
    else {
        panic!("expected bounded table");
    };
    assert_eq!(layout.cardinality_limit_u64(), None);
    assert_eq!(layout.digit_strategy(), MappingDigitStrategy::Direct);

    // Non-power-of-two radix: 3^40 fits u64
    let MappingDeviceClass::BoundedOrdinalTable(layout) =
        classify_mapping_counts(&SpaceCount::from(40), &SpaceCount::from(3))
    else {
        panic!("expected bounded table");
    };
    assert_eq!(layout.cardinality_limit_u64(), Some(3_u64.pow(40)));
    assert_eq!(
        layout.digit_strategy(),
        MappingDigitStrategy::RadixDivMod { radix: 3 }
    );

    // Singleton is admitted; empty and oversized are not.
    assert!(
        classify_mapping_counts(&SpaceCount::ZERO, &SpaceCount::from(2))
            .is_admitted_device_ordinal_table()
    );
    assert!(
        classify_mapping_counts(&SpaceCount::from(8), &SpaceCount::ONE)
            .is_admitted_device_ordinal_table()
    );
    assert!(
        !classify_mapping_counts(&SpaceCount::from(8), &SpaceCount::ZERO)
            .is_admitted_device_ordinal_table()
    );
    assert!(
        !classify_mapping_counts(&SpaceCount::from(224), &SpaceCount::from(2))
            .is_admitted_device_ordinal_table()
    );
}
