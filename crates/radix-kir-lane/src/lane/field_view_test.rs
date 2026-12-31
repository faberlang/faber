use super::lower_scalar_field_binding;
use crate::RefusalClass;
use radix_hir::DefId;
use radix_kir::ScalarType;
use radix_lexer::Symbol;
use radix_types::space::{
    SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpacePredicateBinOp,
    SpacePredicateExpr,
};
use radix_types::{
    FieldLayout, IndexExpr, NumericWidth, Primitive, SpaceRef, TypeTable, USER_DEF_ID_BASE,
};

fn masked_space(types: &mut TypeTable) -> SpaceRef {
    let def = DefId(USER_DEF_ID_BASE + 200);
    let u_ty = types.primitive(Primitive::Unsigned);
    let extent = types.intern_index(IndexExpr::Literal(3));
    types.register_space_domain(
        def,
        SpaceDomainSpec {
            space_def_id: def,
            type_param_names: Vec::new(),
            axes: vec![SpaceAxisSpec {
                def_id: DefId(USER_DEF_ID_BASE + 201),
                origin: None,
                name: Symbol(201),
                order: 0,
                ty: u_ty,
                domain: SpaceAxisDomain::Values(vec![
                    SpaceAxisValue::Int(10),
                    SpaceAxisValue::Int(20),
                    SpaceAxisValue::Int(30),
                ]),
                extent,
                requires_runtime_uniqueness_check: false,
            }],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::NotEq,
                lhs: Box::new(SpacePredicateExpr::Axis(0)),
                rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(20))),
            },
        },
    );
    SpaceRef::Named(def)
}

#[test]
fn lane_field_binding_admits_scalars_and_refuses_points_and_packed_writes() {
    let mut types = TypeTable::new();
    let row = masked_space(&mut types);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let bound = lower_scalar_field_binding(&types, &row, f32_ty, FieldLayout::Masked, 1, 1, true)
        .expect("bounded scalar masked field admitted");
    assert_eq!(bound.cell, ScalarType::F32);
    assert_eq!(bound.descriptor.shape, vec![3]);
    assert_eq!(bound.descriptor.active_count, 2);

    // Mapping-point elements belong to #4460.
    let pt_ty = types.point(row.clone());
    let pt_err = lower_scalar_field_binding(&types, &row, pt_ty, FieldLayout::Masked, 2, 1, true)
        .expect_err("point element must refuse");
    assert!(matches!(
        pt_err,
        crate::LowerError::Unsupported { ref form, class: RefusalClass::NotYet }
            if form.contains("#4460")
    ));

    // Packed-word writable field lane RMW conflicts remain rejected by #4458.
    let u4_ty = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(4));
    let packed_err =
        lower_scalar_field_binding(&types, &row, u4_ty, FieldLayout::Compact, 3, 1, true)
            .expect_err("packed writable field must refuse");
    assert!(matches!(
        packed_err,
        crate::LowerError::Unsupported { ref form, class: RefusalClass::Impossible }
            if form.contains("#4458")
    ));
}

fn range_space(types: &mut TypeTable, def_raw: u32, axis_raw: u32, count: u64) -> SpaceRef {
    let def = DefId(USER_DEF_ID_BASE + def_raw);
    let u_ty = types.primitive(Primitive::Unsigned);
    let extent = types.intern_index(IndexExpr::Literal(count));
    types.register_space_domain(
        def,
        SpaceDomainSpec {
            space_def_id: def,
            type_param_names: Vec::new(),
            axes: vec![SpaceAxisSpec {
                def_id: DefId(USER_DEF_ID_BASE + axis_raw),
                origin: None,
                name: Symbol(axis_raw),
                order: 0,
                ty: u_ty,
                domain: SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(i128::from(count)),
                    inclusive: false,
                    step: 1,
                },
                extent,
                requires_runtime_uniqueness_check: false,
            }],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
        },
    );
    SpaceRef::Named(def)
}

fn mapping_space(
    types: &mut TypeTable,
    def_raw: u32,
    domain: SpaceRef,
    codomain: SpaceRef,
) -> SpaceRef {
    let def = DefId(USER_DEF_ID_BASE + def_raw);
    types.register_space_mapping(
        def,
        radix_types::space::SpaceMappingSpec {
            type_param_names: Vec::new(),
            domain,
            codomain,
            alias: None,
        },
    );
    SpaceRef::Named(def)
}

#[test]
fn lane_mapping_point_field_binding_admits_bounded_carriers_and_refuses_invalid() {
    use super::lower_mapping_point_field_binding;
    use radix_types::space_mapping_device::MappingSource;

    let mut types = TypeTable::new();
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let u4_ty = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(4));

    let lanes = range_space(&mut types, 300, 301, 256);
    let bit = range_space(&mut types, 302, 303, 2);
    let cell8 = range_space(&mut types, 304, 305, 8);
    let cell9 = range_space(&mut types, 306, 307, 9);
    let cell40 = range_space(&mut types, 308, 309, 40);
    let cell65 = range_space(&mut types, 310, 311, 65);

    let board = mapping_space(&mut types, 320, cell8, bit.clone());
    let nine = mapping_space(&mut types, 321, cell9, bit.clone());
    let forty = mapping_space(&mut types, 322, cell40, bit.clone());
    let sixty_five = mapping_space(&mut types, 323, cell65, bit);

    let board_pt = types.point(board);
    let nine_pt = types.point(nine);
    let forty_pt = types.point(forty);
    let oversized_pt = types.point(sixty_five);

    let board_bound = lower_mapping_point_field_binding(
        &types,
        &lanes,
        board_pt,
        Some(u8_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        10,
        1,
        true,
    )
    .expect("Board u8 field admitted");
    assert_eq!(board_bound.cell, ScalarType::U8);
    assert_eq!(
        board_bound
            .descriptor
            .mapping_payload
            .unwrap()
            .cardinality_limit,
        0
    );

    let nine_bound = lower_mapping_point_field_binding(
        &types,
        &lanes,
        nine_pt,
        Some(u32_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        11,
        1,
        true,
    )
    .expect("9-bit u32 field admitted");
    assert_eq!(nine_bound.cell, ScalarType::U32);
    assert_eq!(
        nine_bound
            .descriptor
            .mapping_payload
            .unwrap()
            .cardinality_limit,
        512
    );

    let forty_bound = lower_mapping_point_field_binding(
        &types,
        &lanes,
        forty_pt,
        Some(u64_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        12,
        1,
        true,
    )
    .expect("40-bit u64 field admitted");
    assert_eq!(forty_bound.cell, ScalarType::U64);
    assert_eq!(
        forty_bound
            .descriptor
            .mapping_payload
            .unwrap()
            .cardinality_limit,
        1_u64 << 40
    );

    // Oversized (> u64) refused as Impossible (no inf / arbitrary-precision handle).
    let over_err = lower_mapping_point_field_binding(
        &types,
        &lanes,
        oversized_pt,
        Some(u64_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        13,
        1,
        true,
    )
    .expect_err("oversized mapping must refuse");
    assert!(matches!(
        over_err,
        crate::LowerError::Unsupported { ref form, class: RefusalClass::Impossible }
            if form.contains("exceeds u64")
    ));

    // Closure-backed mapping refused as Impossible.
    let closure_err = lower_mapping_point_field_binding(
        &types,
        &lanes,
        board_pt,
        Some(u8_ty),
        MappingSource::Closure,
        FieldLayout::Compact,
        14,
        1,
        true,
    )
    .expect_err("closure mapping must refuse");
    assert!(matches!(
        closure_err,
        crate::LowerError::Unsupported { ref form, class: RefusalClass::Impossible }
            if form.contains("closure-backed")
    ));

    // Bit-packed sub-byte writable carrier refused (#4458).
    let packed_err = lower_mapping_point_field_binding(
        &types,
        &lanes,
        board_pt,
        Some(u4_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        15,
        1,
        true,
    )
    .expect_err("packed writable carrier must refuse");
    assert!(matches!(
        packed_err,
        crate::LowerError::Unsupported { ref form, class: RefusalClass::Impossible }
            if form.contains("#4458")
    ));

    // Mismatched carrier width refused as Impossible.
    let mismatch_err = lower_mapping_point_field_binding(
        &types,
        &lanes,
        board_pt,
        Some(u32_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        16,
        1,
        true,
    )
    .expect_err("mismatched carrier width must refuse");
    assert!(matches!(
        mismatch_err,
        crate::LowerError::Unsupported { ref form, class: RefusalClass::Impossible }
            if form.contains("carrier type")
    ));
}
