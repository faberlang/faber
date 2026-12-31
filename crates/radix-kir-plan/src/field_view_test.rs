use super::{ScalarFieldViewDescriptor, ScalarFieldViewError};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::space::{
    SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpacePredicateBinOp,
    SpacePredicateExpr,
};
use radix_types::{
    CompactScalarFieldKind, FieldLayout, IndexExpr, NumericWidth, Primitive, SpaceRef, TypeTable,
    USER_DEF_ID_BASE,
};

fn register_masked_row_space(
    types: &mut TypeTable,
    def_raw: u32,
    axis_raw: u32,
    hole_val: i128,
) -> SpaceRef {
    let def = DefId(USER_DEF_ID_BASE + def_raw);
    let u_ty = types.primitive(Primitive::Unsigned);
    let extent = types.intern_index(IndexExpr::Literal(3));
    let spec = SpaceDomainSpec {
        space_def_id: def,
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(USER_DEF_ID_BASE + axis_raw),
            origin: None,
            name: Symbol(axis_raw),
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
            rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(hole_val))),
        },
    };
    types.register_space_domain(def, spec);
    SpaceRef::Named(def)
}

#[test]
fn scalar_field_view_descriptor_covers_compact_masked_and_rejects_mismatches() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let row = register_masked_row_space(&mut types, 100, 101, 20);
    let row_other = register_masked_row_space(&mut types, 102, 103, 20);

    let compact = ScalarFieldViewDescriptor::from_domain(
        &types,
        &row,
        f32_ty,
        FieldLayout::Compact,
        1,
        1,
        true,
    )
    .expect("compact scalar field descriptor");
    assert_eq!(compact.kind, CompactScalarFieldKind::F32);
    assert_eq!(compact.shape, vec![2]);
    assert_eq!(compact.capacity, 2);
    assert_eq!(compact.active_count, 2);
    assert_eq!(compact.byte_len(), Some(8));
    assert!(compact.mask_bits.is_none());
    assert!(compact.mask_digest.is_none());
    assert!(compact.validate_backing_shape(&[2]).is_ok());
    assert_eq!(
        compact.validate_backing_shape(&[3]),
        Err(ScalarFieldViewError::ShapeMismatch {
            expected: vec![2],
            found: vec![3],
        })
    );

    let masked = ScalarFieldViewDescriptor::from_domain(
        &types,
        &row,
        f32_ty,
        FieldLayout::Masked,
        2,
        1,
        true,
    )
    .expect("masked scalar field descriptor");
    assert_eq!(masked.shape, vec![3]);
    assert_eq!(masked.capacity, 3);
    assert_eq!(masked.active_count, 2);
    assert_eq!(masked.byte_len(), Some(12));
    assert!(masked.is_active_position(0));
    assert!(!masked.is_active_position(1));
    assert!(masked.is_active_position(2));
    assert!(masked.validate_mask_bools(&[true, false, true]).is_ok());
    assert_eq!(
        masked.validate_mask_bools(&[true, true, true]),
        Err(ScalarFieldViewError::MaskDisagreement {
            position: 1,
            expected: false,
            found: true,
        })
    );
    assert_eq!(
        masked.validate_mask_bools(&[true, false]),
        Err(ScalarFieldViewError::MaskLengthMismatch {
            expected: 3,
            found: 2,
        })
    );

    // Identical shape and mask on distinct named domains produce distinct domain digests.
    let masked_other = ScalarFieldViewDescriptor::from_domain(
        &types,
        &row_other,
        f32_ty,
        FieldLayout::Masked,
        2,
        1,
        true,
    )
    .expect("other masked scalar field descriptor");
    assert_ne!(masked.domain_digest, masked_other.domain_digest);
    assert_eq!(masked.mask_digest, masked_other.mask_digest);

    // Zero semantic version is rejected; next_version advances independently; snapshot is read-only.
    assert_eq!(
        ScalarFieldViewDescriptor::from_domain(
            &types,
            &row,
            f32_ty,
            FieldLayout::Masked,
            2,
            0,
            true
        ),
        Err(ScalarFieldViewError::InvalidSemanticVersion)
    );
    let v2 = masked.next_version().expect("version bump");
    assert_eq!(v2.semantic_version, 2);
    assert_ne!(masked.contract_digest(), v2.contract_digest());
    let snap = masked.as_snapshot();
    assert!(!snap.writable);
    assert_eq!(snap.semantic_version, 1);

    // Non-scalar elements (mapping points belong to #4460; packed words to #4458) are rejected.
    let pt_ty = types.point(row.clone());
    assert_eq!(
        ScalarFieldViewDescriptor::from_domain(
            &types,
            &row,
            pt_ty,
            FieldLayout::Masked,
            3,
            1,
            true
        ),
        Err(ScalarFieldViewError::UnsupportedElement)
    );
    let u4_ty = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(4));
    assert_eq!(
        ScalarFieldViewDescriptor::from_domain(
            &types,
            &row,
            u4_ty,
            FieldLayout::Compact,
            4,
            1,
            true
        ),
        Err(ScalarFieldViewError::UnsupportedElement)
    );
}

fn register_range_space(
    types: &mut TypeTable,
    def_raw: u32,
    axis_raw: u32,
    count: u64,
) -> SpaceRef {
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

fn register_mapping_space(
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
fn mapping_point_field_descriptor_validates_carriers_bounds_digests_and_refusals() {
    use radix_types::space_mapping_device::{MappingDigitOrder, MappingSource};

    let mut types = TypeTable::new();
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);

    let lane_dom = register_range_space(&mut types, 400, 401, 256);
    let bit = register_range_space(&mut types, 402, 403, 2);
    let trit = register_range_space(&mut types, 404, 405, 3);
    let cell3 = register_range_space(&mut types, 406, 407, 3);
    let cell8 = register_range_space(&mut types, 408, 409, 8);
    let cell9 = register_range_space(&mut types, 410, 411, 9);
    let cell40 = register_range_space(&mut types, 412, 413, 40);
    let cell64 = register_range_space(&mut types, 414, 415, 64);
    let cell65 = register_range_space(&mut types, 416, 417, 65);

    let board = register_mapping_space(&mut types, 420, cell8.clone(), bit.clone());
    let board_alias = register_mapping_space(&mut types, 421, cell8, bit.clone());
    let tri_map = register_mapping_space(&mut types, 422, cell3, trit);
    let nine_map = register_mapping_space(&mut types, 423, cell9, bit.clone());
    let u64_partial = register_mapping_space(&mut types, 424, cell40, bit.clone());
    let u64_full = register_mapping_space(&mut types, 425, cell64, bit.clone());
    let oversized = register_mapping_space(&mut types, 426, cell65, bit);

    let board_pt = types.point(board.clone());
    let board_alias_pt = types.point(board_alias);
    let tri_pt = types.point(tri_map);
    let nine_pt = types.point(nine_map);
    let partial64_pt = types.point(u64_partial);
    let full64_pt = types.point(u64_full);
    let oversized_pt = types.point(oversized);

    // Board = Cell8 -> Bit (256 boards in full u8 carrier, limit == 0).
    let board_desc = ScalarFieldViewDescriptor::from_mapping_point_domain(
        &types,
        &lane_dom,
        board_pt,
        Some(u8_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        10,
        1,
        true,
    )
    .expect("Board mapping descriptor");
    assert_eq!(board_desc.kind, CompactScalarFieldKind::U8);
    assert_eq!(board_desc.byte_len(), Some(256));
    let payload = board_desc.mapping_payload.expect("mapping payload");
    assert_eq!(payload.cardinality_limit, 0);
    assert_eq!(payload.input_count, 8);
    assert_eq!(payload.output_radix, 2);
    assert_eq!(payload.digit_order, MappingDigitOrder::LastInputFastest);
    let all_256: Vec<u8> = (0u8..=255).collect();
    assert!(board_desc.validate_payload_bytes(&all_256).is_ok());

    // Distinct mapping spaces with identical cardinality have distinct payload & domain digests.
    let board_alias_desc = ScalarFieldViewDescriptor::from_mapping_point_domain(
        &types,
        &lane_dom,
        board_alias_pt,
        Some(u8_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        10,
        1,
        true,
    )
    .expect("Board alias descriptor");
    assert_ne!(
        board_desc.mapping_payload.unwrap().payload_digest,
        board_alias_desc.mapping_payload.unwrap().payload_digest
    );
    assert_ne!(board_desc.domain_digest, board_alias_desc.domain_digest);
    assert_ne!(
        board_desc.contract_digest(),
        board_alias_desc.contract_digest()
    );

    // TriMap = Cell3 -> Trit (27 valid ordinals in u8, 27..=255 noncanonical).
    let tri_desc = ScalarFieldViewDescriptor::from_mapping_point_domain(
        &types,
        &lane_dom,
        tri_pt,
        Some(u8_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        11,
        1,
        true,
    )
    .expect("TriMap descriptor");
    assert_eq!(tri_desc.kind, CompactScalarFieldKind::U8);
    assert_eq!(tri_desc.mapping_payload.unwrap().cardinality_limit, 27);
    assert!(tri_desc.validate_payload_bytes(&[0, 13, 26]).is_ok());
    assert_eq!(
        tri_desc.validate_payload_bytes(&[0, 27, 1]),
        Err(ScalarFieldViewError::NonCanonicalPayload {
            index: 1,
            value: 27,
            limit: 27,
        })
    );

    // 9-bit mapping widens u16 -> u32 carrier with limit 512.
    let nine_desc = ScalarFieldViewDescriptor::from_mapping_point_domain(
        &types,
        &lane_dom,
        nine_pt,
        Some(u32_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        12,
        1,
        true,
    )
    .expect("9-bit mapping descriptor");
    assert_eq!(nine_desc.kind, CompactScalarFieldKind::U32);
    assert_eq!(nine_desc.mapping_payload.unwrap().cardinality_limit, 512);
    assert!(
        nine_desc
            .validate_payload_bytes(&511_u32.to_le_bytes())
            .is_ok()
    );
    assert_eq!(
        nine_desc.validate_payload_bytes(&512_u32.to_le_bytes()),
        Err(ScalarFieldViewError::NonCanonicalPayload {
            index: 0,
            value: 512,
            limit: 512,
        })
    );

    // 40-bit and 64-bit mappings use u64 carrier.
    let p64_desc = ScalarFieldViewDescriptor::from_mapping_point_domain(
        &types,
        &lane_dom,
        partial64_pt,
        Some(u64_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        13,
        1,
        true,
    )
    .expect("40-bit mapping descriptor");
    assert_eq!(p64_desc.kind, CompactScalarFieldKind::U64);
    assert_eq!(
        p64_desc.mapping_payload.unwrap().cardinality_limit,
        1_u64 << 40
    );
    let f64_desc = ScalarFieldViewDescriptor::from_mapping_point_domain(
        &types,
        &lane_dom,
        full64_pt,
        Some(u64_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        14,
        1,
        true,
    )
    .expect("64-bit mapping descriptor");
    assert_eq!(f64_desc.kind, CompactScalarFieldKind::U64);
    assert_eq!(f64_desc.mapping_payload.unwrap().cardinality_limit, 0);

    // Oversized (> 2^64) mapping is rejected.
    assert_eq!(
        ScalarFieldViewDescriptor::from_mapping_point_domain(
            &types,
            &lane_dom,
            oversized_pt,
            Some(u64_ty),
            MappingSource::OrdinalTable,
            FieldLayout::Compact,
            15,
            1,
            true,
        ),
        Err(ScalarFieldViewError::OversizedMappingCarrier)
    );

    // Closure-backed mapping is rejected.
    assert_eq!(
        ScalarFieldViewDescriptor::from_mapping_point_domain(
            &types,
            &lane_dom,
            board_pt,
            Some(u8_ty),
            MappingSource::Closure,
            FieldLayout::Compact,
            16,
            1,
            true,
        ),
        Err(ScalarFieldViewError::ClosureMappingRefused)
    );

    // Mismatched backing carrier types (i32, u32 for u8 board) are rejected.
    for wrong_ty in [i32_ty, u32_ty] {
        assert_eq!(
            ScalarFieldViewDescriptor::from_mapping_point_domain(
                &types,
                &lane_dom,
                board_pt,
                Some(wrong_ty),
                MappingSource::OrdinalTable,
                FieldLayout::Compact,
                17,
                1,
                true,
            ),
            Err(ScalarFieldViewError::CarrierTypeMismatch)
        );
    }

    // Mapping-domain key is refused.
    assert_eq!(
        ScalarFieldViewDescriptor::from_mapping_point_domain(
            &types,
            &board,
            board_pt,
            Some(u8_ty),
            MappingSource::OrdinalTable,
            FieldLayout::Compact,
            18,
            1,
            true,
        ),
        Err(ScalarFieldViewError::MappingDomain)
    );
}

#[test]
fn singleton_mapping_refuses_unknown_or_oversized_counts() {
    use radix_types::space_mapping_device::MappingSource;

    let mut types = TypeTable::new();
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let lane_dom = register_range_space(&mut types, 500, 501, 4);
    let unit = register_range_space(&mut types, 502, 503, 1);
    let empty = register_range_space(&mut types, 504, 505, 0);
    let bit = register_range_space(&mut types, 506, 507, 2);
    let cell65 = register_range_space(&mut types, 508, 509, 65);
    let cell129 = register_range_space(&mut types, 510, 511, 129);

    // Huge codomain (> 128-bit inline budget) from empty domain: output_radix is None -> refused.
    let huge_cod = register_mapping_space(&mut types, 520, cell129.clone(), bit.clone());
    let empty_to_huge = register_mapping_space(&mut types, 521, empty, huge_cod);
    let empty_to_huge_pt = types.point(empty_to_huge);
    assert_eq!(
        ScalarFieldViewDescriptor::from_mapping_point_domain(
            &types,
            &lane_dom,
            empty_to_huge_pt,
            Some(u8_ty),
            MappingSource::OrdinalTable,
            FieldLayout::Compact,
            20,
            1,
            true,
        ),
        Err(ScalarFieldViewError::UnsupportedElement)
    );

    // Huge domain (> 128-bit inline budget) into unit codomain: input_count is None -> refused.
    let huge_dom = register_mapping_space(&mut types, 522, cell129, bit);
    let huge_to_unit = register_mapping_space(&mut types, 523, huge_dom, unit.clone());
    let huge_to_unit_pt = types.point(huge_to_unit);
    assert_eq!(
        ScalarFieldViewDescriptor::from_mapping_point_domain(
            &types,
            &lane_dom,
            huge_to_unit_pt,
            Some(u8_ty),
            MappingSource::OrdinalTable,
            FieldLayout::Compact,
            21,
            1,
            true,
        ),
        Err(ScalarFieldViewError::UnsupportedElement)
    );

    // Domain > u64::MAX (2^65) into unit codomain: input_count overflows u64 -> refused.
    let wide_bit = register_range_space(&mut types, 512, 513, 2);
    let wide_dom = register_mapping_space(&mut types, 524, cell65, wide_bit);
    let wide_to_unit = register_mapping_space(&mut types, 525, wide_dom, unit.clone());
    let wide_to_unit_pt = types.point(wide_to_unit);
    assert_eq!(
        ScalarFieldViewDescriptor::from_mapping_point_domain(
            &types,
            &lane_dom,
            wide_to_unit_pt,
            Some(u8_ty),
            MappingSource::OrdinalTable,
            FieldLayout::Compact,
            22,
            1,
            true,
        ),
        Err(ScalarFieldViewError::UnsupportedElement)
    );

    // Ordinary small singleton (4 -> 1) still succeeds with exact counts (4, 1) and limit 1.
    let small_to_unit = register_mapping_space(&mut types, 526, lane_dom.clone(), unit);
    let small_to_unit_pt = types.point(small_to_unit);
    let desc = ScalarFieldViewDescriptor::from_mapping_point_domain(
        &types,
        &lane_dom,
        small_to_unit_pt,
        Some(u8_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        23,
        1,
        true,
    )
    .expect("small singleton succeeds");
    let payload = desc.mapping_payload.expect("singleton payload");
    assert_eq!(payload.cardinality_limit, 1);
    assert_eq!(payload.input_count, 4);
    assert_eq!(payload.output_radix, 1);
}
