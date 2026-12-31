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
