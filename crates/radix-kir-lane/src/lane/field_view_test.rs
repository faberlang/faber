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
