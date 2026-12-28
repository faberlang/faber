use super::*;
use radix::module::lexer::Symbol;
use radix_types::{
    DefId, IndexExpr, SpaceAxisDomain, SpaceAxisSpec, SpacePredicateBinOp, SpacePredicateExpr,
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
