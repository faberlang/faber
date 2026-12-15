#![cfg(feature = "private-tests")]
//! Literal conversions construct register aggregates directly.

use super::byte_slice_view_pipeline_test::with_lowered_case;
use radix_mir::{
    MirAggregateFields, MirAggregateItem, MirAggregateKind, MirConstant, MirOperand, MirPlaceBase, MirStatementKind,
    MirValueKind,
};
use radix_types::Type;

#[test]
fn literal_register_construction() {
    let source = r#"
fn element(f32 x) → f32 { return x }
main {
    let vf32[4] v ↤ [element(1.0), element(2.0), element(3.0), element(4.0)]
    let vf32[4] u ← [element(5.0), element(6.0), element(7.0), element(8.0)] ↦ vf32[4]
    let mf32[2, 2] m ↤ [[element(9.0), element(10.0)], [element(11.0), element(12.0)]]
    let mf32[2, 2] n ← [[element(13.0), element(14.0)], [element(15.0), element(16.0)]] ↦ mf32[2, 2]
}
"#;
    with_lowered_case(source, "en", false, |program, types| {
        // This fixture has no collection operations at all. Reject every runtime
        // call as well as array construction and array-typed storage, so both
        // allocation/append and conversion/flatten detours are excluded.
        let main = program.functions.last().expect("main");
        assert!(
            main.locals
                .iter()
                .all(|local| !matches!(types.get(local.ty.semantic_id()), Type::Array(_)))
        );
        assert!(
            main.temps
                .iter()
                .all(|temp| !matches!(types.get(temp.ty.semantic_id()), Type::Array(_)))
        );
        let mut constants = Vec::new();
        let mut calls = Vec::new();
        let mut groups = Vec::new();
        for statement in main.blocks.iter().flat_map(|block| &block.statements) {
            match &statement.kind {
                MirStatementKind::RuntimeCall { call, .. } => panic!("unexpected runtime call: {call:?}"),
                MirStatementKind::Assign { place, value } => {
                    if let MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(value))) = &value.kind {
                        constants.push((place.clone(), *value));
                    }
                }
                MirStatementKind::Call { destination: Some(place), args, .. } => {
                    let [MirOperand::Temp(arg)] = args.as_slice() else {
                        panic!("unexpected call args: {args:?}")
                    };
                    let value = constants
                        .iter()
                        .find_map(|(place, value)| {
                            (place.base == MirPlaceBase::Temp(*arg) && place.projections.is_empty()).then_some(*value)
                        })
                        .expect("call argument's literal");
                    calls.push((place.clone(), value));
                }
                MirStatementKind::Construct { aggregate, .. } => {
                    assert!(
                        matches!(aggregate.kind, MirAggregateKind::Vector | MirAggregateKind::Matrix),
                        "unexpected aggregate: {aggregate:?}"
                    );
                    let MirAggregateFields::Ordered(fields) = &aggregate.fields else {
                        panic!("unordered aggregate")
                    };
                    let values: Vec<_> = fields
                        .iter()
                        .map(|field| {
                            let MirAggregateItem::Operand(MirOperand::Temp(temp)) = field else {
                                panic!("unexpected field: {field:?}")
                            };
                            calls
                                .iter()
                                .find_map(|(place, value)| {
                                    (place.base == MirPlaceBase::Temp(*temp) && place.projections.is_empty())
                                        .then_some(*value)
                                })
                                .expect("field must be an earlier call result")
                        })
                        .collect();
                    groups.push((aggregate.kind.clone(), values));
                }
                other => panic!("unexpected statement: {other:?}"),
            }
        }
        assert_eq!(
            calls.iter().map(|(_, value)| *value).collect::<Vec<_>>(),
            (1..=16).map(f64::from).collect::<Vec<_>>(),
            "each operand evaluated once in source order"
        );
        assert_eq!(
            groups,
            vec![
                (MirAggregateKind::Vector, vec![1.0, 2.0, 3.0, 4.0]),
                (MirAggregateKind::Vector, vec![5.0, 6.0, 7.0, 8.0]),
                (MirAggregateKind::Matrix, vec![9.0, 10.0, 11.0, 12.0]),
                (MirAggregateKind::Matrix, vec![13.0, 14.0, 15.0, 16.0]),
            ]
        );
    });
}
