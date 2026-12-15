#![cfg(feature = "private-tests")]
//! Scaled views retain their physical operands through direct MIR lowering.

use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
use radix_mir::{MirIntrinsic, MirStatementKind};
use radix_types::scaled_contraction::{GroupWidth, ScaledOrientation};

#[test]
fn scaled_contraction_source_lowers_to_fused_mir() {
    let case = include_str!("../../../../corpus/behavior/scaled-contraction/literal-groups-fuse/main.fab");
    let source = case.split_once("+++ faber\n").unwrap().1;
    let cases = [
        (source.to_owned(), ScaledOrientation::Left, true),
        (
            "functio f(ti8[2, 4] w, tf32[2, 2] s, tf32[4] x) → tf32[2] { redde w.scaled(s) ⋅ x }".to_owned(),
            ScaledOrientation::Left,
            false,
        ),
        (
            "functio f(ti8[2, 4] w, tf32[2, 2] s, tf32[2] x) → tf32[4] { redde w.scaled(s).transpose() ⋅ x }"
                .to_owned(),
            ScaledOrientation::TransposedLeft,
            false,
        ),
        (
            "functio f(ti8[2, 4] w, tf32[2, 2] s, tf32[3, 4] x) → tf32[3, 2] { redde x ⋅ w.scaled(s).transpose() }"
                .to_owned(),
            ScaledOrientation::TransposedRight,
            false,
        ),
        (
            "functio f(ti8[2, 4] w, tf32[2, 2] s, tf32[3, 2] x) → tf32[3, 4] { redde x ⋅ w.scaled(s) }".to_owned(),
            ScaledOrientation::UntransposedRight,
            false,
        ),
    ];
    for (source, orientation, bias) in cases {
        with_lowered_case_mode_and_interner(&source, "la", false, false, |validated, _| {
            let calls: Vec<_> = validated
                .program()
                .functions
                .iter()
                .flat_map(|function| &function.blocks)
                .flat_map(|block| &block.statements)
                .filter_map(|statement| match &statement.kind {
                    MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                        MirIntrinsic::ScaledContraction(contract) => Some((call, contract)),
                        _ => None,
                    },
                    _ => None,
                })
                .collect();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].0.args.len(), if bias { 4 } else { 3 });
            assert_eq!(calls[0].1.operand.biases.is_some(), bias);
            assert_eq!(calls[0].1.orientation, orientation);
            assert_eq!(calls[0].1.evidence.group_width, GroupWidth::Literal(2));
        });
    }
}

#[test]
fn generic_scaled_contraction_specializes_payload_types() {
    let source = r#"
functio scaled<magnitudo N>(tensor<i8, [N, 4]> w, tensor<f32, [N, 2]> s, tensor<f32, [N, 2]> b, tensor<f32, [4]> x) → tensor<f32, [N]> {
    redde w.scaled(s, b) ⋅ x
}
functio caller(tensor<i8, [3, 4]> w, tensor<f32, [3, 2]> s, tensor<f32, [3, 2]> b, tensor<f32, [4]> x) → tensor<f32, [3]> {
    redde scaled<magnitudo 3>(w, s, b, x)
}
incipit {
    sit tensor<i8, [3, 4]> w ← vacua
    sit tensor<f32, [3, 2]> s ← vacua
    sit tensor<f32, [3, 2]> b ← vacua
    sit tensor<f32, [4]> x ← vacua
    sit tensor<f32, [3]> result ← caller(w, s, b, x)
}
"#;
    with_lowered_case_mode_and_interner(source, "la", false, false, |validated, _| {
        let types = &validated.validation().types;
        let calls: Vec<_> = validated
            .program()
            .functions
            .iter()
            .flat_map(|function| {
                function.blocks.iter().flat_map(move |block| {
                    block
                        .statements
                        .iter()
                        .filter_map(move |statement| match &statement.kind {
                            MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                                MirIntrinsic::ScaledContraction(contract) => Some((function, call, contract)),
                                _ => None,
                            },
                            _ => None,
                        })
                })
            })
            .collect();
        assert_eq!(calls.len(), 1);
        let (function, call, contract) = calls[0];
        let argument_types: Vec<_> = call
            .args
            .iter()
            .map(|arg| {
                let radix_mir::MirOperand::Temp(id) = arg else {
                    panic!("expected temp operand: {arg:?}")
                };
                function
                    .temps
                    .iter()
                    .find(|temp| temp.id == *id)
                    .unwrap()
                    .ty
                    .semantic_id()
            })
            .collect();
        assert_eq!(contract.argument_types().collect::<Vec<_>>(), argument_types);
        for (ty, dimensions) in [
            (contract.operand.weights, [3, 4]),
            (contract.operand.scales, [3, 2]),
            (contract.operand.biases.unwrap(), [3, 2]),
        ] {
            let radix_types::Type::Tensor(_, shape) = types.get(ty) else {
                panic!("expected tensor")
            };
            let radix_types::IndexExpr::Tuple(axes) = types.get_index(*shape) else {
                panic!("expected shape")
            };
            assert_eq!(axes.len(), 2);
            for (axis, expected) in axes.iter().zip(dimensions) {
                assert_eq!(types.get_index(*axis), &radix_types::IndexExpr::Literal(expected));
            }
        }
        let radix_types::Type::Tensor(element, _) = types.get(contract.operand.scales) else {
            unreachable!()
        };
        assert_eq!(contract.element, *element);
    });
}
