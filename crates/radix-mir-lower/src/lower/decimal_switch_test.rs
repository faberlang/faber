//! Decimal integer switch patterns retain their scaled MIR carriers.

use super::*;

#[test]
fn decimal_integer_switch_patterns_use_scaled_carriers() {
    let case = include_str!("../../../../corpus/behavior/decimal-comparison/integer-switch-patterns/main.fab");
    let source = case.split_once("+++ faber\n").unwrap().1;
    super::range_lockstep_pipeline_test::with_lowered_case_allow_empty(source, "en", |validated| {
        let switches: Vec<_> = validated
            .program()
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .filter_map(|block| match &block.terminator.kind {
                MirTerminatorKind::Switch { cases, .. } => Some(cases),
                _ => None,
            })
            .collect();
        assert_eq!(switches.len(), 3);
        for cases in &switches[..2] {
            assert_eq!(cases.len(), 2);
            assert_eq!(
                cases[0].value,
                MirConstant::Decimal { carrier: 25_500_000_000, bits: 64, scale: 8 }
            );
            assert_eq!(
                cases[1].value,
                MirConstant::Decimal { carrier: -25_500_000_000, bits: 64, scale: 8 }
            );
        }
        let narrow = &switches[2];
        assert_eq!(narrow.len(), 2);
        assert_eq!(narrow[0].value, MirConstant::Decimal { carrier: 25_500, bits: 32, scale: 2 });
        assert_eq!(narrow[1].value, MirConstant::Decimal { carrier: -25_500, bits: 32, scale: 2 });
    });
}
