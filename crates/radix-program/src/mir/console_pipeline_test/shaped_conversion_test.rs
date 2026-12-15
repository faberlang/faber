use super::*;
#[test]
fn shaped_fallback_emits_for_policies_defaults_and_all_host_families() {
    use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
    for (fixture, locale) in [
        (
            include_str!(
                "../../../../../corpus/behavior/shaped-conversio/default-accepts/main.fab"
            ),
            "la",
        ),
        (
            include_str!(
                "../../../../../corpus/behavior/shaped-conversio/runtime-elementwise/main.fab"
            ),
            "en",
        ),
        (
            include_str!(
                "../../../../../corpus/behavior/shaped-conversio/single-evaluation/main.fab"
            ),
            "en",
        ),
    ] {
        let body = fixture
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("+++ text stdout")
            .unwrap()
            .0;
        with_lowered_case_mode_and_interner(body, locale, true, false, |validated, interner| {
            let object =
                radix_mir_clif::emit_object_with_device(validated, interner, &Default::default())
                    .unwrap_or_else(|err| panic!("host shaped conversion: {err:?}"));
            assert!(!object.bytes.is_empty());
            if locale == "en" && body.contains("via ceil") {
                let statements = validated
                    .program()
                    .functions
                    .iter()
                    .flat_map(|f| &f.blocks)
                    .flat_map(|b| &b.statements);
                assert_eq!(
                    statements
                        .filter(|s| matches!(s.kind, MirStatementKind::Call { .. }))
                        .count(),
                    1
                );
                let casts = casts(validated.program(), validated.validation().types.as_table());
                let cast = casts
                    .iter()
                    .find(|cast| cast.flavor == MirConversionFlavor::Shaped)
                    .expect("shaped cast");
                assert_eq!(cast.params.len(), 1);
                assert!(cast.recovery.is_some());
            }
        });
    }
}

#[test]
fn reference_tensor_conversions_lower_and_emit_for_clif() {
    use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
    for case in [
        include_str!("../../../../../corpus/reference/method/tensor/axis-int-mean.fab"),
        include_str!("../../../../../corpus/reference/operator-group/tensor/lift-arith.fab"),
        include_str!("../../../../../corpus/reference/type/trapped/authored-narrowing.fab"),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout")
            .unwrap()
            .0;
        with_lowered_case_mode_and_interner(source, "en", true, false, |validated, interner| {
            let casts = casts(validated.program(), validated.validation().types.as_table());
            assert!(
                casts
                    .iter()
                    .any(|cast| cast.flavor == MirConversionFlavor::Shaped),
                "{casts:?}"
            );
            let object =
                radix_mir_clif::emit_object_with_device(validated, interner, &Default::default())
                    .expect("tensor conversion host emission");
            assert!(!object.bytes.is_empty());
        });
    }
}

fn casts<'a>(program: &'a MirProgram, _: &radix_types::TypeTable) -> Vec<&'a MirConversion> {
    program
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.statements)
        .filter_map(|s| match &s.kind {
            MirStatementKind::RuntimeCall {
                call:
                    MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(c),
                        ..
                    },
                ..
            } => Some(c),
            _ => None,
        })
        .collect()
}
