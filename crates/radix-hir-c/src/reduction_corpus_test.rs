//! First C-driver refusal for reference reductions. These source compilations do not
//! establish suite-level outcomes or expose additional blockers after the first refusal.

#[test]
fn reference_reduction_first_refusals_are_named() {
    let cases: &[(&str, &str, &str, &str)] = &[
        (
            "reference/concept/reducta-arg/reducta-arg.fab",
            include_str!("../../../corpus/reference/concept/reducta-arg/reducta-arg.fab"),
            "E1765",
            "tuple type",
        ),
        (
            "reference/concept/reducta-carry-fault-en/reducta-carry-fault-en.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-fault-en/reducta-carry-fault-en.fab"
            ),
            "E0019",
            "",
        ),
        (
            "reference/concept/reducta-carry-fault-la/reducta-carry-fault-la.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-fault-la/reducta-carry-fault-la.fab"
            ),
            "E0019",
            "",
        ),
        (
            "reference/concept/reducta-carry-fields-en/reducta-carry-fields-en.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-fields-en/reducta-carry-fields-en.fab"
            ),
            "E0019",
            "",
        ),
        (
            "reference/concept/reducta-carry-fields-la/reducta-carry-fields-la.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-fields-la/reducta-carry-fields-la.fab"
            ),
            "E0019",
            "",
        ),
        (
            "reference/concept/reducta-carry-heads-en/reducta-carry-heads-en.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-heads-en/reducta-carry-heads-en.fab"
            ),
            "E0019",
            "",
        ),
        (
            "reference/concept/reducta-carry-heads-la/reducta-carry-heads-la.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-heads-la/reducta-carry-heads-la.fab"
            ),
            "E0019",
            "",
        ),
        (
            "reference/concept/reducta-carry-nesting-en/reducta-carry-nesting-en.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-nesting-en/reducta-carry-nesting-en.fab"
            ),
            "E0019",
            "",
        ),
        (
            "reference/concept/reducta-carry-nesting-la/reducta-carry-nesting-la.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-nesting-la/reducta-carry-nesting-la.fab"
            ),
            "E0019",
            "",
        ),
        (
            "reference/concept/reducta-carry-nullable-en/reducta-carry-nullable-en.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-nullable-en/reducta-carry-nullable-en.fab"
            ),
            "E0019",
            "",
        ),
        (
            "reference/concept/reducta-carry-nullable-la/reducta-carry-nullable-la.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-nullable-la/reducta-carry-nullable-la.fab"
            ),
            "E0019",
            "",
        ),
        (
            "reference/concept/reducta-carry-range-lockstep-en/reducta-carry-range-lockstep-en.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-range-lockstep-en/reducta-carry-range-lockstep-en.fab"
            ),
            "E0019",
            "",
        ),
        (
            "reference/concept/reducta-carry-range-lockstep-la/reducta-carry-range-lockstep-la.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-range-lockstep-la/reducta-carry-range-lockstep-la.fab"
            ),
            "E0019",
            "",
        ),
        (
            "reference/concept/reducta-carry-roundtrip-en/reducta-carry-roundtrip-en.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-roundtrip-en/reducta-carry-roundtrip-en.fab"
            ),
            "E0019",
            "",
        ),
        (
            "reference/concept/reducta-carry-roundtrip-la/reducta-carry-roundtrip-la.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-roundtrip-la/reducta-carry-roundtrip-la.fab"
            ),
            "E0019",
            "",
        ),
        (
            "reference/concept/reducta-carry-states-en/reducta-carry-states-en.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-states-en/reducta-carry-states-en.fab"
            ),
            "E0019",
            "",
        ),
        (
            "reference/concept/reducta-carry-states-la/reducta-carry-states-la.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-states-la/reducta-carry-states-la.fab"
            ),
            "E0019",
            "",
        ),
        (
            "reference/concept/reducta-filum-en/reducta-filum-en.fab",
            include_str!("../../../corpus/reference/concept/reducta-filum-en/reducta-filum-en.fab"),
            "E1765",
            "kernel without a verified C grid-reduction execution plan",
        ),
        (
            "reference/concept/reducta-first-kernel-en/reducta-first-kernel-en.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-first-kernel-en/reducta-first-kernel-en.fab"
            ),
            "E1765",
            "grid reduction outside the C floating subset",
        ),
        (
            "reference/concept/reducta-lockstep-kernel-en/reducta-lockstep-kernel-en.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-lockstep-kernel-en/reducta-lockstep-kernel-en.fab"
            ),
            "E1765",
            "kernel without a verified C grid-reduction execution plan",
        ),
        (
            "reference/concept/reducta-pro-multikey-en/reducta-pro-multikey-en.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-pro-multikey-en/reducta-pro-multikey-en.fab"
            ),
            "E1765",
            "tensor axis reduction outside the C grouped subset",
        ),
        (
            "reference/concept/reducta-pro-multikey/reducta-pro-multikey.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-pro-multikey/reducta-pro-multikey.fab"
            ),
            "E1765",
            "tensor axis reduction outside the C grouped subset",
        ),
        (
            "reference/concept/reducta-pro/reducta-pro.fab",
            include_str!("../../../corpus/reference/concept/reducta-pro/reducta-pro.fab"),
            "E1765",
            "tensor axis reduction key outside a coordinate path",
        ),
        (
            "reference/concept/reducta-range-kernel-en/reducta-range-kernel-en.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-range-kernel-en/reducta-range-kernel-en.fab"
            ),
            "E1765",
            "kernel without a verified C grid-reduction execution plan",
        ),
        (
            "reference/concept/reduction-outer-locals/reduction-outer-locals.fab",
            include_str!(
                "../../../corpus/reference/concept/reduction-outer-locals/reduction-outer-locals.fab"
            ),
            "E0019",
            "",
        ),
    ];
    for (name, source, code, construct) in cases {
        let result = crate::test_support::compile_c(name, source);
        assert!(result.output.is_none(), "{name} unexpectedly emitted C");
        let errors: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.severity == radix_diagnostics::Severity::Error)
            .collect();
        assert_eq!(errors.len(), 1, "{name}: {errors:?}");
        assert_eq!(errors[0].code, Some(*code), "{name}");
        if !construct.is_empty() {
            let arg = |key| {
                errors[0]
                    .args
                    .iter()
                    .find(|arg| arg.name == key)
                    .map(|arg| arg.value.as_str())
            };
            assert_eq!(arg("construct"), Some(*construct), "{name}");
            assert_eq!(arg("target"), Some("c"), "{name}");
            assert_eq!(arg("issue"), Some("c_target_unsupported_not_yet"), "{name}");
        } else {
            assert!(
                errors[0]
                    .args
                    .iter()
                    .any(|arg| arg.name == "target" && arg.value == "HirC"),
                "{name}"
            );
        }
    }
}

#[test]
fn lockstep_reference_declarations_compile_on_c() {
    for (name, source) in [
        (
            "roundtrip-en",
            include_str!(
                "../../../corpus/reference/concept/reducta-lockstep-roundtrip-en/reducta-lockstep-roundtrip-en.fab"
            ),
        ),
        (
            "roundtrip-la",
            include_str!(
                "../../../corpus/reference/concept/reducta-lockstep-roundtrip-la/reducta-lockstep-roundtrip-la.fab"
            ),
        ),
        (
            "lockstep-check",
            include_str!(
                "../../../corpus/reference/concept/reducta-range-en/reducta-lockstep-check.fab"
            ),
        ),
    ] {
        let code = crate::test_support::program(name, source);
        crate::test_support::build_c_object(&code);
    }
}

#[test]
fn lockstep_reference_programs_run_on_c() {
    for (name, source) in [
        (
            "lockstep-en",
            include_str!(
                "../../../corpus/reference/concept/reducta-lockstep-en/reducta-lockstep-en.fab"
            ),
        ),
        (
            "lockstep-la",
            include_str!(
                "../../../corpus/reference/concept/reducta-lockstep-la/reducta-lockstep-la.fab"
            ),
        ),
    ] {
        let expected = source.split_once("+++ text stdout\n").unwrap().1;
        let code = crate::test_support::program(name, source);
        assert_eq!(crate::test_support::run_c_code(&code), expected, "{name}");
    }
}

#[test]
fn first_reference_programs_run_on_c() {
    for (name, source) in [
        (
            "first-en",
            include_str!("../../../corpus/reference/concept/reducta-first-en/reducta-first-en.fab"),
        ),
        (
            "first-la",
            include_str!("../../../corpus/reference/concept/reducta-first/reducta-first.fab"),
        ),
    ] {
        let expected = source.split_once("+++ text stdout\n").unwrap().1;
        let code = crate::test_support::program(name, source);
        assert_eq!(crate::test_support::run_c_code(&code), expected, "{name}");
    }
}
