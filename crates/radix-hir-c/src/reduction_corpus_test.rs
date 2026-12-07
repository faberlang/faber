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
        let pin = format!("[case.targets.c]\ndiagnostics = [\"{code}\"]");
        let header = source.split_once("+++ faber").unwrap().0;
        assert!(header.contains(&pin), "{name}: missing C suite diagnostic");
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

#[test]
fn grouped_reference_programs_run_on_c() {
    for (name, source) in [
        (
            "reducta-pro-multikey-en",
            include_str!(
                "../../../corpus/reference/concept/reducta-pro-multikey-en/reducta-pro-multikey-en.fab"
            ),
        ),
        (
            "reducta-pro-multikey",
            include_str!(
                "../../../corpus/reference/concept/reducta-pro-multikey/reducta-pro-multikey.fab"
            ),
        ),
        (
            "reducta-pro",
            include_str!("../../../corpus/reference/concept/reducta-pro/reducta-pro.fab"),
        ),
    ] {
        let expected = source.split_once("+++ text stdout\n").unwrap().1;
        let code = crate::test_support::program(name, source);
        assert_eq!(crate::test_support::run_c_code(&code), expected, "{name}");
    }
}

#[test]
fn outer_locals_case_also_requires_kernel_scan_support() {
    let source = include_str!(
        "../../../corpus/reference/concept/reduction-outer-locals/reduction-outer-locals.fab"
    );
    let carried = "    let int total ← reduce from values carry 0 as acc let x {\n        return acc + x + offset\n    }";
    assert!(source.contains(carried));
    let without_carried = source.replace(carried, "    let int total ← 0");
    let result =
        crate::test_support::compile_c("outer-locals-without-carried.fab", &without_carried);
    assert!(result.output.is_none());
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| d.severity == radix_diagnostics::Severity::Error)
        .collect();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(errors[0].code, Some("E1765"));
    assert!(errors[0].args.iter().any(|arg| arg.name == "construct"
        && arg.value == "kernel without a verified C grid-reduction execution plan"));
}

#[test]
fn carried_fault_references_handle_direct_fault_without_fold() {
    for (name, source, carried, direct) in [
        (
            "fault-en",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-fault-en/reducta-carry-fault-en.fab"
            ),
            "reduce from [3, 4, -1, 8] carry 0 as acc let x {\n            let int v ← accept_positive(x)\n            return acc + v\n        }",
            "accept_positive(-1)",
        ),
        (
            "fault-la",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-fault-la/reducta-carry-fault-la.fab"
            ),
            "reducta ex [3, 4, -1, 8] fer 0 ut acc sit x {\n            sit numerus v ← accipe_positivum(x)\n            redde acc + v\n        }",
            "accipe_positivum(-1)",
        ),
    ] {
        assert!(source.contains(carried), "{name}");
        let edited = source.replace(carried, direct);
        let expected = source.split_once("+++ text stdout\n").unwrap().1;
        let code = crate::test_support::program(name, &edited);
        assert_eq!(crate::test_support::run_c_code(&code), expected, "{name}");
    }
}

#[test]
fn first_kernel_reference_host_twin_runs_without_kernel() {
    let source = include_str!(
        "../../../corpus/reference/concept/reducta-first-kernel-en/reducta-first-kernel-en.fab"
    );
    let mut edited = source.to_owned();
    let first = edited.find("kernel t_first(").unwrap();
    let last = edited.find("fn p_first(").unwrap();
    edited.replace_range(first..last, "");
    let expected = source.split_once("+++ text stdout\n").unwrap().1;
    let code = crate::test_support::program("first-host-twin.fab", &edited);
    assert_eq!(crate::test_support::run_c_code(&code), expected);
}

#[test]
fn argument_reference_flat_forms_run_without_tuple_functions() {
    let source = include_str!("../../../corpus/reference/concept/reducta-arg/reducta-arg.fab");
    let start = source.find("functio optimum_plana").unwrap();
    let end = source.find("functio optimum_vacua").unwrap();
    let mut edited = source.to_owned();
    edited.replace_range(start..end, "");
    let start = edited.find("    sit iuncta<numerus, numerus> hi").unwrap();
    let end = edited.find("    nota optimum_vacua()").unwrap();
    edited.replace_range(start..end, "");
    let code = crate::test_support::program("arg-without-tuples.fab", &edited);
    assert_eq!(
        crate::test_support::run_c_code(&code),
        "0\n1\n1\n1\nnihil\n"
    );
}
