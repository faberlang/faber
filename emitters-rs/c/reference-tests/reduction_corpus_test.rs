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
            "reference/concept/reducta-carry-roundtrip-en/reducta-carry-roundtrip-en.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-roundtrip-en/reducta-carry-roundtrip-en.fab"
            ),
            "E1765",
            "lockstep source that is not a list",
        ),
        (
            "reference/concept/reducta-carry-roundtrip-la/reducta-carry-roundtrip-la.fab",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-roundtrip-la/reducta-carry-roundtrip-la.fab"
            ),
            "E1765",
            "lockstep source that is not a list",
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
            "E1765",
            "kernel without a verified C grid-reduction execution plan",
        ),
    ];
    for (name, source, code, construct) in cases {
        assert!(!construct.is_empty(), "{name}");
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
fn carried_state_reference_programs_run_on_c() {
    for name in [
        "reducta-carry-fault-en",
        "reducta-carry-fault-la",
        "reducta-carry-fields-en",
        "reducta-carry-fields-la",
        "reducta-carry-heads-en",
        "reducta-carry-heads-la",
        "reducta-carry-nesting-en",
        "reducta-carry-nesting-la",
        "reducta-carry-nullable-en",
        "reducta-carry-nullable-la",
        "reducta-carry-states-en",
        "reducta-carry-states-la",
    ] {
        let source = std::fs::read_to_string(format!(
            "{}/../../corpus/reference/concept/{name}/{name}.fab",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        assert!(
            !source.contains("[case.targets.c]"),
            "{name}: a carried fold runs on C and needs no diagnostic pin"
        );
        let expected = source.split_once("+++ text stdout\n").unwrap().1;
        let code = crate::test_support::program(name, &source);
        assert_eq!(crate::test_support::run_c_code(&code), expected, "{name}");
    }
}

#[test]
fn carried_declaration_references_compile_on_c() {
    for name in [
        "reducta-carry-range-lockstep-en",
        "reducta-carry-range-lockstep-la",
    ] {
        let source = std::fs::read_to_string(format!(
            "{}/../../corpus/reference/concept/{name}/{name}.fab",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        assert!(!source.contains("[case.targets.c]"), "{name}");
        let code = crate::test_support::program(name, &source);
        crate::test_support::build_c_object(&code);
    }
}

#[test]
fn carried_first_kernel_reference_host_twin_runs_without_kernel() {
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

#[test]
fn carried_fold_over_a_text_source_is_refused_by_name() {
    let source = r#"main {
    let int total ← reduce from "abc" carry 0 as acc let c {
        return acc + 1
    }
    print total
}
"#;
    let result = crate::test_support::compile_c("carried-text-source.fab", source);
    assert!(result.output.is_none(), "unexpectedly emitted C");
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| d.severity == radix_diagnostics::Severity::Error)
        .collect();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(errors[0].code, Some("E1765"));
    assert!(
        errors[0].args.iter().any(|arg| arg.name == "construct"
            && arg.value == "carried-state reduction over a text source")
    );
}

#[test]
fn carried_return_inside_a_nested_loop_is_refused_by_name() {
    let source = r#"main {
    let int total ← reduce from [1, 2, 3] carry 0 as acc let x {
        for from [1, 2] let k {
            return acc + k
        }
        return acc
    }
    print total
}
"#;
    let result = crate::test_support::compile_c("carried-nested-return.fab", source);
    assert!(result.output.is_none(), "unexpectedly emitted C");
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| d.severity == radix_diagnostics::Severity::Error)
        .collect();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(errors[0].code, Some("E1765"));
    assert!(errors[0].args.iter().any(|arg| arg.name == "construct"
        && arg.value == "carried-state return inside a nested loop or closure"));
    assert!(
        errors[0]
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "c_target_unsupported_not_yet")
    );
}

#[test]
fn carried_roundtrip_heads_are_classified_individually() {
    for (name, source, marker) in [
        (
            "en",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-roundtrip-en/reducta-carry-roundtrip-en.fab"
            ),
            "@ public\n",
        ),
        (
            "la",
            include_str!(
                "../../../corpus/reference/concept/reducta-carry-roundtrip-la/reducta-carry-roundtrip-la.fab"
            ),
            "@ publica\n",
        ),
    ] {
        let (header, body) = source.split_once("+++ faber\n").unwrap();
        let heads: Vec<_> = body
            .split(marker)
            .filter(|part| !part.trim().is_empty())
            .collect();
        assert_eq!(heads.len(), 6, "{name}");
        for (index, head) in heads.iter().enumerate() {
            let isolated = format!("{header}+++ faber\n{marker}{head}");
            let result = crate::test_support::compile_c(name, &isolated);
            let errors: Vec<_> = result
                .diagnostics
                .iter()
                .filter(|d| d.severity == radix_diagnostics::Severity::Error)
                .collect();
            if index == 1 || index == 2 {
                assert!(result.output.is_none(), "{name} head {index}");
                assert_eq!(errors.len(), 1, "{name} head {index}: {errors:?}");
                assert_eq!(errors[0].code, Some("E1765"));
                for (key, value) in [
                    ("construct", "lockstep source that is not a list"),
                    ("target", "c"),
                    ("issue", "c_target_unsupported_not_yet"),
                ] {
                    assert!(
                        errors[0]
                            .args
                            .iter()
                            .any(|arg| arg.name == key && arg.value == value),
                        "{name} head {index}: {errors:?}"
                    );
                }
            } else {
                assert!(errors.is_empty(), "{name} head {index}: {errors:?}");
                let code = crate::test_support::program(name, &isolated);
                let function = head
                    .split('(')
                    .next()
                    .unwrap()
                    .split_whitespace()
                    .last()
                    .unwrap();
                assert!(
                    code.contains(function),
                    "{name} head {index}: declaration absent: {function}"
                );
                crate::test_support::build_c_object(&code);
            }
        }
        // Remove only the first failing fold, retaining the surrounding declaration
        // and its later authored folds so they reach the C emitter.
        let (first_stmt, second_stmt, replacement, mixed_stmt, final_stmt, mixed_replacement) =
            if name == "en" {
                (
                    "    let int paired ←",
                    "    return reduce from xs with ys",
                    "    let int paired ← 0\n",
                    "    let int mixed ←",
                    "    return reduce from xs, from zs carry mixed",
                    "    let int mixed ← grid\n",
                )
            } else {
                (
                    "    sit numerus paria ←",
                    "    redde reducta ex xs cum ys",
                    "    sit numerus paria ← 0\n",
                    "    sit numerus mixta ←",
                    "    redde reducta ex xs, ex zs fer mixta",
                    "    sit numerus mixta ← cratis\n",
                )
            };
        for (index, start, end, replacement, expected) in [
            (
                1,
                first_stmt,
                second_stmt,
                replacement,
                Some("lockstep source that is not a list"),
            ),
            (2, mixed_stmt, final_stmt, mixed_replacement, None),
        ] {
            let mut isolated = format!("{header}+++ faber\n{marker}{}", heads[index]);
            let start = isolated.find(start).unwrap();
            let end = isolated.find(end).unwrap();
            isolated.replace_range(start..end, replacement);
            if let Some(construct) = expected {
                assert_eq!(
                    crate::test_support::rejected_construct(name, &isolated),
                    construct
                );
            } else {
                let code = crate::test_support::program(name, &isolated);
                crate::test_support::build_c_object(&code);
            }
        }
    }
}

#[test]
fn additional_reference_reduction_blocks_are_classified() {
    let source =
        include_str!("../../../corpus/reference/concept/reducta-filum-en/reducta-filum-en.fab");
    let start = source.find("kernel t_max(").unwrap();
    let end = source.find("fn p_max(").unwrap();
    let mut host = source.to_owned();
    host.replace_range(start..end, "");
    let expected = source.split_once("+++ text stdout\n").unwrap().1;
    let code = crate::test_support::program("filum-host.fab", &host);
    assert_eq!(crate::test_support::run_c_code(&code), expected);

    let source = include_str!(
        "../../../corpus/reference/concept/reduction-outer-locals/reduction-outer-locals.fab"
    );
    let start = source.find("@ public\nkernel").unwrap();
    let end = source.find("main {").unwrap();
    let mut host = source.to_owned();
    host.replace_range(start..end, "");
    let start = host.find("    let tf32[4] xs").unwrap();
    let end = host[start..].find("\n}").unwrap() + start;
    host.replace_range(start..end, "");
    assert_eq!(
        crate::test_support::rejected_construct("outer-host.fab", &host),
        "capturing closure"
    );
    let start = host.find("    let int direction").unwrap();
    let end = host[start..].find("\n}").unwrap() + start;
    host.replace_range(start..end, "");
    let code = crate::test_support::program("outer-folds.fab", &host);
    assert_eq!(crate::test_support::run_c_code(&code), "33\n36\n");
}

#[test]
fn reference_kernel_declarations_are_classified_individually() {
    let source =
        include_str!("../../../corpus/reference/concept/reducta-filum-en/reducta-filum-en.fab");
    let starts = [
        "kernel t_max(",
        "kernel t_min(",
        "kernel t_product(",
        "kernel t_argmax(",
        "kernel t_argmin(",
        "kernel t_count(",
        "kernel t_any(",
        "kernel t_all(",
    ];
    for (i, start) in starts.iter().enumerate() {
        let first = source.find(start).unwrap();
        let last = source
            .find(
                starts
                    .get(i + 1)
                    .copied()
                    .unwrap_or("@ public\nkernel entry"),
            )
            .unwrap();
        let isolated = format!(
            "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\n{}",
            &source[first..last]
        );
        if i < 5 {
            let code = crate::test_support::program(start, &isolated);
            assert!(
                code.contains(start.trim_start_matches("kernel ").trim_end_matches('(')),
                "{start}: declaration absent"
            );
            crate::test_support::build_c_object(&code);
        } else {
            assert_eq!(
                crate::test_support::rejected_construct(start, &isolated),
                "grid reduction outside the C floating subset"
            );
        }
    }

    let source = include_str!(
        "../../../corpus/reference/concept/reducta-range-kernel-en/reducta-range-kernel-en.fab"
    );
    let starts = ["kernel matmul<", "kernel rampsum<", "kernel fill<"];
    let calls = [
        "mut tensor<f32, [2, 3]> x ← tensor<f32, [2, 3]> {}\n    mut tensor<f32, [3, 2]> w ← tensor<f32, [3, 2]> {}\n    mut tensor<f32, [2, 2]> y ← tensor<f32, [2, 2]> {}\n    matmul(x, w, mut y)",
        "mut tensor<f32, [2, 2]> y ← tensor<f32, [2, 2]> {}\n    mut tensor<f32, [2]> s ← tensor<f32, [2]> {}\n    rampsum(y, mut s)",
        "mut tensor<f32, [2, 3]> x ← tensor<f32, [2, 3]> {}\n    fill(mut x, 1)\n    assert x[[0, 0]] ≅ -0.5\n    assert x[[1, 2]] ≅ -1.0",
    ];
    for (i, start) in starts.iter().enumerate() {
        let first = source.find(start).unwrap();
        let last = source
            .find(starts.get(i + 1).copied().unwrap_or("main {"))
            .unwrap();
        let declaration = source[first..last]
            .trim_end()
            .trim_end_matches("@ public")
            .trim_end();
        let isolated = format!(
            "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\n{declaration}\nmain {{\n    {}\n}}\n",
            calls[i]
        );
        if i == 2 {
            let code = crate::test_support::program(start, &isolated);
            assert_eq!(crate::test_support::run_c_code(&code), "");
        } else {
            let expected = if i == 0 {
                "kernel without a verified C grid-reduction execution plan"
            } else {
                "lane kernel nested loop"
            };
            assert_eq!(
                crate::test_support::rejected_construct(start, &isolated),
                expected
            );
        }
    }
}
