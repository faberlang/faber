#![cfg(feature = "private-tests")]
//! Pipeline regressions for path-sensitive failable-promise obligations.

use crate::{PassConfig, Target, test_support};

#[test]
fn promise_flow_corpus_cases() {
    for (source, rejected) in [
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/accepts-failable-promise-while-continue/main.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-while-continue-overwrite/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/accepts-failable-promise-field-storage/main.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/accepts-failable-promise-if/main.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-if-nonfinal/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/accepts-failable-promise-async-call-handler/main.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-await-handler/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/accepts-failable-promise-nested-handler/main.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-handler-method/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/accepts-failable-promise-contained-call/main.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-contained-call/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/accepts-failable-promise-call-argument/main.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-handler-call/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/accepts-failable-promise-handler-call/main.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/accepts-failable-promise-field-walk/main.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/accepts-failable-promise-handler-consumption/main.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-reduction-group/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-field-filter/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-throw/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-handler-throw/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/accepts-failable-promise-infinite-loop/main.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-branch-break/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-overwrite/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-early-return/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-short-circuit/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-closure-capture/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-closure-return/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/accepts-failable-promise-replacement/main.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/accepts-failable-promise-closure-capture/main.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-zero-trip/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-loop-overwrite/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-loop-break/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-closure-write/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/accepts-failable-promise-closure-write/main.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-loop-filter/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-loop-carried-filter/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/rejects-failable-promise-match/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/accepts-failable-promise-match/main.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../../corpus/behavior/typecheck/accepts-failable-promise-nested-closure/main.fab"
            ),
            false,
        ),
    ] {
        let source = source.split_once("+++ faber\n").unwrap().1;
        for lint in [false, true] {
            let mut config = PassConfig::for_target(Target::HirRust);
            config.lint = lint;
            let result = test_support::analyze_source_with_config_la(source, config);
            // Charter: failable-promise obligations only. Fixtures that import
            // `norma:console` lack the real provider in this harness and can emit
            // unrelated member errors; do not let those poison the promise check.
            let errors: Vec<_> = result
                .diagnostics
                .iter()
                .filter(|d| {
                    d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::FailablePromiseDropped)
                })
                .collect();
            if rejected {
                assert_eq!(errors.len(), 1, "{source}\n{:?}", result.diagnostics);
                let span = errors[0].span;
                let declaration = &source[span.start as usize..span.end as usize];
                assert!(
                    declaration.contains("fiet") && declaration.contains("pending"),
                    "{declaration:?}: {source}"
                );
            } else {
                assert!(errors.is_empty(), "{source}\n{:?}", result.diagnostics);
            }
        }
    }
}

#[test]
fn promise_return_thread_reports_before_later_read() {
    let source = r#"
functio fetch() fiet → signatus ⇥ textus { iace "bad" }
functio consume(fiet<signatus ⇥ textus> p) → bivalens { redde consume(p) }
functio test() → vacuum {
    sit fiet<signatus ⇥ textus> pending ← fetch()
    redde filum
    consume(pending)
}
"#;
    let result = test_support::analyze_source_la(source);
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| {
            d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::FailablePromiseDropped)
        })
        .collect();
    assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
    assert!(
        source[errors[0].span.start as usize..errors[0].span.end as usize].contains("sit fiet")
    );
}

#[test]
fn promise_scan_group_skipped_path() {
    let source = include_str!(
        "../../../../corpus/behavior/typecheck/rejects-failable-promise-scan-group/main.fab"
    )
    .split_once("+++ faber\n")
    .unwrap()
    .1;
    for lint in [false, true] {
        let mut config = PassConfig::for_target(Target::HirRust);
        config.lint = lint;
        let result = test_support::analyze_source_with_config_la(source, config);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 2, "{:?}", result.diagnostics);
        for id in [
            radix_diagnostics::DiagnosticId::ScanThreadRequiresKernelKernel,
            radix_diagnostics::DiagnosticId::FailablePromiseDropped,
        ] {
            assert!(
                errors.iter().any(|error| error.diagnostic_id == Some(id)),
                "{:?}",
                result.diagnostics
            );
        }
    }
}

#[test]
fn promise_finite_guard_exhaustion() {
    for (head, initial_read, body) in [
        ("itera ex xs sit x", "", "perge"),
        ("itera ex [1, 2] cum [3, 4] sit x cum y", "", "perge"),
        (
            "itera ex xs sit x",
            "consume(pending)",
            "sit fiet<signatus ⇥ textus> other ← (pending ← fetch())\n        consume(other)\n        perge",
        ),
        (
            "itera ex [1, 2] cum [3, 4] sit x cum y",
            "consume(pending)",
            "sit fiet<signatus ⇥ textus> other ← (pending ← fetch())\n        consume(other)\n        perge",
        ),
    ] {
        let source = format!(
            r#"
functio fetch() fiet → signatus ⇥ textus {{ iace "bad" }}
functio consume(fiet<signatus ⇥ textus> p) → bivalens {{ redde consume(p) }}
functio test(lista<signatus> xs, lista<signatus> ys) {{
    varia fiet<signatus ⇥ textus> pending ← fetch()
    {initial_read}
    {head} dum consume(pending) {{
        {body}
    }}
}}
incipit {{}}
"#
        );
        for lint in [false, true] {
            let mut config = PassConfig::for_target(Target::HirRust);
            config.lint = lint;
            let result = test_support::analyze_source_with_config_la(&source, config);
            let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
            assert_eq!(errors.len(), 1, "{source}\n{:?}", result.diagnostics);
            assert_eq!(
                errors[0].diagnostic_id,
                Some(radix_diagnostics::DiagnosticId::FailablePromiseDropped)
            );
            assert!(
                source[errors[0].span.start as usize..errors[0].span.end as usize]
                    .contains("fiet<signatus ⇥ textus> pending")
            );
        }
    }
}
