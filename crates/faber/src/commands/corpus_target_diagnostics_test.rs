use super::{RefusalClass, judge_reject_diagnostic_tokens, load_suite};
use radix::module::driver::{AnalyzeRequest, Session, analyze_source, reemit_faber};
use radix::module::locale::latin_locale_pack;
use std::path::Path;

#[test]
#[cfg(feature = "hir-faber")]
fn resource_identity_target_diagnostics_are_judged() {
    let suite = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior");
    let id =
        "closing/retained-channel-resource-identity-requires-a-text-kind-and-error-sink-2/main.fab";
    let mut observed = Vec::new();
    for (target, expected) in [("clif-jit", "E1248"), ("roundtrip", "E1137")] {
        let suite = load_suite(&suite, target).unwrap_or_else(|error| panic!("{error}"));
        let case = suite.cases.iter().find(|case| case.id == id).expect("case");
        assert_eq!(case.target.reject_tokens, [expected]);
        let source = std::fs::read_to_string(&case.input).expect("source");
        let config = super::external::corpus_locale_base();
        let name = case.input.display().to_string();
        let diagnostics = if target == "roundtrip" {
            let session = Session::new(config);
            let result = reemit_faber(&session, &latin_locale_pack(), &name, &source);
            assert!(result.output.is_none(), "roundtrip must reject");
            result.diagnostics
        } else {
            let session = Session::new(config.with_target(radix::module::Target::MirClif));
            match analyze_source(&session, &name, &source, AnalyzeRequest::default()) {
                Err(diagnostics) => diagnostics,
                Ok(_) => panic!("clif must reject"),
            }
        };
        let rendered = super::external::emit_diagnostic_summaries(&diagnostics);
        assert_eq!(
            judge_reject_diagnostic_tokens(&case.target.reject_tokens, false, &rendered),
            Some((
                "refused",
                Some(expected.to_owned()),
                Some(RefusalClass::Designed)
            ))
        );
        assert_eq!(
            judge_reject_diagnostic_tokens(&case.target.reject_tokens, true, &rendered)
                .unwrap()
                .0,
            "fail"
        );
        observed.push((case.target.reject_tokens.clone(), rendered));
    }
    // Each target must reject the other target's real compiler diagnostic, not merely any error.
    assert_eq!(
        judge_reject_diagnostic_tokens(&observed[0].0, false, &observed[1].1)
            .unwrap()
            .0,
        "fail"
    );
    assert_eq!(
        judge_reject_diagnostic_tokens(&observed[1].0, false, &observed[0].1)
            .unwrap()
            .0,
        "fail"
    );
}

#[test]
fn target_diagnostics_validate_and_do_not_leak_to_neighbors() {
    let source = "+++ toml\ndiagnostics = [\"E1248\"]\n[case.targets.interpreter]\ndiagnostics = [\"E1137\"]\n+++ faber\nmain {}\n";
    let load = |source: &str, target: &str| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("main.fab");
        std::fs::write(&path, source).unwrap();
        super::single_case(&path, target).map_err(|e| e.to_string())
    };
    assert_eq!(
        load(source, "interpreter").unwrap().target.reject_tokens,
        ["E1137"]
    );
    assert_eq!(
        load(source, "clif-jit").unwrap().target.reject_tokens,
        ["E1248"]
    );
    assert_eq!(
        load(source, "roundtrip").unwrap().target.reject_tokens,
        ["E1248"]
    );
    for bad in ["[]", "[\"invalid\"]"] {
        let malformed = source.replace("[\"E1137\"]", bad);
        assert!(load(&malformed, "roundtrip").is_err(), "{bad}");
    }
    let no_shared = source.replace("diagnostics = [\"E1248\"]\n", "");
    assert_eq!(
        load(&no_shared, "interpreter")
            .unwrap()
            .target
            .reject_tokens,
        ["E1137"]
    );
    assert!(
        load(&no_shared, "clif-jit")
            .unwrap()
            .target
            .reject_tokens
            .is_empty()
    );
    let conflicting = source.replace(
        "[case.targets.interpreter]\n",
        "[case.targets.interpreter]\nexpect = { exit = 0 }\n",
    );
    assert!(load(&conflicting, "interpreter").is_err());
}

#[test]
fn manifest_target_diagnostics_override_the_input_header() {
    use std::collections::BTreeMap;
    let root = tempfile::tempdir().unwrap();
    let input = root.path().join("main.fab");
    std::fs::write(
        &input,
        "+++ toml\ndiagnostics = [\"E1248\"]\n+++ faber\nmain {}\n",
    )
    .unwrap();
    let manifest =
        "version = 1\ninput = 'main.fab'\n[targets.roundtrip]\ndiagnostics = ['E1137']\n";
    let path = root.path().join("case.toml");
    for (target, code) in [("roundtrip", "E1137"), ("clif-jit", "E1248")] {
        let case = super::parse_case(
            manifest,
            &path,
            root.path(),
            target,
            &BTreeMap::new(),
            &BTreeMap::new(),
            None,
        )
        .unwrap();
        assert_eq!(case.target.reject_tokens, [code]);
    }
}

/// Drive the roundtrip executor's own judgement for the case, not a reimplementation of it:
/// the case's `E1137` pin is what makes the row a designed refusal, and swapping in the
/// shared `E1248` pin fails, because the executor emits no such token on this lane.
#[cfg(feature = "hir-faber")]
#[test]
fn roundtrip_executor_judges_the_case_by_its_target_pin() {
    let suite = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior");
    let id =
        "closing/retained-channel-resource-identity-requires-a-text-kind-and-error-sink-2/main.fab";
    let suite = load_suite(&suite, "roundtrip").unwrap_or_else(|error| panic!("{error}"));
    let case = suite.cases.iter().find(|case| case.id == id).expect("case");
    let emit_pack = latin_locale_pack();
    let second_session = Session::new(
        super::external::corpus_locale_base().with_resolved_locale_pack(emit_pack.clone()),
    );
    let verdict = |case: &super::Case| {
        super::external::roundtrip_case_verdict(
            case,
            &Session::new(super::external::corpus_locale_base()),
            &emit_pack,
            &second_session,
        )
    };
    assert_eq!(
        verdict(case),
        (
            "refused",
            Some("E1137".to_owned()),
            Some(RefusalClass::Designed)
        )
    );
    let source = std::fs::read_to_string(&case.input).expect("source");
    let dir = tempfile::tempdir().unwrap();
    let stale = dir.path().join("main.fab");
    std::fs::write(&stale, source.replace("[\"E1137\"]", "[\"E1248\"]")).unwrap();
    let stale = super::single_case(&stale, "roundtrip").unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(stale.target.reject_tokens, ["E1248"]);
    // The shared pin is not a diagnosis this lane produces, so the executor must not pass it.
    let (status, _, refusal) = verdict(&stale);
    assert_eq!(status, "fail");
    assert_eq!(refusal, None);
}

#[test]
fn rust_named_refusals_have_enforced_target_diagnostic_pins() {
    let suite = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference");
    let rust = load_suite(&suite, "rust").unwrap_or_else(|error| panic!("{error}"));
    let clif = load_suite(&suite, "clif-jit").unwrap_or_else(|error| panic!("{error}"));
    for id in [
        "keyword/discerne/family-ratio.fab",
        "keyword/discerne/family-record-struct.fab",
        "keyword/discerne/family-tensor.fab",
        "keyword/itera/campi-generic.fab",
        "keyword/itera/campi-genus.fab",
        "keyword/itera/campi-match.fab",
        "keyword/itera/campi-record.fab",
        "feature/field-map/identity.fab",
        "method/tensor/hypot-elementwise.fab",
    ] {
        let case = rust.cases.iter().find(|case| case.id == id).expect(id);
        assert_eq!(case.target.reject_tokens, ["E1765"], "{id}");
        assert_eq!(
            super::judge_compile_failure(case, "E1765 issue=rust_example_not_yet"),
            (
                "refused",
                Some("E1765".to_owned()),
                Some(RefusalClass::Designed)
            ),
            "{id}"
        );
        assert_eq!(
            super::judge_compile_failure(case, "E9999 issue=rust_example_not_yet").0,
            "fail",
            "{id}: a different named refusal must not bypass the pin"
        );
        let other = clif.cases.iter().find(|case| case.id == id).expect(id);
        assert!(other.target.reject_tokens.is_empty(), "{id}");
    }
}

#[test]
fn target_refusal_isolates_runtime_oracles_and_preserves_tests_on_other_targets() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("main.fab");
    let source = "+++ toml\n[case.expect]\nexit = 70\nstderr_contains = 'runtime trap'\n\n[case.targets.c]\ndiagnostics = ['E1765']\n+++ faber\nimport from \"norma:console\"\nmain {}\n+++ faber test\ntest \"example\" {}\n";
    std::fs::write(&path, source).unwrap();
    let c = super::single_case(&path, "c").unwrap_or_else(|error| panic!("{error}"));
    assert!(c.has_tests);
    assert_eq!(super::judge_compile_failure(&c, "E1765").0, "refused");
    assert_eq!(super::judge_compile_failure(&c, "E9999").0, "fail");
    let jit = super::single_case(&path, "clif-jit").unwrap_or_else(|error| panic!("{error}"));
    assert!(jit.has_tests);
    assert!(jit.target.reject_tokens.is_empty());
    let expected = jit.expect.unwrap();
    assert_eq!(expected.exit, 70);
    assert_eq!(expected.stderr_contains, ["runtime trap"]);

    let runner_refusal = source.replace("[case.targets.c]", "[case.targets.clif-jit]");
    std::fs::write(&path, runner_refusal).unwrap();
    assert!(super::single_case(&path, "clif-jit").is_err());

    let shared = source.replace("[case.expect]", "diagnostics = ['E1248']\n[case.expect]");
    std::fs::write(&path, shared).unwrap();
    assert!(super::single_case(&path, "clif-jit").is_err());
}
