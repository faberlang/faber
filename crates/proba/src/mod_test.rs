//! Unit tests for proba inventory, selection, planning, and reporting.
//!
//! Execution is exercised through a scripted executor: the verdict of each attempt is a function
//! of the case name, so these tests prove what proba decides, not what any engine can run.

use super::*;
use radix::module::{Config, Session};
use radix::program::analyze_prepared_program_name;
use std::cell::RefCell;
use std::path::PathBuf;

fn session() -> Session {
    Session::new(Config::default().with_latin_locale())
}

fn cases_of(source: &str) -> Vec<TestCase> {
    let analysis = analyze_prepared_program_name(&session(), "proba_test.fab", source)
        .unwrap_or_else(|err| panic!("source should analyze: {err:?}"));
    inventory_cases(&analysis.hir, &analysis.interner)
}

/// An executor whose verdict is scripted per case name; unnamed cases complete. Records every
/// attempt's case name and timeout so tests can assert what was (not) run.
#[derive(Default)]
struct Script {
    verdicts: Vec<(&'static str, AttemptVerdict)>,
    attempts: RefCell<Vec<(String, Option<Duration>)>>,
}

impl Script {
    fn with(verdicts: Vec<(&'static str, AttemptVerdict)>) -> Self {
        Self {
            verdicts,
            attempts: RefCell::default(),
        }
    }

    fn count(&self, name: &str) -> usize {
        self.attempts
            .borrow()
            .iter()
            .filter(|(case, _)| case == name)
            .count()
    }
}

impl CaseExecutor for Script {
    fn run_attempt(&mut self, case: &TestCase, timeout: Option<Duration>) -> Attempt {
        self.attempts
            .borrow_mut()
            .push((case.name.clone(), timeout));
        let verdict = self
            .verdicts
            .iter()
            .find(|(name, _)| *name == case.name)
            .map_or(AttemptVerdict::Completed, |(_, verdict)| verdict.clone());
        Attempt {
            verdict,
            stdout: vec![format!("ran {}", case.name)],
            stderr: Vec::new(),
        }
    }
}

fn options<'a>(selection: &'a TestSelection) -> CaseRunOptions<'a> {
    CaseRunOptions {
        selection,
        harness_filter: None,
        exact: false,
        include_ignored: false,
        default_timeout_secs: None,
    }
}

fn run(source: &str, selection: TestSelection, executor: &mut Script) -> ProbaReport {
    run_proba_cases(
        Path::new("proba_test.fab"),
        &cases_of(source),
        &options(&selection),
        executor,
    )
}

fn failed(message: &str) -> AttemptVerdict {
    AttemptVerdict::Failed(message.to_owned())
}

fn refused(reason: &str) -> AttemptVerdict {
    AttemptVerdict::Refused(reason.to_owned())
}

#[test]
fn completed_attempt_reports_pass_with_captured_output() {
    let mut script = Script::default();
    let report = run(
        r#"proba "ok" { adfirma 1 ≡ 1 }"#,
        TestSelection::default(),
        &mut script,
    );
    assert_eq!(report.passed(), 1, "report: {report:?}");
    assert!(report.success());
    assert_eq!(report.results[0].stdout, ["ran ok"]);
    assert_eq!(report.results[0].unit_path, PathBuf::from("proba_test.fab"));
}

#[test]
fn failed_attempt_reports_fail_with_case_identity_and_message() {
    let mut script = Script::with(vec![("broken", failed("adfirma failed"))]);
    let report = run(
        r#"
probandum "suite" {
    proba "broken" { adfirma 1 ≡ 2 }
}
"#,
        TestSelection::default(),
        &mut script,
    );
    assert_eq!(report.failed(), 1);
    assert!(!report.success());
    let row = &report.results[0];
    assert_eq!(row.display_path(), "suite/broken");
    assert_eq!(
        row.outcome,
        CaseOutcome::Failed {
            message: "adfirma failed".to_owned()
        }
    );
}

#[test]
fn refused_attempt_is_blocked_never_passed() {
    let mut script = Script::with(vec![("declined", refused("clif target declines: shape"))]);
    let report = run(
        r#"proba "declined" { adfirma 1 ≡ 1 }"#,
        TestSelection::default(),
        &mut script,
    );
    assert_eq!(report.passed(), 0);
    assert_eq!(report.failed(), 0);
    assert_eq!(report.blocked(), 1);
    assert!(!report.success());
    assert_eq!(
        report.results[0].outcome,
        CaseOutcome::Blocked {
            reason: "clif target declines: shape".to_owned()
        }
    );
}

#[test]
fn omitte_and_futurum_are_skipped_and_never_executed() {
    let mut script = Script::default();
    let report = run(
        r#"
proba "parked" omitte "not ready" { adfirma 1 ≡ 2 }
proba "later" futurum "v2" { adfirma 0 ≡ 1 }
proba "ok" { adfirma 1 ≡ 1 }
"#,
        TestSelection::default(),
        &mut script,
    );
    assert_eq!(report.passed(), 1);
    assert_eq!(report.skipped(), 2);
    assert!(report.success());
    assert_eq!(script.count("parked"), 0);
    assert_eq!(script.count("later"), 0);
    let skip = report
        .results
        .iter()
        .find(|row| row.name == "parked")
        .expect("skipped case");
    match &skip.outcome {
        CaseOutcome::Skipped { reason } => assert!(reason.contains("omitte"), "{reason}"),
        other => panic!("expected Skipped, got {other:?}"),
    }
}

#[test]
fn nested_suite_path_name_suite_and_tag_selection() {
    let source = r#"
probandum "outer" {
    probandum "inner" {
        proba "nested case" tag "focus" { adfirma 2 ≡ 2 }
    }
    proba "sibling" { adfirma 3 ≡ 3 }
}
"#;
    let all = run(source, TestSelection::default(), &mut Script::default());
    assert_eq!(all.results.len(), 2);
    let nested = all
        .results
        .iter()
        .find(|row| row.name == "nested case")
        .expect("nested");
    assert_eq!(nested.suite_path, "outer/inner");
    assert_eq!(nested.display_path(), "outer/inner/nested case");

    let by_name = run(
        source,
        TestSelection {
            name: Some("nested case".to_owned()),
            ..TestSelection::default()
        },
        &mut Script::default(),
    );
    assert_eq!(by_name.results.len(), 1);
    assert_eq!(by_name.results[0].name, "nested case");

    let by_suite = run(
        source,
        TestSelection {
            suite: Some("outer".to_owned()),
            ..TestSelection::default()
        },
        &mut Script::default(),
    );
    assert_eq!(by_suite.results.len(), 1);
    assert_eq!(by_suite.results[0].name, "sibling");

    let by_tag = run(
        source,
        TestSelection {
            tag: Some("focus".to_owned()),
            ..TestSelection::default()
        },
        &mut Script::default(),
    );
    assert_eq!(by_tag.results.len(), 1);
    assert_eq!(by_tag.results[0].name, "nested case");
}

#[test]
fn inventory_lists_cases_without_execution() {
    let cases = cases_of(
        r#"
proba "a" omitte "x" { adfirma 1 ≡ 1 }
probandum "s" {
    proba "b" { adfirma 1 ≡ 1 }
}
"#,
    );
    assert_eq!(cases.len(), 2);
    assert_eq!(cases[0].name, "a");
    assert!(matches!(cases[0].modifiers[0], ProbaModifierView::Skip(_)));
    assert_eq!(cases[1].name, "b");
    assert_eq!(cases[1].suite_path, "s");
}

#[test]
fn harness_filter_substring_selects_by_path() {
    let selection = TestSelection::default();
    let mut script = Script::default();
    let report = run_proba_cases(
        Path::new("filter.fab"),
        &cases_of(
            r#"
probandum "math" {
    proba "add" { adfirma 1 ≡ 1 }
    proba "mul" { adfirma 2 ≡ 2 }
}
"#,
        ),
        &CaseRunOptions {
            harness_filter: Some("math/add"),
            ..options(&selection)
        },
        &mut script,
    );
    assert_eq!(report.results.len(), 1);
    assert_eq!(report.results[0].name, "add");
    assert_eq!(script.count("mul"), 0);
}

#[test]
fn include_ignored_keeps_selection_mismatches_as_skipped_but_never_runs_them() {
    let selection = TestSelection {
        name: Some("one".to_owned()),
        ..TestSelection::default()
    };
    let mut script = Script::default();
    let report = run_proba_cases(
        Path::new("ignored.fab"),
        &cases_of(
            r#"
proba "one" { adfirma 1 ≡ 1 }
proba "two" { adfirma 1 ≡ 1 }
"#,
        ),
        &CaseRunOptions {
            include_ignored: true,
            ..options(&selection)
        },
        &mut script,
    );
    assert_eq!(report.passed(), 1);
    assert_eq!(report.skipped(), 1);
    assert_eq!(script.count("two"), 0);
}

#[test]
fn blocked_counts_separately_from_failed_and_summary_does_not_claim_fail() {
    let blocked_only = run(
        r#"proba "declined" { adfirma 1 ≡ 1 }"#,
        TestSelection::default(),
        &mut Script::with(vec![("declined", refused("declined by the backend"))]),
    );
    let mut mixed = blocked_only.clone();
    mixed.results.extend(
        run(
            r#"proba "broken" { adfirma 1 ≡ 2 }"#,
            TestSelection::default(),
            &mut Script::with(vec![("broken", failed("no"))]),
        )
        .results,
    );

    assert_eq!(mixed.blocked(), 1);
    assert_eq!(mixed.failed(), 1);
    assert!(!mixed.success());
    let summary = format_summary(&mixed);
    assert!(summary.contains("1 failed"), "{summary}");
    assert!(summary.contains("1 blocked"), "{summary}");

    let summary = format_summary(&blocked_only);
    assert!(summary.starts_with("test result: BLOCKED."), "{summary}");
    assert!(summary.contains("0 failed"), "{summary}");
    assert!(!summary.contains("FAILED"), "{summary}");
}

#[test]
fn temporis_overrides_the_default_timeout_and_zero_is_rejected() {
    let selection = TestSelection::default();
    let mut script = Script::default();
    let report = run_proba_cases(
        Path::new("t.fab"),
        &cases_of(
            r#"
proba "plain" { adfirma 1 ≡ 1 }
proba "own" temporis 5 { adfirma 1 ≡ 1 }
proba "zero" temporis 0 { adfirma 1 ≡ 1 }
"#,
        ),
        &CaseRunOptions {
            default_timeout_secs: Some(30),
            ..options(&selection)
        },
        &mut script,
    );
    let timeouts: Vec<_> = script
        .attempts
        .borrow()
        .iter()
        .map(|(name, timeout)| (name.clone(), *timeout))
        .collect();
    assert_eq!(
        timeouts,
        [
            ("plain".to_owned(), Some(Duration::from_secs(30))),
            ("own".to_owned(), Some(Duration::from_secs(5))),
        ]
    );
    let zero = report
        .results
        .iter()
        .find(|row| row.name == "zero")
        .expect("zero");
    assert!(
        matches!(zero.outcome, CaseOutcome::Failed { .. }),
        "{zero:?}"
    );
}

#[test]
fn timed_out_attempt_fails_even_under_erratur() {
    let mut script = Script::with(vec![("slow", AttemptVerdict::TimedOut)]);
    let report = run(
        r#"proba "slow" erratur { adfirma 1 ≡ 1 }"#,
        TestSelection::default(),
        &mut script,
    );
    assert_eq!(report.failed(), 1);
    assert!(
        matches!(&report.results[0].outcome, CaseOutcome::Failed { message } if message.contains("timeout")),
        "{report:?}"
    );
}

#[test]
fn repete_runs_each_attempt_and_stops_at_the_first_failure() {
    let mut passing = Script::default();
    let report = run(
        r#"proba "again" repete 3 { adfirma 1 ≡ 1 }"#,
        TestSelection::default(),
        &mut passing,
    );
    assert_eq!(report.passed(), 1);
    assert_eq!(passing.count("again"), 3);

    let mut failing = Script::with(vec![("again", failed("boom"))]);
    let report = run(
        r#"proba "again" repete 3 { adfirma 1 ≡ 2 }"#,
        TestSelection::default(),
        &mut failing,
    );
    assert_eq!(report.failed(), 1);
    assert_eq!(failing.count("again"), 1);
}

#[test]
fn fragilis_and_metior_are_rejected_without_running_the_body() {
    let mut script = Script::default();
    let report = run(
        r#"
proba "flaky" fragilis 2 { adfirma 1 ≡ 1 }
proba "bench" metior { adfirma 1 ≡ 1 }
"#,
        TestSelection::default(),
        &mut script,
    );
    assert_eq!(report.failed(), 2);
    assert_eq!(script.attempts.borrow().len(), 0);
}

#[test]
fn solum_in_skips_when_environment_does_not_match() {
    let mut script = Script::default();
    let report = run(
        r#"proba "gated" solum_in "proba-absent-env" { adfirma 1 ≡ 2 }"#,
        TestSelection::default(),
        &mut script,
    );
    assert_eq!(report.skipped(), 1);
    assert!(report.success());
    assert_eq!(script.attempts.borrow().len(), 0);
    match &report.results[0].outcome {
        CaseOutcome::Skipped { reason } => {
            assert!(reason.contains("solum_in"), "{reason}");
            assert!(reason.contains("proba-absent-env"), "{reason}");
        }
        other => panic!("expected Skipped, got {other:?}"),
    }
}

#[test]
fn solum_in_match_helper_covers_env_and_os() {
    assert!(super::solum_in_matches_in("ci", Some("ci"), "linux"));
    assert!(!super::solum_in_matches_in("ci", None, "linux"));
    assert!(super::solum_in_matches_in("linux", None, "linux"));
    // No process environment is consulted: an unrelated name does not match.
    assert!(!super::solum_in_matches_in("ci", None, "macos"));
    assert!(!super::solum_in_matches_in("CI", None, "macos"));
}

#[test]
fn erratur_inverts_body_outcomes_only() {
    let source = |name: &str| format!(r#"proba "{name}" erratur {{ adfirma 1 ≡ 1 }}"#);

    let clean = run(
        &source("clean"),
        TestSelection::default(),
        &mut Script::default(),
    );
    assert!(
        matches!(&clean.results[0].outcome, CaseOutcome::Failed { message } if message.contains("erratur")),
        "{clean:?}"
    );

    let aborted = run(
        &source("aborts"),
        TestSelection::default(),
        &mut Script::with(vec![("aborts", failed("abort"))]),
    );
    assert_eq!(aborted.passed(), 1, "{aborted:?}");

    let declined = run(
        &source("declined"),
        TestSelection::default(),
        &mut Script::with(vec![("declined", refused("declined"))]),
    );
    assert_eq!(declined.blocked(), 1, "{declined:?}");
}

#[test]
fn erratur_does_not_flip_planning_rejections() {
    let mut script = Script::default();
    let report = run(
        r#"
proba "flaky" erratur fragilis 2 { adfirma 1 ≡ 1 }
proba "bench" erratur metior { adfirma 1 ≡ 1 }
"#,
        TestSelection::default(),
        &mut script,
    );
    assert_eq!(report.failed(), 2);
    assert_eq!(script.attempts.borrow().len(), 0);
}

#[test]
fn erratur_flips_before_repete_short_circuit() {
    let mut script = Script::with(vec![("always", failed("abort"))]);
    let report = run(
        r#"proba "always" erratur repete 3 { adfirma 1 ≡ 2 }"#,
        TestSelection::default(),
        &mut script,
    );
    assert_eq!(report.passed(), 1, "{report:?}");
    assert_eq!(script.count("always"), 3);
}

#[test]
fn empty_selection_is_not_success() {
    let report = run(
        r#"proba "one equals one" { adfirma 1 ≡ 1 }"#,
        TestSelection {
            name: Some("not selected".to_owned()),
            ..TestSelection::default()
        },
        &mut Script::default(),
    );
    assert_eq!(report.results, []);
    assert!(!report.success());
}

#[test]
fn empty_inventory_is_not_success_but_source_skips_still_are() {
    assert!(!ProbaReport::default().success());
    let skipped = ProbaReport {
        results: vec![CaseResult::reported(
            PathBuf::new(),
            "parked".to_owned(),
            String::new(),
            CaseOutcome::Skipped {
                reason: "later".to_owned(),
            },
        )],
    };
    assert!(skipped.success());
}

#[test]
fn inventory_parsed_cases_matches_hir_inventory_cases_order_and_modifiers() {
    let source = r#"
proba "root" tag "smoke" { adfirma 1 ≡ 1 }
probandum "outer" tag "suite" solum {
    praepara { sit x = 1 }
    proba "direct" skip "reason" { adfirma 1 ≡ 1 }
    probandum "inner" futurum "later" {
        proba "leaf" temporis 5 erratur { adfirma 1 ≡ 2 }
    }
    proba "second direct" { adfirma 1 ≡ 1 }
}
"#;
    let lex = radix::module::lexer::lex_with_options(
        source,
        None,
        radix::module::lexer::LexOptions::default(),
    );
    assert!(lex.success(), "{:?}", lex.errors);
    let parse = radix::module::parser::parse(lex);
    assert!(parse.success(), "{:?}", parse.errors);
    let program = parse.program.expect("program");
    let parsed_cases = super::inventory_parsed_cases(&program, &parse.interner);

    let session = Session::new(Config::default().with_latin_locale());
    let analyzed =
        radix::module::driver::analyze_source(&session, "parity.fab", source, Default::default())
            .expect("analyzed");
    let hir_cases = super::inventory_cases(&analyzed.hir, &analyzed.interner);

    assert_eq!(parsed_cases.len(), hir_cases.len());
    for (parsed, hir) in parsed_cases.iter().zip(&hir_cases) {
        assert_eq!(parsed.name, hir.name);
        assert_eq!(parsed.suite_path, hir.suite_path);
        assert_eq!(parsed.modifiers, hir.modifiers);
        assert_eq!(parsed.span, hir.span);
    }
}
