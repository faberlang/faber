//! Unit proofs for the `clif-jit` corpus lane: the command shape it runs, the
//! compile-refusal detection, and the judging of a refused or running case
//! against the runner lane's own expectations.

use super::super::fixture::Fixture;
use super::super::{Case, Expected, Judged, Outcome, TargetExpectation};
use super::{
    clif_jit_run_args, clif_jit_run_args_on, failed_compile_report, judge_refusal,
    refused_at_compile, run_case,
};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Output;
use std::time::Duration;

fn base_case() -> Case {
    Case {
        needs_device_only: false,
        implicit_library: false,
        id: "c".to_owned(),
        category: None,
        domain: None,
        dir: PathBuf::from("/d"),
        input: PathBuf::from("/d/main.fab"),
        args: Vec::new(),
        file_oracles: Vec::new(),
        stdin: None,
        expect: None,
        target: TargetExpectation {
            outcome: Outcome::Pass,
            group_declared_noop: false,
            phase: None,
            args: None,
            device_mode: None,
            engine: None,
            threads: None,
            reason: None,
            timeout_secs: None,
            accepts: false,
            rejects: false,
            reject_tokens: Vec::new(),
            expect: None,
        },
        timeout: Duration::from_secs(30),
        has_tests: false,
        test_only: false,
    }
}

fn exited(code: i32, stdout: &str, stderr: &str) -> Output {
    use std::os::unix::process::ExitStatusExt;
    Output {
        status: std::process::ExitStatus::from_raw(code << 8),
        stdout: stdout.as_bytes().to_vec(),
        stderr: stderr.as_bytes().to_vec(),
    }
}

#[test]
fn device_operand_fixtures_forward_their_arguments_to_clif_jit() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/device-programs");
    for (name, operand) in [
        ("runtime-byte-tensor-feeds-device-kernel", "6"),
        ("runtime-rank-one-lane-single-element", "1"),
    ] {
        let case = super::super::single_case(&root.join(name), "clif-jit")
            .ok()
            .expect("fixture loads");
        let args = clif_jit_run_args(&case, None);
        assert_eq!(&args[args.len() - 2..], ["--", operand], "{name}");
    }
}

#[test]
fn every_named_device_uses_the_explicit_clif_jit_route() {
    let cpu = clif_jit_run_args(&base_case(), None);
    assert_eq!(cpu, clif_jit_run_args_on(&base_case(), None, "cpu"));
    assert_eq!(&cpu[..3], ["run", "--target", "clif-jit"]);
    for device in ["metal", "cuda"] {
        assert_eq!(
            clif_jit_run_args_on(&base_case(), None, device),
            [
                "run",
                "--target",
                "clif-jit",
                "--device",
                device,
                "/d/main.fab"
            ]
        );
    }
}

#[test]
fn clif_jit_target_pins_the_engine_and_passes_case_args() {
    assert_eq!(
        clif_jit_run_args(&base_case(), None),
        [
            "run",
            "--target",
            "clif-jit",
            "--device",
            "cpu",
            "/d/main.fab"
        ]
    );
    let mut with_args = base_case();
    with_args.args = ["a", "b"].iter().map(|arg| (*arg).to_owned()).collect();
    assert_eq!(
        clif_jit_run_args(&with_args, None),
        [
            "run",
            "--target",
            "clif-jit",
            "--device",
            "cpu",
            "/d/main.fab",
            "--",
            "a",
            "b"
        ]
    );
}

#[test]
fn an_engine_refusal_pin_uses_default_routing_and_keeps_case_args() {
    let mut case = base_case();
    case.target.outcome = Outcome::Rejects;
    case.target.phase = Some("run".to_owned());
    case.args = vec!["payload".to_owned()];
    assert_eq!(
        clif_jit_run_args(&case, None),
        [
            "run",
            "--target",
            "clif-jit",
            "--device",
            "cpu",
            "/d/main.fab",
            "--",
            "payload"
        ]
    );
}

#[test]
fn the_compile_refusal_is_detected_by_its_closing_line() {
    assert!(refused_at_compile(&exited(
        65,
        "",
        "error[TST001:clif-policy] tool main.fab\nphase: tool\ncompilation failed\n"
    )));
    assert!(refused_at_compile(&exited(
        69,
        "",
        "error[ENGINE001:refused] refusing to run on the MIR interpreter\n"
    )));
    assert!(refused_at_compile(&exited(
        69,
        "",
        "error[ENGINE002:refused] refusing to run kernel `k`\n"
    )));
    // A device lacking what a kernel needs refuses it by name: a refusal. A device that is not
    // available at all is a failure, so a run that never reached the device cannot pass for one.
    assert!(refused_at_compile(&exited(
        69,
        "",
        "error[PKG001:E_DEVICE_UNSUPPORTED] tool main.fab\nphase: tool\nmessage: kernel `k5` cannot launch through KIR: refused: needs: float64; missing on metal: float64\n"
    )));
    assert!(!refused_at_compile(&exited(
        65,
        "",
        "error[PKG001:E_DEVICE_UNAVAILABLE] tool <unknown>\nphase: tool\n"
    )));
    // A trap prints its own error and exits with the trap status: a run, not a refusal.
    assert!(!refused_at_compile(&exited(
        70,
        "before\n",
        "error: signatus index outside the list\n"
    )));
    // A program that prints the sentinel or an ENGINE-looking line is not a refusal.
    assert!(!refused_at_compile(&exited(0, "", "compilation failed\n")));
    assert!(!refused_at_compile(&exited(
        0,
        "",
        "compilation failed\noutput\n"
    )));
    assert!(!refused_at_compile(&exited(
        0,
        "",
        "error[ENGINE001:refused] not really a refusal\n"
    )));
}

#[test]
fn a_refusal_fails_a_passing_case_and_keeps_a_rejects_pin_rejected() {
    let output = exited(
        65,
        "",
        "error[TST001:clif_policy] target declines shape\ncompilation failed\n",
    );
    let (status, reason, _) = judge_refusal(&base_case(), Judged::Pass, &output);
    assert_eq!(
        status, "fail",
        "an arbitrary compiler error is not a capability declaration"
    );
    assert!(reason.expect("diagnostic").contains("TST001:clif_policy"));
    let mut reject = base_case();
    reject.target.reject_tokens = vec!["TST001:clif_policy".to_owned()];
    assert_eq!(
        judge_refusal(&reject, Judged::Rejects, &output),
        (
            "refused",
            Some("TST001:clif_policy".to_owned()),
            Some(super::super::RefusalClass::Designed)
        )
    );
    let changed = exited(
        65,
        "",
        "error[TST001:different] target declines shape\ncompilation failed\n",
    );
    assert_eq!(judge_refusal(&reject, Judged::Rejects, &changed).0, "fail");
}

#[test]
fn a_device_unsupported_not_yet_diagnostic_is_refused_at_compile() {
    let output = exited(
        69,
        "",
        "error[PKG001:E_DEVICE_UNSUPPORTED_not_yet] device lacks float64\n",
    );
    assert!(refused_at_compile(&output));
    let (status, reason, refusal) = judge_refusal(&base_case(), Judged::Pass, &output);
    assert_eq!(status, "refused");
    assert!(
        reason
            .expect("refusal")
            .contains("E_DEVICE_UNSUPPORTED_not_yet")
    );
    assert_eq!(refusal, Some(super::super::RefusalClass::NotYet));
}

#[test]
fn a_refusal_where_the_run_was_pinned_fails() {
    let output = exited(65, "", "compilation failed\n");
    let (status, reason, _) = judge_refusal(&base_case(), Judged::Pass, &output);
    assert_eq!(status, "fail");
    assert!(
        reason
            .expect("unnamed failure")
            .contains("compilation failed")
    );
    let named = exited(
        69,
        "",
        "error[ENGINE002:refused] kernel k requires an interpreted lane\n",
    );
    let (status, reason, refusal) = judge_refusal(&base_case(), Judged::Pass, &named);
    assert_eq!(status, "refused");
    assert_eq!(refusal, Some(super::super::RefusalClass::Never));
    assert!(reason.expect("named refusal").contains("ENGINE002:refused"));
}

#[test]
fn a_compile_time_rejection_matching_the_case_oracle_passes() {
    let mut case = base_case();
    case.expect = Some(Expected {
        exit: 0,
        exit_nonzero: true,
        stdout: None,
        stderr: None,
        stdout_contains: None,
        stderr_contains: vec!["lockstep sources have different lengths".to_owned()],
        check_only: false,
    });
    // The fragment is on the message line, not the error line the row summarizes.
    let output = exited(
        65,
        "",
        "error[SEM010:itera_lockstep_length_mismatch] analysis /d/main.fab\n\
         message: lockstep sources have different lengths\ncompilation failed\n",
    );
    let (status, reason, refusal) = judge_refusal(&case, Judged::Pass, &output);
    assert_eq!(status, "pass");
    assert_eq!(refusal, None);
    assert!(
        reason
            .as_deref()
            .is_some_and(|reason| reason.contains("lockstep sources have different lengths")),
        "{reason:?}"
    );
    // A different refusal, or a clean-exit expectation, still fails.
    let other = exited(65, "", "error[SEM010:different] analysis /d/main.fab\n");
    assert_eq!(judge_refusal(&case, Judged::Pass, &other).0, "fail");
    case.expect.as_mut().expect("expectation").exit_nonzero = false;
    assert_eq!(judge_refusal(&case, Judged::Pass, &output).0, "fail");
}

/// A stand-in `faber` for the clif-jit lane: `run --target clif-jit` either
/// refuses the program (diagnostics plus the closing sentinel), default-engine routing returns an
/// ENGINE refusal, or the program runs (stdout plus exit status).
#[cfg(unix)]
fn fake_faber(dir: &Path, behavior: &str) -> PathBuf {
    let script = match behavior {
        "refuse" => {
            "#!/bin/sh\necho 'error[TST001:clif-policy] clif target declines: shape' >&2\necho 'compilation failed' >&2\nexit 65\n"
        }
        "engine-refuse" => {
            "#!/bin/sh\necho 'error[ENGINE001:refused] refusing to run on the MIR interpreter: clif-jit declined: unsupported runtime call' >&2\necho 'device metal lacks the called capability: needs float64' >&2\nexit 69\n"
        }
        "jit-refuse-reference-run" => {
            "#!/bin/sh\nif [ \"$3\" = interpreter ]; then echo hello; exit 0; fi\necho 'compilation failed' >&2\nexit 65\n"
        }
        "run" => "#!/bin/sh\necho hello\nexit 0\n",
        // `faber test` answers with a JSON report (one passed, one blocked); `run` prints hello.
        "run-and-test" => {
            "#!/bin/sh\nif [ \"$1\" = test ]; then printf '%s\\n' \"$*\" > \"$PWD/test-argv\"; echo '{\"passed\":1,\"failed\":0,\"skipped\":0,\"blocked\":1,\"cases\":[{\"name\":\"ok\",\"status\":\"passed\"},{\"name\":\"draws\",\"status\":\"blocked\",\"reason\":\"refused by name\"}]}'; exit 1; fi\necho hello\nexit 0\n"
        }
        "runtime-exit-with-code" => {
            "#!/bin/sh\necho E0555\necho 'error: signatus index outside the list' >&2\nexit 70\n"
        }
        "builtin-shadow" => {
            "#!/bin/sh\necho 'error[E0555]: builtin conversion row shadowed' >&2\necho 'compilation failed' >&2\nexit 65\n"
        }
        "entryless" => {
            "#!/bin/sh\ncase \"$1\" in\n  run) echo 'error: no entry function in MIR program' >&2; exit 70 ;;\n  check) exit 0 ;;\n  *) exit 64 ;;\nesac\n"
        }
        // Write fixed bytes to the last program argument: the resolved file-oracle path.
        "write" => "#!/bin/sh\nfor last; do :; done\nprintf 'sliced' > \"$last\"\nexit 0\n",
        other => panic!("unknown behavior {other}"),
    };
    let path = dir.join("faber");
    fs::write(&path, script).expect("write fake faber");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod fake faber");
    path
}

#[cfg(unix)]
fn running_case(dir: &Path) -> Case {
    let mut case = base_case();
    case.dir = dir.to_path_buf();
    case.input = dir.join("main.fab");
    fs::write(&case.input, "main {\n    print \"hello\"\n}\n").expect("write source");
    case.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: Some(Fixture::text("hello\n")),
        stderr: None,
        stdout_contains: None,
        stderr_contains: Vec::new(),
        check_only: false,
    });
    case
}

#[cfg(unix)]
#[test]
fn a_running_case_is_judged_against_the_runner_expectation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let faber = fake_faber(dir.path(), "run");
    let row = run_case(&running_case(dir.path()), &faber);
    assert_eq!(row["status"], "pass");
    assert_eq!(row["target"], "clif-jit");
    assert_eq!(row["exit"], 0);
    assert!(
        row.get("diagnostics").is_none(),
        "a pass row carries no diagnostic stream"
    );
}

#[cfg(unix)]
#[test]
fn a_refused_running_case_fails_never_passes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let faber = fake_faber(dir.path(), "refuse");
    let mut case = running_case(dir.path());
    case.expect.as_mut().expect("expectation").check_only = true;
    let row = run_case(&case, &faber);
    assert_eq!(row["status"], "fail");
    let reason = row["reason"].as_str().expect("reason");
    assert!(reason.contains("clif-jit refuses the program"), "{reason}");
    assert_eq!(row["exit"], 65);
    let report = failed_compile_report(&row).expect("unexpected compiler failure is reported");
    let diagnostics = row["diagnostics"].as_str().expect("diagnostics retained");
    assert_eq!(diagnostics.lines().count(), 2);
    assert!(report.contains(diagnostics), "{report}");
}

#[test]
fn compile_report_excludes_nonfailures() {
    for status in ["pass", "refused", "not-applicable"] {
        let row =
            serde_json::json!({"case": "example", "status": status, "diagnostics": "error detail"});
        assert!(failed_compile_report(&row).is_none());
    }
    let row = serde_json::json!({"case": "example", "status": "fail"});
    assert!(failed_compile_report(&row).is_none());
}

#[cfg(unix)]
#[test]
fn check_only_entryless_case_uses_the_lowering_standard() {
    let dir = tempfile::tempdir().expect("tempdir");
    let faber = fake_faber(dir.path(), "entryless");
    let mut case = running_case(dir.path());
    case.expect.as_mut().expect("expectation").check_only = true;
    let row = run_case(&case, &faber);
    assert_eq!(row["status"], "pass");
    assert_eq!(row["phase"], "lower");
    assert_eq!(row["lower_exit"], 0);
    assert_eq!(row["exit"], 70);
}

#[cfg(unix)]
#[test]
fn entryless_jit_reject_oracle_reports_accepted_compilation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let faber = fake_faber(dir.path(), "entryless");
    // Sources the checker accepts under an entryless unit, each carrying a reject oracle.
    for (name, body) in [
        (
            "list-b8-to-list-float-via-le",
            "fn cast(list<b8> xs) → list<float> {\n    return xs ↦ list<float> via le\n}\n",
        ),
        (
            "list-float-to-list-b64",
            "fn cast(list<float> xs) → list<b64> {\n    return xs ↦ list<b64>\n}\n",
        ),
    ] {
        let case_dir = dir.path().join(name);
        fs::create_dir_all(&case_dir).expect("case dir");
        let input = case_dir.join("main.fab");
        fs::write(
            &input,
            format!("+++ toml\nlocale = \"en\"\ndiagnostics = [\"E1347\"]\n\n+++ faber\n{body}"),
        )
        .expect("write source");
        let case = super::super::single_case(&input, "clif-jit")
            .ok()
            .expect("fixture loads");
        assert_eq!(case.target.reject_tokens, ["E1347"]);

        let row = run_case(&case, &faber);
        assert_eq!(row["status"], "fail", "{name}: {row}");
        assert_eq!(row["exit"], faber_cli_core::exit_status::SOFTWARE);
        assert!(row.get("refusal").is_none());
        assert_eq!(
            row["reason"],
            "diagnostics oracle expected a rejection, but compilation succeeded"
        );
        assert_eq!(
            row["stderr"]
                .as_str()
                .and_then(|stderr| stderr.lines().last()),
            Some(format!("error: {}", radix_mir::names::NO_ENTRY_FUNCTION).as_str())
        );
        assert!(failed_compile_report(&row).is_none());
    }
}

#[cfg(unix)]
#[test]
fn clif_jit_diagnostic_oracle_requires_compile_refusal() {
    let dir = tempfile::tempdir().expect("tempdir");
    let input = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/union-conversio/user-row-cannot-shadow-a-seeded-builtin-row/main.fab");
    let case = super::super::single_case(&input, "clif-jit")
        .ok()
        .expect("fixture loads");
    assert_eq!(case.target.reject_tokens, ["E0555"]);

    let row = run_case(&case, &fake_faber(dir.path(), "builtin-shadow"));
    assert_eq!(row["status"], "refused", "{row}");
    assert_eq!(row["reason"], "E0555");
    assert_eq!(row["refusal"], "designed");
    assert!(row["diagnostics"].as_str().is_some());

    let row = run_case(&case, &fake_faber(dir.path(), "refuse"));
    assert_eq!(row["status"], "fail", "{row}");
    assert!(row.get("refusal").is_none());
    assert_eq!(row["reason"], "reject diagnostic token(s) missing: E0555");
    assert!(failed_compile_report(&row).is_some());

    let row = run_case(&case, &fake_faber(dir.path(), "runtime-exit-with-code"));
    assert_eq!(row["status"], "fail", "{row}");
    assert_eq!(row["exit"], faber_cli_core::exit_status::SOFTWARE);
    assert!(row.get("refusal").is_none());
    assert!(row.get("diagnostics").is_none());
    assert_eq!(
        row["reason"],
        "diagnostics oracle expected a compilation refusal, but none was reported"
    );
    assert!(row["stderr"].as_str().is_some());
}

#[cfg(unix)]
#[test]
fn an_engine_refusal_matches_its_named_known_failure_pin() {
    let dir = tempfile::tempdir().expect("tempdir");
    let faber = fake_faber(dir.path(), "engine-refuse");
    let mut case = running_case(dir.path());
    case.target.outcome = Outcome::Rejects;
    case.target.phase = Some("run".to_owned());
    let row = run_case(&case, &faber);
    assert_eq!(row["status"], "refused");
    assert_eq!(row["exit"], 69);
    let diagnostics = row["diagnostics"]
        .as_str()
        .expect("a refused row carries the complete diagnostic stream");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: fake-faber subprocess stderr contract pins the recorded code.
    assert!(
        diagnostics.contains("error[ENGINE001:refused]"),
        "{diagnostics}"
    );
    assert!(
        diagnostics.contains("device metal lacks the called capability: needs float64"),
        "{diagnostics}"
    );
}

#[cfg(unix)]
#[test]
fn a_case_that_runs_but_differs_fails() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Runs, but prints something other than the golden: the parity worklist.
    let faber = fake_faber(dir.path(), "run");
    let mut case = running_case(dir.path());
    let expect = case.expect.as_mut().expect("expectation");
    expect.stdout = Some(Fixture::text("goodbye\n"));
    let row = run_case(&case, &faber);
    assert_eq!(row["status"], "fail");
    assert_eq!(row["reason"], "stdout mismatch");
}

/// These acceptance cases must retain their numerical oracle on both CPU lanes. A native
/// refusal is tested separately by the refusal tests above; it cannot replace execution here.
#[test]
fn vector_acceptance_cases_keep_their_pass_and_numerical_oracles() {
    let suite = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device");
    for (name, stdout, kernel) in [
        ("c4-vector-param", "40.0\n", "kdot"),
        ("c4-byte-vector-param", "12\n14\n33\n77\n", "byte_pair_u8"),
    ] {
        let manifest_path = suite.join(name).join("case.toml");
        let manifest = fs::read_to_string(&manifest_path).expect("acceptance manifest");
        for target in ["interpreter", "clif-jit"] {
            let case = super::super::parse_case(
                &manifest,
                &manifest_path,
                &suite,
                target,
                &BTreeMap::new(),
                &BTreeMap::new(),
                None,
            )
            .expect("acceptance case loads");
            assert!(
                matches!(case.target.outcome, Outcome::Pass),
                "{name} on {target} must execute, not accept a refusal"
            );
            let expect = case.expect.as_ref().expect("numerical oracle");
            assert_eq!(expect.exit, 0);
            assert_eq!(
                expect.stdout.as_ref().expect("stdout oracle").bytes,
                stdout.as_bytes(),
                "{name} on {target}"
            );
            if target == "clif-jit" {
                let refused = exited(
                    69,
                    "",
                    &format!(
                        "error[ENGINE002:refused] refusing to run kernel `{kernel}` on the interpreted lane engine: kernel body place projection\n"
                    ),
                );
                assert_eq!(judge_refusal(&case, Judged::Pass, &refused).0, "refused");
            }
        }
    }
}

/// `parse_case` resolves a `clif-jit` pin, then the case's `runner` pin, then
/// the group's `clif-jit`/`runner` expectation — the runner lane's own.
#[test]
fn clif_jit_expectations_fall_back_to_the_runner_pins() {
    let dir = tempfile::tempdir().expect("suite");
    fs::write(dir.path().join("main.fab"), "main {}\n").expect("input");
    let manifest = dir.path().join("case.toml");
    let source = "version = 1\ninput = 'main.fab'\n[expect]\ncheck_only = true\n[targets.interpreter]\ntimeout_secs = 7\nargs = ['interpreter']\n";
    let load = |source: &str| {
        super::super::parse_case(
            source,
            &manifest,
            dir.path(),
            "clif-jit",
            &BTreeMap::new(),
            &BTreeMap::new(),
            None,
        )
        .expect("execution options")
    };
    let fallback = load(source);
    assert_eq!(fallback.timeout, Duration::from_secs(7));
    assert_eq!(fallback.args, ["interpreter"]);
    let own = load(&format!(
        "{source}\n[targets.clif-jit]\ntimeout_secs = 9\nargs = ['jit']\n"
    ));
    assert_eq!(own.timeout, Duration::from_secs(9));
    assert_eq!(own.args, ["jit"]);
    assert!(matches!(own.target.outcome, Outcome::Pass));
}

/// Load a directory case whose only oracle is a file digest, pinned on the runner only, as the
/// `clif-jit` lane sees it. Loading must succeed: file oracles are not a runner-only feature.
#[cfg(unix)]
fn file_oracle_case(dir: &Path, digest_of: &[u8]) -> Case {
    let manifest_path = dir.join("case.toml");
    fs::write(dir.join("main.fab"), "main {\n}\n").expect("write source");
    let manifest = format!(
        "version = 1\ninput = \"main.fab\"\nargs = [\"{{file:out/result.bin}}\"]\n\n\
         [expect]\nfiles = [{{ path = \"out/result.bin\", sha256 = \"{}\" }}]\n\n\
         [targets.interpreter]\n",
        handroll::sha256_hex(digest_of)
    );
    super::super::parse_case(
        &manifest,
        &manifest_path,
        dir,
        "clif-jit",
        &BTreeMap::new(),
        &BTreeMap::new(),
        None,
    )
    .expect("a file-oracle case loads on the clif-jit lane")
}

#[cfg(unix)]
#[test]
fn a_file_oracle_case_runs_on_clif_jit_and_judges_the_written_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let faber = fake_faber(dir.path(), "write");

    let row = run_case(&file_oracle_case(dir.path(), b"sliced"), &faber);
    assert_eq!(row["status"], "pass", "{row}");
    // The placeholder reached the program as a path inside a fresh output directory, not as
    // literal text and not inside the case directory.
    let argv = row["command"]["argv"].as_array().expect("argv");
    let output = argv
        .last()
        .and_then(|arg| arg.as_str())
        .expect("output arg");
    assert!(output.ends_with("out/result.bin"), "{output}");
    assert!(!output.contains("{file:"), "{output}");
    assert!(!Path::new(output).starts_with(dir.path()), "{output}");

    let row = run_case(&file_oracle_case(dir.path(), b"expected bytes"), &faber);
    assert_eq!(row["status"], "fail", "{row}");
    let reason = row["reason"].as_str().expect("reason");
    assert!(
        reason.contains("file SHA-256 mismatch for out/result.bin"),
        "{reason}"
    );
}

#[cfg(unix)]
#[test]
fn a_file_oracle_the_run_never_writes_fails_as_missing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let faber = fake_faber(dir.path(), "run");
    let row = run_case(&file_oracle_case(dir.path(), b"sliced"), &faber);
    assert_eq!(row["status"], "fail", "{row}");
    let reason = row["reason"].as_str().expect("reason");
    assert!(reason.contains("<missing>"), "{reason}");
}

#[test]
fn clif_jit_target_forwards_a_pinned_device_mode_before_the_input() {
    let mut case = base_case();
    case.target.device_mode = Some(faber_cli_core::cli::DeviceMode::Eligible);
    assert_eq!(
        clif_jit_run_args(&case, None),
        [
            "run",
            "--target",
            "clif-jit",
            "--device",
            "cpu",
            "--device-mode",
            "eligible",
            "/d/main.fab"
        ]
    );
}

#[cfg(unix)]
#[test]
fn check_only_libraries_require_no_entry_and_valid_mir() {
    for lower_exit in [0, 65] {
        let dir = tempfile::tempdir().expect("tempdir");
        let faber = dir.path().join("faber");
        let script = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"$PWD/commands\"\nif [ \"$1\" = check ]; then exit {lower_exit}; fi\necho '{no_entry}' >&2\nexit 70\n",
            no_entry = radix_mir::names::NO_ENTRY_FUNCTION,
        );
        fs::write(&faber, script).expect("write fake faber");
        fs::set_permissions(&faber, fs::Permissions::from_mode(0o755)).expect("chmod");
        let mut case = running_case(dir.path());
        let expectation = case.expect.as_mut().expect("expectation");
        expectation.check_only = true;
        expectation.stdout = None;
        let row = run_case(&case, &faber);
        assert_eq!(row["status"], if lower_exit == 0 { "pass" } else { "fail" });
        assert_eq!(row["phase"], "lower");
        assert_eq!(row["lower_exit"], lower_exit);
        let commands = fs::read_to_string(dir.path().join("commands")).expect("command log");
        let commands: Vec<_> = commands.lines().collect();
        assert_eq!(commands.len(), 2);
        assert!(commands[0].starts_with("run --target clif-jit --device cpu "));
        assert!(commands[1].starts_with("check --lower --target interpreter "));
    }
}

#[cfg(unix)]
#[test]
fn successful_reference_execution_never_replaces_a_jit_refusal() {
    let dir = tempfile::tempdir().expect("tempdir");
    let faber = fake_faber(dir.path(), "jit-refuse-reference-run");
    let mut case = running_case(dir.path());
    case.expect.as_mut().expect("expectation").check_only = true;
    let row = run_case(&case, &faber);
    assert_eq!(row["status"], "fail");
    assert!(row.get("lower_command").is_none());
    assert_eq!(row["exit"], 65);
}

#[cfg(unix)]
#[test]
fn a_case_with_a_test_section_runs_it_on_the_jit_and_a_blocked_test_fails_the_case() {
    let dir = tempfile::tempdir().expect("tempdir");
    let faber = fake_faber(dir.path(), "run-and-test");
    let mut case = running_case(dir.path());
    case.has_tests = true;
    let row = run_case(&case, &faber);
    assert_eq!(row["status"], "fail", "{row}");
    assert_eq!(row["tests"]["passed"], 1);
    assert_eq!(row["tests"]["blocked"], 1);
    let reason = row["reason"].as_str().expect("reason");
    assert!(
        reason.contains("draws") && reason.contains("refused by name"),
        "{reason}"
    );
    let argv = fs::read_to_string(dir.path().join("test-argv")).expect("test command was run");
    assert!(
        !argv.contains("interpreter"),
        "tests never run on the interpreter: {argv}"
    );
    assert!(
        argv.contains("--device cpu") && argv.contains("--only-in clif-jit"),
        "{argv}"
    );
}

#[cfg(unix)]
#[test]
fn a_test_only_case_runs_only_its_tests() {
    let dir = tempfile::tempdir().expect("tempdir");
    let faber = fake_faber(dir.path(), "run-and-test");
    let mut case = running_case(dir.path());
    case.has_tests = true;
    case.test_only = true;
    let row = run_case(&case, &faber);
    assert_eq!(row["phase"], "test", "{row}");
    assert_eq!(row["tests"]["passed"], 1);
    assert!(row.get("command").is_none(), "no program ran: {row}");
}

#[test]
fn needs_device_only_skips_cpu_without_starting_child() {
    let mut case = base_case();
    case.needs_device_only = true;
    let row = run_case(&case, Path::new("/nonexistent/faber"));
    assert_eq!(row["status"], "not-applicable");
    assert!(row.get("command").is_none());
    assert!(row.get("exit").is_none());
    assert!(row["reason"].as_str().unwrap().contains("needs-device"));
}

#[test]
fn needs_device_declaration_requires_exact_reason() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("case.fab");
    for (header, expected) in [
        ("no_expected = \"needs-device\"", true),
        ("no_expected = \"rejects\"", false),
        ("", false),
    ] {
        fs::write(
            &path,
            format!("+++ toml\n{header}\n+++ faber\nmain {{ }}\n"),
        )
        .unwrap();
        let case =
            super::super::single_case(&path, "clif-jit").unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(case.needs_device_only, expected);
    }
}

#[cfg(unix)]
#[test]
fn needs_device_does_not_hide_undeclared_refusal() {
    let dir = tempfile::tempdir().expect("tempdir");
    let executable = dir.path().join("fake");
    fs::write(
        &executable,
        "#!/bin/sh\necho 'error[PKG001:E_DEVICE_UNSUPPORTED] unsupported' >&2\nexit 69\n",
    )
    .unwrap();
    fs::set_permissions(&executable, fs::Permissions::from_mode(0o755)).unwrap();
    let row = run_case(&running_case(dir.path()), &executable);
    assert_eq!(row["status"], "refused");
    assert_eq!(row["refusal"], "never");
}

#[cfg(unix)]
#[test]
fn implicit_entryless_fixtures_require_exact_no_entry_evidence() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/schema");
    let dir = tempfile::tempdir().expect("tempdir");
    let faber = fake_faber(dir.path(), "entryless");
    for name in ["localized-inline-en", "localized-inline-he"] {
        let case = super::super::single_case(&root.join(name).join("main.fab"), "clif-jit")
            .ok()
            .expect("load declaration-only fixture");
        assert!(case.implicit_library);
        let row = run_case(&case, &faber);
        assert_eq!(row["status"], "pass", "{name}: {row}");
        assert_eq!(row["exit"], 0);
    }
    let mut case = running_case(dir.path());
    case.implicit_library = true;
    let trap = fake_faber(dir.path(), "runtime-exit-with-code");
    assert_eq!(run_case(&case, &trap)["status"], "fail");
    case.implicit_library = false;
    let entryless = fake_faber(dir.path(), "entryless");
    assert_eq!(run_case(&case, &entryless)["status"], "fail");
}
