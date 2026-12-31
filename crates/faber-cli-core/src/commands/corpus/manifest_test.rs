use super::super::selection::Selectors;
use super::super::{
    CASE_TIMEOUT_SECS, Case, FileOracle, Outcome, load_suite, single_case, validate_file_arguments,
    validate_file_oracles,
};
use super::{
    BehaviorStatus, ExitExpectation, ResolvedOutcome, TargetApplicability, TargetContract,
    load_single_manifest, load_suite_manifest,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

fn write_file(path: &Path, contents: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent directory");
    }
    fs::write(path, contents).expect("write fixture file");
}

fn digest(bytes: &[u8]) -> String {
    handroll::sha256_hex(bytes)
}

fn assert_contract_matches_case(contract: &TargetContract, case: &Case, target: &str) {
    let expected_outcome = ResolvedOutcome::from_outcome(case.target.outcome);
    assert_eq!(contract.target, target, "case {}", case.id);
    assert_eq!(
        contract.outcome, expected_outcome,
        "case {} ({target})",
        case.id
    );
    assert_eq!(
        contract.reason, case.target.reason,
        "case {} ({target})",
        case.id
    );
    assert_eq!(
        contract.phase, case.target.phase,
        "case {} ({target})",
        case.id
    );
    assert_eq!(
        contract.group_declared_noop, case.target.group_declared_noop,
        "case {} ({target})",
        case.id
    );
    assert_eq!(
        contract.needs_device_only, case.needs_device_only,
        "case {} ({target})",
        case.id
    );
    assert_eq!(
        contract.device_mode, case.target.device_mode,
        "case {} ({target})",
        case.id
    );
    assert_eq!(
        contract.engine, case.target.engine,
        "case {} ({target})",
        case.id
    );
    assert_eq!(
        contract.threads, case.target.threads,
        "case {} ({target})",
        case.id
    );
    assert_eq!(contract.args, case.args, "case {} ({target})", case.id);
    assert_eq!(
        contract.working_dir, case.dir,
        "case {} ({target})",
        case.id
    );
    assert_eq!(contract.stdin, case.stdin, "case {} ({target})", case.id);
    assert_eq!(
        contract.files, case.file_oracles,
        "case {} ({target})",
        case.id
    );
    assert_eq!(
        contract.reject_tokens, case.target.reject_tokens,
        "case {} ({target})",
        case.id
    );
    assert_eq!(
        contract.implicit_library, case.implicit_library,
        "case {} ({target})",
        case.id
    );
    assert_eq!(
        contract.run_timeout, case.timeout,
        "case {} ({target})",
        case.id
    );
    assert_eq!(
        contract.setup_timeout,
        case.setup_timeout(),
        "case {} ({target})",
        case.id
    );
    let expected_run_tests = case.has_tests
        && matches!(case.target.outcome, Outcome::Pass)
        && matches!(target, "clif-jit" | "interpreter");
    assert_eq!(
        contract.run_tests, expected_run_tests,
        "case {} ({target})",
        case.id
    );
    if let Some(expected) = case.expect.as_ref() {
        assert_eq!(
            contract.exit,
            ExitExpectation::from_flags(expected.exit, expected.exit_nonzero),
            "case {} ({target})",
            case.id
        );
        assert_eq!(
            contract.stdout, expected.stdout,
            "case {} ({target})",
            case.id
        );
        assert_eq!(
            contract.stderr, expected.stderr,
            "case {} ({target})",
            case.id
        );
        assert_eq!(
            contract.stdout_contains, expected.stdout_contains,
            "case {} ({target})",
            case.id
        );
        assert_eq!(
            contract.stderr_contains, expected.stderr_contains,
            "case {} ({target})",
            case.id
        );
        assert_eq!(
            contract.check_only, expected.check_only,
            "case {} ({target})",
            case.id
        );
    } else {
        assert_eq!(contract.exit, ExitExpectation::Exact(0));
        assert_eq!(contract.stdout, None);
        assert_eq!(contract.stderr, None);
        assert_eq!(contract.stdout_contains, None);
        assert!(contract.stderr_contains.is_empty());
        assert!(!contract.check_only);
    }
}

fn build_mixed_suite(root: &Path) -> String {
    let file_hash_upper = digest(b"artifact-bytes").to_ascii_uppercase();
    write_file(
        &root.join("corpus.toml"),
        r#"
version = 1
cases_dir = "cases"
group = "mixed"

[expectations.mixed.roundtrip]
outcome = "not-applicable"
reason = "group disables roundtrip"

[domains]
core = ["general", "errors"]
"#,
    );

    // 1. Passing fixture with stdout + stderr goldens.
    write_file(
        &root.join("cases/01-passing.fab"),
        r#"+++ toml
category = "general"

+++ faber
main { }

+++ text stdout
hello

+++ text stderr
note
"#,
    );

    // 2. Check-only fixture with no output assertions.
    write_file(
        &root.join("cases/02-check-only/case.toml"),
        r#"version = 1
category = "general"
input = "main.fab"

[expect]
check_only = true
"#,
    );
    write_file(
        &root.join("cases/02-check-only/main.fab"),
        "+++ faber\nmain { }\n",
    );

    // 3. Test-only fixture (runs on clif-jit/interpreter; not-applicable elsewhere).
    write_file(
        &root.join("cases/03-test-only.fab"),
        r#"+++ toml
category = "general"

+++ faber test
test "ok" { }
"#,
    );

    // 4. Shared pinned refusal fixture.
    write_file(
        &root.join("cases/04-shared-refusal.fab"),
        r#"+++ toml
category = "errors"
diagnostics = ["E0297"]

+++ faber
main { }
"#,
    );

    // 5. Stdin fixture (text + base64).
    write_file(
        &root.join("cases/05-stdin.fab"),
        r#"+++ toml
category = "general"

+++ faber
main { }

+++ text stdin
input-line

+++ text stdout
echoed
"#,
    );

    // 6. File output fixture with uppercase hex digest and target override args/timeout.
    write_file(
        &root.join("cases/06-file-output/case.toml"),
        &format!(
            r#"version = 1
category = "general"
input = "main.fab"
args = ["--out", "{{file:out.bin}}"]

[expect]
files = [{{ path = "out.bin", sha256 = "{file_hash_upper}" }}]

[targets.c]
args = ["--c-out", "{{file:out.bin}}"]
timeout_secs = 25

[targets.go]
timeout_secs = 300
"#
        ),
    );
    write_file(
        &root.join("cases/06-file-output/main.fab"),
        "+++ faber\nmain { }\n",
    );

    // 7. Expected trap fixture with reference stderr section.
    write_file(
        &root.join("cases/07-expected-trap.fab"),
        r#"+++ toml
category = "errors"

[case.expect]
exit_nonzero = true
stderr_contains = ["boom"]

+++ faber
main { }

+++ text stderr
reference trap wording
"#,
    );

    // 8. Target-specific expect override (shared behavior stays exit 0 + stdout).
    write_file(
        &root.join("cases/08-target-override.fab"),
        r#"+++ toml
category = "general"

[case.expect]
stderr_contains = ["shared-note"]

[case.targets.c.expect]
exit_nonzero = true
stderr_contains = ["E1765", "library modules"]

[case.targets.go]
diagnostics = ["E1765"]

+++ faber
main { }

+++ text stdout
shared-ok
"#,
    );

    // 9. Target-specific invocation inheritance from interpreter pin.
    write_file(
        &root.join("cases/09-inherit-interpreter/case.toml"),
        r#"version = 1
category = "general"
input = "main.fab"

[expect]
check_only = true

[targets.interpreter]
args = ["--shared-arg"]
device_mode = "eligible"
engine = "cpu"
threads = [1, 4]
timeout_secs = 40
"#,
    );
    write_file(
        &root.join("cases/09-inherit-interpreter/main.fab"),
        "+++ faber\nmain { }\n",
    );

    // 10. Source build target binding + device-only fixture.
    write_file(
        &root.join("cases/10-bound-python.fab"),
        r#"+++ toml
category = "general"
[build]
target = "python"

+++ faber
main { }
"#,
    );
    write_file(
        &root.join("cases/11-needs-device.fab"),
        r#"+++ toml
category = "general"
no_expected = "needs-device"

+++ faber
main { }
"#,
    );

    file_hash_upper.to_ascii_lowercase()
}

#[test]
fn manifest_matches_ordinary_runner_across_all_fixture_kinds() {
    let temp = tempfile::tempdir().expect("temp suite");
    let expected_hash = build_mixed_suite(temp.path());
    let targets = ["clif-jit", "c", "go", "isa", "roundtrip", "python"];
    let manifest = load_suite_manifest(temp.path(), &targets, &Selectors::default())
        .unwrap_or_else(|err| panic!("load manifest: {err}"));

    assert_eq!(manifest.targets, targets);
    assert_eq!(manifest.len(), 11);

    for target in targets {
        let ordinary =
            load_suite(temp.path(), target).unwrap_or_else(|err| panic!("load {target}: {err}"));
        assert_eq!(manifest.len(), ordinary.cases.len(), "target {target}");
        for (index, (entry, case)) in manifest.cases.iter().zip(&ordinary.cases).enumerate() {
            assert_eq!(entry.index, index);
            assert_eq!(entry.id, case.id);
            assert_eq!(entry.fingerprint, case.fingerprint());
            assert_eq!(entry.category, case.category);
            assert_eq!(entry.domain, case.domain);
            assert_eq!(entry.input, case.input);
            assert_eq!(entry.working_dir, case.dir);
            assert_eq!(entry.has_tests, case.has_tests);
            assert_eq!(entry.test_only, case.test_only);
            assert_eq!(entry.needs_device_only, case.needs_device_only);
            let contract = entry
                .target(target)
                .unwrap_or_else(|| panic!("missing contract for {target}"));
            assert_contract_matches_case(contract, case, target);
        }
    }

    // Passing fixture keeps exact exit 0 and both stream goldens.
    let passing = manifest.case("01-passing.fab").expect("passing");
    assert_eq!(passing.behavior.status, BehaviorStatus::Runnable);
    assert_eq!(passing.behavior.exit, ExitExpectation::Exact(0));
    assert!(passing.behavior.exit.expects_clean_exit());
    let stdout = passing.behavior.stdout.as_ref().expect("stdout fixture");
    assert_eq!(stdout.format, radix::module::driver::SectionFormat::Text);
    assert_eq!(stdout.bytes, b"hello\n");
    assert!(stdout.origin.ends_with("01-passing.fab: +++ text stdout"));

    // Check-only fixture.
    let check_only = manifest.case("02-check-only").expect("check-only");
    assert!(check_only.behavior.check_only);
    assert!(check_only.target("clif-jit").expect("clif").check_only);

    // Test-only fixture: applicable on clif-jit, not-applicable on c/go/isa.
    let test_only = manifest.case("03-test-only.fab").expect("test-only");
    assert_eq!(test_only.behavior.status, BehaviorStatus::TestOnly);
    let clif_test = test_only.target("clif-jit").expect("clif");
    assert_eq!(clif_test.outcome, ResolvedOutcome::Pass);
    assert!(clif_test.run_tests);
    let c_test = test_only.target("c").expect("c");
    assert_eq!(c_test.outcome, ResolvedOutcome::NotApplicable);
    assert!(!c_test.run_tests);

    // Shared pinned refusal.
    let refusal = manifest.case("04-shared-refusal.fab").expect("refusal");
    assert_eq!(refusal.behavior.status, BehaviorStatus::SharedReject);
    assert_eq!(refusal.behavior.diagnostics, vec!["E0297"]);
    for target in ["clif-jit", "c", "go", "isa"] {
        let contract = refusal.target(target).expect("target");
        assert_eq!(contract.outcome, ResolvedOutcome::Rejects);
        assert_eq!(contract.reject_tokens, vec!["E0297"]);
    }

    // Stdin fixture.
    let stdin = manifest.case("05-stdin.fab").expect("stdin");
    assert!(stdin.behavior.stdin.is_some());
    assert_eq!(stdin.behavior.stdin, stdin.target("c").expect("c").stdin);

    // File output fixture with per-target overrides surviving fan-out.
    let file_case = manifest.case("06-file-output").expect("file output");
    assert_eq!(file_case.behavior.args, vec!["--out", "{file:out.bin}"]);
    assert_eq!(file_case.behavior.files[0].sha256, expected_hash);
    let clif_file = file_case.target("clif-jit").expect("clif");
    assert!(!clif_file.from_target_override);
    assert_eq!(clif_file.args, vec!["--out", "{file:out.bin}"]);
    assert_eq!(
        clif_file.run_timeout,
        Duration::from_secs(CASE_TIMEOUT_SECS)
    );
    assert_eq!(
        clif_file.setup_timeout,
        Duration::from_secs(CASE_TIMEOUT_SECS)
    );
    let c_file = file_case.target("c").expect("c");
    assert!(c_file.from_target_override);
    assert_eq!(c_file.args, vec!["--c-out", "{file:out.bin}"]);
    assert_eq!(c_file.run_timeout, Duration::from_secs(25));
    assert_eq!(c_file.setup_timeout, Duration::from_secs(CASE_TIMEOUT_SECS));
    let out_dir = Path::new("/tmp/out-dir");
    assert_eq!(
        c_file.resolve_args(Some(out_dir)),
        vec!["--c-out", "/tmp/out-dir/out.bin"]
    );
    let go_file = file_case.target("go").expect("go");
    assert!(go_file.from_target_override);
    assert_eq!(go_file.run_timeout, Duration::from_secs(300));
    assert_eq!(go_file.setup_timeout, Duration::from_secs(300));

    // Expected trap fixture keeps stderr reference fixture but expects nonzero exit.
    let trap = manifest.case("07-expected-trap.fab").expect("trap");
    assert_eq!(trap.behavior.exit, ExitExpectation::NonZero);
    assert!(!trap.behavior.exit.expects_clean_exit());
    assert!(trap.behavior.stderr.is_some());
    assert_eq!(trap.behavior.stderr_contains, vec!["boom"]);
    let c_trap = trap.target("c").expect("c");
    assert_eq!(c_trap.exit, ExitExpectation::NonZero);
    assert!(!c_trap.exit.expects_clean_exit());

    // Target-specific expect and diagnostics overrides never pollute behavior or siblings.
    let override_case = manifest.case("08-target-override.fab").expect("override");
    assert_eq!(override_case.behavior.status, BehaviorStatus::Runnable);
    assert_eq!(override_case.behavior.exit, ExitExpectation::Exact(0));
    assert_eq!(override_case.behavior.stderr_contains, vec!["shared-note"]);
    assert!(override_case.behavior.diagnostics.is_empty());

    let clif_ov = override_case.target("clif-jit").expect("clif");
    assert_eq!(clif_ov.outcome, ResolvedOutcome::Pass);
    assert_eq!(clif_ov.exit, ExitExpectation::Exact(0));
    assert_eq!(clif_ov.stderr_contains, vec!["shared-note"]);

    let c_ov = override_case.target("c").expect("c");
    assert!(c_ov.from_target_override);
    assert_eq!(c_ov.outcome, ResolvedOutcome::Pass);
    assert_eq!(c_ov.exit, ExitExpectation::NonZero);
    assert_eq!(c_ov.stderr_contains, vec!["E1765", "library modules"]);

    let go_ov = override_case.target("go").expect("go");
    assert!(go_ov.from_target_override);
    assert_eq!(go_ov.outcome, ResolvedOutcome::Rejects);
    assert_eq!(go_ov.reject_tokens, vec!["E1765"]);
    assert!(go_ov.stderr_contains.is_empty());

    // Interpreter pin inheritance tracks invocation settings separately per target.
    let inherit = manifest
        .case("09-inherit-interpreter")
        .expect("inherit-interpreter");
    let clif_inh = inherit.target("clif-jit").expect("clif");
    assert!(clif_inh.inherited_from_interpreter);
    assert_eq!(clif_inh.args, vec!["--shared-arg"]);
    assert_eq!(clif_inh.engine, None);
    assert_eq!(clif_inh.threads, None);
    assert_eq!(clif_inh.run_timeout, Duration::from_secs(40));
    let c_inh = inherit.target("c").expect("c");
    assert!(c_inh.inherited_from_interpreter);
    assert_eq!(c_inh.engine.as_deref(), Some("cpu"));
    assert_eq!(c_inh.threads, Some(vec![1, 4]));
    let isa_inh = inherit.target("isa").expect("isa");
    assert!(!isa_inh.inherited_from_interpreter);
    assert_eq!(isa_inh.engine, None);
    assert_eq!(isa_inh.threads, None);

    // Build target binding, needs-device applicability, and roundtrip group noop.
    let bound = manifest.case("10-bound-python.fab").expect("bound");
    assert_eq!(bound.behavior.status, BehaviorStatus::TargetBound);
    assert_eq!(bound.bound_target.as_deref(), Some("python"));
    assert_eq!(bound.package_library_home, None);
    assert_eq!(
        bound.target("python").expect("python").outcome,
        ResolvedOutcome::Pass
    );
    assert_eq!(
        bound.target("clif-jit").expect("clif").outcome,
        ResolvedOutcome::NotApplicable
    );
    let device = manifest.case("11-needs-device.fab").expect("device");
    assert_eq!(device.behavior.status, BehaviorStatus::NeedsDevice);
    let clif_dev = device.target("clif-jit").expect("clif");
    assert_eq!(
        clif_dev.applicability_on_device("cpu"),
        TargetApplicability::NotApplicable {
            reason: Some("no_expected = needs-device on cpu")
        }
    );
    assert_eq!(
        clif_dev.applicability_on_device("metal"),
        TargetApplicability::Applicable
    );
    let rt_passing = passing.target("roundtrip").expect("roundtrip");
    assert!(rt_passing.group_declared_noop);
    assert_eq!(rt_passing.outcome, ResolvedOutcome::NotApplicable);
}

#[test]
fn manifest_matches_real_reference_and_behavior_suites_and_preserves_overrides() {
    let targets = ["clif-jit", "c", "go", "isa"];
    let repo_corpus = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus");
    for suite_name in ["reference", "behavior"] {
        let root = repo_corpus.join(suite_name);
        let manifest = load_suite_manifest(&root, &targets, &Selectors::default())
            .unwrap_or_else(|err| panic!("{suite_name} manifest: {err}"));
        assert!(!manifest.is_empty(), "{suite_name} must discover cases");
        for target in targets {
            let ordinary = load_suite(&root, target)
                .unwrap_or_else(|err| panic!("{suite_name} ({target}): {err}"));
            assert_eq!(
                manifest.len(),
                ordinary.cases.len(),
                "{suite_name} ({target}) count"
            );
            for (index, (entry, case)) in manifest.cases.iter().zip(&ordinary.cases).enumerate() {
                assert_eq!(entry.index, index);
                assert_eq!(entry.id, case.id);
                let contract = entry.target(target).expect("target contract");
                assert_contract_matches_case(contract, case, target);
            }
        }
    }

    // Spot-check real target-override fixtures in corpus/reference survive fan-out independently.
    let reference = load_suite_manifest(
        &repo_corpus.join("reference"),
        &targets,
        &Selectors::default(),
    )
    .unwrap_or_else(|err| panic!("reference manifest: {err}"));
    let approx = reference
        .case("concept/fractus-approximata/fractus-approximata.fab")
        .expect("fractus-approximata case");
    assert_eq!(approx.behavior.status, BehaviorStatus::Runnable);
    assert_eq!(approx.behavior.exit, ExitExpectation::Exact(0));
    assert_eq!(
        approx.target("clif-jit").expect("clif").exit,
        ExitExpectation::Exact(0)
    );
    let approx_c = approx.target("c").expect("c");
    assert!(approx_c.from_target_override);
    assert_eq!(approx_c.exit, ExitExpectation::NonZero);
    assert!(approx_c.stderr_contains.contains(&"E1765".to_owned()));

    let async_fs = reference
        .case("concept/async-fs-leget/async-solum-leget.fab")
        .expect("async-solum-leget case");
    assert_eq!(async_fs.behavior.status, BehaviorStatus::Runnable);
    assert_eq!(
        async_fs.target("clif-jit").expect("clif").outcome,
        ResolvedOutcome::Pass
    );
    let async_fs_c = async_fs.target("c").expect("c");
    assert!(async_fs_c.from_target_override);
    assert_eq!(async_fs_c.outcome, ResolvedOutcome::Rejects);
    assert_eq!(async_fs_c.reject_tokens, vec!["E1765"]);
}

#[test]
fn indexed_file_oracle_and_argument_validation_handles_many_and_edge_cases() {
    const COUNT: usize = 256;
    let mut oracles: Vec<FileOracle> = (0..COUNT)
        .map(|i| FileOracle {
            path: PathBuf::from(format!("dir/out-{i}.bin")),
            sha256: digest(format!("payload-{i}").as_bytes()).to_ascii_uppercase(),
        })
        .collect();
    let args: Vec<String> = (0..COUNT)
        .map(|i| format!("{{file:dir/out-{i}.bin}}"))
        .collect();

    validate_file_oracles("bulk", &mut oracles).expect("256 unique oracles validate");
    assert!(
        oracles
            .iter()
            .all(|oracle| { oracle.sha256.bytes().all(|byte| !byte.is_ascii_uppercase()) })
    );
    validate_file_arguments("bulk", &args, &oracles).expect("256 placeholders validate");

    // Duplicate path rejected with exact path named.
    let mut duplicate = vec![oracles[0].clone(), oracles[1].clone(), oracles[0].clone()];
    let err = validate_file_oracles("dup", &mut duplicate).expect_err("duplicate rejected");
    assert!(
        err.contains("duplicate file oracle path dir/out-0.bin"),
        "{err}"
    );

    // Malformed placeholder rejected before dangling lookup.
    let err = validate_file_arguments("mal", &["{file:unterminated".to_owned()], &oracles[..1])
        .expect_err("malformed rejected");
    assert!(err.contains("malformed file argument placeholder"), "{err}");

    // Unknown placeholder rejected.
    let err = validate_file_arguments("unk", &["{file:missing.bin}".to_owned()], &oracles[..1])
        .expect_err("unknown rejected");
    assert!(
        err.contains("has no matching [expect].files oracle"),
        "{err}"
    );

    // Missing placeholder rejected.
    let err = validate_file_arguments("miss", &[], &oracles[..1]).expect_err("missing rejected");
    assert!(
        err.contains("needs matching argument \"{file:dir/out-0.bin}\""),
        "{err}"
    );

    // Non-canonical double slash matches previous behavior: first loop accepts Path equivalence,
    // second loop requires the canonical `{file:dir/out-0.bin}` token.
    let err = validate_file_arguments(
        "slash",
        &["{file:dir//out-0.bin}".to_owned()],
        &oracles[..1],
    )
    .expect_err("double-slash rejected");
    assert!(
        err.contains("needs matching argument \"{file:dir/out-0.bin}\""),
        "{err}"
    );

    // Invalid digest and unsafe path remain rejected.
    let mut bad_digest = vec![FileOracle {
        path: PathBuf::from("a.bin"),
        sha256: "xyz".to_owned(),
    }];
    assert!(validate_file_oracles("bad-hash", &mut bad_digest).is_err());

    let mut unsafe_path = vec![FileOracle {
        path: PathBuf::from("../escape.bin"),
        sha256: digest(b"x"),
    }];
    assert!(validate_file_oracles("unsafe", &mut unsafe_path).is_err());
}

#[test]
fn manifest_selection_and_single_input_and_target_validation() {
    let temp = tempfile::tempdir().expect("temp suite");
    build_mixed_suite(temp.path());

    // Selection keeps relative suite order and re-indexes cleanly.
    let selectors = Selectors {
        categories: vec!["errors".to_owned()],
        cases: vec!["01-passing.fab".to_owned()],
        ..Selectors::default()
    };
    let manifest = load_suite_manifest(temp.path(), &["clif-jit", "c"], &selectors)
        .unwrap_or_else(|err| panic!("selected manifest: {err}"));
    let ids: Vec<&str> = manifest.cases.iter().map(|case| case.id.as_str()).collect();
    assert_eq!(
        ids,
        vec![
            "01-passing.fab",
            "04-shared-refusal.fab",
            "07-expected-trap.fab"
        ]
    );
    assert_eq!(
        manifest.cases.iter().map(|c| c.index).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );

    // Single-file manifest matches single_case for both targets.
    let single_input = temp.path().join("cases/08-target-override.fab");
    let single = load_single_manifest(&single_input, &["clif-jit", "c", "go"])
        .unwrap_or_else(|err| panic!("single manifest: {err}"));
    assert_eq!(single.len(), 1);
    for target in ["clif-jit", "c", "go"] {
        let case = single_case(&single_input, target)
            .unwrap_or_else(|err| panic!("single_case ({target}): {err}"));
        assert_contract_matches_case(
            single.cases[0].target(target).expect("target"),
            &case,
            target,
        );
    }

    // Target list validation rejects empty, duplicate, and unknown targets.
    assert!(load_suite_manifest(temp.path(), &[], &Selectors::default()).is_err());
    assert!(
        load_suite_manifest(
            temp.path(),
            &["clif-jit", "clif-jit"],
            &Selectors::default()
        )
        .is_err()
    );
    assert!(load_suite_manifest(temp.path(), &["no-such-target"], &Selectors::default()).is_err());
}

#[test]
fn manifest_loads_all_suites_with_extended_targets_and_metadata() {
    let repo_corpus = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus");
    let targets = [
        "clif-jit",
        "clif",
        "c",
        "go",
        "python",
        "swift",
        "ts",
        "rust",
        "isa",
        "llvm",
        "odin",
        "wgsl",
        "metal",
        "cuda",
        "amd",
        "wasm",
        "wasm32",
        "fortran",
        "haskell",
        "pascal",
        "cobol",
        "blood",
        "basic",
        "evm",
        "aarch64",
        "x86_64",
        "stablehlo",
        "air",
        "lir",
        "kir",
        "fhir",
        "hir",
        "faber",
        "tpu",
        "xla",
    ];
    for suite_name in ["reference", "product"] {
        let root = repo_corpus.join(suite_name);
        let manifest = load_suite_manifest(&root, &targets, &Selectors::default())
            .unwrap_or_else(|err| panic!("{suite_name} extended manifest: {err}"));
        assert!(!manifest.is_empty(), "{suite_name} must discover cases");
        assert!(!manifest.embedded_only, "{suite_name}");
    }

    // Exercise embedded_only suite metadata and extended target validation against real
    // corpus/norma/corpus.toml without tripping on unrelated pre-existing malformed case headers.
    let norma_suite = super::super::read_suite_manifest(&repo_corpus.join("norma"))
        .unwrap_or_else(|err| panic!("norma suite manifest: {err}"));
    assert!(norma_suite.embedded_only);
    for target in targets {
        super::super::validate_suite_target_name(&norma_suite.targets, target)
            .unwrap_or_else(|err| panic!("norma target {target}: {err}"));
    }

    let temp_norma = tempfile::tempdir().expect("temp norma suite");
    write_file(
        &temp_norma.path().join("corpus.toml"),
        "version = 1\ncases_dir = \".\"\nembedded_only = true\n",
    );
    write_file(&temp_norma.path().join("ok.fab"), "+++ faber\nmain { }\n");
    let norma_manifest = load_suite_manifest(temp_norma.path(), &targets, &Selectors::default())
        .unwrap_or_else(|err| panic!("temp norma manifest: {err}"));
    assert!(norma_manifest.embedded_only);
    assert_eq!(norma_manifest.len(), 1);

    let product = load_suite_manifest(
        &repo_corpus.join("product"),
        &["clif-jit", "odin", "llvm"],
        &Selectors::default(),
    )
    .unwrap_or_else(|err| panic!("product manifest: {err}"));
    let cross_ad = product
        .case("cross-package-ad")
        .expect("cross-package-ad case");
    let expected_libhome = repo_corpus
        .join("product/cross-package-ad/libhome")
        .canonicalize()
        .expect("canonical libhome");
    assert_eq!(
        cross_ad.package_library_home.as_deref(),
        Some(expected_libhome.as_path())
    );

    // Verify real corpus/behavior grid-sum fixture with extended targets (loading the full
    // behavior tree currently stops on an unrelated pre-existing header bug in
    // ad-routes/materialized-triple-nested-list-reply/main.fab).
    let grid_sum_path = repo_corpus
        .join("behavior/kernel-launch/an-integer-grid-sum-is-exact-at-every-worker-count/main.fab");
    let grid_sum_manifest = load_single_manifest(
        &grid_sum_path,
        &["clif-jit", "clif", "python", "odin", "isa", "llvm", "wgsl"],
    )
    .unwrap_or_else(|err| panic!("grid-sum manifest: {err}"));
    let grid_sum = &grid_sum_manifest.cases[0];
    assert_eq!(
        grid_sum.target("python").expect("python").engine.as_deref(),
        Some("cpu")
    );
    assert_eq!(
        grid_sum.target("clif").expect("clif").engine.as_deref(),
        Some("cpu")
    );
    for target in ["odin", "isa", "llvm", "wgsl"] {
        let contract = grid_sum.target(target).expect("target contract");
        assert!(
            !contract.inherited_from_interpreter,
            "{target} must not inherit interpreter CPU sweep"
        );
        assert_eq!(contract.engine, None, "{target} engine");
        assert_eq!(contract.threads, None, "{target} threads");
    }

    let reference = load_suite_manifest(
        &repo_corpus.join("reference"),
        &["odin", "llvm", "no-such-target"],
        &Selectors::default(),
    );
    assert!(
        reference.is_err(),
        "unknown typo target must remain rejected"
    );
}

#[test]
fn non_source_build_targets_do_not_inherit_cpu_sweep_and_bind_cleanly() {
    let temp = tempfile::tempdir().expect("temp suite");
    build_mixed_suite(temp.path());
    write_file(
        &temp.path().join("cases/12-bound-odin.fab"),
        "+++ toml\ncategory = \"general\"\n[build]\ntarget = \"odin\"\n\n+++ faber\nmain { }\n",
    );
    let targets = ["odin", "isa", "llvm", "wgsl", "wasm32", "fortran"];
    let manifest = load_suite_manifest(temp.path(), &targets, &Selectors::default())
        .unwrap_or_else(|err| panic!("manifest: {err}"));
    let inherit = manifest
        .case("09-inherit-interpreter")
        .expect("inherit-interpreter");
    for target in targets {
        let contract = inherit.target(target).expect("contract");
        assert!(
            !contract.inherited_from_interpreter,
            "{target} must not inherit interpreter CPU sweep"
        );
        assert_eq!(contract.engine, None, "{target}");
        assert_eq!(contract.threads, None, "{target}");
    }
    let bound = manifest.case("12-bound-odin.fab").expect("bound odin");
    assert_eq!(bound.behavior.status, BehaviorStatus::TargetBound);
    assert_eq!(bound.bound_target.as_deref(), Some("odin"));
    assert_eq!(
        bound.target("odin").expect("odin").outcome,
        ResolvedOutcome::Pass
    );
    assert_eq!(
        bound.target("llvm").expect("llvm").outcome,
        ResolvedOutcome::NotApplicable
    );
}
