use super::*;
use crate::commands::corpus::manifest;
use crate::commands::corpus::unified_targets::ProductionBackends;

fn fixture(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

#[test]
fn test_only_dispatch_precedes_analysis_and_preserves_applicability() {
    let targets = ["isa", "clif-jit", "c", "go"];
    let manifest = manifest::load_single_manifest(
        &fixture("corpus/reference/case/sections/test-only-file.fab"),
        &targets,
    )
    .unwrap_or_else(|error| panic!("manifest: {}", error.message));
    let work = tempfile::tempdir().expect("workspace");
    let report = run_manifest(
        &manifest,
        &UnifiedConfig::new(4, work.path().to_owned()),
        &ProductionBackends,
    );
    let case = &report.cases[0];
    assert_eq!(case.frontend_analyses, 0);
    assert_eq!(case.shared_mir_lowerings, 0);
    assert_eq!(case.target("clif-jit").unwrap().phase, "test");
    for target in ["isa", "c", "go"] {
        assert_eq!(case.target(target).unwrap().status, "not-applicable");
    }
}

#[test]
fn check_only_library_candidate_excludes_rejects() {
    let manifest = manifest::load_single_manifest(
        &fixture("corpus/reference/concept/generics/prae.fab"),
        &["c"],
    )
    .unwrap_or_else(|error| panic!("manifest: {}", error.message));
    let mut contract = manifest.cases[0].target("c").unwrap().clone();
    assert!(library_candidate(&contract));
    contract.reject_tokens.push("E1234".to_owned());
    assert!(!library_candidate(&contract));
    contract.reject_tokens.clear();
    contract.outcome = super::super::manifest::ResolvedOutcome::Rejects;
    assert!(!library_candidate(&contract));
}

#[test]
fn lower_fallback_requires_proof_and_the_exact_no_entry_failure() {
    let manifest = manifest::load_single_manifest(
        &fixture("corpus/reference/concept/generics/prae.fab"),
        &["c"],
    )
    .unwrap_or_else(|error| panic!("manifest: {}", error.message));
    let contract = manifest.cases[0].target("c").unwrap();
    let stderr = b"error: no entry function in MIR program\n";
    let check = |proof, exit, stdout: &[u8], stderr: &[u8], overflow: &[String]| {
        library_fallback(contract, proof, exit, stdout, stderr, None, overflow)
    };
    assert!(!check(false, 70, b"", stderr, &[]));
    assert!(!check(true, 1, b"", stderr, &[]));
    assert!(!check(true, 70, b"", b"error: another failure", &[]));
    assert!(!check(true, 70, b"", stderr, &["overflow".into()]));
    assert!(!check(true, 70, b"unexpected", stderr, &[]));
    assert!(!check(
        true,
        70,
        b"",
        b"AddressSanitizer: error\nerror: no entry function in MIR program\n",
        &[]
    ));
    assert!(check(true, 70, b"", stderr, &[]));
    let mut expected = contract.clone();
    expected.stdout_contains = Some("wanted".into());
    assert!(!library_fallback(
        &expected,
        true,
        70,
        b"other",
        stderr,
        None,
        &[]
    ));
    assert!(library_fallback(
        &expected,
        true,
        70,
        b"wanted",
        stderr,
        None,
        &[]
    ));
    expected.stderr_contains.push("required diagnostic".into());
    assert!(!library_fallback(
        &expected,
        true,
        70,
        b"wanted",
        stderr,
        None,
        &[]
    ));
}

#[test]
fn mixed_fixture_runs_tests_only_on_the_jit_lane() {
    let manifest = manifest::load_single_manifest(
        &fixture("corpus/reference/case/sections/program-and-tests.fab"),
        &["isa", "clif-jit", "c", "go"],
    )
    .unwrap_or_else(|error| panic!("manifest: {}", error.message));
    let case = &manifest.cases[0];
    assert!(!case.test_only);
    assert!(case.target("clif-jit").unwrap().run_tests);
    for target in ["isa", "c", "go"] {
        assert!(!case.target(target).unwrap().run_tests);
    }
}
