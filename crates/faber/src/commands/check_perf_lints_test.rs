//! Check-only performance exempla pin warning identities at the CLI boundary.

use std::path::{Path, PathBuf};
use std::process::Command;

fn corpus_case(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/concept/perf-lints")
        .join(name)
}

fn check(path: &Path) -> (bool, String) {
    let output = Command::new(super::format_test::faber_binary())
        .arg("check")
        .arg(path)
        .output()
        .expect("run faber check on performance exemplar");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn assert_pair(flagged: &str, clean: &str, identity: &str) {
    let (flagged_ok, flagged_output) = check(&corpus_case(flagged));
    assert!(
        flagged_ok,
        "warning-only check should succeed: {flagged_output}"
    );
    assert!(
        flagged_output.contains(identity),
        "{identity} absent from {flagged}: {flagged_output}"
    );

    let (clean_ok, clean_output) = check(&corpus_case(clean));
    assert!(clean_ok, "clean check should succeed: {clean_output}");
    assert!(
        !clean_output.contains(identity),
        "{identity} unexpectedly present in {clean}: {clean_output}"
    );
}

#[test]
fn performance_warning_examples_match_check_oracles() {
    use radix::module::diagnostics::DiagnosticId;

    assert_pair(
        "kernel-index-unproven.fab",
        "kernel-index-proven.fab",
        &format!("warning[{}]", DiagnosticId::UnprovenKernelIndex.code()),
    );
    assert_pair(
        "kernel-narrowing-guarded.fab",
        "kernel-narrowing-checkfree.fab",
        &format!("warning[{}]", DiagnosticId::NarrowingAnnotationGuard.code()),
    );
    assert_pair(
        "batch-host-sync.fab",
        "batch-read-after.fab",
        &format!("warning[{}]", DiagnosticId::WarnBatchHostSync038.code()),
    );
}
