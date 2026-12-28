use super::{Preflight, unix::Resident};
use serde_json::json;
use std::os::unix::fs::PermissionsExt;
use std::time::Duration;

static RESIDENT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn runtime_metadata_snapshot_detects_file_replacement() {
    let dir = tempfile::tempdir().expect("runtime");
    let file = dir.path().join("runtime.go");
    std::fs::write(&file, "old").expect("runtime file");
    let before = super::fingerprint(dir.path()).expect("snapshot");
    let replacement = dir.path().join("replacement");
    std::fs::write(&replacement, "new").expect("replacement");
    std::fs::rename(replacement, &file).expect("replace file");
    assert_ne!(before, super::fingerprint(dir.path()).expect("snapshot"));
}

#[test]
fn clang_driver_context_is_read_without_guessing_escaped_arguments() {
    let output = "clang version\n \"clang\" \"-cc1\" \"-triple\" \"arm64-apple-macosx15.0.0\" \"-isysroot\" \"/sdk path\"";
    assert_eq!(
        super::driver_arg(output, "-triple"),
        Some("arm64-apple-macosx15.0.0")
    );
    assert_eq!(super::driver_arg(output, "-isysroot"), Some("/sdk path"));
    assert_eq!(
        super::driver_arg("\"clang\" \"-cc1\" \"-isysroot\" \"/a\\\"b\"", "-isysroot"),
        None
    );
}

fn script(body: &str) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().expect("temporary checker directory");
    let path = dir.path().join("checker");
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).expect("write checker");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod checker");
    (dir, path)
}

#[test]
fn resident_reuses_process_and_checks_ids() {
    let _lock = RESIDENT_TEST_LOCK.lock().expect("resident test lock");
    let (_dir, path) = script(
        "read line; printf '%s\\n' '{\"version\":1,\"id\":\"1\",\"status\":\"rejected\",\"diagnostic\":\"error\"}'; read line; printf '%s\\n' '{\"version\":1,\"id\":\"2\",\"status\":\"accepted\",\"diagnostic\":\"\"}'",
    );
    let mut checker = Resident::spawn(&path).expect("spawn");
    assert_eq!(
        checker
            .request("go", "first", json!({}), Duration::from_secs(2))
            .unwrap()["status"],
        "rejected"
    );
    assert_eq!(
        checker
            .request("go", "second", json!({}), Duration::from_secs(2))
            .unwrap()["status"],
        "accepted"
    );
}

#[test]
fn resident_handles_timeout_crash_and_bad_id() {
    let _lock = RESIDENT_TEST_LOCK.lock().expect("resident test lock");
    for body in [
        "read line; exec sleep 5",
        "exit 1",
        "read line; printf '%s\\n' '{\"version\":1,\"id\":\"wrong\",\"status\":\"accepted\",\"diagnostic\":\"\"}'",
    ] {
        let (_dir, path) = script(body);
        let mut checker = Resident::spawn(&path).expect("spawn");
        assert!(
            checker
                .request("go", "x", json!({}), Duration::from_millis(100))
                .is_err()
        );
    }
}

#[test]
fn rejection_is_failed_and_reused_checker_accepts_next_case() {
    let _lock = RESIDENT_TEST_LOCK.lock().expect("resident test lock");
    let (_dir, path) = script(
        "read line; printf '%s\\n' '{\"version\":1,\"id\":\"1\",\"status\":\"rejected\",\"diagnostic\":\"ordinary source error\"}'; read line; printf '%s\\n' '{\"version\":1,\"id\":\"2\",\"status\":\"accepted\",\"diagnostic\":\"\"}'",
    );
    let input = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/byte-slice-view/byte-view-endian-tensor-roundtrip/main.fab");
    let manifest = super::super::manifest::load_single_manifest(&input, &["go"])
        .ok()
        .expect("manifest");
    let contract = manifest.cases[0].target("go").expect("contract");
    let mut checker = Preflight::new(&path);
    let diagnostic = checker
        .judge("go", "package main", json!({}), contract)
        .expect("definitive rejection");
    let (status, class, _, _) = super::super::unified_targets::judge_diagnostics_against_contract(
        contract,
        &diagnostic,
        None,
        "build",
    );
    assert_eq!(status, "fail");
    assert!(class.is_none());
    assert!(
        checker
            .judge("go", "package main", json!({}), contract)
            .is_none()
    );
}
