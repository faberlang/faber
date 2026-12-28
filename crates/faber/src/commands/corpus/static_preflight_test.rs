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

#[cfg(feature = "mir-clif")]
#[test]
fn forked_jit_child_cannot_inherit_checker_pipes() {
    let _lock = RESIDENT_TEST_LOCK.lock().expect("resident test lock");
    let (_dir, path) = script("read line");
    let checker = Resident::spawn(&path).expect("spawn");
    let descriptors = checker.descriptors();
    let mut status_pipe = [0; 2];
    assert_eq!(unsafe { libc::pipe(status_pipe.as_mut_ptr()) }, 0);
    // The child only performs descriptor operations and _exit.
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0);
    if pid == 0 {
        super::super::fork_control::close_in_child();
        let closed = descriptors
            .iter()
            .all(|fd| unsafe { libc::fcntl(*fd, libc::F_GETFD) } == -1);
        let byte = [u8::from(closed)];
        let written = unsafe { libc::write(status_pipe[1], byte.as_ptr().cast(), 1) };
        unsafe { libc::_exit(if written == 1 { 0 } else { 1 }) };
    }
    let mut byte = [0_u8];
    assert_eq!(
        unsafe { libc::read(status_pipe[0], byte.as_mut_ptr().cast(), 1) },
        1
    );
    let mut status = 0;
    assert_eq!(unsafe { libc::waitpid(pid, &mut status, 0) }, pid);
    assert_eq!(byte, [1]);
    assert!(libc::WIFEXITED(status));
    assert_eq!(libc::WEXITSTATUS(status), 0);
    for fd in status_pipe {
        unsafe {
            libc::close(fd);
        }
    }
    for fd in descriptors {
        assert!(unsafe { libc::fcntl(fd, libc::F_GETFD) } >= 0);
    }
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
