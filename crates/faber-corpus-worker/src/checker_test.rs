use super::*;
use crate::protocol::{ArtifactContent, ArtifactFile};

#[test]
fn resolve_safe_relative_rejects_traversal_and_absolute_paths() {
    let dir = tempfile::tempdir().unwrap();
    assert!(resolve_safe_relative(dir.path(), "src/main.rs").is_ok());
    assert!(resolve_safe_relative(dir.path(), "./main.c").is_ok());
    assert!(resolve_safe_relative(dir.path(), "").is_err());
    assert!(resolve_safe_relative(dir.path(), "../escape.c").is_err());
    assert!(resolve_safe_relative(dir.path(), "/etc/passwd").is_err());
    assert!(resolve_safe_relative(dir.path(), "sub/../../escape.c").is_err());
}

#[test]
fn build_checkers_rejects_unknown_target() {
    let err = build_checkers(&["nonexistent-lang".to_owned()]);
    assert!(err.is_err());
}

#[cfg(unix)]
#[test]
fn python_checker_accepts_valid_and_rejects_syntax_error_when_installed() {
    let checkers = build_checkers(&["python".to_owned()]).unwrap();
    let Some(checker) = checkers.into_iter().next() else {
        return;
    };
    let ok_req = TargetJobRequest {
        job_id: "py-ok".to_owned(),
        case_id: "case-ok".to_owned(),
        target: "python".to_owned(),
        tier: Tier::Check,
        entry: "main.py".to_owned(),
        files: vec![ArtifactFile {
            path: "main.py".to_owned(),
            content: ArtifactContent::Text(
                "def add(a: int, b: int) -> int:\n    return a + b\n".to_owned(),
            ),
        }],
        args: Vec::new(),
        stdin: None,
        timeout_ms: 5_000,
    };
    let ok_resp = checker.check(&ok_req);
    assert!(ok_resp.ok, "unexpected failure: {}", ok_resp.diagnostics);

    let bad_req = TargetJobRequest {
        job_id: "py-bad".to_owned(),
        files: vec![ArtifactFile {
            path: "main.py".to_owned(),
            content: ArtifactContent::Text("def broken(:\n".to_owned()),
        }],
        ..ok_req
    };
    let bad_resp = checker.check(&bad_req);
    assert!(!bad_resp.ok);
    assert_eq!(bad_resp.phase, "check");
}

#[cfg(unix)]
#[test]
fn c_checker_accepts_valid_and_rejects_error_when_installed() {
    let checkers = build_checkers(&["c".to_owned()]).unwrap();
    let Some(checker) = checkers.into_iter().next() else {
        return;
    };
    let ok_req = TargetJobRequest {
        job_id: "c-ok".to_owned(),
        case_id: "case-c-ok".to_owned(),
        target: "c".to_owned(),
        tier: Tier::Check,
        entry: "main.c".to_owned(),
        files: vec![ArtifactFile {
            path: "main.c".to_owned(),
            content: ArtifactContent::Text("int main(void) { return 0; }\n".to_owned()),
        }],
        args: Vec::new(),
        stdin: None,
        timeout_ms: 5_000,
    };
    let ok_resp = checker.check(&ok_req);
    assert!(ok_resp.ok, "unexpected failure: {}", ok_resp.diagnostics);

    let bad_req = TargetJobRequest {
        job_id: "c-bad".to_owned(),
        files: vec![ArtifactFile {
            path: "main.c".to_owned(),
            content: ArtifactContent::Text("int main(void) { return missing; }\n".to_owned()),
        }],
        ..ok_req
    };
    let bad_resp = checker.check(&bad_req);
    assert!(!bad_resp.ok);
}

#[cfg(unix)]
#[test]
fn rust_checker_uses_edition_2021_when_installed() {
    let checkers = build_checkers(&["rust".to_owned()]).unwrap();
    let Some(checker) = checkers.into_iter().next() else {
        return;
    };
    // Edition 2021 array `into_iter` yields `i32` directly (2015/2018 yield `&i32`),
    // and `TryFrom` is in the 2021 prelude.
    let ok_req = TargetJobRequest {
        job_id: "rs-2021-ok".to_owned(),
        case_id: "case-rs-2021-ok".to_owned(),
        target: "rust".to_owned(),
        tier: Tier::Check,
        entry: "main.rs".to_owned(),
        files: vec![ArtifactFile {
            path: "main.rs".to_owned(),
            content: ArtifactContent::Text(
                "fn main() {\n    let v: i32 = i32::try_from(7i16).unwrap();\n    for x in [v].into_iter() {\n        let _: i32 = x;\n    }\n}\n"
                    .to_owned(),
            ),
        }],
        args: Vec::new(),
        stdin: None,
        timeout_ms: 5_000,
    };
    let ok_resp = checker.check(&ok_req);
    assert!(ok_resp.ok, "unexpected failure: {}", ok_resp.diagnostics);
}

#[cfg(unix)]
#[test]
fn ts_checker_requires_tsc_and_checks_types_when_installed() {
    let checkers = build_checkers(&["ts".to_owned()]).unwrap();
    let Some(checker) = checkers.into_iter().next() else {
        return;
    };
    assert!(
        checker.capabilities()[0].toolchain_id.starts_with("tsc:"),
        "ts checker must use tsc, got {}",
        checker.capabilities()[0].toolchain_id
    );
    let ok_req = TargetJobRequest {
        job_id: "ts-ok".to_owned(),
        case_id: "case-ts-ok".to_owned(),
        target: "ts".to_owned(),
        tier: Tier::Check,
        entry: "main.ts".to_owned(),
        files: vec![ArtifactFile {
            path: "main.ts".to_owned(),
            content: ArtifactContent::Text(
                "export function add(a: number, b: number): number { return a + b; }\n".to_owned(),
            ),
        }],
        args: Vec::new(),
        stdin: None,
        timeout_ms: 5_000,
    };
    let ok_resp = checker.check(&ok_req);
    assert!(ok_resp.ok, "unexpected failure: {}", ok_resp.diagnostics);

    let bad_req = TargetJobRequest {
        job_id: "ts-bad".to_owned(),
        files: vec![ArtifactFile {
            path: "main.ts".to_owned(),
            content: ArtifactContent::Text("export const x: number = \"oops\";\n".to_owned()),
        }],
        ..ok_req
    };
    let bad_resp = checker.check(&bad_req);
    assert!(!bad_resp.ok);
}
