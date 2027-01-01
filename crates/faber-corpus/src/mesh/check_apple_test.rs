use super::*;
use crate::mesh::protocol::{ArtifactContent, ArtifactFile, TargetJobRequest, Tier};
use crate::mesh::target_worker_pool::probe_checkers;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn job(id: &str, target: &str, path: &str, src: &str, timeout_ms: u64) -> TargetJobRequest {
    TargetJobRequest {
        job_id: id.to_owned(),
        case_id: format!("case-{id}"),
        target: target.to_owned(),
        tier: Tier::Check,
        entry: path.to_owned(),
        files: vec![ArtifactFile {
            path: path.to_owned(),
            content: ArtifactContent::Text(src.to_owned()),
        }],
        args: Vec::new(),
        stdin: None,
        timeout_ms,
    }
}

#[test]
fn swift_checker_typechecks_valid_and_rejects_invalid_source() {
    let checker = SwiftChecker::new(None);
    let caps = checker.capabilities();
    if caps.is_empty() {
        return;
    }
    assert_eq!(caps[0].target, "swift");
    assert_eq!(caps[0].tiers, vec![Tier::Check]);

    let ok = checker.check(&job(
        "swift-ok",
        "swift",
        "main.swift",
        "let x: Int = 40 + 2\nprint(x)\n",
        15_000,
    ));
    assert!(ok.ok, "unexpected swift failure: {}", ok.diagnostics);
    assert_eq!(ok.exit_code, Some(0));

    let bad = checker.check(&job(
        "swift-bad",
        "swift",
        "main.swift",
        "let x: Int = \"not an int\"\n",
        15_000,
    ));
    assert!(!bad.ok);
    assert_eq!(bad.phase, "check");
    assert!(!bad.diagnostics.is_empty());
    assert!(bad.exit_code.is_some_and(|c| c != 0));
}

#[test]
fn swift_checker_rejects_swift6_only_sendable_violation() {
    let checker = SwiftChecker::new(None);
    if checker.capabilities().is_empty() {
        return;
    }
    // Accepted under `-swift-version 5`, rejected only under `-swift-version 6`.
    let src = "\
final class Box { var x: Int = 0 }
let shared = Box()
func useSendable(_ f: @Sendable () -> Int) -> Int { f() }
let _ = useSendable { shared.x }
";
    let resp = checker.check(&job("swift-6-only", "swift", "main.swift", src, 15_000));
    assert!(
        !resp.ok,
        "expected Swift 6 mode to reject Sendable violation"
    );
    assert_eq!(resp.phase, "check");
    assert!(!resp.diagnostics.is_empty());
    assert!(resp.exit_code.is_some_and(|c| c != 0));
}

#[test]
fn swift_checker_builds_and_reuses_faber_runtime_module() {
    let sources_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../emitters-rs/swift/runtime/Sources/FaberRuntime");
    if !sources_dir.is_dir() {
        return;
    }
    let cache = tempfile::tempdir().unwrap();
    let checker = SwiftChecker::with_runtime_sources(&sources_dir, cache.path()).unwrap();
    if checker.capabilities().is_empty() {
        return;
    }
    assert!(cache.path().join("FaberRuntime.swiftmodule").is_file());

    let src = "import FaberRuntime\nlet cell = FaberRef<Int>(42)\nprint(cell.value)\n";
    let ok = checker.check(&job("swift-rt-ok", "swift", "main.swift", src, 15_000));
    assert!(ok.ok, "runtime import check failed: {}", ok.diagnostics);

    // Reusing the already-built cache dir succeeds without rebuilding.
    let reused = SwiftChecker::with_runtime_sources(&sources_dir, cache.path()).unwrap();
    let ok2 = reused.check(&job("swift-rt-reuse", "swift", "main.swift", src, 15_000));
    assert!(ok2.ok, "reused runtime check failed: {}", ok2.diagnostics);
}

#[test]
fn swift_checker_refuses_wrong_target_missing_files_and_traversal() {
    let checker = SwiftChecker::new(None);
    if checker.capabilities().is_empty() {
        return;
    }
    let wrong = checker.check(&job("w", "rust", "main.swift", "let x = 1\n", 5_000));
    assert!(!wrong.ok);
    assert!(wrong.diagnostics.contains("rust"));

    let empty = checker.check(&job("e", "swift", "notes.txt", "hello", 5_000));
    assert!(!empty.ok);
    assert!(empty.diagnostics.contains("no .swift"));

    let escape = checker.check(&job("t", "swift", "../escape.swift", "let x = 1\n", 5_000));
    assert!(!escape.ok);
    assert!(escape.diagnostics.contains("unsafe artifact path"));
}

#[test]
fn unavailable_checkers_omit_capabilities_and_fail_cleanly() {
    let swift = SwiftChecker::unavailable();
    assert!(swift.capabilities().is_empty());
    let s_resp = swift.check(&job("s", "swift", "main.swift", "let x = 1\n", 1_000));
    assert!(!s_resp.ok);
    assert_eq!(s_resp.phase, "probe");

    let metal = MetalChecker::unavailable();
    assert!(metal.capabilities().is_empty());
    let m_resp = metal.check(&job("m", "metal", "k.metal", "", 1_000));
    assert!(!m_resp.ok);
    assert_eq!(m_resp.phase, "probe");
}

#[test]
fn pooled_runner_enforces_timeout() {
    if !Path::new("/bin/sleep").exists() {
        return;
    }
    let started = Instant::now();
    let out = pool::run_pooled(vec!["/bin/sleep".to_owned(), "5".to_owned()], None, 80).unwrap();
    assert!(out.timed_out);
    assert!(started.elapsed() < Duration::from_secs(2));
}

#[cfg(unix)]
#[test]
fn run_check_cmd_caps_noisy_output_and_stays_encodable() {
    let req = job("noisy", "swift", "main.swift", "let x = 1\n", 10_000);
    let argv = vec![
        "/bin/sh".to_owned(),
        "-c".to_owned(),
        "s=$(printf '%0*d' 81920 0); printf '%s' \"$s\"; printf '%s' \"$s\" >&2; exit 1".to_owned(),
    ];
    let resp = pool::run_check_cmd(&req, "swift", argv);
    assert!(!resp.ok);
    assert_eq!(resp.phase, "check");
    assert_eq!(resp.exit_code, Some(1));
    assert_eq!(resp.stdout.len(), pool::MAX_DIAG_BYTES);
    assert_eq!(resp.stderr.len(), pool::MAX_DIAG_BYTES);
    assert!(resp.diagnostics.ends_with("...(truncated)"));
    let encoded = resp
        .encode_reply()
        .expect("capped response must remain wire-encodable");
    let decoded = TargetJobResponse::decode_reply(&encoded).expect("round-trip decode");
    assert_eq!(decoded.stdout.len(), pool::MAX_DIAG_BYTES);
    assert_eq!(decoded.stderr.len(), pool::MAX_DIAG_BYTES);
}

#[cfg(not(target_os = "macos"))]
#[test]
fn metal_checker_omits_capability_off_macos() {
    assert!(MetalChecker::new().capabilities().is_empty());
}

#[cfg(target_os = "macos")]
#[test]
fn metal_checker_validates_valid_and_invalid_msl() {
    let checker = MetalChecker::new();
    let caps = checker.capabilities();
    if caps.is_empty() {
        return;
    }
    assert_eq!(caps[0].target, "metal");
    assert_eq!(caps[0].tiers, vec![Tier::Check]);

    let valid_msl = r#"
#include <metal_stdlib>
using namespace metal;
kernel void add_one(device const float* inp [[buffer(0)]],
                    device float* out [[buffer(1)]],
                    uint gid [[thread_position_in_grid]]) {
    out[gid] = inp[gid] + 1.0f;
}
"#;
    let ok = checker.check(&job("metal-ok", "metal", "k.metal", valid_msl, 15_000));
    assert!(ok.ok, "unexpected metal failure: {}", ok.diagnostics);

    let invalid_msl = r#"
#include <metal_stdlib>
using namespace metal;
kernel void broken(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    out[gid] = unknown_identifier;
}
"#;
    let bad = checker.check(&job("metal-bad", "metal", "k.metal", invalid_msl, 15_000));
    assert!(!bad.ok);
    assert_eq!(bad.phase, "check");
    assert!(!bad.diagnostics.is_empty());

    let wrong = checker.check(&job("metal-wrong", "swift", "k.metal", valid_msl, 5_000));
    assert!(!wrong.ok);
    assert!(wrong.diagnostics.contains("swift"));

    let empty = checker.check(&job("metal-empty", "metal", "notes.txt", "hi", 5_000));
    assert!(!empty.ok);
    assert!(empty.diagnostics.contains("no .metal"));

    let escape = checker.check(&job("metal-esc", "metal", "../bad.metal", valid_msl, 5_000));
    assert!(!escape.ok);
    assert!(escape.diagnostics.contains("unsafe artifact path"));
}

#[cfg(target_os = "macos")]
#[test]
fn metal_xcrun_fallback_validates_valid_and_invalid_msl() {
    let checker = MetalChecker::new_xcrun_only();
    if checker.capabilities().is_empty() {
        return;
    }
    let valid_msl = "#include <metal_stdlib>\nusing namespace metal;\nkernel void id(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] = x[i]; }\n";
    let ok = checker.check(&job("xcrun-ok", "metal", "k.metal", valid_msl, 15_000));
    assert!(ok.ok, "unexpected xcrun metal failure: {}", ok.diagnostics);

    let bad = checker.check(&job(
        "xcrun-bad",
        "metal",
        "k.metal",
        "#include <metal_stdlib>\nkernel void bad() { nope(); }\n",
        15_000,
    ));
    assert!(!bad.ok);
    assert!(!bad.diagnostics.is_empty());
}

#[test]
fn probe_checkers_wires_apple_checkers_without_conflict() {
    let (caps, map) = probe_checkers(vec![
        Box::new(SwiftChecker::new(None)),
        Box::new(MetalChecker::new()),
    ])
    .unwrap();
    for cap in &caps {
        assert!(map.contains_key(&cap.target));
    }
}
