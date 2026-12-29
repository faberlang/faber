use super::{TestToolConfig, register_test_tool};
use crate::CliDispatch;
use radix_mcp::{Server, ServerConfig, WorkspaceRoots};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn scratch_dir(label: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "faber-test-tool-{label}-{}-{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

#[cfg(unix)]
fn write_fake_faber(dir: &Path, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let script = dir.join("fake-faber.sh");
    fs::write(&script, format!("#!/bin/sh\n{body}\n")).expect("write fake faber");
    let mut perms = fs::metadata(&script).expect("metadata").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&script, perms).expect("chmod");
    script
}

#[cfg(unix)]
#[test]
fn single_and_parallel_multi_file_runs_aggregate_structured_json() {
    let ws = scratch_dir("ws");
    let bin_dir = scratch_dir("bin");
    fs::write(
        ws.join("a.fab"),
        "+++ faber test\ntest \"a\" { assert true }\n",
    )
    .expect("a");
    fs::write(
        ws.join("b.fab"),
        "+++ faber test\ntest \"b\" { assert true }\n",
    )
    .expect("b");

    // Fake faber binary: validates flags, sleeps 50ms on each target, and prints JSON.
    let fake = write_fake_faber(
        &bin_dir,
        r#"
if [ "$1" != "test" ] || [ "$2" != "--json" ]; then
    echo "bad invocation: $*" >&2
    exit 64
fi
target=""
for arg in "$@"; do target="$arg"; done
sleep 0.05
base=$(basename "$target")
if [ "$base" = "b.fab" ]; then
    printf '{"passed":2,"failed":1,"blocked":0,"skipped":0,"success":false,"cases":[{"name":"b1","status":"failed"}]}\n'
    exit 1
fi
printf '{"passed":3,"failed":0,"blocked":0,"skipped":0,"success":true,"cases":[{"name":"a1","status":"passed"}]}\n'
"#,
    );

    let roots = WorkspaceRoots::new([&ws]).expect("roots");
    let host = CliDispatch::with_options(Server::new(ServerConfig::default()), false);
    register_test_tool(&host, TestToolConfig::new(fake, roots));

    // Single file run
    let single_raw = host.call_tool(
        "faber_test",
        &json!({ "path": "a.fab", "name_filter": "a1", "jobs_per_target": 2 }),
    );
    let single: Value = serde_json::from_str(&single_raw).expect("single json");
    assert_eq!(single["success"], true);
    assert_eq!(single["passed"], 3);
    assert_eq!(single["target"], "a.fab");

    // Multi-file parallel run preserves order and aggregates counts
    let multi_raw = host.call_tool("faber_test", &json!({ "paths": ["a.fab", "b.fab"] }));
    let multi: Value = serde_json::from_str(&multi_raw).expect("multi json");
    assert_eq!(multi["success"], false);
    assert_eq!(multi["passed"], 5);
    assert_eq!(multi["failed"], 1);
    let targets = multi["targets"].as_array().expect("targets array");
    assert_eq!(targets.len(), 2);
    assert_eq!(targets[0]["target"], "a.fab");
    assert_eq!(targets[0]["success"], true);
    assert_eq!(targets[1]["target"], "b.fab");
    assert_eq!(targets[1]["success"], false);

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&bin_dir);
}

#[cfg(unix)]
#[test]
fn faber_test_enforces_roots_read_only_secret_scrubbing_and_timeout() {
    let ws = scratch_dir("ws-sec");
    let outside = scratch_dir("outside");
    let bin_dir = scratch_dir("bin-sec");
    fs::write(ws.join("ok.fab"), "").expect("ok");
    fs::write(outside.join("escape.fab"), "").expect("outside");

    let fake = write_fake_faber(
        &bin_dir,
        r#"
if [ -n "$FABER_TEST_TOOL_SECRET" ]; then
    echo "leaked:$FABER_TEST_TOOL_SECRET" >&2
    exit 1
fi
for arg in "$@"; do
    if [ "$arg" = "slow" ]; then
        sleep 5
    fi
done
printf '{"passed":1,"failed":0,"blocked":0,"skipped":0,"success":true,"cases":[]}\n'
"#,
    );

    // 1. Read-only mode omits and refuses faber_test
    let ro_roots = WorkspaceRoots::new([&ws]).expect("roots");
    let ro_host = CliDispatch::with_options(Server::new(ServerConfig::default()), true);
    register_test_tool(&ro_host, TestToolConfig::new(fake.clone(), ro_roots));
    let listed = ro_host.tools_list();
    let names: Vec<&str> = listed["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert!(!names.contains(&"faber_test"));
    let refused = ro_host.call_tool("faber_test", &json!({ "path": "ok.fab" }));
    assert!(refused.contains("not available in read-only mode"));

    // 2. Writable host: rejects path escape, scrubs custom secret, enforces timeout
    let roots = WorkspaceRoots::new([&ws]).expect("roots");
    let mut cfg = TestToolConfig::new(fake, roots);
    cfg.timeout = Duration::from_millis(150);
    cfg.scrub_env_var("FABER_TEST_TOOL_SECRET");
    let host = CliDispatch::with_options(Server::new(ServerConfig::default()), false);
    register_test_tool(&host, cfg);

    let escaped = host.call_tool(
        "faber_test",
        &json!({ "path": outside.join("escape.fab").display().to_string() }),
    );
    assert!(
        escaped.contains("outside allowed workspace roots"),
        "reply: {escaped}"
    );

    let both = host.call_tool(
        "faber_test",
        &json!({ "path": "ok.fab", "paths": ["ok.fab"] }),
    );
    assert!(both.contains("not both"), "reply: {both}");

    // SAFETY: unique test-only environment variable name.
    unsafe { std::env::set_var("FABER_TEST_TOOL_SECRET", "top-secret") };
    let clean_raw = host.call_tool("faber_test", &json!({ "path": "ok.fab" }));
    // SAFETY: matching cleanup for test-only variable.
    unsafe { std::env::remove_var("FABER_TEST_TOOL_SECRET") };
    let clean: Value = serde_json::from_str(&clean_raw).expect("clean json");
    assert_eq!(clean["success"], true);

    let start = std::time::Instant::now();
    let timed_out_raw = host.call_tool(
        "faber_test",
        &json!({ "path": "ok.fab", "name_filter": "slow" }),
    );
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "timeout must include pipe drain"
    );
    let timed_out: Value = serde_json::from_str(&timed_out_raw).expect("timeout json");
    assert_eq!(timed_out["success"], false);
    assert!(
        timed_out["error"]
            .as_str()
            .is_some_and(|msg| msg.contains("timed out")),
        "reply: {timed_out}"
    );

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&outside);
    let _ = fs::remove_dir_all(&bin_dir);
}
