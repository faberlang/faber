use super::{WorkspaceToolConfig, register_workspace_tools};
use crate::CliDispatch;
use radix_mcp::{Server, ServerConfig, WorkspaceRoots};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn scratch_dir(label: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "faber-compiler-host-{label}-{}-{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn dispatch_for(dir: &PathBuf, read_only: bool) -> CliDispatch {
    let roots = WorkspaceRoots::new([dir]).expect("valid roots");
    let dispatch = CliDispatch::with_options(Server::new(ServerConfig::default()), read_only);
    register_workspace_tools(&dispatch, WorkspaceToolConfig::new(roots));
    dispatch
}

#[test]
fn read_list_grep_write_edit_work_within_roots() {
    let dir = scratch_dir("crud");
    let sub = dir.join("src");
    fs::create_dir_all(&sub).expect("create src");
    fs::write(sub.join("sample.fab"), "alpha\nbeta\ngamma\n").expect("write sample");

    let host = dispatch_for(&dir, false);
    assert_eq!(
        host.call_tool(
            "read_file",
            &json!({ "path": "src/sample.fab", "start_line": 2, "end_line": 2 })
        ),
        "beta\n"
    );
    assert_eq!(
        host.call_tool(
            "read_file",
            &json!({ "path": "src/sample.fab", "start_line": 99 })
        ),
        ""
    );
    assert_eq!(
        host.call_tool("list_dir", &json!({ "path": "src" })),
        "sample.fab\n"
    );
    let hit = host.call_tool("grep", &json!({ "pattern": "beta" }));
    assert!(hit.contains("src/sample.fab:2:beta"), "hit: {hit}");

    let wrote = host.call_tool(
        "write_file",
        &json!({ "path": "src/new.txt", "content": "one\ntwo\nthree\n" }),
    );
    assert!(wrote.contains("wrote 14 bytes"), "wrote: {wrote}");

    let edited = host.call_tool(
        "edit_file",
        &json!({ "path": "src/new.txt", "old_text": "two", "new_text": "TWO" }),
    );
    assert!(edited.contains("edited src/new.txt"), "edited: {edited}");
    assert_eq!(
        host.call_tool("read_file", &json!({ "path": "src/new.txt" })),
        "one\nTWO\nthree\n"
    );

    let miss = host.call_tool(
        "edit_file",
        &json!({ "path": "src/new.txt", "old_text": "missing", "new_text": "x" }),
    );
    assert!(miss.contains("old_text not found"), "miss: {miss}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn workspace_tools_reject_escapes_and_report_write_errors() {
    let dir = scratch_dir("escape");
    let outside = scratch_dir("outside");
    fs::write(outside.join("secret.txt"), "top-secret").expect("write outside");

    let host = dispatch_for(&dir, false);
    let rel_escape = host.call_tool("read_file", &json!({ "path": "../secret.txt" }));
    assert!(rel_escape.starts_with("error:"), "reply: {rel_escape}");

    let abs_escape = host.call_tool(
        "read_file",
        &json!({ "path": outside.join("secret.txt").display().to_string() }),
    );
    assert!(
        abs_escape.contains("outside allowed workspace roots"),
        "reply: {abs_escape}"
    );

    let write_escape = host.call_tool(
        "write_file",
        &json!({ "path": outside.join("pwn.txt").display().to_string(), "content": "x" }),
    );
    assert!(
        write_escape.contains("outside allowed workspace roots"),
        "reply: {write_escape}"
    );

    // Missing parent directory must return an error, never report success.
    let missing_dir = host.call_tool(
        "write_file",
        &json!({ "path": "no-such-dir/file.txt", "content": "x" }),
    );
    assert!(
        missing_dir.starts_with("error: write_file failed:"),
        "reply: {missing_dir}"
    );

    #[cfg(unix)]
    {
        let link = dir.join("escape-link.txt");
        std::os::unix::fs::symlink(outside.join("secret.txt"), &link).expect("create symlink");
        let via_link = host.call_tool(
            "write_file",
            &json!({ "path": "escape-link.txt", "content": "overwrite" }),
        );
        assert!(
            via_link.contains("outside allowed workspace roots"),
            "reply: {via_link}"
        );
        assert_eq!(
            fs::read_to_string(outside.join("secret.txt")).expect("read outside"),
            "top-secret"
        );
    }

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&outside);
}

#[test]
fn read_only_hides_and_blocks_writable_workspace_tools() {
    let dir = scratch_dir("readonly");
    let host = dispatch_for(&dir, true);

    let listed = host.tools_list();
    let names: Vec<&str> = listed["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    assert!(names.contains(&"read_file"));
    assert!(names.contains(&"list_dir"));
    assert!(names.contains(&"grep"));
    assert!(!names.contains(&"write_file"));
    assert!(!names.contains(&"edit_file"));
    assert!(!names.contains(&"shell"));

    for tool in ["write_file", "edit_file", "shell"] {
        let reply = host.call_tool(tool, &json!({}));
        assert!(
            reply.contains("not available in read-only mode"),
            "tool {tool}: {reply}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn shell_scrubs_configured_secret_env_and_enforces_timeout() {
    let dir = scratch_dir("shell");
    let roots = WorkspaceRoots::new([&dir]).expect("valid roots");
    let mut cfg = WorkspaceToolConfig::new(roots);
    cfg.shell_timeout = Duration::from_millis(150);
    cfg.scrub_env_var("FABER_TEST_AGENT_CUSTOM_SECRET");

    let host = CliDispatch::with_options(Server::new(ServerConfig::default()), false);
    register_workspace_tools(&host, cfg);

    // SAFETY: unique test-only environment variable name.
    unsafe { std::env::set_var("FABER_TEST_AGENT_CUSTOM_SECRET", "s3cr3t-value") };
    let scrubbed = host.call_tool(
        "shell",
        &json!({ "command": "printf 'val=%s' \"$FABER_TEST_AGENT_CUSTOM_SECRET\"" }),
    );
    // SAFETY: matching cleanup for test-only variable.
    unsafe { std::env::remove_var("FABER_TEST_AGENT_CUSTOM_SECRET") };
    assert!(scrubbed.contains("exit: 0"), "reply: {scrubbed}");
    assert!(scrubbed.contains("val=\n"), "secret leaked: {scrubbed}");

    let timed_out = host.call_tool("shell", &json!({ "command": "sleep 5" }));
    assert!(timed_out.contains("timed out"), "reply: {timed_out}");

    let _ = fs::remove_dir_all(&dir);
}
