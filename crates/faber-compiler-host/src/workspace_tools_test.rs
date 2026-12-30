use super::{MUTATION_LOCKS, MutationLock, WorkspaceToolConfig, register_workspace_tools};
use crate::CliDispatch;
use radix_mcp::{Server, ServerConfig, WorkspaceRoots};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

#[test]
fn workspace_tools_coordinate_mutations_across_dispatches() {
    use std::sync::Arc;
    use std::thread;
    use std::time::Instant;

    let dir = scratch_dir("coordination");
    fs::create_dir(dir.join("sub")).expect("create subdirectory");
    fs::write(dir.join("file.txt"), "alpha beta").expect("write fixture");
    #[cfg(unix)]
    std::os::unix::fs::symlink(dir.join("file.txt"), dir.join("alias.txt")).expect("create alias");
    let target = fs::canonicalize(dir.join("file.txt")).expect("canonical target");
    let entry = MutationLock::for_path(target.clone());
    let guard = entry.lock.lock().expect("hold mutation lock");
    let first_dir = dir.clone();
    let first = thread::spawn(move || {
        dispatch_for(&first_dir, false).call_tool(
            "edit_file",
            &json!({ "path": "sub/../file.txt", "old_text": "alpha", "new_text": "ALPHA" }),
        )
    });
    let wait_for = |count| {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Arc::strong_count(&entry.lock) < count {
            assert!(Instant::now() < deadline, "mutation did not reach lock");
            thread::yield_now();
        }
    };
    wait_for(2);
    let second_dir = dir.clone();
    let second = thread::spawn(move || {
        #[cfg(unix)]
        let path = "alias.txt";
        #[cfg(not(unix))]
        let path = "./file.txt";
        dispatch_for(&second_dir, false).call_tool(
            "edit_file",
            &json!({ "path": path, "old_text": "beta", "new_text": "BETA" }),
        )
    });
    wait_for(3);
    // An unrelated destination must complete while both edits are blocked.
    let independent = dispatch_for(&dir, false).call_tool(
        "write_file",
        &json!({ "path": "other.txt", "content": "independent" }),
    );
    assert!(independent.starts_with("wrote"), "{independent}");
    drop(guard);
    assert!(first.join().expect("first thread").starts_with("edited"));
    assert!(second.join().expect("second thread").starts_with("edited"));
    assert_eq!(
        fs::read_to_string(&target).expect("read result"),
        "ALPHA BETA"
    );
    drop(entry);
    assert!(
        !MUTATION_LOCKS
            .get()
            .expect("registry")
            .lock()
            .expect("registry lock")
            .contains_key(&target)
    );

    let host = dispatch_for(&dir, false);
    assert!(
        host.call_tool(
            "write_file",
            &json!({ "path": "missing/file", "content": "x" })
        )
        .starts_with("error:")
    );
    fs::create_dir(dir.join("missing")).expect("create parent");
    assert!(
        host.call_tool(
            "write_file",
            &json!({ "path": "missing/file", "content": "created" })
        )
        .starts_with("wrote")
    );
    assert!(
        dispatch_for(&dir, false)
            .call_tool(
                "edit_file",
                &json!({ "path": "missing/./file", "old_text": "created", "new_text": "edited" })
            )
            .starts_with("edited")
    );
    assert_eq!(
        fs::read_to_string(dir.join("missing/file")).expect("read created file"),
        "edited"
    );

    let created_target = fs::canonicalize(&dir)
        .expect("canonical root")
        .join("race.txt");
    let create_entry = MutationLock::for_path(created_target.clone());
    let create_guard = create_entry.lock.lock().expect("hold create lock");
    let create_dir = dir.clone();
    let create = thread::spawn(move || {
        dispatch_for(&create_dir, false).call_tool(
            "write_file",
            &json!({ "path": "race.txt", "content": "created" }),
        )
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    while Arc::strong_count(&create_entry.lock) < 2 {
        assert!(Instant::now() < deadline, "create did not reach lock");
        thread::yield_now();
    }
    let edit_dir = dir.clone();
    let edit = thread::spawn(move || {
        dispatch_for(&edit_dir, false).call_tool(
            "edit_file",
            &json!({ "path": "./race.txt", "old_text": "created", "new_text": "edited" }),
        )
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    while Arc::strong_count(&create_entry.lock) < 3 {
        assert!(Instant::now() < deadline, "edit did not reach lock");
        thread::yield_now();
    }
    drop(create_guard);
    assert!(create.join().expect("create thread").starts_with("wrote"));
    let edit_reply = edit.join().expect("edit thread");
    let actual = fs::read_to_string(&created_target).expect("read race result");
    if edit_reply.starts_with("edited") {
        assert_eq!(actual, "edited");
    } else {
        assert!(edit_reply.starts_with("error:"), "{edit_reply}");
        assert_eq!(actual, "created");
    }
    drop(create_entry);
    let _ = fs::remove_dir_all(&dir);
}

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

#[cfg(unix)]
#[test]
fn shell_cancel_waits_for_process_group_cleanup() {
    use std::time::Instant;
    let dir = tempfile::tempdir().unwrap();
    let control = crate::TaskControl::new();
    let worker_control = control.clone();
    let cwd = dir.path().to_owned();
    let worker = std::thread::spawn(move || {
        super::run_bounded_shell(
            "(sleep 0.5; printf late > marker) & printf ready > ready; wait",
            &cwd,
            Duration::from_secs(3),
            &[],
            Some(&worker_control),
            None,
        )
    });
    let until = Instant::now() + Duration::from_secs(2);
    while !dir.path().join("ready").exists() && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(dir.path().join("ready").exists(), "fixture did not start");
    let started = Instant::now();
    control.cancel();
    let result = worker.join().unwrap();
    assert!(result.unwrap_err().contains("process cancelled"));
    assert!(started.elapsed() < Duration::from_secs(1));
    std::thread::sleep(Duration::from_millis(650));
    assert!(!dir.path().join("marker").exists());
}

#[cfg(unix)]
#[test]
fn shell_deadline_covers_descendant_output_pipe() {
    use std::time::Instant;
    let dir = tempfile::tempdir().unwrap();
    let started = Instant::now();
    let result = super::run_bounded_shell(
        "printf before; printf warning >&2; sleep 2 & exit 0",
        dir.path(),
        Duration::from_millis(150),
        &[],
        None,
        None,
    );
    let error = result.unwrap_err();
    assert!(error.contains("timed out"), "{error}");
    assert!(error.contains("before"), "{error}");
    assert!(error.contains("warning"), "{error}");
    assert!(started.elapsed() < Duration::from_secs(1));
}

#[cfg(unix)]
#[test]
fn shell_collects_normal_and_bounded_output() {
    let dir = tempfile::tempdir().unwrap();
    let normal = super::run_bounded_shell(
        "printf done",
        dir.path(),
        Duration::from_secs(2),
        &[],
        None,
        None,
    )
    .unwrap();
    assert!(normal.contains("exit: 0\nstdout:\ndone"));
    let large = super::run_bounded_shell(
        "head -c 2200000 /dev/zero",
        dir.path(),
        Duration::from_secs(2),
        &[],
        None,
        None,
    )
    .unwrap();
    assert!(large.contains("[stream output truncated]"));
    assert!(large.len() < 2_100_000);
}

#[test]
fn shell_cancel_does_not_mask_unconfirmed_cleanup() {
    use crate::cli_tool::{ProcessSummary, ProcessTracking};
    let tracking = ProcessTracking::default();
    tracking.unconfirmed("fixture cleanup failed".into());
    let control = crate::TaskControl::new();
    control.cancel();
    let dir = tempfile::tempdir().unwrap();
    let result = super::run_bounded_shell(
        "printf unexpected > marker",
        dir.path(),
        Duration::from_secs(1),
        &[],
        Some(&control),
        Some(&tracking),
    );
    assert!(result.unwrap_err().contains("process cancelled"));
    assert!(!dir.path().join("marker").exists());
    assert!(
        matches!(tracking.summary(), ProcessSummary::UnconfirmedCleanup(reason) if reason == "fixture cleanup failed")
    );
}

#[cfg(unix)]
#[test]
fn shell_cancel_tracked_task_confirms_after_cleanup() {
    use std::time::Instant;
    let dir = tempfile::tempdir().unwrap();
    let host = dispatch_for(&dir.path().to_owned(), false);
    let request = json!({"calls": [{"id": "a", "name": "shell", "arguments": {
        "detached": true,
        "command": "(sleep 0.5; printf late > marker) & printf ready > ready; wait"
    }}]});
    let response: serde_json::Value =
        serde_json::from_str(&host.answer_tasks_submit(&request.to_string()).unwrap()).unwrap();
    let receipt: serde_json::Value =
        serde_json::from_str(response["results"][0]["output"].as_str().unwrap()).unwrap();
    let task_id = receipt["task_id"].as_str().unwrap();
    let until = Instant::now() + Duration::from_secs(2);
    while !dir.path().join("ready").exists() && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(dir.path().join("ready").exists());
    let started = Instant::now();
    assert_eq!(
        host.tasks().cancel_task(task_id).unwrap()["status"],
        "cancelling"
    );
    assert!(host.tasks().wait_for_idle(Duration::from_secs(1)));
    assert_eq!(
        host.tasks().status_json(Some(task_id)).unwrap()["status"],
        "cancelled"
    );
    assert!(started.elapsed() < Duration::from_secs(1));
    std::thread::sleep(Duration::from_millis(650));
    assert!(!dir.path().join("marker").exists());
}

#[cfg(unix)]
#[test]
fn shell_process_lifecycle_end_to_end() {
    shell_scrubs_configured_secret_env_and_enforces_timeout();
    shell_collects_normal_and_bounded_output();
    shell_deadline_covers_descendant_output_pipe();
    shell_cancel_does_not_mask_unconfirmed_cleanup();
    shell_cancel_waits_for_process_group_cleanup();
    shell_cancel_tracked_task_confirms_after_cleanup();
}
