use super::{Arg, Reply, install_argv, is_route, reset_argv, serve};

#[test]
fn route_list_matches_serve() {
    for route in super::ROUTES {
        assert!(is_route(route), "{route} not recognized");
        assert!(serve(route, &[]).is_some(), "{route} not served");
    }
    assert!(!is_route("processus:nope"));
    assert!(serve("processus:nope", &[]).is_none());
}

#[test]
fn argv_uses_the_installed_override() {
    install_argv(vec!["alpha".to_owned(), "beta".to_owned()]);
    let reply = serve("processus:argumenta", &[])
        .expect("route")
        .expect("argv");
    assert_eq!(
        reply,
        Reply::Strs(vec!["alpha".to_owned(), "beta".to_owned()])
    );
    reset_argv();
}

#[test]
fn pid_is_positive() {
    match serve("processus:identitas", &[])
        .expect("route")
        .expect("pid")
    {
        Reply::Int(pid) => assert!(pid > 0),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn cwd_is_non_empty() {
    match serve("processus:sedes", &[]).expect("route").expect("cwd") {
        Reply::Str(path) => assert_ne!(path, ""),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn capture_returns_status_stdout_and_stderr() {
    let reply = serve(
        "processus:captura",
        &[Arg::Strs(vec![
            "sh".to_owned(),
            "-c".to_owned(),
            "printf out; printf err >&2; exit 7".to_owned(),
        ])],
    )
    .expect("route")
    .expect("capture");
    let Reply::Map(fields) = reply else {
        panic!("expected map, got {reply:?}");
    };
    assert!(fields.contains(&("status".to_owned(), Reply::Int(7))));
    assert!(fields.contains(&("stdout".to_owned(), Reply::Str("out".to_owned()))));
    assert!(fields.contains(&("stderr".to_owned(), Reply::Str("err".to_owned()))));
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn capture_accepts_flattened_argv() {
    let reply = serve(
        "processus:captura",
        &[
            Arg::Str("sh".to_owned()),
            Arg::Str("-c".to_owned()),
            Arg::Str("printf '%s %s' a b".to_owned()),
        ],
    )
    .expect("route")
    .expect("capture");
    let Reply::Map(fields) = reply else {
        panic!("expected map, got {reply:?}");
    };
    assert!(fields.contains(&("status".to_owned(), Reply::Int(0))));
    assert!(fields.contains(&("stdout".to_owned(), Reply::Str("a b".to_owned()))));
}

#[test]
fn spawn_accepts_flattened_argv() {
    #[cfg(windows)]
    let argv = [
        Arg::Str("cmd".to_owned()),
        Arg::Str("/C".to_owned()),
        Arg::Str("exit 0".to_owned()),
    ];
    #[cfg(not(windows))]
    let argv = [
        Arg::Str("sh".to_owned()),
        Arg::Str("-c".to_owned()),
        Arg::Str("exit 0".to_owned()),
    ];
    let reply = serve("processus:genera", &argv)
        .expect("route")
        .expect("spawn");
    match reply {
        Reply::Int(pid) => assert!(pid > 0),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn exec_returns_stdout() {
    let reply = serve("processus:exsequi", &[Arg::Str("printf hello".to_owned())])
        .expect("route")
        .expect("exec");
    assert_eq!(reply, Reply::Str("hello".to_owned()));
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn capture_decodes_invalid_and_mixed_utf8_like_go_leaf() {
    const STDOUT_COMMAND: &str = r"printf '\377A\342\202B\303\251'";
    const STDERR_COMMAND: &str = r"printf '\376C\342\202D\303\251' >&2";
    let script = format!("{STDOUT_COMMAND}; {STDERR_COMMAND}");
    let reply = serve(
        "processus:captura",
        &[
            Arg::Str("sh".to_owned()),
            Arg::Str("-c".to_owned()),
            Arg::Str(script),
        ],
    )
    .expect("route")
    .expect("capture");
    let Reply::Map(fields) = reply else {
        panic!("expected map, got {reply:?}");
    };
    assert!(fields.contains(&("stdout".to_owned(), Reply::Str("�A�Bé".to_owned()))));
    assert!(fields.contains(&("stderr".to_owned(), Reply::Str("�C�Dé".to_owned()))));
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn both_exec_routes_decode_invalid_and_mixed_utf8_like_go_leaf() {
    const COMMAND: &str = r"printf '\377A\342\202B\303\251'";
    for route in ["processus:exsequi", "processus:exsequetur"] {
        let reply = serve(route, &[Arg::Str(COMMAND.to_owned())])
            .expect("route")
            .expect("exec");
        assert_eq!(reply, Reply::Str("�A�Bé".to_owned()));
    }
}

#[test]
fn read_env_unset_is_an_absent_record() {
    let reply = serve(
        "processus:lege",
        &[Arg::Str("FABER_LEAF_NO_SUCH_ENV".to_owned())],
    )
    .expect("route")
    .expect("read_env");
    assert_eq!(
        reply,
        Reply::Map(vec![
            ("present".to_owned(), Reply::Bool(false)),
            ("value".to_owned(), Reply::Str(String::new())),
        ])
    );
}

#[test]
fn read_env_set_is_a_present_record() {
    let name = "FABER_LEAF_TEST_ENV_SET";
    // SAFETY: distinct name per test; parallel tests never touch this var.
    unsafe { std::env::set_var(name, "leaf-value") };
    let reply = serve("processus:lege", &[Arg::Str(name.to_owned())])
        .expect("route")
        .expect("read_env");
    unsafe { std::env::remove_var(name) };
    assert_eq!(
        reply,
        Reply::Map(vec![
            ("present".to_owned(), Reply::Bool(true)),
            ("value".to_owned(), Reply::Str("leaf-value".to_owned())),
        ])
    );
}

#[test]
fn read_env_empty_is_a_present_empty_record() {
    let name = "FABER_LEAF_TEST_ENV_EMPTY";
    // SAFETY: distinct name per test; parallel tests never touch this var.
    unsafe { std::env::set_var(name, "") };
    let reply = serve("processus:lege", &[Arg::Str(name.to_owned())])
        .expect("route")
        .expect("read_env");
    unsafe { std::env::remove_var(name) };
    assert_eq!(
        reply,
        Reply::Map(vec![
            ("present".to_owned(), Reply::Bool(true)),
            ("value".to_owned(), Reply::Str(String::new())),
        ])
    );
}

#[test]
fn spawn_returns_a_positive_pid() {
    #[cfg(windows)]
    let argv = vec!["cmd".to_owned(), "/C".to_owned(), "exit 0".to_owned()];
    #[cfg(not(windows))]
    let argv = vec!["true".to_owned()];
    let reply = serve("processus:genera", &[Arg::Strs(argv)])
        .expect("route")
        .expect("spawn");
    match reply {
        Reply::Int(pid) => assert!(pid > 0),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn empty_detach_argv_is_invalid() {
    let error = serve("processus:dimitte", &[Arg::Strs(Vec::new())])
        .expect("route")
        .expect_err("empty");
    assert_eq!(error.kind(), crate::LeafErrorKind::InvalidArgument);
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn exspecta_returns_exit_code() {
    let Reply::Int(pid) = serve(
        "processus:genera",
        &[Arg::Strs(vec![
            "sh".to_owned(),
            "-c".to_owned(),
            "exit 3".to_owned(),
        ])],
    )
    .expect("route")
    .expect("spawn") else {
        panic!("expected pid");
    };
    match serve("processus:exspecta", &[Arg::Int(pid)])
        .expect("route")
        .expect("wait")
    {
        Reply::Int(code) => assert_eq!(code, 3),
        other => panic!("unexpected {other:?}"),
    }
    // Reaped: the pid is no longer known.
    assert!(
        serve("processus:exspecta", &[Arg::Int(pid)])
            .expect("route")
            .is_err()
    );
}

#[test]
fn neca_kills_and_exspecta_returns_promptly() {
    #[cfg(windows)]
    let argv = vec![
        "ping".to_owned(),
        "-n".to_owned(),
        "30".to_owned(),
        "127.0.0.1".to_owned(),
    ];
    #[cfg(not(windows))]
    let argv = vec!["sleep".to_owned(), "30".to_owned()];
    let Reply::Int(pid) = serve("processus:genera", &[Arg::Strs(argv)])
        .expect("route")
        .expect("spawn")
    else {
        panic!("expected pid");
    };
    assert_eq!(
        serve("processus:neca", &[Arg::Int(pid)])
            .expect("route")
            .expect("kill"),
        Reply::Unit
    );
    let started = std::time::Instant::now();
    match serve("processus:exspecta", &[Arg::Int(pid)])
        .expect("route")
        .expect("wait")
    {
        #[cfg(windows)]
        Reply::Int(code) => assert_ne!(code, 0, "terminated child must report non-zero status"),
        #[cfg(not(windows))]
        Reply::Int(code) => assert_eq!(code, -1, "signal-killed child has no exit code"),
        other => panic!("unexpected {other:?}"),
    }
    assert!(started.elapsed() < std::time::Duration::from_secs(5));
}

/// The five-slot capture options list: stdin text, cwd, env overrides, deadline, raw flag.
fn capture_options(
    stdin: &str,
    cwd: &str,
    env: Vec<(String, String)>,
    timeout_ms: i64,
    raw: bool,
) -> Arg {
    Arg::List(vec![
        Arg::Str(stdin.to_owned()),
        Arg::Str(cwd.to_owned()),
        Arg::Map(env.into_iter().map(|(k, v)| (k, Arg::Str(v))).collect()),
        Arg::Int(timeout_ms),
        Arg::Bool(raw),
    ])
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn capture_options_pipe_stdin_to_the_child() {
    let reply = serve(
        "processus:captura",
        &[
            Arg::Strs(vec!["sh".to_owned(), "-c".to_owned(), "cat".to_owned()]),
            capture_options("piped input", "", vec![], -1, false),
        ],
    )
    .expect("route")
    .expect("capture");
    let Reply::Map(fields) = reply else {
        panic!("expected map, got {reply:?}");
    };
    assert!(fields.contains(&("status".to_owned(), Reply::Int(0))));
    assert!(fields.contains(&("stdout".to_owned(), Reply::Str("piped input".to_owned()))));
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn capture_options_accept_a_nested_list_argv() {
    // The runtime hosts deliver an optioned opener as one `Arg::List` argv
    // followed by one `Arg::List` options: the argv list crosses boxed inside
    // a value, so the all-text `Strs` fast path no longer sees it.
    let reply = serve(
        "processus:captura",
        &[
            Arg::List(vec![
                Arg::Str("sh".to_owned()),
                Arg::Str("-c".to_owned()),
                Arg::Str("printf %s nested-argv".to_owned()),
            ]),
            capture_options("", "", vec![], -1, false),
        ],
    )
    .expect("route")
    .expect("capture");
    let Reply::Map(fields) = reply else {
        panic!("expected map, got {reply:?}");
    };
    assert!(fields.contains(&("status".to_owned(), Reply::Int(0))));
    assert!(fields.contains(&("stdout".to_owned(), Reply::Str("nested-argv".to_owned()))));
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn capture_options_deadline_kills_a_slow_child() {
    let started = std::time::Instant::now();
    let reply = serve(
        "processus:captura",
        &[
            Arg::Strs(vec![
                "sh".to_owned(),
                "-c".to_owned(),
                "exec sleep 30".to_owned(),
            ]),
            capture_options("", "", vec![], 100, false),
        ],
    )
    .expect("route")
    .expect("capture");
    let elapsed = started.elapsed();
    let Reply::Map(fields) = reply else {
        panic!("expected map, got {reply:?}");
    };
    assert!(
        elapsed < std::time::Duration::from_secs(10),
        "deadline did not kill the child: {elapsed:?}"
    );
    // A signal-killed child has no numeric exit code.
    assert!(fields.contains(&("status".to_owned(), Reply::Int(-1))));
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn capture_options_deadline_returns_while_a_grandchild_holds_the_pipe() {
    // `sleep 2 & wait` forks the sleep as a grandchild that inherits the stdout/stderr write
    // ends and keeps the shell waiting, so the deadline kill reaps only the shell. The call
    // must still return near the deadline (not when the orphaned sleep exits) and keep the
    // output the child wrote before the kill. The orphaned sleep exits on its own shortly
    // after; it is bounded, so the suite never leaves a long-lived process behind.
    let started = std::time::Instant::now();
    let reply = serve(
        "processus:captura",
        &[
            Arg::Strs(vec![
                "sh".to_owned(),
                "-c".to_owned(),
                "printf out; sleep 2 & wait".to_owned(),
            ]),
            capture_options("", "", vec![], 100, false),
        ],
    )
    .expect("route")
    .expect("capture");
    let elapsed = started.elapsed();
    let Reply::Map(fields) = reply else {
        panic!("expected map, got {reply:?}");
    };
    assert!(
        elapsed < std::time::Duration::from_millis(1500),
        "deadline return waited for the pipe-holding grandchild: {elapsed:?}"
    );
    // A signal-killed child has no numeric exit code.
    assert!(fields.contains(&("status".to_owned(), Reply::Int(-1))));
    assert!(fields.contains(&("stdout".to_owned(), Reply::Str("out".to_owned()))));
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn capture_options_deadline_after_normal_exit() {
    // When the direct child exits normally while a descendant still holds stdout/stderr open,
    // the capture deadline (plus bounded drain grace) must stay active instead of waiting for
    // the orphaned descendant to exit.
    let started = std::time::Instant::now();
    let reply = serve(
        "processus:captura",
        &[
            Arg::Strs(vec![
                "sh".to_owned(),
                "-c".to_owned(),
                "printf out; sleep 2 & exit 7".to_owned(),
            ]),
            capture_options("", "", vec![], 100, false),
        ],
    )
    .expect("route")
    .expect("capture");
    let elapsed = started.elapsed();
    let Reply::Map(fields) = reply else {
        panic!("expected map, got {reply:?}");
    };
    assert!(
        elapsed < std::time::Duration::from_millis(1500),
        "early-exit capture waited for the pipe-holding descendant: {elapsed:?}"
    );
    assert!(fields.contains(&("status".to_owned(), Reply::Int(7))));
    assert!(fields.contains(&("stdout".to_owned(), Reply::Str("out".to_owned()))));

    // A short delayed write within the capture budget after the direct child exits is still
    // drained and retained (300 ms exceeds DEADLINE_DRAIN, proving the capture deadline itself
    // remains active while staying comfortably inside the 600 ms timeout budget).
    let delayed_started = std::time::Instant::now();
    let delayed_reply = serve(
        "processus:captura",
        &[
            Arg::Strs(vec![
                "sh".to_owned(),
                "-c".to_owned(),
                "printf out; (sleep 0.3; printf late) & exit 0".to_owned(),
            ]),
            capture_options("", "", vec![], 600, false),
        ],
    )
    .expect("route")
    .expect("capture");
    let delayed_elapsed = delayed_started.elapsed();
    let Reply::Map(delayed_fields) = delayed_reply else {
        panic!("expected map, got {delayed_reply:?}");
    };
    assert!(
        delayed_elapsed < std::time::Duration::from_millis(1500),
        "delayed-write capture exceeded bound: {delayed_elapsed:?}"
    );
    assert!(delayed_fields.contains(&("status".to_owned(), Reply::Int(0))));
    assert!(delayed_fields.contains(&("stdout".to_owned(), Reply::Str("outlate".to_owned()))));
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn capture_options_huge_deadline_waits_without_panicking() {
    // A timeout_ms past the representable Instant range acts as no deadline: the
    // host must wait for the child instead of panicking on the date arithmetic.
    let reply = serve(
        "processus:captura",
        &[
            Arg::Strs(vec!["true".to_owned()]),
            capture_options("", "", vec![], i64::MAX, false),
        ],
    )
    .expect("route")
    .expect("capture");
    let Reply::Map(fields) = reply else {
        panic!("expected map, got {reply:?}");
    };
    assert!(fields.contains(&("status".to_owned(), Reply::Int(0))));
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn capture_options_raw_returns_bytes_not_text() {
    let reply = serve(
        "processus:captura",
        &[
            Arg::Strs(vec![
                "sh".to_owned(),
                "-c".to_owned(),
                r"printf '\377'".to_owned(),
            ]),
            capture_options("", "", vec![], -1, true),
        ],
    )
    .expect("route")
    .expect("capture");
    let Reply::Map(fields) = reply else {
        panic!("expected map, got {reply:?}");
    };
    assert!(fields.contains(&("stdout".to_owned(), Reply::Bytes(vec![0xFF]))));
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn capture_options_apply_cwd_and_env() {
    let reply = serve(
        "processus:captura",
        &[
            Arg::Strs(vec![
                "sh".to_owned(),
                "-c".to_owned(),
                "pwd; printf '%s' \"$FABER_LEAF_TEST_VAR\"".to_owned(),
            ]),
            capture_options(
                "",
                "/tmp",
                vec![("FABER_LEAF_TEST_VAR".to_owned(), "leaf-value".to_owned())],
                -1,
                false,
            ),
        ],
    )
    .expect("route")
    .expect("capture");
    let Reply::Map(fields) = reply else {
        panic!("expected map, got {reply:?}");
    };
    let stdout = fields
        .iter()
        .find(|(key, _)| key == "stdout")
        .map(|(_, value)| value.clone())
        .expect("stdout");
    let Reply::Str(text) = stdout else {
        panic!("expected text stdout, got {stdout:?}");
    };
    // pwd prints the working directory; the env value must appear too.
    assert!(text.contains("tmp"), "cwd not applied: {text:?}");
    assert!(text.contains("leaf-value"), "env not applied: {text:?}");
}

#[test]
fn capture_options_wrong_shape_is_rejected() {
    let error = serve(
        "processus:captura",
        &[
            Arg::Strs(vec!["true".to_owned()]),
            Arg::List(vec![Arg::Str("only one slot".to_owned())]),
        ],
    )
    .expect("route")
    .expect_err("wrong option shape");
    assert_eq!(error.kind(), crate::LeafErrorKind::InvalidArgument);
}

#[test]
fn capture_deadlines_handle_disabled_finite_and_overflow() {
    let now = std::time::Instant::now();
    assert_eq!(super::capture_deadlines(now, -1), (None, None));
    assert_eq!(
        super::capture_deadlines(now, 100),
        (
            Some(now + std::time::Duration::from_millis(100)),
            Some(now + std::time::Duration::from_millis(100) + super::DEADLINE_DRAIN),
        )
    );
    // An extreme timeout_ms must never panic regardless of the platform Instant representation.
    let huge = super::capture_deadlines(now, i64::MAX);
    match now.checked_add(std::time::Duration::from_millis(i64::MAX as u64)) {
        Some(expected_child) => assert_eq!(
            huge,
            (
                Some(expected_child),
                expected_child
                    .checked_add(super::DEADLINE_DRAIN)
                    .or(Some(expected_child)),
            )
        ),
        None => assert_eq!(huge, (None, None)),
    }
}

#[test]
fn wait_for_readers_shares_one_deadline_and_waits_for_eof_when_unbounded() {
    // Two stalled senders share a single absolute deadline instead of waiting once per reader.
    let (_hold_out, rx_out) = std::sync::mpsc::channel();
    let (_hold_err, rx_err) = std::sync::mpsc::channel();
    let started = std::time::Instant::now();
    let limit = started + std::time::Duration::from_millis(40);
    super::wait_for_readers(&[rx_out, rx_err], Some(limit), "test", "test").expect("deadline");
    let elapsed = started.elapsed();
    assert!(
        elapsed >= std::time::Duration::from_millis(20),
        "reader wait returned before its deadline: {elapsed:?}"
    );
    assert!(
        elapsed < std::time::Duration::from_millis(500),
        "reader wait exceeded the shared deadline: {elapsed:?}"
    );

    // Without a deadline, wait_for_readers blocks until EOF is signalled.
    let (done, rx) = std::sync::mpsc::channel();
    let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let worker_flag = std::sync::Arc::clone(&flag);
    let handle = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(20));
        worker_flag.store(true, std::sync::atomic::Ordering::Release);
        let _ = done.send(Ok(()));
    });
    super::wait_for_readers(&[rx], None, "test", "test").expect("EOF");
    assert!(flag.load(std::sync::atomic::Ordering::Acquire));
    handle.join().expect("worker joined");
}

#[test]
fn capture_options_deadline_below_minus_one_is_rejected() {
    let error = serve(
        "processus:captura",
        &[
            Arg::Strs(vec!["true".to_owned()]),
            capture_options("", "", vec![], -2, false),
        ],
    )
    .expect("route")
    .expect_err("negative deadline");
    assert_eq!(error.kind(), crate::LeafErrorKind::InvalidArgument);
}

#[test]
fn spawn_options_wrong_shape_is_rejected() {
    let error = serve(
        "processus:genera",
        &[
            Arg::Strs(vec!["true".to_owned()]),
            Arg::List(vec![Arg::Str("only one slot".to_owned())]),
        ],
    )
    .expect("route")
    .expect_err("wrong option shape");
    assert_eq!(error.kind(), crate::LeafErrorKind::InvalidArgument);
}

/// Directory created with `create_dir` (not `create_dir_all`) so a colliding name fails
/// instead of reusing or deleting another run's tree. Dropped at the end of the test.
struct OwnedProbeDir(std::path::PathBuf);

impl OwnedProbeDir {
    fn create() -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "faber-leaf-spawn-{}-{}-{}",
            std::process::id(),
            n,
            nanos
        ));
        std::fs::create_dir(&dir).expect("exclusive probe dir");
        Self(dir)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for OwnedProbeDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn spawn_options_apply_env_and_cwd() {
    // The child exits 0 only when its working directory is the spawn cwd and the injected env
    // var reached it, so the wait status proves the options were applied end to end instead of
    // merely recording a live pid.
    let probe = OwnedProbeDir::create();
    // The child's getcwd reports the physical path, so compare against the resolved form.
    // The path is a positional argument so a temp root containing an apostrophe stays literal.
    let cwd = std::fs::canonicalize(probe.path()).expect("resolve probe cwd");
    let script = "[ \"$(pwd)\" = \"$1\" ] && [ \"$FABER_LEAF_TEST_VAR\" = 'leaf-value' ]";
    let Reply::Int(pid) = serve(
        "processus:genera",
        &[
            Arg::Strs(vec![
                "sh".to_owned(),
                "-c".to_owned(),
                script.to_owned(),
                "sh".to_owned(),
                cwd.display().to_string(),
            ]),
            Arg::List(vec![
                Arg::Str(cwd.display().to_string()),
                Arg::Map(vec![(
                    "FABER_LEAF_TEST_VAR".to_owned(),
                    Arg::Str("leaf-value".to_owned()),
                )]),
                Arg::Bool(false),
            ]),
        ],
    )
    .expect("route")
    .expect("spawn") else {
        panic!("expected pid");
    };
    // Reap the child so the test leaves no zombie, and read the status it reported.
    let Reply::Int(status) = serve("processus:exspecta", &[Arg::Int(pid)])
        .expect("route")
        .expect("wait")
    else {
        panic!("expected exit status");
    };
    assert_eq!(
        status, 0,
        "cwd and env must reach the child (exit status {status})"
    );
}

#[cfg(unix)]
#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn spawn_options_new_process_group_makes_the_child_a_group_leader() {
    // The child reports its own process-group id to a file; with new_process_group it must equal
    // the child's pid, proving it leads a new group rather than joining the caller's.
    let probe = OwnedProbeDir::create();
    let out = probe.path().join("pgid.txt");
    let script = "ps -o pgid= -p $$ | tr -d ' ' > \"$1\"";
    let Reply::Int(pid) = serve(
        "processus:genera",
        &[
            Arg::Strs(vec![
                "sh".to_owned(),
                "-c".to_owned(),
                script.to_owned(),
                "sh".to_owned(),
                out.display().to_string(),
            ]),
            Arg::List(vec![
                Arg::Str(String::new()),
                Arg::Map(vec![]),
                Arg::Bool(true),
            ]),
        ],
    )
    .expect("route")
    .expect("spawn") else {
        panic!("expected pid");
    };
    let _ = serve("processus:exspecta", &[Arg::Int(pid)]);
    let pgid = std::fs::read_to_string(&out).expect("child wrote its pgid");
    let pgid: i64 = pgid.trim().parse().expect("pgid is a number");
    assert_eq!(pgid, pid, "child should lead a new process group");
}

/// A reader blocked in `read` must not keep the accumulation buffer alive. After the owner drops
/// its Arc, a later chunk from the still-open pipe cannot revive or extend that buffer.
#[test]
fn capture_reader_releases_abandoned_sink() {
    use std::io::Read;
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::{Duration, Instant};

    struct ChanRead {
        rx: mpsc::Receiver<Vec<u8>>,
        pending: Vec<u8>,
    }

    impl Read for ChanRead {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.pending.is_empty() {
                match self.rx.recv() {
                    Ok(bytes) if bytes.is_empty() => return Ok(0),
                    Ok(bytes) => self.pending = bytes,
                    Err(_) => return Ok(0),
                }
            }
            let n = buf.len().min(self.pending.len());
            buf[..n].copy_from_slice(&self.pending[..n]);
            self.pending.drain(..n);
            Ok(n)
        }
    }

    let (tx, rx) = mpsc::channel();
    let sink = Arc::new(Mutex::new(Vec::new()));
    let probe = Arc::downgrade(&sink);
    let finished = super::spawn_reader(
        ChanRead {
            rx,
            pending: Vec::new(),
        },
        Arc::clone(&sink),
    );

    tx.send(b"pre".to_vec()).expect("prime the reader");
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let held = sink.lock().expect("sink").clone();
        let owners = Arc::strong_count(&sink);
        if held == b"pre" && owners == 1 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "reader kept the sink or missed the pre-cutoff bytes: {held:?} owners={owners}"
        );
        std::thread::sleep(Duration::from_millis(5));
    }

    let snapshot = sink.lock().expect("sink").clone();
    drop(sink);
    assert!(
        probe.upgrade().is_none(),
        "a reader parked on the pipe still owns the buffer"
    );

    tx.send(b"late".to_vec()).expect("late chunk");
    std::thread::sleep(Duration::from_millis(50));
    assert!(
        probe.upgrade().is_none(),
        "a chunk after abandonment grew the returned buffer"
    );
    assert_eq!(snapshot, b"pre");

    drop(tx);
    let _ = finished.recv_timeout(Duration::from_secs(2));
}

struct ScriptedCaptureReader {
    steps: std::collections::VecDeque<std::io::Result<&'static [u8]>>,
}

impl std::io::Read for ScriptedCaptureReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self.steps.pop_front().expect("unexpected read") {
            Ok(bytes) => {
                buf[..bytes.len()].copy_from_slice(bytes);
                Ok(bytes.len())
            }
            Err(err) => Err(err),
        }
    }
}

#[test]
fn capture_reader_retries_interrupted() {
    use std::io::{Error, ErrorKind};
    use std::sync::{Arc, Mutex};
    let sink = Arc::new(Mutex::new(Vec::new()));
    let reader = ScriptedCaptureReader {
        steps: [
            Ok(&b"A"[..]),
            Err(Error::from(ErrorKind::Interrupted)),
            Ok(&b"B"[..]),
            Ok(&b""[..]),
        ]
        .into(),
    };
    let finished = super::spawn_reader(reader, Arc::clone(&sink));
    super::wait_for_readers(&[finished], None, "test", "program").expect("capture");
    assert_eq!(*sink.lock().unwrap(), b"AB");
}

#[test]
fn capture_reader_propagates_error_before_deadline() {
    use std::io::{Error, ErrorKind};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};
    let sink = Arc::new(Mutex::new(Vec::new()));
    let reader = ScriptedCaptureReader {
        steps: [Ok(&b"A"[..]), Err(Error::other("injected failure"))].into(),
    };
    let finished = super::spawn_reader(reader, Arc::clone(&sink));
    let error = super::wait_for_readers(
        &[finished],
        Some(Instant::now() + Duration::from_secs(2)),
        "test",
        "program",
    )
    .unwrap_err();
    assert_eq!(error.kind(), crate::LeafErrorKind::Io);
    assert_eq!(*sink.lock().unwrap(), b"A");

    // Once the drain deadline has expired, a completed error still yields truncation.
    let (tx, rx) = std::sync::mpsc::channel();
    tx.send(Err(Error::from(ErrorKind::Other))).unwrap();
    super::wait_for_readers(
        &[rx],
        Some(Instant::now() - Duration::from_millis(1)),
        "test",
        "program",
    )
    .expect("expired capture truncates");
}

#[test]
fn script_path_install_reset_and_arity() {
    let _guard = crate::TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    super::reset_script_path();
    assert_eq!(
        serve("processus:scriptum", &[])
            .expect("route")
            .expect("uninstalled"),
        Reply::Nil
    );
    super::install_script_path(Some("/tmp/demo/main.fab".to_owned()));
    assert_eq!(
        serve("processus:scriptum", &[])
            .expect("route")
            .expect("installed"),
        Reply::Str("/tmp/demo/main.fab".to_owned())
    );
    // Worker thread without a thread-local override falls back to the process-wide slot.
    let worker_reply = std::thread::spawn(|| {
        serve("processus:scriptum", &[])
            .expect("route")
            .expect("worker")
    })
    .join()
    .expect("worker thread");
    assert_eq!(worker_reply, Reply::Str("/tmp/demo/main.fab".to_owned()));

    // Explicit None overrides previous installation and stays isolated from concurrent threads.
    super::install_script_path(None);
    assert_eq!(
        serve("processus:scriptum", &[])
            .expect("route")
            .expect("explicit none"),
        Reply::Nil
    );
    std::thread::spawn(|| {
        super::install_script_path(Some("/tmp/a.fab".to_owned()));
    })
    .join()
    .expect("concurrent install thread");
    assert_eq!(
        serve("processus:scriptum", &[])
            .expect("route")
            .expect("explicit none remains isolated from concurrent thread"),
        Reply::Nil
    );

    // reset_execution_state clears script_path too.
    super::install_script_path(Some("/tmp/other.fab".to_owned()));
    crate::reset_execution_state();
    assert_eq!(
        serve("processus:scriptum", &[])
            .expect("route")
            .expect("after reset"),
        Reply::Nil
    );

    let err = serve("processus:scriptum", &[Arg::Str("extra".to_owned())])
        .expect("route")
        .expect_err("extra argument rejected");
    assert_eq!(err.kind(), crate::LeafErrorKind::InvalidArgument);
}

#[test]
fn capture_and_spawn_options_validate_env_remove_slots() {
    // Both Arg::Strs and Arg::List(Arg::Str) are accepted; non-strings are rejected.
    let opts_strs = super::parse_capture_options(
        "processus:captura",
        &[
            Arg::Str(String::new()),
            Arg::Str(String::new()),
            Arg::Map(vec![]),
            Arg::Int(-1),
            Arg::Bool(false),
            Arg::Strs(vec!["FOO".to_owned(), "BAR".to_owned()]),
        ],
    )
    .expect("capture 6-slot Strs");
    assert_eq!(opts_strs.env_remove, vec!["FOO", "BAR"]);

    let opts_list = super::parse_capture_options(
        "processus:captura",
        &[
            Arg::Str(String::new()),
            Arg::Str(String::new()),
            Arg::Map(vec![]),
            Arg::Int(-1),
            Arg::Bool(false),
            Arg::List(vec![Arg::Str("BAZ".to_owned())]),
        ],
    )
    .expect("capture 6-slot List");
    assert_eq!(opts_list.env_remove, vec!["BAZ"]);

    let spawn_legacy = super::parse_spawn_options(
        "processus:genera",
        &[Arg::Str(String::new()), Arg::Map(vec![]), Arg::Bool(false)],
    )
    .expect("spawn 3-slot legacy");
    assert!(spawn_legacy.env_remove.is_empty());

    let spawn_4 = super::parse_spawn_options(
        "processus:genera",
        &[
            Arg::Str(String::new()),
            Arg::Map(vec![]),
            Arg::Bool(false),
            Arg::Strs(vec!["DROP_ME".to_owned()]),
        ],
    )
    .expect("spawn 4-slot Strs");
    assert_eq!(spawn_4.env_remove, vec!["DROP_ME"]);

    let bad_capture = super::parse_capture_options(
        "processus:captura",
        &[
            Arg::Str(String::new()),
            Arg::Str(String::new()),
            Arg::Map(vec![]),
            Arg::Int(-1),
            Arg::Bool(false),
            Arg::List(vec![Arg::Int(1)]),
        ],
    )
    .err()
    .expect("non-string in env_remove must fail");
    assert_eq!(bad_capture.kind(), crate::LeafErrorKind::InvalidArgument);

    let bad_spawn = super::parse_spawn_options(
        "processus:genera",
        &[
            Arg::Str(String::new()),
            Arg::Map(vec![]),
            Arg::Bool(false),
            Arg::Int(42),
        ],
    )
    .err()
    .expect("non-list env_remove in spawn must fail");
    assert_eq!(bad_spawn.kind(), crate::LeafErrorKind::InvalidArgument);
}

#[cfg(unix)]
#[test]
fn capture_and_spawn_env_remove_and_precedence() {
    let removed_var = "FABER_LEAF_ENV_REMOVE_TEST";
    let override_var = "FABER_LEAF_ENV_OVERRIDE_TEST";
    // SAFETY: unique variable names used exclusively by this test.
    unsafe {
        std::env::set_var(removed_var, "inherited-removed");
        std::env::set_var(override_var, "inherited-override");
    }

    let reply = serve(
        "processus:captura",
        &[
            Arg::Strs(vec![
                "sh".to_owned(),
                "-c".to_owned(),
                format!(
                    "printf '%s|%s' \"${{{removed_var}:-unset}}\" \"${{{override_var}:-unset}}\""
                ),
            ]),
            Arg::List(vec![
                Arg::Str(String::new()),
                Arg::Str(String::new()),
                Arg::Map(vec![(
                    override_var.to_owned(),
                    Arg::Str("explicit-win".to_owned()),
                )]),
                Arg::Int(-1),
                Arg::Bool(false),
                Arg::Strs(vec![removed_var.to_owned(), override_var.to_owned()]),
            ]),
        ],
    )
    .expect("route")
    .expect("capture");
    let Reply::Map(fields) = reply else {
        panic!("expected map, got {reply:?}");
    };
    assert!(fields.contains(&("status".to_owned(), Reply::Int(0))));
    assert!(fields.contains(&(
        "stdout".to_owned(),
        Reply::Str("unset|explicit-win".to_owned())
    )));

    // Verify spawn_with removes inherited env and lets explicit env override win.
    let probe = OwnedProbeDir::create();
    let out_file = probe.path().join("spawn-env.txt");
    let script = format!(
        "printf '%s|%s' \"${{{removed_var}:-unset}}\" \"${{{override_var}:-unset}}\" > \"$1\""
    );
    let Reply::Int(pid) = serve(
        "processus:genera",
        &[
            Arg::Strs(vec![
                "sh".to_owned(),
                "-c".to_owned(),
                script,
                "sh".to_owned(),
                out_file.display().to_string(),
            ]),
            Arg::List(vec![
                Arg::Str(String::new()),
                Arg::Map(vec![(
                    override_var.to_owned(),
                    Arg::Str("spawn-win".to_owned()),
                )]),
                Arg::Bool(false),
                Arg::List(vec![
                    Arg::Str(removed_var.to_owned()),
                    Arg::Str(override_var.to_owned()),
                ]),
            ]),
        ],
    )
    .expect("route")
    .expect("spawn") else {
        panic!("expected pid");
    };
    let Reply::Int(status) = serve("processus:exspecta", &[Arg::Int(pid)])
        .expect("route")
        .expect("wait")
    else {
        panic!("expected status");
    };
    assert_eq!(status, 0);
    assert_eq!(
        std::fs::read_to_string(&out_file).expect("read spawn-env.txt"),
        "unset|spawn-win"
    );

    // SAFETY: clean up test-exclusive variables.
    unsafe {
        std::env::remove_var(removed_var);
        std::env::remove_var(override_var);
    }
}

#[test]
fn capture_and_spawn_options_reject_non_string_env_values() {
    for bad_value in [
        Arg::Int(1),
        Arg::Bool(true),
        Arg::Nil,
        Arg::Map(vec![("nested".to_owned(), Arg::Str("v".to_owned()))]),
    ] {
        let capture_err = super::parse_capture_options(
            "processus:captura",
            &[
                Arg::Str(String::new()),
                Arg::Str(String::new()),
                Arg::Map(vec![
                    ("OK".to_owned(), Arg::Str("1".to_owned())),
                    ("BAD".to_owned(), bad_value.clone()),
                ]),
                Arg::Int(-1),
                Arg::Bool(false),
            ],
        )
        .err()
        .expect("capture env map with non-string value must fail");
        assert_eq!(capture_err.kind(), crate::LeafErrorKind::InvalidArgument);

        let spawn_err = super::parse_spawn_options(
            "processus:genera",
            &[
                Arg::Str(String::new()),
                Arg::Map(vec![
                    ("OK".to_owned(), Arg::Str("1".to_owned())),
                    ("BAD".to_owned(), bad_value),
                ]),
                Arg::Bool(false),
            ],
        )
        .err()
        .expect("spawn env map with non-string value must fail");
        assert_eq!(spawn_err.kind(), crate::LeafErrorKind::InvalidArgument);
    }
}
