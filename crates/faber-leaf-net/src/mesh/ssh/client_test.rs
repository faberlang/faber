use super::{
    CMD_CHANNEL_CAPACITY, ChildLauncher, LazySshSupervisor, SshClientFailure, SshDialProfile,
    SshLaunchPlan, SshSupervisor, SshSupervisorError, SshSupervisorEvent, SshWakeCallback,
    TestSupervisorConfig,
};
use crate::TEST_LOCK;
use std::io::{self, Read, Write};
use std::net::Shutdown;
use std::os::unix::io::AsRawFd;
use std::os::unix::net::UnixStream;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

fn sample_profile(host: &str) -> SshDialProfile {
    SshDialProfile::new(
        &format!("ssh://{host}:2222"),
        "mesh_test_login",
        "/var/empty/mesh-test-id",
        "/var/empty/mesh-test-known-hosts",
    )
    .expect("valid test SshDialProfile")
}

fn sh_cmd(script: &str) -> Command {
    let mut cmd = Command::new("/bin/sh");
    cmd.arg("-c").arg(script);
    cmd
}

fn plan_target_host(plan: &SshLaunchPlan) -> Option<&str> {
    let idx = plan.args().iter().position(|arg| arg == "--")?;
    plan.args().get(idx + 1).map(String::as_str)
}

fn make_launcher<F>(f: F) -> Arc<dyn ChildLauncher>
where
    F: Fn(&SshLaunchPlan) -> Command + Send + Sync + 'static,
{
    Arc::new(f)
}

fn recv_event_from_lazy(sup: &LazySshSupervisor, timeout: Duration) -> Option<SshSupervisorEvent> {
    let deadline = Instant::now() + timeout;
    loop {
        match sup.try_recv() {
            Ok(ev) => return Some(ev),
            Err(mpsc::TryRecvError::Empty) => {
                if Instant::now() >= deadline {
                    return None;
                }
                thread::sleep(Duration::from_millis(2));
            }
            Err(mpsc::TryRecvError::Disconnected) => return None,
        }
    }
}

fn write_all_nonblocking(stream: &mut UnixStream, mut data: &[u8], timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while !data.is_empty() {
        match stream.write(data) {
            Ok(0) => panic!("unexpected zero-byte write on UnixStream"),
            Ok(n) => data = &data[n..],
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                ) =>
            {
                assert!(Instant::now() < deadline, "timed out writing to UnixStream");
                thread::sleep(Duration::from_millis(2));
            }
            Err(err) => panic!("UnixStream write error: {err}"),
        }
    }
}

fn read_exact_nonblocking(
    stream: &mut UnixStream,
    expected_len: usize,
    timeout: Duration,
) -> Vec<u8> {
    let deadline = Instant::now() + timeout;
    let mut out = Vec::with_capacity(expected_len);
    let mut buf = [0u8; 8192];
    while out.len() < expected_len {
        let want = (expected_len - out.len()).min(buf.len());
        match stream.read(&mut buf[..want]) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&buf[..n]),
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                ) =>
            {
                assert!(
                    Instant::now() < deadline,
                    "timed out reading {} bytes (got {})",
                    expected_len,
                    out.len()
                );
                thread::sleep(Duration::from_millis(2));
            }
            Err(err) => panic!("UnixStream read error: {err}"),
        }
    }
    out
}

fn read_to_end_nonblocking(stream: &mut UnixStream, timeout: Duration) -> Vec<u8> {
    let deadline = Instant::now() + timeout;
    let mut out = Vec::new();
    let mut buf = [0u8; 16384];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&buf[..n]),
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                ) =>
            {
                assert!(Instant::now() < deadline, "timed out reading to EOF");
                thread::sleep(Duration::from_millis(2));
            }
            Err(err) => panic!("UnixStream read error: {err}"),
        }
    }
    out
}

fn count_open_fds() -> usize {
    #[cfg(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd"
    ))]
    const FD_DIR: &std::ffi::CStr = c"/dev/fd";
    #[cfg(target_os = "linux")]
    const FD_DIR: &std::ffi::CStr = c"/proc/self/fd";

    // SAFETY: `FD_DIR` is a static valid NUL-terminated path.
    let dir = unsafe { libc::opendir(FD_DIR.as_ptr()) };
    if dir.is_null() {
        return 0;
    }
    let mut count = 0usize;
    loop {
        // SAFETY: `dir` is an open directory stream returned by `opendir`.
        let entry = unsafe { libc::readdir(dir) };
        if entry.is_null() {
            break;
        }
        // SAFETY: `entry` is non-null from `readdir` and `d_name` is NUL-terminated.
        let name = unsafe { std::ffi::CStr::from_ptr((*entry).d_name.as_ptr()) };
        if name != c"." && name != c".." {
            count += 1;
        }
    }
    // SAFETY: `dir` is open and closed once.
    unsafe { libc::closedir(dir) };
    count.saturating_sub(1)
}

fn assert_process_reaped(pid: i32, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    loop {
        // SAFETY: probing liveness of previously owned child PID with signal 0.
        let rc = unsafe { libc::kill(pid, 0) };
        if rc != 0 {
            let errno = io::Error::last_os_error().raw_os_error();
            if errno == Some(libc::ESRCH) {
                return;
            }
        }
        assert!(
            Instant::now() < deadline,
            "pid {pid} still exists after deadline"
        );
        thread::sleep(Duration::from_millis(5));
    }
}

fn assert_event_redacted(event: &SshSupervisorEvent) {
    let dbg = format!("{event:?}");
    let disp = format!("{event}");
    for needle in [
        "mesh_test_login",
        "mesh-test-id",
        "mesh-test-known-hosts",
        "secret-host",
        "sensitive-key-material",
        "Permission denied",
        "Host key verification",
        "Connection refused",
        "Operation timed out",
        "/srv/mesh-op/",
        "/var/lib/mesh-op/",
    ] {
        assert!(!dbg.contains(needle), "Debug leaked {needle:?}: {dbg}");
        assert!(!disp.contains(needle), "Display leaked {needle:?}: {disp}");
    }
}

#[test]
fn lazy_supervisor_starts_idle_with_zero_threads_or_fds() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let baseline_fds = count_open_fds();

    let mut sup = LazySshSupervisor::new(None);
    assert!(!sup.is_running());
    assert!(sup.cancel(1).is_ok());
    assert!(sup.cancel_peer(7).is_ok());
    assert_eq!(sup.try_recv().err(), Some(mpsc::TryRecvError::Empty));
    assert!(!sup.is_running());

    let after_fds = count_open_fds();
    assert!(
        after_fds <= baseline_fds + 1,
        "idle lazy supervisor opened descriptors: before={baseline_fds} after={after_fds}"
    );
    sup.shutdown();
    assert!(!sup.is_running());
}

#[test]
fn duplex_stream_is_nonblocking_cloexec_and_transports_binary_bytes() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let wakes = Arc::new(AtomicUsize::new(0));
    let wakes_cb = Arc::clone(&wakes);
    let wake: SshWakeCallback = Arc::new(move || {
        wakes_cb.fetch_add(1, Ordering::SeqCst);
    });

    let cfg = TestSupervisorConfig {
        launcher: Some(make_launcher(|_| sh_cmd("exec cat"))),
        ..TestSupervisorConfig::default()
    };
    let mut sup = LazySshSupervisor::with_test_config(Some(wake), cfg);
    sup.launch(7, 3, 100, sample_profile("echo.example"))
        .expect("launch echo helper");
    assert!(sup.is_running());

    let ev = recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Started event");
    assert_event_redacted(&ev);
    let mut stream = match ev {
        SshSupervisorEvent::Started {
            peer_id,
            generation,
            attempt_id,
            stream,
        } => {
            assert_eq!(peer_id, 7);
            assert_eq!(generation, 3);
            assert_eq!(attempt_id, 100);
            stream
        }
        other => panic!("expected Started event, got {other:?}"),
    };
    assert!(wakes.load(Ordering::SeqCst) >= 1);

    let fd = stream.as_raw_fd();
    // SAFETY: inspecting file status and fd flags on live owned UnixStream.
    unsafe {
        let fl = libc::fcntl(fd, libc::F_GETFL);
        assert!(
            fl >= 0 && (fl & libc::O_NONBLOCK) != 0,
            "expected O_NONBLOCK"
        );
        let fd_flags = libc::fcntl(fd, libc::F_GETFD);
        assert!(
            fd_flags >= 0 && (fd_flags & libc::FD_CLOEXEC) != 0,
            "expected FD_CLOEXEC"
        );
    }

    // Nonblocking read before any write must return WouldBlock immediately.
    let mut probe = [0u8; 16];
    let probe_err = stream.read(&mut probe).expect_err("expected WouldBlock");
    assert_eq!(probe_err.kind(), io::ErrorKind::WouldBlock);

    let mut payload = Vec::with_capacity(4096);
    for idx in 0..4096usize {
        payload.push(u8::try_from(idx % 256).expect("byte fits in u8"));
    }
    assert!(payload.contains(&0));
    assert!(payload.contains(&0xff));

    write_all_nonblocking(&mut stream, &payload, Duration::from_secs(5));
    let echoed = read_exact_nonblocking(&mut stream, payload.len(), Duration::from_secs(5));
    assert_eq!(echoed, payload);

    stream
        .shutdown(Shutdown::Write)
        .expect("shutdown write half");
    drop(stream);

    let exit_ev = recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Exited event");
    assert_event_redacted(&exit_ev);
    match exit_ev {
        SshSupervisorEvent::Exited {
            peer_id,
            generation,
            attempt_id,
            code,
            signal,
            reason,
        } => {
            assert_eq!(peer_id, 7);
            assert_eq!(generation, 3);
            assert_eq!(attempt_id, 100);
            assert_eq!(code, Some(0));
            assert_eq!(signal, None);
            assert_eq!(reason, SshClientFailure::ProcessExited);
        }
        other => panic!("expected Exited event, got {other:?}"),
    }
    sup.shutdown();
}

#[test]
fn slow_reader_backpressure_drains_over_128_kib_cleanly() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let script = concat!(
        "awk 'BEGIN { ",
        "line = \"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\"; ",
        "for (i = 0; i < 3072; i++) printf \"%s\", line ",
        "}'"
    );
    let cfg = TestSupervisorConfig {
        launcher: Some(make_launcher(move |_| sh_cmd(script))),
        ..TestSupervisorConfig::default()
    };
    let mut sup = LazySshSupervisor::with_test_config(None, cfg);
    sup.launch(2, 1, 200, sample_profile("bulk.example"))
        .expect("launch bulk writer");

    let mut stream = match recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Started") {
        SshSupervisorEvent::Started { stream, .. } => stream,
        other => panic!("expected Started, got {other:?}"),
    };

    // Deliberately pause reading so kernel socket buffers fill and backpressure the child.
    thread::sleep(Duration::from_millis(60));

    let data = read_to_end_nonblocking(&mut stream, Duration::from_secs(5));
    let expected_len = 3072 * 64;
    assert_eq!(data.len(), expected_len);
    assert!(data.len() > 128 * 1024);
    assert!(data.starts_with(b"0123456789abcdef"));

    let exit_ev = recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Exited");
    assert!(matches!(
        exit_ev,
        SshSupervisorEvent::Exited {
            code: Some(0),
            reason: SshClientFailure::ProcessExited,
            ..
        }
    ));
    sup.shutdown();
}

#[test]
fn stderr_flood_does_not_deadlock_duplex_and_redacts_failure() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let script = concat!(
        "printf 'secret-host /home/user/.ssh/sensitive-key-material Permission denied (publickey)\\n' >&2; ",
        "awk 'BEGIN { ",
        "pad = \"XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX\"; ",
        "for (i = 0; i < 5120; i++) printf \"%s\\n\", pad ",
        "}' >&2; ",
        "printf 'DUPLEX-OK'; ",
        "exit 255"
    );
    let cfg = TestSupervisorConfig {
        launcher: Some(make_launcher(move |_| sh_cmd(script))),
        ..TestSupervisorConfig::default()
    };
    let mut sup = LazySshSupervisor::with_test_config(None, cfg);
    sup.launch(3, 9, 300, sample_profile("flood.example"))
        .expect("launch stderr flooder");

    let mut stream = match recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Started") {
        SshSupervisorEvent::Started { stream, .. } => stream,
        other => panic!("expected Started, got {other:?}"),
    };

    let stdout = read_to_end_nonblocking(&mut stream, Duration::from_secs(5));
    assert_eq!(stdout, b"DUPLEX-OK");

    let exit_ev = recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Exited");
    assert_event_redacted(&exit_ev);
    match exit_ev {
        SshSupervisorEvent::Exited {
            peer_id,
            generation,
            attempt_id,
            code,
            signal,
            reason,
        } => {
            assert_eq!(peer_id, 3);
            assert_eq!(generation, 9);
            assert_eq!(attempt_id, 300);
            assert_eq!(code, Some(255));
            assert_eq!(signal, None);
            assert_eq!(reason, SshClientFailure::AuthFailed);
            let r_dbg = format!("{reason:?}");
            let r_disp = format!("{reason}");
            assert!(!r_dbg.contains("sensitive-key-material"));
            assert!(!r_disp.contains("secret-host"));
        }
        other => panic!("expected Exited, got {other:?}"),
    }
    sup.shutdown();
}

#[test]
fn early_exit_stderr_maps_to_redacted_failure_categories_and_spawn_failed() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let cases = [
        (
            "hostkey",
            "printf 'Host key verification failed.\\nOffending ED25519 key in /srv/mesh-op/.ssh/known_hosts:1\\n' >&2; exit 255",
            SshClientFailure::HostKeyRejected,
        ),
        (
            "auth",
            "printf 'Permission denied (publickey).\\n' >&2; exit 255",
            SshClientFailure::AuthFailed,
        ),
        (
            "refused",
            "printf 'ssh: connect to host secret-host port 22: Connection refused\\n' >&2; exit 255",
            SshClientFailure::ConnectionRefused,
        ),
        (
            "timeout",
            "printf 'ssh: connect to host secret-host port 22: Operation timed out\\n' >&2; exit 255",
            SshClientFailure::ConnectTimeout,
        ),
        (
            "generic",
            "printf 'unexpected remote subsystem abort\\n' >&2; exit 42",
            SshClientFailure::ProcessExited,
        ),
    ];

    for (idx, (tag, script, expected_reason)) in cases.into_iter().enumerate() {
        let script_owned = script.to_owned();
        let cfg = TestSupervisorConfig {
            launcher: Some(make_launcher(move |_| sh_cmd(&script_owned))),
            ..TestSupervisorConfig::default()
        };
        let mut sup = LazySshSupervisor::with_test_config(None, cfg);
        let attempt_id = u64::try_from(idx + 1).expect("attempt id");
        sup.launch(4, 1, attempt_id, sample_profile(&format!("{tag}.example")))
            .expect("launch early exit");

        let started = recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Started");
        assert!(matches!(started, SshSupervisorEvent::Started { .. }));
        drop(started);

        let exited = recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Exited");
        assert_event_redacted(&exited);
        match exited {
            SshSupervisorEvent::Exited { reason, .. } => assert_eq!(reason, expected_reason),
            other => panic!("expected Exited for {tag}, got {other:?}"),
        }
        sup.shutdown();
    }

    let spawn_fail_cfg = TestSupervisorConfig {
        launcher: Some(make_launcher(|_| {
            Command::new("/nonexistent/faber-ssh-missing-bin")
        })),
        ..TestSupervisorConfig::default()
    };
    let mut sup = LazySshSupervisor::with_test_config(None, spawn_fail_cfg);
    sup.launch(5, 1, 99, sample_profile("missing.example"))
        .expect("enqueue spawn failure");
    let failed = recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Failed");
    assert_event_redacted(&failed);
    assert!(matches!(
        failed,
        SshSupervisorEvent::Failed {
            peer_id: 5,
            generation: 1,
            attempt_id: 99,
            reason: SshClientFailure::SpawnFailed,
        }
    ));
    sup.shutdown();
}

#[test]
fn stopped_child_cancel_escalates_to_sigkill_and_reaps_cleanly() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let cfg = TestSupervisorConfig {
        launcher: Some(make_launcher(|_| sh_cmd("echo $$; kill -STOP $$"))),
        cancel_grace: Duration::from_millis(40),
    };
    let mut sup = LazySshSupervisor::with_test_config(None, cfg);
    sup.launch(8, 2, 501, sample_profile("stopped.example"))
        .expect("launch stopped child");

    let mut stream = match recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Started") {
        SshSupervisorEvent::Started { stream, .. } => stream,
        other => panic!("expected Started, got {other:?}"),
    };

    // Wait for child to emit its PID and stop itself with SIGSTOP.
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut pid_bytes = Vec::new();
    let mut buf = [0u8; 64];
    while !pid_bytes.contains(&b'\n') {
        match stream.read(&mut buf) {
            Ok(0) => panic!("stopped child exited unexpectedly before SIGSTOP"),
            Ok(n) => pid_bytes.extend_from_slice(&buf[..n]),
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                ) =>
            {
                assert!(Instant::now() < deadline, "timed out waiting for child PID");
                thread::sleep(Duration::from_millis(2));
            }
            Err(err) => panic!("read error: {err}"),
        }
    }
    let pid: i32 = String::from_utf8(pid_bytes)
        .expect("utf8 pid")
        .trim()
        .parse()
        .expect("valid i32 pid");
    thread::sleep(Duration::from_millis(20));

    sup.cancel(501).expect("cancel stopped child");

    let exited = recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Exited after SIGKILL");
    assert!(matches!(
        exited,
        SshSupervisorEvent::Exited {
            peer_id: 8,
            generation: 2,
            attempt_id: 501,
            reason: SshClientFailure::Cancelled,
            ..
        }
    ));

    assert_process_reaped(pid, Duration::from_secs(2));
    drop(stream);
    sup.shutdown();
}

#[test]
fn cancel_before_launch_and_duplicate_cancel_are_idempotent() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let spawned_count = Arc::new(AtomicUsize::new(0));
    let spawned_clone = Arc::clone(&spawned_count);

    let cfg = TestSupervisorConfig {
        launcher: Some(make_launcher(move |_| {
            spawned_clone.fetch_add(1, Ordering::SeqCst);
            sh_cmd("exec sleep 30")
        })),
        cancel_grace: Duration::from_millis(40),
    };

    let (mut sup, rx) = SshSupervisor::spawn_with_test_config(None, cfg).expect("spawn supervisor");

    // Pre-cancel before launch arrives (twice, testing idempotency).
    sup.cancel(700).expect("pre-cancel 1");
    sup.cancel(700).expect("pre-cancel 2 (idempotent)");
    thread::sleep(Duration::from_millis(15));
    sup.launch(1, 1, 700, sample_profile("precancel.example"))
        .expect("launch pre-cancelled attempt");

    let ev = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("Failed for pre-cancelled attempt");
    assert!(matches!(
        ev,
        SshSupervisorEvent::Failed {
            peer_id: 1,
            generation: 1,
            attempt_id: 700,
            reason: SshClientFailure::Cancelled,
        }
    ));
    assert_eq!(spawned_count.load(Ordering::SeqCst), 0);

    // Launch and cancel a live process twice; only one terminal Exited event must arrive.
    sup.launch(1, 2, 701, sample_profile("livecancel.example"))
        .expect("launch live attempt");
    let started = rx.recv_timeout(Duration::from_secs(5)).expect("Started");
    assert!(matches!(started, SshSupervisorEvent::Started { .. }));
    drop(started);

    sup.cancel(701).expect("cancel live 1");
    sup.cancel(701).expect("cancel live 2 (idempotent)");

    let exited = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("Exited after cancel");
    assert!(matches!(
        exited,
        SshSupervisorEvent::Exited {
            attempt_id: 701,
            reason: SshClientFailure::Cancelled,
            ..
        }
    ));

    // Third cancel after exit must be a harmless no-op with no extra event.
    sup.cancel(701).expect("cancel after exit (no-op)");
    assert_eq!(
        rx.recv_timeout(Duration::from_millis(50)).err(),
        Some(mpsc::RecvTimeoutError::Timeout)
    );

    sup.shutdown();
}

#[test]
fn dropped_receiver_closes_stream_fd_and_terminates_and_reaps_child() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let cfg = TestSupervisorConfig {
        launcher: Some(make_launcher(|_| sh_cmd("exec sleep 30"))),
        cancel_grace: Duration::from_millis(40),
    };
    let (mut sup, rx) = SshSupervisor::spawn_with_test_config(None, cfg).expect("spawn supervisor");
    let baseline_fds = count_open_fds();

    // Drop the Mesh receiver before launching so Started delivery fails immediately.
    drop(rx);

    sup.launch(9, 1, 800, sample_profile("orphan.example"))
        .expect("launch with dropped receiver");

    let deadline = Instant::now() + Duration::from_secs(5);
    let pid = loop {
        if let Some(p) = sup.last_spawned_pid()
            && sup.active_attempt_count() == 0
        {
            break p;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for dropped-receiver cleanup"
        );
        thread::sleep(Duration::from_millis(5));
    };

    assert_process_reaped(pid, Duration::from_secs(2));
    let after_fds = count_open_fds();
    assert!(
        after_fds <= baseline_fds + 2,
        "FD leak after dropped receiver: before={baseline_fds} after={after_fds}"
    );
    sup.shutdown();
}

#[test]
fn no_fd_leak_across_repeated_failed_and_cancelled_attempts() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let before_lazy_fds = count_open_fds();

    let cfg = TestSupervisorConfig {
        launcher: Some(make_launcher(|plan| match plan_target_host(plan) {
            Some("missing.example") => Command::new("/nonexistent/faber-ssh-missing-bin"),
            Some("early.example") => sh_cmd("printf 'Connection refused\\n' >&2; exit 255"),
            Some("sleep.example") => sh_cmd("exec sleep 30"),
            _ => sh_cmd("exit 1"),
        })),
        cancel_grace: Duration::from_millis(25),
    };
    let mut sup = LazySshSupervisor::with_test_config(None, cfg);

    // Warm up supervisor thread/reactor once so baseline includes supervisor's own FDs.
    sup.launch(1, 1, 1, sample_profile("early.example"))
        .expect("warmup launch");
    let warmup_start = recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("warmup Started");
    drop(warmup_start);
    let warmup_exit = recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("warmup Exited");
    drop(warmup_exit);

    let baseline_fds = count_open_fds();

    for round in 0..6u64 {
        let base = (round + 1) * 10;

        // 1) Spawn failure
        sup.launch(1, round, base + 1, sample_profile("missing.example"))
            .expect("launch missing");
        let failed = recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Failed");
        assert!(matches!(failed, SshSupervisorEvent::Failed { .. }));

        // 2) Early exit with stderr
        sup.launch(2, round, base + 2, sample_profile("early.example"))
            .expect("launch early");
        let started = recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Started early");
        drop(started);
        let exited = recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Exited early");
        assert!(matches!(exited, SshSupervisorEvent::Exited { .. }));

        // 3) Running child cancelled cleanly
        sup.launch(3, round, base + 3, sample_profile("sleep.example"))
            .expect("launch sleep");
        let started_sleep =
            recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Started sleep");
        drop(started_sleep);
        sup.cancel(base + 3).expect("cancel sleep");
        let exited_sleep =
            recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Exited sleep");
        assert!(matches!(
            exited_sleep,
            SshSupervisorEvent::Exited {
                reason: SshClientFailure::Cancelled,
                ..
            }
        ));
    }

    assert_eq!(sup.active_attempt_count(), 0);
    let after_batch_fds = count_open_fds();
    assert!(
        after_batch_fds <= baseline_fds + 2,
        "FD leak across 18 attempts: before={baseline_fds} after={after_batch_fds}"
    );

    sup.shutdown();
    let after_shutdown_fds = count_open_fds();
    assert!(
        after_shutdown_fds <= before_lazy_fds + 2,
        "FD leak after shutdown: before={before_lazy_fds} after={after_shutdown_fds}"
    );
}

#[test]
fn concurrent_peer_independence_while_other_peer_stalls() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let cfg = TestSupervisorConfig {
        launcher: Some(make_launcher(|plan| match plan_target_host(plan) {
            Some("stall.example") => sh_cmd("exec sleep 30"),
            Some("fast.example") => sh_cmd("exec cat"),
            _ => sh_cmd("exit 1"),
        })),
        cancel_grace: Duration::from_millis(40),
    };
    let mut sup = LazySshSupervisor::with_test_config(None, cfg);

    // Peer 1 stalls indefinitely simulating slow authentication / hung connection.
    sup.launch(1, 1, 1001, sample_profile("stall.example"))
        .expect("launch stalled peer 1");
    let stall_stream = match recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Started p1")
    {
        SshSupervisorEvent::Started {
            peer_id, stream, ..
        } => {
            assert_eq!(peer_id, 1);
            stream
        }
        other => panic!("expected Started for peer 1, got {other:?}"),
    };

    // Peer 2 must start, stream duplex bytes, and exit cleanly while Peer 1 is still stalled.
    sup.launch(2, 1, 1002, sample_profile("fast.example"))
        .expect("launch fast peer 2");
    let mut fast_stream =
        match recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Started p2") {
            SshSupervisorEvent::Started {
                peer_id, stream, ..
            } => {
                assert_eq!(peer_id, 2);
                stream
            }
            other => panic!("expected Started for peer 2, got {other:?}"),
        };

    let msg = b"peer-2-independent-duplex-check";
    write_all_nonblocking(&mut fast_stream, msg, Duration::from_secs(5));
    let echoed = read_exact_nonblocking(&mut fast_stream, msg.len(), Duration::from_secs(5));
    assert_eq!(echoed, msg);
    fast_stream
        .shutdown(Shutdown::Write)
        .expect("shutdown fast stream write");
    drop(fast_stream);

    let p2_exit = recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Exited p2");
    assert!(matches!(
        p2_exit,
        SshSupervisorEvent::Exited {
            peer_id: 2,
            attempt_id: 1002,
            code: Some(0),
            reason: SshClientFailure::ProcessExited,
            ..
        }
    ));

    // Now cancel Peer 1 via cancel_peer and verify clean termination.
    sup.cancel_peer(1).expect("cancel peer 1");
    let p1_exit = recv_event_from_lazy(&sup, Duration::from_secs(5)).expect("Exited p1");
    assert!(matches!(
        p1_exit,
        SshSupervisorEvent::Exited {
            peer_id: 1,
            attempt_id: 1001,
            reason: SshClientFailure::Cancelled,
            ..
        }
    ));

    drop(stall_stream);
    sup.shutdown();
}

#[test]
fn bounded_command_channel_rejects_overflow_without_blocking() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let gate_cb = Arc::clone(&gate);
    let entered_cb = Arc::clone(&entered);

    let cfg = TestSupervisorConfig {
        launcher: Some(make_launcher(move |_| {
            let (lock, cv) = &*entered_cb;
            let mut flag = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !*flag {
                *flag = true;
                cv.notify_all();
                drop(flag);
                let (g_lock, g_cv) = &*gate_cb;
                let mut open = g_lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                while !*open {
                    open = g_cv
                        .wait(open)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
            }
            Command::new("/nonexistent/faber-ssh-missing-bin")
        })),
        cancel_grace: Duration::from_millis(20),
    };

    let (mut sup, _ev_rx) = SshSupervisor::spawn_with_test_config(None, cfg).expect("spawn");
    // First launch enters the test launcher and blocks while holding the worker thread.
    sup.launch(1, 1, 1, sample_profile("gate.example"))
        .expect("enqueue first launch");

    {
        let (lock, cv) = &*entered;
        let mut flag = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !*flag {
            flag = cv
                .wait(flag)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    // Fill the bounded command channel to capacity; overflow must return QueueFull immediately.
    let start = Instant::now();
    let mut hit_queue_full = false;
    for idx in 2..=(u64::try_from(CMD_CHANNEL_CAPACITY).expect("cap") + 4) {
        match sup.launch(1, 1, idx, sample_profile("overflow.example")) {
            Ok(()) => {}
            Err(SshSupervisorError::QueueFull) => {
                hit_queue_full = true;
                break;
            }
            Err(other) => panic!("unexpected supervisor error: {other:?}"),
        }
    }
    assert!(hit_queue_full, "expected QueueFull when channel saturated");
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "launch overflow must not block"
    );

    // Request shutdown while queue is saturated, release gate, and verify clean join.
    {
        let (g_lock, g_cv) = &*gate;
        let mut open = g_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *open = true;
        g_cv.notify_all();
    }
    sup.shutdown();
    assert_eq!(sup.cancel(1), Err(SshSupervisorError::Closed));
}
