use super::*;
use std::io::Write;
use std::sync::{Arc, Barrier};

const HELPER_ENV: &str = "FABER_ISOLATION_TEST_HELPER";
const HELPER_FILTER: &str = "commands::corpus::isolation::isolation_test::helper_entrypoint";

fn helper_command(mode: &str) -> Command {
    let exe = std::env::current_exe().expect("current test binary");
    let mut cmd = Command::new(exe);
    cmd.args(["--exact", HELPER_FILTER, "--nocapture"])
        .env(HELPER_ENV, mode);
    cmd
}

fn extract_helper_value(stdout: &[u8]) -> String {
    let text = String::from_utf8_lossy(stdout);
    text.lines()
        .find_map(|line| line.strip_prefix("HELPER_OUT:"))
        .map_or_else(
            || panic!("missing HELPER_OUT line in helper stdout: {text:?}"),
            str::to_owned,
        )
}

/// Helper subprocess modes executed via `current_exe()` so controls run deterministically
/// without external interpreters or compilers. Every mode carries a strict self-bound.
#[test]
fn helper_entrypoint() {
    let Ok(mode) = std::env::var(HELPER_ENV) else {
        return;
    };
    match mode.as_str() {
        "mensura_size" => {
            let basename = std::env::var("TEST_BASENAME").expect("TEST_BASENAME");
            let payload = std::env::var("TEST_PAYLOAD").expect("TEST_PAYLOAD");
            let delay_ms: u64 = std::env::var("TEST_DELAY_MS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let tmp = std::env::temp_dir();
            let path = tmp.join(basename);
            fs::write(&path, payload.as_bytes()).expect("write mensura file");
            if delay_ms > 0 {
                thread::sleep(Duration::from_millis(delay_ms));
            }
            let meta = fs::metadata(&path).expect("stat mensura file");
            let _ = fs::remove_file(&path);
            println!("HELPER_OUT:{}", meta.len());
        }
        "hauri_read" => {
            let basename = std::env::var("TEST_BASENAME").expect("TEST_BASENAME");
            let payload = std::env::var("TEST_PAYLOAD").expect("TEST_PAYLOAD");
            let delay_ms: u64 = std::env::var("TEST_DELAY_MS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let tmp = std::env::temp_dir();
            let path = tmp.join(basename);
            fs::write(&path, payload.as_bytes()).expect("write hauri file");
            if delay_ms > 0 {
                thread::sleep(Duration::from_millis(delay_ms));
            }
            let bytes = fs::read(&path).expect("read hauri file");
            let _ = fs::remove_file(&path);
            println!("HELPER_OUT:{}", String::from_utf8_lossy(&bytes));
        }
        "alloc_and_hold" => {
            let mb: usize = std::env::var("TEST_ALLOC_MB")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(32)
                .min(96);
            let bytes = mb * 1024 * 1024;
            let mut buf = vec![0_u8; bytes];
            // Touch every page so the kernel commits physical RSS.
            let mut i = 0;
            while i < buf.len() {
                buf[i] = (i % 251) as u8;
                i += 4096;
            }
            // Hold briefly (self-terminates if watchdog were absent).
            thread::sleep(Duration::from_secs(5));
            std::hint::black_box(&buf);
        }
        "spawn_alloc_descendant" => {
            let pid_file = std::env::var("TEST_PID_FILE").expect("TEST_PID_FILE");
            let mb = std::env::var("TEST_ALLOC_MB").unwrap_or_else(|_| "36".to_owned());
            let mut child = helper_command("alloc_and_hold")
                .env("TEST_ALLOC_MB", mb)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn alloc descendant");
            fs::write(&pid_file, child.id().to_string()).expect("write desc pid");
            // Keep parent alive (with minimal RSS) until the group watchdog kills the group.
            let _ = child.wait();
        }
        "spawn_sleep_and_wait" => {
            let pid_file = std::env::var("TEST_PID_FILE").expect("TEST_PID_FILE");
            let mut child = helper_command("bounded_sleep")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn sleep descendant");
            fs::write(&pid_file, child.id().to_string()).expect("write desc pid");
            let _ = child.wait();
        }
        "spawn_orphan_and_exit" => {
            let pid_file = std::env::var("TEST_PID_FILE").expect("TEST_PID_FILE");
            let child = helper_command("bounded_sleep")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn orphan descendant");
            fs::write(&pid_file, child.id().to_string()).expect("write orphan pid");
            // Intentionally do not wait; parent exits 0 immediately.
            println!("exiting");
        }
        "bounded_sleep" => {
            thread::sleep(Duration::from_secs(10));
        }
        "write_beyond_limit" => {
            let target = std::env::var("TEST_WRITE_PATH").expect("TEST_WRITE_PATH");
            let total_kb: usize = std::env::var("TEST_WRITE_KB")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(256)
                .min(1024);
            let mut file = fs::File::create(&target).expect("create target file");
            let block = [b'x'; 4096];
            for _ in 0..(total_kb / 4) {
                file.write_all(&block).expect("write block");
            }
            file.flush().expect("flush");
        }
        "spawn_write_descendant" => {
            let target = std::env::var("TEST_WRITE_PATH").expect("TEST_WRITE_PATH");
            let status = helper_command("write_beyond_limit")
                .env("TEST_WRITE_PATH", target)
                .env("TEST_WRITE_KB", "256")
                .status()
                .expect("spawn writer descendant");
            if !status.success() {
                std::process::exit(status.code().unwrap_or(1));
            }
        }
        "flood_streams" => {
            let chunk = vec![b'A'; 4096];
            let err_chunk = vec![b'E'; 4096];
            let mut out = io::stdout();
            let mut err = io::stderr();
            for _ in 0..64 {
                let _ = out.write_all(&chunk);
                let _ = err.write_all(&err_chunk);
            }
            let _ = out.flush();
            let _ = err.flush();
        }
        "healthy_neighbor" => {
            let label = std::env::var("TEST_LABEL").unwrap_or_else(|_| "ok".to_owned());
            let tmp = std::env::temp_dir();
            let p = tmp.join("neighbor.txt");
            fs::write(&p, label.as_bytes()).expect("write neighbor");
            let read_back = fs::read_to_string(&p).expect("read neighbor");
            let _ = fs::remove_file(&p);
            println!("HELPER_OUT:{read_back}");
        }
        other => panic!("unknown helper mode: {other}"),
    }
}

#[test]
fn distinct_private_workspaces_per_case_target_and_attempt() {
    let base = tempfile::tempdir().expect("base tempdir");

    let k1 = JobKey::new("route-serve/mensura-prints-the-file-size", "clif-jit", 0);
    let k2 = JobKey::new("route-serve/mensura-prints-the-file-size", "go", 0);
    let k3 = JobKey::new("route-serve/mensura-prints-the-file-size", "clif-jit", 1);
    let k4 = JobKey::new("a/b:c", "go", 0);
    let k5 = JobKey::new("a-b-c", "go", 0);
    let k6 = JobKey::new("A/B:C", "go", 0);

    let mut w1 = JobWorkspace::create(base.path(), &k1).expect("w1");
    let w2 = JobWorkspace::create(base.path(), &k2).expect("w2");
    let mut w3 = JobWorkspace::create(base.path(), &k3).expect("w3");
    let mut w4 = JobWorkspace::create(base.path(), &k4).expect("w4");
    let mut w5 = JobWorkspace::create(base.path(), &k5).expect("w5");
    let mut w6 = JobWorkspace::create(base.path(), &k6).expect("w6");

    let spec = JobSpec {
        report_index: 0,
        case_id: k1.case_id.clone(),
        target: k1.target.clone(),
        attempt: k1.attempt,
        fingerprint: None,
        timeout: Duration::from_secs(1),
        workspace_dir: Some(w1.attempt_dir().to_path_buf()),
        payload: (),
    };
    assert_eq!(JobKey::from_job_spec(&spec), k1);
    assert!(w1.out_dir().is_dir());
    assert!(w1.work_dir().is_dir());
    let mut probe_cmd = Command::new("true");
    bind_workspace_env(&mut probe_cmd, w1.tmp_dir());

    let dirs: std::collections::BTreeSet<_> = [&w1, &w2, &w3, &w4, &w5, &w6]
        .iter()
        .map(|w| w.attempt_dir().to_path_buf())
        .collect();
    assert_eq!(dirs.len(), 6, "every key must receive a unique attempt dir");

    let tmps: std::collections::BTreeSet<_> = [&w1, &w2, &w3, &w4, &w5, &w6]
        .iter()
        .map(|w| w.tmp_dir().to_path_buf())
        .collect();
    assert_eq!(tmps.len(), 6, "every key must receive a unique tmp dir");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for w in [&w1, &w2, &w3] {
            let mode = fs::metadata(w.attempt_dir())
                .expect("meta")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o700, "attempt dir must be private 0o700");
            let tmp_mode = fs::metadata(w.tmp_dir())
                .expect("tmp meta")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(tmp_mode, 0o700, "tmp dir must be private 0o700");
        }
    }

    let p1 = w1.attempt_dir().to_path_buf();
    w1.cleanup().expect("explicit cleanup");
    assert!(!p1.exists(), "explicit cleanup must remove attempt dir");

    let p2 = w2.attempt_dir().to_path_buf();
    drop(w2);
    assert!(!p2.exists(), "Drop must remove attempt dir");

    for w in [&mut w3, &mut w4, &mut w5, &mut w6] {
        w.cleanup().expect("cleanup");
    }
}

#[test]
fn concurrent_identical_keys_receive_distinct_workspaces() {
    let base = tempfile::tempdir().expect("base tempdir");
    let barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    for _ in 0..8 {
        let base_path = base.path().to_path_buf();
        let gate = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let key = JobKey::new("route-serve/mensura-prints-the-file-size", "go", 0);
            gate.wait();
            let ws = JobWorkspace::create(&base_path, &key).expect("create workspace");
            let dir = ws.attempt_dir().to_path_buf();
            assert!(dir.is_dir());
            dir
        }));
    }
    let dirs: std::collections::BTreeSet<_> = handles
        .into_iter()
        .map(|h| h.join().expect("thread join"))
        .collect();
    assert_eq!(dirs.len(), 8);
    for dir in dirs {
        assert!(!dir.exists(), "workspace must be removed on Drop");
    }
}

#[test]
fn shared_tempdir_reproduces_mensura_and_hauri_basename_collision() {
    // Demonstrate deterministically that sharing TMPDIR causes the exact filename collision
    // seen with route-serve/mensura-prints-the-file-size (`route-serve-mensura.bin`) and the
    // related read case (`route-serve-hauri.bin`).
    let shared = tempfile::tempdir().expect("shared tempdir");
    let barrier = Arc::new(Barrier::new(2));
    let writer_path = shared.path().join("route-serve-mensura.bin");
    let other_path = shared.path().join("route-serve-mensura.bin");

    let gate_a = Arc::clone(&barrier);
    let a = thread::spawn(move || {
        fs::write(&writer_path, b"abcdefgh").expect("case A writes 8 bytes");
        gate_a.wait();
        // Wait for case B to overwrite the shared basename before measuring.
        gate_a.wait();
        fs::metadata(&writer_path).expect("case A measures").len()
    });
    let gate_b = Arc::clone(&barrier);
    let b = thread::spawn(move || {
        gate_b.wait();
        fs::write(&other_path, b"12345678901234567890").expect("case B overwrites 20 bytes");
        gate_b.wait();
        fs::metadata(&other_path).expect("case B measures").len()
    });

    let measured_a = a.join().expect("thread A");
    let measured_b = b.join().expect("thread B");
    assert_eq!(
        measured_a, 20,
        "shared TMPDIR collision must reproduce case A observing case B's 20-byte file"
    );
    assert_eq!(measured_b, 20);
}

#[test]
fn isolated_concurrent_mensura_and_read_jobs_never_collide() {
    let base = tempfile::tempdir().expect("base tempdir");
    let targets = ["clif-jit", "isa", "go", "c"];
    let mut handles = Vec::new();
    let barrier = Arc::new(Barrier::new(targets.len() * 3));

    for (t_idx, target) in targets.iter().enumerate() {
        for attempt in 0..3_u64 {
            let base_path = base.path().to_path_buf();
            let target_name = (*target).to_owned();
            let gate = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                let len = 8 + t_idx * 5 + (attempt as usize) * 3;
                let payload = "m".repeat(len);
                let key = JobKey::new(
                    "route-serve/mensura-prints-the-file-size",
                    &target_name,
                    attempt,
                );
                let mut cmd = helper_command("mensura_size");
                cmd.env("TEST_BASENAME", "route-serve-mensura.bin")
                    .env("TEST_PAYLOAD", &payload)
                    .env("TEST_DELAY_MS", "40");
                let limits = ResourceLimits {
                    wall_timeout: Duration::from_secs(5),
                    max_rss_bytes: Some(256 * 1024 * 1024),
                    ..ResourceLimits::default()
                };
                gate.wait();
                let run = run_isolated(&base_path, &key, &limits, &mut cmd).expect("isolated run");
                assert_eq!(run.key, key);
                assert!(run.elapsed < Duration::from_secs(5));
                assert_eq!(run.outcome, RunOutcome::Exited { code: 0 });
                assert_eq!(extract_helper_value(&run.stdout), len.to_string());
                assert!(run.cleanup.workspace_removed);
                assert!(run.cleanup.direct_reaped);
                assert!(run.cleanup.group_empty);

                let read_payload = format!("go-read-{target_name}-{attempt}");
                let read_key =
                    JobKey::new("route-serve/hauri-returns-the-bytes", &target_name, attempt);
                let mut read_cmd = helper_command("hauri_read");
                read_cmd
                    .env("TEST_BASENAME", "route-serve-hauri.bin")
                    .env("TEST_PAYLOAD", &read_payload)
                    .env("TEST_DELAY_MS", "30");
                let read_run =
                    run_isolated(&base_path, &read_key, &limits, &mut read_cmd).expect("read run");
                assert_eq!(read_run.outcome, RunOutcome::Exited { code: 0 });
                assert_eq!(extract_helper_value(&read_run.stdout), read_payload);
                assert!(read_run.cleanup.workspace_removed);
                assert!(read_run.cleanup.group_empty);
            }));
        }
    }

    for handle in handles {
        handle.join().expect("worker thread");
    }
}

#[test]
fn isolated_concurrent_go_tempdir_reads_never_collide() {
    let go_ok = Command::new("go")
        .arg("version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if !go_ok {
        return;
    }
    let build_dir = tempfile::tempdir().expect("go build tempdir");
    let src = build_dir.path().join("main.go");
    let bin = build_dir.path().join("probe");
    // Mirrors `emitters-rs/go/runtime/leaf_fs_path.go`'s `os.TempDir()` resolution.
    fs::write(
        &src,
        r#"package main
import (
    "fmt"
    "os"
    "path/filepath"
    "time"
)
func main() {
    payload := os.Getenv("TEST_PAYLOAD")
    name := os.Getenv("TEST_BASENAME")
    p := filepath.Join(os.TempDir(), name)
    if err := os.WriteFile(p, []byte(payload), 0o600); err != nil {
        panic(err)
    }
    time.Sleep(40 * time.Millisecond)
    got, err := os.ReadFile(p)
    if err != nil {
        panic(err)
    }
    _ = os.Remove(p)
    fmt.Print(string(got))
}
"#,
    )
    .expect("write go probe");
    let status = Command::new("go")
        .args(["build", "-o"])
        .arg(&bin)
        .arg(&src)
        .status()
        .expect("compile go probe");
    assert!(status.success(), "go probe build must succeed");

    let base = tempfile::tempdir().expect("base tempdir");
    let barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    for i in 0..8_u64 {
        let bin_path = bin.clone();
        let base_path = base.path().to_path_buf();
        let gate = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let payload = format!("go-attempt-{i}-{}", "x".repeat(i as usize * 3));
            let key = JobKey::new(
                "sermo-fault/generic-channel-success-returns-the-value-through-the-failable-channel",
                "go",
                i,
            );
            let mut cmd = Command::new(bin_path);
            cmd.env("TEST_BASENAME", "pumpfix-g77c071f7-generic-read.txt")
                .env("TEST_PAYLOAD", &payload);
            let limits = ResourceLimits {
                wall_timeout: Duration::from_secs(10),
                max_rss_bytes: Some(256 * 1024 * 1024),
                ..ResourceLimits::default()
            };
            gate.wait();
            let run = run_isolated(&base_path, &key, &limits, &mut cmd).expect("go run");
            assert_eq!(run.outcome, RunOutcome::Exited { code: 0 });
            assert_eq!(String::from_utf8_lossy(&run.stdout), payload);
            assert!(run.cleanup.workspace_removed);
            assert!(run.cleanup.group_empty);
        }));
    }
    for handle in handles {
        handle.join().expect("go worker thread");
    }
}

#[cfg(unix)]
#[test]
fn timeout_kills_direct_child_and_descendant_process_group() {
    let base = tempfile::tempdir().expect("base tempdir");
    let sidecar = tempfile::tempdir().expect("sidecar tempdir");
    let pid_file = sidecar.path().join("desc.pid");
    let key = JobKey::new("control/timeout-descendant", "clif-jit", 0);
    let mut cmd = helper_command("spawn_sleep_and_wait");
    cmd.env("TEST_PID_FILE", &pid_file);
    let limits = ResourceLimits {
        wall_timeout: Duration::from_millis(400),
        max_rss_bytes: Some(256 * 1024 * 1024),
        ..ResourceLimits::default()
    };

    let run = run_isolated(base.path(), &key, &limits, &mut cmd).expect("run");
    assert!(
        matches!(run.outcome, RunOutcome::TimedOut { .. }),
        "expected timeout, got {:?}",
        run.outcome
    );
    assert!(run.cleanup.direct_reaped);
    assert!(run.cleanup.group_signaled);
    assert!(run.cleanup.group_empty);
    assert!(run.cleanup.workspace_removed);
    assert!(!run.workspace_path.exists());

    if let Ok(text) = fs::read_to_string(&pid_file)
        && let Ok(desc_pid) = text.trim().parse::<u32>()
    {
        assert!(!pid_alive(desc_pid), "descendant {desc_pid} must be dead");
    }
}

#[cfg(unix)]
#[test]
fn normal_exit_cleans_up_orphaned_descendant_in_group() {
    let base = tempfile::tempdir().expect("base tempdir");
    let sidecar = tempfile::tempdir().expect("sidecar tempdir");
    let pid_file = sidecar.path().join("orphan.pid");
    let key = JobKey::new("control/orphan-descendant", "clif-jit", 0);
    let mut cmd = helper_command("spawn_orphan_and_exit");
    cmd.env("TEST_PID_FILE", &pid_file);
    let limits = ResourceLimits {
        wall_timeout: Duration::from_secs(5),
        max_rss_bytes: Some(256 * 1024 * 1024),
        ..ResourceLimits::default()
    };

    let run = run_isolated(base.path(), &key, &limits, &mut cmd).expect("run");
    assert_eq!(run.outcome, RunOutcome::Exited { code: 0 });
    assert!(run.cleanup.direct_reaped);
    assert!(run.cleanup.group_signaled);
    assert!(run.cleanup.group_empty);
    assert!(run.cleanup.workspace_removed);

    let desc_pid: u32 = fs::read_to_string(&pid_file)
        .expect("orphan pid file")
        .trim()
        .parse()
        .expect("orphan pid");
    assert!(
        !pid_alive(desc_pid),
        "orphan descendant {desc_pid} must be killed"
    );
}

#[cfg(unix)]
#[test]
fn output_file_limit_stops_child_and_descendant_writes() {
    let base = tempfile::tempdir().expect("base tempdir");
    let sidecar = tempfile::tempdir().expect("sidecar tempdir");
    let cap = 64 * 1024_u64;

    for (label, mode) in [
        ("direct-child", "write_beyond_limit"),
        ("descendant", "spawn_write_descendant"),
    ] {
        let target = sidecar.path().join(format!("{label}.bin"));
        let key = JobKey::new(format!("control/fsize-{label}"), "clif-jit", 0);
        let mut cmd = helper_command(mode);
        cmd.env("TEST_WRITE_PATH", &target)
            .env("TEST_WRITE_KB", "256");
        let limits = ResourceLimits {
            wall_timeout: Duration::from_secs(5),
            max_file_bytes: Some(cap),
            max_rss_bytes: Some(256 * 1024 * 1024),
            ..ResourceLimits::default()
        };

        let run = run_isolated(base.path(), &key, &limits, &mut cmd).expect("run");
        assert!(
            run.controls.output_file_limit.is_applied(),
            "RLIMIT_FSIZE should apply for {label}"
        );
        assert!(
            !matches!(run.outcome, RunOutcome::Exited { code: 0 }),
            "{label} must fail when exceeding RLIMIT_FSIZE, got {:?}",
            run.outcome
        );
        let written = fs::metadata(&target).map_or(0, |m| m.len());
        assert!(
            written <= cap,
            "{label} wrote {written} bytes past cap {cap}"
        );
        assert!(run.cleanup.workspace_removed);
        assert!(run.cleanup.group_empty);
    }
}

#[cfg(unix)]
#[test]
fn memory_watchdog_terminates_child_and_descendant_allocations() {
    let base = tempfile::tempdir().expect("base tempdir");
    let sidecar = tempfile::tempdir().expect("sidecar tempdir");

    // Direct child allocation exceeds 20 MiB watchdog while staying bounded at 48 MiB.
    let key = JobKey::new("control/rss-child", "clif-jit", 0);
    let mut cmd = helper_command("alloc_and_hold");
    cmd.env("TEST_ALLOC_MB", "48");
    let limits = ResourceLimits {
        wall_timeout: Duration::from_secs(5),
        max_rss_bytes: Some(20 * 1024 * 1024),
        rss_poll_interval: Duration::from_millis(20),
        ..ResourceLimits::default()
    };
    let run = run_isolated(base.path(), &key, &limits, &mut cmd).expect("rss child run");
    assert!(run.controls.memory_watchdog.is_applied());
    assert!(run.peak_rss_bytes.is_some_and(|b| b > 20 * 1024 * 1024));
    assert!(
        matches!(run.outcome, RunOutcome::MemoryLimitExceeded { .. }),
        "expected MemoryLimitExceeded for child, got {:?}",
        run.outcome
    );
    assert!(run.cleanup.group_empty);
    assert!(run.cleanup.workspace_removed);

    // Descendant allocation pushes total group RSS past 28 MiB while parent stays tiny.
    let pid_file = sidecar.path().join("alloc_desc.pid");
    let desc_key = JobKey::new("control/rss-descendant", "clif-jit", 0);
    let mut desc_cmd = helper_command("spawn_alloc_descendant");
    desc_cmd
        .env("TEST_PID_FILE", &pid_file)
        .env("TEST_ALLOC_MB", "56");
    let desc_limits = ResourceLimits {
        wall_timeout: Duration::from_secs(5),
        max_rss_bytes: Some(28 * 1024 * 1024),
        rss_poll_interval: Duration::from_millis(20),
        ..ResourceLimits::default()
    };
    let desc_run =
        run_isolated(base.path(), &desc_key, &desc_limits, &mut desc_cmd).expect("rss desc run");
    assert!(desc_run.controls.memory_watchdog.is_applied());
    assert!(
        matches!(desc_run.outcome, RunOutcome::MemoryLimitExceeded { .. }),
        "expected MemoryLimitExceeded for descendant, got {:?}",
        desc_run.outcome
    );
    assert!(desc_run.cleanup.group_empty);
    assert!(desc_run.cleanup.workspace_removed);
    if let Ok(text) = fs::read_to_string(&pid_file)
        && let Ok(desc_pid) = text.trim().parse::<u32>()
    {
        assert!(
            !pid_alive(desc_pid),
            "alloc descendant {desc_pid} must be dead"
        );
    }
}

#[test]
fn stream_capture_truncates_large_output_without_deadlocking() {
    let base = tempfile::tempdir().expect("base tempdir");
    let key = JobKey::new("control/flood-streams", "clif-jit", 0);
    let mut cmd = helper_command("flood_streams");
    let limits = ResourceLimits {
        wall_timeout: Duration::from_secs(5),
        max_stdout_bytes: 4096,
        max_stderr_bytes: 2048,
        max_rss_bytes: Some(256 * 1024 * 1024),
        ..ResourceLimits::default()
    };

    let run = run_isolated(base.path(), &key, &limits, &mut cmd).expect("flood run");
    assert_eq!(run.outcome, RunOutcome::Exited { code: 0 });
    assert_eq!(run.stdout.len(), 4096);
    assert!(run.stdout_truncated);
    assert_eq!(run.stderr.len(), 2048);
    assert!(run.stderr_truncated);
    assert!(run.cleanup.workspace_removed);
}

#[test]
fn unavailable_controls_are_reported_cleanly() {
    let mut report = ControlReport::default();
    report.address_space_limit = ControlStatus::unavailable("RLIMIT_AS unsupported");
    report.memory_watchdog = ControlStatus::unavailable("no rss sampler");
    let unavailable = report.unavailable_controls();
    assert_eq!(
        unavailable,
        vec![
            ("address_space_limit", "RLIMIT_AS unsupported"),
            ("memory_watchdog", "no rss sampler"),
        ]
    );

    // Verify failure-pipe decoding preserves exact (tag, errno) tuples.
    let mut raw = Vec::new();
    raw.push(TAG_AS);
    raw.extend_from_slice(&22_i32.to_le_bytes());
    raw.push(TAG_NOFILE);
    raw.extend_from_slice(&1_i32.to_le_bytes());
    assert_eq!(
        decode_rlimit_failures(&raw),
        vec![(TAG_AS, 22), (TAG_NOFILE, 1)]
    );

    // Verify Linux /proc parser and POSIX ps RSS parser helpers.
    assert_eq!(
        parse_linux_stat_pgrp("1234 (weird (proc) name) S 100 4567 4567 0 -1"),
        Some(4567)
    );
    assert_eq!(
        parse_linux_status_vm_rss_kib("Name:\tfoo\nVmRSS:\t  12345 kB\n"),
        Some(12345)
    );
    assert_eq!(parse_ps_rss_kib("  1024\n2048\n\n"), 3072);

    // On Unix, requesting an impossible RLIMIT_NOFILE above the hard limit reports Unavailable
    // via the pre_exec O_CLOEXEC error pipe instead of crashing or silently claiming Applied.
    #[cfg(unix)]
    {
        let base = tempfile::tempdir().expect("base tempdir");
        let key = JobKey::new("control/unavailable-rlimit", "clif-jit", 0);
        let mut cmd = helper_command("healthy_neighbor");
        cmd.env("TEST_LABEL", "still-runs");
        let limits = ResourceLimits {
            wall_timeout: Duration::from_secs(5),
            max_open_files: Some(u64::MAX - 1),
            max_address_space_bytes: Some(128 * 1024 * 1024),
            max_rss_bytes: Some(256 * 1024 * 1024),
            ..ResourceLimits::default()
        };
        let run = run_isolated(base.path(), &key, &limits, &mut cmd).expect("run");
        assert!(
            run.controls.open_files_limit.is_unavailable(),
            "impossible RLIMIT_NOFILE must report Unavailable, got {:?}",
            run.controls.open_files_limit
        );
        assert!(
            run.controls
                .unavailable_controls()
                .iter()
                .any(|(name, _)| *name == "open_files_limit")
        );
        assert!(run.cleanup.workspace_removed);
    }
}

#[cfg(unix)]
#[test]
fn failing_controls_do_not_affect_concurrent_healthy_neighbors() {
    let base = tempfile::tempdir().expect("base tempdir");
    let sidecar = tempfile::tempdir().expect("sidecar tempdir");
    let barrier = Arc::new(Barrier::new(6));
    let mut handles = Vec::new();

    // Job 0: timeout with descendant.
    {
        let b = base.path().to_path_buf();
        let p = sidecar.path().join("wave_timeout.pid");
        let gate = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let mut cmd = helper_command("spawn_sleep_and_wait");
            cmd.env("TEST_PID_FILE", &p);
            let limits = ResourceLimits {
                wall_timeout: Duration::from_millis(350),
                max_rss_bytes: Some(256 * 1024 * 1024),
                ..ResourceLimits::default()
            };
            gate.wait();
            let run = run_isolated(
                &b,
                &JobKey::new("wave/timeout", "clif-jit", 0),
                &limits,
                &mut cmd,
            )
            .expect("timeout run");
            assert!(matches!(run.outcome, RunOutcome::TimedOut { .. }));
            assert!(run.cleanup.group_empty);
            assert!(run.cleanup.workspace_removed);
        }));
    }

    // Job 1: bounded memory overrun.
    {
        let b = base.path().to_path_buf();
        let gate = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let mut cmd = helper_command("alloc_and_hold");
            cmd.env("TEST_ALLOC_MB", "48");
            let limits = ResourceLimits {
                wall_timeout: Duration::from_secs(5),
                max_rss_bytes: Some(20 * 1024 * 1024),
                rss_poll_interval: Duration::from_millis(20),
                ..ResourceLimits::default()
            };
            gate.wait();
            let run = run_isolated(
                &b,
                &JobKey::new("wave/rss", "clif-jit", 0),
                &limits,
                &mut cmd,
            )
            .expect("rss run");
            assert!(matches!(
                run.outcome,
                RunOutcome::MemoryLimitExceeded { .. }
            ));
            assert!(run.cleanup.group_empty);
            assert!(run.cleanup.workspace_removed);
        }));
    }

    // Job 2: bounded file-size overrun.
    {
        let b = base.path().to_path_buf();
        let target = sidecar.path().join("wave_fsize.bin");
        let gate = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let mut cmd = helper_command("write_beyond_limit");
            cmd.env("TEST_WRITE_PATH", &target)
                .env("TEST_WRITE_KB", "256");
            let limits = ResourceLimits {
                wall_timeout: Duration::from_secs(5),
                max_file_bytes: Some(32 * 1024),
                max_rss_bytes: Some(256 * 1024 * 1024),
                ..ResourceLimits::default()
            };
            gate.wait();
            let run = run_isolated(
                &b,
                &JobKey::new("wave/fsize", "clif-jit", 0),
                &limits,
                &mut cmd,
            )
            .expect("fsize run");
            assert!(!matches!(run.outcome, RunOutcome::Exited { code: 0 }));
            assert!(fs::metadata(&target).map_or(0, |m| m.len()) <= 32 * 1024);
            assert!(run.cleanup.workspace_removed);
        }));
    }

    // Jobs 3..5: healthy neighbors must complete untouched with exact output.
    for i in 0..3_u64 {
        let b = base.path().to_path_buf();
        let gate = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let label = format!("neighbor-{i}");
            let mut cmd = helper_command("healthy_neighbor");
            cmd.env("TEST_LABEL", &label);
            let limits = ResourceLimits {
                wall_timeout: Duration::from_secs(5),
                max_rss_bytes: Some(256 * 1024 * 1024),
                ..ResourceLimits::default()
            };
            gate.wait();
            let run = run_isolated(
                &b,
                &JobKey::new("wave/healthy", "clif-jit", i),
                &limits,
                &mut cmd,
            )
            .expect("neighbor run");
            assert_eq!(run.outcome, RunOutcome::Exited { code: 0 });
            assert_eq!(extract_helper_value(&run.stdout), label);
            assert!(run.cleanup.workspace_removed);
            assert!(run.cleanup.group_empty);
        }));
    }

    for handle in handles {
        handle.join().expect("wave thread");
    }
}
