#[cfg(unix)]
use super::super::supervisor::{
    ControlRequest, ControlResponse, DEFAULT_MAX_FRAME_BYTES, JobSpec, PROTOCOL_VERSION,
    ProcessWorkerBackend, ProcessWorkerConfig, ResidentSupervisor, StreamPolicy, SupervisorConfig,
    TerminalStatus, WorkerFailure, encode_frame, read_frame,
};
#[cfg(unix)]
use super::stream_drain_test::recv_case_pipes_for_test;
#[cfg(unix)]
use super::*;
#[cfg(unix)]
use std::io::Write;
#[cfg(unix)]
use std::os::unix::io::{AsRawFd, FromRawFd};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
#[cfg(unix)]
use std::time::Duration;

#[cfg(unix)]
const WORKER_FILTER: &str =
    "commands::corpus::stream_drain::stream_drain_backend_test::fwr1_worker_entrypoint";

#[cfg(unix)]
fn pattern(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add((i % 251) as u8))
        .collect()
}

/// Self-invoked `FWR1` worker communicating strictly over `FABER_CONTROL_FD` and per-case
/// `SCM_RIGHTS` `(stdout, stderr)` pipes (`ResidentChannels` routes fd 1/2 to `/dev/null`, so
/// libtest runner output never enters any case pipe).
#[cfg(unix)]
#[test]
fn fwr1_worker_entrypoint() {
    let Ok(raw_fd_str) = std::env::var(CONTROL_FD_ENV) else {
        return;
    };
    let raw_fd: i32 = raw_fd_str.parse().expect("valid control fd");
    // SAFETY: `ResidentChannels::spawn` cleared `FD_CLOEXEC` solely on this UnixStream descriptor.
    let mut control = unsafe { UnixStream::from_raw_fd(raw_fd) };
    let mut control_write = control.try_clone().expect("clone control");
    let mut delayed_threads = Vec::new();

    while let Ok((mut case_out, mut case_err)) = recv_case_pipes_for_test(control.as_raw_fd()) {
        let Ok(Some(req)) = read_frame::<_, ControlRequest>(&mut control, DEFAULT_MAX_FRAME_BYTES)
        else {
            break;
        };
        let ControlRequest::Run {
            report_index,
            case_id,
            target,
            attempt,
            worker_generation,
            payload,
            ..
        } = req
        else {
            break;
        };

        let mode = payload.first().copied().unwrap_or(0);
        match mode {
            // Mode 1: oversized writes exceeding both OS pipe buffers and capture caps.
            1 => {
                let big = 512 * 1024;
                let t_out = thread::spawn(move || {
                    let _ = case_out.write_all(&pattern(b'O', big));
                });
                let t_err = thread::spawn(move || {
                    let _ = case_err.write_all(&pattern(b'E', big));
                });
                let _ = t_out.join();
                let _ = t_err.join();
            }
            // Mode 2: exact small payload (stdout = payload[1..], stderr = "small-err").
            2 => {
                let _ = case_out.write_all(&payload[1..]);
                let _ = case_err.write_all(b"small-err");
                drop(case_out);
                drop(case_err);
            }
            // Mode 3: keep `case_out` open past drain grace, then write delayed bytes after the
            // supervisor has moved on to replace the worker and run the next case.
            3 => {
                let _ = case_out.write_all(&payload[1..]);
                let _ = case_out.flush();
                drop(case_err);
                delayed_threads.push(thread::spawn(move || {
                    thread::sleep(Duration::from_millis(700));
                    let _ = case_out.write_all(b"DELAYED_FROM_CASE_2");
                }));
            }
            _ => panic!("unknown worker mode {mode}"),
        }

        let reply = ControlResponse::Completed {
            protocol_version: PROTOCOL_VERSION,
            report_index,
            case_id,
            target,
            attempt,
            worker_generation,
            exit_code: 0,
            stdout: Vec::new(),
            stderr: Vec::new(),
            stdout_truncated: false,
            stderr_truncated: false,
            released: true,
        };
        if let Ok(frame) = encode_frame(&reply, DEFAULT_MAX_FRAME_BYTES) {
            let _ = control_write
                .write_all(&frame)
                .and_then(|()| control_write.flush());
        }
    }
    for handle in delayed_threads {
        let _ = handle.join();
    }
}

#[cfg(unix)]
#[test]
fn process_worker_backend_independent_channels_drains_oversized_and_rejects_unquiesced_writers() {
    let exe = std::env::current_exe().expect("current test binary");
    let policy = StreamPolicy {
        max_stdout_bytes: 4096,
        max_stderr_bytes: 2048,
    };
    let backend = ProcessWorkerBackend::new(ProcessWorkerConfig {
        program: exe,
        args: vec![
            "--exact".to_owned(),
            WORKER_FILTER.to_owned(),
            "--nocapture".to_owned(),
        ],
        max_frame_bytes: 1024 * 1024,
        streams: policy,
    })
    .with_independent_channels();
    let cfg = SupervisorConfig {
        max_workers: 1,
        max_pending: 2,
        max_window: 4,
        streams: policy,
        ..SupervisorConfig::single_threaded_fork_safe()
    };
    let mut supervisor = ResidentSupervisor::new(cfg, backend).expect("create supervisor");
    let jobs = vec![
        JobSpec {
            report_index: 0,
            case_id: "oversized-flood".to_owned(),
            target: "clif-jit".to_owned(),
            attempt: 1,
            fingerprint: None,
            timeout: Duration::from_secs(5),
            workspace_dir: None,
            payload: vec![1],
        },
        JobSpec {
            report_index: 1,
            case_id: "small-after-flood".to_owned(),
            target: "clif-jit".to_owned(),
            attempt: 1,
            fingerprint: None,
            timeout: Duration::from_secs(5),
            workspace_dir: None,
            payload: [b"\x02".as_slice(), b"clean-after-flood"].concat(),
        },
        JobSpec {
            report_index: 2,
            case_id: "unquiesced-writer".to_owned(),
            target: "clif-jit".to_owned(),
            attempt: 1,
            fingerprint: None,
            timeout: Duration::from_secs(5),
            workspace_dir: None,
            payload: [b"\x03".as_slice(), b"pre-delay"].concat(),
        },
        JobSpec {
            report_index: 3,
            case_id: "clean-after-replace".to_owned(),
            target: "clif-jit".to_owned(),
            attempt: 1,
            fingerprint: None,
            timeout: Duration::from_secs(5),
            workspace_dir: None,
            payload: [b"\x02".as_slice(), b"clean-replacement"].concat(),
        },
    ];

    let mut results = Vec::new();
    let stats = supervisor
        .run(jobs, &mut |res| results.push(res))
        .expect("run supervised independent-channel backend");

    assert_eq!(stats.emitted, 4);
    assert_eq!(stats.completed, 3);
    assert_eq!(stats.traps, 1);
    assert_eq!(stats.timeouts, 0);
    assert_eq!(
        stats.workers_replaced, 1,
        "unquiesced writer holding case 2 pipe open must force worker replacement"
    );

    // Case 0 and Case 1 ran on the same resident worker generation (no leak after 512 KiB flood).
    let gen0 = results[0].worker_generation;
    assert_eq!(results[1].worker_generation, gen0);
    assert_eq!(results[2].worker_generation, gen0);
    assert_ne!(results[3].worker_generation, gen0);

    match &results[0].status {
        TerminalStatus::Completed(out) => {
            assert_eq!(out.streams.stdout, pattern(b'O', 4096));
            assert_eq!(out.streams.stderr, pattern(b'E', 2048));
            assert!(out.streams.stdout_truncated);
            assert!(out.streams.stderr_truncated);
            assert_eq!(
                out.streams.stdout_discarded_bytes,
                (512 * 1024 - 4096) as u64
            );
            assert_eq!(
                out.streams.stderr_discarded_bytes,
                (512 * 1024 - 2048) as u64
            );
            assert_eq!(out.streams.overflow_reports(policy).len(), 2);
        }
        other => panic!("expected case 0 Completed, got {other:?}"),
    }

    match &results[1].status {
        TerminalStatus::Completed(out) => {
            assert_eq!(out.streams.stdout, b"clean-after-flood");
            assert_eq!(out.streams.stderr, b"small-err");
            assert!(!out.streams.stdout_truncated);
            assert!(!out.streams.stderr_truncated);
            assert_eq!(out.streams.stdout_discarded_bytes, 0);
            assert_eq!(out.streams.stderr_discarded_bytes, 0);
        }
        other => panic!("expected case 1 Completed, got {other:?}"),
    }

    match &results[2].status {
        TerminalStatus::Failed(WorkerFailure::Trap { detail, .. }) => {
            assert!(
                detail.contains("unquiesced"),
                "expected unquiesced detail, got {detail:?}"
            );
        }
        other => panic!("expected case 2 Trap(unquiesced), got {other:?}"),
    }

    match &results[3].status {
        TerminalStatus::Completed(out) => {
            assert_eq!(out.streams.stdout, b"clean-replacement");
            assert_eq!(out.streams.stderr, b"small-err");
        }
        other => panic!("expected case 3 Completed, got {other:?}"),
    }
}
