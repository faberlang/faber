#[cfg(unix)]
use super::super::supervisor::{
    JobSpec, ProcessWorkerBackend, ProcessWorkerConfig, ResidentSupervisor, StreamPolicy,
    SupervisorConfig, TerminalStatus,
};
#[cfg(unix)]
use std::path::PathBuf;
#[cfg(unix)]
use std::process::Command;
#[cfg(unix)]
use std::time::Duration;

#[cfg(unix)]
const FWR1_HELPER_SOURCE: &str = r#"
use std::io::{self, Read, Write};
use std::os::unix::io::FromRawFd;
use std::os::unix::net::UnixStream;

const MAGIC: &[u8; 4] = b"FWR1";

fn read_frame(r: &mut impl Read) -> Option<String> {
    let mut hdr = [0_u8; 8];
    let mut filled = 0;
    while filled < 8 {
        match r.read(&mut hdr[filled..]) {
            Ok(0) if filled == 0 => return None,
            Ok(0) => panic!("truncated header"),
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => panic!("read header: {e}"),
        }
    }
    assert_eq!(&hdr[..4], MAGIC, "bad magic");
    let len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    let mut body = vec![0_u8; len];
    r.read_exact(&mut body).expect("read frame body");
    Some(String::from_utf8(body).expect("utf8 json"))
}

fn write_frame(w: &mut impl Write, json: &str) {
    let bytes = json.as_bytes();
    w.write_all(MAGIC).expect("write magic");
    w.write_all(&(bytes.len() as u32).to_le_bytes())
        .expect("write len");
    w.write_all(bytes).expect("write body");
    w.flush().expect("flush frame");
}

fn json_str_field<'a>(json: &'a str, key: &str) -> &'a str {
    let pat = format!("\"{key}\":\"");
    let start = json.find(&pat).expect("str key") + pat.len();
    let end = json[start..].find('"').expect("str end") + start;
    &json[start..end]
}

fn json_u64_field(json: &str, key: &str) -> u64 {
    let pat = format!("\"{key}\":");
    let start = json.find(&pat).expect("u64 key") + pat.len();
    let end = json[start..]
        .find(|c: char| !c.is_ascii_digit())
        .map_or(json.len(), |off| start + off);
    json[start..end].parse().expect("u64 value")
}

fn json_u8_array_field(json: &str, key: &str) -> Vec<u8> {
    let pat = format!("\"{key}\":[");
    let start = json.find(&pat).expect("array key") + pat.len();
    let end = json[start..].find(']').expect("array end") + start;
    let body = json[start..end].trim();
    if body.is_empty() {
        return Vec::new();
    }
    body.split(',')
        .map(|s| s.trim().parse::<u8>().expect("u8 element"))
        .collect()
}

fn write_pattern(w: &mut impl Write, seed: u8, total: usize) {
    let mut written = 0;
    let mut block = vec![0_u8; 8192.min(total.max(1))];
    while written < total {
        let n = (total - written).min(block.len());
        for (i, b) in block[..n].iter_mut().enumerate() {
            *b = seed.wrapping_add(((written + i) % 251) as u8);
        }
        w.write_all(&block[..n]).expect("write pattern");
        written += n;
    }
}

fn main() {
    let raw_fd: i32 = std::env::var("FABER_CONTROL_FD")
        .expect("FABER_CONTROL_FD")
        .parse()
        .expect("valid fd");
    let mut control = unsafe { UnixStream::from_raw_fd(raw_fd) };
    while let Some(frame) = read_frame(&mut control) {
        if json_str_field(&frame, "type") == "shutdown" {
            break;
        }
        let report_index = json_u64_field(&frame, "report_index");
        let case_id = json_str_field(&frame, "case_id");
        let target = json_str_field(&frame, "target");
        let attempt = json_u64_field(&frame, "attempt");
        let worker_generation = json_u64_field(&frame, "worker_generation");
        let boundary = json_u8_array_field(&frame, "stream_boundary");
        let payload = json_u8_array_field(&frame, "payload");
        let mode = payload.first().copied().unwrap_or(0);

        let mut stdout = io::stdout().lock();
        let mut stderr = io::stderr().lock();
        match mode {
            // Mode 1: write 512 KiB stdout and 512 KiB stderr (> pipe buffers & capture caps).
            1 => {
                write_pattern(&mut stdout, b'O', 512 * 1024);
                write_pattern(&mut stderr, b'E', 512 * 1024);
                stdout.flush().expect("flush out");
                stderr.flush().expect("flush err");
                stdout.write_all(&boundary).expect("out boundary");
                stderr.write_all(&boundary).expect("err boundary");
            }
            // Mode 2: exact small payload (split at index 1..).
            2 => {
                stdout.write_all(&payload[1..]).expect("small out");
                stderr.write_all(b"small-err").expect("small err");
                stdout.flush().expect("flush out");
                stderr.flush().expect("flush err");
                stdout.write_all(&boundary).expect("out boundary");
                stderr.write_all(&boundary).expect("err boundary");
            }
            // Mode 3: emit boundary followed immediately by stray bytes to trigger taint & replace.
            3 => {
                stdout.write_all(&payload[1..]).expect("stray case out");
                stdout.flush().expect("flush out");
                stdout.write_all(&boundary).expect("out boundary");
                stdout.write_all(b"POLLUTED_TAIL").expect("stray bytes");
                stderr.write_all(&boundary).expect("err boundary");
            }
            _ => panic!("unknown mode {mode}"),
        }
        stdout.flush().expect("flush out boundary");
        stderr.flush().expect("flush err boundary");

        let reply = format!(
            "{{\"type\":\"completed\",\"protocol_version\":1,\"report_index\":{report_index},\"case_id\":\"{case_id}\",\"target\":\"{target}\",\"attempt\":{attempt},\"worker_generation\":{worker_generation},\"exit_code\":0,\"stdout\":[],\"stderr\":[],\"stdout_truncated\":false,\"stderr_truncated\":false,\"released\":true}}"
        );
        write_frame(&mut control, &reply);
    }
}
"#;

#[cfg(unix)]
fn build_fwr1_helper() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("helper tempdir");
    let src = dir.path().join("fwr1_worker.rs");
    let exe = dir.path().join("fwr1_worker");
    std::fs::write(&src, FWR1_HELPER_SOURCE).expect("write helper");
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let out = Command::new(rustc)
        .args(["--edition", "2024", "-o"])
        .arg(&exe)
        .arg(&src)
        .output()
        .expect("compile fwr1 helper");
    assert!(
        out.status.success(),
        "rustc failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    (dir, exe)
}

#[cfg(unix)]
fn pattern(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add((i % 251) as u8))
        .collect()
}

#[cfg(unix)]
#[test]
fn process_worker_backend_independent_channels_drains_oversized_output_across_consecutive_cases() {
    let (_dir, exe) = build_fwr1_helper();
    let policy = StreamPolicy {
        max_stdout_bytes: 4096,
        max_stderr_bytes: 2048,
    };
    let backend = ProcessWorkerBackend::new(ProcessWorkerConfig {
        program: exe,
        args: Vec::new(),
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
            case_id: "stray-after-boundary".to_owned(),
            target: "clif-jit".to_owned(),
            attempt: 1,
            fingerprint: None,
            timeout: Duration::from_secs(5),
            workspace_dir: None,
            payload: [b"\x03".as_slice(), b"pre-stray"].concat(),
        },
        JobSpec {
            report_index: 3,
            case_id: "fresh-after-taint".to_owned(),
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
    assert_eq!(stats.completed, 4);
    assert_eq!(stats.traps, 0);
    assert_eq!(stats.timeouts, 0);
    assert_eq!(
        stats.workers_replaced, 1,
        "stray post-boundary output must replace the worker before case 3"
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
        TerminalStatus::Completed(out) => {
            assert_eq!(out.streams.stdout, b"pre-stray");
            assert!(out.streams.stderr.is_empty());
        }
        other => panic!("expected case 2 Completed, got {other:?}"),
    }

    match &results[3].status {
        TerminalStatus::Completed(out) => {
            assert_eq!(out.streams.stdout, b"clean-replacement");
            assert_eq!(out.streams.stderr, b"small-err");
        }
        other => panic!("expected case 3 Completed, got {other:?}"),
    }
}
