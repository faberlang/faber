use super::super::isolation::{self, JobKey, ResourceLimits, RunOutcome};
use super::super::shared;
use super::super::supervisor::{CapturedStreams, StreamPolicy};
use super::*;
use std::io::{self, Write};
#[cfg(unix)]
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

/// Self-contained pure-`std` helper binary compiled into a `TempDir` so child `stdout` (fd 1)
/// and `stderr` (fd 2) carry zero libtest runner banners.
#[cfg(unix)]
struct HelperBin {
    _dir: tempfile::TempDir,
    exe: PathBuf,
}

#[cfg(unix)]
const HELPER_SOURCE: &str = r#"
use std::io::{self, Read, Write};
use std::os::unix::io::FromRawFd;
use std::os::unix::net::UnixStream;
use std::thread;
use std::time::Duration;

const BOUNDARY_LEN: usize = 40;

fn read_u32_le(r: &mut impl Read) -> Option<u32> {
    let mut buf = [0_u8; 4];
    match r.read_exact(&mut buf) {
        Ok(()) => Some(u32::from_le_bytes(buf)),
        Err(_) => None,
    }
}

fn read_boundary(r: &mut impl Read) -> [u8; BOUNDARY_LEN] {
    let mut buf = [0_u8; BOUNDARY_LEN];
    r.read_exact(&mut buf).expect("read boundary");
    buf
}

fn read_exact_vec(r: &mut impl Read) -> Vec<u8> {
    let len = read_u32_le(r).expect("read len") as usize;
    let mut buf = vec![0_u8; len];
    r.read_exact(&mut buf).expect("read payload");
    buf
}

fn pattern_bytes(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add((i % 251) as u8))
        .collect()
}

fn write_patterned(w: &mut impl Write, seed: u8, total: usize) {
    let mut written = 0;
    let mut block = vec![0_u8; 8192.min(total.max(1))];
    while written < total {
        let n = (total - written).min(block.len());
        for (idx, byte) in block[..n].iter_mut().enumerate() {
            *byte = seed.wrapping_add(((written + idx) % 251) as u8);
        }
        w.write_all(&block[..n]).expect("write patterned");
        written += n;
    }
}

fn decode_hex(hex: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(hex.len() / 2);
    let raw = hex.as_bytes();
    let mut i = 0;
    while i + 1 < raw.len() {
        let pair = std::str::from_utf8(&raw[i..i + 2]).expect("hex utf8");
        out.push(u8::from_str_radix(pair, 16).expect("hex byte"));
        i += 2;
    }
    out
}

fn run_resident() {
    let raw_fd: i32 = std::env::var("FABER_CONTROL_FD")
        .expect("FABER_CONTROL_FD")
        .parse()
        .expect("valid control fd");
    let mut control = unsafe { UnixStream::from_raw_fd(raw_fd) };
    while let Some(op) = read_u32_le(&mut control) {
        if op == 0 {
            break;
        }
        let boundary = read_boundary(&mut control);
        let arg1 = read_u32_le(&mut control).expect("arg1");
        let arg2 = read_u32_le(&mut control).expect("arg2");
        let payload = read_exact_vec(&mut control);
        let mut stdout = io::stdout().lock();
        let mut stderr = io::stderr().lock();
        match op {
            1 => {
                let out_seed = payload.first().copied().unwrap_or(b'O');
                let err_seed = payload.get(1).copied().unwrap_or(b'E');
                write_patterned(&mut stdout, out_seed, arg1 as usize);
                write_patterned(&mut stderr, err_seed, arg2 as usize);
                stdout.flush().expect("flush stdout");
                stderr.flush().expect("flush stderr");
                stdout.write_all(&boundary).expect("out boundary");
                stderr.write_all(&boundary).expect("err boundary");
                stdout.flush().expect("flush out boundary");
                stderr.flush().expect("flush err boundary");
                control.write_all(&1_u32.to_le_bytes()).expect("write ack");
                control.flush().expect("flush ack");
            }
            2 => {
                let rounds = arg1 as usize;
                let chunk_len = arg2 as usize;
                for r in 0..rounds {
                    let out_chunk = pattern_bytes(b'A'.wrapping_add(r as u8), chunk_len);
                    let err_chunk = pattern_bytes(b'a'.wrapping_add(r as u8), chunk_len);
                    stdout.write_all(&out_chunk).expect("interleaved out");
                    stdout.flush().expect("flush interleaved out");
                    stderr.write_all(&err_chunk).expect("interleaved err");
                    stderr.flush().expect("flush interleaved err");
                }
                stdout.write_all(&boundary).expect("out boundary");
                stderr.write_all(&boundary).expect("err boundary");
                stdout.flush().expect("flush out boundary");
                stderr.flush().expect("flush err boundary");
                control.write_all(&2_u32.to_le_bytes()).expect("write ack");
                control.flush().expect("flush ack");
            }
            3 => {
                let split = (arg1 as usize).min(payload.len());
                stdout.write_all(&payload[..split]).expect("exact out");
                stderr.write_all(&payload[split..]).expect("exact err");
                stdout.flush().expect("flush exact out");
                stderr.flush().expect("flush exact err");
                stdout.write_all(&boundary).expect("out boundary");
                stderr.write_all(&boundary).expect("err boundary");
                stdout.flush().expect("flush out boundary");
                stderr.flush().expect("flush err boundary");
                control.write_all(&3_u32.to_le_bytes()).expect("write ack");
                control.flush().expect("flush ack");
            }
            4 => {
                stdout.write_all(&payload).expect("partial out");
                stderr.write_all(b"early-err\x1eFBR").expect("partial err");
                stdout.flush().expect("flush partial out");
                stderr.flush().expect("flush partial err");
                std::process::exit(arg1 as i32);
            }
            5 => {
                if !payload.is_empty() {
                    stdout.write_all(&payload).expect("stall partial out");
                } else {
                    write_patterned(&mut stdout, b'T', arg1 as usize);
                }
                write_patterned(&mut stderr, b't', arg2 as usize);
                stdout.flush().expect("flush stall out");
                stderr.flush().expect("flush stall err");
                thread::sleep(Duration::from_secs(10));
            }
            6 => {
                stdout.write_all(&payload).expect("stray case out");
                stdout.write_all(&boundary).expect("out boundary");
                stdout.write_all(b"STRAY_AFTER_BOUNDARY").expect("stray");
                stdout.flush().expect("flush stray out");
                stderr.write_all(&boundary).expect("err boundary");
                stderr.flush().expect("flush err boundary");
                control.write_all(&6_u32.to_le_bytes()).expect("write ack");
                control.flush().expect("flush ack");
            }
            7 => {
                stdout.write_all(&payload).expect("ok before idle stray");
                stdout.write_all(&boundary).expect("out boundary");
                stderr.write_all(&boundary).expect("err boundary");
                stdout.flush().expect("flush out");
                stderr.flush().expect("flush err");
                control.write_all(&7_u32.to_le_bytes()).expect("write ack");
                control.flush().expect("flush ack");
                let _ = read_u32_le(&mut control);
                stdout.write_all(b"LATE_POLLUTION").expect("late pollution");
                stdout.flush().expect("flush late pollution");
            }
            _ => panic!("unknown op {op}"),
        }
    }
}

fn main() {
    let mode = std::env::args().nth(1).expect("mode arg");
    match mode.as_str() {
        "resident" => run_resident(),
        "small_echo" => {
            let out_hex = std::env::var("TEST_OUT_BYTES").unwrap_or_default();
            let err_hex = std::env::var("TEST_ERR_BYTES").unwrap_or_default();
            let mut stdout = io::stdout().lock();
            let mut stderr = io::stderr().lock();
            stdout.write_all(&decode_hex(&out_hex)).expect("write stdout");
            stderr.write_all(&decode_hex(&err_hex)).expect("write stderr");
            stdout.flush().expect("flush stdout");
            stderr.flush().expect("flush stderr");
        }
        "flood_both" => {
            let out_len: usize = std::env::var("TEST_OUT_LEN")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(256 * 1024);
            let err_len: usize = std::env::var("TEST_ERR_LEN")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(256 * 1024);
            let mut stdout = io::stdout().lock();
            let mut stderr = io::stderr().lock();
            write_patterned(&mut stdout, b'O', out_len);
            write_patterned(&mut stderr, b'E', err_len);
            stdout.flush().expect("flush stdout");
            stderr.flush().expect("flush stderr");
        }
        other => panic!("unknown mode: {other}"),
    }
}
"#;

#[cfg(unix)]
impl HelperBin {
    fn build() -> Self {
        let dir = tempfile::tempdir().expect("helper tempdir");
        let src = dir.path().join("helper.rs");
        let exe = dir.path().join("helper");
        std::fs::write(&src, HELPER_SOURCE).expect("write helper source");
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let output = Command::new(rustc)
            .args(["--edition", "2024", "-o"])
            .arg(&exe)
            .arg(&src)
            .output()
            .expect("invoke rustc for stream drain test helper");
        assert!(
            output.status.success(),
            "failed to compile stream drain helper: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        Self { _dir: dir, exe }
    }

    fn command(&self, mode: &str) -> Command {
        let mut cmd = Command::new(&self.exe);
        cmd.arg(mode);
        cmd
    }
}

#[cfg(unix)]
fn read_u32_le(r: &mut impl Read) -> Option<u32> {
    let mut buf = [0_u8; 4];
    match r.read_exact(&mut buf) {
        Ok(()) => Some(u32::from_le_bytes(buf)),
        Err(_) => None,
    }
}

#[cfg(unix)]
fn send_case_cmd(
    control: &mut std::os::unix::net::UnixStream,
    op: u32,
    boundary: &StreamBoundary,
    arg1: u32,
    arg2: u32,
    payload: &[u8],
) {
    control.write_all(&op.to_le_bytes()).expect("write op");
    control
        .write_all(boundary.as_bytes())
        .expect("write boundary");
    control.write_all(&arg1.to_le_bytes()).expect("write arg1");
    control.write_all(&arg2.to_le_bytes()).expect("write arg2");
    control
        .write_all(&(payload.len() as u32).to_le_bytes())
        .expect("write payload len");
    control.write_all(payload).expect("write payload");
    control.flush().expect("flush control");
}

#[cfg(unix)]
fn recv_case_ack(control: &mut std::os::unix::net::UnixStream) -> u32 {
    read_u32_le(control).expect("read ack")
}

#[cfg(unix)]
fn finish_streams_and_kill(channels: &mut ResidentChannels) {
    let pid = channels.child.id();
    isolation::kill_process_group(pid);
    drop(channels.child.kill());
    drop(channels.child.wait());
    let deadline = Instant::now() + Duration::from_secs(2);
    let _ = channels.streams.join_bounded(deadline);
}

#[cfg(unix)]
fn pattern_bytes(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add((i % 251) as u8))
        .collect()
}

#[cfg(unix)]
fn encode_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

#[test]
fn bounded_stream_buffer_tracks_exact_overflow_and_resets_cleanly() {
    let mut zero = BoundedStreamBuffer::new(0);
    zero.append(b"abcdef");
    let cap = zero.finish();
    assert_eq!(cap.captured_bytes(), 0);
    assert_eq!(cap.discarded_bytes, 6);
    assert_eq!(cap.total_bytes(), 6);
    assert!(cap.truncated);
    assert_eq!(
        cap.describe_overflow("stdout").as_deref(),
        Some("stdout overflow: captured 0 of 6 bytes (6 discarded, limit 0)")
    );

    let mut exact = BoundedStreamBuffer::new(4);
    exact.append(b"1234");
    let cap = exact.finish();
    assert_eq!(cap.bytes, b"1234");
    assert_eq!(cap.discarded_bytes, 0);
    assert!(!cap.truncated);
    assert_eq!(cap.describe_overflow("stdout"), None);

    exact.append(b"abc");
    exact.append(b"de");
    exact.append(b"fgh");
    let cap = exact.finish();
    assert_eq!(cap.bytes, b"abcd");
    assert_eq!(cap.discarded_bytes, 4);
    assert_eq!(cap.total_bytes(), 8);
    assert!(cap.truncated);
    assert!(
        cap.describe_overflow("stderr")
            .expect("overflow msg")
            .contains("4 discarded, limit 4")
    );

    // After finish(), the buffer is cleanly reset for the next case.
    let next = exact.finish();
    assert!(next.bytes.is_empty());
    assert_eq!(next.discarded_bytes, 0);
    assert!(!next.truncated);
}

#[test]
fn stream_pair_drain_handles_eintr_without_data_loss() {
    struct EintrReader {
        steps: Vec<Result<Vec<u8>, ErrorKind>>,
        index: usize,
    }

    impl Read for EintrReader {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.index >= self.steps.len() {
                return Ok(0);
            }
            let step = &self.steps[self.index];
            self.index += 1;
            match step {
                Ok(data) => {
                    buf[..data.len()].copy_from_slice(data);
                    Ok(data.len())
                }
                Err(kind) => Err(io::Error::new(*kind, "simulated")),
            }
        }
    }

    let out = EintrReader {
        steps: vec![
            Err(ErrorKind::Interrupted),
            Ok(b"hello ".to_vec()),
            Err(ErrorKind::Interrupted),
            Ok(b"world".to_vec()),
        ],
        index: 0,
    };
    let err = EintrReader {
        steps: vec![
            Ok(b"err-".to_vec()),
            Err(ErrorKind::Interrupted),
            Ok(b"ok".to_vec()),
        ],
        index: 0,
    };
    let drain = StreamPairDrain::spawn(Some(out), Some(err), 1024, 1024);
    let captured = drain.finish(Instant::now() + Duration::from_secs(2));
    assert!(captured.stdout_drained);
    assert!(captured.stderr_drained);
    assert_eq!(captured.stdout.bytes, b"hello world");
    assert_eq!(captured.stderr.bytes, b"err-ok");
    assert!(captured.overflow_reports().is_empty());
}

#[test]
fn resident_boundary_handles_one_byte_chunks_and_partial_prefixes() {
    struct OneBytePipe {
        rx: mpsc::Receiver<Vec<u8>>,
        pending: Vec<u8>,
        offset: usize,
    }

    impl Read for OneBytePipe {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            while self.offset >= self.pending.len() {
                match self.rx.recv() {
                    Ok(chunk) if chunk.is_empty() => return Ok(0),
                    Ok(chunk) => {
                        self.pending = chunk;
                        self.offset = 0;
                    }
                    Err(_) => return Ok(0),
                }
            }
            buf[0] = self.pending[self.offset];
            self.offset += 1;
            Ok(1)
        }
    }

    let (tx, rx) = mpsc::channel();
    let stream = BoundedResidentStream::spawn(OneBytePipe {
        rx,
        pending: Vec::new(),
        offset: 0,
    });
    let boundary = StreamBoundary::new(7, 3);
    stream
        .begin_case(boundary, 4096)
        .expect("begin byte-split case");

    let mut payload = Vec::new();
    payload.extend_from_slice(b"before\x1e");
    payload.extend_from_slice(b"\x1eFBR");
    payload.extend_from_slice(b"\x1eFBREND\x00wrong");
    payload.extend_from_slice(&boundary.as_bytes()[..BOUNDARY_LEN - 1]);
    payload.extend_from_slice(b"X");
    payload.extend_from_slice(b"\x1e");

    tx.send(payload.clone()).expect("send payload");
    tx.send(boundary.as_bytes().to_vec())
        .expect("send boundary");

    match stream.finish_case(Instant::now() + Duration::from_secs(2)) {
        CaseDrainResult::Completed { capture, tainted } => {
            assert!(!tainted);
            assert_eq!(capture.bytes, payload);
            assert!(!capture.truncated);
            assert_eq!(capture.discarded_bytes, 0);
        }
        other => panic!("expected Completed, got {other:?}"),
    }

    drop(tx);
    let mut stream = stream;
    assert!(stream.join_bounded(Instant::now() + Duration::from_secs(2)));
}

#[test]
fn stream_pair_drain_finish_does_not_hang_on_open_descendant_pipe() {
    struct BlockingReader;
    impl Read for BlockingReader {
        fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
            thread::sleep(Duration::from_secs(5));
            Ok(0)
        }
    }

    let drain = StreamPairDrain::spawn(Some(BlockingReader), None::<BlockingReader>, 64, 64);
    let started = Instant::now();
    let captured = drain.finish(Instant::now() + Duration::from_millis(80));
    assert!(started.elapsed() < Duration::from_secs(2));
    assert!(!captured.stdout_drained);
    assert!(captured.stderr_drained);
}

#[cfg(unix)]
#[test]
fn resident_channels_large_writes_overflow_and_zero_leak_across_cases() {
    let helper = HelperBin::build();
    let mut channels =
        ResidentChannels::spawn(&mut helper.command("resident")).expect("spawn resident channels");

    // Case 0: writes 512 KiB on BOTH stdout and stderr (> pipe buffers, > capture caps).
    let b0 = StreamBoundary::new(0, 1);
    channels
        .streams
        .begin_case(b0, 4096, 2048)
        .expect("begin case 0");
    let big_len = 512 * 1024;
    send_case_cmd(
        &mut channels.control,
        1,
        &b0,
        big_len,
        big_len,
        &[b'O', b'E'],
    );
    assert_eq!(recv_case_ack(&mut channels.control), 1);
    let res0 = channels
        .streams
        .finish_case(Instant::now() + Duration::from_secs(5));
    assert!(res0.is_clean_for_reuse());
    assert_eq!(res0.stdout.capture().bytes, pattern_bytes(b'O', 4096));
    assert_eq!(
        res0.stdout.capture().discarded_bytes,
        (big_len - 4096) as u64
    );
    assert!(res0.stdout.capture().truncated);
    assert_eq!(res0.stderr.capture().bytes, pattern_bytes(b'E', 2048));
    assert_eq!(
        res0.stderr.capture().discarded_bytes,
        (big_len - 2048) as u64
    );
    assert!(res0.stderr.capture().truncated);
    let reports = res0.overflow_reports();
    assert_eq!(reports.len(), 2);
    assert!(reports[0].starts_with("stdout overflow:"));
    assert!(reports[1].starts_with("stderr overflow:"));

    // Case 1: small exact case immediately following overflow on the SAME resident worker.
    let b1 = StreamBoundary::new(1, 1);
    channels
        .streams
        .begin_case(b1, 4096, 4096)
        .expect("begin case 1");
    let mut payload1 = b"clean-out".to_vec();
    payload1.extend_from_slice(b"clean-err");
    send_case_cmd(&mut channels.control, 3, &b1, 9, 0, &payload1);
    assert_eq!(recv_case_ack(&mut channels.control), 3);
    let res1 = channels
        .streams
        .finish_case(Instant::now() + Duration::from_secs(5));
    assert!(res1.is_clean_for_reuse());
    assert_eq!(res1.stdout.capture().bytes, b"clean-out");
    assert_eq!(res1.stderr.capture().bytes, b"clean-err");
    assert!(!res1.stdout.capture().truncated);
    assert!(!res1.stderr.capture().truncated);
    assert_eq!(res1.stdout.capture().discarded_bytes, 0);
    assert_eq!(res1.stderr.capture().discarded_bytes, 0);
    assert!(res1.overflow_reports().is_empty());

    // Case 2: full capture larger than both pipe buffers (256 KiB stdout + 256 KiB stderr).
    let b2 = StreamBoundary::new(2, 1);
    let full_len = 256 * 1024;
    channels
        .streams
        .begin_case(b2, full_len, full_len)
        .expect("begin case 2");
    send_case_cmd(
        &mut channels.control,
        1,
        &b2,
        full_len as u32,
        full_len as u32,
        &[b'P', b'Q'],
    );
    assert_eq!(recv_case_ack(&mut channels.control), 1);
    let res2 = channels
        .streams
        .finish_case(Instant::now() + Duration::from_secs(5));
    assert!(res2.is_clean_for_reuse());
    assert_eq!(res2.stdout.capture().bytes, pattern_bytes(b'P', full_len));
    assert_eq!(res2.stderr.capture().bytes, pattern_bytes(b'Q', full_len));
    assert!(res2.overflow_reports().is_empty());

    // Case 3: strictly empty output after 512 KiB of captured data.
    let b3 = StreamBoundary::new(3, 1);
    channels
        .streams
        .begin_case(b3, 4096, 4096)
        .expect("begin case 3");
    send_case_cmd(&mut channels.control, 3, &b3, 0, 0, &[]);
    assert_eq!(recv_case_ack(&mut channels.control), 3);
    let res3 = channels
        .streams
        .finish_case(Instant::now() + Duration::from_secs(5));
    assert!(res3.is_clean_for_reuse());
    assert!(res3.stdout.capture().bytes.is_empty());
    assert!(res3.stderr.capture().bytes.is_empty());

    channels
        .control
        .write_all(&0_u32.to_le_bytes())
        .expect("shutdown cmd");
    let _ = channels.child.wait();
    let (out_j, err_j) = channels
        .streams
        .join_bounded(Instant::now() + Duration::from_secs(2));
    assert!(out_j && err_j);
}

#[cfg(unix)]
#[test]
fn resident_channels_interleaved_stdout_and_stderr_preserve_exact_order() {
    let helper = HelperBin::build();
    let mut channels =
        ResidentChannels::spawn(&mut helper.command("resident")).expect("spawn resident channels");

    let rounds = 32_u32;
    let chunk_len = 8_192_u32; // 256 KiB per stream, exceeding pipe buffers on both streams
    let total = (rounds * chunk_len) as usize;
    let mut want_out = Vec::with_capacity(total);
    let mut want_err = Vec::with_capacity(total);
    for r in 0..rounds {
        want_out.extend_from_slice(&pattern_bytes(
            b'A'.wrapping_add(r as u8),
            chunk_len as usize,
        ));
        want_err.extend_from_slice(&pattern_bytes(
            b'a'.wrapping_add(r as u8),
            chunk_len as usize,
        ));
    }

    let boundary = StreamBoundary::new(10, 1);
    channels
        .streams
        .begin_case(boundary, total, total)
        .expect("begin interleaved");
    send_case_cmd(&mut channels.control, 2, &boundary, rounds, chunk_len, &[]);
    assert_eq!(recv_case_ack(&mut channels.control), 2);
    let res = channels
        .streams
        .finish_case(Instant::now() + Duration::from_secs(5));
    assert!(res.is_clean_for_reuse());
    assert_eq!(res.stdout.capture().bytes, want_out);
    assert_eq!(res.stderr.capture().bytes, want_err);
    assert!(res.overflow_reports().is_empty());

    channels
        .control
        .write_all(&0_u32.to_le_bytes())
        .expect("shutdown cmd");
    let _ = channels.child.wait();
    let (out_j, err_j) = channels
        .streams
        .join_bounded(Instant::now() + Duration::from_secs(2));
    assert!(out_j && err_j);
}

#[cfg(unix)]
#[test]
fn resident_channels_small_outputs_match_ordinary_runner_byte_for_byte() {
    let helper = HelperBin::build();
    let cases: &[(&[u8], &[u8])] = &[
        (b"", b""),
        (b"hello\n", b""),
        (b"no-trailing-newline", b"warn: one\n"),
        (b"\x00binary\x1eFBR\x1e\xff", b"err\x00\x1eFBREND\x00ok"),
    ];

    let mut channels =
        ResidentChannels::spawn(&mut helper.command("resident")).expect("spawn resident");

    for (idx, (want_out, want_err)) in cases.iter().enumerate() {
        // Ordinary runner baseline (`Command::output` and `shared::run_bounded`).
        let ordinary = helper
            .command("small_echo")
            .env("TEST_OUT_BYTES", encode_hex(want_out))
            .env("TEST_ERR_BYTES", encode_hex(want_err))
            .output()
            .expect("ordinary output");
        let bounded = shared::run_bounded(
            helper
                .command("small_echo")
                .env("TEST_OUT_BYTES", encode_hex(want_out))
                .env("TEST_ERR_BYTES", encode_hex(want_err)),
            Stdio::null(),
            Duration::from_secs(5),
        )
        .unwrap_or_else(|error| {
            panic!(
                "shared run_bounded failed: {}",
                error.describe("small_echo")
            )
        });

        // Resident channel run.
        let boundary = StreamBoundary::new(idx, 1);
        channels
            .streams
            .begin_case(boundary, 4096, 4096)
            .expect("begin small case");
        let mut combined = want_out.to_vec();
        combined.extend_from_slice(want_err);
        send_case_cmd(
            &mut channels.control,
            3,
            &boundary,
            want_out.len() as u32,
            0,
            &combined,
        );
        assert_eq!(recv_case_ack(&mut channels.control), 3);
        let res = channels
            .streams
            .finish_case(Instant::now() + Duration::from_secs(5));
        assert!(res.is_clean_for_reuse());
        assert_eq!(res.stdout.capture().bytes, ordinary.stdout);
        assert_eq!(res.stderr.capture().bytes, ordinary.stderr);
        assert_eq!(res.stdout.capture().bytes, bounded.stdout);
        assert_eq!(res.stderr.capture().bytes, bounded.stderr);
        assert_eq!(res.stdout.capture().bytes, *want_out);
        assert_eq!(res.stderr.capture().bytes, *want_err);
    }

    channels
        .control
        .write_all(&0_u32.to_le_bytes())
        .expect("shutdown cmd");
    let _ = channels.child.wait();
    let (out_j, err_j) = channels
        .streams
        .join_bounded(Instant::now() + Duration::from_secs(2));
    assert!(out_j && err_j);
}

#[cfg(unix)]
#[test]
fn resident_channels_early_exit_preserves_partial_and_blocks_reuse() {
    let helper = HelperBin::build();
    let mut channels =
        ResidentChannels::spawn(&mut helper.command("resident")).expect("spawn resident");

    let boundary = StreamBoundary::new(20, 1);
    channels
        .streams
        .begin_case(boundary, 4096, 4096)
        .expect("begin early exit");
    let partial = b"early-out\x1eFBREND";
    send_case_cmd(&mut channels.control, 4, &boundary, 42, 0, partial);

    let res = channels
        .streams
        .finish_case(Instant::now() + Duration::from_secs(5));
    assert!(!res.is_clean_for_reuse());
    match res.stdout {
        CaseDrainResult::Closed { capture, .. } => assert_eq!(capture.bytes, partial),
        other => panic!("expected stdout Closed, got {other:?}"),
    }
    match res.stderr {
        CaseDrainResult::Closed { capture, .. } => assert_eq!(capture.bytes, b"early-err\x1eFBR"),
        other => panic!("expected stderr Closed, got {other:?}"),
    }
    assert!(matches!(
        channels
            .streams
            .begin_case(StreamBoundary::new(21, 1), 64, 64),
        Err(StreamChannelError::Closed(_))
    ));
    let status = channels.child.wait().expect("wait exited child");
    assert_eq!(status.code(), Some(42));
    let (out_j, err_j) = channels
        .streams
        .join_bounded(Instant::now() + Duration::from_secs(2));
    assert!(out_j && err_j);

    // Replacement worker starts completely clean with zero leakage from the crashed case.
    let mut replacement = ResidentChannels::spawn(&mut helper.command("resident"))
        .expect("spawn replacement resident");
    let b_next = StreamBoundary::new(21, 1);
    replacement
        .streams
        .begin_case(b_next, 4096, 4096)
        .expect("begin next");
    send_case_cmd(&mut replacement.control, 3, &b_next, 2, 0, b"ok!!");
    assert_eq!(recv_case_ack(&mut replacement.control), 3);
    let next_res = replacement
        .streams
        .finish_case(Instant::now() + Duration::from_secs(5));
    assert!(next_res.is_clean_for_reuse());
    assert_eq!(next_res.stdout.capture().bytes, b"ok");
    assert_eq!(next_res.stderr.capture().bytes, b"!!");
    finish_streams_and_kill(&mut replacement);
}

#[cfg(unix)]
#[test]
fn resident_channels_timed_out_writer_drains_concurrently_and_taints_channel() {
    let helper = HelperBin::build();

    // Sub-case A: short partial output including a partial boundary prefix, then hang.
    let mut channels =
        ResidentChannels::spawn(&mut helper.command("resident")).expect("spawn stalled resident");
    let boundary = StreamBoundary::new(30, 1);
    channels
        .streams
        .begin_case(boundary, 4096, 4096)
        .expect("begin stall A");
    send_case_cmd(&mut channels.control, 5, &boundary, 0, 5, b"stuck\x1eFBR");
    let started = Instant::now();
    let res = channels
        .streams
        .finish_case(Instant::now() + Duration::from_millis(200));
    assert!(started.elapsed() < Duration::from_secs(2));
    assert!(!res.is_clean_for_reuse());
    assert!(channels.streams.is_tainted());
    match res.stdout {
        CaseDrainResult::TimedOut { capture } => assert_eq!(capture.bytes, b"stuck\x1eFBR"),
        other => panic!("expected stdout TimedOut, got {other:?}"),
    }
    match res.stderr {
        CaseDrainResult::TimedOut { capture } => assert_eq!(capture.bytes, pattern_bytes(b't', 5)),
        other => panic!("expected stderr TimedOut, got {other:?}"),
    }
    assert!(matches!(
        channels
            .streams
            .begin_case(StreamBoundary::new(31, 1), 64, 64),
        Err(StreamChannelError::Tainted)
    ));
    finish_streams_and_kill(&mut channels);

    // Sub-case B: writer exceeds pipe buffers and capture cap, then stalls.
    let mut flood_stall = ResidentChannels::spawn(&mut helper.command("resident"))
        .expect("spawn flood stall resident");
    let b_flood = StreamBoundary::new(32, 1);
    flood_stall
        .streams
        .begin_case(b_flood, 1024, 512)
        .expect("begin stall B");
    send_case_cmd(&mut flood_stall.control, 5, &b_flood, 262_144, 262_144, &[]);
    let res_b = flood_stall
        .streams
        .finish_case(Instant::now() + Duration::from_millis(250));
    assert!(!res_b.is_clean_for_reuse());
    assert_eq!(res_b.stdout.capture().bytes, pattern_bytes(b'T', 1024));
    assert!(res_b.stdout.capture().truncated);
    assert!(res_b.stdout.capture().discarded_bytes > 0);
    assert_eq!(res_b.stderr.capture().bytes, pattern_bytes(b't', 512));
    assert!(res_b.stderr.capture().truncated);
    assert!(res_b.stderr.capture().discarded_bytes > 0);
    assert_eq!(res_b.overflow_reports().len(), 2);
    finish_streams_and_kill(&mut flood_stall);
}

#[cfg(unix)]
#[test]
fn resident_channels_post_boundary_stray_bytes_taint_channel_and_block_next_case() {
    let helper = HelperBin::build();

    // Same-chunk stray bytes immediately after boundary.
    let mut channels =
        ResidentChannels::spawn(&mut helper.command("resident")).expect("spawn stray resident");
    let b1 = StreamBoundary::new(40, 1);
    channels
        .streams
        .begin_case(b1, 4096, 4096)
        .expect("begin stray");
    send_case_cmd(&mut channels.control, 6, &b1, 0, 0, b"good-bytes");
    assert_eq!(recv_case_ack(&mut channels.control), 6);
    let res = channels
        .streams
        .finish_case(Instant::now() + Duration::from_secs(5));
    assert!(!res.is_clean_for_reuse());
    match res.stdout {
        CaseDrainResult::Completed { capture, tainted } => {
            assert_eq!(capture.bytes, b"good-bytes");
            assert!(tainted);
        }
        other => panic!("expected tainted Completed, got {other:?}"),
    }
    assert!(matches!(
        channels
            .streams
            .begin_case(StreamBoundary::new(41, 1), 64, 64),
        Err(StreamChannelError::Tainted)
    ));
    finish_streams_and_kill(&mut channels);

    // Late stray bytes emitted while Idle between cases.
    let mut late =
        ResidentChannels::spawn(&mut helper.command("resident")).expect("spawn late stray");
    let b2 = StreamBoundary::new(42, 1);
    late.streams
        .begin_case(b2, 4096, 4096)
        .expect("begin clean before idle stray");
    send_case_cmd(&mut late.control, 7, &b2, 0, 0, b"first-case");
    assert_eq!(recv_case_ack(&mut late.control), 7);
    let first = late
        .streams
        .finish_case(Instant::now() + Duration::from_secs(5));
    assert!(first.is_clean_for_reuse());
    assert_eq!(first.stdout.capture().bytes, b"first-case");
    late.control
        .write_all(&1_u32.to_le_bytes())
        .expect("trigger");
    let deadline = Instant::now() + Duration::from_secs(2);
    while !late.streams.is_tainted() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    assert!(late.streams.is_tainted());
    assert!(matches!(
        late.streams.begin_case(StreamBoundary::new(43, 1), 64, 64),
        Err(StreamChannelError::Tainted)
    ));
    finish_streams_and_kill(&mut late);
}

#[cfg(unix)]
#[test]
fn isolation_and_supervisor_streams_report_explicit_overflow_counts() {
    let helper = HelperBin::build();
    let base = tempfile::tempdir().expect("base tempdir");
    let key = JobKey::new("stream-drain/flood", "clif-jit", 0);
    let mut cmd = helper.command("flood_both");
    cmd.env("TEST_OUT_LEN", "262144")
        .env("TEST_ERR_LEN", "262144");
    let limits = ResourceLimits {
        wall_timeout: Duration::from_secs(5),
        max_stdout_bytes: 4096,
        max_stderr_bytes: 2048,
        max_rss_bytes: Some(256 * 1024 * 1024),
        ..ResourceLimits::default()
    };

    let run = isolation::run_isolated(base.path(), &key, &limits, &mut cmd).expect("isolated run");
    assert_eq!(run.outcome, RunOutcome::Exited { code: 0 });
    assert_eq!(run.stdout.len(), 4096);
    assert_eq!(run.stderr.len(), 2048);
    assert!(run.stdout_truncated);
    assert!(run.stderr_truncated);
    assert_eq!(run.stdout_discarded_bytes, (262_144 - 4096) as u64);
    assert_eq!(run.stderr_discarded_bytes, (262_144 - 2048) as u64);
    let iso_reports = run.overflow_reports();
    assert_eq!(iso_reports.len(), 2);
    assert!(iso_reports[0].contains("258048 discarded"));
    assert!(iso_reports[1].contains("260096 discarded"));

    let streams = CapturedStreams {
        stdout: run.stdout,
        stderr: run.stderr,
        stdout_truncated: run.stdout_truncated,
        stderr_truncated: run.stderr_truncated,
        stdout_discarded_bytes: run.stdout_discarded_bytes,
        stderr_discarded_bytes: run.stderr_discarded_bytes,
    };
    let sup_reports = streams.overflow_reports(StreamPolicy {
        max_stdout_bytes: 4096,
        max_stderr_bytes: 2048,
    });
    assert_eq!(sup_reports, iso_reports);
}
