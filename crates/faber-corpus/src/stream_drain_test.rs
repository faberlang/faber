use super::super::isolation::{self, JobKey, ResourceLimits, RunOutcome};
use super::super::shared;
use super::super::supervisor::{CapturedStreams, StreamPolicy};
use super::*;
use std::io::{self, Write};
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(unix)]
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Duration;

#[cfg(unix)]
struct HelperBin {
    _dir: tempfile::TempDir,
    exe: PathBuf,
}

#[cfg(unix)]
fn build_plain_helper() -> HelperBin {
    let source = r#"
use std::io::{self, Write};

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

fn main() {
    let mode = std::env::args().nth(1).expect("mode arg");
    match mode.as_str() {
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
    let dir = tempfile::tempdir().expect("helper tempdir");
    let src = dir.path().join("plain_helper.rs");
    let exe = dir.path().join("plain_helper");
    std::fs::write(&src, source).expect("write helper source");
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let output = Command::new(rustc)
        .args(["--edition", "2024", "-o"])
        .arg(&exe)
        .arg(&src)
        .output()
        .expect("invoke rustc for plain helper");
    assert!(
        output.status.success(),
        "failed to compile plain helper: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    HelperBin { _dir: dir, exe }
}

#[cfg(unix)]
impl HelperBin {
    fn command(&self, mode: &str) -> Command {
        let mut cmd = Command::new(&self.exe);
        cmd.arg(mode);
        cmd
    }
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

/// Receive a pair of `(stdout, stderr)` write descriptors transferred via `SCM_RIGHTS`.
#[cfg(unix)]
pub(super) fn recv_case_pipes_for_test(
    control_fd: std::os::unix::io::RawFd,
) -> io::Result<(std::fs::File, std::fs::File)> {
    use std::os::unix::io::FromRawFd;

    let mut tag = [0_u8; FD_TRANSFER_TAG.len()];
    let mut iov = libc::iovec {
        iov_base: tag.as_mut_ptr().cast(),
        iov_len: tag.len(),
    };
    let mut cmsg_buf = CmsgBuffer { bytes: [0_u8; 64] };
    // SAFETY: zeroed `msghdr` populated with valid stack buffers for `recvmsg`.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = unsafe { cmsg_buf.bytes.as_mut_ptr().cast() };
    msg.msg_controllen = 64 as _;

    let received = loop {
        // SAFETY: `control_fd` is a valid connected UnixStream.
        let rc = unsafe { libc::recvmsg(control_fd, &mut msg, 0) };
        if rc >= 0 {
            break rc;
        }
        let error = io::Error::last_os_error();
        if error.kind() != ErrorKind::Interrupted {
            return Err(error);
        }
    };
    if received != FD_TRANSFER_TAG.len() as isize || tag != FD_TRANSFER_TAG {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "missing FD transfer tag",
        ));
    }

    let mut fds: Option<[libc::c_int; 2]> = None;
    // SAFETY: walking `cmsghdr` entries populated by `recvmsg`.
    unsafe {
        let mut cmsg = libc::CMSG_FIRSTHDR(&msg);
        while !cmsg.is_null() {
            if (*cmsg).cmsg_level == libc::SOL_SOCKET && (*cmsg).cmsg_type == libc::SCM_RIGHTS {
                let mut pair = [0 as libc::c_int; 2];
                std::ptr::copy_nonoverlapping(
                    libc::CMSG_DATA(cmsg),
                    pair.as_mut_ptr().cast::<u8>(),
                    std::mem::size_of_val(&pair),
                );
                fds = Some(pair);
            }
            cmsg = libc::CMSG_NXTHDR(&msg, cmsg);
        }
    }
    let [out_fd, err_fd] =
        fds.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing SCM_RIGHTS fds"))?;
    // SAFETY: `recvmsg` transferred ownership of both valid descriptors to this process.
    Ok(unsafe {
        (
            std::fs::File::from_raw_fd(out_fd),
            std::fs::File::from_raw_fd(err_fd),
        )
    })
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
    assert!(captured.is_clean_eof());
    assert_eq!(captured.stdout.bytes, b"hello world");
    assert_eq!(captured.stderr.bytes, b"err-ok");
    assert!(captured.overflow_reports().is_empty());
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
    assert!(!captured.is_clean_eof());
}

#[cfg(unix)]
#[test]
fn per_case_scm_rights_pipes_isolate_overflow_interleaving_early_exit_and_delayed_writers() {
    let (parent_sock, worker_sock) = std::os::unix::net::UnixStream::pair().expect("socketpair");
    let tracker = ResidentCaseTracker::new();

    // Case 0: writes 512 KiB on BOTH stdout and stderr (> pipe buffers, > capture caps).
    let w0 = tracker.begin_case(4096, 2048).expect("begin case 0");
    send_case_pipes(parent_sock.as_raw_fd(), w0).expect("send case 0 pipes");
    let (mut out0, mut err0) = recv_case_pipes_for_test(worker_sock.as_raw_fd()).expect("recv 0");
    let t_out = thread::spawn(move || {
        out0.write_all(&pattern_bytes(b'O', 512 * 1024))
            .expect("write big out");
    });
    let t_err = thread::spawn(move || {
        err0.write_all(&pattern_bytes(b'E', 512 * 1024))
            .expect("write big err");
    });
    t_out.join().expect("join out0");
    t_err.join().expect("join err0");
    let res0 = tracker
        .finish_case(Instant::now() + Duration::from_secs(5))
        .expect("finish case 0");
    assert!(res0.is_clean_eof());
    assert_eq!(res0.stdout.bytes, pattern_bytes(b'O', 4096));
    assert_eq!(res0.stdout.discarded_bytes, (512 * 1024 - 4096) as u64);
    assert!(res0.stdout.truncated);
    assert_eq!(res0.stderr.bytes, pattern_bytes(b'E', 2048));
    assert_eq!(res0.stderr.discarded_bytes, (512 * 1024 - 2048) as u64);
    assert!(res0.stderr.truncated);
    assert_eq!(res0.overflow_reports().len(), 2);

    // Case 1: interleaved 256 KiB stdout + 256 KiB stderr full capture on fresh pipes.
    let total = 256 * 1024;
    let w1 = tracker.begin_case(total, total).expect("begin case 1");
    send_case_pipes(parent_sock.as_raw_fd(), w1).expect("send case 1 pipes");
    let (mut out1, mut err1) = recv_case_pipes_for_test(worker_sock.as_raw_fd()).expect("recv 1");
    let mut want_out = Vec::with_capacity(total);
    let mut want_err = Vec::with_capacity(total);
    for r in 0..32_u8 {
        let co = pattern_bytes(b'A'.wrapping_add(r), 8192);
        let ce = pattern_bytes(b'a'.wrapping_add(r), 8192);
        want_out.extend_from_slice(&co);
        want_err.extend_from_slice(&ce);
    }
    let worker_interleave = {
        let want_out = want_out.clone();
        let want_err = want_err.clone();
        thread::spawn(move || {
            for r in 0..32 {
                let start = r * 8192;
                out1.write_all(&want_out[start..start + 8192])
                    .expect("interleaved out");
                err1.write_all(&want_err[start..start + 8192])
                    .expect("interleaved err");
            }
        })
    };
    worker_interleave.join().expect("join interleave");
    let res1 = tracker
        .finish_case(Instant::now() + Duration::from_secs(5))
        .expect("finish case 1");
    assert!(res1.is_clean_eof());
    assert_eq!(res1.stdout.bytes, want_out);
    assert_eq!(res1.stderr.bytes, want_err);
    assert!(res1.overflow_reports().is_empty());

    // Case 2: delayed writer holds Case 2's `out2` open past finish_case deadline AND writes
    // AFTER a fresh pipe for a subsequent case is created — verifying:
    //   (a) tracker detects non-EOF and refuses reuse (`CasePipeError::Unquiesced`), AND
    //   (b) delayed bytes land strictly on Case 2's own pipe, NEVER on Case 3's fresh pipe.
    let w2 = tracker.begin_case(4096, 4096).expect("begin case 2");
    send_case_pipes(parent_sock.as_raw_fd(), w2).expect("send case 2 pipes");
    let (mut out2, err2) = recv_case_pipes_for_test(worker_sock.as_raw_fd()).expect("recv 2");
    out2.write_all(b"case2-before").expect("case2 write");
    drop(err2);
    let res2 = tracker
        .finish_case(Instant::now() + Duration::from_millis(80))
        .expect("finish case 2");
    assert!(!res2.is_clean_eof());
    assert!(!res2.stdout_drained);
    assert!(res2.stderr_drained);
    assert_eq!(res2.stdout.bytes, b"case2-before");
    assert!(tracker.is_tainted());
    assert_eq!(
        tracker.begin_case(64, 64).err(),
        Some(CasePipeError::Unquiesced)
    );

    // Even if the delayed writer writes AFTER a fresh replacement worker starts Case 3:
    let replacement = ResidentCaseTracker::new();
    let w3 = replacement.begin_case(4096, 4096).expect("begin case 3");
    send_case_pipes(parent_sock.as_raw_fd(), w3).expect("send case 3 pipes");
    let (mut out3, mut err3) = recv_case_pipes_for_test(worker_sock.as_raw_fd()).expect("recv 3");
    out2.write_all(b"DELAYED_FROM_CASE_2")
        .expect("delayed write");
    drop(out2);
    out3.write_all(b"clean-case3-out").expect("case3 out");
    err3.write_all(b"clean-case3-err").expect("case3 err");
    drop(out3);
    drop(err3);
    let res3 = replacement
        .finish_case(Instant::now() + Duration::from_secs(2))
        .expect("finish case 3");
    assert!(res3.is_clean_eof());
    assert_eq!(res3.stdout.bytes, b"clean-case3-out");
    assert_eq!(res3.stderr.bytes, b"clean-case3-err");
}

#[cfg(unix)]
#[test]
fn small_outputs_match_ordinary_runner_byte_for_byte() {
    let helper = build_plain_helper();
    let cases: &[(&[u8], &[u8])] = &[
        (b"", b""),
        (b"hello\n", b""),
        (b"no-trailing-newline", b"warn: one\n"),
        (b"\x00binary\x1eFBR\x1e\xff", b"err\x00\x1eFBREND\x00ok"),
    ];

    for (want_out, want_err) in cases {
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
        .unwrap_or_else(|e| panic!("shared run_bounded failed: {}", e.describe("small_echo")));

        let mut child = helper
            .command("small_echo")
            .env("TEST_OUT_BYTES", encode_hex(want_out))
            .env("TEST_ERR_BYTES", encode_hex(want_err))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn small_echo");
        let drain = StreamPairDrain::spawn(child.stdout.take(), child.stderr.take(), 4096, 4096);
        let status = child.wait().expect("wait small_echo");
        assert!(status.success());
        let captured = drain.finish(Instant::now() + Duration::from_secs(2));
        assert!(captured.is_clean_eof());
        assert_eq!(captured.stdout.bytes, ordinary.stdout);
        assert_eq!(captured.stderr.bytes, ordinary.stderr);
        assert_eq!(captured.stdout.bytes, bounded.stdout);
        assert_eq!(captured.stderr.bytes, bounded.stderr);
        assert_eq!(captured.stdout.bytes, *want_out);
        assert_eq!(captured.stderr.bytes, *want_err);
    }
}

#[cfg(unix)]
#[test]
fn isolation_and_supervisor_streams_report_explicit_overflow_counts() {
    let helper = build_plain_helper();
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
