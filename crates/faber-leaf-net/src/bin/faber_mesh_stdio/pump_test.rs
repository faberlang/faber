//! Unit tests for the nonblocking bounded bidirectional byte-transparent stdio pump.

use super::pump::{PumpConfig, PumpOutcome, pump_fds};
use std::fs::File;
use std::io::{Read, Write};
use std::net::Shutdown;
use std::os::unix::io::{AsRawFd, FromRawFd};
use std::os::unix::net::UnixStream;
use std::thread;
use std::time::{Duration, Instant};

type TestResult = Result<(), String>;

fn make_pipe() -> Result<(File, File), String> {
    let mut fds = [0 as libc::c_int; 2];
    // SAFETY: `fds` is a valid writable 2-element array for `pipe(2)`.
    if unsafe { libc::pipe(fds.as_mut_ptr()) } < 0 {
        return Err(format!("pipe failed: {}", std::io::Error::last_os_error()));
    }
    // SAFETY: `fds[0]` and `fds[1]` are freshly opened pipe descriptors.
    let read_end = unsafe { File::from_raw_fd(fds[0]) };
    // SAFETY: `fds[1]` is owned exclusively here.
    let write_end = unsafe { File::from_raw_fd(fds[1]) };
    Ok((read_end, write_end))
}

fn deterministic_bytes(len: usize, seed: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut state = u32::from(seed)
        .wrapping_mul(1_103_515_245)
        .wrapping_add(12_345);
    for idx in 0..len {
        if idx < 256 {
            let Ok(byte) = u8::try_from(idx) else {
                break;
            };
            out.push(byte ^ seed);
        } else {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let shifted = (state >> 16) & 0xff;
            let Ok(byte) = u8::try_from(shifted) else {
                break;
            };
            out.push(byte);
        }
    }
    out
}

#[test]
fn byte_transparency_all_byte_values_and_ssh_escapes() -> TestResult {
    let (in_rd, mut in_wr) = make_pipe()?;
    let (mut out_rd, out_wr) = make_pipe()?;
    let (sock_pump, mut sock_peer) =
        UnixStream::pair().map_err(|err| format!("socketpair: {err}"))?;

    let mut c2s_expected = Vec::new();
    for b in 0u8..=255 {
        c2s_expected.push(b);
    }
    c2s_expected.extend_from_slice(b"\x00\x00\r~.\r~#\r~&invalid:\xff\xfe\x80\x00end");

    let mut s2c_expected = c2s_expected.clone();
    s2c_expected.reverse();

    let c2s_send = c2s_expected.clone();
    let s2c_send = s2c_expected.clone();

    let writer_handle = thread::spawn(move || -> TestResult {
        in_wr
            .write_all(&c2s_send)
            .map_err(|err| format!("stdin write: {err}"))?;
        drop(in_wr);
        Ok(())
    });

    let peer_handle = thread::spawn(move || -> TestResult {
        let mut sock_peer_wr = sock_peer
            .try_clone()
            .map_err(|err| format!("clone peer: {err}"))?;
        let s2c_writer = thread::spawn(move || -> TestResult {
            sock_peer_wr
                .write_all(&s2c_send)
                .map_err(|err| format!("peer write: {err}"))?;
            sock_peer_wr
                .shutdown(Shutdown::Write)
                .map_err(|err| format!("peer shutdown wr: {err}"))?;
            Ok(())
        });

        let mut received = Vec::new();
        sock_peer
            .read_to_end(&mut received)
            .map_err(|err| format!("peer read: {err}"))?;
        s2c_writer
            .join()
            .map_err(|_| "s2c writer panicked".to_owned())??;
        Ok(()).and_then(|()| {
            assert_eq!(received, c2s_expected);
            Ok(())
        })
    });

    let outcome = pump_fds(
        in_rd.as_raw_fd(),
        out_wr.as_raw_fd(),
        sock_pump.as_raw_fd(),
        PumpConfig {
            buffer_bytes: 128,
            shutdown_timeout: Duration::from_secs(2),
        },
    )
    .map_err(|err| format!("pump_fds: {err}"))?;
    assert_eq!(outcome, PumpOutcome::Completed);
    drop(in_rd);
    drop(out_wr);
    drop(sock_pump);

    let mut out_received = Vec::new();
    out_rd
        .read_to_end(&mut out_received)
        .map_err(|err| format!("stdout read: {err}"))?;

    writer_handle
        .join()
        .map_err(|_| "writer panicked".to_owned())??;
    peer_handle
        .join()
        .map_err(|_| "peer panicked".to_owned())??;

    assert_eq!(out_received, s2c_expected);
    Ok(())
}

#[test]
fn fragmented_stream_exceeding_buffer_with_backpressure_preserves_every_byte() -> TestResult {
    const BUF_CAP: usize = 32 * 1024;
    const PAYLOAD_LEN: usize = BUF_CAP * 8 + 777;

    let (in_rd, mut in_wr) = make_pipe()?;
    let (mut out_rd, out_wr) = make_pipe()?;
    let (sock_pump, mut sock_peer) =
        UnixStream::pair().map_err(|err| format!("socketpair: {err}"))?;

    let expected = deterministic_bytes(PAYLOAD_LEN, 0x5a);
    let send_data = expected.clone();

    let writer_handle = thread::spawn(move || -> TestResult {
        let chunks = [1usize, 7, 133, 4099, 17, 513];
        let mut offset = 0usize;
        let mut step = 0usize;
        while offset < send_data.len() {
            let chunk_len = chunks[step % chunks.len()].min(send_data.len() - offset);
            in_wr
                .write_all(&send_data[offset..offset + chunk_len])
                .map_err(|err| format!("fragmented write: {err}"))?;
            offset += chunk_len;
            step += 1;
            if step % 64 == 0 {
                thread::sleep(Duration::from_millis(1));
            }
        }
        drop(in_wr);
        Ok(())
    });

    let peer_handle = thread::spawn(move || -> TestResult {
        let mut received = Vec::with_capacity(PAYLOAD_LEN);
        let mut buf = [0u8; 257];
        let mut reads = 0usize;
        loop {
            let n = sock_peer
                .read(&mut buf)
                .map_err(|err| format!("slow peer read: {err}"))?;
            if n == 0 {
                break;
            }
            received.extend_from_slice(&buf[..n]);
            reads += 1;
            if reads % 80 == 0 {
                thread::sleep(Duration::from_millis(1));
            }
        }
        sock_peer
            .shutdown(Shutdown::Write)
            .map_err(|err| format!("peer shutdown wr: {err}"))?;
        assert_eq!(received.len(), expected.len());
        assert_eq!(received, expected);
        Ok(())
    });

    let outcome = pump_fds(
        in_rd.as_raw_fd(),
        out_wr.as_raw_fd(),
        sock_pump.as_raw_fd(),
        PumpConfig {
            buffer_bytes: BUF_CAP,
            shutdown_timeout: Duration::from_secs(2),
        },
    )
    .map_err(|err| format!("pump_fds: {err}"))?;
    assert_eq!(outcome, PumpOutcome::Completed);
    drop(in_rd);
    drop(out_wr);
    drop(sock_pump);

    let mut stdout_received = Vec::new();
    out_rd
        .read_to_end(&mut stdout_received)
        .map_err(|err| format!("stdout read: {err}"))?;
    assert!(stdout_received.is_empty());

    writer_handle
        .join()
        .map_err(|_| "writer panicked".to_owned())??;
    peer_handle
        .join()
        .map_err(|_| "peer panicked".to_owned())??;
    Ok(())
}

#[test]
fn concurrent_bidirectional_large_streams_avoid_deadlock() -> TestResult {
    const BUF_CAP: usize = 16 * 1024;
    const STREAM_LEN: usize = 256 * 1024 + 511;

    let (in_rd, mut in_wr) = make_pipe()?;
    let (mut out_rd, out_wr) = make_pipe()?;
    let (sock_pump, sock_peer) = UnixStream::pair().map_err(|err| format!("socketpair: {err}"))?;

    let c2s_expected = deterministic_bytes(STREAM_LEN, 0x33);
    let s2c_expected = deterministic_bytes(STREAM_LEN, 0xc7);

    let c2s_send = c2s_expected.clone();
    let s2c_send = s2c_expected.clone();

    let stdin_writer = thread::spawn(move || -> TestResult {
        in_wr
            .write_all(&c2s_send)
            .map_err(|err| format!("stdin write: {err}"))?;
        drop(in_wr);
        Ok(())
    });

    let mut sock_peer_rd = sock_peer;
    let mut sock_peer_wr = sock_peer_rd
        .try_clone()
        .map_err(|err| format!("clone peer: {err}"))?;

    let peer_writer = thread::spawn(move || -> TestResult {
        sock_peer_wr
            .write_all(&s2c_send)
            .map_err(|err| format!("peer write: {err}"))?;
        sock_peer_wr
            .shutdown(Shutdown::Write)
            .map_err(|err| format!("peer shutdown wr: {err}"))?;
        Ok(())
    });

    let peer_reader = thread::spawn(move || -> Result<Vec<u8>, String> {
        let mut buf = Vec::with_capacity(STREAM_LEN);
        sock_peer_rd
            .read_to_end(&mut buf)
            .map_err(|err| format!("peer read: {err}"))?;
        Ok(buf)
    });

    let stdout_reader = thread::spawn(move || -> Result<Vec<u8>, String> {
        let mut buf = Vec::with_capacity(STREAM_LEN);
        out_rd
            .read_to_end(&mut buf)
            .map_err(|err| format!("stdout read: {err}"))?;
        Ok(buf)
    });

    let outcome = pump_fds(
        in_rd.as_raw_fd(),
        out_wr.as_raw_fd(),
        sock_pump.as_raw_fd(),
        PumpConfig {
            buffer_bytes: BUF_CAP,
            shutdown_timeout: Duration::from_secs(3),
        },
    )
    .map_err(|err| format!("pump_fds: {err}"))?;
    assert_eq!(outcome, PumpOutcome::Completed);
    drop(in_rd);
    drop(out_wr);
    drop(sock_pump);

    stdin_writer
        .join()
        .map_err(|_| "stdin writer panicked".to_owned())??;
    peer_writer
        .join()
        .map_err(|_| "peer writer panicked".to_owned())??;
    let c2s_actual = peer_reader
        .join()
        .map_err(|_| "peer reader panicked".to_owned())??;
    let s2c_actual = stdout_reader
        .join()
        .map_err(|_| "stdout reader panicked".to_owned())??;

    assert_eq!(c2s_actual, c2s_expected);
    assert_eq!(s2c_actual, s2c_expected);
    Ok(())
}

#[test]
fn eof_half_close_drains_queued_stdin_and_delivers_final_server_response() -> TestResult {
    let (in_rd, mut in_wr) = make_pipe()?;
    let (mut out_rd, out_wr) = make_pipe()?;
    let (sock_pump, mut sock_peer) =
        UnixStream::pair().map_err(|err| format!("socketpair: {err}"))?;

    let req = deterministic_bytes(32 * 1024, 0x91);
    let resp = deterministic_bytes(16 * 1024, 0x19);

    in_wr
        .write_all(&req)
        .map_err(|err| format!("stdin write: {err}"))?;
    drop(in_wr);

    let resp_send = resp.clone();
    let peer_handle = thread::spawn(move || -> TestResult {
        // Delay briefly so stdin closes before peer drains the socket, forcing queued drain + SHUT_WR.
        thread::sleep(Duration::from_millis(40));
        let mut got_req = Vec::new();
        sock_peer
            .read_to_end(&mut got_req)
            .map_err(|err| format!("peer read: {err}"))?;
        assert_eq!(got_req, req);

        sock_peer
            .write_all(&resp_send)
            .map_err(|err| format!("peer write final response: {err}"))?;
        sock_peer
            .shutdown(Shutdown::Write)
            .map_err(|err| format!("peer shutdown: {err}"))?;
        Ok(())
    });

    let outcome = pump_fds(
        in_rd.as_raw_fd(),
        out_wr.as_raw_fd(),
        sock_pump.as_raw_fd(),
        PumpConfig {
            buffer_bytes: 64 * 1024,
            shutdown_timeout: Duration::from_secs(2),
        },
    )
    .map_err(|err| format!("pump_fds: {err}"))?;
    assert_eq!(outcome, PumpOutcome::Completed);
    drop(in_rd);
    drop(out_wr);
    drop(sock_pump);

    let mut got_resp = Vec::new();
    out_rd
        .read_to_end(&mut got_resp)
        .map_err(|err| format!("stdout read: {err}"))?;
    assert_eq!(got_resp, resp);

    peer_handle
        .join()
        .map_err(|_| "peer panicked".to_owned())??;
    Ok(())
}

#[test]
fn peer_disconnect_mid_stream_drains_and_exits_cleanly() -> TestResult {
    let (in_rd, mut in_wr) = make_pipe()?;
    let (mut out_rd, out_wr) = make_pipe()?;
    let (sock_pump, mut sock_peer) =
        UnixStream::pair().map_err(|err| format!("socketpair: {err}"))?;

    let peer_handle = thread::spawn(move || -> TestResult {
        let mut buf = [0u8; 16];
        let n = sock_peer
            .read(&mut buf)
            .map_err(|err| format!("peer read: {err}"))?;
        assert!(n > 0);
        sock_peer
            .write_all(b"partial-before-drop")
            .map_err(|err| format!("peer write: {err}"))?;
        drop(sock_peer);
        Ok(())
    });

    let writer_handle = thread::spawn(move || {
        drop(in_wr.write_all(b"initial-chunk"));
        thread::sleep(Duration::from_millis(80));
        drop(in_wr);
    });

    let started = Instant::now();
    let outcome = pump_fds(
        in_rd.as_raw_fd(),
        out_wr.as_raw_fd(),
        sock_pump.as_raw_fd(),
        PumpConfig {
            buffer_bytes: 4096,
            shutdown_timeout: Duration::from_millis(120),
        },
    )
    .map_err(|err| format!("pump_fds: {err}"))?;
    assert!(started.elapsed() < Duration::from_secs(2));
    assert!(matches!(
        outcome,
        PumpOutcome::Completed | PumpOutcome::ShutdownTimedOut
    ));
    drop(in_rd);
    drop(out_wr);
    drop(sock_pump);

    let mut got = Vec::new();
    out_rd
        .read_to_end(&mut got)
        .map_err(|err| format!("stdout read: {err}"))?;
    assert_eq!(got, b"partial-before-drop");

    peer_handle
        .join()
        .map_err(|_| "peer panicked".to_owned())??;
    drop(writer_handle.join());
    Ok(())
}

#[test]
fn bounded_shutdown_exits_when_remaining_direction_stalls() -> TestResult {
    // Case A: stdin hits EOF while peer keeps socket open without sending EOF.
    {
        let (in_rd, in_wr) = make_pipe()?;
        let (_out_rd, out_wr) = make_pipe()?;
        let (sock_pump, sock_peer) =
            UnixStream::pair().map_err(|err| format!("socketpair: {err}"))?;
        drop(in_wr);

        let started = Instant::now();
        let outcome = pump_fds(
            in_rd.as_raw_fd(),
            out_wr.as_raw_fd(),
            sock_pump.as_raw_fd(),
            PumpConfig {
                buffer_bytes: 4096,
                shutdown_timeout: Duration::from_millis(150),
            },
        )
        .map_err(|err| format!("pump_fds case A: {err}"))?;
        let elapsed = started.elapsed();

        assert_eq!(outcome, PumpOutcome::ShutdownTimedOut);
        assert!(elapsed >= Duration::from_millis(100));
        assert!(elapsed < Duration::from_secs(2));
        drop(sock_peer);
    }

    // Case B: peer closes socket while client stdin remains open and idle.
    {
        let (in_rd, _in_wr) = make_pipe()?;
        let (_out_rd, out_wr) = make_pipe()?;
        let (sock_pump, sock_peer) =
            UnixStream::pair().map_err(|err| format!("socketpair: {err}"))?;
        drop(sock_peer);

        let started = Instant::now();
        let outcome = pump_fds(
            in_rd.as_raw_fd(),
            out_wr.as_raw_fd(),
            sock_pump.as_raw_fd(),
            PumpConfig {
                buffer_bytes: 4096,
                shutdown_timeout: Duration::from_millis(150),
            },
        )
        .map_err(|err| format!("pump_fds case B: {err}"))?;
        let elapsed = started.elapsed();

        assert_eq!(outcome, PumpOutcome::ShutdownTimedOut);
        assert!(elapsed >= Duration::from_millis(100));
        assert!(elapsed < Duration::from_secs(2));
    }

    Ok(())
}

#[test]
fn broken_stdout_pipe_terminates_cleanly() -> TestResult {
    let (in_rd, in_wr) = make_pipe()?;
    let (out_rd, out_wr) = make_pipe()?;
    let (sock_pump, mut sock_peer) =
        UnixStream::pair().map_err(|err| format!("socketpair: {err}"))?;

    // Close stdout reader immediately so writing to stdout yields EPIPE.
    drop(out_rd);
    drop(in_wr);

    let peer_handle = thread::spawn(move || {
        drop(sock_peer.write_all(b"cannot-deliver"));
        drop(sock_peer);
    });

    let outcome = pump_fds(
        in_rd.as_raw_fd(),
        out_wr.as_raw_fd(),
        sock_pump.as_raw_fd(),
        PumpConfig {
            buffer_bytes: 4096,
            shutdown_timeout: Duration::from_millis(150),
        },
    )
    .map_err(|err| format!("pump_fds: {err}"))?;
    assert_eq!(outcome, PumpOutcome::Completed);

    drop(peer_handle.join());
    Ok(())
}
