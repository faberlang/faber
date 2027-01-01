//! Unit and integration tests for CLI argument parsing, security checks, and helper execution.

use super::cli::{check_not_tty, connect_validated_socket, parse_socket_arg, run_cli_with_fds};
use super::pump::PumpConfig;
use std::ffi::OsString;
use std::fs::{self, Permissions};
use std::io::{Read, Write};
use std::os::unix::ffi::OsStringExt;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::net::UnixListener;
use std::path::PathBuf;
use std::thread;
use std::time::Duration;
use tempfile::TempDir;

type TestResult = Result<(), String>;

fn make_pipe() -> Result<(fs::File, fs::File), String> {
    let mut fds = [0 as libc::c_int; 2];
    // SAFETY: `fds` is a valid writable 2-element array for `pipe(2)`.
    if unsafe { libc::pipe(fds.as_mut_ptr()) } < 0 {
        return Err(format!("pipe failed: {}", std::io::Error::last_os_error()));
    }
    // SAFETY: `fds[0]` and `fds[1]` are freshly opened pipe descriptors.
    let read_end = unsafe { fs::File::from_raw_fd(fds[0]) };
    // SAFETY: `fds[1]` is owned exclusively here.
    let write_end = unsafe { fs::File::from_raw_fd(fds[1]) };
    Ok((read_end, write_end))
}

fn make_private_dir() -> Result<TempDir, String> {
    let dir = TempDir::new().map_err(|err| format!("tempdir: {err}"))?;
    fs::set_permissions(dir.path(), Permissions::from_mode(0o700))
        .map_err(|err| format!("chmod 0700: {err}"))?;
    Ok(dir)
}

#[test]
fn parse_socket_arg_accepts_exact_flag_and_absolute_path() -> TestResult {
    let path = parse_socket_arg(["faber-mesh-stdio", "--socket", "/run/mesh/node.sock"])?;
    assert_eq!(path, PathBuf::from("/run/mesh/node.sock"));
    Ok(())
}

#[test]
fn parse_socket_arg_rejects_malformed_invocations() {
    let bad_cases: &[&[&str]] = &[
        &[],
        &["faber-mesh-stdio"],
        &["faber-mesh-stdio", "--socket"],
        &["faber-mesh-stdio", "--socket=/tmp/mesh.sock"],
        &["faber-mesh-stdio", "-s", "/tmp/mesh.sock"],
        &["faber-mesh-stdio", "--unknown", "/tmp/mesh.sock"],
        &["faber-mesh-stdio", "--socket", "/tmp/mesh.sock", "--extra"],
        &["faber-mesh-stdio", "--socket", ""],
        &["faber-mesh-stdio", "--socket", "relative/mesh.sock"],
        &["faber-mesh-stdio", "--socket", "./mesh.sock"],
        &["faber-mesh-stdio", "--socket", "/"],
        &["faber-mesh-stdio", "--socket", "/tmp/mesh/"],
        &["faber-mesh-stdio", "--socket", "/tmp/../etc/mesh.sock"],
        &["faber-mesh-stdio", "--socket", "/tmp/mesh/.."],
        &["faber-mesh-stdio", "--socket", "/tmp/mesh\n.sock"],
        &["faber-mesh-stdio", "--socket", "/tmp/mesh\r.sock"],
        &["faber-mesh-stdio", "--socket", "/tmp/mesh\x7f.sock"],
    ];
    for args in bad_cases {
        assert!(
            parse_socket_arg(args.iter().copied()).is_err(),
            "expected rejection for {args:?}"
        );
    }

    let nul_path = OsString::from_vec(b"/tmp/mesh\0.sock".to_vec());
    assert!(
        parse_socket_arg([
            OsString::from("faber-mesh-stdio"),
            OsString::from("--socket"),
            nul_path,
        ])
        .is_err()
    );
}

#[test]
fn check_not_tty_accepts_pipes_and_rejects_pty() -> TestResult {
    let (in_rd, _in_wr) = make_pipe()?;
    let (_out_rd, out_wr) = make_pipe()?;
    check_not_tty(in_rd.as_raw_fd(), out_wr.as_raw_fd())?;

    // Open a pseudo-terminal slave descriptor to verify interactive terminal rejection.
    // SAFETY: `posix_openpt` has no memory preconditions.
    let master_raw = unsafe { libc::posix_openpt(libc::O_RDWR | libc::O_NOCTTY) };
    if master_raw < 0 {
        return Err(format!(
            "posix_openpt failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: `master_raw` is an open owned descriptor.
    let master = unsafe { OwnedFd::from_raw_fd(master_raw) };
    // SAFETY: `master` is a valid PTY master descriptor.
    if unsafe { libc::grantpt(master.as_raw_fd()) } < 0 {
        return Err(format!(
            "grantpt failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: `master` is a valid PTY master descriptor.
    if unsafe { libc::unlockpt(master.as_raw_fd()) } < 0 {
        return Err(format!(
            "unlockpt failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: `ptsname` returns a static NUL-terminated path for `master`.
    let slave_ptr = unsafe { libc::ptsname(master.as_raw_fd()) };
    if slave_ptr.is_null() {
        return Err("ptsname returned null".to_owned());
    }
    // SAFETY: `slave_ptr` is valid for open(2) until next ptsname call.
    let slave_raw = unsafe { libc::open(slave_ptr, libc::O_RDWR | libc::O_NOCTTY) };
    if slave_raw < 0 {
        return Err(format!(
            "open pty slave failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: `slave_raw` is a freshly opened descriptor.
    let slave = unsafe { OwnedFd::from_raw_fd(slave_raw) };

    assert!(check_not_tty(slave.as_raw_fd(), out_wr.as_raw_fd()).is_err());
    assert!(check_not_tty(in_rd.as_raw_fd(), slave.as_raw_fd()).is_err());
    assert!(check_not_tty(slave.as_raw_fd(), slave.as_raw_fd()).is_err());
    Ok(())
}

#[test]
fn connect_validated_socket_rejects_unsafe_permissions_and_non_sockets() -> TestResult {
    // 1. Missing socket
    let dir = make_private_dir()?;
    let missing = dir.path().join("missing.sock");
    assert!(connect_validated_socket(&missing).is_err());

    // 2. Regular file target
    let reg_file = dir.path().join("regular.sock");
    fs::write(&reg_file, b"not-a-socket").map_err(|err| format!("write file: {err}"))?;
    assert!(connect_validated_socket(&reg_file).is_err());

    // 3. Symlink pointing to a valid socket, dangling symlink, and FIFO non-socket
    let real_sock = dir.path().join("real.sock");
    let _listener = UnixListener::bind(&real_sock).map_err(|err| format!("bind: {err}"))?;
    let link_sock = dir.path().join("link.sock");
    symlink(&real_sock, &link_sock).map_err(|err| format!("symlink sock: {err}"))?;
    assert!(connect_validated_socket(&link_sock).is_err());

    let dangling_sock = dir.path().join("dangling.sock");
    symlink(dir.path().join("nonexistent.sock"), &dangling_sock)
        .map_err(|err| format!("dangling symlink: {err}"))?;
    assert!(connect_validated_socket(&dangling_sock).is_err());

    let fifo_path = dir.path().join("fifo.sock");
    let fifo_cstr = std::ffi::CString::new(
        fifo_path
            .to_str()
            .ok_or_else(|| "non-utf8 fifo path".to_owned())?,
    )
    .map_err(|err| format!("fifo cstr: {err}"))?;
    // SAFETY: `fifo_cstr` is a valid NUL-terminated path string.
    if unsafe { libc::mkfifo(fifo_cstr.as_ptr(), 0o600) } < 0 {
        return Err(format!(
            "mkfifo failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    assert!(connect_validated_socket(&fifo_path).is_err());

    // 4. Symlink parent directory pointing to a 0o700 directory
    let outer = make_private_dir()?;
    let link_parent = outer.path().join("parent-link");
    symlink(dir.path(), &link_parent).map_err(|err| format!("symlink parent: {err}"))?;
    assert!(connect_validated_socket(&link_parent.join("real.sock")).is_err());

    // 5. Unsafe parent directory permissions (0o755, 0o770, 0o777, 0o1777)
    for mode in [0o755, 0o770, 0o777, 0o1777] {
        fs::set_permissions(dir.path(), Permissions::from_mode(mode))
            .map_err(|err| format!("chmod {mode:o}: {err}"))?;
        assert!(
            connect_validated_socket(&real_sock).is_err(),
            "mode {mode:o} must be rejected"
        );
    }

    // 6. Restore 0o700 and confirm valid connection succeeds with peer UID verification
    fs::set_permissions(dir.path(), Permissions::from_mode(0o700))
        .map_err(|err| format!("chmod 0700: {err}"))?;
    drop(connect_validated_socket(&real_sock)?);
    Ok(())
}

#[test]
fn run_cli_writes_zero_bytes_to_stdout_on_validation_failures() -> TestResult {
    let dir = make_private_dir()?;
    let bad_dir = TempDir::new().map_err(|err| format!("tempdir: {err}"))?;
    fs::set_permissions(bad_dir.path(), Permissions::from_mode(0o755))
        .map_err(|err| format!("chmod 0755: {err}"))?;
    let unsafe_sock = bad_dir.path().join("unsafe.sock");
    let _unsafe_listener =
        UnixListener::bind(&unsafe_sock).map_err(|err| format!("bind unsafe: {err}"))?;

    let valid_sock = dir.path().join("valid.sock");
    let _valid_listener =
        UnixListener::bind(&valid_sock).map_err(|err| format!("bind valid: {err}"))?;

    // Even if SSH_ORIGINAL_COMMAND points at a valid socket, invalid CLI args must fail
    // and never read environment variables or touch stdout.
    // SAFETY: single-threaded test setup or standard env mutation in test process; wait —
    // let's avoid mutating global env in parallel tests if unsafe in Rust 2024!
    let unsafe_sock_str = unsafe_sock
        .to_str()
        .ok_or_else(|| "non-utf8 path".to_owned())?;

    let invocations: Vec<Vec<&str>> = vec![
        vec!["faber-mesh-stdio"],
        vec!["faber-mesh-stdio", "--unknown", unsafe_sock_str],
        vec!["faber-mesh-stdio", "--socket", "relative.sock"],
        vec!["faber-mesh-stdio", "--socket", "/tmp/../bad.sock"],
        vec!["faber-mesh-stdio", "--socket", unsafe_sock_str],
    ];

    for args in invocations {
        let (in_rd, in_wr) = make_pipe()?;
        let (mut out_rd, out_wr) = make_pipe()?;
        drop(in_wr);

        let res = run_cli_with_fds(
            args,
            in_rd.as_raw_fd(),
            out_wr.as_raw_fd(),
            PumpConfig {
                buffer_bytes: 4096,
                shutdown_timeout: Duration::from_millis(150),
            },
        );
        drop(in_rd);
        drop(out_wr);

        assert!(res.is_err());
        let mut captured = Vec::new();
        out_rd
            .read_to_end(&mut captured)
            .map_err(|err| format!("read stdout pipe: {err}"))?;
        assert!(
            captured.is_empty(),
            "stdout must remain completely empty on error"
        );
    }
    Ok(())
}

#[test]
fn run_cli_round_trips_binary_payload_through_validated_unix_socket() -> TestResult {
    let dir = make_private_dir()?;
    let sock_path = dir.path().join("mesh.sock");
    let listener = UnixListener::bind(&sock_path).map_err(|err| format!("bind: {err}"))?;

    let server_handle = thread::spawn(move || -> TestResult {
        let (mut conn, _addr) = listener.accept().map_err(|err| format!("accept: {err}"))?;
        let mut req = Vec::new();
        conn.read_to_end(&mut req)
            .map_err(|err| format!("server read: {err}"))?;
        let mut reply = Vec::with_capacity(req.len() + 4);
        reply.extend_from_slice(b"\x00OK:");
        reply.extend_from_slice(&req);
        conn.write_all(&reply)
            .map_err(|err| format!("server write: {err}"))?;
        conn.shutdown(std::net::Shutdown::Write)
            .map_err(|err| format!("server shutdown: {err}"))?;
        Ok(())
    });

    let (in_rd, mut in_wr) = make_pipe()?;
    let (mut out_rd, out_wr) = make_pipe()?;

    let payload: Vec<u8> = (0..=255)
        .chain(b"\r~.\x00\xff\xfe".iter().copied())
        .collect();
    let writer_payload = payload.clone();
    let writer_handle = thread::spawn(move || -> TestResult {
        in_wr
            .write_all(&writer_payload)
            .map_err(|err| format!("stdin write: {err}"))?;
        drop(in_wr);
        Ok(())
    });

    let sock_str = sock_path
        .to_str()
        .ok_or_else(|| "non-utf8 path".to_owned())?;
    run_cli_with_fds(
        ["faber-mesh-stdio", "--socket", sock_str],
        in_rd.as_raw_fd(),
        out_wr.as_raw_fd(),
        PumpConfig {
            buffer_bytes: 4096,
            shutdown_timeout: Duration::from_millis(500),
        },
    )?;
    drop(in_rd);
    drop(out_wr);

    let mut stdout_bytes = Vec::new();
    out_rd
        .read_to_end(&mut stdout_bytes)
        .map_err(|err| format!("stdout read: {err}"))?;

    writer_handle
        .join()
        .map_err(|_| "writer thread panicked".to_owned())??;
    server_handle
        .join()
        .map_err(|_| "server thread panicked".to_owned())??;

    let mut expected = Vec::with_capacity(payload.len() + 4);
    expected.extend_from_slice(b"\x00OK:");
    expected.extend_from_slice(&payload);
    assert_eq!(stdout_bytes, expected);
    Ok(())
}
