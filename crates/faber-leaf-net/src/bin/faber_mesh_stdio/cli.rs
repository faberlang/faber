//! Argument parsing, interactive terminal rejection, and Unix socket security validation.

use super::pump::{PumpConfig, pump_fds};
use std::ffi::{OsStr, OsString};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::os::unix::io::{AsRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::{Component, Path, PathBuf};

/// Parse and validate CLI arguments, requiring exact `["--socket", "<absolute-path>"]` after `argv[0]`.
///
/// # Errors
///
/// Returns an error if arguments are missing, extra, use unknown flags or `--socket=<path>`,
/// or if the socket path is empty, relative, ends with `/`, contains `..`, NUL bytes,
/// or control characters.
pub fn parse_socket_arg<I, S>(args: I) -> Result<PathBuf, String>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let mut iter = args.into_iter().map(Into::into);
    if iter.next().is_none() {
        return Err("missing program argument".to_owned());
    }
    let Some(flag) = iter.next() else {
        return Err("usage: faber-mesh-stdio --socket <absolute-path>".to_owned());
    };
    let Some(raw_path) = iter.next() else {
        return Err("usage: faber-mesh-stdio --socket <absolute-path>".to_owned());
    };
    if iter.next().is_some() {
        return Err("unexpected extra arguments; expected --socket <absolute-path>".to_owned());
    }
    if flag != OsStr::new("--socket") {
        return Err("expected --socket <absolute-path>".to_owned());
    }

    validate_socket_path(&raw_path)
}

fn validate_socket_path(raw_path: &OsStr) -> Result<PathBuf, String> {
    let bytes = raw_path.as_bytes();
    if bytes.is_empty() {
        return Err("socket path must not be empty".to_owned());
    }
    if !bytes.starts_with(b"/") {
        return Err("socket path must be absolute".to_owned());
    }
    if bytes.ends_with(b"/") {
        return Err("socket path must not have a trailing slash".to_owned());
    }
    if bytes.contains(&0) {
        return Err("socket path must not contain NUL bytes".to_owned());
    }
    if bytes.iter().any(|&b| b < 0x20 || b == 0x7f) {
        return Err("socket path must not contain control characters".to_owned());
    }
    if let Some(utf8) = raw_path.to_str()
        && utf8.chars().any(char::is_control)
    {
        return Err("socket path must not contain control characters".to_owned());
    }
    if bytes.split(|&b| b == b'/').any(|seg| seg == b"..") {
        return Err("socket path must not contain '..' components".to_owned());
    }
    let path = PathBuf::from(raw_path);
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err("socket path must not contain '..' components".to_owned());
    }
    Ok(path)
}

/// Reject interactive TTY descriptors on `stdin` or `stdout`.
///
/// # Errors
///
/// Returns an error when either file descriptor refers to an interactive terminal.
pub fn check_not_tty(stdin_fd: RawFd, stdout_fd: RawFd) -> Result<(), String> {
    // SAFETY: `isatty` has no memory preconditions and checks whether an fd is a TTY.
    let stdin_tty = unsafe { libc::isatty(stdin_fd) } != 0;
    // SAFETY: `isatty` has no memory preconditions and checks whether an fd is a TTY.
    let stdout_tty = unsafe { libc::isatty(stdout_fd) } != 0;
    if stdin_tty || stdout_tty {
        return Err("refusing interactive terminal on stdin/stdout".to_owned());
    }
    Ok(())
}

/// Validate the parent directory and target Unix socket, connect, and verify peer UID.
///
/// # Errors
///
/// Fails closed if the parent directory is missing, a symlink, not owned by the current
/// effective UID, or does not have exact `0o700` permissions; if the target is missing,
/// a symlink, not a Unix socket, or not owned by the current effective UID; or if the
/// connected socket peer UID does not match the current effective UID.
pub fn connect_validated_socket(socket_path: &Path) -> Result<UnixStream, String> {
    let current_euid = faber_channel_wire::sys::current_uid();

    let Some(parent) = socket_path.parent() else {
        return Err("socket path has no parent directory".to_owned());
    };
    if parent.as_os_str().is_empty() {
        return Err("socket path has no parent directory".to_owned());
    }

    let parent_meta = std::fs::symlink_metadata(parent)
        .map_err(|err| format!("unable to stat socket parent directory: {err}"))?;
    let parent_ft = parent_meta.file_type();
    if parent_ft.is_symlink() || !parent_ft.is_dir() {
        return Err("socket parent must be a real directory".to_owned());
    }
    if parent_meta.uid() != current_euid {
        return Err("socket parent directory is not owned by current user".to_owned());
    }
    if (parent_meta.mode() & 0o777) != 0o700 {
        return Err("socket parent directory permissions must be 0700".to_owned());
    }

    let sock_meta = std::fs::symlink_metadata(socket_path)
        .map_err(|err| format!("unable to stat socket path: {err}"))?;
    let sock_ft = sock_meta.file_type();
    if sock_ft.is_symlink() || !sock_ft.is_socket() {
        return Err("target path must be a Unix domain socket".to_owned());
    }
    if sock_meta.uid() != current_euid {
        return Err("target socket is not owned by current user".to_owned());
    }

    let stream = UnixStream::connect(socket_path)
        .map_err(|err| format!("unable to connect to Unix socket: {err}"))?;
    let peer = faber_channel_wire::sys::peer_uid(stream.as_raw_fd())
        .map_err(|err| format!("unable to verify socket peer credentials: {err}"))?;
    if peer != current_euid {
        return Err("socket peer UID does not match current user".to_owned());
    }

    Ok(stream)
}

/// Execute the full CLI flow using process `stdin` and `stdout`.
///
/// # Errors
///
/// Returns a diagnostic string suitable for `stderr` on validation, connection, or I/O failure.
pub fn run_cli<I, S>(args: I) -> Result<(), String>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    run_cli_with_fds(
        args,
        libc::STDIN_FILENO,
        libc::STDOUT_FILENO,
        PumpConfig::default(),
    )
}

/// Execute the full CLI flow against caller-supplied `stdin_fd` and `stdout_fd`.
///
/// # Errors
///
/// Returns a diagnostic string suitable for `stderr` on validation, connection, or I/O failure,
/// without writing any bytes to `stdout_fd` on failure.
pub fn run_cli_with_fds<I, S>(
    args: I,
    stdin_fd: RawFd,
    stdout_fd: RawFd,
    config: PumpConfig,
) -> Result<(), String>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let socket_path = parse_socket_arg(args)?;
    check_not_tty(stdin_fd, stdout_fd)?;
    let stream = connect_validated_socket(&socket_path)?;
    pump_fds(stdin_fd, stdout_fd, stream.as_raw_fd(), config)
        .map(drop)
        .map_err(|err| format!("stdio pump failed: {err}"))
}
