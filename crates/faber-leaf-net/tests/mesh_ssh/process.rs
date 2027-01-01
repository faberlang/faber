//! Process ownership guards, prerequisite discovery, and bounded SSH I/O helpers.

use faber_leaf_net::mesh::ssh::OPENSSH_BIN;
use std::ffi::CStr;
use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, ExitStatus};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

/// Discovered host binaries required for live OpenSSH loopback fixture tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SshPrerequisites {
    /// Path to `/usr/bin/ssh`.
    pub ssh_bin: PathBuf,
    /// Path to `ssh-keygen`.
    pub ssh_keygen_bin: PathBuf,
    /// Path to `sshd`.
    pub sshd_bin: PathBuf,
    /// Path to the compiled `faber-mesh-stdio` helper binary.
    pub mesh_stdio_bin: PathBuf,
}

/// Detect all host binaries required to run the live OpenSSH loopback fixture.
///
/// # Errors
///
/// Returns an actionable diagnostic naming the missing binary and searched
/// locations if any prerequisite is absent or not executable.
pub fn detect_prerequisites() -> Result<SshPrerequisites, String> {
    let path_var = std::env::var_os("PATH");
    detect_prerequisites_with(
        Path::new(OPENSSH_BIN),
        &[
            Path::new("/usr/bin/ssh-keygen"),
            Path::new("/usr/sbin/ssh-keygen"),
        ],
        &[Path::new("/usr/sbin/sshd"), Path::new("/usr/bin/sshd")],
        path_var.as_deref(),
        Path::new(env!("CARGO_BIN_EXE_faber-mesh-stdio")),
    )
}

/// Parameterized prerequisite detection used by both live tests and unit checks.
///
/// # Errors
///
/// Returns an error naming the missing prerequisite and candidate locations.
pub fn detect_prerequisites_with(
    ssh_bin: &Path,
    keygen_candidates: &[&Path],
    sshd_candidates: &[&Path],
    path_env: Option<&std::ffi::OsStr>,
    mesh_stdio_bin: &Path,
) -> Result<SshPrerequisites, String> {
    if !is_executable_file(ssh_bin) {
        return Err(format!(
            "missing required OpenSSH client binary at {} (install OpenSSH client)",
            ssh_bin.display()
        ));
    }

    let ssh_keygen_bin = find_binary("ssh-keygen", keygen_candidates, path_env).ok_or_else(|| {
        "missing required `ssh-keygen` binary (checked /usr/bin/ssh-keygen, /usr/sbin/ssh-keygen, and PATH)"
            .to_owned()
    })?;

    let sshd_bin = find_binary("sshd", sshd_candidates, path_env).ok_or_else(|| {
        "missing required OpenSSH server `sshd` binary (checked /usr/sbin/sshd, /usr/bin/sshd, and PATH)"
            .to_owned()
    })?;

    if !is_executable_file(mesh_stdio_bin) {
        return Err(format!(
            "missing executable `faber-mesh-stdio` test binary at {} (build faber-leaf-net test targets)",
            mesh_stdio_bin.display()
        ));
    }

    Ok(SshPrerequisites {
        ssh_bin: ssh_bin.to_path_buf(),
        ssh_keygen_bin,
        sshd_bin,
        mesh_stdio_bin: mesh_stdio_bin.to_path_buf(),
    })
}

fn find_binary(
    name: &str,
    fixed_candidates: &[&Path],
    path_env: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    for candidate in fixed_candidates {
        if is_executable_file(candidate) {
            return Some((*candidate).to_path_buf());
        }
    }
    let path_os = path_env?;
    for dir in std::env::split_paths(path_os) {
        let candidate = dir.join(name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    meta.is_file() && (meta.permissions().mode() & 0o111) != 0
}

/// Resolve the current effective Unix login name without hardcoding user names.
///
/// # Errors
///
/// Returns an error if `getpwuid(geteuid())` fails or returns a non-UTF-8 or empty name.
pub fn current_login() -> Result<String, String> {
    // SAFETY: `geteuid` has no memory preconditions.
    let euid = unsafe { libc::geteuid() };
    // SAFETY: `getpwuid` returns either null or a pointer to a static passwd struct with a valid `pw_name`.
    let pw = unsafe { libc::getpwuid(euid) };
    if pw.is_null() {
        return Err(format!(
            "unable to resolve login name for effective UID {euid}"
        ));
    }
    // SAFETY: `pw` was checked non-null and `pw_name` is a NUL-terminated C string from libc.
    let name_ptr = unsafe { (*pw).pw_name };
    if name_ptr.is_null() {
        return Err(format!(
            "passwd entry for effective UID {euid} has null pw_name"
        ));
    }
    // SAFETY: `name_ptr` is non-null and NUL-terminated.
    let cstr = unsafe { CStr::from_ptr(name_ptr) };
    let login = cstr
        .to_str()
        .map_err(|err| format!("effective login name is not valid UTF-8: {err}"))?;
    if login.is_empty() {
        return Err("effective login name is empty".to_owned());
    }
    Ok(login.to_owned())
}

/// RAII child process guard that kills and reaps the child (and optionally its process group) on drop.
pub struct ChildGuard {
    child: Option<Child>,
    label: String,
    kill_process_group: bool,
}

impl ChildGuard {
    /// Wrap a spawned [`Child`] so it is always killed and reaped on drop.
    pub fn new(child: Child, label: impl Into<String>) -> Self {
        Self {
            child: Some(child),
            label: label.into(),
            kill_process_group: false,
        }
    }

    /// Wrap a spawned [`Child`] that owns its own process group (`process_group(0)`).
    pub fn with_process_group(child: Child, label: impl Into<String>) -> Self {
        Self {
            child: Some(child),
            label: label.into(),
            kill_process_group: true,
        }
    }

    /// OS PID of the guarded child if not yet reaped.
    pub fn id(&self) -> Option<u32> {
        self.child.as_ref().map(Child::id)
    }

    /// Take the child's `stdin` handle.
    pub fn take_stdin(&mut self) -> Option<ChildStdin> {
        self.child.as_mut().and_then(|c| c.stdin.take())
    }

    /// Take the child's `stdout` handle.
    pub fn take_stdout(&mut self) -> Option<ChildStdout> {
        self.child.as_mut().and_then(|c| c.stdout.take())
    }

    /// Take the child's `stderr` handle.
    pub fn take_stderr(&mut self) -> Option<ChildStderr> {
        self.child.as_mut().and_then(|c| c.stderr.take())
    }

    /// Poll whether the child has exited without blocking.
    ///
    /// # Errors
    ///
    /// Returns an `io::Error` if `try_wait` fails or the child was already taken.
    pub fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        let Some(child) = self.child.as_mut() else {
            return Err(io::Error::other(format!(
                "child `{}` was already reaped",
                self.label
            )));
        };
        let status = child.try_wait()?;
        if status.is_some() {
            self.child = None;
        }
        Ok(status)
    }

    /// Wait for the child to exit within `timeout`.
    ///
    /// If the deadline expires, the child stays alive until explicitly killed or
    /// dropped, and an error is returned.
    ///
    /// # Errors
    ///
    /// Returns an error if `try_wait` fails or `timeout` expires before exit.
    pub fn wait_with_timeout(&mut self, timeout: Duration) -> Result<ExitStatus, String> {
        let deadline = Instant::now() + timeout;
        loop {
            match self.try_wait() {
                Ok(Some(status)) => return Ok(status),
                Ok(None) => {}
                Err(err) => {
                    return Err(format!("failed waiting for `{}`: {err}", self.label));
                }
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "timed out after {}ms waiting for `{}` to exit",
                    timeout.as_millis(),
                    self.label
                ));
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    /// Forcibly terminate and reap the child process immediately.
    ///
    /// # Errors
    ///
    /// Returns an `io::Error` if reaping fails.
    pub fn kill_and_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        let Some(mut child) = self.child.take() else {
            return Ok(None);
        };
        if let Ok(Some(status)) = child.try_wait() {
            if self.kill_process_group
                && let Ok(pgid) = libc::pid_t::try_from(child.id())
            {
                // SAFETY: `child` was spawned with `process_group(0)` so `-pgid` targets only its group.
                unsafe {
                    libc::kill(-pgid, libc::SIGKILL);
                }
            }
            return Ok(Some(status));
        }
        if self.kill_process_group
            && let Ok(pgid) = libc::pid_t::try_from(child.id())
        {
            // SAFETY: `child` was spawned with `process_group(0)` so `-pgid` targets only its group.
            unsafe {
                libc::kill(-pgid, libc::SIGKILL);
            }
        }
        drop(child.kill());
        child.wait().map(Some)
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        drop(self.kill_and_wait());
    }
}

/// Verify that `pid` has been reaped from the OS process table (`kill(pid, 0)` returns `ESRCH`).
///
/// # Errors
///
/// Returns an error if `pid` cannot be represented as `pid_t` or is still present.
pub fn assert_pid_reaped(pid: u32) -> Result<(), String> {
    let pid_t = libc::pid_t::try_from(pid).map_err(|err| format!("invalid PID {pid}: {err}"))?;
    // SAFETY: signal 0 only checks process existence without delivering a signal.
    let rc = unsafe { libc::kill(pid_t, 0) };
    if rc == 0 {
        return Err(format!("process {pid} is still alive after cleanup"));
    }
    let err = io::Error::last_os_error();
    if err.raw_os_error() == Some(libc::ESRCH) {
        return Ok(());
    }
    Err(format!(
        "unexpected error probing reaped process {pid}: {err}"
    ))
}

/// Poll until `pid` has been reaped (`ESRCH`) or `timeout` expires.
///
/// # Errors
///
/// Returns an error if `pid` remains alive past `timeout`.
pub fn wait_pid_reaped(pid: u32, timeout: Duration) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    loop {
        if assert_pid_reaped(pid).is_ok() {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return assert_pid_reaped(pid);
        }
        thread::sleep(Duration::from_millis(15));
    }
}

/// Find active `/usr/bin/ssh` child PIDs owned strictly by this test process and matching
/// the unique `UserKnownHostsFile=<known_hosts_path>` argument.
///
/// # Errors
///
/// Returns an error if running `/bin/ps` fails or `known_hosts_path` is not valid UTF-8.
pub fn find_owned_ssh_child_pids(known_hosts_path: &Path) -> Result<Vec<u32>, String> {
    let kh_str = known_hosts_path
        .to_str()
        .ok_or_else(|| "known_hosts path is not valid UTF-8".to_owned())?;
    let kh_flag = format!("UserKnownHostsFile={kh_str}");
    let my_pid = std::process::id();

    let output = Command::new("/bin/ps")
        .args(["-eo", "pid=,ppid=,args="])
        .env_clear()
        .env("PATH", "/bin:/usr/bin")
        .env("LC_ALL", "C")
        .output()
        .map_err(|err| format!("failed running /bin/ps: {err}"))?;
    if !output.status.success() {
        return Err(format!(
            "/bin/ps failed with status {:?}",
            output.status.code()
        ));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut pids = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim_start();
        let mut parts = trimmed.split_whitespace();
        let Some(pid_tok) = parts.next() else {
            continue;
        };
        let Some(ppid_tok) = parts.next() else {
            continue;
        };
        let Ok(pid) = pid_tok.parse::<u32>() else {
            continue;
        };
        let Ok(ppid) = ppid_tok.parse::<u32>() else {
            continue;
        };
        if ppid != my_pid {
            continue;
        }
        if trimmed.contains(OPENSSH_BIN) && trimmed.contains(&kh_flag) {
            pids.push(pid);
        }
    }
    Ok(pids)
}

/// Send `SIGKILL` to a specific verified child PID owned by this test.
///
/// # Errors
///
/// Returns an error if `pid` cannot be represented as `pid_t` or `libc::kill` fails.
pub fn kill_pid_sigkill(pid: u32) -> Result<(), String> {
    let pid_t = libc::pid_t::try_from(pid).map_err(|err| format!("invalid PID {pid}: {err}"))?;
    // SAFETY: `pid` was matched strictly by `ppid == std::process::id()` and this fixture's unique `known_hosts` path.
    let rc = unsafe { libc::kill(pid_t, libc::SIGKILL) };
    if rc == 0 {
        return Ok(());
    }
    Err(format!(
        "SIGKILL on PID {pid} failed: {}",
        io::Error::last_os_error()
    ))
}

/// Output captured from a bounded SSH client stdio exchange.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SshExchangeOutput {
    /// Process exit status.
    pub status: ExitStatus,
    /// Bytes received on `stdout`.
    pub stdout: Vec<u8>,
    /// Bytes received on `stderr`.
    pub stderr: Vec<u8>,
}

/// Stream binary chunks into `ssh` `stdin`, read `stdout` and `stderr`, and wait within `timeout`.
///
/// When `verify_live_echo_first_chunk` is true, waits for the first chunk's bytes to arrive on
/// `stdout` *before* sending the remaining chunks and closing `stdin`, proving live bidirectional
/// streaming while the SSH channel remains open.
///
/// Always reaps `child` and joins helper I/O threads before returning, even on timeout.
///
/// # Errors
///
/// Returns an error if `stdin`/`stdout`/`stderr` handles are missing, any I/O thread fails, or
/// the exchange exceeds `timeout`.
pub fn run_ssh_exchange(
    child: &mut ChildGuard,
    chunks: &[&[u8]],
    verify_live_echo_first_chunk: bool,
    timeout: Duration,
) -> Result<SshExchangeOutput, String> {
    let mut stdin = child
        .take_stdin()
        .ok_or_else(|| "ssh child missing piped stdin".to_owned())?;
    let mut stdout = child
        .take_stdout()
        .ok_or_else(|| "ssh child missing piped stdout".to_owned())?;
    let mut stderr = child
        .take_stderr()
        .ok_or_else(|| "ssh child missing piped stderr".to_owned())?;

    let deadline = Instant::now() + timeout;
    let first_len = if verify_live_echo_first_chunk {
        chunks.first().map_or(0, |chunk| chunk.len())
    } else {
        0
    };

    let (first_tx, first_rx) = mpsc::channel::<Result<(), String>>();
    let (stdout_tx, stdout_rx) = mpsc::channel::<io::Result<Vec<u8>>>();
    let stdout_handle = thread::spawn(move || {
        let mut all = Vec::new();
        let mut buf = [0u8; 8192];
        let mut first_signaled = first_len == 0;
        loop {
            match stdout.read(&mut buf) {
                Ok(0) => {
                    if !first_signaled {
                        drop(first_tx.send(Err(
                            "ssh stdout reached EOF before live first chunk echoed".to_owned(),
                        )));
                    }
                    drop(stdout_tx.send(Ok(all)));
                    return;
                }
                Ok(n) => {
                    all.extend_from_slice(&buf[..n]);
                    if !first_signaled && all.len() >= first_len {
                        first_signaled = true;
                        drop(first_tx.send(Ok(())));
                    }
                }
                Err(err) => {
                    if !first_signaled {
                        drop(first_tx.send(Err(format!("ssh stdout read failed: {err}"))));
                    }
                    drop(stdout_tx.send(Err(err)));
                    return;
                }
            }
        }
    });

    let (stderr_tx, stderr_rx) = mpsc::channel::<io::Result<Vec<u8>>>();
    let stderr_handle = thread::spawn(move || {
        let mut err_buf = Vec::new();
        let res = stderr.read_to_end(&mut err_buf).map(|_| err_buf);
        drop(stderr_tx.send(res));
    });

    let owned_chunks: Vec<Vec<u8>> = chunks.iter().map(|chunk| (*chunk).to_vec()).collect();
    let writer_handle = thread::spawn(move || -> Result<(), String> {
        let mut iter = owned_chunks.into_iter();
        if first_len > 0
            && let Some(first_chunk) = iter.next()
        {
            stdin
                .write_all(&first_chunk)
                .and_then(|()| stdin.flush())
                .map_err(|err| format!("writing first ssh stdin chunk failed: {err}"))?;
            let remaining = deadline.saturating_duration_since(Instant::now());
            let live_res = first_rx
                .recv_timeout(remaining)
                .map_err(|err| format!("timed out waiting for live bidirectional echo: {err}"))?;
            live_res?;
        }
        for chunk in iter {
            stdin
                .write_all(&chunk)
                .map_err(|err| format!("writing ssh stdin chunk failed: {err}"))?;
        }
        stdin
            .flush()
            .map_err(|err| format!("flushing ssh stdin failed: {err}"))?;
        drop(stdin);
        Ok(())
    });

    let wait_outcome = (|| -> Result<SshExchangeOutput, String> {
        let writer_res = loop {
            if writer_handle.is_finished() {
                break writer_handle
                    .join()
                    .map_err(|_| "ssh stdin writer thread panicked".to_owned())?;
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "ssh stdin writer timed out after {}ms",
                    timeout.as_millis()
                ));
            }
            thread::sleep(Duration::from_millis(5));
        };

        let remaining = deadline.saturating_duration_since(Instant::now());
        let status = child.wait_with_timeout(remaining)?;

        let stdout_rem = deadline.saturating_duration_since(Instant::now());
        let stdout_bytes = stdout_rx
            .recv_timeout(stdout_rem)
            .map_err(|err| format!("timed out waiting for ssh stdout EOF: {err}"))?
            .map_err(|err| format!("ssh stdout read failed: {err}"))?;

        let stderr_rem = deadline.saturating_duration_since(Instant::now());
        let stderr_bytes = stderr_rx
            .recv_timeout(stderr_rem)
            .map_err(|err| format!("timed out waiting for ssh stderr EOF: {err}"))?
            .map_err(|err| format!("ssh stderr read failed: {err}"))?;

        if let Err(err) = writer_res {
            // Only surface write failure when stdout was empty or exit succeeded unexpectedly;
            // on expected SSH auth rejection (`status` non-zero), EPIPE on stdin is normal.
            if status.success() {
                return Err(err);
            }
        }

        Ok(SshExchangeOutput {
            status,
            stdout: stdout_bytes,
            stderr: stderr_bytes,
        })
    })();

    if wait_outcome.is_err() {
        drop(child.kill_and_wait());
        drop(stdout_handle.join());
        drop(stderr_handle.join());
    } else {
        drop(stdout_handle.join());
        drop(stderr_handle.join());
    }

    wait_outcome
}
