//! Reusable disposable loopback OpenSSH (`sshd` + `/usr/bin/ssh`) fixture for
//! `faber-mesh-stdio` and upcoming peer mesh SSH tests.

pub mod nodes;
pub mod process;
pub mod recovery;
pub mod scenarios;
pub mod security;
pub mod tap;

use faber_leaf_net::mesh::ssh::{MESH_SSH_SUBSYSTEM, SshDialProfile, SshProfileError};
use process::{ChildGuard, SshPrerequisites, current_login, detect_prerequisites};
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MAX_SHORT_TEMP_BASE_LEN: usize = 64;
const MAX_UNIX_SOCKET_PATH_LEN: usize = 96;
const SSHD_READY_TIMEOUT: Duration = Duration::from_secs(5);
const SSHD_PORT_RACE_RETRIES: usize = 3;

static NEXT_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

/// Ephemeral `ed25519` client keypair generated inside a fixture directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClientKey {
    /// Absolute path to the `0600` private key file.
    pub private_key: PathBuf,
    /// OpenSSH public key line (`ssh-ed25519 ...`).
    pub public_key_line: String,
}

/// Private `0700` temporary directory removed automatically on drop without spawning external commands.
pub struct PrivateDir {
    path: PathBuf,
}

impl PrivateDir {
    /// Create a short-path `0700` temporary directory safe for macOS 104-byte Unix `sun_path` limits.
    ///
    /// # Errors
    ///
    /// Returns an error if creating the directory or enforcing `0700` permissions fails.
    pub fn new(prefix: &str) -> Result<Self, String> {
        let env_tmp = std::env::temp_dir();
        let base = if env_tmp.as_os_str().len() <= MAX_SHORT_TEMP_BASE_LEN {
            env_tmp
        } else {
            PathBuf::from("/tmp")
        };

        let pid = std::process::id();
        for _ in 0..32 {
            let seq = NEXT_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate = base.join(format!("{prefix}-{pid}-{seq}"));
            match DirBuilder::new().mode(0o700).create(&candidate) {
                Ok(()) => {
                    fs::set_permissions(&candidate, fs::Permissions::from_mode(0o700)).map_err(
                        |err| format!("failed setting 0700 on {}: {err}", candidate.display()),
                    )?;
                    return Ok(Self { path: candidate });
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(format!(
                        "failed creating private fixture directory {}: {err}",
                        candidate.display()
                    ));
                }
            }
        }
        Err("exhausted unique sequence numbers creating fixture directory".to_owned())
    }

    /// Absolute path to the owned `0700` directory.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for PrivateDir {
    fn drop(&mut self) {
        drop(fs::remove_dir_all(&self.path));
    }
}

struct EnrolledKey {
    public_key_line: String,
    socket_path: Option<PathBuf>,
}

/// Builder for an isolated loopback OpenSSH `sshd` fixture with per-key forced-command sockets.
pub struct SshFixtureBuilder {
    prereqs: SshPrerequisites,
    dir: PrivateDir,
    login: String,
    host_key: PathBuf,
    host_pubkey: String,
    wrong_host_pubkey: String,
    include_mesh_subsystem: bool,
    enrolled: Vec<EnrolledKey>,
}

impl SshFixtureBuilder {
    /// Detect host OpenSSH prerequisites, create an isolated `0700` directory, and generate
    /// ephemeral `ed25519` host keys.
    ///
    /// # Errors
    ///
    /// Returns an actionable error if any binary is missing, the login user cannot be resolved, or
    /// key generation fails.
    pub fn new() -> Result<Self, String> {
        let prereqs = detect_prerequisites()?;
        let login = current_login()?;
        let dir = PrivateDir::new("fmsh")?;

        let host_key = dir.path().join("host_ed25519");
        let host_pubkey = generate_ed25519_keypair(&prereqs.ssh_keygen_bin, &host_key)?;

        let wrong_host_key = dir.path().join("wrong_host_ed25519");
        let wrong_host_pubkey = generate_ed25519_keypair(&prereqs.ssh_keygen_bin, &wrong_host_key)?;

        Ok(Self {
            prereqs,
            dir,
            login,
            host_key,
            host_pubkey,
            wrong_host_pubkey,
            include_mesh_subsystem: true,
            enrolled: Vec::new(),
        })
    }

    /// Omit `Subsystem faber-mesh` from `sshd_config` for negative missing-subsystem tests.
    pub fn without_mesh_subsystem(mut self) -> Self {
        self.include_mesh_subsystem = false;
        self
    }

    /// Allocate a short socket path directly inside the `0700` fixture directory.
    ///
    /// # Errors
    ///
    /// Returns an error if the resulting path exceeds safe `sun_path` length or contains unsafe characters.
    pub fn socket_path(&self, name: &str) -> Result<PathBuf, String> {
        let path = self.dir.path().join(name);
        validate_safe_command_path(&path, "socket path")?;
        if path.as_os_str().len() > MAX_UNIX_SOCKET_PATH_LEN {
            return Err(format!(
                "socket path {} ({} bytes) exceeds safe Unix sun_path budget ({MAX_UNIX_SOCKET_PATH_LEN})",
                path.display(),
                path.as_os_str().len()
            ));
        }
        Ok(path)
    }

    /// Generate an ephemeral `ed25519` client key and enroll it in `authorized_keys` bound
    /// strictly via `restrict,command="<faber-mesh-stdio> --socket <socket_path>"`.
    ///
    /// # Errors
    ///
    /// Returns an error if key generation or path validation fails.
    pub fn enroll_key(&mut self, name: &str, socket_path: &Path) -> Result<ClientKey, String> {
        validate_safe_command_path(socket_path, "enrolled socket path")?;
        let key = self.generate_unenrolled_key(name)?;
        self.enrolled.push(EnrolledKey {
            public_key_line: key.public_key_line.clone(),
            socket_path: Some(socket_path.to_path_buf()),
        });
        Ok(key)
    }

    /// Enroll an already-generated OpenSSH public key bound to `socket_path`.
    ///
    /// # Errors
    ///
    /// Returns an error if `socket_path` or `public_key_line` fails validation.
    pub fn enroll_public_key(
        &mut self,
        public_key_line: String,
        socket_path: &Path,
    ) -> Result<(), String> {
        validate_safe_command_path(socket_path, "enrolled socket path")?;
        let trimmed = public_key_line.trim();
        if trimmed.is_empty() || trimmed.contains('\n') || trimmed.contains('\r') {
            return Err("invalid OpenSSH public key line".to_owned());
        }
        self.enrolled.push(EnrolledKey {
            public_key_line: trimmed.to_owned(),
            socket_path: Some(socket_path.to_path_buf()),
        });
        Ok(())
    }

    /// Generate an ephemeral `ed25519` client key and enroll it with `restrict <pubkey>`
    /// (without a forced `command=...`) for missing-subsystem fail-closed tests.
    ///
    /// # Errors
    ///
    /// Returns an error if key generation fails.
    pub fn enroll_restricted_key_without_command(
        &mut self,
        name: &str,
    ) -> Result<ClientKey, String> {
        let key = self.generate_unenrolled_key(name)?;
        self.enrolled.push(EnrolledKey {
            public_key_line: key.public_key_line.clone(),
            socket_path: None,
        });
        Ok(key)
    }

    /// Generate an ephemeral `ed25519` client key that is NOT enrolled in `authorized_keys`.
    ///
    /// # Errors
    ///
    /// Returns an error if key generation fails.
    pub fn generate_unenrolled_key(&self, name: &str) -> Result<ClientKey, String> {
        let key_path = self.dir.path().join(name);
        let pub_line = generate_ed25519_keypair(&self.prereqs.ssh_keygen_bin, &key_path)?;
        Ok(ClientKey {
            private_key: key_path,
            public_key_line: pub_line,
        })
    }

    /// Write isolated `sshd_config`, `authorized_keys`, and `known_hosts` files, validate with
    /// `sshd -t`, and spawn loopback-only `sshd -D -e`.
    ///
    /// # Errors
    ///
    /// Returns an error if configuration validation fails or `sshd` fails to bind/listen within
    /// [`SSHD_READY_TIMEOUT`].
    pub fn start(self) -> Result<SshLoopbackFixture, String> {
        let mesh_stdio = &self.prereqs.mesh_stdio_bin;
        validate_safe_command_path(mesh_stdio, "faber-mesh-stdio binary")?;

        let auth_keys_path = self.dir.path().join("authorized_keys");
        let mut auth_contents = String::new();
        for entry in &self.enrolled {
            let line = match &entry.socket_path {
                Some(socket_path) => {
                    format_authorized_keys_entry(mesh_stdio, socket_path, &entry.public_key_line)?
                }
                None => format!("restrict {}", entry.public_key_line.trim()),
            };
            auth_contents.push_str(&line);
            auth_contents.push('\n');
        }
        write_private_file(&auth_keys_path, auth_contents.as_bytes())?;

        let sshd_config_path = self.dir.path().join("sshd_config");
        let pid_file_path = self.dir.path().join("sshd.pid");
        let known_hosts_path = self.dir.path().join("known_hosts");
        let wrong_known_hosts_path = self.dir.path().join("wrong_known_hosts");

        let mut last_err = String::new();
        for attempt in 0..SSHD_PORT_RACE_RETRIES {
            let port = pick_loopback_port()?;
            let cfg = render_sshd_config_with_subsystem(
                SshdConfigParams {
                    port,
                    host_key: &self.host_key,
                    pid_file: &pid_file_path,
                    authorized_keys_file: &auth_keys_path,
                    allow_user: &self.login,
                },
                self.include_mesh_subsystem,
            )?;
            write_private_file(&sshd_config_path, cfg.as_bytes())?;

            let kh = format!("[127.0.0.1]:{port} {}\n", self.host_pubkey);
            write_private_file(&known_hosts_path, kh.as_bytes())?;
            let wrong_kh = format!("[127.0.0.1]:{port} {}\n", self.wrong_host_pubkey);
            write_private_file(&wrong_known_hosts_path, wrong_kh.as_bytes())?;

            let check = Command::new(&self.prereqs.sshd_bin)
                .arg("-t")
                .arg("-f")
                .arg(&sshd_config_path)
                .env_clear()
                .env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
                .env("LC_ALL", "C")
                .output()
                .map_err(|err| format!("failed invoking `sshd -t`: {err}"))?;
            if !check.status.success() {
                return Err(format!(
                    "`sshd -t` rejected generated config (status={:?}): {}",
                    check.status.code(),
                    String::from_utf8_lossy(&check.stderr)
                ));
            }

            let mut cmd = Command::new(&self.prereqs.sshd_bin);
            cmd.args(["-D", "-e", "-f"])
                .arg(&sshd_config_path)
                .env_clear()
                .env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
                .env("LC_ALL", "C")
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            // Isolate sshd and any forked session children in their own process group for Drop cleanup.
            // SAFETY: `setpgid(0, 0)` in `pre_exec` is async-signal-safe and affects only the new child.
            unsafe {
                cmd.pre_exec(|| {
                    if libc::setpgid(0, 0) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    Ok(())
                });
            }

            let child = cmd
                .spawn()
                .map_err(|err| format!("failed spawning sshd: {err}"))?;
            let mut guard = ChildGuard::with_process_group(child, "sshd");
            let stderr_pipe = guard
                .take_stderr()
                .ok_or_else(|| "sshd missing piped stderr".to_owned())?;
            let stderr_lines = Arc::new(Mutex::new(Vec::new()));
            let stderr_sink = Arc::clone(&stderr_lines);
            let stderr_reader = thread::spawn(move || {
                let reader = BufReader::new(stderr_pipe);
                for line_res in reader.lines() {
                    match line_res {
                        Ok(line) => {
                            let mut locked = match stderr_sink.lock() {
                                Ok(g) => g,
                                Err(poisoned) => poisoned.into_inner(),
                            };
                            locked.push(line);
                        }
                        Err(_) => break,
                    }
                }
            });

            match wait_for_sshd_ready(&mut guard, port, SSHD_READY_TIMEOUT) {
                Ok(()) => {
                    return Ok(SshLoopbackFixture {
                        dir: self.dir,
                        prereqs: self.prereqs,
                        login: self.login,
                        port,
                        host_pubkey: self.host_pubkey,
                        wrong_host_pubkey: self.wrong_host_pubkey,
                        known_hosts_path,
                        wrong_known_hosts_path,
                        sshd: guard,
                        stderr_lines,
                        sshd_stderr: Some(stderr_reader),
                    });
                }
                Err(reason) => {
                    drop(guard.kill_and_wait());
                    drop(stderr_reader.join());
                    last_err = format!(
                        "sshd startup attempt {} on 127.0.0.1:{port} failed ({reason})",
                        attempt + 1
                    );
                }
            }
        }

        Err(last_err)
    }
}

/// Sanitized cryptographic session evidence extracted from `sshd -D -e` (`LogLevel DEBUG1`) logs.
///
/// Retains only algorithm/cipher names and authentication counts — never raw log lines,
/// usernames, hostnames, keys, or payloads.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SshSessionSecurityEvidence {
    /// Negotiated key-exchange algorithm(s) observed from `kex: algorithm: ...`.
    pub kex_algorithms: Vec<String>,
    /// Negotiated `client->server` cipher(s).
    pub client_to_server_ciphers: Vec<String>,
    /// Negotiated `server->client` cipher(s).
    pub server_to_client_ciphers: Vec<String>,
    /// Count of `Accepted publickey` authentication events observed by `sshd`.
    pub accepted_publickey_count: usize,
}

/// Parse sanitized KEX, cipher, and publickey-auth evidence from `sshd` stderr lines.
pub fn parse_ssh_security_evidence(lines: &[String]) -> SshSessionSecurityEvidence {
    let mut evidence = SshSessionSecurityEvidence::default();
    for line in lines {
        if let Some((_, rest)) = line.split_once("kex: algorithm:")
            && let Some(algo) = rest.split_whitespace().next()
            && !algo.is_empty()
        {
            evidence.kex_algorithms.push(algo.to_owned());
        } else if let Some((_, rest)) = line.split_once("kex: client->server cipher:")
            && let Some(cipher) = rest.split_whitespace().next()
            && !cipher.is_empty()
        {
            evidence.client_to_server_ciphers.push(cipher.to_owned());
        } else if let Some((_, rest)) = line.split_once("kex: server->client cipher:")
            && let Some(cipher) = rest.split_whitespace().next()
            && !cipher.is_empty()
        {
            evidence.server_to_client_ciphers.push(cipher.to_owned());
        } else if line.contains("Accepted publickey") {
            evidence.accepted_publickey_count = evidence.accepted_publickey_count.saturating_add(1);
        }
    }
    evidence
}

/// Live isolated loopback OpenSSH `sshd` fixture that cleans up `sshd` and temp files on drop.
pub struct SshLoopbackFixture {
    dir: PrivateDir,
    prereqs: SshPrerequisites,
    login: String,
    port: u16,
    host_pubkey: String,
    wrong_host_pubkey: String,
    known_hosts_path: PathBuf,
    wrong_known_hosts_path: PathBuf,
    sshd: ChildGuard,
    stderr_lines: Arc<Mutex<Vec<String>>>,
    sshd_stderr: Option<JoinHandle<()>>,
}

impl SshLoopbackFixture {
    /// Loopback TCP port `sshd` is listening on.
    pub const fn port(&self) -> u16 {
        self.port
    }

    /// Validated `ssh://127.0.0.1:<port>` endpoint string for [`SshDialProfile`].
    pub fn endpoint(&self) -> String {
        format!("ssh://127.0.0.1:{}", self.port)
    }

    /// Effective login name allowed by this fixture's `sshd_config`.
    pub fn login(&self) -> &str {
        &self.login
    }

    /// Fixture-owned `0700` directory.
    pub fn dir(&self) -> &Path {
        self.dir.path()
    }

    /// Path to the pinned `known_hosts` file matching the fixture's ephemeral host key.
    pub fn known_hosts_path(&self) -> &Path {
        &self.known_hosts_path
    }

    /// Path to the mismatched `known_hosts` file for unknown-host negative tests.
    pub fn wrong_known_hosts_path(&self) -> &Path {
        &self.wrong_known_hosts_path
    }

    /// Path to the compiled `faber-mesh-stdio` binary.
    pub fn mesh_stdio_bin(&self) -> &Path {
        &self.prereqs.mesh_stdio_bin
    }

    /// OS PID of the running `sshd` child, if still active.
    pub fn sshd_pid(&self) -> Option<u32> {
        self.sshd.id()
    }

    /// Write a `known_hosts` file inside the `0700` fixture directory pinned to `[127.0.0.1]:<port>`.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be written or permissions cannot be set.
    pub fn write_known_hosts_for_port(
        &self,
        port: u16,
        file_name: &str,
    ) -> Result<PathBuf, String> {
        let path = self.dir.path().join(file_name);
        self.write_known_hosts_into_path(port, &path, false)?;
        Ok(path)
    }

    /// Write a mismatched `known_hosts` file inside the `0700` fixture directory pinned to
    /// `[127.0.0.1]:<port>` with the wrong host key.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be written or permissions cannot be set.
    pub fn write_wrong_known_hosts_for_port(
        &self,
        port: u16,
        file_name: &str,
    ) -> Result<PathBuf, String> {
        let path = self.dir.path().join(file_name);
        self.write_known_hosts_into_path(port, &path, true)?;
        Ok(path)
    }

    /// Write this fixture's `known_hosts` entry for `port` to an explicit `0600` destination path.
    ///
    /// # Errors
    ///
    /// Returns an error if writing or setting `0600` permissions fails.
    pub fn write_known_hosts_into_path(
        &self,
        port: u16,
        dest: &Path,
        use_wrong_key: bool,
    ) -> Result<(), String> {
        let pubkey = if use_wrong_key {
            &self.wrong_host_pubkey
        } else {
            &self.host_pubkey
        };
        let contents = format!("[127.0.0.1]:{port} {pubkey}\n");
        write_private_file(dest, contents.as_bytes())
    }

    /// Snapshot sanitized KEX, bidirectional cipher, and publickey authentication counts.
    pub fn security_evidence(&self) -> SshSessionSecurityEvidence {
        let lines = match self.stderr_lines.lock() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        parse_ssh_security_evidence(&lines)
    }

    /// Wait until `sshd` logs negotiated KEX + bidirectional non-`"none"` ciphers and at least
    /// `expected_auth_count` accepted publickey authentications.
    ///
    /// # Errors
    ///
    /// Returns an error if the timeout expires before evidence is complete or if `"none"` cipher
    /// appears in either direction.
    pub fn wait_for_security_evidence(
        &self,
        expected_auth_count: usize,
        timeout: Duration,
    ) -> Result<SshSessionSecurityEvidence, String> {
        let deadline = Instant::now() + timeout;
        loop {
            let evidence = self.security_evidence();
            if evidence
                .client_to_server_ciphers
                .iter()
                .any(|c| c == "none")
                || evidence
                    .server_to_client_ciphers
                    .iter()
                    .any(|c| c == "none")
            {
                return Err(format!(
                    "sshd negotiated prohibited \"none\" cipher: {evidence:?}"
                ));
            }
            if !evidence.kex_algorithms.is_empty()
                && !evidence.client_to_server_ciphers.is_empty()
                && !evidence.server_to_client_ciphers.is_empty()
                && evidence.accepted_publickey_count >= expected_auth_count
            {
                return Ok(evidence);
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "timed out waiting for sshd security evidence (expected_auth={expected_auth_count}): {evidence:?}"
                ));
            }
            thread::sleep(Duration::from_millis(15));
        }
    }

    /// Build a production [`SshDialProfile`] pinned to this fixture's `known_hosts`.
    ///
    /// # Errors
    ///
    /// Returns [`SshProfileError`] if any profile field violates strict validation.
    pub fn dial_profile(&self, key: &ClientKey) -> Result<SshDialProfile, SshProfileError> {
        self.dial_profile_with_known_hosts(key, &self.known_hosts_path)
    }

    /// Build a production [`SshDialProfile`] with a caller-specified `known_hosts` path.
    ///
    /// # Errors
    ///
    /// Returns [`SshProfileError`] if any profile field violates strict validation.
    pub fn dial_profile_with_known_hosts(
        &self,
        key: &ClientKey,
        known_hosts: &Path,
    ) -> Result<SshDialProfile, SshProfileError> {
        SshDialProfile::new(&self.endpoint(), &self.login, &key.private_key, known_hosts)
    }

    /// Spawn `/usr/bin/ssh` using `profile.build_launch_plan().to_command()`, wrapped in [`ChildGuard`].
    ///
    /// # Errors
    ///
    /// Returns an error if spawning `/usr/bin/ssh` fails.
    pub fn spawn_client(&self, profile: &SshDialProfile) -> Result<ChildGuard, String> {
        let mut cmd = profile.build_launch_plan().to_command();
        let child = cmd
            .spawn()
            .map_err(|err| format!("failed spawning {}: {err}", self.prereqs.ssh_bin.display()))?;
        Ok(ChildGuard::new(child, "ssh"))
    }
}

impl Drop for SshLoopbackFixture {
    fn drop(&mut self) {
        drop(self.sshd.kill_and_wait());
        if let Some(handle) = self.sshd_stderr.take() {
            drop(handle.join());
        }
    }
}

/// Parameters for [`render_sshd_config`].
pub struct SshdConfigParams<'a> {
    /// Loopback TCP port.
    pub port: u16,
    /// Ephemeral `ed25519` host key path.
    pub host_key: &'a Path,
    /// PidFile inside the fixture directory.
    pub pid_file: &'a Path,
    /// `AuthorizedKeysFile` inside the fixture directory.
    pub authorized_keys_file: &'a Path,
    /// Single login allowed via `AllowUsers`.
    pub allow_user: &'a str,
}

/// Render an isolated loopback-only `sshd_config`.
///
/// # Errors
///
/// Returns an error if any embedded path or login contains whitespace or control bytes.
pub fn render_sshd_config(params: SshdConfigParams<'_>) -> Result<String, String> {
    render_sshd_config_with_subsystem(params, true)
}

/// Render an isolated loopback-only `sshd_config`, optionally omitting `Subsystem faber-mesh`.
///
/// # Errors
///
/// Returns an error if any embedded path or login contains whitespace or control bytes.
pub fn render_sshd_config_with_subsystem(
    params: SshdConfigParams<'_>,
    include_mesh_subsystem: bool,
) -> Result<String, String> {
    validate_safe_command_path(params.host_key, "host_key")?;
    validate_safe_command_path(params.pid_file, "pid_file")?;
    validate_safe_command_path(params.authorized_keys_file, "authorized_keys_file")?;
    if params.allow_user.is_empty()
        || params
            .allow_user
            .chars()
            .any(|ch| ch.is_whitespace() || ch.is_control())
    {
        return Err("invalid allow_user for sshd_config".to_owned());
    }

    let subsystem_line = if include_mesh_subsystem {
        format!("Subsystem {MESH_SSH_SUBSYSTEM} /usr/bin/false\n")
    } else {
        String::new()
    };

    // `StrictModes no` is required when the temp directory ancestor chain includes `/private/tmp`
    // (`1777` sticky-bit directory on macOS) or `/tmp`, which OpenSSH `StrictModes yes` rejects
    // at preauth. Both the fixture directory (`0700`) and `faber-mesh-stdio` (`0700` socket parent
    // check + same-UID peer check) enforce strict ownership and mode checks independently.
    Ok(format!(
        "\
Port {port}
ListenAddress 127.0.0.1
HostKey {host_key}
PidFile {pid_file}
AuthorizedKeysFile {auth_keys}
StrictModes no
LogLevel DEBUG1
UsePAM no
PubkeyAuthentication yes
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitEmptyPasswords no
PermitRootLogin no
AllowUsers {allow_user}
AllowAgentForwarding no
AllowTcpForwarding no
X11Forwarding no
PermitTTY no
PermitUserEnvironment no
PrintMotd no
PrintLastLog no
{subsystem_line}",
        port = params.port,
        host_key = params.host_key.display(),
        pid_file = params.pid_file.display(),
        auth_keys = params.authorized_keys_file.display(),
        allow_user = params.allow_user,
    ))
}

/// Format one `authorized_keys` line pinning a key to `restrict,command="<bin> --socket <sock>"`.
///
/// # Errors
///
/// Returns an error if either path contains shell metacharacters, quotes, whitespace, or control bytes.
pub fn format_authorized_keys_entry(
    mesh_stdio_bin: &Path,
    socket_path: &Path,
    pubkey_line: &str,
) -> Result<String, String> {
    validate_safe_command_path(mesh_stdio_bin, "faber-mesh-stdio binary")?;
    validate_safe_command_path(socket_path, "socket path")?;
    let trimmed = pubkey_line.trim();
    if trimmed.is_empty() || trimmed.contains('\n') || trimmed.contains('\r') {
        return Err("invalid OpenSSH public key line".to_owned());
    }
    Ok(format!(
        "restrict,command=\"{} --socket {}\" {}",
        mesh_stdio_bin.display(),
        socket_path.display(),
        trimmed
    ))
}

fn validate_safe_command_path(path: &Path, label: &str) -> Result<(), String> {
    let raw = path
        .to_str()
        .ok_or_else(|| format!("{label} is not valid UTF-8"))?;
    if raw.is_empty() || !raw.starts_with('/') {
        return Err(format!("{label} must be a non-empty absolute path"));
    }
    if raw.chars().any(|ch| {
        ch.is_whitespace()
            || ch.is_control()
            || matches!(
                ch,
                '"' | '\'' | '\\' | '$' | '`' | ';' | '&' | '|' | '<' | '>' | '(' | ')'
            )
    }) {
        return Err(format!(
            "{label} contains unsafe shell or whitespace characters"
        ));
    }
    Ok(())
}

fn generate_ed25519_keypair(ssh_keygen_bin: &Path, key_path: &Path) -> Result<String, String> {
    let output = Command::new(ssh_keygen_bin)
        .args(["-t", "ed25519", "-N", "", "-q", "-f"])
        .arg(key_path)
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("LC_ALL", "C")
        .output()
        .map_err(|err| format!("failed spawning ssh-keygen: {err}"))?;
    if !output.status.success() {
        return Err(format!(
            "ssh-keygen failed (status={:?}): {}",
            output.status.code(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    fs::set_permissions(key_path, fs::Permissions::from_mode(0o600))
        .map_err(|err| format!("failed setting 0600 on {}: {err}", key_path.display()))?;

    let mut pub_path = key_path.as_os_str().to_os_string();
    pub_path.push(".pub");
    let pub_text = fs::read_to_string(PathBuf::from(pub_path))
        .map_err(|err| format!("failed reading generated public key: {err}"))?;
    let line = pub_text.trim();
    if line.is_empty() {
        return Err("ssh-keygen produced an empty public key".to_owned());
    }
    Ok(line.to_owned())
}

fn write_private_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .mode(0o600)
        .open(path)
        .map_err(|err| format!("failed creating {}: {err}", path.display()))?;
    file.write_all(bytes)
        .map_err(|err| format!("failed writing {}: {err}", path.display()))?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))
        .map_err(|err| format!("failed setting 0600 on {}: {err}", path.display()))?;
    Ok(())
}

fn pick_loopback_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|err| format!("failed binding ephemeral loopback port: {err}"))?;
    let port = listener
        .local_addr()
        .map_err(|err| format!("failed reading bound loopback port: {err}"))?
        .port();
    drop(listener);
    Ok(port)
}

fn wait_for_sshd_ready(sshd: &mut ChildGuard, port: u16, timeout: Duration) -> Result<(), String> {
    let addr: SocketAddr = format!("127.0.0.1:{port}")
        .parse()
        .map_err(|err| format!("invalid loopback socket addr: {err}"))?;
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = sshd
            .try_wait()
            .map_err(|err| format!("failed polling sshd status: {err}"))?
        {
            return Err(format!("sshd exited prematurely with status {status}"));
        }
        if let Ok(stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(100)) {
            drop(stream);
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "timed out after {}ms waiting for sshd to accept on 127.0.0.1:{port}",
                timeout.as_millis()
            ));
        }
        thread::sleep(Duration::from_millis(20));
    }
}

/// Bind a nonblocking-timeout-capable Unix stream listener inside the `0700` fixture directory.
///
/// # Errors
///
/// Returns an error if binding fails.
pub fn bind_unix_listener(path: &Path) -> Result<UnixListener, String> {
    let listener = UnixListener::bind(path)
        .map_err(|err| format!("failed binding Unix listener at {}: {err}", path.display()))?;
    listener
        .set_nonblocking(true)
        .map_err(|err| format!("failed configuring nonblocking Unix listener: {err}"))?;
    Ok(listener)
}

/// Handle for a background Unix echo listener that shuts down cleanly and reports accept counts.
pub struct EchoServerHandle {
    stop: Arc<AtomicBool>,
    accepted: Arc<AtomicUsize>,
    join: Option<JoinHandle<()>>,
}

impl EchoServerHandle {
    /// Number of accepted client connections observed so far.
    pub fn accepted_count(&self) -> usize {
        self.accepted.load(Ordering::Acquire)
    }

    /// Signal the listener to stop and join its background thread.
    pub fn stop(mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(join) = self.join.take() {
            drop(join.join());
        }
    }
}

impl Drop for EchoServerHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(join) = self.join.take() {
            drop(join.join());
        }
    }
}

/// Spawn a streaming Unix echo listener (optionally prepending a `banner` tag on each connection).
///
/// # Errors
///
/// Returns an error if binding the Unix socket fails.
pub fn spawn_echo_server(
    socket_path: &Path,
    banner: Option<&'static [u8]>,
) -> Result<EchoServerHandle, String> {
    let listener = bind_unix_listener(socket_path)?;
    let stop = Arc::new(AtomicBool::new(false));
    let accepted = Arc::new(AtomicUsize::new(0));
    let stop_flag = Arc::clone(&stop);
    let accepted_count = Arc::clone(&accepted);

    let join = thread::spawn(move || {
        while !stop_flag.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    accepted_count.fetch_add(1, Ordering::Release);
                    drop(stream.set_nonblocking(false));
                    drop(stream.set_read_timeout(Some(Duration::from_secs(5))));
                    drop(stream.set_write_timeout(Some(Duration::from_secs(5))));
                    if let Some(prefix) = banner
                        && stream.write_all(prefix).is_err()
                    {
                        continue;
                    }
                    let mut buf = [0u8; 8192];
                    loop {
                        match stream.read(&mut buf) {
                            Ok(0) => break,
                            Ok(n) => {
                                if stream.write_all(&buf[..n]).is_err() {
                                    break;
                                }
                            }
                            Err(_) => break,
                        }
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    Ok(EchoServerHandle {
        stop,
        accepted,
        join: Some(join),
    })
}

/// Spawn a stalled Unix listener that accepts connections and holds them open without sending bytes.
///
/// # Errors
///
/// Returns an error if binding the Unix socket fails.
pub fn spawn_stalled_server(socket_path: &Path) -> Result<EchoServerHandle, String> {
    let listener = bind_unix_listener(socket_path)?;
    let stop = Arc::new(AtomicBool::new(false));
    let accepted = Arc::new(AtomicUsize::new(0));
    let stop_flag = Arc::clone(&stop);
    let accepted_count = Arc::clone(&accepted);

    let join = thread::spawn(move || {
        let mut held: Vec<UnixStream> = Vec::new();
        while !stop_flag.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((stream, _)) => {
                    accepted_count.fetch_add(1, Ordering::Release);
                    held.push(stream);
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
        drop(held);
    });

    Ok(EchoServerHandle {
        stop,
        accepted,
        join: Some(join),
    })
}
