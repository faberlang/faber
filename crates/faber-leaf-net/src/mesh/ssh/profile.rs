//! Validation and fixed launch-plan construction for explicit SSH mesh dial profiles.

use std::fmt;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::str::FromStr;

/// Fixed OpenSSH client binary path used for every mesh SSH launch plan.
pub const OPENSSH_BIN: &str = "/usr/bin/ssh";

/// Fixed SSH subsystem name invoked on the remote peer.
pub const MESH_SSH_SUBSYSTEM: &str = "faber-mesh";

/// Default TCP port used when `ssh://host` omits an explicit port.
pub const DEFAULT_SSH_PORT: u16 = 22;

/// Default OpenSSH `ConnectTimeout` in seconds.
pub const DEFAULT_CONNECT_TIMEOUT_SECS: u16 = 10;

/// Minimum permitted `ConnectTimeout` in seconds.
pub const MIN_CONNECT_TIMEOUT_SECS: u16 = 1;

/// Maximum permitted `ConnectTimeout` in seconds.
pub const MAX_CONNECT_TIMEOUT_SECS: u16 = 60;

const MAX_DNS_HOSTNAME_LEN: usize = 253;
const MAX_DNS_LABEL_LEN: usize = 63;
const MAX_LOGIN_LEN: usize = 128;

/// Redacted error returned when validating an [`SshEndpoint`] or [`SshDialProfile`].
///
/// Both [`fmt::Display`] and [`fmt::Debug`] emit static category messages and
/// never embed caller-supplied hosts, logins, or file paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SshProfileError {
    /// Endpoint URI does not begin with exact lowercase `ssh://`.
    InvalidScheme,
    /// Endpoint host is missing, malformed, unbracketed IPv6, or begins with `-`.
    InvalidHost,
    /// Endpoint port is malformed, zero, has a sign or leading zero, or exceeds `65535`.
    InvalidPort,
    /// Login name is empty, begins with `-`, or contains disallowed characters.
    InvalidLogin,
    /// Identity file path is empty, relative, contains `..` or `~`, or begins with `-`.
    InvalidIdentityPath,
    /// Known-hosts file path is empty, relative, contains `..` or `~`, or begins with `-`.
    InvalidKnownHostsPath,
    /// Connect timeout is outside `1..=60` seconds.
    InvalidTimeout,
    /// Input contains whitespace, control characters, quotes, backslashes, `%`, or URI authority extras.
    AmbiguousValue,
}

impl fmt::Display for SshProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::InvalidScheme => "ssh endpoint must use exact lowercase ssh:// scheme",
            Self::InvalidHost => "ssh endpoint host is invalid",
            Self::InvalidPort => "ssh endpoint port must be an explicit integer in 1..=65535",
            Self::InvalidLogin => "ssh login name is invalid",
            Self::InvalidIdentityPath => "ssh identity path must be a clean absolute path",
            Self::InvalidKnownHostsPath => "ssh known_hosts path must be a clean absolute path",
            Self::InvalidTimeout => "ssh connect timeout must be between 1 and 60 seconds",
            Self::AmbiguousValue => {
                "ssh profile value contains whitespace, control, quote, escape, token, or extra URI characters"
            }
        };
        f.write_str(message)
    }
}

impl std::error::Error for SshProfileError {}

/// Validated `ssh://host[:port]` dial target.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct SshEndpoint {
    host: String,
    port: u16,
    is_ipv6: bool,
}

impl SshEndpoint {
    /// Parse and validate an explicit `ssh://host[:port]` endpoint string.
    ///
    /// # Errors
    ///
    /// Returns [`SshProfileError`] if the scheme is not exact lowercase `ssh://`,
    /// the authority contains userinfo, paths, queries, fragments, whitespace,
    /// control bytes, quotes, backslashes, or `%`, or the host or port is
    /// invalid.
    pub fn parse(raw: &str) -> Result<Self, SshProfileError> {
        let Some(authority) = raw.strip_prefix("ssh://") else {
            return Err(SshProfileError::InvalidScheme);
        };
        if has_ambiguous_chars(raw)
            || authority.contains('@')
            || authority.contains('/')
            || authority.contains('?')
            || authority.contains('#')
        {
            return Err(SshProfileError::AmbiguousValue);
        }
        if authority.is_empty() {
            return Err(SshProfileError::InvalidHost);
        }

        if let Some(rest) = authority.strip_prefix('[') {
            let Some((addr, tail)) = rest.split_once(']') else {
                return Err(SshProfileError::InvalidHost);
            };
            if addr.is_empty() || addr.parse::<Ipv6Addr>().is_err() {
                return Err(SshProfileError::InvalidHost);
            }
            let port = if tail.is_empty() {
                DEFAULT_SSH_PORT
            } else if let Some(port_str) = tail.strip_prefix(':') {
                parse_port(port_str)?
            } else {
                return Err(SshProfileError::InvalidHost);
            };
            return Ok(Self {
                host: addr.to_ascii_lowercase(),
                port,
                is_ipv6: true,
            });
        }

        if authority.contains(']') {
            return Err(SshProfileError::InvalidHost);
        }

        let (host_raw, port) = if let Some((host_part, port_part)) = authority.split_once(':') {
            if port_part.contains(':') {
                return Err(SshProfileError::InvalidHost);
            }
            if host_part.is_empty() {
                return Err(SshProfileError::InvalidHost);
            }
            (host_part, parse_port(port_part)?)
        } else {
            (authority, DEFAULT_SSH_PORT)
        };

        let host = validate_dns_or_ipv4(host_raw)?;
        Ok(Self {
            host,
            port,
            is_ipv6: false,
        })
    }

    /// Validated destination host string (unbracketed for IPv6 literals).
    #[must_use]
    pub fn host(&self) -> &str {
        &self.host
    }

    /// Validated TCP destination port (`1..=65535`).
    #[must_use]
    pub const fn port(&self) -> u16 {
        self.port
    }

    /// Whether [`Self::host`] is an IPv6 address literal.
    #[must_use]
    pub const fn is_ipv6(&self) -> bool {
        self.is_ipv6
    }
}

impl FromStr for SshEndpoint {
    type Err = SshProfileError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl fmt::Debug for SshEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SshEndpoint")
            .field("host", &"<redacted>")
            .field("port", &self.port)
            .field("is_ipv6", &self.is_ipv6)
            .finish()
    }
}

impl fmt::Display for SshEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_ipv6 {
            write!(f, "ssh://[{}]:{}", self.host, self.port)
        } else {
            write!(f, "ssh://{}:{}", self.host, self.port)
        }
    }
}

/// Validated noninteractive SSH client dial profile for `faber:mesh`.
///
/// Profiles enforce explicit public-key authentication, pinned `known_hosts`
/// verification, clean absolute paths, and zero ambient shell/config input.
#[derive(Clone, PartialEq, Eq)]
pub struct SshDialProfile {
    endpoint: SshEndpoint,
    login: String,
    identity_file: PathBuf,
    known_hosts_file: PathBuf,
    connect_timeout_secs: u16,
}

impl SshDialProfile {
    /// Validate and construct an [`SshDialProfile`] with the default timeout
    /// ([`DEFAULT_CONNECT_TIMEOUT_SECS`]).
    ///
    /// # Errors
    ///
    /// Returns [`SshProfileError`] if the endpoint, login, identity path, or
    /// known-hosts path fails strict validation.
    pub fn new(
        endpoint: &str,
        login: &str,
        identity_file: impl AsRef<Path>,
        known_hosts_file: impl AsRef<Path>,
    ) -> Result<Self, SshProfileError> {
        let parsed = SshEndpoint::parse(endpoint)?;
        Self::from_endpoint(parsed, login, identity_file, known_hosts_file)
    }

    /// Validate and construct an [`SshDialProfile`] from a pre-parsed [`SshEndpoint`].
    ///
    /// # Errors
    ///
    /// Returns [`SshProfileError`] if the login, identity path, or known-hosts
    /// path fails strict validation.
    pub fn from_endpoint(
        endpoint: SshEndpoint,
        login: &str,
        identity_file: impl AsRef<Path>,
        known_hosts_file: impl AsRef<Path>,
    ) -> Result<Self, SshProfileError> {
        validate_login(login)?;
        let identity_path =
            validate_absolute_path(identity_file.as_ref(), SshProfileError::InvalidIdentityPath)?;
        let known_hosts_path = validate_absolute_path(
            known_hosts_file.as_ref(),
            SshProfileError::InvalidKnownHostsPath,
        )?;
        Ok(Self {
            endpoint,
            login: login.to_owned(),
            identity_file: identity_path,
            known_hosts_file: known_hosts_path,
            connect_timeout_secs: DEFAULT_CONNECT_TIMEOUT_SECS,
        })
    }

    /// Override `ConnectTimeout` in seconds (`1..=60`).
    ///
    /// # Errors
    ///
    /// Returns [`SshProfileError::InvalidTimeout`] when `secs` is `0` or
    /// exceeds [`MAX_CONNECT_TIMEOUT_SECS`].
    pub fn with_connect_timeout_secs(mut self, secs: u16) -> Result<Self, SshProfileError> {
        if !(MIN_CONNECT_TIMEOUT_SECS..=MAX_CONNECT_TIMEOUT_SECS).contains(&secs) {
            return Err(SshProfileError::InvalidTimeout);
        }
        self.connect_timeout_secs = secs;
        Ok(self)
    }

    /// Validated dial endpoint.
    #[must_use]
    pub const fn endpoint(&self) -> &SshEndpoint {
        &self.endpoint
    }

    /// Validated SSH login user name.
    #[must_use]
    pub fn login(&self) -> &str {
        &self.login
    }

    /// Validated absolute path to the client private key identity file.
    #[must_use]
    pub fn identity_file(&self) -> &Path {
        &self.identity_file
    }

    /// Validated absolute path to the pinned `known_hosts` file.
    #[must_use]
    pub fn known_hosts_file(&self) -> &Path {
        &self.known_hosts_file
    }

    /// Validated `ConnectTimeout` value in seconds.
    #[must_use]
    pub const fn connect_timeout_secs(&self) -> u16 {
        self.connect_timeout_secs
    }

    /// Build a pure in-memory OpenSSH launch plan with ambient config disabled.
    ///
    /// Does not spawn any subprocess or touch the filesystem.
    #[must_use]
    pub fn build_launch_plan(&self) -> SshLaunchPlan {
        let user_known_hosts = format!("UserKnownHostsFile={}", self.known_hosts_file.display());
        let connect_timeout = format!("ConnectTimeout={}", self.connect_timeout_secs);
        let identity_arg = self.identity_file.to_string_lossy().into_owned();
        let port_arg = self.endpoint.port.to_string();

        let args = vec![
            "-F".to_owned(),
            "/dev/null".to_owned(),
            "-T".to_owned(),
            "-e".to_owned(),
            "none".to_owned(),
            "-x".to_owned(),
            "-a".to_owned(),
            "-k".to_owned(),
            "-o".to_owned(),
            "BatchMode=yes".to_owned(),
            "-o".to_owned(),
            "StrictHostKeyChecking=yes".to_owned(),
            "-o".to_owned(),
            "UpdateHostKeys=no".to_owned(),
            "-o".to_owned(),
            "GlobalKnownHostsFile=/dev/null".to_owned(),
            "-o".to_owned(),
            user_known_hosts,
            "-o".to_owned(),
            "IdentitiesOnly=yes".to_owned(),
            "-o".to_owned(),
            "IdentityAgent=none".to_owned(),
            "-o".to_owned(),
            "PreferredAuthentications=publickey".to_owned(),
            "-o".to_owned(),
            "PubkeyAuthentication=yes".to_owned(),
            "-o".to_owned(),
            "PasswordAuthentication=no".to_owned(),
            "-o".to_owned(),
            "KbdInteractiveAuthentication=no".to_owned(),
            "-o".to_owned(),
            "GSSAPIAuthentication=no".to_owned(),
            "-o".to_owned(),
            "HostbasedAuthentication=no".to_owned(),
            "-o".to_owned(),
            "ClearAllForwardings=yes".to_owned(),
            "-o".to_owned(),
            "ForwardAgent=no".to_owned(),
            "-o".to_owned(),
            "ForwardX11=no".to_owned(),
            "-o".to_owned(),
            "ProxyCommand=none".to_owned(),
            "-o".to_owned(),
            "ProxyJump=none".to_owned(),
            "-o".to_owned(),
            "ControlMaster=no".to_owned(),
            "-o".to_owned(),
            "ControlPath=none".to_owned(),
            "-o".to_owned(),
            "ControlPersist=no".to_owned(),
            "-o".to_owned(),
            "RequestTTY=no".to_owned(),
            "-o".to_owned(),
            "RemoteCommand=none".to_owned(),
            "-o".to_owned(),
            "PermitLocalCommand=no".to_owned(),
            "-o".to_owned(),
            "CanonicalizeHostname=no".to_owned(),
            "-o".to_owned(),
            "EscapeChar=none".to_owned(),
            "-o".to_owned(),
            "ExitOnForwardFailure=yes".to_owned(),
            "-o".to_owned(),
            connect_timeout,
            "-i".to_owned(),
            identity_arg,
            "-l".to_owned(),
            self.login.clone(),
            "-p".to_owned(),
            port_arg,
            "-s".to_owned(),
            "--".to_owned(),
            self.endpoint.host.clone(),
            MESH_SSH_SUBSYSTEM.to_owned(),
        ];

        let env = vec![
            ("PATH".to_owned(), "/usr/bin:/bin".to_owned()),
            ("LC_ALL".to_owned(), "C".to_owned()),
        ];

        SshLaunchPlan {
            program: OPENSSH_BIN,
            args,
            env,
        }
    }
}

impl fmt::Debug for SshDialProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SshDialProfile")
            .field("endpoint", &self.endpoint)
            .field("login", &"<redacted>")
            .field("identity_file", &"<redacted>")
            .field("known_hosts_file", &"<redacted>")
            .field("connect_timeout_secs", &self.connect_timeout_secs)
            .finish()
    }
}

/// Pure in-memory OpenSSH invocation plan produced by [`SshDialProfile::build_launch_plan`].
///
/// Leaves stdin open (`-n` is never passed) so FCH1 frames stream cleanly over
/// stdin and stdout, while stderr stays separate and inherited SSH environment
/// variables are cleared.
#[derive(Clone, PartialEq, Eq)]
pub struct SshLaunchPlan {
    program: &'static str,
    args: Vec<String>,
    env: Vec<(String, String)>,
}

impl SshLaunchPlan {
    /// Fixed executable path ([`OPENSSH_BIN`]).
    #[must_use]
    pub const fn program(&self) -> &'static str {
        self.program
    }

    /// Fixed argument vector passed to `/usr/bin/ssh`.
    #[must_use]
    pub fn args(&self) -> &[String] {
        &self.args
    }

    /// Minimal sanitized environment key/value pairs.
    #[must_use]
    pub fn env(&self) -> &[(String, String)] {
        &self.env
    }

    /// Construct a `std::process::Command` with a cleared environment and
    /// separate piped `stdin`, `stdout`, and `stderr`, without spawning it.
    #[must_use]
    pub fn to_command(&self) -> Command {
        let mut cmd = Command::new(self.program);
        cmd.args(&self.args);
        cmd.env_clear();
        for (key, value) in &self.env {
            cmd.env(key, value);
        }
        cmd.stdin(Stdio::piped());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        cmd
    }
}

impl fmt::Debug for SshLaunchPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SshLaunchPlan")
            .field("program", &self.program)
            .field("arg_count", &self.args.len())
            .field("env_count", &self.env.len())
            .finish_non_exhaustive()
    }
}

fn has_ambiguous_chars(value: &str) -> bool {
    value.chars().any(|ch| {
        ch.is_whitespace()
            || ch.is_control()
            || matches!(ch, '%' | '\'' | '"' | '\\')
            || !ch.is_ascii()
    })
}

fn has_ambiguous_path_chars(value: &str) -> bool {
    value
        .chars()
        .any(|ch| ch.is_whitespace() || ch.is_control() || matches!(ch, '%' | '\'' | '"' | '\\'))
}

fn parse_port(raw: &str) -> Result<u16, SshProfileError> {
    if raw.is_empty() || raw.starts_with('0') || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(SshProfileError::InvalidPort);
    }
    raw.parse::<u16>()
        .ok()
        .filter(|&port| port != 0)
        .ok_or(SshProfileError::InvalidPort)
}

fn validate_dns_or_ipv4(raw: &str) -> Result<String, SshProfileError> {
    if raw.is_empty() || raw.starts_with('-') {
        return Err(SshProfileError::InvalidHost);
    }
    if raw.parse::<Ipv4Addr>().is_ok() {
        return Ok(raw.to_owned());
    }
    let normalized = raw.strip_suffix('.').unwrap_or(raw);
    if normalized.is_empty()
        || normalized.len() > MAX_DNS_HOSTNAME_LEN
        || normalized.bytes().all(|b| b.is_ascii_digit() || b == b'.')
    {
        return Err(SshProfileError::InvalidHost);
    }
    let mut last_label = "";
    for label in normalized.split('.') {
        let bytes = label.as_bytes();
        if bytes.is_empty()
            || bytes.len() > MAX_DNS_LABEL_LEN
            || !bytes[0].is_ascii_alphanumeric()
            || !bytes[bytes.len() - 1].is_ascii_alphanumeric()
            || !bytes
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || *b == b'-')
        {
            return Err(SshProfileError::InvalidHost);
        }
        last_label = label;
    }
    if last_label.bytes().all(|b| b.is_ascii_digit()) {
        return Err(SshProfileError::InvalidHost);
    }
    Ok(raw.to_ascii_lowercase())
}

fn validate_login(login: &str) -> Result<(), SshProfileError> {
    if has_ambiguous_chars(login) {
        return Err(SshProfileError::AmbiguousValue);
    }
    if login.is_empty()
        || login.len() > MAX_LOGIN_LEN
        || login.starts_with('-')
        || login == "."
        || login == ".."
        || !login
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(SshProfileError::InvalidLogin);
    }
    Ok(())
}

fn validate_absolute_path(
    path: &Path,
    invalid_err: SshProfileError,
) -> Result<PathBuf, SshProfileError> {
    let raw = path.to_str().ok_or(invalid_err)?;
    if has_ambiguous_path_chars(raw) {
        return Err(SshProfileError::AmbiguousValue);
    }
    if raw.is_empty()
        || !raw.starts_with('/')
        || raw.contains('~')
        || raw.split('/').any(|seg| seg == "..")
    {
        return Err(invalid_err);
    }
    Ok(PathBuf::from(raw))
}

#[cfg(test)]
#[path = "profile_test.rs"]
mod profile_tests;
