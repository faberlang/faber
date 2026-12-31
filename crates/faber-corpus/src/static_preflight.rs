//! Bounded, synchronous transport for the optional resident static checker.
//!
//! No background reader threads survive this operation: the coordinator may later fork a JIT.

use super::isolation::{self, ResourceLimits};
use super::manifest::TargetContract;
use serde_json::{Value, json};
use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;

fn bounded(message: &str) -> String {
    message
        .chars()
        .take(256)
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

pub(super) struct Preflight {
    #[cfg(unix)]
    resident: Option<unix::Resident>,
    identity: Option<Value>,
    c_context: Option<(PathBuf, String, Value)>,
    go_context: Option<(PathBuf, String, Value)>,
    c_unavailable: bool,
    go_unavailable: bool,
    failure: Option<String>,
    note: Option<String>,
}

impl Preflight {
    pub(super) fn new(path: &Path) -> Self {
        #[cfg(unix)]
        {
            let (resident, failure) = match unix::Resident::spawn(path) {
                Ok(resident) => (Some(resident), None),
                Err(error) => (None, Some(format!("unavailable: {}", bounded(&error)))),
            };
            Self {
                resident,
                identity: None,
                c_context: None,
                go_context: None,
                c_unavailable: false,
                go_unavailable: false,
                failure,
                note: None,
            }
        }
        #[cfg(not(unix))]
        {
            let _unused = path;
            Self {
                identity: None,
                c_context: None,
                go_context: None,
                c_unavailable: false,
                go_unavailable: false,
                failure: Some("unavailable on this host".to_owned()),
                note: None,
            }
        }
    }

    pub(super) fn note_fallback(&mut self, _language: &str) {
        if self.note.is_none() {
            self.note = Some(self.failure.clone().unwrap_or_else(|| {
                "unavailable: incompatible context or diagnostic oracle".to_owned()
            }));
        }
    }

    pub(super) fn take_note(&mut self) -> Option<String> {
        self.note.take()
    }

    fn request(
        &mut self,
        language: &str,
        source: &str,
        context: Value,
        timeout: Duration,
    ) -> Option<Value> {
        #[cfg(unix)]
        {
            let result = self
                .resident
                .as_mut()?
                .request(language, source, context, timeout);
            match result {
                Ok(value) => Some(value),
                Err(error) => {
                    self.failure = Some(format!("unavailable: {}", bounded(&error)));
                    self.resident = None;
                    None
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _unused = (language, source, context, timeout);
            None
        }
    }

    fn identity(&mut self) -> Option<Value> {
        if self.identity.is_none() {
            let response = self.request("identity", "", json!({}), Duration::from_secs(5))?;
            if response["status"] != "identity" {
                self.failure = Some("unavailable: helper identity unsupported".to_owned());
                #[cfg(unix)]
                {
                    self.resident = None;
                }
                return None;
            }
            self.identity = Some(response["identity"].clone());
        }
        self.identity.clone()
    }

    fn judge(
        &mut self,
        language: &str,
        source: &str,
        context: Value,
        contract: &TargetContract,
    ) -> Option<String> {
        if (language == "c" && self.c_unavailable) || (language == "go" && self.go_unavailable) {
            return None;
        }
        // A checker diagnostic cannot prove the ordinary compiler's token or refusal oracle.
        if !contract.reject_tokens.is_empty()
            || !contract.stderr_contains.is_empty()
            || super::named_capability_refusal(source).is_some()
        {
            return None;
        }
        let response = self.request(
            language,
            source,
            context,
            contract.setup_timeout.min(Duration::from_secs(50)),
        )?;
        match response["status"].as_str()? {
            "rejected" => {
                let diag = response["diagnostic"].as_str()?;
                if diag.is_empty() || super::named_capability_refusal(diag).is_some() {
                    return None;
                }
                self.note = Some("rejected: skipped ordinary build".to_owned());
                Some(format!("{language} static preflight rejected: {diag}"))
            }
            "unavailable" => {
                if language == "c" {
                    self.c_unavailable = true;
                } else {
                    self.go_unavailable = true;
                }
                self.note = Some(format!(
                    "unavailable: {}",
                    bounded(response["diagnostic"].as_str().unwrap_or("unknown"))
                ));
                None
            }
            "accepted" => {
                self.note = Some("accepted: using ordinary build".to_owned());
                None
            }
            _ => None,
        }
    }

    pub(super) fn check_c(
        &mut self,
        cc: &Path,
        include: &Path,
        header: Option<&Path>,
        source: &[u8],
        contract: &TargetContract,
        work: &Path,
        limits: &ResourceLimits,
    ) -> Option<String> {
        if super::named_capability_refusal(&work.to_string_lossy()).is_some() {
            return None;
        }
        let source = std::str::from_utf8(source).ok()?;
        let pch = header?.with_extension("h.pch");
        if !pch.is_file() {
            return None;
        }
        let fingerprint = format!("{}:{}", fingerprint(include)?, tool_stamp(cc)?);
        let context = if let Some((old_cc, old_fingerprint, context)) = &self.c_context {
            if old_cc != cc || old_fingerprint != &fingerprint {
                return None;
            }
            context.clone()
        } else {
            let identity = self.identity()?;
            let version = probe(cc, &["--version"], work, work, limits)?;
            let include_arg = include.to_str()?;
            let driver = probe_stderr(
                cc,
                &[
                    "-###",
                    "-O0",
                    "-pthread",
                    "-I",
                    include_arg,
                    "-x",
                    "c",
                    "-c",
                    "/dev/null",
                ],
                work,
                work,
                limits,
            )?;
            let target = driver_arg(&driver, "-triple")?;
            if version.lines().next()? != identity["clang_version"].as_str()?
                || target != identity["clang_target"].as_str()?
            {
                return None;
            }
            let resource = probe(cc, &["-print-resource-dir"], work, work, limits)?;
            let sysroot = driver_arg(&driver, "-isysroot")
                .or_else(|| (!cfg!(target_os = "macos")).then_some("/"))?;
            let resource = std::fs::canonicalize(resource.trim()).ok()?;
            let sysroot = std::fs::canonicalize(sysroot).ok()?;
            let context = json!({"pch":pch.canonicalize().ok()?, "include_dir":include.canonicalize().ok()?, "sysroot":sysroot, "resource_dir":resource});
            self.c_context = Some((cc.to_path_buf(), fingerprint, context.clone()));
            context
        };
        self.judge("c", source, context, contract)
    }

    pub(super) fn check_go(
        &mut self,
        go: &Path,
        runtime: Option<&Path>,
        source: &str,
        contract: &TargetContract,
        work: &Path,
        build_dir: &Path,
        limits: &ResourceLimits,
    ) -> Option<String> {
        if super::named_capability_refusal(&work.to_string_lossy()).is_some() {
            return None;
        }
        let runtime = runtime?.canonicalize().ok()?;
        // Different module graphs can change import data. Restrict reuse to the dependency-free
        // runtime module and the same workspace/toolchain settings as the staged build.
        let module = std::fs::read_to_string(runtime.join("go.mod")).ok()?;
        let lines: Vec<_> = module
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if lines != ["module faber/rt", "go 1.22"] {
            return None;
        }
        let fingerprint = format!("{}:{}", fingerprint(&runtime)?, tool_stamp(go)?);
        let context = if let Some((old_runtime, old_fingerprint, context)) = &self.go_context {
            if old_runtime != &runtime || old_fingerprint != &fingerprint {
                return None;
            }
            context.clone()
        } else {
            let identity = self.identity()?;
            let args = [
                "env",
                "-json",
                "GOVERSION",
                "GOOS",
                "GOARCH",
                "GOWORK",
                "GOTOOLCHAIN",
                "GOEXPERIMENT",
            ];
            let runtime_env: Value =
                serde_json::from_str(&probe(go, &args, work, &runtime, limits)?).ok()?;
            let build_env: Value =
                serde_json::from_str(&probe(go, &args, work, build_dir, limits)?).ok()?;
            if runtime_env != build_env || runtime_env["GOVERSION"] != identity["go_version"] {
                return None;
            }
            if runtime_env["GOEXPERIMENT"] != "" {
                return None;
            }
            let arch = runtime_env["GOARCH"].as_str()?;
            let context = json!({"runtime_dir":runtime, "go_version":"go1.22", "go_arch":arch});
            self.go_context = Some((runtime, fingerprint, context.clone()));
            context
        };
        self.judge("go", source, context, contract)
    }
}

fn probe(
    executable: &Path,
    args: &[&str],
    work: &Path,
    cwd: &Path,
    limits: &ResourceLimits,
) -> Option<String> {
    let (stdout, _) = probe_streams(executable, args, work, cwd, limits)?;
    Some(stdout)
}

fn probe_stderr(
    executable: &Path,
    args: &[&str],
    work: &Path,
    cwd: &Path,
    limits: &ResourceLimits,
) -> Option<String> {
    let (_, stderr) = probe_streams(executable, args, work, cwd, limits)?;
    Some(stderr)
}

fn probe_streams(
    executable: &Path,
    args: &[&str],
    work: &Path,
    cwd: &Path,
    limits: &ResourceLimits,
) -> Option<(String, String)> {
    let mut command = std::process::Command::new(executable);
    command
        .args(args)
        .current_dir(cwd)
        .env("GOFLAGS", "-buildvcs=false");
    let mut limits = limits.clone();
    limits.wall_timeout = Duration::from_secs(5);
    limits.preserve_cwd = true;
    limits.max_file_bytes = None;
    let run = isolation::run_isolated(
        work,
        &isolation::JobKey::new("preflight-probe", "tool", 0),
        &limits,
        &mut command,
    )
    .ok()?;
    if !matches!(run.outcome, isolation::RunOutcome::Exited { code: 0 })
        || !run.overflow_reports().is_empty()
    {
        return None;
    }
    Some((
        String::from_utf8(run.stdout).ok()?,
        String::from_utf8(run.stderr).ok()?,
    ))
}

// Clang's -### output quotes each argument. Reject escaped forms instead of guessing.
fn driver_arg<'a>(output: &'a str, flag: &str) -> Option<&'a str> {
    let line = output.lines().find(|line| line.contains("\"-cc1\""))?;
    if line.contains('\\') {
        return None;
    }
    let tokens: Vec<_> = line.split('"').skip(1).step_by(2).collect();
    let i = tokens.iter().position(|token| *token == flag)?;
    tokens.get(i + 1).copied().filter(|s| !s.is_empty())
}

// Bound the snapshot and reject symlinks; changes invalidate the resident import/PCH context.
fn fingerprint(root: &Path) -> Option<String> {
    fn visit(root: &Path, path: &Path, data: &mut Vec<u8>) -> Option<()> {
        let mut entries = std::fs::read_dir(path)
            .ok()?
            .collect::<Result<Vec<_>, _>>()
            .ok()?;
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let ty = entry.file_type().ok()?;
            if ty.is_symlink() {
                return None;
            }
            let path = entry.path();
            let name = path.strip_prefix(root).ok()?.as_os_str().as_encoded_bytes();
            data.extend_from_slice(&name.len().to_le_bytes());
            data.extend_from_slice(name);
            let meta = entry.metadata().ok()?;
            data.extend_from_slice(&meta.len().to_le_bytes());
            data.extend_from_slice(
                &meta
                    .modified()
                    .ok()?
                    .duration_since(std::time::UNIX_EPOCH)
                    .ok()?
                    .as_nanos()
                    .to_le_bytes(),
            );
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                data.extend_from_slice(&meta.dev().to_le_bytes());
                data.extend_from_slice(&meta.ino().to_le_bytes());
                data.extend_from_slice(&meta.ctime().to_le_bytes());
                data.extend_from_slice(&meta.ctime_nsec().to_le_bytes());
            }
            if data.len() > 4 * 1024 * 1024 {
                return None;
            }
            if ty.is_dir() {
                visit(root, &path, data)?;
            } else if !ty.is_file() {
                return None;
            }
        }
        Some(())
    }
    let mut data = Vec::new();
    visit(root, root, &mut data)?;
    Some(handroll::sha256_hex(&data))
}

fn tool_stamp(path: &Path) -> Option<String> {
    let path = path.canonicalize().ok()?;
    let meta = std::fs::metadata(&path).ok()?;
    #[cfg(unix)]
    let identity = {
        use std::os::unix::fs::MetadataExt;
        format!(
            "{}:{}:{}:{}",
            meta.dev(),
            meta.ino(),
            meta.ctime(),
            meta.ctime_nsec()
        )
    };
    #[cfg(not(unix))]
    let identity = String::new();
    Some(format!(
        "{}:{}:{}:{}",
        path.display(),
        meta.len(),
        meta.modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_nanos(),
        identity
    ))
}

#[cfg(unix)]
mod unix {
    use serde_json::{Value, json};
    use std::io::{Read, Write};
    use std::os::fd::AsRawFd;
    use std::os::unix::process::CommandExt;
    use std::path::Path;
    use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
    use std::time::{Duration, Instant};

    const MAX_REQUEST: usize = 8 * 1024 * 1024;
    const MAX_RESPONSE: usize = 128 * 1024;

    pub(super) struct Resident {
        child: Child,
        input: ChildStdin,
        output: ChildStdout,
        _control_fds: super::super::fork_control::ControlFdGuard,
        next_id: u64,
    }

    fn nonblocking(fd: i32) -> std::io::Result<()> {
        // SAFETY: fcntl only reads and updates flags on this live owned descriptor.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags == -1 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } == -1
        {
            return Err(std::io::Error::last_os_error());
        }
        let descriptor_flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        if descriptor_flags == -1
            || unsafe { libc::fcntl(fd, libc::F_SETFD, descriptor_flags | libc::FD_CLOEXEC) } == -1
        {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }

    impl Resident {
        #[cfg(test)]
        pub(super) fn descriptors(&self) -> [i32; 2] {
            [self.input.as_raw_fd(), self.output.as_raw_fd()]
        }

        pub(super) fn spawn(path: &Path) -> Result<Self, String> {
            let mut child = Command::new(path)
                .process_group(0)
                .env("GOFLAGS", "-buildvcs=false")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| e.to_string())?;
            let input = child.stdin.take().ok_or("missing checker stdin")?;
            let output = child.stdout.take().ok_or("missing checker stdout")?;
            if let Err(e) =
                nonblocking(input.as_raw_fd()).and_then(|()| nonblocking(output.as_raw_fd()))
            {
                drop(child.kill());
                drop(child.wait());
                return Err(e.to_string());
            }
            let control_fds = match super::super::fork_control::register_preflight(
                input.as_raw_fd(),
                output.as_raw_fd(),
            ) {
                Ok(guard) => guard,
                Err(error) => {
                    drop(child.kill());
                    drop(child.wait());
                    return Err(error.to_owned());
                }
            };
            Ok(Self {
                child,
                input,
                output,
                _control_fds: control_fds,
                next_id: 0,
            })
        }

        pub(super) fn request(
            &mut self,
            language: &str,
            source: &str,
            context: Value,
            timeout: Duration,
        ) -> Result<Value, String> {
            self.next_id += 1;
            let id = self.next_id.to_string();
            let mut request = serde_json::to_vec(&json!({"version":1, "id":id, "language":language, "source":source, "context":context})).map_err(|e| e.to_string())?;
            request.push(b'\n');
            if request.len() > MAX_REQUEST {
                return Err("checker request exceeds 8 MiB".into());
            }
            let deadline = Instant::now() + timeout;
            let mut sent = 0;
            let mut response = Vec::new();
            loop {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Err("checker timed out".into());
                }
                let mut fds = [
                    libc::pollfd {
                        fd: self.input.as_raw_fd(),
                        events: if sent < request.len() {
                            libc::POLLOUT
                        } else {
                            0
                        },
                        revents: 0,
                    },
                    libc::pollfd {
                        fd: self.output.as_raw_fd(),
                        events: libc::POLLIN,
                        revents: 0,
                    },
                ];
                let ms = left.as_millis().min(i32::MAX as u128).max(1) as i32;
                // SAFETY: fds points to two valid pollfd structures for the duration of the call.
                let ready = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, ms) };
                if ready < 0 {
                    let e = std::io::Error::last_os_error();
                    if e.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(e.to_string());
                }
                if fds[0].revents & libc::POLLOUT != 0 && sent < request.len() {
                    match self.input.write(&request[sent..]) {
                        Ok(0) => return Err("checker closed stdin".into()),
                        Ok(n) => sent += n,
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                        Err(e) => return Err(e.to_string()),
                    }
                }
                if fds[1].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0 {
                    let mut buf = [0; 8192];
                    match self.output.read(&mut buf) {
                        Ok(0) => return Err("checker closed stdout".into()),
                        Ok(n) => response.extend_from_slice(&buf[..n]),
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                        Err(e) => return Err(e.to_string()),
                    }
                    if response.len() > MAX_RESPONSE {
                        return Err("checker response too large".into());
                    }
                    if response.ends_with(b"\n") {
                        if sent != request.len() {
                            return Err("checker responded before request was sent".into());
                        }
                        let value: Value =
                            serde_json::from_slice(&response).map_err(|e| e.to_string())?;
                        if value["version"] != 1 || value["id"] != id {
                            return Err("checker response identity mismatch".into());
                        }
                        let status = value["status"].as_str().ok_or("checker missing status")?;
                        let diagnostic = value["diagnostic"]
                            .as_str()
                            .ok_or("checker missing diagnostic")?;
                        if !matches!(status, "accepted" | "rejected" | "unavailable" | "identity") {
                            return Err("unknown checker status".into());
                        }
                        let _unused_diag = diagnostic;
                        return Ok(value);
                    }
                }
                if fds[0].revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL) != 0 {
                    return Err("checker stdin failed".into());
                }
            }
        }
    }
    impl Drop for Resident {
        fn drop(&mut self) {
            // SAFETY: the child is the leader of its own process group. Kill descendants such
            // as go list as well, so a timed-out context does not outlive the checker.
            unsafe {
                libc::kill(-(self.child.id() as i32), libc::SIGKILL);
            }
            drop(self.child.wait());
        }
    }
}

#[cfg(all(test, unix))]
#[path = "static_preflight_test.rs"]
mod tests;
