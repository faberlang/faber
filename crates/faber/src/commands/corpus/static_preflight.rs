//! Bounded, synchronous transport for the optional resident static checker.
//!
//! No background reader threads survive this operation: the coordinator may later fork a JIT.

use super::isolation::{self, ResourceLimits};
use super::manifest::TargetContract;
use serde_json::{Value, json};
use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;

pub(super) struct Preflight {
    #[cfg(unix)]
    resident: Option<unix::Resident>,
    identity: Option<Value>,
    c_context: Option<(PathBuf, String, Value)>,
    go_context: Option<(PathBuf, String, Value)>,
    c_noted: bool,
    go_noted: bool,
}

impl Preflight {
    pub(super) fn new(path: &Path) -> Self {
        #[cfg(unix)]
        {
            let resident = match unix::Resident::spawn(path) {
                Ok(resident) => Some(resident),
                Err(error) => {
                    eprintln!("static preflight unavailable ({error}); using ordinary builds");
                    None
                }
            };
            Self {
                resident,
                identity: None,
                c_context: None,
                go_context: None,
                c_noted: false,
                go_noted: false,
            }
        }
        #[cfg(not(unix))]
        {
            let _ = path;
            eprintln!("static preflight unavailable on this host; using ordinary builds");
            Self {
                identity: None,
                c_context: None,
                go_context: None,
                c_noted: false,
                go_noted: false,
            }
        }
    }

    pub(super) fn note_fallback(&mut self, language: &str) {
        let noted = if language == "c" {
            &mut self.c_noted
        } else {
            &mut self.go_noted
        };
        if !*noted {
            eprintln!("static preflight {language}: no definitive rejection; using ordinary build");
            *noted = true;
        }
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
                    eprintln!("static preflight unavailable ({error}); using ordinary builds");
                    self.resident = None;
                    None
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (language, source, context, timeout);
            None
        }
    }

    fn identity(&mut self) -> Option<Value> {
        if self.identity.is_none() {
            let response = self.request("identity", "", json!({}), Duration::from_secs(5))?;
            if response["status"] != "identity" {
                eprintln!("static preflight identity unavailable; using ordinary builds");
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
                Some(format!("{language} static preflight rejected: {diag}"))
            }
            "unavailable" => {
                eprintln!(
                    "static preflight {language} unavailable: {}; using ordinary build",
                    response["diagnostic"].as_str().unwrap_or("unknown")
                );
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
            data.extend_from_slice(path.strip_prefix(root).ok()?.as_os_str().as_encoded_bytes());
            data.push(0);
            if ty.is_dir() {
                visit(root, &path, data)?;
            } else if ty.is_file() {
                if path
                    .extension()
                    .is_some_and(|ext| ext == "pch" || ext == "gch")
                {
                    let meta = std::fs::metadata(path).ok()?;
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
                    continue;
                }
                let bytes = std::fs::read(path).ok()?;
                if data.len().checked_add(bytes.len())? > 32 * 1024 * 1024 {
                    return None;
                }
                data.extend_from_slice(&bytes);
            } else {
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
    Some(format!(
        "{}:{}:{}",
        path.display(),
        meta.len(),
        meta.modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_nanos()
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
        next_id: u64,
    }

    fn nonblocking(fd: i32) -> std::io::Result<()> {
        // SAFETY: fcntl only reads and updates flags on this live owned descriptor.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags == -1 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } == -1
        {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }

    impl Resident {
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
                let _ = child.kill();
                let _ = child.wait();
                return Err(e.to_string());
            }
            Ok(Self {
                child,
                input,
                output,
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
                        let _ = diagnostic;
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
            let _ = self.child.wait();
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::{Preflight, unix::Resident};
    use serde_json::json;
    use std::os::unix::fs::PermissionsExt;
    use std::time::Duration;

    #[test]
    fn clang_driver_context_is_read_without_guessing_escaped_arguments() {
        let output = "clang version\n \"clang\" \"-cc1\" \"-triple\" \"arm64-apple-macosx15.0.0\" \"-isysroot\" \"/sdk path\"";
        assert_eq!(
            super::driver_arg(output, "-triple"),
            Some("arm64-apple-macosx15.0.0")
        );
        assert_eq!(super::driver_arg(output, "-isysroot"), Some("/sdk path"));
        assert_eq!(
            super::driver_arg("\"clang\" \"-cc1\" \"-isysroot\" \"/a\\\"b\"", "-isysroot"),
            None
        );
    }

    fn script(body: &str) -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().expect("temporary checker directory");
        let path = dir.path().join("checker");
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).expect("write checker");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod checker");
        (dir, path)
    }

    #[test]
    fn resident_reuses_process_and_checks_ids() {
        let (_dir, path) = script(
            "read line; printf '%s\\n' '{\"version\":1,\"id\":\"1\",\"status\":\"rejected\",\"diagnostic\":\"error\"}'; read line; printf '%s\\n' '{\"version\":1,\"id\":\"2\",\"status\":\"accepted\",\"diagnostic\":\"\"}'",
        );
        let mut checker = Resident::spawn(&path).expect("spawn");
        assert_eq!(
            checker
                .request("go", "first", json!({}), Duration::from_secs(2))
                .unwrap()["status"],
            "rejected"
        );
        assert_eq!(
            checker
                .request("go", "second", json!({}), Duration::from_secs(2))
                .unwrap()["status"],
            "accepted"
        );
    }

    #[test]
    fn resident_handles_timeout_crash_and_bad_id() {
        for body in [
            "read line; exec sleep 5",
            "exit 1",
            "read line; printf '%s\\n' '{\"version\":1,\"id\":\"wrong\",\"status\":\"accepted\",\"diagnostic\":\"\"}'",
        ] {
            let (_dir, path) = script(body);
            let mut checker = Resident::spawn(&path).expect("spawn");
            assert!(
                checker
                    .request("go", "x", json!({}), Duration::from_millis(100))
                    .is_err()
            );
        }
    }

    #[test]
    fn rejection_is_failed_and_reused_checker_accepts_next_case() {
        let (_dir, path) = script(
            "read line; printf '%s\\n' '{\"version\":1,\"id\":\"1\",\"status\":\"rejected\",\"diagnostic\":\"ordinary source error\"}'; read line; printf '%s\\n' '{\"version\":1,\"id\":\"2\",\"status\":\"accepted\",\"diagnostic\":\"\"}'",
        );
        let input = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../corpus/behavior/byte-slice-view/byte-view-endian-tensor-roundtrip/main.fab",
        );
        let manifest = super::super::manifest::load_single_manifest(&input, &["go"])
            .ok()
            .expect("manifest");
        let contract = manifest.cases[0].target("go").expect("contract");
        let mut checker = Preflight::new(&path);
        let diagnostic = checker
            .judge("go", "package main", json!({}), contract)
            .expect("definitive rejection");
        let (status, class, _, _) =
            super::super::unified_targets::judge_diagnostics_against_contract(
                contract,
                &diagnostic,
                None,
                "build",
            );
        assert_eq!(status, "fail");
        assert!(class.is_none());
        assert!(
            checker
                .judge("go", "package main", json!({}), contract)
                .is_none()
        );
    }
}
