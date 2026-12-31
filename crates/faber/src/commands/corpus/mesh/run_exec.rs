//! Optional run-tier (`corpus:run/<target>`) execution adapter for FCH1 workers.
//!
//! Probes host toolchains once at startup (`cc`/`clang`, `go`, `rustc`, `node`, `python3`, and
//! `wasm` via Node `host.mjs`), advertises `tiers: [Tier::Run]`, compiles/executes inside private
//! per-job [`tempfile::TempDir`] workspaces via [`super::run_exec_pool`], pipes `stdin`, forwards
//! `args` with `{file:<path>}` output staging, and returns bounded `stdout`/`stderr`/file bytes
//! matching `judge.rs`'s run-tier contract without reading any `FABER_*` or `RADIX_*` env vars.

#[cfg(test)]
#[path = "run_exec_test.rs"]
mod run_exec_test;

use super::check_rust::{RuntimeLibs, safe_join_relative, source_references_crate};
use super::protocol::{
    ArtifactContent, ArtifactFile, MAX_WIRE_PAYLOAD_BYTES, TargetCapability, TargetJobRequest,
    TargetJobResponse, Tier,
};
use super::run_exec_pool::{
    ExecOutcome, collect_output_files, fmt_build_err, resolve_file_args, run_process, rust_cmd,
    trim_response_budget,
};
use super::target_worker::{TargetChecker, error_response, timeout_response};
use super::target_worker_pool::elapsed_ms;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const MAX_TOTAL_RESPONSE_BYTES: usize = MAX_WIRE_PAYLOAD_BYTES - 256 * 1024;

/// Built-in targets supported by [`RunChecker`] at `Tier::Run`.
pub(crate) const DEFAULT_RUN_TARGETS: &[&str] = &["c", "go", "rust", "ts", "python", "wasm"];

/// Optional companion trait to [`TargetChecker`] for `Tier::Run` workers.
pub(crate) trait TargetRunner: Send + Sync {
    /// Probe host toolchains once at startup; return empty when unavailable.
    fn capabilities(&self) -> Vec<TargetCapability>;
    /// Build and execute one `Tier::Run` job synchronously inside a private temp workspace.
    fn run(&self, request: &TargetJobRequest) -> TargetJobResponse;
}

/// Optional runtime assets passed to [`RunChecker`] (never discovered via `FABER_*` env vars).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct RunRuntimeConfig {
    pub(crate) c_include_dir: Option<PathBuf>,
    pub(crate) go_runtime_dir: Option<PathBuf>,
    pub(crate) rust_runtime: Option<RuntimeLibs>,
    pub(crate) ts_runtime_dir: Option<PathBuf>,
    pub(crate) wasm_host_mjs: Option<PathBuf>,
}

impl RunRuntimeConfig {
    /// Discover repository runtime paths from an already-resolved repo root.
    #[must_use]
    pub(crate) fn from_repo_root(root: &Path) -> Self {
        let dir = |r: &str| root.join(r).is_dir().then(|| root.join(r));
        let host = root.join("emitters/wasm/runtime/host.mjs");
        Self {
            c_include_dir: dir("emitters-rs/c/runtime/c"),
            go_runtime_dir: dir("emitters-rs/go/runtime"),
            rust_runtime: None,
            ts_runtime_dir: dir("emitters-rs/ts/runtime"),
            wasm_host_mjs: host.is_file().then_some(host),
        }
    }
}

struct ProbedTool {
    bin: String,
    id: String,
}

/// Multi-target `Tier::Run` executor for `c`, `go`, `rust`, `ts`, `python`, and `wasm`.
pub(crate) struct RunChecker {
    cc: Option<ProbedTool>,
    go: Option<ProbedTool>,
    rustc: Option<ProbedTool>,
    node: Option<ProbedTool>,
    python: Option<ProbedTool>,
    runtimes: RunRuntimeConfig,
    enabled: BTreeSet<String>,
}

impl RunChecker {
    /// Probe host toolchains on `PATH` and enable all supported run-tier targets.
    #[must_use]
    pub(crate) fn probe(runtimes: RunRuntimeConfig) -> Self {
        let enabled = DEFAULT_RUN_TARGETS
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        Self::probe_targets(&enabled, runtimes)
    }

    /// Probe host toolchains on `PATH` for the requested subset of run-tier targets.
    #[must_use]
    pub(crate) fn probe_targets(targets: &BTreeSet<String>, runtimes: RunRuntimeConfig) -> Self {
        let has = |t: &str| targets.contains(t);
        let p = |ok: bool, b: &str, f: &str| ok.then(|| probe_tool(b, f)).flatten();
        let cc = p(has("c"), "cc", "--version").or_else(|| p(has("c"), "clang", "--version"));
        Self {
            cc,
            go: p(has("go"), "go", "version"),
            rustc: p(has("rust"), "rustc", "--version"),
            node: p(has("ts") || has("wasm"), "node", "--version"),
            python: p(has("python"), "python3", "--version"),
            runtimes,
            enabled: targets.clone(),
        }
    }

    fn tool_for(&self, target: &str) -> Option<&ProbedTool> {
        if !self.enabled.contains(target) {
            return None;
        }
        match target {
            "c" => self.cc.as_ref(),
            "go" => self.go.as_ref(),
            "rust" => self.rustc.as_ref(),
            "ts" => self.node.as_ref(),
            "python" => self.python.as_ref(),
            "wasm" if self.runtimes.wasm_host_mjs.is_some() => self.node.as_ref(),
            _ => None,
        }
    }

    fn build_argv(
        &self,
        req: &TargetJobRequest,
        tool: &ProbedTool,
        ws: &Workspace,
        st: &Staged,
        dl: Option<Instant>,
        started: Instant,
        run_args: &[String],
    ) -> Result<Vec<String>, TargetJobResponse> {
        let (bin_s, entry_s) = (ws.bin.display().to_string(), st.entry.display().to_string());
        let mut argv = match req.target.as_str() {
            "c" => {
                let mut cmd = vec![tool.bin.clone(), "-O0".into(), "-pthread".into()];
                if let Some(inc) = &self.runtimes.c_include_dir {
                    cmd.extend(["-I".into(), inc.display().to_string()]);
                }
                cmd.extend(["-o".into(), bin_s.clone()]);
                if st.c.is_empty() {
                    cmd.push(entry_s);
                } else {
                    cmd.extend(st.c.iter().map(|p| p.display().to_string()));
                }
                cmd.push("-lm".into());
                compile_step(req, &cmd, &ws.src, dl, started)?;
                vec![bin_s]
            }
            "go" => {
                let src = if st.go_mod || st.go.len() > 1 {
                    ".".into()
                } else {
                    entry_s
                };
                let cmd = vec![
                    tool.bin.clone(),
                    "build".into(),
                    "-o".into(),
                    bin_s.clone(),
                    src,
                ];
                compile_step(req, &cmd, &ws.src, dl, started)?;
                vec![bin_s]
            }
            "rust" => {
                let cmd = rust_cmd(
                    &tool.bin,
                    &ws.bin,
                    &st.entry,
                    st.faber_rs,
                    st.norma_rs,
                    self.runtimes.rust_runtime.as_ref(),
                )
                .map_err(|m| error_response(&req.job_id, "build", m, elapsed_ms(started)))?;
                compile_step(req, &cmd, &ws.src, dl, started)?;
                vec![bin_s]
            }
            "ts" | "python" => vec![tool.bin.clone(), entry_s],
            "wasm" => {
                let host = self.runtimes.wasm_host_mjs.as_ref().ok_or_else(|| {
                    error_response(
                        &req.job_id,
                        "run",
                        "wasm host.mjs unavailable",
                        elapsed_ms(started),
                    )
                })?;
                vec![tool.bin.clone(), host.display().to_string(), entry_s]
            }
            t => {
                return Err(error_response(
                    &req.job_id,
                    "run",
                    format!("unsupported run target `{t}`"),
                    elapsed_ms(started),
                ));
            }
        };
        argv.extend(run_args.iter().cloned());
        Ok(argv)
    }
}

impl TargetChecker for RunChecker {
    fn capabilities(&self) -> Vec<TargetCapability> {
        TargetRunner::capabilities(self)
    }
    fn check(&self, request: &TargetJobRequest) -> TargetJobResponse {
        TargetRunner::run(self, request)
    }
}

impl TargetRunner for RunChecker {
    fn capabilities(&self) -> Vec<TargetCapability> {
        let max_payload_bytes = u64::try_from(MAX_WIRE_PAYLOAD_BYTES).unwrap_or(u64::MAX);
        DEFAULT_RUN_TARGETS
            .iter()
            .filter_map(|&target| {
                let tool = self.tool_for(target)?;
                let toolchain_id = if target == "wasm" {
                    format!("{} (wasm-host)", tool.id)
                } else {
                    tool.id.clone()
                };
                Some(TargetCapability {
                    target: target.into(),
                    tiers: vec![Tier::Run],
                    toolchain_id,
                    max_payload_bytes,
                })
            })
            .collect()
    }

    fn run(&self, req: &TargetJobRequest) -> TargetJobResponse {
        let started = Instant::now();
        let err = |ph: &str, m: String| error_response(&req.job_id, ph, m, elapsed_ms(started));
        if req.tier != Tier::Run {
            return err(
                "run",
                format!(
                    "run worker rejected unsupported tier `{}`",
                    req.tier.as_str()
                ),
            );
        }
        let Some(tool) = self.tool_for(&req.target) else {
            return err(
                "run",
                format!("run-tier toolchain unavailable for `{}`", req.target),
            );
        };
        let dl = (req.timeout_ms > 0)
            .then(|| started.checked_add(Duration::from_millis(req.timeout_ms)))
            .flatten();
        let ws = match make_workspace() {
            Ok(w) => w,
            Err(m) => return err("run", m),
        };
        let st = match stage_sources(&ws.src, req) {
            Ok(s) => s,
            Err(m) => return err("build", m),
        };
        let (run_args, expected) = match resolve_file_args(&ws.files, &req.args) {
            Ok(p) => p,
            Err(m) => return err("run", m),
        };
        let argv = match self.build_argv(req, tool, &ws, &st, dl, started, &run_args) {
            Ok(a) => a,
            Err(resp) => return resp,
        };
        if dl.is_some_and(|d| Instant::now() >= d) {
            return timeout_response(&req.job_id, req.timeout_ms, elapsed_ms(started));
        }
        let stdin = req.stdin.as_ref().map(ArtifactContent::as_bytes);
        let outcome = run_process(&argv, &ws.work, stdin, rem_ms(req.timeout_ms, dl), dl);
        let files = collect_output_files(&ws.files, &expected, MAX_TOTAL_RESPONSE_BYTES);
        drop(ws);
        finish_run(req, outcome, files, elapsed_ms(started))
    }
}

struct Workspace {
    _root: tempfile::TempDir,
    src: PathBuf,
    work: PathBuf,
    files: PathBuf,
    bin: PathBuf,
}

fn make_workspace() -> Result<Workspace, String> {
    let root = tempfile::tempdir().map_err(|e| format!("create run workspace: {e}"))?;
    let p = root.path();
    let (src, work, files) = (p.join("src"), p.join("work"), p.join("files"));
    for d in [&src, &work, &files] {
        fs::create_dir_all(d).map_err(|e| format!("create dir `{}`: {e}", d.display()))?;
    }
    let bin = p.join(if cfg!(windows) { "app.exe" } else { "app" });
    Ok(Workspace {
        _root: root,
        src,
        work,
        files,
        bin,
    })
}

struct Staged {
    entry: PathBuf,
    c: Vec<PathBuf>,
    go: Vec<PathBuf>,
    go_mod: bool,
    faber_rs: bool,
    norma_rs: bool,
}

fn stage_sources(root: &Path, req: &TargetJobRequest) -> Result<Staged, String> {
    if req.files.is_empty() {
        return Err("request contains no files".into());
    }
    let (mut first, mut entry_match, mut c, mut go) = (None, None, Vec::new(), Vec::new());
    let (mut go_mod, mut faber_rs, mut norma_rs) = (false, false, false);
    for file in &req.files {
        let dest = safe_join_relative(root, &file.path)?;
        if let Some(p) = dest.parent() {
            fs::create_dir_all(p).map_err(|e| format!("create dir `{}`: {e}", p.display()))?;
        }
        fs::write(&dest, file.content.as_bytes())
            .map_err(|e| format!("write `{}`: {e}", dest.display()))?;
        go_mod |= file.path == "go.mod" || file.path.ends_with("/go.mod");
        match dest.extension().and_then(|e| e.to_str()) {
            Some("c") => c.push(dest.clone()),
            Some("go") => go.push(dest.clone()),
            Some("rs") => {
                let text = String::from_utf8_lossy(file.content.as_bytes());
                faber_rs |= source_references_crate(&text, "faber");
                norma_rs |= source_references_crate(&text, "faber_gen_norma");
            }
            _ => {}
        }
        first.get_or_insert_with(|| dest.clone());
        if !req.entry.is_empty() && file.path == req.entry {
            entry_match = Some(dest);
        }
    }
    let entry = entry_match
        .or(first)
        .ok_or_else(|| "request contains no entry file".to_owned())?;
    Ok(Staged {
        entry,
        c,
        go,
        go_mod,
        faber_rs,
        norma_rs,
    })
}

fn compile_step(
    req: &TargetJobRequest,
    argv: &[String],
    cwd: &Path,
    dl: Option<Instant>,
    started: Instant,
) -> Result<(), TargetJobResponse> {
    match run_process(argv, cwd, None, rem_ms(req.timeout_ms, dl), dl) {
        ExecOutcome::Exited {
            code: Some(0),
            signal: 0,
            ..
        } => Ok(()),
        ExecOutcome::Exited {
            code,
            signal,
            stdout,
            stderr,
        } => {
            let mut r = error_response(
                &req.job_id,
                "build",
                fmt_build_err(code, signal, &stderr, &stdout),
                elapsed_ms(started),
            );
            (r.exit_code, r.stdout, r.stderr) = (code, stdout, stderr);
            Err(r)
        }
        ExecOutcome::TimedOut { .. } => Err(timeout_response(
            &req.job_id,
            req.timeout_ms,
            elapsed_ms(started),
        )),
        ExecOutcome::Error(m) => Err(error_response(&req.job_id, "build", m, elapsed_ms(started))),
    }
}

fn finish_run(
    req: &TargetJobRequest,
    out: ExecOutcome,
    files: Vec<ArtifactFile>,
    timing_ms: u64,
) -> TargetJobResponse {
    match out {
        ExecOutcome::Exited {
            code,
            signal,
            stdout,
            stderr,
        } => {
            let (stdout, stderr, files) =
                trim_response_budget(stdout, stderr, files, MAX_TOTAL_RESPONSE_BYTES);
            let diagnostics = if signal != 0 {
                format!("terminated by signal {signal}")
            } else {
                String::new()
            };
            TargetJobResponse {
                job_id: req.job_id.clone(),
                ok: code == Some(0) && signal == 0,
                phase: "run".into(),
                refusal_class: None,
                refusal_feature: None,
                diagnostics,
                exit_code: code,
                stdout,
                stderr,
                files,
                timing_ms,
            }
        }
        ExecOutcome::TimedOut { stdout, stderr } => {
            let mut r = timeout_response(&req.job_id, req.timeout_ms, timing_ms);
            (r.stdout, r.stderr) = (stdout, stderr);
            r
        }
        ExecOutcome::Error(m) => error_response(&req.job_id, "run", m, timing_ms),
    }
}

fn rem_ms(timeout_ms: u64, dl: Option<Instant>) -> u64 {
    dl.map_or(timeout_ms, |d| {
        u64::try_from(d.saturating_duration_since(Instant::now()).as_millis())
            .unwrap_or(u64::MAX)
            .max(1)
    })
}

fn probe_tool(bin: &str, flag: &str) -> Option<ProbedTool> {
    let out = Command::new(bin)
        .arg(flag)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    let (a, b) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    let id = a
        .lines()
        .chain(b.lines())
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or(bin)
        .to_owned();
    Some(ProbedTool {
        bin: bin.into(),
        id,
    })
}
