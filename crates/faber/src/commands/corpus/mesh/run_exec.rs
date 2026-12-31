//! Optional run-tier (`corpus:run/<target>`) execution adapter for FCH1 workers.
//!
//! Probes host toolchains once at startup (`cc`/`clang`, `go`, `rustc`, `node`, `python3`, and
//! `wasm` via Node `host.mjs`), advertises `tiers: [Tier::Run]`, links target runtimes (`faber/rt`,
//! `@faber/runtime`, `faber-rt-rust`), compiles/executes inside private per-job temp workspaces
//! via [`super::run_exec_pool`], pipes `stdin`, forwards `args` with `{file:<path>}` staging, and
//! returns bounded `stdout`/`stderr`/file bytes matching `judge.rs` without reading `FABER_*` env.

#[cfg(test)]
#[path = "run_exec_test.rs"]
mod run_exec_test;

use super::check_rust::{RuntimeCacheSpec, RuntimeLibs, ensure_cached_runtime};
use super::protocol::{
    ArtifactContent, MAX_WIRE_PAYLOAD_BYTES, TargetCapability, TargetJobRequest, TargetJobResponse,
    Tier,
};
use super::run_exec_pool::{
    ExecOutcome, collect_output_files, fmt_build_err, resolve_file_args, run_process,
};
use super::run_exec_stage::{
    ProbedTool, Staged, Workspace, finish_run, link_ts_runtime, make_workspace, prepare_go_mod,
    probe_tool, rem_ms, rust_cmd, stage_sources,
};
use super::target_worker::{TargetChecker, error_response, timeout_response};
use super::target_worker_pool::elapsed_ms;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, PoisonError};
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
    pub(crate) rust_cache: Option<RuntimeCacheSpec>,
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
            rust_cache: None,
            ts_runtime_dir: dir("emitters-rs/ts/runtime"),
            wasm_host_mjs: host.is_file().then_some(host),
        }
    }
}

/// Multi-target `Tier::Run` executor for `c`, `go`, `rust`, `ts`, `python`, and `wasm`.
pub(crate) struct RunChecker {
    cc: Option<ProbedTool>,
    go: Option<ProbedTool>,
    rustc: Option<ProbedTool>,
    rustc_version_sig: Option<String>,
    node: Option<ProbedTool>,
    python: Option<ProbedTool>,
    runtimes: RunRuntimeConfig,
    cached_rust_runtime: Mutex<Option<RuntimeLibs>>,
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
        let rustc = p(has("rust"), "rustc", "--version");
        let rustc_version_sig = rustc.as_ref().and_then(|_| probe_rustc_vv());
        Self {
            cc,
            go: p(has("go"), "go", "version"),
            rustc,
            rustc_version_sig,
            node: p(has("ts") || has("wasm"), "node", "--version"),
            python: p(has("python"), "python3", "--version"),
            runtimes,
            cached_rust_runtime: Mutex::new(None),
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

    fn resolve_rust_runtime(&self, need_norma: bool) -> Result<Option<RuntimeLibs>, String> {
        if let Some(libs) = &self.runtimes.rust_runtime {
            return if libs.is_valid(need_norma) {
                Ok(Some(libs.clone()))
            } else {
                Err("configured rust runtime `.rlib` artifacts are missing".to_owned())
            };
        }
        let Some(spec) = &self.runtimes.rust_cache else {
            return Ok(None);
        };
        let mut guard = self
            .cached_rust_runtime
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(libs) = guard.as_ref()
            && libs.is_valid(need_norma)
        {
            return Ok(Some(libs.clone()));
        }
        let sig = self.rustc_version_sig.as_deref().unwrap_or("");
        let libs = ensure_cached_runtime(spec, sig, spec.norma_crate_dir.is_some())?;
        if !libs.is_valid(need_norma) {
            return Err("cached rust runtime `.rlib` artifacts are incomplete".to_owned());
        }
        *guard = Some(libs.clone());
        Ok(Some(libs))
    }

    #[allow(clippy::too_many_arguments)]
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
        let err = |ph: &str, m: String| error_response(&req.job_id, ph, m, elapsed_ms(started));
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
                let use_mod = st.go_mod || st.go_uses_rt;
                if !st.go_mod
                    && st.go_uses_rt
                    && let Some(rt) = &self.runtimes.go_runtime_dir
                {
                    prepare_go_mod(&ws.src, rt).map_err(|m| err("build", m))?;
                }
                let src = if use_mod || st.go.len() > 1 {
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
                let libs = if st.faber_rs || st.norma_rs {
                    self.resolve_rust_runtime(st.norma_rs)
                        .map_err(|m| err("build", m))?
                } else {
                    None
                };
                let cmd = rust_cmd(
                    &tool.bin,
                    &ws.bin,
                    &st.entry,
                    st.faber_rs,
                    st.norma_rs,
                    libs.as_ref(),
                )
                .map_err(|m| err("build", m))?;
                compile_step(req, &cmd, &ws.src, dl, started)?;
                vec![bin_s]
            }
            "ts" => {
                if let Some(rt) = &self.runtimes.ts_runtime_dir {
                    link_ts_runtime(&ws.src, rt).map_err(|m| err("run", m))?;
                }
                vec![tool.bin.clone(), entry_s]
            }
            "python" => vec![tool.bin.clone(), entry_s],
            "wasm" => {
                let Some(host) = &self.runtimes.wasm_host_mjs else {
                    return Err(err("run", "wasm host.mjs unavailable".into()));
                };
                vec![tool.bin.clone(), host.display().to_string(), entry_s]
            }
            t => return Err(err("run", format!("unsupported run target `{t}`"))),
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
        finish_run(
            req,
            outcome,
            files,
            elapsed_ms(started),
            MAX_TOTAL_RESPONSE_BYTES,
        )
    }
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

fn probe_rustc_vv() -> Option<String> {
    Command::new("rustc")
        .arg("-vV")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
}
