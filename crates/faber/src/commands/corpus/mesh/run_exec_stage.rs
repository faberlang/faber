//! Per-job workspace staging, runtime linking (`faber/rt`, `@faber/runtime`, `faber-rt-rust`),
//! command construction, and response assembly backing [`super::run_exec`].

use super::check_rust::{RuntimeLibs, safe_join_relative, source_references_crate};
use super::protocol::{ArtifactFile, TargetJobRequest, TargetJobResponse};
use super::run_exec_pool::{ExecOutcome, trim_response_budget};
use super::target_worker::timeout_response;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

pub(super) struct ProbedTool {
    pub(super) bin: String,
    pub(super) id: String,
}

pub(super) struct Workspace {
    pub(super) _root: tempfile::TempDir,
    pub(super) src: PathBuf,
    pub(super) work: PathBuf,
    pub(super) files: PathBuf,
    pub(super) bin: PathBuf,
}

pub(super) struct Staged {
    pub(super) entry: PathBuf,
    pub(super) c: Vec<PathBuf>,
    pub(super) go: Vec<PathBuf>,
    pub(super) go_mod: bool,
    pub(super) go_uses_rt: bool,
    pub(super) faber_rs: bool,
    pub(super) norma_rs: bool,
}

pub(super) fn make_workspace() -> Result<Workspace, String> {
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

pub(super) fn stage_sources(root: &Path, req: &TargetJobRequest) -> Result<Staged, String> {
    if req.files.is_empty() {
        return Err("request contains no files".into());
    }
    let (mut first, mut entry_match, mut c, mut go) = (None, None, Vec::new(), Vec::new());
    let (mut go_mod, mut go_uses_rt) = (false, false);
    let (mut faber_rs, mut norma_rs) = (false, false);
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
            Some("go") => {
                let text = String::from_utf8_lossy(file.content.as_bytes());
                go_uses_rt |= text.contains("\"faber/rt\"");
                go.push(dest.clone());
            }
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
        go_uses_rt,
        faber_rs,
        norma_rs,
    })
}

pub(super) fn prepare_go_mod(src_dir: &Path, rt_dir: &Path) -> Result<(), String> {
    let abs = fs::canonicalize(rt_dir).unwrap_or_else(|_| rt_dir.to_path_buf());
    let content = format!(
        "module faber_run\n\ngo 1.22\n\nrequire faber/rt v0.0.0\n\nreplace faber/rt => {}\n",
        abs.display()
    );
    fs::write(src_dir.join("go.mod"), content).map_err(|e| format!("write go.mod: {e}"))
}

pub(super) fn link_ts_runtime(src_dir: &Path, rt_dir: &Path) -> Result<(), String> {
    let link = src_dir.join("node_modules/@faber/runtime");
    if link.exists() || link.symlink_metadata().is_ok() {
        return Ok(());
    }
    if let Some(parent) = link.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create TS node_modules dir `{}`: {e}", parent.display()))?;
    }
    let abs = fs::canonicalize(rt_dir).unwrap_or_else(|_| rt_dir.to_path_buf());
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&abs, &link)
            .map_err(|e| format!("symlink @faber/runtime: {e}"))?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        copy_dir_recursive(&abs, &link)
    }
}

#[cfg(not(unix))]
fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("create `{}`: {e}", dst.display()))?;
    for entry in fs::read_dir(src).map_err(|e| format!("read `{}`: {e}", src.display()))? {
        let entry = entry.map_err(|e| format!("read entry: {e}"))?;
        let (from, to) = (entry.path(), dst.join(entry.file_name()));
        if entry.file_type().map_err(|e| e.to_string())?.is_dir() {
            copy_dir_recursive(&from, &to)?;
        } else {
            fs::copy(&from, &to).map_err(|e| format!("copy `{}`: {e}", from.display()))?;
        }
    }
    Ok(())
}

pub(super) fn rust_cmd(
    bin: &str,
    out_bin: &Path,
    entry: &Path,
    faber_rs: bool,
    norma_rs: bool,
    rt: Option<&RuntimeLibs>,
) -> Result<Vec<String>, String> {
    let mut cmd: Vec<String> = [bin, "--edition", "2021", "--crate-type", "bin", "-o"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    cmd.push(out_bin.display().to_string());
    if faber_rs || norma_rs {
        let libs = rt
            .filter(|l| l.is_valid(norma_rs))
            .ok_or_else(|| "prebuilt rust runtime `.rlib` artifacts unavailable".to_owned())?;
        cmd.extend([
            "-L".into(),
            format!("dependency={}", libs.deps_dir.display()),
            "--extern".into(),
            format!("faber={}", libs.faber_rlib.display()),
        ]);
        if norma_rs && let Some(n) = &libs.norma_rlib {
            cmd.extend([
                "--extern".into(),
                format!("faber_gen_norma={}", n.display()),
            ]);
        }
        cmd.extend(
            libs.linked_paths
                .iter()
                .flat_map(|p| ["-L".into(), p.clone()]),
        );
        cmd.extend(
            libs.linked_libs
                .iter()
                .flat_map(|l| ["-l".into(), l.clone()]),
        );
    }
    cmd.push(entry.display().to_string());
    Ok(cmd)
}

pub(super) fn finish_run(
    req: &TargetJobRequest,
    out: ExecOutcome,
    files: Vec<ArtifactFile>,
    timing_ms: u64,
    max_total_bytes: usize,
) -> TargetJobResponse {
    match out {
        ExecOutcome::Exited {
            code,
            signal,
            stdout,
            stderr,
        } => {
            let (stdout, stderr, files) =
                trim_response_budget(stdout, stderr, files, max_total_bytes);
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
        ExecOutcome::Error(m) => {
            super::target_worker::error_response(&req.job_id, "run", m, timing_ms)
        }
    }
}

pub(super) fn rem_ms(timeout_ms: u64, dl: Option<Instant>) -> u64 {
    dl.map_or(timeout_ms, |d| {
        u64::try_from(d.saturating_duration_since(Instant::now()).as_millis())
            .unwrap_or(u64::MAX)
            .max(1)
    })
}

pub(super) fn probe_tool(bin: &str, flag: &str) -> Option<ProbedTool> {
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
