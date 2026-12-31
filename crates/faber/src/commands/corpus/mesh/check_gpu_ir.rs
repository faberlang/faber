//! FCH1 GPU and backend-IR check-tier worker (`llvm`, `wgsl`, `cuda`, `amd`, `stablehlo`).
//!
//! Probes host verifiers once at startup without reading tool-specific environment variables
//! and advertises only capabilities available on the host. External verifiers run inside a
//! per-job [`tempfile::TempDir`] via `faber-leaf::process_pool` with strict timeout handling.
//! AMD `--direct` HSACO ELF64 payloads are validated in-process across all platforms.

#[cfg(test)]
#[path = "check_gpu_ir_test.rs"]
mod check_gpu_ir_test;

use super::check_gpu_ir_pool::{PoolOutcome, format_failure_diag, run_via_pool};
use super::protocol::{
    ArtifactContent, ArtifactFile, MAX_WIRE_PAYLOAD_BYTES, TargetCapability, TargetJobRequest,
    TargetJobResponse, Tier,
};
use super::target_worker::{
    TargetChecker, error_response, ok_response, refusal_response, timeout_response,
};
use super::target_worker_pool::elapsed_ms;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

const DEFAULT_TIMEOUT_MS: u64 = 30_000;
const EM_AMDGPU: u16 = 224;
const SHT_NOBITS: u32 = 8;
const SHN_XINDEX: u16 = 0xffff;
const DEV_NULL: &str = if cfg!(windows) { "NUL" } else { "/dev/null" };

/// Optional per-tool overrides for deterministic testing without mutating `PATH`.
///
/// `None` probes `PATH`; `Some(Some(p))` uses `p` if executable; `Some(None)` marks absent.
#[derive(Clone, Debug, Default)]
pub(super) struct ToolOverrides {
    pub(super) opt: Option<Option<PathBuf>>,
    pub(super) llvm_as: Option<Option<PathBuf>>,
    pub(super) tint: Option<Option<PathBuf>>,
    pub(super) naga: Option<Option<PathBuf>>,
    pub(super) ptxas: Option<Option<PathBuf>>,
    pub(super) stablehlo_opt: Option<Option<PathBuf>>,
    pub(super) mlir_opt: Option<Option<PathBuf>>,
}

#[derive(Clone, Debug)]
struct ProbedTool {
    label: &'static str,
    bin: PathBuf,
    prefix_args: &'static [&'static str],
}

impl ProbedTool {
    fn argv(&self, input: &Path) -> Vec<String> {
        let mut args = Vec::with_capacity(self.prefix_args.len() + 2);
        args.push(self.bin.to_string_lossy().into_owned());
        args.extend(self.prefix_args.iter().map(|s| (*s).to_owned()));
        args.push(input.to_string_lossy().into_owned());
        args
    }
}

/// [`TargetChecker`] for `llvm`, `wgsl`, `cuda`, `amd`, and `stablehlo` check-tier jobs.
#[derive(Clone, Debug)]
pub(super) struct GpuIrChecker {
    llvm: Option<ProbedTool>,
    wgsl: Option<ProbedTool>,
    cuda: Option<ProbedTool>,
    stablehlo: Option<ProbedTool>,
}

impl GpuIrChecker {
    /// Probe host toolchains on `PATH` once at startup.
    #[must_use]
    pub(super) fn probe() -> Self {
        Self::probe_with_overrides(&ToolOverrides::default())
    }

    /// Probe host toolchains, applying explicit per-tool overrides where set.
    #[must_use]
    pub(super) fn probe_with_overrides(ov: &ToolOverrides) -> Self {
        let pick = |a, na, pa, b, nb, pb| {
            resolve_tool(a, na)
                .map(|bin| ProbedTool {
                    label: na,
                    bin,
                    prefix_args: pa,
                })
                .or_else(|| {
                    resolve_tool(b, nb).map(|bin| ProbedTool {
                        label: nb,
                        bin,
                        prefix_args: pb,
                    })
                })
        };
        let llvm = pick(
            ov.opt.as_ref(),
            "opt",
            &["-passes=verify", "-disable-output"],
            ov.llvm_as.as_ref(),
            "llvm-as",
            &["-o", DEV_NULL],
        );
        let wgsl = pick(
            ov.tint.as_ref(),
            "tint",
            &["--validate"],
            ov.naga.as_ref(),
            "naga",
            &[],
        );
        let cuda = resolve_tool(ov.ptxas.as_ref(), "ptxas").map(|bin| ProbedTool {
            label: "ptxas",
            bin,
            prefix_args: &["--gpu-name", "sm_80", "-o", DEV_NULL],
        });
        let stablehlo = pick(
            ov.stablehlo_opt.as_ref(),
            "stablehlo-opt",
            &[],
            ov.mlir_opt.as_ref(),
            "mlir-opt",
            &[],
        );
        Self {
            llvm,
            wgsl,
            cuda,
            stablehlo,
        }
    }

    fn run_tool(
        tool: &ProbedTool,
        req: &TargetJobRequest,
        started: Instant,
        exts: &[&str],
    ) -> TargetJobResponse {
        let temp = match tempfile::TempDir::new() {
            Ok(d) => d,
            Err(e) => {
                let msg = format!("tempdir: {e}");
                return error_response(&req.job_id, "stage", msg, elapsed_ms(started));
            }
        };
        let entry = match stage_files(temp.path(), req, exts) {
            Ok(p) => p,
            Err(msg) => return error_response(&req.job_id, "stage", msg, elapsed_ms(started)),
        };
        let timeout_ms = if req.timeout_ms == 0 {
            DEFAULT_TIMEOUT_MS
        } else {
            req.timeout_ms
        };
        match run_via_pool(&tool.argv(&entry), temp.path(), timeout_ms) {
            PoolOutcome::Exited(0, 0, stdout, stderr) => {
                let mut r = ok_response(&req.job_id, "check", elapsed_ms(started));
                r.stdout = stdout;
                r.stderr = stderr;
                r
            }
            PoolOutcome::Exited(code, sig, stdout, stderr) => {
                let diag = format_failure_diag(code, sig, &stderr, &stdout);
                let mut r = error_response(&req.job_id, "check", diag, elapsed_ms(started));
                r.exit_code = (sig == 0).then_some(code);
                r.stdout = stdout;
                r.stderr = stderr;
                r
            }
            PoolOutcome::TimedOut => timeout_response(&req.job_id, timeout_ms, elapsed_ms(started)),
            PoolOutcome::Error(msg) => {
                error_response(&req.job_id, "check", msg, elapsed_ms(started))
            }
        }
    }

    fn check_with(
        tool: Option<&ProbedTool>,
        target: &'static str,
        exts: &[&str],
        req: &TargetJobRequest,
        started: Instant,
    ) -> TargetJobResponse {
        match tool {
            Some(t) => Self::run_tool(t, req, started, exts),
            None => refusal_response(
                &req.job_id,
                "check",
                "unavailable",
                target,
                format!("no verifier installed for `{target}`"),
                elapsed_ms(started),
            ),
        }
    }
}

impl TargetChecker for GpuIrChecker {
    fn capabilities(&self) -> Vec<TargetCapability> {
        let mut caps = Vec::with_capacity(5);
        for (target, tool) in [
            ("llvm", &self.llvm),
            ("wgsl", &self.wgsl),
            ("cuda", &self.cuda),
        ] {
            if let Some(t) = tool {
                caps.push(make_cap(target, format!("{target}:{}", t.label)));
            }
        }
        let amd_id = self.llvm.as_ref().map_or_else(
            || "amd:elf64".to_owned(),
            |t| format!("amd:elf64+{}", t.label),
        );
        caps.push(make_cap("amd", amd_id));
        if let Some(t) = &self.stablehlo {
            caps.push(make_cap("stablehlo", format!("stablehlo:{}", t.label)));
        }
        caps
    }

    fn check(&self, request: &TargetJobRequest) -> TargetJobResponse {
        let started = Instant::now();
        match request.target.as_str() {
            "llvm" => Self::check_with(self.llvm.as_ref(), "llvm", &[".ll"], request, started),
            "wgsl" => Self::check_with(self.wgsl.as_ref(), "wgsl", &[".wgsl"], request, started),
            "cuda" => Self::check_with(self.cuda.as_ref(), "cuda", &[".ptx"], request, started),
            "stablehlo" => Self::check_with(
                self.stablehlo.as_ref(),
                "stablehlo",
                &[".mlir"],
                request,
                started,
            ),
            "amd" => match select_entry_file(request, &[".hsaco", ".elf", ".ll"]) {
                None => error_response(
                    &request.job_id,
                    "stage",
                    "no matching amd artifact file",
                    elapsed_ms(started),
                ),
                Some(f) if matches!(f.content, ArtifactContent::Bytes(_)) => {
                    match validate_hsaco_elf64(f.content.as_bytes()) {
                        Ok(()) => ok_response(&request.job_id, "check", elapsed_ms(started)),
                        Err(m) => error_response(&request.job_id, "check", m, elapsed_ms(started)),
                    }
                }
                Some(_) => Self::check_with(
                    self.llvm.as_ref(),
                    "amd:llvm-ir",
                    &[".ll"],
                    request,
                    started,
                ),
            },
            other => error_response(
                &request.job_id,
                "check",
                format!("unsupported gpu/ir target `{other}`"),
                elapsed_ms(started),
            ),
        }
    }
}

fn make_cap(target: &str, toolchain_id: String) -> TargetCapability {
    TargetCapability {
        target: target.to_owned(),
        tiers: vec![Tier::Check],
        toolchain_id,
        max_payload_bytes: MAX_WIRE_PAYLOAD_BYTES as u64,
    }
}

fn resolve_tool(over: Option<&Option<PathBuf>>, name: &str) -> Option<PathBuf> {
    match over {
        Some(Some(path)) => is_exec(path).then(|| path.clone()),
        Some(None) => None,
        None => std::env::var_os("PATH").and_then(|pv| {
            std::env::split_paths(&pv).find_map(|dir| {
                let c = dir.join(name);
                if is_exec(&c) {
                    return Some(c);
                }
                #[cfg(windows)]
                for ext in [".exe", ".cmd", ".bat"] {
                    let w = dir.join(format!("{name}{ext}"));
                    if is_exec(&w) {
                        return Some(w);
                    }
                }
                None
            })
        }),
    }
}

fn is_exec(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn select_entry_file<'a>(req: &'a TargetJobRequest, exts: &[&str]) -> Option<&'a ArtifactFile> {
    if !req.entry.is_empty()
        && let Some(file) = req.files.iter().find(|f| f.path == req.entry)
    {
        return Some(file);
    }
    req.files
        .iter()
        .find(|f| exts.iter().any(|ext| f.path.ends_with(ext)))
        .or_else(|| (req.files.len() == 1).then(|| &req.files[0]))
}

fn stage_files(dir: &Path, req: &TargetJobRequest, exts: &[&str]) -> Result<PathBuf, String> {
    let entry = select_entry_file(req, exts).ok_or_else(|| "no artifact file".to_owned())?;
    let mut entry_path = None;
    for file in &req.files {
        let dest = dir.join(validate_relative_path(&file.path)?);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create staging dir: {e}"))?;
        }
        std::fs::write(&dest, file.content.as_bytes())
            .map_err(|e| format!("write `{}`: {e}", file.path))?;
        if file.path == entry.path {
            entry_path = Some(dest);
        }
    }
    entry_path.ok_or_else(|| "entry file missing after staging".to_owned())
}

fn validate_relative_path(raw: &str) -> Result<PathBuf, String> {
    if raw.is_empty() || Path::new(raw).is_absolute() {
        return Err(format!("invalid artifact path `{raw}`"));
    }
    let mut clean = PathBuf::new();
    for comp in Path::new(raw).components() {
        match comp {
            Component::Normal(part) => clean.push(part),
            Component::CurDir => {}
            _ => return Err(format!("unsafe artifact path `{raw}`")),
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(format!("empty artifact path `{raw}`"));
    }
    Ok(clean)
}

/// Cross-platform structural validator for AMDGPU HSACO ELF64 code objects.
///
/// Avoids the macOS-arm64-gated `object` crate in `crates/faber/Cargo.toml` so AMD `--direct`
/// checks work on Linux, macOS, and Windows with zero external toolchain dependencies.
pub(super) fn validate_hsaco_elf64(b: &[u8]) -> Result<(), String> {
    if b.len() < 64 {
        return Err(format!("ELF64 too short ({} < 64 bytes)", b.len()));
    }
    if &b[0..4] != b"\x7fELF" || b[4] != 2 || b[5] != 1 || b[6] != 1 {
        return Err("invalid ELF64 little-endian header".to_owned());
    }
    let (mach, ver) = (rd_u16(b, 18)?, rd_u32(b, 20)?);
    if mach != EM_AMDGPU || ver != 1 {
        return Err(format!(
            "expected EM_AMDGPU v1, got machine={mach} ver={ver}"
        ));
    }
    let (phoff, shoff) = (rd_u64(b, 32)?, rd_u64(b, 40)?);
    let (eh, phent, phn) = (
        usize::from(rd_u16(b, 52)?),
        usize::from(rd_u16(b, 54)?),
        usize::from(rd_u16(b, 56)?),
    );
    let (shent, shn, strndx) = (
        usize::from(rd_u16(b, 58)?),
        usize::from(rd_u16(b, 60)?),
        rd_u16(b, 62)?,
    );
    if eh < 64 || eh > b.len() || (phn == 0 && shn == 0) {
        return Err(format!(
            "invalid ELF64 layout (eh={eh}, ph={phn}, sh={shn})"
        ));
    }
    if phn > 0 {
        if phent < 56 {
            return Err(format!("invalid e_phentsize {phent}"));
        }
        let base = check_span(b.len(), phoff, mul_u64(phent, phn)?, "program table")?;
        for i in 0..phn {
            let e = base + i * phent;
            check_span(b.len(), rd_u64(b, e + 8)?, rd_u64(b, e + 32)?, "segment")?;
        }
    }
    if shn > 0 {
        if shent < 64 || (strndx != SHN_XINDEX && usize::from(strndx) >= shn) {
            return Err(format!(
                "invalid section table header (shent={shent}, strndx={strndx})"
            ));
        }
        let base = check_span(b.len(), shoff, mul_u64(shent, shn)?, "section table")?;
        for i in 0..shn {
            let e = base + i * shent;
            if rd_u32(b, e + 4)? != SHT_NOBITS {
                check_span(b.len(), rd_u64(b, e + 24)?, rd_u64(b, e + 32)?, "section")?;
            }
        }
    }
    Ok(())
}

fn check_span(total: usize, off: u64, size: u64, label: &str) -> Result<usize, String> {
    let start = usize::try_from(off).map_err(|_| format!("{label} offset overflow"))?;
    let len = usize::try_from(size).map_err(|_| format!("{label} size overflow"))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| format!("{label} range overflow"))?;
    if end > total {
        return Err(format!("{label} exceeds file bounds ({end} > {total})"));
    }
    Ok(start)
}

fn mul_u64(a: usize, b: usize) -> Result<u64, String> {
    a.checked_mul(b)
        .and_then(|v| u64::try_from(v).ok())
        .ok_or_else(|| "table overflow".to_owned())
}
fn rd_u16(b: &[u8], o: usize) -> Result<u16, String> {
    b.get(o..o + 2)
        .and_then(|s| s.try_into().ok())
        .map(u16::from_le_bytes)
        .ok_or_else(|| "truncated u16".to_owned())
}
fn rd_u32(b: &[u8], o: usize) -> Result<u32, String> {
    b.get(o..o + 4)
        .and_then(|s| s.try_into().ok())
        .map(u32::from_le_bytes)
        .ok_or_else(|| "truncated u32".to_owned())
}
fn rd_u64(b: &[u8], o: usize) -> Result<u64, String> {
    b.get(o..o + 8)
        .and_then(|s| s.try_into().ok())
        .map(u64::from_le_bytes)
        .ok_or_else(|| "truncated u64".to_owned())
}
