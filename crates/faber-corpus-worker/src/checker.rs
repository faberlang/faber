//! External-command target checkers probing only installed toolchains on the host.
//!
//! All subprocess execution routes through [`crate::process_runner::run_command`],
//! which supervises children via `faber:process/pool_*`.

#[cfg(test)]
#[path = "checker_test.rs"]
mod tests;

use crate::process_runner::{CommandOutput, run_command};
use crate::protocol::{
    MAX_WIRE_PAYLOAD_BYTES, TargetCapability, TargetJobRequest, TargetJobResponse, Tier,
};
use crate::worker::TargetChecker;
use crate::worker_pool::{error_response, ok_response};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

const DEFAULT_CHECK_TIMEOUT: Duration = Duration::from_secs(30);
const PROBE_TIMEOUT: Duration = Duration::from_secs(3);

/// Descriptor for one external check-tier toolchain.
#[derive(Clone, Copy, Debug)]
struct TargetSpec {
    target: &'static str,
    bins: &'static [&'static str],
    version_flag: &'static str,
    mode: CheckMode,
}

#[derive(Clone, Copy, Debug)]
enum CheckMode {
    ClangSyntax,
    GoVetOrBuild,
    RustMetadata,
    SwiftTypecheck,
    LlvmVerify,
    WgslValidate,
    CudaPtxas,
    FortranSyntax,
    HaskellNoCode,
    OdinCheck,
    PascalSyntax,
    CobolSyntax,
    RacketSexp,
    TypeScriptCheck,
    PythonCompile,
}

const TARGET_SPECS: &[TargetSpec] = &[
    TargetSpec {
        target: "c",
        bins: &["clang"],
        version_flag: "--version",
        mode: CheckMode::ClangSyntax,
    },
    TargetSpec {
        target: "go",
        bins: &["go"],
        version_flag: "version",
        mode: CheckMode::GoVetOrBuild,
    },
    TargetSpec {
        target: "rust",
        bins: &["rustc"],
        version_flag: "--version",
        mode: CheckMode::RustMetadata,
    },
    TargetSpec {
        target: "swift",
        bins: &["swiftc"],
        version_flag: "--version",
        mode: CheckMode::SwiftTypecheck,
    },
    TargetSpec {
        target: "llvm",
        bins: &["opt", "llvm-as"],
        version_flag: "--version",
        mode: CheckMode::LlvmVerify,
    },
    TargetSpec {
        target: "wgsl",
        bins: &["naga", "tint"],
        version_flag: "--version",
        mode: CheckMode::WgslValidate,
    },
    TargetSpec {
        target: "cuda",
        bins: &["ptxas"],
        version_flag: "--version",
        mode: CheckMode::CudaPtxas,
    },
    TargetSpec {
        target: "fortran",
        bins: &["gfortran"],
        version_flag: "--version",
        mode: CheckMode::FortranSyntax,
    },
    TargetSpec {
        target: "haskell",
        bins: &["ghc"],
        version_flag: "--version",
        mode: CheckMode::HaskellNoCode,
    },
    TargetSpec {
        target: "odin",
        bins: &["odin"],
        version_flag: "version",
        mode: CheckMode::OdinCheck,
    },
    TargetSpec {
        target: "pascal",
        bins: &["fpc"],
        version_flag: "-iV",
        mode: CheckMode::PascalSyntax,
    },
    TargetSpec {
        target: "cobol",
        bins: &["cobc"],
        version_flag: "--version",
        mode: CheckMode::CobolSyntax,
    },
    TargetSpec {
        target: "sexp",
        bins: &["racket"],
        version_flag: "--version",
        mode: CheckMode::RacketSexp,
    },
    TargetSpec {
        target: "ts",
        bins: &["tsc", "node"],
        version_flag: "--version",
        mode: CheckMode::TypeScriptCheck,
    },
    TargetSpec {
        target: "python",
        bins: &["python3"],
        version_flag: "--version",
        mode: CheckMode::PythonCompile,
    },
];

/// Return all supported target names in canonical table order.
pub fn known_targets() -> Vec<&'static str> {
    TARGET_SPECS.iter().map(|s| s.target).collect()
}

/// Probe installed toolchains for the requested targets (all known targets if `selected` is empty).
///
/// # Errors
/// Returns an error if `selected` contains an unknown target name.
pub fn build_checkers(selected: &[String]) -> Result<Vec<Box<dyn TargetChecker>>, String> {
    let mut checkers: Vec<Box<dyn TargetChecker>> = Vec::new();
    if selected.is_empty() {
        for spec in TARGET_SPECS {
            if let Some(c) = ExternalTargetChecker::probe(*spec) {
                checkers.push(Box::new(c));
            }
        }
        return Ok(checkers);
    }
    for name in selected {
        let Some(spec) = TARGET_SPECS.iter().find(|s| s.target == name) else {
            return Err(format!("unknown target `{name}`"));
        };
        if let Some(c) = ExternalTargetChecker::probe(*spec) {
            checkers.push(Box::new(c));
        }
    }
    Ok(checkers)
}

/// Probe installed capabilities without launching a mesh node.
///
/// # Errors
/// Returns an error if `selected` contains an unknown target name.
pub fn probe_capabilities(selected: &[String]) -> Result<Vec<TargetCapability>, String> {
    let checkers = build_checkers(selected)?;
    Ok(checkers
        .into_iter()
        .flat_map(|c| c.capabilities())
        .collect())
}

/// Check-tier adapter backed by one installed external toolchain binary.
#[derive(Clone, Debug)]
pub struct ExternalTargetChecker {
    spec: TargetSpec,
    bin_path: PathBuf,
    bin_name: &'static str,
    toolchain_id: String,
}

impl ExternalTargetChecker {
    fn probe(spec: TargetSpec) -> Option<Self> {
        for &bin_name in spec.bins {
            let Some(bin_path) = find_in_path(bin_name) else {
                continue;
            };
            let argv = vec![bin_path.display().to_string(), spec.version_flag.to_owned()];
            let version = match run_command(&argv, None, PROBE_TIMEOUT) {
                Ok(out) if !out.timed_out && out.exit_code == Some(0) => first_line(&out),
                _ => "installed".to_owned(),
            };
            let toolchain_id = format!("{bin_name}:{version}");
            return Some(Self {
                spec,
                bin_path,
                bin_name,
                toolchain_id,
            });
        }
        None
    }

    fn build_argv(&self, entry: &Path, workdir: &Path) -> Vec<String> {
        let bin = self.bin_path.display().to_string();
        let e = entry.display().to_string();
        match self.spec.mode {
            CheckMode::ClangSyntax => vec![bin, "-fsyntax-only".to_owned(), e],
            CheckMode::GoVetOrBuild => vec![
                bin,
                "build".to_owned(),
                "-o".to_owned(),
                "/dev/null".to_owned(),
                e,
            ],
            CheckMode::RustMetadata => vec![
                bin,
                "--emit=metadata".to_owned(),
                "--out-dir".to_owned(),
                workdir.display().to_string(),
                e,
            ],
            CheckMode::SwiftTypecheck => vec![bin, "-typecheck".to_owned(), e],
            CheckMode::LlvmVerify if self.bin_name == "opt" => {
                vec![bin, "-passes=verify".to_owned(), "-disable-output".to_owned(), e]
            }
            CheckMode::LlvmVerify => vec![bin, "-o".to_owned(), "/dev/null".to_owned(), e],
            CheckMode::WgslValidate if self.bin_name == "tint" => {
                vec![bin, "--validate-only".to_owned(), e]
            }
            CheckMode::WgslValidate => vec![bin, e],
            CheckMode::CudaPtxas => vec![bin, "-o".to_owned(), "/dev/null".to_owned(), e],
            CheckMode::FortranSyntax => vec![bin, "-fsyntax-only".to_owned(), e],
            CheckMode::HaskellNoCode => vec![
                bin,
                "-fno-code".to_owned(),
                "-outputdir".to_owned(),
                workdir.display().to_string(),
                e,
            ],
            CheckMode::OdinCheck => vec![
                bin,
                "check".to_owned(),
                workdir.display().to_string(),
                "-no-entry-point".to_owned(),
            ],
            CheckMode::PascalSyntax => vec![
                bin,
                "-s".to_owned(),
                format!("-FE{}", workdir.display()),
                e,
            ],
            CheckMode::CobolSyntax => vec![bin, "-fsyntax-only".to_owned(), e],
            CheckMode::RacketSexp => vec![
                bin,
                "-e".to_owned(),
                "(let ((p (open-input-file (vector-ref (current-command-line-arguments) 0)))) (let loop () (unless (eof-object? (read p)) (loop))))".to_owned(),
                "--".to_owned(),
                e,
            ],
            CheckMode::TypeScriptCheck if self.bin_name == "tsc" => {
                vec![bin, "--noEmit".to_owned(), "--strict".to_owned(), e]
            }
            CheckMode::TypeScriptCheck => vec![bin, "--check".to_owned(), e],
            CheckMode::PythonCompile => vec![
                bin,
                "-m".to_owned(),
                "py_compile".to_owned(),
                e,
            ],
        }
    }
}

impl TargetChecker for ExternalTargetChecker {
    fn capabilities(&self) -> Vec<TargetCapability> {
        vec![TargetCapability {
            target: self.spec.target.to_owned(),
            tiers: vec![Tier::Check],
            toolchain_id: self.toolchain_id.clone(),
            max_payload_bytes: u64::try_from(MAX_WIRE_PAYLOAD_BYTES).unwrap_or(u64::MAX),
        }]
    }

    fn check(&self, request: &TargetJobRequest) -> TargetJobResponse {
        let dir = match tempfile::tempdir() {
            Ok(d) => d,
            Err(e) => {
                return error_response(&request.job_id, "prepare", format!("tempdir: {e}"), 0);
            }
        };
        if let Err(e) = materialize_files(dir.path(), &request.files) {
            return error_response(&request.job_id, "prepare", e, 0);
        }
        let entry = match resolve_safe_relative(dir.path(), &request.entry) {
            Ok(p) => p,
            Err(e) => return error_response(&request.job_id, "prepare", e, 0),
        };
        let argv = self.build_argv(&entry, dir.path());
        let timeout = if request.timeout_ms > 0 {
            Duration::from_millis(request.timeout_ms)
        } else {
            DEFAULT_CHECK_TIMEOUT
        };
        match run_command(&argv, Some(dir.path()), timeout) {
            Ok(out) => command_output_to_response(&request.job_id, out),
            Err(e) => error_response(&request.job_id, "check", e, 0),
        }
    }
}

pub(crate) fn resolve_safe_relative(root: &Path, raw: &str) -> Result<PathBuf, String> {
    if raw.is_empty() {
        return Err("empty file path".to_owned());
    }
    let rel = Path::new(raw);
    let mut clean = PathBuf::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(part) => clean.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("unsafe artifact path `{raw}`"));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(format!("unsafe artifact path `{raw}`"));
    }
    Ok(root.join(clean))
}

fn materialize_files(root: &Path, files: &[crate::protocol::ArtifactFile]) -> Result<(), String> {
    for file in files {
        let dest = resolve_safe_relative(root, &file.path)?;
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create dir `{}`: {e}", parent.display()))?;
        }
        std::fs::write(&dest, file.content.as_bytes())
            .map_err(|e| format!("write `{}`: {e}", dest.display()))?;
    }
    Ok(())
}

fn command_output_to_response(job_id: &str, out: CommandOutput) -> TargetJobResponse {
    if out.timed_out {
        return TargetJobResponse {
            stdout: out.stdout,
            stderr: out.stderr,
            ..error_response(
                job_id,
                "timeout",
                "toolchain check timed out",
                out.timing_ms,
            )
        };
    }
    if out.exit_code == Some(0) {
        return TargetJobResponse {
            stdout: out.stdout,
            stderr: out.stderr,
            ..ok_response(job_id, "check", out.timing_ms)
        };
    }
    let diag = String::from_utf8_lossy(&out.stderr).trim().to_owned();
    let fallback = if diag.is_empty() {
        format!("toolchain exited with {:?}", out.exit_code.unwrap_or(-1))
    } else {
        diag
    };
    TargetJobResponse {
        exit_code: out.exit_code,
        stdout: out.stdout,
        stderr: out.stderr,
        ..error_response(job_id, "check", fallback, out.timing_ms)
    }
}

fn find_in_path(bin: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(bin);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

#[cfg(unix)]
fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path)
        .is_ok_and(|meta| meta.is_file() && (meta.permissions().mode() & 0o111 != 0))
}

#[cfg(not(unix))]
fn is_executable_file(path: &Path) -> bool {
    path.is_file()
}

fn first_line(out: &CommandOutput) -> String {
    let text = if out.stdout.is_empty() {
        String::from_utf8_lossy(&out.stderr)
    } else {
        String::from_utf8_lossy(&out.stdout)
    };
    let line = text.lines().next().unwrap_or("installed").trim();
    if line.is_empty() {
        "installed".to_owned()
    } else {
        line.chars().take(64).collect()
    }
}
