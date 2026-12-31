//! Private whole-case transport for the resident corpus worker.

use super::isolation::ResourceLimits;
use super::manifest::ManifestCase;
use super::supervisor::{
    ControlRequest, ControlResponse, DEFAULT_MAX_FRAME_BYTES, PROTOCOL_VERSION, encode_frame,
    read_frame,
};
use super::unified::{CaseReport, UnifiedConfig, run_single_case};
use super::unified_cache::CacheProfile;
use super::unified_targets::ProductionBackends;
use radix::module::driver::{CapLevel, DiagnosticLevel, DiagnosticPolicy, DiagnosticRule};
use serde::{Deserialize, Deserializer, Serialize};
use std::io::{Read, Write};
use std::path::PathBuf;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CaseRequest {
    pub(super) case: ManifestCase,
    pub(super) targets: Vec<String>,
    pub(super) limits: ResourceLimits,
    pub(super) device: String,
    pub(super) library_home: Option<PathBuf>,
    pub(super) cache_dir: Option<PathBuf>,
    #[serde(default)]
    pub(super) static_preflight_helper: Option<PathBuf>,
    pub(super) cache_profile: CacheProfile,
    pub(super) diagnostics: PolicyWire,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum SelectorWire {
    Warnings,
    Code(String),
    Group(u8),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PolicyWire {
    deny_warnings: bool,
    deny_deprecated: bool,
    rules: Vec<(SelectorWire, String)>,
    cap: Option<String>,
}

impl From<&DiagnosticPolicy> for PolicyWire {
    fn from(policy: &DiagnosticPolicy) -> Self {
        Self {
            deny_warnings: policy.deny_warnings,
            deny_deprecated: policy.deny_deprecated,
            rules: policy
                .rules
                .iter()
                .map(|rule| {
                    (
                        match &rule.selector {
                            radix::module::driver::DiagnosticSelector::Warnings => {
                                SelectorWire::Warnings
                            }
                            radix::module::driver::DiagnosticSelector::Code(code) => {
                                SelectorWire::Code(code.clone())
                            }
                            radix::module::driver::DiagnosticSelector::Group(group) => {
                                SelectorWire::Group(group.bits())
                            }
                        },
                        rule.level.as_str().to_owned(),
                    )
                })
                .collect(),
            cap: policy.cap.map(|cap| {
                match cap {
                    CapLevel::Allow => "allow",
                    CapLevel::Warn => "warn",
                }
                .to_owned()
            }),
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
impl CaseRequest {
    pub(super) fn new(case: ManifestCase, targets: Vec<String>, config: &UnifiedConfig) -> Self {
        Self {
            case,
            targets,
            limits: config.limits.clone(),
            device: config.device.clone(),
            library_home: config.library_home.clone(),
            cache_dir: config.cache_dir.clone(),
            static_preflight_helper: config.static_preflight_helper.clone(),
            cache_profile: config.cache_profile,
            diagnostics: PolicyWire::from(&config.diagnostic_policy),
        }
    }
}

impl PolicyWire {
    fn into_policy(self) -> Result<DiagnosticPolicy, String> {
        let mut rules = Vec::with_capacity(self.rules.len());
        for (selector, level) in self.rules {
            let level = DiagnosticLevel::parse(&level).ok_or("invalid diagnostic level")?;
            let selector = match selector {
                SelectorWire::Warnings => radix::module::driver::DiagnosticSelector::Warnings,
                SelectorWire::Code(code) => radix::module::driver::DiagnosticSelector::Code(code),
                SelectorWire::Group(bits) => {
                    use radix::module::diagnostics::DiagnosticGroups as G;
                    if bits & !G::ALL.bits() != 0 {
                        return Err("invalid diagnostic group".to_owned());
                    }
                    let mut group = G::NONE;
                    for part in [G::DEPRECATED, G::FUTURE_INCOMPAT, G::PERF, G::STYLE] {
                        if bits & part.bits() != 0 {
                            group = group.union(part);
                        }
                    }
                    if bits == G::ALL.bits() {
                        group = G::ALL;
                    } else if bits & 16 != 0 {
                        return Err("invalid diagnostic group".to_owned());
                    }
                    radix::module::driver::DiagnosticSelector::Group(group)
                }
            };
            rules.push(DiagnosticRule::new(selector, level));
        }
        let cap = match self.cap.as_deref() {
            None => None,
            Some("allow") => Some(CapLevel::Allow),
            Some("warn") => Some(CapLevel::Warn),
            Some(_) => return Err("invalid diagnostic cap".to_owned()),
        };
        Ok(DiagnosticPolicy {
            deny_warnings: self.deny_warnings,
            deny_deprecated: self.deny_deprecated,
            rules,
            cap,
        })
    }
}

pub(super) fn deserialize_label<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<&'static str, D::Error> {
    let label = String::deserialize(deserializer)?;
    match label.as_str() {
        "pass" => Ok("pass"),
        "fail" => Ok("fail"),
        "refused" => Ok("refused"),
        "not-applicable" => Ok("not-applicable"),
        "discover" => Ok("discover"),
        "analyze" => Ok("analyze"),
        "qualify" => Ok("qualify"),
        "emit" => Ok("emit"),
        "run" => Ok("run"),
        "mir" => Ok("mir"),
        "lir" => Ok("lir"),
        "jit" => Ok("jit"),
        "setup" => Ok("setup"),
        "test" => Ok("test"),
        "lower" => Ok("lower"),
        "build" => Ok("build"),
        "link" => Ok("link"),
        "load" => Ok("load"),
        "reanalysis" => Ok("reanalysis"),
        _ => Err(serde::de::Error::custom("unknown report label")),
    }
}

/// Serve one request at a time. The callback is injectable so framing is tested without JIT.
fn serve<
    R: Read,
    W: Write,
    F: FnMut(CaseRequest, PathBuf) -> Result<(CaseReport, bool), String>,
>(
    input: &mut R,
    output: &mut W,
    mut execute: F,
) -> Result<(), String> {
    let mut generation = None;
    loop {
        let Some(request) = read_frame::<_, ControlRequest>(input, DEFAULT_MAX_FRAME_BYTES)
            .map_err(|e| e.to_string())?
        else {
            return Ok(());
        };
        let (report_index, case_id, target, attempt, worker_generation, workspace_dir, payload) =
            match request {
                ControlRequest::Shutdown { protocol_version }
                    if protocol_version == PROTOCOL_VERSION =>
                {
                    return Ok(());
                }
                ControlRequest::Shutdown { .. } => {
                    return Err("unsupported protocol version".to_owned());
                }
                ControlRequest::Run {
                    protocol_version,
                    report_index,
                    case_id,
                    target,
                    attempt,
                    worker_generation,
                    workspace_dir,
                    payload,
                    ..
                } if protocol_version == PROTOCOL_VERSION => (
                    report_index,
                    case_id,
                    target,
                    attempt,
                    worker_generation,
                    workspace_dir,
                    payload,
                ),
                ControlRequest::Run { .. } => return Err("unsupported protocol version".to_owned()),
            };
        if generation.is_some_and(|previous| previous != worker_generation) {
            return Err("worker generation mismatch".to_owned());
        }
        generation = Some(worker_generation);
        let request: CaseRequest = serde_json::from_slice(&payload).map_err(|e| e.to_string())?;
        if request.case.index != report_index || request.case.id != case_id || target != "unified" {
            return Err("worker request identity mismatch".to_owned());
        }
        let mut seen = std::collections::BTreeSet::new();
        if request.targets.iter().any(|name| {
            !seen.insert(name)
                || request
                    .case
                    .targets
                    .get(name)
                    .is_none_or(|contract| contract.target != *name)
        }) {
            return Err("invalid worker target contracts".to_owned());
        }
        let workspace = workspace_dir.ok_or("worker request missing workspace")?;
        let fingerprint = request.case.fingerprint.clone();
        let (report, released) = execute(request, workspace)?;
        if report.index != report_index
            || report.case_id != case_id
            || report.fingerprint != fingerprint
        {
            return Err("worker report identity mismatch".to_owned());
        }
        let stdout = serde_json::to_vec(&report).map_err(|e| e.to_string())?;
        let response = ControlResponse::Completed {
            protocol_version: PROTOCOL_VERSION,
            report_index,
            case_id,
            target,
            attempt,
            worker_generation,
            exit_code: 0,
            stdout,
            stderr: Vec::new(),
            stdout_truncated: false,
            stderr_truncated: false,
            released,
        };
        let frame = encode_frame(&response, DEFAULT_MAX_FRAME_BYTES).map_err(|e| e.to_string())?;
        output.write_all(&frame).map_err(|e| e.to_string())?;
        output.flush().map_err(|e| e.to_string())?;
        if !released {
            return Ok(());
        }
    }
}

#[cfg(unix)]
pub(crate) fn run() -> Result<(), String> {
    use std::os::fd::{AsRawFd, FromRawFd};
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "mir-clif"))]
    super::resident_isa::enable_worker();
    // Duplicate both protocol descriptors with close-on-exec so target tools cannot inherit them.
    let in_fd = unsafe { libc::fcntl(libc::STDIN_FILENO, libc::F_DUPFD_CLOEXEC, 3) };
    if in_fd < 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    let mut input = unsafe { std::fs::File::from_raw_fd(in_fd) };
    let out_fd = unsafe { libc::fcntl(libc::STDOUT_FILENO, libc::F_DUPFD_CLOEXEC, 3) };
    if out_fd < 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    let mut output = unsafe { std::fs::File::from_raw_fd(out_fd) };
    let null = std::fs::File::open("/dev/null").map_err(|e| e.to_string())?;
    if unsafe { libc::dup2(null.as_raw_fd(), libc::STDIN_FILENO) } < 0
        || unsafe { libc::dup2(libc::STDERR_FILENO, libc::STDOUT_FILENO) } < 0
    {
        return Err(std::io::Error::last_os_error().to_string());
    }
    let _control_fds =
        super::fork_control::register_worker(in_fd, out_fd).map_err(str::to_owned)?;
    #[cfg(feature = "mir-clif")]
    faber_package::package::register_clif_runtime();
    let mut checker_path: Option<PathBuf> = None;
    let mut preflight: Option<super::static_preflight::Preflight> = None;
    serve(&mut input, &mut output, |request, workspace_root| {
        let diagnostic_policy = request.diagnostics.into_policy()?;
        let config = UnifiedConfig {
            workspace_root,
            max_workers: 1,
            limits: request.limits,
            device: request.device,
            library_home: request.library_home,
            cache_dir: request.cache_dir,
            static_preflight_helper: request.static_preflight_helper,
            cache_profile: request.cache_profile,
            diagnostic_policy,
        };
        if checker_path != config.static_preflight_helper {
            drop(preflight.take());
            checker_path.clone_from(&config.static_preflight_helper);
            preflight = checker_path
                .as_deref()
                .map(super::static_preflight::Preflight::new);
        }
        let report = run_single_case(
            &request.case,
            &request.targets,
            &config,
            &ProductionBackends,
            preflight.as_mut(),
        );
        // A timed-out inner target may still be cleaning up. Preserve its report, but do not
        // release or reuse this process unless no background threads remain.
        Ok((report, super::unified_targets::is_single_threaded()))
    })
}

#[cfg(not(unix))]
pub(crate) fn run() -> Result<(), String> {
    Err("unified worker requires Unix".to_owned())
}

#[cfg(test)]
#[path = "unified_worker_test.rs"]
mod unified_worker_test;
