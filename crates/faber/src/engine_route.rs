//! Loud engine routing for `faber run`: every slow fallback is announced, and strict mode refuses it.
//!
//! The default run engine is the Cranelift JIT for the host program and native lane kernels for
//! the CPU device. Each of them can decline a program and leave it to a slower interpreter: the
//! MIR interpreter for the host half, the interpreted lane engine for one kernel. A decline is a
//! routing fact, not an error, so it used to be silent and a slow run looked like a slow program.
//! This module reports every such landing once, as an informational catalog diagnostic
//! (`ENGINE001` for the host half, `ENGINE002` for a kernel), and under strict engine mode turns
//! the same fact into an error that ends the run with the unavailable exit class.
//!
//! The explicit oracle route (`--device reference`) is the interpreter by request and never
//! reports here. Callers decide where the oracle ends; this module only renders and counts.
//!
//! Policy is process-wide, set once by `faber run` before any route is chosen, because the kernel
//! decline is discovered deep inside device image assembly, far from the command that owns the
//! flag. Without a configured policy every fallback is a note rendered in English.

use std::collections::BTreeSet;
use std::sync::{Mutex, OnceLock};

use radix::module::diagnostics::{Diagnostic, DiagnosticPhase, Severity};
use radix::module::locale::LocalePack;

use crate::exit_status;

/// Catalog code for a run whose host half executes on the MIR interpreter.
pub const HOST_INTERPRETER_CODE: &str = "ENGINE001";

/// Catalog code for one device kernel that executes on the interpreted lane engine.
pub const LANE_INTERPRETER_CODE: &str = "ENGINE002";

/// Diagnostic `issue` of the strict-mode error form of either code.
const REFUSED_ISSUE: &str = "refused";

/// Longest decline text carried into a note; longer text is cut with an ellipsis.
const MAX_DETAIL_CHARS: usize = 240;

/// Process-wide run policy: whether fallbacks are refused, and the pack that renders them.
struct Policy {
    /// Strict engine mode: a fallback ends the run instead of being announced.
    strict: bool,
    /// Diagnostics pack for rendering; `None` renders the English message the producer built.
    pack: Option<LocalePack>,
}

/// The configured policy; unset until `faber run` calls [`configure`].
static POLICY: OnceLock<Policy> = OnceLock::new();

/// Kernel notes already printed, keyed by kernel and cause, so a kernel is reported once per process.
static REPORTED_KERNELS: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

/// Install the run policy. The first call wins; later calls are ignored.
pub fn configure(strict: bool, pack: Option<LocalePack>) {
    let _ = POLICY.set(Policy { strict, pack });
}

/// Whether strict engine mode is on. Without a configured policy it is off.
#[must_use]
pub fn is_strict() -> bool {
    POLICY.get().is_some_and(|policy| policy.strict)
}

/// Why the host half of a run executes on the MIR interpreter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostFallback {
    /// This faber build was compiled without the Cranelift JIT.
    NoJitInBuild,
    /// `--stats` or `--stats-file` when the selected run route has no device-reporting path.
    Stats,
    /// `--shuffle-seed`: map and set iteration shuffling is an interpreter feature.
    ShuffleSeed,
    /// The input is a zip archive, which is extracted and run as an interpreted package.
    Archive,
    /// The program declares an `@ cli` entry in a build with no device runtime: the JIT binds
    /// its options through the device-session preparation, which such a build lacks.
    CliEntry,
    /// A single file imports a sibling module in a build with no device runtime: the JIT links
    /// the import through the device-session preparation, which such a build lacks.
    FileImports,
    /// Cluster placement runs the host program on the interpreter.
    Cluster,
    /// A kernel program in a build with no device runtime.
    NoDeviceRuntime,
    /// The JIT declined the program at compile time; carries its decline text.
    JitDeclined(String),
    /// The JIT declined the host half of a kernel program; carries its decline text.
    KernelHostDeclined(String),
}

impl HostFallback {
    /// The English cause as one line, used as the `detail` fact of the note.
    #[must_use]
    pub fn detail(&self) -> String {
        match self {
            Self::NoJitInBuild => "this faber build has no Cranelift JIT".to_owned(),
            Self::Stats => {
                "--stats and --stats-file need the interpreter on this run route".to_owned()
            }
            Self::ShuffleSeed => "--shuffle-seed needs the interpreter".to_owned(),
            Self::Archive => "zip archives run as an interpreted package".to_owned(),
            Self::CliEntry => {
                "CLI entry options are bound through the device runtime, which this faber build lacks"
                    .to_owned()
            }
            Self::FileImports => {
                "a single file with sibling imports links through the device runtime, which this faber build lacks"
                    .to_owned()
            }
            Self::Cluster => {
                "cluster placement runs the host program on the interpreter".to_owned()
            }
            Self::NoDeviceRuntime => {
                "kernel programs need the device runtime, which this faber build lacks".to_owned()
            }
            Self::JitDeclined(text) => format!("clif-jit declined: {}", one_line(text)),
            Self::KernelHostDeclined(text) => format!(
                "clif-jit declined the host half of this kernel program: {}",
                one_line(text)
            ),
        }
    }
}

/// Reduce a decline text to one short line: the first nonblank line, runs of whitespace collapsed,
/// the generic `code generation failed:` and `clif target declines:` envelopes removed, and a long
/// remainder cut with `...`.
#[must_use]
pub fn one_line(text: &str) -> String {
    let first = text
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    let collapsed = first.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed
        .strip_prefix("code generation failed: ")
        .unwrap_or(&collapsed);
    let trimmed = trimmed
        .strip_prefix("clif target declines: ")
        .unwrap_or(trimmed);
    if trimmed.chars().count() <= MAX_DETAIL_CHARS {
        return trimmed.to_owned();
    }
    let cut: String = trimmed.chars().take(MAX_DETAIL_CHARS).collect();
    format!("{}...", cut.trim_end())
}

/// Build the `ENGINE001` diagnostic: a note, or under `strict` the error form of the same fact.
#[must_use]
pub fn host_interpreter_diagnostic(reason: &HostFallback, strict: bool) -> Diagnostic {
    let detail = reason.detail();
    let (severity, message) = if strict {
        (
            Severity::Error,
            format!("refusing to run on the MIR interpreter (strict engine mode): {detail}"),
        )
    } else {
        (
            Severity::Info,
            format!("running on the MIR interpreter (slow): {detail}"),
        )
    };
    finish(
        Diagnostic::new(severity, message).with_code(HOST_INTERPRETER_CODE),
        strict,
    )
    .with_arg("detail", detail)
}

/// Build the `ENGINE002` diagnostic for one kernel: a note, or under `strict` the error form.
#[must_use]
pub fn lane_interpreter_diagnostic(kernel: &str, detail: &str, strict: bool) -> Diagnostic {
    let detail = one_line(detail);
    let (severity, message) = if strict {
        (
            Severity::Error,
            format!(
                "refusing to run kernel `{kernel}` on the interpreted lane engine (strict engine mode): {detail}"
            ),
        )
    } else {
        (
            Severity::Info,
            format!("kernel `{kernel}` runs on the interpreted lane engine (slow): {detail}"),
        )
    };
    finish(
        Diagnostic::new(severity, message).with_code(LANE_INTERPRETER_CODE),
        strict,
    )
    .with_arg("kernel", kernel.to_owned())
    .with_arg("detail", detail)
}

/// Tag a strict-mode error with its issue and the unavailable exit class.
fn finish(diagnostic: Diagnostic, strict: bool) -> Diagnostic {
    let diagnostic = diagnostic.with_phase(DiagnosticPhase::Tool);
    if strict {
        diagnostic
            .with_arg("issue", REFUSED_ISSUE)
            .with_arg(exit_status::CLASS_ARG, exit_status::CLASS_UNAVAILABLE)
    } else {
        diagnostic
    }
}

/// Render one engine diagnostic as a single line with the configured pack, falling back to the
/// producer's English message when no pack is configured or the pack cannot render it.
fn render(diagnostic: &Diagnostic) -> String {
    let pack = POLICY.get().and_then(|policy| policy.pack.as_ref());
    pack.and_then(|pack| radix::module::diagnostics::render_plain_with_pack(diagnostic, pack).ok())
        .unwrap_or_else(|| radix::module::diagnostics::render_plain(diagnostic))
}

/// Report that the host half of this run executes on the MIR interpreter, once, before it starts.
///
/// Under strict engine mode this prints the refusal and ends the process with the unavailable
/// exit class, so no program code has run. Otherwise it prints one note line on stderr.
pub fn note_host_interpreter(reason: &HostFallback) {
    let strict = is_strict();
    let diagnostic = host_interpreter_diagnostic(reason, strict);
    eprintln!("{}", render(&diagnostic));
    if strict {
        exit_status::exit_for_run_diagnostic(&diagnostic);
    }
}

/// Report that one device kernel executes on the interpreted lane engine.
///
/// A note is printed once per kernel and cause per process, however many images are assembled or
/// kernels launched. Under strict engine mode this returns the refusal as an error for the caller
/// to report, so the session never starts.
///
/// # Errors
///
/// Returns the strict-mode `ENGINE002` error diagnostic; non-strict runs never fail here.
pub fn note_lane_interpreter(kernel: &str, detail: &str) -> Result<(), Vec<Diagnostic>> {
    if is_strict() {
        return Err(vec![lane_interpreter_diagnostic(kernel, detail, true)]);
    }
    let key = format!("{kernel}\u{0}{}", one_line(detail));
    let first = REPORTED_KERNELS
        .lock()
        .map_or(true, |mut seen| seen.insert(key));
    if first {
        eprintln!(
            "{}",
            render(&lane_interpreter_diagnostic(kernel, detail, false))
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "engine_route_test.rs"]
mod tests;
