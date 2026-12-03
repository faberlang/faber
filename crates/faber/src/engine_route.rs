//! Engine routing refusals: no program reaches an interpreter unless the caller asked for it.
//!
//! The run engine is the Cranelift JIT for the host program and native lane kernels for the CPU
//! device. Neither falls back to an interpreter (operator rule, 2026-11-10: zero interpreter
//! fallback). A route that cannot run natively is refused before any program code runs:
//! `ENGINE001` for the host half (a JIT decline, or an option or input only the MIR interpreter
//! serves) and `ENGINE002` for one device kernel the native lane compiler declines. Both exit
//! with the unavailable status. `--device interpreter` is the only way to run a program on the
//! MIR interpreter; it never reports here.
//!
//! As a backstop, the command layer closes the MIR runner's program-execution gate for every
//! command that did not ask for the interpreter; a route this module does not name that still
//! reaches the interpreter is refused there with `ENGINE001` ([`HostFallback::Unrequested`]).
//!
//! The rendering pack is process-wide, set once by the command before any route is chosen,
//! because a kernel decline is discovered deep inside device image assembly, far from the command.

use std::sync::OnceLock;

use radix::module::diagnostics::{Diagnostic, DiagnosticPhase};
use radix::module::locale::LocalePack;

use crate::exit_status;

/// Catalog code for a run whose host half would execute on the MIR interpreter.
pub const HOST_INTERPRETER_CODE: &str = "ENGINE001";

/// Catalog code for one device kernel that would execute on the interpreted lane engine.
pub const LANE_INTERPRETER_CODE: &str = "ENGINE002";

/// Diagnostic `issue` of both engine-route refusals.
const REFUSED_ISSUE: &str = "refused";

/// Longest decline text carried into a refusal; longer text is cut with an ellipsis.
const MAX_DETAIL_CHARS: usize = 240;

/// The pack that renders engine refusals; unset until a command calls [`configure`].
static PACK: OnceLock<Option<LocalePack>> = OnceLock::new();

/// Install the rendering pack. The first call wins; later calls are ignored.
pub fn configure(pack: Option<LocalePack>) {
    drop(PACK.set(pack));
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
    /// A route reached the MIR interpreter without `--device interpreter` (the execution gate).
    Unrequested,
    /// `faber -c` and `faber repl` evaluate source on the MIR interpreter.
    Script,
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
            Self::Unrequested => {
                "this route reached the MIR interpreter, which only an explicit request may use"
                    .to_owned()
            }
            Self::Script => "command strings and the REPL run on the MIR interpreter".to_owned(),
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

/// The `ENGINE001` refusal: an unavailable-class error naming its cause in `detail`.
#[must_use]
pub fn host_interpreter_diagnostic(reason: &HostFallback) -> Diagnostic {
    let detail = reason.detail();
    let guidance = host_interpreter_guidance();
    refusal(Diagnostic::from_id_bridged_with_message(
        radix::module::diagnostics::DiagnosticId::EngineRefused,
        format!("refusing to run on the MIR interpreter: {detail}; {guidance}"),
    ))
    .with_arg("detail", detail)
}

fn host_interpreter_guidance() -> &'static str {
    if cfg!(feature = "interpreter") {
        "pass `--device interpreter` to run on the interpreter"
    } else {
        "this faber build has no interpreter; rebuild with feature `interpreter`"
    }
}

/// The `ENGINE002` refusal for one kernel the native lane compiler does not run.
#[must_use]
pub fn lane_interpreter_diagnostic(kernel: &str, detail: &str) -> Diagnostic {
    let detail = one_line(detail);
    refusal(Diagnostic::from_id_bridged_with_message(
        radix::module::diagnostics::DiagnosticId::EngineRefused002,
        format!("refusing to run kernel `{kernel}` on the interpreted lane engine: {detail}"),
    ))
    .with_arg("kernel", kernel.to_owned())
    .with_arg("detail", detail)
}

/// Tag a refusal with its phase and the unavailable exit class.
fn refusal(diagnostic: Diagnostic) -> Diagnostic {
    diagnostic
        .with_phase(DiagnosticPhase::Tool)
        .with_arg(exit_status::CLASS_ARG, exit_status::CLASS_UNAVAILABLE)
}

/// Render one engine diagnostic as a single line with the configured pack, or the embedded `en`
/// pack when the command configured none, falling back to the producer's English message when
/// neither can render it.
#[must_use]
pub fn render(diagnostic: &Diagnostic) -> String {
    let rendered = match PACK.get().and_then(Option::as_ref) {
        Some(pack) => render_with_pack(diagnostic, pack),
        None => crate::package::embedded_conversion_locale_pack("en")
            .ok()
            .and_then(|pack| render_with_pack(diagnostic, &pack)),
    };
    rendered.unwrap_or_else(|| {
        format!(
            "error[{}:{REFUSED_ISSUE}]: {}",
            diagnostic.code.unwrap_or("ENGINE"),
            diagnostic.message
        )
    })
}

// Locale help is static (and older translations may recommend an unavailable interpreter).
// Replace it only for host refusals with guidance for the binary actually rendering them.
pub(crate) fn render_with_pack(diagnostic: &Diagnostic, pack: &LocalePack) -> Option<String> {
    let is_host =
        diagnostic.diagnostic_id == Some(radix::module::diagnostics::DiagnosticId::EngineRefused);
    if is_host && !pack.diagnostics.contains_key("E0051") {
        return None;
    }
    let rendered = radix::module::diagnostics::render_plain_with_pack(diagnostic, pack).ok()?;
    if is_host {
        let message = rendered
            .split_once("\n  = help:")
            .map_or(rendered.as_str(), |(message, _)| message);
        Some(format!(
            "{message}\n  = help: {}",
            host_interpreter_guidance()
        ))
    } else {
        Some(rendered)
    }
}

/// Expanded diagnostics-mode record for one engine refusal: phase, file, span, and fix
/// ownership with the pack's static help replaced by guidance for the binary actually
/// rendering them (the same rule as [`render_with_pack`]). A pack without the host row
/// keeps that function's `None` policy.
pub(crate) fn render_expanded_with_pack(
    diagnostic: &Diagnostic,
    pack: &LocalePack,
) -> Option<String> {
    let is_host =
        diagnostic.diagnostic_id == Some(radix::module::diagnostics::DiagnosticId::EngineRefused);
    if is_host && !pack.diagnostics.contains_key("E0051") {
        return None;
    }
    let rendered = radix::module::diagnostics::render_expanded_with_pack(diagnostic, pack).ok()?;
    if is_host {
        // Render without fixes to identify the complete help text, including any newlines,
        // without mistaking fix records for part of the help.
        let mut without_fixes = diagnostic.clone();
        without_fixes.fixes.clear();
        let head =
            radix::module::diagnostics::render_expanded_with_pack(&without_fixes, pack).ok()?;
        let fixes = rendered.strip_prefix(&head)?;
        let head = head
            .split_once("\nhelp: ")
            .map_or(head.as_str(), |(head, _)| head);
        Some(format!(
            "{head}\nhelp: {}{fixes}",
            host_interpreter_guidance()
        ))
    } else {
        Some(rendered)
    }
}

/// Refuse a host route that would run on the MIR interpreter: print `ENGINE001` and exit with the
/// unavailable status before any program code runs.
pub fn refuse_host_interpreter(reason: &HostFallback) -> ! {
    let diagnostic = host_interpreter_diagnostic(reason);
    eprintln!("{}", render(&diagnostic));
    exit_status::exit_for_run_diagnostic(&diagnostic);
}

#[cfg(test)]
#[path = "engine_route_test.rs"]
mod tests;
