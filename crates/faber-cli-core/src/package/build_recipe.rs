//! Shared process-exit, tool-lookup, and diagnostic-reporting helpers for package builds and runs.
//!
//! Tool lookup checks for files, not executable permissions. Only `report_and_exit_mode` renders
//! diagnostics and terminates the process; callers otherwise retain control over reporting and
//! exit policy.

use std::ffi::OsStr;
use std::path::PathBuf;
use std::process::ExitStatus;

use radix::module::diagnostics::Diagnostic;

/// Find the first file named `tool` on an explicit `PATH` value.
///
/// A tool containing the platform's main path separator is checked directly,
/// even when `path` is `None`. Otherwise `None` means no search path. File
/// existence is not proof of executability; no extension search is performed.
/// The returned path retains the matching directory's spelling. In particular,
/// a relative `PATH` entry yields a relative result, not a canonical tool path.
pub(crate) fn find_tool(tool: &str, path: Option<&OsStr>) -> Option<PathBuf> {
    if tool.contains(std::path::MAIN_SEPARATOR) {
        let direct = PathBuf::from(tool);
        return direct.is_file().then_some(direct);
    }
    std::env::split_paths(path?)
        .map(|directory| directory.join(tool))
        .find(|candidate| candidate.is_file())
}

/// Convert a child status into a shell-style integer.
///
/// On Unix, signal termination yields `128 + signal`; otherwise use the exit
/// code. A status with neither a code nor a recognized signal yields `1`.
pub fn exit_code_of(status: ExitStatus) -> i32 {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = status.signal() {
            return 128 + signal;
        }
    }
    status.code().unwrap_or(1)
}

/// Whether `pack` has a reader-pack row for the package refusal `diag`.
fn pack_has_row(diag: &Diagnostic, pack: Option<&radix::module::locale::LocalePack>) -> bool {
    !crate::postprocess::package_refusal_without_row(diag, pack)
}

/// Print the failure of a built-program build or run and terminate. In
/// expanded mode every diagnostic renders through the shared renderer. In
/// compact mode a package diagnostic with a reader-pack row renders through
/// the row; one without has no message template, so it renders in the shared
/// plain form, keeping its `code:issue` identity ahead of its message. Any
/// other diagnostic renders as usual.
///
/// Writes to stderr and exits using the shared diagnostic-status policy; even
/// an empty slice does not return. `None` selects rendering without a locale pack.
/// Callers must not expect stack unwinding or guard destruction after this call.
pub(crate) fn report_and_exit_mode(
    diagnostics: &[Diagnostic],
    locale_pack: Option<&radix::module::locale::LocalePack>,
    mode: radix::services::DiagnosticMode,
) -> ! {
    crate::postprocess::print_diagnostics_or_compact(diagnostics, mode, locale_pack, |batch| {
        for diag in batch {
            if crate::postprocess::is_package_diagnostic(diag) && !pack_has_row(diag, locale_pack) {
                // No message template, but the identity is still the report's
                // key: print it so a named capability refusal stays visible.
                eprintln!("{}", radix::module::diagnostics::render_plain(diag));
            } else {
                crate::postprocess::print_diagnostics(
                    std::slice::from_ref(diag),
                    radix::services::DiagnosticMode::Normal,
                    locale_pack,
                );
            }
        }
    });
    crate::exit_status::exit_for_diagnostics(diagnostics);
}
