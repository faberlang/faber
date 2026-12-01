//! Shared command-vector mechanics for external build and run recipes.
//!
//! Target-specific recipe modules supply defaults, placeholder bindings, working
//! directories, and toolchain diagnostic facts. This module applies whole-command
//! project replacements and expands argument vectors without shell parsing. It
//! does not generate compiler output or decide which target can build or run.
//! Callers expand placeholders before lookup and retain responsibility for path
//! bases, artifact existence, and interpreting a returned child status.
//!
//! Tool lookup checks for files, not executable permissions. Launch errors return
//! diagnostics; a launched child's nonzero status is returned as data. Execution
//! inherits standard streams and the parent environment plus explicit overrides.
//! Only `report_and_exit_mode` renders diagnostics and terminates the process;
//! callers otherwise retain control over reporting and exit policy.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus};

use radix::module::diagnostics::Diagnostic;
use radix::program::manifest::ManifestTarget;

/// The toolchain a recipe's missing-tool diagnostic speaks for.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Toolchain {
    /// Product name in the message: "Go programs require `go` on PATH...".
    pub programs: &'static str,
    /// The `issue` fact of the diagnostic.
    pub issue: &'static str,
}

/// Build and run argument vectors before or after placeholder expansion.
///
/// The first word names a program, not shell syntax. Empty vectors can be
/// represented here but are rejected when tool resolution or execution is requested.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Commands {
    /// Tool and arguments for producing the artifact; replaced as a whole by the project.
    pub build: Vec<String>,
    /// Tool and arguments for execution; program arguments are appended separately.
    pub run: Vec<String>,
}

impl Commands {
    /// Replace only commands explicitly present in `[target.<t>]`.
    ///
    /// `None` preserves defaults. `Some` commands replace the entire vector,
    /// including an empty replacement; no argument merging or validation occurs.
    pub(crate) fn with_project(mut self, project: Option<&ManifestTarget>) -> Self {
        if let Some(project) = project {
            if let Some(build) = &project.build {
                self.build.clone_from(build);
            }
            if let Some(run) = &project.run {
                self.run.clone_from(run);
            }
        }
        self
    }
}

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

/// Resolve the first command word using the process's current `PATH`.
///
/// Arguments are ignored for lookup. This reads environment/filesystem state
/// but does not launch the tool or check its permissions.
///
/// # Errors
///
/// Returns the toolchain's diagnostic issue for an empty vector or missing tool.
/// The missing-tool case also carries the `tool` argument.
pub(crate) fn require_tool(
    argv: &[String],
    toolchain: &Toolchain,
) -> Result<PathBuf, Box<Diagnostic>> {
    require_tool_on(argv, std::env::var_os("PATH").as_deref(), toolchain)
}

/// Resolve a command's first word against an explicit `PATH` value.
///
/// Uses the same file-only lookup as `find_tool`, without reading process `PATH`.
///
/// # Errors
///
/// Returns the toolchain's issue for an empty command vector or missing file.
pub(crate) fn require_tool_on(
    argv: &[String],
    path: Option<&OsStr>,
    toolchain: &Toolchain,
) -> Result<PathBuf, Box<Diagnostic>> {
    let Some(tool) = argv.first() else {
        return Err(Box::new(
            crate::package_diagnostic_error(format!(
                "the {} recipe has an empty command",
                toolchain.programs
            ))
            .with_arg("issue", toolchain.issue),
        ));
    };
    find_tool(tool, path).ok_or_else(|| {
        Box::new(
            crate::package_diagnostic_error(format!(
                "{} programs require `{tool}` on PATH, and it was not found",
                toolchain.programs
            ))
            .with_arg("issue", toolchain.issue)
            .with_arg("tool", tool.clone()),
        )
    })
}

/// Expand the placeholders of a command line. A word that is exactly
/// `{name}` and names a list becomes that list's words (none when empty); a
/// word that contains `{name}` and names a value has it replaced in place.
///
/// List expansion takes precedence over scalar replacement, and list elements
/// are not expanded again. Scalar replacements run in the supplied order, so
/// an inserted placeholder may be replaced by a later binding. A list name
/// embedded in a word has no special meaning; unmatched placeholders stay literal.
/// Spaces never split a word. No filesystem access or shell interpretation occurs.
/// Duplicate list names use the first binding; duplicate scalar names participate
/// in the ordinary ordered replacement pass. No binding is required to be used.
pub(crate) fn expand(
    argv: &[String],
    values: &[(&str, &str)],
    lists: &[(&str, &[String])],
) -> Vec<String> {
    let mut out = Vec::with_capacity(argv.len());
    for word in argv {
        if let Some((_, items)) = lists
            .iter()
            .find(|(name, _)| word.as_str() == format!("{{{name}}}"))
        {
            out.extend(items.iter().cloned());
            continue;
        }
        let mut word = word.clone();
        for (name, value) in values {
            word = word.replace(&format!("{{{name}}}"), value);
        }
        out.push(word);
    }
    out
}

/// Run a command line with the caller's standard streams and return how it
/// ended. `extra` is appended to the command line; `env` is set for the child
/// only. Unspecified environment variables are inherited and `cwd` must be a
/// directory suitable for launching the child. No shell is involved.
///
/// A nonzero child status is `Ok`, leaving failure policy to the caller. There
/// is no timeout, output capture, or generated-file cleanup here.
/// Lookup happens before the child's directory change and does not absolutize the
/// result: recipes using relative tool paths or relative `PATH` entries must make
/// those paths usable from `cwd` as well as from the parent's working directory.
///
/// # Errors
///
/// Returns the toolchain's diagnostic for an empty/missing tool or a spawn/wait
/// failure, including unusable working directories and permission failures.
pub(crate) fn run_inherited(
    argv: &[String],
    extra: &[String],
    cwd: &Path,
    env: &[(String, String)],
    toolchain: &Toolchain,
) -> Result<ExitStatus, Box<Diagnostic>> {
    // Resolution also rejects empty commands before the argument slice below.
    let tool = require_tool(argv, toolchain)?;
    Command::new(&tool)
        .args(&argv[1..])
        .args(extra)
        .envs(env.iter().map(|(key, value)| (key, value)))
        .current_dir(cwd)
        .status()
        .map_err(|err| {
            Box::new(
                crate::package_diagnostic_error(format!("failed to execute `{}`: {err}", argv[0]))
                    .with_arg("issue", toolchain.issue),
            )
        })
}

/// Convert a child status into a shell-style integer.
///
/// On Unix, signal termination yields `128 + signal`; otherwise use the exit
/// code. A status with neither a code nor a recognized signal yields `1`.
pub(crate) fn exit_code_of(status: ExitStatus) -> i32 {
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
    let (Some(pack), Some(issue)) = (pack, diag.issue()) else {
        return false;
    };
    let has_flat = diag
        .diagnostic_id()
        .filter(|id| *id != radix::module::diagnostics::DiagnosticId::PackageBuildFailed)
        .or_else(|| {
            radix::module::diagnostics::lookup_by_legacy(
                crate::PACKAGE_DIAGNOSTIC_CODE,
                Some(issue),
            )
        })
        .is_some_and(|id| pack.diagnostics.contains_key(id.code()));
    has_flat
        || pack
            .diagnostics
            .get(crate::PACKAGE_DIAGNOSTIC_CODE)
            .is_some_and(|package| package.issues.contains_key(issue))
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
            if diag.code == Some(crate::PACKAGE_DIAGNOSTIC_CODE) && !pack_has_row(diag, locale_pack)
            {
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

/// Make one nonempty ASCII artifact stem, not a complete path.
///
/// Retains letters, digits, `_`, and `-`; every other Unicode scalar becomes
/// `_`. Empty input yields `program`. Distinct inputs may collide, and the
/// result is not checked against platform-reserved names or length limits.
pub(crate) fn sanitize_file_stem(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "program".to_owned()
    } else {
        cleaned
    }
}

#[cfg(test)]
#[path = "build_recipe_test.rs"]
mod tests;
