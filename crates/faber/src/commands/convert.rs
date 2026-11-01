//! `faber convert` — explicit reader-locale source conversion.
//!
//! `faber convert <path> --to <LOCALE>` re-emits a Faber source file in the
//! target reader-locale surface (HIR-backed round-trip — the machinery the
//! former `faber format --locale` mode used). Conversion is never implicit:
//! `--to` is required, unknown locales fail closed listing embedded packs.
//! Report-only unless `--write` is given. Exit statuses are classed (usage,
//! no-input, cant-create); drift found in report mode exits plain failure.
//! See `docs/operator/convert-command.md`.

use super::format::{RewriteTally, RewriteVerb};
use faber_cli::exit_status;
use faber_cli::package::available_locales;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Arguments for `faber convert`: the handler-side image of the parsed CLI
/// shape (`ConvertArgs` in the cli module).
#[derive(Debug, Clone)]
pub struct ConvertCommand {
    /// How diagnostics render (compact vs message and help), from
    /// `--no-diagnostics`.
    pub diagnostic_mode: radix::services::DiagnosticMode,
    /// Files or directories to convert; empty resolves to the current
    /// directory. Roots collect `*.fab` recursively (skipping `target`,
    /// `.git`, `node_modules`), sorted and deduplicated.
    pub paths: Vec<PathBuf>,
    /// The one target reader locale every selected file converts to.
    pub to: String,
    /// Forced source reader locale; `None` lets each file pick its own
    /// (frontmatter, package manifest, product default).
    pub from: Option<String>,
    /// `--check`: report-only mode spelled explicitly.
    pub check: bool,
    /// `--stdout`: print one converted document instead of reporting or
    /// writing.
    pub stdout: bool,
    /// `--write`: rewrite files whose bytes would change.
    pub write: bool,
    /// `--stdin`: read one document from stdin and print the conversion.
    pub stdin: bool,
    /// `--normalize-kernel-heads`: re-emit every kernel with the keyword
    /// declaration head instead of its authored `@ kernel fn` form.
    pub normalize_kernel_heads: bool,
}

/// Run `faber convert` over the selected files.
///
/// Mode precedence: `--stdin` converts one stdin document and prints it,
/// `--stdout` prints one file's conversion, `--write` rewrites changed files
/// in place, and everything else is report-only (the default, spelled
/// `--check`) listing files that would change.
///
/// Exit statuses: `USAGE` for an unknown locale or `--stdout` with several
/// files, `NO_INPUT` for an unreadable input or no `.fab` files found, the
/// first classed refusal status when any file refused conversion (nothing
/// is written for a refused file), plain `FAILURE` when report mode found
/// drift, and `CANT_CREATE` when a rewrite failed. Report lines and
/// summaries go to stdout; errors go to stderr.
pub fn cmd_convert(command: &ConvertCommand) {
    validate_target_locale(&command.to);

    if command.stdin {
        let mut source = String::new();
        if let Err(err) = std::io::stdin().read_to_string(&mut source) {
            eprintln!("error: failed to read <stdin>: {err}");
            exit_status::exit_no_input();
        }
        let path = Path::new("<stdin>");
        match convert_single_doc(
            path,
            &command.to,
            command.from.as_deref(),
            &source,
            command.diagnostic_mode,
            command.normalize_kernel_heads,
        ) {
            Ok(converted) => {
                print!("{converted}");
                return;
            }
            Err(status) => std::process::exit(status),
        }
    }

    let files = match super::format::resolve_convert_paths(&command.paths) {
        Ok(files) => files,
        Err((status, message)) => {
            eprintln!("error: {message}");
            std::process::exit(status);
        }
    };

    if files.is_empty() {
        eprintln!("error: no .fab files found to convert");
        exit_status::exit_no_input();
    }

    if command.stdout && files.len() > 1 {
        eprintln!(
            "error: --stdout accepts exactly one input file, found {}; use --check or --write for multiple files",
            files.len()
        );
        exit_status::exit_usage();
    }

    // Modes (mutually exclusive at the CLI parse boundary): `--stdout` prints
    // one file; `--write` rewrites changed files; everything else (the
    // default, spelled `--check`) reports drift and writes nothing.
    let report_only = command.check || !command.write;
    let mut tally = RewriteTally::new(RewriteVerb::CONVERT);

    for path in &files {
        let source = match fs::read_to_string(path) {
            Ok(source) => source,
            Err(err) => {
                eprintln!("error: failed to read '{}': {err}", path.display());
                tally.refuse(exit_status::NO_INPUT);
                continue;
            }
        };

        let converted = match convert_single_doc(
            path,
            &command.to,
            command.from.as_deref(),
            &source,
            command.diagnostic_mode,
            command.normalize_kernel_heads,
        ) {
            Ok(converted) => converted,
            Err(status) => {
                tally.refuse(status);
                continue;
            }
        };

        if command.stdout {
            print!("{converted}");
            continue;
        }

        // One predicate for report and write: the file's bytes would change.
        if converted == source {
            continue;
        }

        if report_only {
            println!("{}", tally.would_line(path));
            tally.changed += 1;
        } else if fs::write(path, &converted).is_ok() {
            // Transactional in place: the write happens only after the target
            // surface was emitted successfully (same contract as the corpus
            // tool).
            println!("{}", tally.applied_line(path));
            tally.changed += 1;
        } else {
            eprintln!("error: failed to write '{}'", path.display());
            tally.write_failed += 1;
        }
    }

    if command.stdout {
        if tally.refused > 0 {
            std::process::exit(tally.refusal_status);
        }
        return;
    }

    let total = files.len();
    if report_only {
        println!("{}", tally.report_summary(total));
        if tally.refused > 0 {
            std::process::exit(tally.refusal_status);
        }
        if tally.changed > 0 {
            // Drift is a report, not a classed failure.
            std::process::exit(exit_status::FAILURE);
        }
        return;
    }
    println!("{}", tally.write_summary(total));
    if tally.refused > 0 {
        std::process::exit(tally.refusal_status);
    }
    if tally.write_failed > 0 {
        exit_status::exit_cant_create();
    }
}

/// Fail closed (`USAGE`) unless `locale` names an embedded reader pack,
/// listing the available spellings so the mistake can be corrected in place.
/// Runs before anything is read, so a bad locale never touches a file.
fn validate_target_locale(locale: &str) {
    let available = available_locales();
    if available.iter().any(|existing| existing == locale) {
        return;
    }
    eprintln!(
        "error: unknown or unsupported reader locale '{locale}'; embedded pack locales: {}",
        available.join(" ")
    );
    exit_status::exit_usage();
}

/// Convert ONE source document to the target locale surface. `Err(status)`
/// means a diagnostic was already printed; `status` is its exit status.
fn convert_single_doc(
    path: &Path,
    to: &str,
    from: Option<&str>,
    source: &str,
    diagnostic_mode: radix::services::DiagnosticMode,
    normalize_kernel_heads: bool,
) -> Result<String, i32> {
    #[cfg(not(feature = "hir-faber"))]
    {
        // Consume the parameters so the signature stays identical across
        // feature sets; the refusal below is the whole contract of this
        // build.
        drop((
            path,
            to,
            from,
            source,
            diagnostic_mode,
            normalize_kernel_heads,
        ));
        eprintln!(
            "error: reader-locale conversion requires a faber build with feature `hir-faber`"
        );
        Err(exit_status::UNAVAILABLE)
    }
    #[cfg(feature = "hir-faber")]
    {
        super::format::convert_single_doc(
            path,
            to,
            from,
            source,
            diagnostic_mode,
            normalize_kernel_heads,
        )
    }
}

#[cfg(test)]
#[path = "convert_test.rs"]
mod tests;

#[cfg(test)]
#[path = "convert_inf_test.rs"]
mod inf_tests;
