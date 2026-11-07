//! Product workflow for explicit reader-locale conversion with `faber convert`.
//!
//! Owns target-pack validation, input discovery, output modes, and exit-status aggregation.
//! `format.rs` owns reader-session construction, single-document conversion, frontmatter
//! reconstruction, and the shared rewrite tally; the module driver's `reemit_faber` owns
//! HIR/presentation preservation and Faber source emission. This command does not translate tokens
//! itself or build an executable.
//!
//! Inputs are complete UTF-8 documents and a required embedded target locale. The CLI supplies
//! mutually exclusive modes. Successful conversion returns a complete document whose frontmatter
//! locale matches the emitted body; comparison includes frontmatter and trailing newlines.
//! Report/check mode writes no source files; stdin/stdout modes print only one converted document.
//! Write mode changes only successfully converted, byte-different files, using direct writes rather
//! than atomic replacement or a batch transaction. Later files continue after a per-file refusal.
//!
//! Unknown target locales exit with `USAGE` before reading input. Missing `hir-faber` support and
//! conversion failures print diagnostics to stderr and return classified refusal statuses through
//! the shared tally. Refusals take precedence over report drift or write failures at process exit;
//! report lines and summaries go to stdout. Locale/package/import loading is delegated to
//! `format.rs` and product package policy; this module launches no child processes.

use super::format::{RewriteTally, RewriteVerb};
use faber_cli::exit_status;
use faber_cli::package::available_locales;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Handler inputs for explicit reader-locale conversion, copied from CLI `ConvertArgs`.
///
/// Callers should retain the CLI's mutually exclusive `check`, `stdout`, `write`, and `stdin`
/// modes; `stdin` also excludes paths. With all modes false, conversion only reports drift.
/// Source and target locales are independent of diagnostic rendering. No HIR or side tables are
/// supplied by the caller: the shared document helper constructs the compiler session.
#[derive(Debug, Clone)]
pub struct ConvertCommand {
    /// How diagnostics render (compact vs message and help), from
    /// `--no-diagnostics`.
    pub diagnostic_mode: radix::services::DiagnosticMode,
    /// Files or directories to convert; empty uses the current directory except in stdin mode.
    /// Discovery recursively collects lowercase `.fab` paths, skips nested `target`, `.git`, and
    /// `node_modules` directories, and sorts/deduplicates path spellings, not filesystem identity.
    /// Invalid explicit roots fail discovery; unreadable recursive entries are skipped.
    pub paths: Vec<PathBuf>,
    /// Target reader locale for every selected document; must exactly match an embedded pack ID.
    pub to: String,
    /// Source reader override for every input, including stdin. `None` selects frontmatter, then
    /// package locale for an existing file, then default `en`; stdin has no package context.
    pub from: Option<String>,
    /// Explicit report-only mode: print drift and exit 1 if any document would change.
    pub check: bool,
    /// Print exactly one resolved file's conversion, without reporting drift or writing a file.
    pub stdout: bool,
    /// Rewrite changed, successfully converted files directly; failures do not roll back earlier
    /// writes. False leaves the default mode report-only.
    pub write: bool,
    /// Read one UTF-8 document from stdin and print its conversion, bypassing path discovery.
    pub stdin: bool,
    /// Re-emit kernels with keyword declaration heads instead of authored `@ kernel fn` heads.
    /// False retains the authored head form through the presentation sidecar.
    pub normalize_kernel_heads: bool,
}

/// Run conversion over resolved files, or read and print one stdin document.
///
/// Assumes the CLI mode exclusions described on `ConvertCommand`. Stdin takes precedence over
/// file discovery; stdout requires exactly one discovered file. Otherwise `check || !write`
/// selects reporting, and only write mode mutates source files. Byte-identical files are untouched.
/// Reads source and delegated package/import/locale context; prints errors to stderr and report
/// lines/summaries to stdout. Stdin/stdout success prints just the converted document and returns.
///
/// # Errors
///
/// Failures are process exits, not returned values. An unknown target locale, an explicit non-Faber
/// file, or multiple stdout inputs exits with `USAGE`; unreadable inputs or no discovered files
/// use `NO_INPUT`. Conversion may refuse with `UNAVAILABLE`, `DATA_ERROR`, or a status classified
/// from a session/pack diagnostic. Per-file refusals accumulate while later files continue, and
/// the first refusal status wins over drift and write failures, including an unclassified
/// `FAILURE` status. Without refusals, report drift exits with `FAILURE`, and a failed direct write
/// exits with `CANT_CREATE`. A refused document is never passed to the write step; a failed write
/// need not leave its file unchanged.
pub fn cmd_convert(command: &ConvertCommand) {
    validate_target_locale(&command.to);

    if command.stdin {
        let mut source = String::new();
        if let Err(err) = std::io::stdin().read_to_string(&mut source) {
            eprintln!("error: failed to read <stdin>: {err}");
            exit_status::exit_no_input();
        }
        super::configure_embedded_library_fallback_if_needed(true);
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
        // Re-select per-file manifest policy only after the file has passed discovery and read
        // admission; otherwise the embedded table would be extracted for an unreadable input.
        faber_cli::library::reconfigure_library_home_for_input(path, true);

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
            // Emission must succeed before any source bytes are replaced. This is not atomic:
            // fs::write can truncate before failing, and earlier files are not rolled back.
            println!("{}", tally.applied_line(path));
            tally.changed += 1;
        } else {
            eprintln!("error: failed to write '{}'", path.display());
            tally.write_failed += 1;
        }
    }

    if command.stdout {
        if tally.refused > 0 {
            std::process::exit(tally.refusal_status());
        }
        return;
    }

    let total = files.len();
    if report_only {
        println!("{}", tally.report_summary(total));
        if tally.refused > 0 {
            std::process::exit(tally.refusal_status());
        }
        if tally.changed > 0 {
            // Drift is a report, not a classed failure.
            std::process::exit(exit_status::FAILURE);
        }
        return;
    }
    println!("{}", tally.write_summary(total));
    if tally.refused > 0 {
        std::process::exit(tally.refusal_status());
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

/// Convert one complete document without writing it, or refuse without the `hir-faber` feature.
///
/// `path` is the diagnostic name and supplies filesystem context when it names an existing file;
/// stdin uses `<stdin>`. `source` is authoritative text. `to` has already passed embedded-pack
/// validation; `from == None` delegates source-locale selection to `format::format_session`.
/// Success includes reconstructed locale frontmatter, not merely the emitted body. The shared
/// helper retains imported parameter access markers during analysis so mutable call arguments are
/// checked against the imported declaration, as in formatting and check.
///
/// # Errors
///
/// `Err(status)` means a diagnostic has already been printed to stderr. A feature-disabled build
/// returns `UNAVAILABLE`; otherwise session/pack failures carry classified statuses and missing
/// emission output or frontmatter reconstruction failures return `DATA_ERROR`. No partial
/// replacement document is returned.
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
