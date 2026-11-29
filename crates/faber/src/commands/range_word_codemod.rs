//! `faber range-word-codemod` — rewrite `range 0 ‥ n` / `range 0 … n` loop heads to the reader
//! locale's `exclusive`/`inclusive` form. The radix service parses first and splices only the head
//! span of each qualifying source. File discovery, reader-session selection, report/write policy,
//! and status accounting follow `fac-batch-codemod`; report-only is the default and the report row
//! names the number of rewritten heads.

use super::format::{RewriteTally, RewriteVerb};
use std::fs;
use std::path::{Path, PathBuf};

/// Inputs and mutually exclusive rewrite modes for the range-word codemod.
#[derive(Debug, Clone)]
pub struct RangeWordCodemodCommand {
    /// Files/directories to search recursively for lowercase `.fab`; empty uses the current
    /// directory.
    pub paths: Vec<PathBuf>,
    /// Paths dropped after discovery; a path drops every file equal to or beneath it.
    pub exclude: Vec<PathBuf>,
    /// Explicit report-only mode; changed files cause exit 1 after the summary.
    pub check: bool,
    /// Print one rewritten document without a summary; requires exactly one resolved file.
    pub stdout: bool,
    /// Overwrite changed files; false defaults to report-only.
    pub write: bool,
}

/// Resolve a file's reader locale and delegate its complete source to the span-based service.
pub fn codemod_range_word(
    path: &Path,
    source: &str,
) -> Result<radix::services::RangeWordCodemod, String> {
    let session = super::format::format_session(path, None, source)
        .map_err(|diagnostic| diagnostic.message.clone())?;
    let pack = session
        .config
        .locale_pack
        .as_ref()
        .ok_or_else(|| "reader locale did not resolve".to_owned())?;
    radix::services::rewrite_zero_start_range_heads(pack, source)
}

/// Report row for one file, naming how many loop heads the codemod would rewrite.
fn would_line(path: &Path, heads: usize) -> String {
    format!("would codemod {} ({heads} heads)", path.display())
}

/// Run the codemod over files and directories, reporting drift by default and writing only with
/// `--write`. Diagnostics go to stderr; report rows and summaries go to stdout.
pub fn cmd_range_word_codemod(command: &RangeWordCodemodCommand) {
    let mut files = match super::format::resolve_convert_paths(&command.paths) {
        Ok(files) => files,
        Err((status, message)) => {
            eprintln!("error: {message}");
            std::process::exit(status);
        }
    };
    // Exclusion is a filter over the resolved file list, so a directory argument can list
    // corpus-wide inputs while a few paths stay out of this run.
    files.retain(|file| {
        !command
            .exclude
            .iter()
            .any(|excluded| file == excluded || file.starts_with(excluded))
    });
    if files.is_empty() {
        eprintln!("error: no .fab files found for range-word codemod");
        faber_cli::exit_status::exit_no_input();
    }
    if command.stdout && files.len() > 1 {
        eprintln!(
            "error: --stdout accepts exactly one input file, found {}; use --check or --write for multiple files",
            files.len()
        );
        faber_cli::exit_status::exit_usage();
    }

    let report_only = command.check || !command.write;
    let mut tally = RewriteTally::new(RewriteVerb::CODEMOD);
    for path in &files {
        let source = match fs::read_to_string(path) {
            Ok(source) => source,
            Err(err) => {
                eprintln!("error: failed to read '{}': {err}", path.display());
                tally.refuse(faber_cli::exit_status::NO_INPUT);
                continue;
            }
        };
        let result = match codemod_range_word(path, &source) {
            Ok(result) => result,
            Err(message) => {
                eprintln!("error: {}: {message}", path.display());
                tally.refuse(faber_cli::exit_status::DATA_ERROR);
                continue;
            }
        };
        if command.stdout {
            print!("{}", result.source);
            continue;
        }
        if result.source == source {
            continue;
        }
        if report_only {
            println!("{}", would_line(path, result.rewritten));
            tally.changed += 1;
        } else if fs::write(path, &result.source).is_ok() {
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
            std::process::exit(faber_cli::exit_status::FAILURE);
        }
        return;
    }
    if tally.changed == 0 && tally.refused == 0 && tally.write_failed == 0 {
        println!("{}", tally.report_summary(total));
    } else {
        println!("{}", tally.write_summary(total));
    }
    if tally.refused > 0 {
        std::process::exit(tally.refusal_status());
    }
    if tally.write_failed > 0 {
        faber_cli::exit_status::exit_cant_create();
    }
}

#[cfg(all(test, feature = "hir-faber"))]
#[path = "range_word_codemod_test.rs"]
mod tests;
