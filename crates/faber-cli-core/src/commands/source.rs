//! Stdin/file source loading with bounded reads and process exit on input failure.

use radix::program::source_files::MAX_PACKAGE_SOURCE_BYTES;
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

/// A source that could not be loaded, classified by the CLI's input status.
#[derive(Debug)]
pub(super) struct SourceReadError {
    pub(super) status: i32,
    pub(super) message: String,
}

impl SourceReadError {
    fn unreadable(message: String) -> Self {
        Self {
            status: faber_cli::exit_status::NO_INPUT,
            message,
        }
    }

    fn bad_data(message: String) -> Self {
        Self {
            status: faber_cli::exit_status::DATA_ERROR,
            message,
        }
    }
}

/// Read source from the first file argument or stdin, enforcing the package byte bound and UTF-8.
///
/// Stdin uses `<stdin>`; a file keeps the caller's spelling so subsequent services can discover
/// its package. Additional inputs are ignored. Unreadable inputs exit 66; oversized or invalid
/// UTF-8 source exits 65.
#[must_use]
pub(super) fn read_source(args: &[String]) -> (String, String) {
    read_source_with_stdin(args, io::stdin()).unwrap_or_else(|error| {
        eprintln!("error: {}", error.message);
        std::process::exit(error.status);
    })
}

/// Read one named source file, enforcing `max_bytes` before and during reading plus UTF-8.
///
/// Unreadable files return `NO_INPUT` (66); files exceeding `max_bytes` or containing
/// invalid UTF-8 return `DATA_ERROR` (65).
pub(super) fn read_source_file_with_limit(
    path: &Path,
    max_bytes: u64,
) -> Result<String, SourceReadError> {
    let file = File::open(path).map_err(|error| {
        SourceReadError::unreadable(format!("cannot read '{}': {error}", path.display()))
    })?;
    let size = file
        .metadata()
        .map_err(|error| {
            SourceReadError::unreadable(format!("cannot inspect '{}': {error}", path.display()))
        })?
        .len();
    if size > max_bytes {
        return Err(source_limit_error(
            &path.display().to_string(),
            size,
            max_bytes,
        ));
    }
    read_utf8_with_limit(file, &path.display().to_string(), max_bytes)
}

fn read_source_with_stdin(
    args: &[String],
    stdin: impl Read,
) -> Result<(String, String), SourceReadError> {
    if args.is_empty() || args[0] == "-" {
        let source = read_utf8_with_limit(stdin, "stdin", MAX_PACKAGE_SOURCE_BYTES)?;
        Ok(("<stdin>".to_owned(), source))
    } else {
        let path = PathBuf::from(&args[0]);
        let source = read_source_file_with_limit(&path, MAX_PACKAGE_SOURCE_BYTES)?;
        Ok((args[0].clone(), source))
    }
}

fn read_utf8_with_limit(
    reader: impl Read,
    source_name: &str,
    max_bytes: u64,
) -> Result<String, SourceReadError> {
    let mut bytes = Vec::new();
    reader
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| {
            SourceReadError::unreadable(format!("failed to read {source_name}: {error}"))
        })?;
    let size = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    if size > max_bytes {
        return Err(source_limit_error(source_name, size, max_bytes));
    }
    String::from_utf8(bytes).map_err(|error| {
        SourceReadError::bad_data(format!("{source_name} is not valid UTF-8: {error}"))
    })
}

fn source_limit_error(source_name: &str, actual_bytes: u64, max_bytes: u64) -> SourceReadError {
    SourceReadError::bad_data(format!(
        "source `{source_name}` exceeds the {max_bytes}-byte limit ({actual_bytes} bytes read)"
    ))
}

#[cfg(test)]
#[path = "source_test.rs"]
mod tests;
