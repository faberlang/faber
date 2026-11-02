//! Exclusive temporary-directory creation for staged package and tooling output.
//!
//! Callers provide an existing parent and a path-safe label; this module creates a fresh
//! child or returns a diagnostic. Time and process identity reduce collisions, while
//! `create_dir` supplies exclusivity even when the wall clock repeats. Returned paths have
//! no automatic cleanup guard: callers own removal, publication, and any permission policy.
//! Staging and rename/rollback decisions live in the calling build or tooling module. The parent
//! is trusted: exclusive creation protects against reusing the final candidate name, not against
//! symlink redirection of ancestors or concurrent changes to the parent. Cargo snapshot assembly
//! and Rust lint postprocessing use this allocator, but own their contents and cleanup. Nothing
//! is printed and no subprocess is started here.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use radix::module::diagnostics::Diagnostic;

/// Read wall-clock nanoseconds since the Unix epoch as a naming nonce, not a monotonic clock.
///
/// Values may repeat or decrease; callers must use exclusive creation rather than assume
/// uniqueness. The value has nanosecond units, not a guarantee of nanosecond clock resolution;
/// it is not secret or suitable as a security token.
///
/// # Errors
/// Returns a package diagnostic if the system clock precedes the epoch.
pub(super) fn process_nanos() -> Result<u128, Box<Diagnostic>> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| {
            Box::new(crate::package_diagnostic_error(
                "system clock precedes epoch",
            ))
        })
        .map(|duration| duration.as_nanos())
}

/// Exclusively create a temporary child of `parent` for staging beside the final output.
///
/// `parent` must already exist and `label` must be a single path-safe name fragment; neither
/// is created or sanitized here. Success transfers cleanup responsibility to the caller.
/// Permissions follow `fs::create_dir` and the host's defaults, not a private-mode guarantee.
/// The returned path retains `parent`'s spelling, so it is relative if `parent` is relative.
/// Neither a failed candidate nor an existing directory at that name is removed by this helper.
/// The label identifies a purpose, not a destination path: the name is always formed as
/// `.<label>.tmp-<pid>-<nanoseconds>-<attempt>`. A separator in the label would violate the
/// single-child contract rather than create an intended nested staging layout.
///
/// # Errors
/// Retries only `AlreadyExists`, up to 128 names. Returns a diagnostic for clock failure,
/// another filesystem error, or exhausted collisions; leaves any pre-existing path untouched.
pub(crate) fn unique_temp_sibling(parent: &Path, label: &str) -> Result<PathBuf, Box<Diagnostic>> {
    // The counter makes progress when clock reads repeat; exclusive creation arbitrates
    // with other callers, so neither the counter nor the timestamp alone proves uniqueness.
    for attempt in 0..128_u32 {
        let nonce = process_nanos()?;
        let path = parent.join(format!(
            ".{label}.tmp-{}-{nonce}-{attempt}",
            std::process::id()
        ));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            // Never reuse a pre-existing directory: it may belong to another build.
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => {
                return Err(Box::new(crate::exit_status::write_diagnostic_error(
                    &path, &error,
                )));
            }
        }
    }
    Err(Box::new(crate::package_diagnostic_error(
        "could not create a unique temporary directory",
    )))
}
