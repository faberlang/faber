//! Shared per-package lock for generated artifacts and Rust publication.

use radix::module::diagnostics::Diagnostic;
use radix::program::discovery::BuildLayout;
use std::fs::{self, File, OpenOptions};

const GENERATED_CRATE_LOCK_FILE: &str = ".faber-build.lock";

/// Acquire the exclusive per-package advisory lock that serializes the
/// generated-crate emit + Cargo sequence and package clif linking.
///
/// The command layer holds the returned guard across emission AND the Cargo
/// invocation, so concurrent `faber build`/`faber run` processes for the same
/// package cannot interleave files from different runtime plans. The lock
/// lives in `target/` (a sibling of the published `target/faber/` crate), so
/// publication never replaces the lock file. Acquisition blocks without a
/// timeout; Rust callers must retain the guard through Cargo, and clif callers
/// through object writing and linking.
///
/// # Errors
///
/// Returns a write diagnostic if the target directory or lock file cannot be
/// created/opened, or if the operating system refuses the advisory lock.
pub(crate) fn lock_generated_crate_build(
    layout: &BuildLayout,
) -> Result<GeneratedCrateLock, Box<Diagnostic>> {
    let target_dir = layout.cargo_target_dir.clone();
    fs::create_dir_all(&target_dir).map_err(|err| {
        Box::new(crate::exit_status::write_diagnostic_error(
            &target_dir,
            &err,
        ))
    })?;
    let lock_path = target_dir.join(GENERATED_CRATE_LOCK_FILE);
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|err| Box::new(crate::exit_status::write_diagnostic_error(&lock_path, &err)))?;
    file.lock()
        .map_err(|err| Box::new(crate::exit_status::write_diagnostic_error(&lock_path, &err)))?;
    Ok(GeneratedCrateLock { _file: file })
}

/// RAII guard for the per-package generated-crate lock. Dropping the guard
/// closes the file, which releases the OS-level advisory lock.
pub(crate) struct GeneratedCrateLock {
    /// Keep the locked descriptor alive even while the crate directory is renamed.
    _file: File,
}

#[cfg(test)]
#[path = "build_lock_test.rs"]
mod tests;
