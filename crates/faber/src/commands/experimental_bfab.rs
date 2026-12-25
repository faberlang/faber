//! Process-level toggle for `--experimental-bfab` and shared external-only flag checks.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use faber_cli::exit_status;

static EXPERIMENTAL_BFAB: AtomicBool = AtomicBool::new(false);
static ISA_LINKER_OVERRIDE: Mutex<Option<PathBuf>> = Mutex::new(None);

pub(super) fn enabled() -> bool {
    EXPERIMENTAL_BFAB.load(Ordering::SeqCst)
}

pub(super) fn set(enabled: bool) {
    EXPERIMENTAL_BFAB.store(enabled, Ordering::SeqCst);
}

pub(super) fn set_isa_linker(linker: Option<&Path>) {
    if let Ok(mut guard) = ISA_LINKER_OVERRIDE.lock() {
        *guard = linker
            .filter(|path| !path.as_os_str().is_empty())
            .map(Path::to_path_buf);
    }
}

pub(super) fn isa_linker(input: &str) -> Option<PathBuf> {
    let cli = ISA_LINKER_OVERRIDE.lock().ok().and_then(|g| g.clone());
    faber_cli::package::resolve_clif_linker(cli.as_deref(), Path::new(input))
}

pub(super) fn llvm_linker(input: &str) -> Option<PathBuf> {
    let cli = ISA_LINKER_OVERRIDE.lock().ok().and_then(|g| g.clone());
    faber_cli::package::resolve_llvm_linker(cli.as_deref(), Path::new(input))
}

#[cfg(test)]
pub(super) struct Guard(bool);

#[cfg(test)]
impl Drop for Guard {
    fn drop(&mut self) {
        EXPERIMENTAL_BFAB.store(self.0, Ordering::SeqCst);
    }
}

#[cfg(test)]
pub(super) fn scoped(enabled: bool) -> Guard {
    Guard(EXPERIMENTAL_BFAB.swap(enabled, Ordering::SeqCst))
}

pub(super) fn reject_external_only_flags(with_tests: bool, experimental_bfab: bool) {
    if with_tests {
        eprintln!("error: `--with-tests` is not supported for this target");
        exit_status::exit_usage();
    }
    if experimental_bfab {
        eprintln!("error: `--experimental-bfab` is not supported for this target");
        exit_status::exit_usage();
    }
}

pub(super) fn reject_builtin_emit_flags(args: &crate::cli::EmitArgs) {
    reject_external_only_flags(args.with_tests, args.experimental_bfab);
}

pub(super) fn reject_builtin_build_flags(
    args: &crate::cli::BuildArgs,
    target: Option<crate::cli::FaberCliTarget>,
) {
    reject_external_only_flags(args.with_tests, args.experimental_bfab);
    if args.linker.is_some() && target.is_some_and(|t| t != crate::cli::FaberCliTarget::MirClif) {
        eprintln!("error: `--linker` is only supported for native `clif` or `isa` builds");
        exit_status::exit_usage();
    }
}
