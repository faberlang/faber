//! Local test support for `faber-device-runtime` unit tests (no dependency on `faber`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use radix::module::codegen::Target;
use radix::module::diagnostics::{Diagnostic, DiagnosticId, DiagnosticPhase};
use radix::module::driver::Config;
use radix::module::locale::LocalePack;
use radix::module::mir::LoweredMirUnit;
use radix::program::analyze::AnalysisSeams;
use radix::program::library::{LibraryInterfaceCache, LibraryResolver};
use radix::program::mir::{DeviceManifestConfig, MirSeams};

/// Return the workspace root from `CARGO_MANIFEST_DIR`.
pub(crate) fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Load a reader locale pack from `<workspace>/locale/<id>/pack.toml` (defaulting to `en`).
fn test_locale_loader(
    _input: &Path,
    cli_locale: Option<&str>,
) -> Result<Option<LocalePack>, Box<Diagnostic>> {
    let locale = cli_locale.unwrap_or("en");
    let pack_path = workspace_root()
        .join("locale")
        .join(locale)
        .join("pack.toml");
    let pack = LocalePack::from_toml_path(&pack_path).map_err(|err| {
        Box::new(Diagnostic::new(
            radix::module::diagnostics::Severity::Error,
            format!("cannot load locale pack `{locale}`: {err}"),
        ))
    })?;
    Ok(Some(pack))
}

/// Minimal `AnalysisSeams` resolving in-tree `locale/` packs and `lib/` without `faber`.
pub(crate) fn test_analysis_seams() -> AnalysisSeams {
    AnalysisSeams {
        locale_loader: test_locale_loader,
        manifest_validator: |_spec| Ok(()),
        resolver_for_package: |config, _package_root| {
            let root = config
                .library_home
                .clone()
                .unwrap_or_else(|| workspace_root().join("native"));
            Ok(LibraryResolver::new(root))
        },
    }
}

/// Minimal `MirSeams` for lowering packages in `faber-device-runtime` tests.
pub(crate) fn test_mir_seams() -> MirSeams {
    MirSeams {
        analysis: test_analysis_seams(),
        executed_lane_target: |config, _input| {
            if matches!(
                config.target,
                Target::MirStepper
                    | Target::MirWasm
                    | Target::MirClif
                    | Target::MirMetal
                    | Target::MirScena
            ) {
                Ok(config.target)
            } else {
                Ok(Target::MirClif)
            }
        },
        library_cache_for_config: |config| {
            LibraryInterfaceCache::with_config(config).with_locale_loader(test_locale_loader)
        },
        device_config_for_input: |_input| Ok(DeviceManifestConfig::default()),
        device_section_builder: |_prepared, _lowered, _path| Ok(None),
        toolchain_version: env!("CARGO_PKG_VERSION"),
    }
}

/// Lower a package through `radix::program::mir` directly (local substitute for `faber::package::with_lowered_package_mir`).
pub(crate) fn with_lowered_package_mir<R>(
    config: &Config,
    input: &Path,
    run: impl for<'a> FnOnce(&LoweredMirUnit<'a>) -> R,
) -> Result<R, Vec<Diagnostic>> {
    radix::program::mir::with_lowered_package_mir(config, input, &test_mir_seams(), run)
}

/// Check-lower a package through `radix::program::mir` directly.
pub(crate) fn with_check_lowered_package_mir<R>(
    config: &Config,
    input: &Path,
    run: impl for<'a> FnOnce(&LoweredMirUnit<'a>) -> R,
) -> Result<R, Vec<Diagnostic>> {
    radix::program::mir::with_check_lowered_package_mir(config, input, &test_mir_seams(), run)
}

/// Whether `diag` carries a named argument with the given exact value.
pub(crate) fn diagnostic_has_arg(diag: &Diagnostic, name: &str, value: &str) -> bool {
    diag.args
        .iter()
        .any(|arg| arg.name == name && arg.value == value)
}

/// Classify a single run diagnostic into the `faber` POSIX exit status class.
pub(crate) fn status_for_run_diagnostic(diag: &Diagnostic) -> i32 {
    use crate::exit_status::{
        CANT_CREATE, CLASS_ARG, CLASS_DATA_ERROR, CLASS_UNAVAILABLE, CONFIG, DATA_ERROR, FAILURE,
        NO_INPUT, SOFTWARE, UNAVAILABLE, USAGE,
    };
    if let Some(status) = diag
        .args
        .iter()
        .find(|arg| arg.name == "exit_status")
        .and_then(|arg| arg.value.parse::<i32>().ok())
    {
        return status;
    }
    match diag
        .args
        .iter()
        .find(|arg| arg.name == CLASS_ARG)
        .map(|arg| arg.value.as_str())
    {
        Some("config") => return CONFIG,
        Some("usage") => return USAGE,
        Some(CLASS_DATA_ERROR) => return DATA_ERROR,
        Some("cant_create") => return CANT_CREATE,
        Some(CLASS_UNAVAILABLE) => return UNAVAILABLE,
        Some("software" | "internal") => return SOFTWARE,
        _ => {}
    }
    if matches!(
        diag.diagnostic_id(),
        Some(
            DiagnosticId::CodegenTargetUnavailable
                | DiagnosticId::TargetNotInThisBuild
                | DiagnosticId::TargetUnavailable
                | DiagnosticId::DeviceUnavailable
                | DiagnosticId::DeviceNoneAdmitted
        )
    ) {
        return UNAVAILABLE;
    }
    if matches!(diag.diagnostic_id(), Some(DiagnosticId::DeviceInternal)) {
        return SOFTWARE;
    }
    if matches!(
        diag.diagnostic_id(),
        Some(
            DiagnosticId::CodegenUnsupportedNotYet
                | DiagnosticId::PackageFeatureNotYet
                | DiagnosticId::DeviceUnsupported
                | DiagnosticId::DeviceUnsupportedNotYet
                | DiagnosticId::DeviceDescriptorInvalid
                | DiagnosticId::TrainingRecordGradientSlotNotYet
                | DiagnosticId::KernelTargetRequirementsNotMet
                | DiagnosticId::DeviceKernelAbiUnsupported
                | DiagnosticId::DeviceKernelDecompositionUnsupported
                | DiagnosticId::DeviceTargetLimit
                | DiagnosticId::PackageTargetUnsupported
                | DiagnosticId::ContractTargetMismatch
        )
    ) {
        return DATA_ERROR;
    }
    match diag.phase {
        DiagnosticPhase::Io => NO_INPUT,
        DiagnosticPhase::Tool | DiagnosticPhase::Mir | DiagnosticPhase::Codegen => FAILURE,
        DiagnosticPhase::Lex
        | DiagnosticPhase::Parse
        | DiagnosticPhase::Resolve
        | DiagnosticPhase::Lower
        | DiagnosticPhase::Typecheck
        | DiagnosticPhase::Analysis => DATA_ERROR,
    }
}

/// Fold error-severity run diagnostics into one POSIX exit status.
pub(crate) fn status_for_run_diagnostics(diagnostics: &[Diagnostic]) -> i32 {
    use crate::exit_status::{CONFIG, DATA_ERROR, FAILURE, USAGE};
    let statuses: Vec<i32> = diagnostics
        .iter()
        .filter(|diag| diag.is_error())
        .map(status_for_run_diagnostic)
        .collect();
    [USAGE, CONFIG, DATA_ERROR]
        .into_iter()
        .find(|class| statuses.contains(class))
        .or_else(|| statuses.iter().copied().find(|status| *status != FAILURE))
        .unwrap_or(FAILURE)
}

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Create a unique temporary directory under `std::env::temp_dir()`.
#[allow(dead_code)]
pub(crate) fn test_temp_dir(label: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "faber-device-runtime-{label}-{}-{seq}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create test temp dir");
    dir
}

struct CountingAlloc;

thread_local! {
    static COUNTING_ALLOCS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[global_allocator]
static TEST_ALLOC: CountingAlloc = CountingAlloc;

// SAFETY: forwards every allocation directly to `std::alloc::System` and only
// increments a thread-local counter when `count_allocations` is active.
unsafe impl std::alloc::GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        COUNTING_ALLOCS
            .try_with(|cell| {
                if let Some(count) = cell.get() {
                    cell.set(Some(count.saturating_add(1)));
                }
            })
            .ok();
        // SAFETY: `layout` satisfies the `GlobalAlloc` contract forwarded from the caller.
        unsafe { std::alloc::System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        // SAFETY: `ptr` and `layout` originated from `std::alloc::System`.
        unsafe { std::alloc::System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        COUNTING_ALLOCS
            .try_with(|cell| {
                if let Some(count) = cell.get() {
                    cell.set(Some(count.saturating_add(1)));
                }
            })
            .ok();
        // SAFETY: `layout` satisfies the `GlobalAlloc` contract forwarded from the caller.
        unsafe { std::alloc::System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, new_size: usize) -> *mut u8 {
        COUNTING_ALLOCS
            .try_with(|cell| {
                if let Some(count) = cell.get() {
                    cell.set(Some(count.saturating_add(1)));
                }
            })
            .ok();
        // SAFETY: `ptr`, `layout`, and `new_size` satisfy the `GlobalAlloc` contract.
        unsafe { std::alloc::System.realloc(ptr, layout, new_size) }
    }
}

/// Count heap allocations performed on the current thread while running `f`.
#[allow(dead_code)]
pub(crate) fn count_allocations<R>(f: impl FnOnce() -> R) -> (usize, R) {
    struct Reset(Option<usize>);
    impl Drop for Reset {
        fn drop(&mut self) {
            COUNTING_ALLOCS.with(|cell| cell.set(self.0));
        }
    }
    let previous = COUNTING_ALLOCS.with(|cell| cell.replace(Some(0)));
    let _guard = Reset(previous);
    let result = f();
    let count = COUNTING_ALLOCS.with(|cell| cell.get().unwrap_or(0));
    (count, result)
}
