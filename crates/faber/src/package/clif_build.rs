//! Native executable linking for the Cranelift object-output route.
//!
//! The compiler lowers analyzed HIR through validated MIR and emits a relocatable
//! host object. This module accepts those bytes, writes an object file, selects a
//! matching runtime archive, and invokes the system C linker driver. It does not
//! lower MIR or validate object contents. `cmd` chooses paths, reports returned
//! diagnostics, and decides whether to run the resulting executable.
//!
//! Only a matching embedded archive is staged before linking; this route never
//! consults a checkout or launches Cargo. Archives are copied into a triple-and-
//! content-addressed cache before linking, avoiding races with concurrent staging.
//! Dead stripping keeps unused runtime dependencies out of small executables.
//!
//! Host triples are limited by `host_target_triple`; no cross-compilation route
//! is provided. Filesystem and linker failures return named diagnostics without
//! fallback or process exit. Object files, executables, and cached archives are
//! not removed here, including on link failure. `clif_jit` is the separate
//! in-process route: it uses the runtime linked into Faber rather than these
//! archive files or a child linker.

use radix::module::diagnostics::Diagnostic;
use radix::program::ir_cache::{
    CacheControlMode, GenerationStore, HOST_MIR_PROFILE_PLAIN_HOST, HostMirCache,
    HostMirCacheContext, ManagedCache, PackageInstanceId, STORE_RELATIVE_ROOT, StorageBudget,
    StoreFaultPolicy,
};
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

/// Environment variable opting `faber build --target clif` into the local plain-host MIR cache.
const IR_CACHE_ENV_VAR: &str = "FABER_IR_CACHE";

/// Default package version when a manifestless package directory is compiled.
const DEFAULT_PACKAGE_VERSION: &str = "0.1.0";

/// Default source edition when a manifestless package directory is compiled.
const DEFAULT_PACKAGE_EDITION: &str = "balbus";

/// Owned backing state for a [`HostMirCacheContext`] scoped to one CLIF object build.
struct OwnedHostMirCacheContext {
    cache: HostMirCache,
    package: PackageInstanceId,
    package_root: PathBuf,
    producer_version: String,
    producer_build_identity: String,
    edition: String,
}

impl OwnedHostMirCacheContext {
    fn as_context(&self) -> HostMirCacheContext<'_> {
        HostMirCacheContext {
            cache: &self.cache,
            package: self.package.clone(),
            package_root: self.package_root.clone(),
            producer_version: self.producer_version.clone(),
            producer_build_identity: self.producer_build_identity.clone(),
            edition: self.edition.clone(),
            profile_id: HOST_MIR_PROFILE_PLAIN_HOST.to_owned(),
            omit_mir_edge_guard: false,
            air_lanes_as_host: false,
        }
    }
}

/// Resolve whether the plain-host local MIR cache should be active for a CLIF object build.
///
/// Mirrors `commands::ir_cache_driver` and [`CacheControlMode::from_env_value`]: opted in only
/// when `FABER_IR_CACHE` is truthy (`"1"`, `"true"`, `"yes"`, `"on"`, trimmed ASCII
/// case-insensitive) and `FABER_IR_CACHE_BYPASS` is not truthy.
fn resolve_ir_cache_mode(
    cache_env: Option<&str>,
    bypass_env: Option<&str>,
) -> Option<CacheControlMode> {
    let opted_in = matches!(
        cache_env
            .map(|raw| raw.trim().to_ascii_lowercase())
            .as_deref(),
        Some("1" | "true" | "yes" | "on")
    );
    if !opted_in {
        return None;
    }
    match CacheControlMode::from_env_value(bypass_env) {
        CacheControlMode::Enabled => Some(CacheControlMode::Enabled),
        CacheControlMode::Bypass => None,
    }
}

/// Resolve the active cache mode from the process environment.
fn active_ir_cache_mode_from_env() -> Option<CacheControlMode> {
    let cache_env = std::env::var(IR_CACHE_ENV_VAR).ok();
    let bypass_env = std::env::var(radix::program::ir_cache::IR_CACHE_BYPASS_ENV_VAR).ok();
    resolve_ir_cache_mode(cache_env.as_deref(), bypass_env.as_deref())
}

/// Derive a known producer build identity from an optional build commit string.
///
/// Fails closed to `None` when absent, empty, whitespace-only, or `"unknown"`.
fn resolve_producer_build_identity(raw: Option<&str>) -> Option<String> {
    raw.map(str::trim)
        .filter(|sha| !sha.is_empty() && !sha.eq_ignore_ascii_case("unknown"))
        .map(|sha| format!("git:{sha}"))
}

/// Resolve package identity and construct an [`OwnedHostMirCacheContext`] backed by
/// `<package_root>/target/faber/ir/v1`. Fails closed to `None` if discovery, manifest loading,
/// or build identity fails so uncached compilation proceeds unaffected.
fn build_owned_host_mir_cache_context(input_path: &Path) -> Option<OwnedHostMirCacheContext> {
    let producer_build_identity =
        resolve_producer_build_identity(option_env!("FABER_BUILD_COMMIT"))?;
    let spec = super::discover_package(input_path).ok()?;
    let (name, version, edition) = if spec.manifest_backed {
        let manifest = super::read_manifest(&spec.package_root.join("faber.toml")).ok()?;
        (
            manifest.package.name,
            manifest.package.version,
            manifest.package.edition,
        )
    } else {
        let name = spec
            .package_root
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .filter(|name| !name.is_empty())
            .unwrap_or("package")
            .to_owned();
        (
            name,
            DEFAULT_PACKAGE_VERSION.to_owned(),
            DEFAULT_PACKAGE_EDITION.to_owned(),
        )
    };
    let package = PackageInstanceId::new(&name, &version, "root").ok()?;
    let store_root = spec.package_root.join(STORE_RELATIVE_ROOT);
    let store = GenerationStore::new(store_root);
    let managed = ManagedCache::new(
        store,
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::FailOpen,
    );
    Some(OwnedHostMirCacheContext {
        cache: HostMirCache::new(managed),
        package,
        package_root: spec.package_root,
        producer_version: env!("CARGO_PKG_VERSION").to_owned(),
        producer_build_identity,
        edition,
    })
}

/// Compile a package for CLIF, opting into `<pkg>/target/faber/ir/v1` plain-host local MIR
/// caching when `config.clif_engine` is [`radix::module::ClifEngine::Object`] and
/// `FABER_IR_CACHE` is truthy without `FABER_IR_CACHE_BYPASS`.
pub(super) fn compile_package_clif(
    config: &radix::module::Config,
    input_path: &Path,
    argumenta: &[String],
) -> radix::module::CompileResult {
    let owned_cache = if matches!(config.clif_engine, radix::module::ClifEngine::Object)
        && active_ir_cache_mode_from_env() == Some(CacheControlMode::Enabled)
    {
        build_owned_host_mir_cache_context(input_path)
    } else {
        None
    };
    let cache_ctx = owned_cache
        .as_ref()
        .map(OwnedHostMirCacheContext::as_context);
    radix::program::emit::compile_package_clif_with_arguments_and_host_mir_cache(
        config,
        input_path,
        &super::mir::faber_mir_seams(),
        argumenta,
        cache_ctx.as_ref(),
    )
}

/// System C driver used on Unix hosts for linking the object and Rust runtime archive.
/// Resolved by process `PATH` at launch; there is no compiler fallback or probe.
const UNIX_LINKER: &str = "cc";

/// System libraries linked alongside the MSVC runtime archive (`faber_rt_clif.lib`).
/// Covers Rust std, `faber-leaf` (`rusqlite`, `rustls`, `rustls-native-certs`, TCP/TLS),
/// and Windows `BCryptGenRandom` / process clocks.
const WINDOWS_MSVC_LINK_LIBS: &[&str] = &[
    "msvcrt.lib",
    "vcruntime.lib",
    "ucrt.lib",
    "legacy_stdio_definitions.lib",
    "kernel32.lib",
    "advapi32.lib",
    "bcrypt.lib",
    "crypt32.lib",
    "ncrypt.lib",
    "ntdll.lib",
    "ole32.lib",
    "secur32.lib",
    "shell32.lib",
    "userenv.lib",
    "ws2_32.lib",
];

// The embedded prebuilt archive: `Some((triple, bytes))` only in a build
// with the `prebuilt-clif-runtime` feature, else `None`. Profile alone does
// not select it; `ensure_runtime_archive` also checks the host triple.
include!(concat!(env!("OUT_DIR"), "/clif_runtime_prebuilt.rs"));

/// Construct a product diagnostic with a stable runtime/linker issue fact.
fn issue(message: impl Into<String>, issue: &str) -> Diagnostic {
    crate::package_diagnostic_error(message).with_arg("issue", issue)
}

/// Whether `triple` targets Windows MSVC COFF linking (`link.exe` / `lld-link`).
fn is_windows_msvc(triple: &str) -> bool {
    triple.contains("-windows-msvc")
}

/// Choose the cached runtime archive filename for `triple` and content `digest`.
fn archive_file_name(triple: &str, digest: &str) -> String {
    if is_windows_msvc(triple) {
        format!("faber_rt_clif-{triple}-{digest}.lib")
    } else {
        format!("libfaber_rt_clif-{triple}-{digest}.a")
    }
}

/// Choose the emitted relocatable object filename for `triple` and `stem`.
fn object_file_name(triple: &str, stem: &str) -> String {
    if is_windows_msvc(triple) {
        format!("{stem}.obj")
    } else {
        format!("{stem}.o")
    }
}

/// Choose the linked executable filename for `triple` and `stem`.
fn executable_file_name(triple: &str, stem: &str) -> String {
    if is_windows_msvc(triple)
        && !stem
            .get(stem.len().saturating_sub(4)..)
            .is_some_and(|suffix| suffix.eq_ignore_ascii_case(".exe"))
    {
        format!("{stem}.exe")
    } else {
        stem.to_owned()
    }
}

/// Select the linker executable for `triple`. Honors a nonempty `FABER_CLIF_LINKER`
/// override; on Windows MSVC prefers `link.exe`, falling back to `lld-link.exe` when
/// found on `PATH`.
fn select_linker(triple: &str) -> OsString {
    if let Some(explicit) = std::env::var_os("FABER_CLIF_LINKER")
        && !explicit.is_empty()
    {
        return explicit;
    }
    if is_windows_msvc(triple) {
        let path_env = std::env::var_os("PATH");
        for candidate in ["link.exe", "lld-link.exe", "lld-link"] {
            if let Some(found) =
                crate::package::build_recipe::find_tool(candidate, path_env.as_deref())
            {
                return found.into_os_string();
            }
        }
        return OsString::from("link.exe");
    }
    OsString::from(UNIX_LINKER)
}

/// Build the platform linker argument list for `triple`.
fn link_args_for_triple(
    triple: &str,
    object_path: &Path,
    archive_path: &Path,
    executable_path: &Path,
) -> Vec<OsString> {
    if is_windows_msvc(triple) {
        let mut out_flag = OsString::from("/OUT:");
        out_flag.push(executable_path.as_os_str());
        let mut args = vec![
            OsString::from("/NOLOGO"),
            OsString::from("/OPT:REF"),
            OsString::from("/SUBSYSTEM:CONSOLE"),
            OsString::from("/STACK:16777216"),
            out_flag,
            object_path.as_os_str().to_owned(),
            archive_path.as_os_str().to_owned(),
        ];
        args.extend(WINDOWS_MSVC_LINK_LIBS.iter().map(OsString::from));
        return args;
    }
    let mut args = vec![
        object_path.as_os_str().to_owned(),
        archive_path.as_os_str().to_owned(),
    ];
    if triple.contains("-apple-darwin") {
        args.extend(
            [
                "-Wl,-dead_strip",
                "-framework",
                "Security",
                "-framework",
                "CoreFoundation",
            ]
            .into_iter()
            .map(OsString::from),
        );
    } else {
        args.extend(
            ["-Wl,--gc-sections", "-lm", "-ldl", "-lpthread"]
                .into_iter()
                .map(OsString::from),
        );
    }
    args.push(OsString::from("-o"));
    args.push(executable_path.as_os_str().to_owned());
    args
}

/// The canonical host triple for the native `clif` route, or a structured
/// diagnostic. Native host builds only: the object is emitted for the host
/// triple and there is no cross-compilation support table.
fn host_clif_target_triple() -> Result<String, Diagnostic> {
    let arch = std::env::consts::ARCH;
    let os = std::env::consts::OS;
    super::host_target_triple(arch, os).ok_or_else(|| {
        issue(
            format!(
                "clif does not support host {arch}-{os}; supported: aarch64/x86_64 macOS, Linux, and Windows MSVC (native host builds only, no cross compile)"
            ),
            "clif_runtime_archive_unavailable",
        )
    })
}

/// Select the embedded runtime archive for `host`, or report that this faber
/// does not carry one for that host.
fn embedded_runtime_for_host<'a>(
    embedded: Option<(&'a str, &'a [u8])>,
    host: &str,
) -> Result<(&'a str, &'a [u8]), Diagnostic> {
    match embedded {
        Some((triple, bytes)) if triple == host => Ok((triple, bytes)),
        _ => Err(issue(
            format!("this faber carries no clif runtime for host {host}"),
            "clif_runtime_archive_unavailable",
        )),
    }
}

/// Whether this binary carries an embedded `runtime/clif` archive matching the
/// current host triple.
pub fn has_embedded_runtime() -> bool {
    host_clif_target_triple()
        .and_then(|host| embedded_runtime_for_host(PREBUILT_CLIF_RUNTIME, &host))
        .is_ok()
}

/// Return the matching embedded `runtime/clif` archive staged in the shared cache.
///
/// There is no checkout or Cargo fallback. `clif_runtime_archive_unavailable`
/// identifies unsupported hosts and faber binaries without a matching archive.
fn ensure_runtime_archive() -> Result<PathBuf, Diagnostic> {
    let host = host_clif_target_triple()?;
    let (triple, bytes) = embedded_runtime_for_host(PREBUILT_CLIF_RUNTIME, &host)?;
    stage_runtime_archive(&super::embedded_runtime::cache_dir(), triple, bytes)
}

/// Write a host object under `out_dir` and link an executable named `stem`.
///
/// `object` must be compiler-produced relocatable bytes for this host and its
/// runtime ABI; these bytes are not inspected before linking. The caller must
/// supply a nonempty file stem without path separators and coordinate concurrent
/// use of the same output names. The directory is created as needed, existing
/// `{stem}.o` and executable outputs may be overwritten, and an existing
/// directory at the executable path is refused before the object is written.
/// Success returns the path
/// chosen for the executable; it does not execute it or test its behavior.
///
/// The runtime archive must be embedded in this faber for the current host.
/// Neither the object nor failed-link output is cleaned up by this function.
///
/// # Errors
///
/// Returns `clif_runtime_archive_unavailable` when the current host archive is
/// not embedded; `clif_link_failed` for output creation, linker spawn, or
/// unsuccessful linking. Output-creation errors additionally carry the shared
/// cannot-create exit classification.
pub fn link_executable(object: &[u8], out_dir: &Path, stem: &str) -> Result<PathBuf, Diagnostic> {
    fs::create_dir_all(out_dir).map_err(|error| {
        issue(
            format!("failed to create '{}': {error}", out_dir.display()),
            "clif_link_failed",
        )
        .with_arg(
            crate::exit_status::CLASS_ARG,
            crate::exit_status::CLASS_CANT_CREATE,
        )
    })?;
    let host_triple = host_clif_target_triple().unwrap_or_else(|_| {
        if cfg!(windows) {
            "x86_64-pc-windows-msvc".to_owned()
        } else {
            String::new()
        }
    });
    let executable = out_dir.join(executable_file_name(&host_triple, stem));
    if executable.is_dir() {
        return Err(issue(
            format!(
                "cannot write the linked executable '{}': that path is a directory; choose another destination with `--out-dir`",
                executable.display()
            ),
            "clif_link_failed",
        )
        .with_arg("reason", "output_path_is_directory")
        .with_arg(
            crate::exit_status::CLASS_ARG,
            crate::exit_status::CLASS_CANT_CREATE,
        ));
    }
    let object_path = out_dir.join(object_file_name(&host_triple, stem));
    fs::write(&object_path, object).map_err(|error| {
        issue(
            format!("failed to write '{}': {error}", object_path.display()),
            "clif_link_failed",
        )
        .with_arg(
            crate::exit_status::CLASS_ARG,
            crate::exit_status::CLASS_CANT_CREATE,
        )
    })?;
    let archive = ensure_runtime_archive()?;
    let linker = select_linker(&host_triple);
    let linker_display = linker.to_string_lossy().into_owned();
    let link_args = link_args_for_triple(&host_triple, &object_path, &archive, &executable);
    let output = Command::new(&linker)
        .args(&link_args)
        .output()
        .map_err(|error| {
            issue(
                format!("cannot run the linker '{linker_display}': {error}"),
                "clif_link_failed",
            )
        })?;
    if !output.status.success() {
        return Err(issue(
            format!(
                "linking with '{linker_display}' failed: {}",
                String::from_utf8_lossy(&output.stderr)
            ),
            "clif_link_failed",
        ));
    }
    Ok(executable)
}

/// Materialize a runtime archive under `cache`, content addressed by its
/// digest, and return its path. An existing entry is reused only after a byte
/// comparison; a damaged entry is replaced. The embedded payload is copied into
/// the cache before linking, so linkers use an immutable content-addressed path.
/// `triple` is a trusted, path-safe host tag, not inferred from the bytes. The
/// digest distinguishes payloads but does not validate object format or runtime ABI.
///
/// Staging writes use a process/sequence-specific sibling and rename whole content
/// into place. No fsync is performed, and a failed rename can leave the staging
/// file behind. Cache I/O failures use `clif_runtime_archive_unavailable`.
fn stage_runtime_archive(cache: &Path, triple: &str, bytes: &[u8]) -> Result<PathBuf, Diagnostic> {
    static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);
    let digest = handroll::sha256_hex(bytes);
    let dir = cache.join("clif");
    let archive = dir.join(archive_file_name(triple, &digest));
    if archive.is_file() && fs::read(&archive).is_ok_and(|stored| stored == bytes) {
        return Ok(archive);
    }
    fs::create_dir_all(&dir).map_err(|error| {
        issue(
            format!("failed to create '{}': {error}", dir.display()),
            "clif_runtime_archive_unavailable",
        )
    })?;
    // Unique per call: concurrent callers write disjoint staging files and
    // the rename lands whole content, so no reader ever sees a torn archive.
    let staging = dir.join(format!(
        ".libfaber_rt_clif.{}.{}.tmp",
        std::process::id(),
        STAGING_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&staging, bytes).map_err(|error| {
        issue(
            format!("failed to write '{}': {error}", staging.display()),
            "clif_runtime_archive_unavailable",
        )
    })?;
    fs::rename(&staging, &archive).map_err(|error| {
        issue(
            format!("failed to place '{}': {error}", archive.display()),
            "clif_runtime_archive_unavailable",
        )
    })?;
    Ok(archive)
}

#[cfg(test)]
#[path = "clif_build_test.rs"]
mod tests;
