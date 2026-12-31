//! Native executable linking for relocatable host object routes (`clif` and `isa`).
//!
//! The compiler (or an object-only external plugin such as `faber-emit-isa`) produces
//! relocatable host object bytes. This module writes the object file, optionally
//! validates its header/architecture and supplies a minimal C startup trampoline for
//! `faber-rt-v1` entry adapters, selects a matching runtime archive, and invokes the
//! system C linker driver. `cmd` and `emitter_plugin` choose paths, report returned
//! diagnostics, and decide whether to run the resulting executable.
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
    HostMirCacheContext, ManagedCache, PackageInstanceId, STORE_V2_RELATIVE_ROOT, StoreFaultPolicy,
    V2HeadRoute,
};
use std::cell::{Cell, RefCell};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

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

/// Summary of the most recent linked CLIF executable emitted by `cmd_build` on this thread.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClifBuildOutputSummary {
    pub executable_path: PathBuf,
    pub stem: String,
    pub host_triple: String,
    pub warning_count: usize,
    pub error_count: usize,
    pub has_diagnostics: bool,
    pub is_package: bool,
    /// Exact stderr text rendered for a warning-only build (with trailing newline), or `None`
    /// when warning-free or not safely replayable.
    pub rendered_warnings: Option<String>,
}

thread_local! {
    static LAST_HOST_MIR_CACHE_HITS: Cell<Option<u64>> = const { Cell::new(None) };
    static LAST_CLIF_BUILD_OUTPUT: RefCell<Option<ClifBuildOutputSummary>> =
        const { RefCell::new(None) };
}

/// Take the plain-host MIR cache hit count recorded by the most recent
/// [`compile_package_clif`] call on this thread (`None` when `HostMirCache` was not active).
#[doc(hidden)]
pub fn take_last_host_mir_cache_hits() -> Option<u64> {
    LAST_HOST_MIR_CACHE_HITS.with(|cell| cell.replace(None))
}

/// Record the linked CLIF executable summary for the most recent `cmd_build` call on this thread.
pub(super) fn set_last_clif_build_output_summary(summary: Option<ClifBuildOutputSummary>) {
    LAST_CLIF_BUILD_OUTPUT.with(|cell| {
        *cell.borrow_mut() = summary;
    });
}

/// Take the linked CLIF executable summary recorded by the most recent `cmd_build` call on this
/// thread (`None` when no CLIF link completed).
#[doc(hidden)]
pub fn take_last_clif_build_output_summary() -> Option<ClifBuildOutputSummary> {
    LAST_CLIF_BUILD_OUTPUT.with(|cell| cell.borrow_mut().take())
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
            air_lanes_as_host: false,
        }
    }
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
/// `<package_root>/target/faber/ir/v2` (head `heads/clif-mir.json`). Fails closed to `None` if
/// discovery, manifest loading, or build identity fails so uncached compilation proceeds unaffected.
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
    let store_root = spec.package_root.join(STORE_V2_RELATIVE_ROOT);
    let store = GenerationStore::for_v2_route(store_root, V2HeadRoute::clif_mir());
    let budget = super::ir_cache_control::resolve_storage_budget_from_env();
    let managed = ManagedCache::new(
        store,
        CacheControlMode::Enabled,
        budget,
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
/// caching when `config.clif_engine` is [`radix::module::ClifEngine::Object`] and the
/// dispatch-resolved `cache_mode` is `Some(CacheControlMode::Enabled)`.
pub(super) fn compile_package_clif(
    config: &radix::module::Config,
    input_path: &Path,
    argumenta: &[String],
    cache_mode: Option<CacheControlMode>,
) -> radix::module::CompileResult {
    let owned_cache = if matches!(config.clif_engine, radix::module::ClifEngine::Object)
        && cache_mode == Some(CacheControlMode::Enabled)
    {
        build_owned_host_mir_cache_context(input_path)
    } else {
        None
    };
    let cache_ctx = owned_cache
        .as_ref()
        .map(OwnedHostMirCacheContext::as_context);
    if cache_ctx.is_some() {
        let _previous = radix::program::mir::take_local_host_mir_cache_hits();
    }
    let result = radix::program::emit::compile_package_clif_with_arguments_and_host_mir_cache(
        config,
        input_path,
        &super::mir::faber_mir_seams(),
        argumenta,
        cache_ctx.as_ref(),
    );
    let recorded_hits = if cache_ctx.is_some() {
        Some(radix::program::mir::take_local_host_mir_cache_hits() as u64)
    } else {
        None
    };
    LAST_HOST_MIR_CACHE_HITS.with(|cell| cell.set(recorded_hits));
    result
}

/// Minimal C startup trampoline linking process `main` to a `faber-rt-v1`
/// object-only emitter's `__faber_program_entry_v1` entry adapter.
pub const ISA_ENTRY_TRAMPOLINE_C: &str = r#"#include <stdint.h>

extern int32_t __faber_program_entry_v1(void *arena);
extern int32_t __faber_rt_v1_main(
    int32_t argc,
    char **argv,
    int32_t (*incipit)(void *arena));

signed main(signed argc, char **argv) {
    return __faber_rt_v1_main((int32_t)argc, argv, __faber_program_entry_v1);
}
"#;

/// Minimal C startup trampoline for a `faber-rt-v1` object-only ISA artifact
/// whose program defines no `main` entry point.
pub const ISA_NO_ENTRY_TRAMPOLINE_C: &str = r#"#include <stdio.h>

signed main(void) {
    fputs("error: no entry function in MIR program\n", stderr);
    return 70;
}
"#;

/// Parameters for linking a relocatable native object against `runtime/clif`.
#[derive(Debug, Clone, Copy)]
pub struct NativeLinkRequest<'a> {
    pub object: &'a [u8],
    pub out_dir: &'a Path,
    pub stem: &'a str,
    pub target_triple: &'a str,
    /// Validate object magic, class/endianness, filetype, and CPU architecture
    /// before touching disk or spawning the linker.
    pub validate_object: bool,
    /// Optional C startup trampoline source compiled alongside `object`.
    pub entry_trampoline_c: Option<&'a str>,
    /// Optional runtime archive path override (used by tests when the binary is
    /// built without `prebuilt-clif-runtime`). Production passes `None`.
    pub runtime_archive_override: Option<&'a Path>,
    /// Optional linker executable override (`--linker` or `[target.clif] linker`).
    /// `None` uses platform defaults.
    pub linker_override: Option<&'a Path>,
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

/// Select the linker executable for `triple`. Honors a nonempty `linker_override`
/// (`--linker` or `[target.clif] linker`); on Windows MSVC prefers `link.exe`,
/// falling back to `lld-link.exe` when found on `PATH`.
fn select_linker(triple: &str, linker_override: Option<&Path>) -> OsString {
    if let Some(explicit) = linker_override
        && !explicit.as_os_str().is_empty()
    {
        return explicit.as_os_str().to_owned();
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

/// Build the platform linker argument list for `triple`, optionally prepending a C
/// startup trampoline source file before `object_path`.
fn link_args_for_triple_with_trampoline(
    triple: &str,
    trampoline_path: Option<&Path>,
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
        ];
        if let Some(trampoline) = trampoline_path {
            args.push(trampoline.as_os_str().to_owned());
        }
        args.push(object_path.as_os_str().to_owned());
        args.push(archive_path.as_os_str().to_owned());
        args.extend(WINDOWS_MSVC_LINK_LIBS.iter().map(OsString::from));
        return args;
    }
    let mut args = Vec::new();
    if let Some(trampoline) = trampoline_path {
        args.push(trampoline.as_os_str().to_owned());
    }
    args.push(object_path.as_os_str().to_owned());
    args.push(archive_path.as_os_str().to_owned());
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

/// Build the platform linker argument list for `triple`.
fn link_args_for_triple(
    triple: &str,
    object_path: &Path,
    archive_path: &Path,
    executable_path: &Path,
) -> Vec<OsString> {
    link_args_for_triple_with_trampoline(triple, None, object_path, archive_path, executable_path)
}

/// Map a host `(arch, os)` pair to an ISA-supported target triple (`aarch64-apple-darwin`
/// or `x86_64-unknown-linux-gnu`), failing closed on unsupported hosts.
///
/// # Errors
///
/// Returns `isa_unsupported_host_triple` when `(arch, os)` is not supported by the ISA backend.
pub fn isa_target_triple_for_host(arch: &str, os: &str) -> Result<String, Diagnostic> {
    match (arch, os) {
        ("aarch64", "macos") => Ok("aarch64-apple-darwin".to_owned()),
        ("x86_64", "linux") => Ok("x86_64-unknown-linux-gnu".to_owned()),
        _ => Err(issue(
            format!(
                "isa does not support host {arch}-{os}; supported: aarch64-apple-darwin and x86_64-unknown-linux-gnu"
            ),
            "isa_unsupported_host_triple",
        )),
    }
}

/// Return the explicit ISA target triple for the current host process.
///
/// # Errors
///
/// Returns `isa_unsupported_host_triple` when the current host is unsupported.
pub fn host_isa_target_triple() -> Result<String, Diagnostic> {
    isa_target_triple_for_host(std::env::consts::ARCH, std::env::consts::OS)
}

/// Map a host `(arch, os)` pair to an LLVM-supported 64-bit target triple,
/// intersecting [`super::host_target_triple`] with the five triples in
/// `emitters/llvm/src/target.fab` and failing closed otherwise.
///
/// # Errors
///
/// Returns `llvm_unsupported_host_triple` when `(arch, os)` is not supported by LLVM.
pub fn llvm_target_triple_for_host(arch: &str, os: &str) -> Result<String, Diagnostic> {
    const SUPPORTED: &[&str] = &[
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "riscv64-unknown-linux-gnu",
        "x86_64-pc-windows-msvc",
        "x86_64-unknown-linux-gnu",
    ];
    match super::host_target_triple(arch, os) {
        Some(triple) if SUPPORTED.contains(&triple.as_str()) => Ok(triple),
        _ => Err(issue(
            format!(
                "llvm does not support host {arch}-{os}; supported: {}",
                SUPPORTED.join(", ")
            ),
            "llvm_unsupported_host_triple",
        )),
    }
}

/// Return the explicit LLVM target triple for the current host process.
///
/// # Errors
///
/// Returns `llvm_unsupported_host_triple` when the current host is unsupported.
pub fn host_llvm_target_triple() -> Result<String, Diagnostic> {
    llvm_target_triple_for_host(std::env::consts::ARCH, std::env::consts::OS)
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice = bytes.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn object_arch_error(message: impl Into<String>, reason: &str) -> Diagnostic {
    issue(message, "isa_object_arch_mismatch").with_arg("reason", reason)
}

fn validate_elf64_object(
    object: &[u8],
    triple: &str,
    expected_machine: u16,
    expected_label: &str,
) -> Result<(), Diagnostic> {
    const MH_MAGIC_64: u32 = 0xfeed_facf;
    const ELF_MAGIC: &[u8; 4] = b"\x7fELF";
    const ELFCLASS64: u8 = 2;
    const ELFDATA2LSB: u8 = 1;
    const ET_REL: u16 = 1;

    if object.len() >= 4 && object.get(0..4) != Some(ELF_MAGIC.as_slice()) {
        let got = if read_u32_le(object, 0) == Some(MH_MAGIC_64) {
            "Mach-O"
        } else {
            "non-ELF"
        };
        return Err(object_arch_error(
            format!("expected ELF64 object for {triple}, got {got}"),
            "magic_mismatch",
        ));
    }
    if object.len() < 64 {
        return Err(object_arch_error(
            format!(
                "expected ELF64 object header (at least 64 bytes) for {triple}, got {} bytes",
                object.len()
            ),
            "truncated",
        ));
    }
    if object.get(4).copied() != Some(ELFCLASS64) || object.get(5).copied() != Some(ELFDATA2LSB) {
        return Err(object_arch_error(
            format!("expected little-endian ELF64 object for {triple}"),
            "class_mismatch",
        ));
    }
    let e_type = read_u16_le(object, 16).unwrap_or(0);
    if e_type != ET_REL {
        return Err(object_arch_error(
            format!("expected relocatable ELF64 object (ET_REL) for {triple}, got e_type {e_type}"),
            "filetype_mismatch",
        ));
    }
    let e_machine = read_u16_le(object, 18).unwrap_or(0);
    if e_machine != expected_machine {
        return Err(object_arch_error(
            format!(
                "expected {expected_label} ELF64 object for {triple}, got e_machine {e_machine}"
            ),
            "cpu_mismatch",
        ));
    }
    Ok(())
}

fn validate_coff_x86_64_object(object: &[u8], triple: &str) -> Result<(), Diagnostic> {
    const MH_MAGIC_64: u32 = 0xfeed_facf;
    const ELF_MAGIC: &[u8; 4] = b"\x7fELF";
    const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
    const COFF_HEADER_LEN: usize = 20;
    const SECTION_HEADER_LEN: usize = 40;

    if object.len() >= 4
        && (object.get(0..4) == Some(ELF_MAGIC.as_slice())
            || read_u32_le(object, 0) == Some(MH_MAGIC_64))
    {
        let got = if object.get(0..4) == Some(ELF_MAGIC.as_slice()) {
            "ELF"
        } else {
            "Mach-O"
        };
        return Err(object_arch_error(
            format!("expected COFF x86-64 object for {triple}, got {got}"),
            "magic_mismatch",
        ));
    }
    if object.len() < COFF_HEADER_LEN {
        return Err(object_arch_error(
            format!(
                "expected COFF object header (at least {COFF_HEADER_LEN} bytes) for {triple}, got {} bytes",
                object.len()
            ),
            "truncated",
        ));
    }
    let machine = read_u16_le(object, 0).unwrap_or(0);
    if machine != IMAGE_FILE_MACHINE_AMD64 {
        return Err(object_arch_error(
            format!(
                "expected COFF AMD64 object (0x{IMAGE_FILE_MACHINE_AMD64:04x}) for {triple}, got machine 0x{machine:04x}"
            ),
            "cpu_mismatch",
        ));
    }
    let num_sections = read_u16_le(object, 2).unwrap_or(0);
    if num_sections == 0 {
        return Err(object_arch_error(
            format!("expected COFF object with at least one section for {triple}"),
            "empty_sections",
        ));
    }
    let opt_header_size = usize::from(read_u16_le(object, 16).unwrap_or(0));
    let section_table_end = COFF_HEADER_LEN
        .checked_add(opt_header_size)
        .and_then(|offset| {
            offset.checked_add(usize::from(num_sections).checked_mul(SECTION_HEADER_LEN)?)
        });
    if section_table_end.is_none_or(|end| end > object.len()) {
        return Err(object_arch_error(
            format!(
                "COFF section table exceeds object length for {triple} ({} bytes)",
                object.len()
            ),
            "truncated",
        ));
    }
    Ok(())
}

/// Validate a relocatable object's container magic, endianness, file type, and CPU
/// architecture against `triple` before invoking the host linker.
///
/// # Errors
///
/// Returns `isa_unsupported_host_triple` for unsupported triples or
/// `isa_object_arch_mismatch` (with `reason`) when the object header does not match `triple`.
pub fn validate_object_for_triple(object: &[u8], triple: &str) -> Result<(), Diagnostic> {
    const MH_MAGIC_64: u32 = 0xfeed_facf;
    const CPU_TYPE_ARM64: u32 = 0x0100_000c;
    const MH_OBJECT: u32 = 1;
    const ELF_MAGIC: &[u8; 4] = b"\x7fELF";
    const EM_X86_64: u16 = 62;
    const EM_AARCH64: u16 = 183;
    const EM_RISCV: u16 = 243;

    match triple {
        "aarch64-apple-darwin" => {
            if object.len() >= 4 && read_u32_le(object, 0) != Some(MH_MAGIC_64) {
                let magic = read_u32_le(object, 0).unwrap_or(0);
                let got = if object.get(0..4) == Some(ELF_MAGIC.as_slice()) {
                    "ELF"
                } else {
                    "non-Mach-O"
                };
                return Err(object_arch_error(
                    format!(
                        "expected Mach-O 64-bit object (MH_MAGIC_64) for {triple}, got {got} (magic 0x{magic:08x})"
                    ),
                    "magic_mismatch",
                ));
            }
            if object.len() < 32 {
                return Err(object_arch_error(
                    format!(
                        "expected 64-bit Mach-O object header (at least 32 bytes) for {triple}, got {} bytes",
                        object.len()
                    ),
                    "truncated",
                ));
            }
            let cputype = read_u32_le(object, 4).unwrap_or(0);
            if cputype != CPU_TYPE_ARM64 {
                return Err(object_arch_error(
                    format!(
                        "expected ARM64 Mach-O object (CPU_TYPE_ARM64) for {triple}, got cputype 0x{cputype:08x}"
                    ),
                    "cpu_mismatch",
                ));
            }
            let filetype = read_u32_le(object, 12).unwrap_or(0);
            if filetype != MH_OBJECT {
                return Err(object_arch_error(
                    format!(
                        "expected relocatable Mach-O object (MH_OBJECT) for {triple}, got filetype {filetype}"
                    ),
                    "filetype_mismatch",
                ));
            }
            Ok(())
        }
        "x86_64-unknown-linux-gnu" => {
            validate_elf64_object(object, triple, EM_X86_64, "x86-64 (EM_X86_64)")
        }
        "aarch64-unknown-linux-gnu" => {
            validate_elf64_object(object, triple, EM_AARCH64, "ARM64 (EM_AARCH64)")
        }
        "riscv64-unknown-linux-gnu" => {
            validate_elf64_object(object, triple, EM_RISCV, "RISC-V (EM_RISCV)")
        }
        "x86_64-pc-windows-msvc" => validate_coff_x86_64_object(object, triple),
        _ => Err(issue(
            format!(
                "unsupported host triple {triple}; supported: aarch64-apple-darwin, aarch64-unknown-linux-gnu, riscv64-unknown-linux-gnu, x86_64-pc-windows-msvc, and x86_64-unknown-linux-gnu"
            ),
            "isa_unsupported_host_triple",
        )),
    }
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

/// Return the canonical host triple and lowercase SHA-256 hex digest of the embedded
/// `runtime/clif` archive bytes matching the current host.
///
/// # Errors
///
/// Returns `clif_runtime_archive_unavailable` when the current host is unsupported or this binary
/// does not embed a matching `runtime/clif` archive.
#[doc(hidden)]
pub fn host_triple_and_runtime_digest() -> Result<(String, String), Diagnostic> {
    let host = host_clif_target_triple()?;
    let (_triple, bytes) = embedded_runtime_for_host(PREBUILT_CLIF_RUNTIME, &host)?;
    Ok((host, handroll::sha256_hex(bytes)))
}

/// Return the host executable filename for `stem` (appending `.exe` on Windows MSVC when absent).
///
/// # Errors
///
/// Returns `clif_runtime_archive_unavailable` when the current host is unsupported.
#[doc(hidden)]
pub fn host_executable_file_name(stem: &str) -> Result<String, Diagnostic> {
    let host = host_clif_target_triple()?;
    Ok(executable_file_name(&host, stem))
}

/// Environment variables that can alter host C driver / linker selection or emitted native bytes.
const LINKER_IDENTITY_ENV_VARS: &[&str] = &[
    "SDKROOT",
    "DEVELOPER_DIR",
    "MACOSX_DEPLOYMENT_TARGET",
    "IPHONEOS_DEPLOYMENT_TARGET",
    "LIBRARY_PATH",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "LIB",
    "CL",
    "LINK",
];

fn hash_len_prefixed(hasher: &mut handroll::Sha256, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

fn resolve_linker_executable_path(linker: &OsString) -> Result<PathBuf, Diagnostic> {
    let as_path = Path::new(linker);
    if as_path.components().count() > 1 || as_path.is_absolute() {
        return fs::canonicalize(as_path).map_err(|error| {
            issue(
                format!(
                    "cannot resolve configured linker '{}': {error}",
                    as_path.display()
                ),
                "clif_link_failed",
            )
        });
    }
    let name = linker.to_string_lossy();
    let path_env = std::env::var_os("PATH");
    let Some(found) = crate::package::build_recipe::find_tool(&name, path_env.as_deref()) else {
        return Err(issue(
            format!("cannot locate linker '{name}' on PATH"),
            "clif_link_failed",
        ));
    };
    fs::canonicalize(&found).map_err(|error| {
        issue(
            format!("cannot resolve linker '{}': {error}", found.display()),
            "clif_link_failed",
        )
    })
}

fn stream_file_sha256(path: &Path) -> Result<String, Diagnostic> {
    let mut file = File::open(path).map_err(|error| {
        issue(
            format!(
                "cannot open linker '{}' for hashing: {error}",
                path.display()
            ),
            "clif_link_failed",
        )
    })?;
    let mut hasher = handroll::Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buf).map_err(|error| {
            issue(
                format!(
                    "cannot read linker '{}' for hashing: {error}",
                    path.display()
                ),
                "clif_link_failed",
            )
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Ok(hasher.finalize_hex())
}

/// Compute a deterministic SHA-256 identity binding the selected linker binary bytes, canonical
/// path, platform link flags, host arch/OS, and linker-affecting environment variables.
///
/// # Errors
///
/// Returns `clif_link_failed` when the linker cannot be located or read for hashing (fail closed).
#[doc(hidden)]
pub fn linker_identity_digest(
    triple: &str,
    linker_override: Option<&Path>,
) -> Result<String, Diagnostic> {
    let linker = select_linker(triple, linker_override);
    let resolved_path = resolve_linker_executable_path(&linker)?;
    let exe_sha256 = stream_file_sha256(&resolved_path)?;
    let canonical_args = link_args_for_triple(
        triple,
        Path::new("<OBJ>"),
        Path::new("<ARCHIVE>"),
        Path::new("<EXE>"),
    );

    let mut hasher = handroll::Sha256::new();
    hasher.update(b"faber.ir-cache.clif-linker-identity.v1\0");
    hash_len_prefixed(&mut hasher, triple.as_bytes());
    hash_len_prefixed(&mut hasher, std::env::consts::ARCH.as_bytes());
    hash_len_prefixed(&mut hasher, std::env::consts::OS.as_bytes());
    hash_len_prefixed(&mut hasher, linker.as_encoded_bytes());
    hash_len_prefixed(&mut hasher, resolved_path.as_os_str().as_encoded_bytes());
    hash_len_prefixed(&mut hasher, exe_sha256.as_bytes());
    hasher.update(&(canonical_args.len() as u64).to_be_bytes());
    for arg in &canonical_args {
        hash_len_prefixed(&mut hasher, arg.as_encoded_bytes());
    }
    for var in LINKER_IDENTITY_ENV_VARS {
        hash_len_prefixed(&mut hasher, var.as_bytes());
        match std::env::var_os(var) {
            Some(value) => {
                hasher.update(&[1]);
                hash_len_prefixed(&mut hasher, value.as_encoded_bytes());
            }
            None => hasher.update(&[0]),
        }
    }
    Ok(hasher.finalize_hex())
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

/// Write a relocatable native object under `req.out_dir` and link it into an
/// executable named `req.stem` against the matching `runtime/clif` archive.
///
/// When `req.validate_object` is true, object magic, class/endianness, file type,
/// and CPU architecture are validated against `req.target_triple` before creating
/// any files or spawning the linker. When `req.entry_trampoline_c` is set, a
/// temporary C source file is compiled alongside the object and cleaned up on return.
///
/// # Errors
///
/// Returns `isa_unsupported_host_triple` or `isa_object_arch_mismatch` on validation
/// failure; `clif_runtime_archive_unavailable` when no matching runtime archive is
/// available; and `clif_link_failed` for output creation, linker spawn, or link failure.
pub fn link_native_object(req: &NativeLinkRequest<'_>) -> Result<PathBuf, Diagnostic> {
    if req.validate_object {
        validate_object_for_triple(req.object, req.target_triple)?;
    }
    fs::create_dir_all(req.out_dir).map_err(|error| {
        issue(
            format!("failed to create '{}': {error}", req.out_dir.display()),
            "clif_link_failed",
        )
        .with_arg(
            crate::exit_status::CLASS_ARG,
            crate::exit_status::CLASS_CANT_CREATE,
        )
    })?;
    let executable = req
        .out_dir
        .join(executable_file_name(req.target_triple, req.stem));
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
    let archive = match req.runtime_archive_override {
        Some(path) if path.is_file() => path.to_path_buf(),
        Some(path) => {
            return Err(issue(
                format!("runtime archive '{}' is missing", path.display()),
                "clif_runtime_archive_unavailable",
            ));
        }
        None => {
            let (triple, bytes) =
                embedded_runtime_for_host(PREBUILT_CLIF_RUNTIME, req.target_triple)?;
            stage_runtime_archive(&super::embedded_runtime::cache_dir(), triple, bytes)?
        }
    };
    let object_path = req
        .out_dir
        .join(object_file_name(req.target_triple, req.stem));
    fs::write(&object_path, req.object).map_err(|error| {
        issue(
            format!("failed to write '{}': {error}", object_path.display()),
            "clif_link_failed",
        )
        .with_arg(
            crate::exit_status::CLASS_ARG,
            crate::exit_status::CLASS_CANT_CREATE,
        )
    })?;
    let trampoline_file = if let Some(source) = req.entry_trampoline_c {
        let mut file = tempfile::Builder::new()
            .prefix(".faber-entry-")
            .suffix(".c")
            .tempfile_in(req.out_dir)
            .map_err(|error| {
                issue(
                    format!(
                        "failed to create startup trampoline in '{}': {error}",
                        req.out_dir.display()
                    ),
                    "clif_link_failed",
                )
                .with_arg(
                    crate::exit_status::CLASS_ARG,
                    crate::exit_status::CLASS_CANT_CREATE,
                )
            })?;
        use std::io::Write as _;
        file.write_all(source.as_bytes()).map_err(|error| {
            issue(
                format!(
                    "failed to write startup trampoline '{}': {error}",
                    file.path().display()
                ),
                "clif_link_failed",
            )
            .with_arg(
                crate::exit_status::CLASS_ARG,
                crate::exit_status::CLASS_CANT_CREATE,
            )
        })?;
        Some(file)
    } else {
        None
    };
    let linker = select_linker(req.target_triple, req.linker_override);
    let linker_display = linker.to_string_lossy().into_owned();
    let mut link_args = link_args_for_triple_with_trampoline(
        req.target_triple,
        trampoline_file.as_ref().map(tempfile::NamedTempFile::path),
        &object_path,
        &archive,
        &executable,
    );
    // Static archives are searched from left to right on Unix. The standard
    // library may itself reference the runtime, so place it before the runtime.
    if req.runtime_archive_override.is_none()
        && let Some((triple, bytes)) = super::clif_std::prebuilt_clif_std()
        && triple == req.target_triple
    {
        let standard = stage_clif_archive(
            &super::embedded_runtime::cache_dir(),
            triple,
            bytes,
            "faber_std_clif",
        )?;
        let runtime_index = link_args
            .iter()
            .position(|arg| arg == archive.as_os_str())
            .ok_or_else(|| {
                issue(
                    "runtime archive is missing from linker arguments",
                    "clif_link_failed",
                )
            })?;
        link_args.insert(runtime_index, standard.into_os_string());
    }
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
#[cfg(test)]
pub fn link_executable(object: &[u8], out_dir: &Path, stem: &str) -> Result<PathBuf, Diagnostic> {
    link_executable_with_linker(object, out_dir, stem, None)
}

/// Like [`link_executable`], resolving `--linker` and `[target.clif] linker` for `command`.
pub fn link_for_build(
    object: &[u8],
    out_dir: &Path,
    stem: &str,
    command: &radix::services::BuildCommand,
) -> Result<PathBuf, Diagnostic> {
    let input_path = super::absolutize_path(Path::new(&command.input));
    let effective = super::manifest::resolve_clif_linker(command.linker.as_deref(), &input_path);
    link_executable_with_linker(object, out_dir, stem, effective.as_deref())
}

/// Like [`link_executable`], honoring an explicit linker executable override.
pub fn link_executable_with_linker(
    object: &[u8],
    out_dir: &Path,
    stem: &str,
    linker_override: Option<&Path>,
) -> Result<PathBuf, Diagnostic> {
    let host_triple = host_clif_target_triple().unwrap_or_else(|_| {
        if cfg!(windows) {
            "x86_64-pc-windows-msvc".to_owned()
        } else {
            String::new()
        }
    });
    // Preserve clif's pre-existing diagnostic order: unsupported host errors surface via
    // `ensure_runtime_archive` after the output-path-is-directory check.
    let req = NativeLinkRequest {
        object,
        out_dir,
        stem,
        target_triple: &host_triple,
        validate_object: false,
        entry_trampoline_c: None,
        runtime_archive_override: None,
        linker_override,
    };
    if host_clif_target_triple().is_err() {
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
        ensure_runtime_archive()?;
    }
    link_native_object(&req)
}

/// Validate a relocatable `.o` produced by an object-only ISA emitter plugin and
/// link it against the matching embedded `runtime/clif` archive using the
/// host-owned `faber-rt-v1` startup trampoline.
///
/// # Errors
///
/// Returns `isa_unsupported_host_triple`, `isa_object_arch_mismatch`,
/// `clif_runtime_archive_unavailable`, or `clif_link_failed`.
pub fn link_isa_executable(
    object: &[u8],
    out_dir: &Path,
    stem: &str,
    target_triple: &str,
) -> Result<PathBuf, Diagnostic> {
    link_isa_executable_with_entry(object, out_dir, stem, target_triple, true)
}

/// Validate a relocatable `.o` produced by an object-only ISA emitter plugin and
/// link it against the matching embedded `runtime/clif` archive using either
/// [`ISA_ENTRY_TRAMPOLINE_C`] when `has_main_entry` is true or
/// [`ISA_NO_ENTRY_TRAMPOLINE_C`] when the program has no `main` entry point.
///
/// # Errors
///
/// Returns `isa_unsupported_host_triple`, `isa_object_arch_mismatch`,
/// `clif_runtime_archive_unavailable`, or `clif_link_failed`.
pub fn link_isa_executable_with_entry(
    object: &[u8],
    out_dir: &Path,
    stem: &str,
    target_triple: &str,
    has_main_entry: bool,
) -> Result<PathBuf, Diagnostic> {
    link_isa_executable_with_entry_and_linker(
        object,
        out_dir,
        stem,
        target_triple,
        has_main_entry,
        None,
    )
}

/// Like [`link_isa_executable_with_entry`], honoring an explicit linker executable override.
pub fn link_isa_executable_with_entry_and_linker(
    object: &[u8],
    out_dir: &Path,
    stem: &str,
    target_triple: &str,
    has_main_entry: bool,
    linker_override: Option<&Path>,
) -> Result<PathBuf, Diagnostic> {
    let entry_trampoline_c = if has_main_entry {
        ISA_ENTRY_TRAMPOLINE_C
    } else {
        ISA_NO_ENTRY_TRAMPOLINE_C
    };
    link_native_object(&NativeLinkRequest {
        object,
        out_dir,
        stem,
        target_triple,
        validate_object: true,
        entry_trampoline_c: Some(entry_trampoline_c),
        runtime_archive_override: None,
        linker_override,
    })
}

/// Parameters for ThinLTO-linking multiple LLVM CGU bitcode (`.bc`) files against `runtime/clif`.
#[derive(Debug, Clone, Copy)]
pub struct LlvmThinLtoLinkRequest<'a> {
    pub bitcodes: &'a [PathBuf],
    pub out_dir: &'a Path,
    pub stem: &'a str,
    pub target_triple: &'a str,
    pub opt_level: &'a str,
    pub has_main_entry: bool,
    pub thinlto_cache_dir: Option<&'a Path>,
    pub clang_override: Option<&'a Path>,
    pub llvm_dir_override: Option<&'a Path>,
    pub linker_override: Option<&'a Path>,
    pub runtime_archive_override: Option<&'a Path>,
}

fn llvm_opt_flag(opt_level: &str) -> &'static str {
    match opt_level {
        "basic" => "-O1",
        "O2" => "-O2",
        "O3" => "-O3",
        _ => "-O0",
    }
}

fn thinlto_cache_args_for_triple(triple: &str, cache_dir: &Path) -> Vec<OsString> {
    let dir_str = cache_dir.to_string_lossy();
    if triple.contains("-apple-darwin") {
        vec![OsString::from(format!("-Wl,-cache_path_lto,{dir_str}"))]
    } else if is_windows_msvc(triple) {
        vec![OsString::from(format!("-Wl,/lldltocache:{dir_str}"))]
    } else {
        vec![
            OsString::from("-fuse-ld=lld"),
            OsString::from(format!("-Wl,--thinlto-cache-dir={dir_str}")),
        ]
    }
}

fn select_llvm_thinlto_driver(
    linker_override: Option<&Path>,
    clang_override: Option<&Path>,
    llvm_dir_override: Option<&Path>,
) -> OsString {
    if let Some(explicit) = linker_override
        && !explicit.as_os_str().is_empty()
    {
        return explicit.as_os_str().to_owned();
    }
    if let Some(clang) = clang_override
        && !clang.as_os_str().is_empty()
    {
        return clang.as_os_str().to_owned();
    }
    if let Some(bin_dir) = llvm_dir_override
        && !bin_dir.as_os_str().is_empty()
    {
        let exe_name = if cfg!(windows) { "clang.exe" } else { "clang" };
        return bin_dir.join(exe_name).into_os_string();
    }
    #[cfg(target_os = "macos")]
    {
        let brew_clang = Path::new("/opt/homebrew/opt/llvm/bin/clang");
        if brew_clang.is_file() {
            return brew_clang.as_os_str().to_owned();
        }
    }
    let path_env = std::env::var_os("PATH");
    for candidate in if cfg!(windows) {
        &["clang.exe", "clang"][..]
    } else {
        &["clang"][..]
    } {
        if let Some(found) = crate::package::build_recipe::find_tool(candidate, path_env.as_deref())
        {
            return found.into_os_string();
        }
    }
    OsString::from(if cfg!(windows) { "clang.exe" } else { "clang" })
}

fn has_bitcode_header(bytes: &[u8]) -> bool {
    let Some(prefix) = bytes.get(..4) else {
        return false;
    };
    prefix == [b'B', b'C', 0xC0, 0xDE] || prefix == [0xDE, 0xC0, 0x17, 0x0B]
}

/// ThinLTO-link sorted LLVM CGU bitcode (`.bc`) files against the matching embedded
/// `runtime/clif` archive using the host-owned `faber-rt-v1` startup trampoline and
/// optional managed ThinLTO linker cache directory.
///
/// # Errors
///
/// Returns `clif_runtime_archive_unavailable` when no matching runtime archive is available,
/// or `clif_link_failed` for missing/corrupt bitcode inputs, output creation, driver spawn,
/// or link failure.
pub fn link_llvm_thinlto_executable(
    req: &LlvmThinLtoLinkRequest<'_>,
) -> Result<PathBuf, Diagnostic> {
    if req.bitcodes.is_empty() {
        return Err(issue(
            "LLVM ThinLTO link requires at least one bitcode (.bc) input",
            "clif_link_failed",
        ));
    }
    let mut sorted_bitcodes: Vec<&Path> = req.bitcodes.iter().map(PathBuf::as_path).collect();
    sorted_bitcodes.sort();
    for bc in &sorted_bitcodes {
        let mut header = [0u8; 4];
        let mut file = File::open(bc).map_err(|error| {
            issue(
                format!("cannot open bitcode input '{}': {error}", bc.display()),
                "clif_link_failed",
            )
        })?;
        let read = file.read(&mut header).map_err(|error| {
            issue(
                format!("cannot read bitcode input '{}': {error}", bc.display()),
                "clif_link_failed",
            )
        })?;
        if read < 4 || !has_bitcode_header(&header) {
            return Err(issue(
                format!(
                    "bitcode input '{}' is missing LLVM bitcode magic",
                    bc.display()
                ),
                "clif_link_failed",
            ));
        }
    }

    fs::create_dir_all(req.out_dir).map_err(|error| {
        issue(
            format!("failed to create '{}': {error}", req.out_dir.display()),
            "clif_link_failed",
        )
        .with_arg(
            crate::exit_status::CLASS_ARG,
            crate::exit_status::CLASS_CANT_CREATE,
        )
    })?;
    let executable = req
        .out_dir
        .join(executable_file_name(req.target_triple, req.stem));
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

    let archive = match req.runtime_archive_override {
        Some(path) if path.is_file() => path.to_path_buf(),
        Some(path) => {
            return Err(issue(
                format!("runtime archive '{}' is missing", path.display()),
                "clif_runtime_archive_unavailable",
            ));
        }
        None => {
            let (triple, bytes) =
                embedded_runtime_for_host(PREBUILT_CLIF_RUNTIME, req.target_triple)?;
            stage_runtime_archive(&super::embedded_runtime::cache_dir(), triple, bytes)?
        }
    };

    let trampoline_src = if req.has_main_entry {
        ISA_ENTRY_TRAMPOLINE_C
    } else {
        ISA_NO_ENTRY_TRAMPOLINE_C
    };
    let mut trampoline_file = tempfile::Builder::new()
        .prefix(".faber-entry-")
        .suffix(".c")
        .tempfile_in(req.out_dir)
        .map_err(|error| {
            issue(
                format!(
                    "failed to create startup trampoline in '{}': {error}",
                    req.out_dir.display()
                ),
                "clif_link_failed",
            )
            .with_arg(
                crate::exit_status::CLASS_ARG,
                crate::exit_status::CLASS_CANT_CREATE,
            )
        })?;
    use std::io::Write as _;
    trampoline_file
        .write_all(trampoline_src.as_bytes())
        .map_err(|error| {
            issue(
                format!(
                    "failed to write startup trampoline '{}': {error}",
                    trampoline_file.path().display()
                ),
                "clif_link_failed",
            )
            .with_arg(
                crate::exit_status::CLASS_ARG,
                crate::exit_status::CLASS_CANT_CREATE,
            )
        })?;

    let mut link_args = vec![
        OsString::from(format!("--target={}", req.target_triple)),
        OsString::from(llvm_opt_flag(req.opt_level)),
        OsString::from("-flto=thin"),
    ];
    if let Some(cache_dir) = req.thinlto_cache_dir {
        fs::create_dir_all(cache_dir).map_err(|error| {
            issue(
                format!(
                    "failed to create ThinLTO linker cache '{}': {error}",
                    cache_dir.display()
                ),
                "clif_link_failed",
            )
        })?;
        link_args.extend(thinlto_cache_args_for_triple(req.target_triple, cache_dir));
    }
    link_args.push(trampoline_file.path().as_os_str().to_owned());
    for bc in &sorted_bitcodes {
        link_args.push(bc.as_os_str().to_owned());
    }
    if req.runtime_archive_override.is_none()
        && let Some((triple, bytes)) = super::clif_std::prebuilt_clif_std()
        && triple == req.target_triple
    {
        let standard = stage_clif_archive(
            &super::embedded_runtime::cache_dir(),
            triple,
            bytes,
            "faber_std_clif",
        )?;
        link_args.push(standard.into_os_string());
    }
    link_args.push(archive.into_os_string());
    if req.target_triple.contains("-apple-darwin") {
        link_args.extend(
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
    } else if is_windows_msvc(req.target_triple) {
        link_args.extend(WINDOWS_MSVC_LINK_LIBS.iter().map(OsString::from));
    } else {
        link_args.extend(
            ["-Wl,--gc-sections", "-lm", "-ldl", "-lpthread"]
                .into_iter()
                .map(OsString::from),
        );
    }
    link_args.push(OsString::from("-o"));
    link_args.push(executable.as_os_str().to_owned());

    let driver = select_llvm_thinlto_driver(
        req.linker_override,
        req.clang_override,
        req.llvm_dir_override,
    );
    let driver_display = driver.to_string_lossy().into_owned();
    let output = Command::new(&driver)
        .args(&link_args)
        .output()
        .map_err(|error| {
            issue(
                format!("cannot run ThinLTO driver '{driver_display}': {error}"),
                "clif_link_failed",
            )
        })?;
    if !output.status.success() {
        return Err(issue(
            format!(
                "ThinLTO linking with '{driver_display}' failed: {}",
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
    stage_clif_archive(cache, triple, bytes, "faber_rt_clif")
}

fn stage_clif_archive(
    cache: &Path,
    triple: &str,
    bytes: &[u8],
    name: &str,
) -> Result<PathBuf, Diagnostic> {
    static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);
    let digest = handroll::sha256_hex(bytes);
    let dir = cache.join("clif");
    let archive = dir.join(if name == "faber_rt_clif" {
        archive_file_name(triple, &digest)
    } else if is_windows_msvc(triple) {
        format!("{name}-{triple}-{digest}.lib")
    } else {
        format!("lib{name}-{triple}-{digest}.a")
    });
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
        ".lib{name}.{}.{}.tmp",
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
