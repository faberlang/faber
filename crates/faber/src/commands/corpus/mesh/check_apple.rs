//! Persistent FCH1 check-tier adapters for Apple targets (`swift` and `metal`).
//!
//! `SwiftChecker` probes `swiftc` once at startup, optionally caches `FaberRuntime.swiftmodule`,
//! and runs `swiftc -typecheck` via `faber-leaf`'s `processus:pool_*` reactor. `MetalChecker`
//! compiles MSL in-process via `MTLDevice::newLibraryWithSource` on macOS, falling back to
//! `xcrun metal -fsyntax-only` when headless and advertising empty capabilities elsewhere.

#[path = "check_apple_pool.rs"]
mod pool;

#[cfg(test)]
#[path = "check_apple_test.rs"]
mod check_apple_test;

use super::protocol::{
    MAX_WIRE_PAYLOAD_BYTES, TargetCapability, TargetJobRequest, TargetJobResponse, Tier,
};
use super::target_worker::TargetChecker;
use super::target_worker_pool::error_response;
#[cfg(target_os = "macos")]
use super::target_worker_pool::{elapsed_ms, ok_response, timeout_response};
#[cfg(target_os = "macos")]
use pool::safe_rel_path;
use pool::{format_diagnostics, probe_toolchain, run_check_cmd, run_pooled};
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(target_os = "macos")]
use std::time::{Duration, Instant};

const RUNTIME_MODULE_FILE: &str = "FaberRuntime.swiftmodule";
const RUNTIME_BUILD_TIMEOUT_MS: u64 = 60_000;

fn swift_target_triple() -> Option<&'static str> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        Some("arm64-apple-macos15.0")
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        Some("x86_64-apple-macos15.0")
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

fn capability(target: &str, toolchain_id: &str) -> TargetCapability {
    TargetCapability {
        target: target.to_owned(),
        tiers: vec![Tier::Check],
        toolchain_id: toolchain_id.to_owned(),
        max_payload_bytes: MAX_WIRE_PAYLOAD_BYTES as u64,
    }
}

fn build_swift_runtime_module(sources_dir: &Path, out_dir: &Path) -> Result<PathBuf, String> {
    let module_path = out_dir.join(RUNTIME_MODULE_FILE);
    if module_path.is_file() {
        return Ok(out_dir.to_path_buf());
    }
    let mut sources: Vec<PathBuf> = fs::read_dir(sources_dir)
        .map_err(|e| format!("read swift runtime dir {}: {e}", sources_dir.display()))?
        .filter_map(|e| e.ok().map(|v| v.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("swift"))
        .collect();
    sources.sort();
    if sources.is_empty() {
        return Err(format!("no .swift sources in {}", sources_dir.display()));
    }
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create swift cache dir {}: {e}", out_dir.display()))?;
    let stage = tempfile::tempdir_in(out_dir).map_err(|e| format!("create stage dir: {e}"))?;
    let staged_mod = stage.path().join(RUNTIME_MODULE_FILE);
    let mut argv = vec![
        "swiftc".to_owned(),
        "-swift-version".to_owned(),
        "6".to_owned(),
    ];
    if let Some(triple) = swift_target_triple() {
        argv.extend(["-target".to_owned(), triple.to_owned()]);
    }
    argv.extend([
        "-parse-as-library".to_owned(),
        "-module-name".to_owned(),
        "FaberRuntime".to_owned(),
        "-emit-module".to_owned(),
        "-emit-module-path".to_owned(),
        staged_mod.to_string_lossy().into_owned(),
    ]);
    argv.extend(sources.iter().map(|p| p.to_string_lossy().into_owned()));
    let out = run_pooled(argv, None, RUNTIME_BUILD_TIMEOUT_MS)?;
    if out.timed_out || out.exit_code != Some(0) {
        return Err(format!(
            "build {RUNTIME_MODULE_FILE} failed: {}",
            format_diagnostics(&out)
        ));
    }
    fs::rename(&staged_mod, &module_path)
        .map_err(|e| format!("install {RUNTIME_MODULE_FILE}: {e}"))?;
    Ok(out_dir.to_path_buf())
}

/// Persistent FCH1 check-tier worker invoking `swiftc -typecheck` via `faber-leaf::process_pool`.
pub(crate) struct SwiftChecker {
    toolchain_id: Option<String>,
    runtime_include_dir: Option<PathBuf>,
}

impl SwiftChecker {
    /// Probe `swiftc --version` once and optionally attach a pre-compiled `FaberRuntime` dir.
    #[must_use]
    pub(crate) fn new(runtime_include_dir: Option<PathBuf>) -> Self {
        let toolchain_id =
            probe_toolchain(&["swiftc", "--version"]).map(|ver| format!("swiftc:{ver}"));
        Self {
            toolchain_id,
            runtime_include_dir,
        }
    }

    /// Probe `swiftc`, build `FaberRuntime.swiftmodule` into `cache_dir` if absent, and attach `-I`.
    ///
    /// # Errors
    /// Returns an error if `swiftc` is present and building `FaberRuntime.swiftmodule` fails.
    pub(crate) fn with_runtime_sources(
        sources_dir: &Path,
        cache_dir: &Path,
    ) -> Result<Self, String> {
        let checker = Self::new(None);
        if checker.toolchain_id.is_none() {
            return Ok(checker);
        }
        let dir = build_swift_runtime_module(sources_dir, cache_dir)?;
        Ok(Self {
            toolchain_id: checker.toolchain_id,
            runtime_include_dir: Some(dir),
        })
    }

    #[cfg(test)]
    pub(crate) const fn unavailable() -> Self {
        Self {
            toolchain_id: None,
            runtime_include_dir: None,
        }
    }
}

impl TargetChecker for SwiftChecker {
    fn capabilities(&self) -> Vec<TargetCapability> {
        self.toolchain_id
            .as_deref()
            .map_or_else(Vec::new, |id| vec![capability("swift", id)])
    }

    fn check(&self, request: &TargetJobRequest) -> TargetJobResponse {
        if request.target != "swift" {
            return error_response(
                &request.job_id,
                "check",
                format!("unexpected target `{}` for SwiftChecker", request.target),
                0,
            );
        }
        if self.toolchain_id.is_none() {
            return error_response(&request.job_id, "probe", "swiftc unavailable", 0);
        }
        let mut argv = vec![
            "swiftc".to_owned(),
            "-swift-version".to_owned(),
            "6".to_owned(),
            "-typecheck".to_owned(),
        ];
        if let Some(triple) = swift_target_triple() {
            argv.extend(["-target".to_owned(), triple.to_owned()]);
        }
        if let Some(ref dir) = self.runtime_include_dir {
            argv.extend(["-I".to_owned(), dir.to_string_lossy().into_owned()]);
        }
        run_check_cmd(request, "swift", argv)
    }
}

#[cfg(target_os = "macos")]
#[allow(unexpected_cfgs)]
mod metal_inproc {
    use objc::runtime::{Class, Object};
    use objc::{msg_send, sel, sel_impl};
    use std::ffi::{CStr, c_char, c_void};
    use std::ptr;
    use std::sync::Arc;

    #[link(name = "Foundation", kind = "framework")]
    unsafe extern "C" {}
    #[link(name = "Metal", kind = "framework")]
    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> *mut Object;
    }

    pub(super) struct MetalDevice {
        raw: *mut Object,
    }

    // SAFETY: Apple documents `MTLDevice` as thread-safe for `newLibraryWithSource:options:error:`.
    unsafe impl Send for MetalDevice {}
    unsafe impl Sync for MetalDevice {}

    impl Drop for MetalDevice {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                // SAFETY: `self.raw` owns a +1 reference from `MTLCreateSystemDefaultDevice`.
                unsafe {
                    let (): () = msg_send![self.raw, release];
                }
            }
        }
    }

    unsafe fn obj_str(ns_str: *mut Object) -> Option<String> {
        if ns_str.is_null() {
            return None;
        }
        // SAFETY: caller guarantees `ns_str` is an `NSString` inside an autorelease pool.
        let ptr: *const c_char = unsafe { msg_send![ns_str, UTF8String] };
        (!ptr.is_null()).then(|| {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        })
    }

    pub(super) fn open() -> Option<(Arc<MetalDevice>, String)> {
        objc::rc::autoreleasepool(|| {
            // SAFETY: returns null or a +1 retained `MTLDevice`.
            let raw = unsafe { MTLCreateSystemDefaultDevice() };
            if raw.is_null() {
                return None;
            }
            let dev = Arc::new(MetalDevice { raw });
            // SAFETY: `dev.raw` is a valid `MTLDevice` inside an autorelease pool.
            let name = unsafe { obj_str(msg_send![dev.raw, name]) }
                .unwrap_or_else(|| "default".to_owned());
            Some((dev, name))
        })
    }

    pub(super) fn compile_msl(device: &MetalDevice, source: &str) -> Result<(), String> {
        const NS_UTF8_ENCODING: usize = 4;
        objc::rc::autoreleasepool(|| {
            let cls =
                Class::get("NSString").ok_or_else(|| "NSString class unavailable".to_owned())?;
            // SAFETY: live UTF-8 bytes copied into an autoreleased `NSString`.
            let ns_src: *mut Object = unsafe {
                let a: *mut Object = msg_send![cls, alloc];
                let o: *mut Object = msg_send![
                    a,
                    initWithBytes: source.as_ptr().cast::<c_void>()
                    length: source.len()
                    encoding: NS_UTF8_ENCODING
                ];
                msg_send![o, autorelease]
            };
            if ns_src.is_null() {
                return Err("failed to create NSString for MSL source".to_owned());
            }
            let (mut err, opts): (*mut Object, *mut Object) = (ptr::null_mut(), ptr::null_mut());
            // SAFETY: valid `MTLDevice`, live `NSString`, writable `NSError**`.
            let lib: *mut Object = unsafe {
                msg_send![device.raw, newLibraryWithSource: ns_src options: opts error: &mut err]
            };
            if !lib.is_null() {
                // SAFETY: `newLibraryWithSource` returns a +1 retained `MTLLibrary`.
                unsafe {
                    let (): () = msg_send![lib, release];
                }
                return Ok(());
            }
            // SAFETY: `err` is either null or a valid `NSError` populated by Metal.
            let desc = (!err.is_null())
                .then(|| unsafe { obj_str(msg_send![err, localizedDescription]) })
                .flatten();
            Err(desc.unwrap_or_else(|| "Metal shader compilation failed".to_owned()))
        })
    }
}

enum MetalBackend {
    #[cfg(target_os = "macos")]
    InProcess(std::sync::Arc<metal_inproc::MetalDevice>),
    #[cfg(target_os = "macos")]
    Xcrun,
}

/// Persistent FCH1 check-tier worker validating `.metal` MSL sources.
///
/// On macOS, prefers in-process `MTLDevice::newLibraryWithSource`, falling back to
/// `xcrun -sdk macosx metal -x metal -fsyntax-only` when headless. On non-macOS hosts,
/// advertises empty capabilities so remote macOS mesh nodes serve `metal`.
pub(crate) struct MetalChecker {
    backend: Option<MetalBackend>,
    toolchain_id: Option<String>,
}

impl MetalChecker {
    /// Probe in-process Metal GPU on macOS, falling back to `xcrun metal` if headless.
    #[must_use]
    pub(crate) fn new() -> Self {
        #[cfg(target_os = "macos")]
        {
            if let Some((dev, name)) = metal_inproc::open() {
                return Self {
                    backend: Some(MetalBackend::InProcess(dev)),
                    toolchain_id: Some(format!("metal-inproc:{name}")),
                };
            }
            Self::new_xcrun_only()
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self {
                backend: None,
                toolchain_id: None,
            }
        }
    }

    /// Force the `xcrun -sdk macosx metal -x metal -fsyntax-only` fallback path (macOS only).
    #[cfg(target_os = "macos")]
    #[must_use]
    pub(crate) fn new_xcrun_only() -> Self {
        let toolchain_id = probe_toolchain(&["xcrun", "-sdk", "macosx", "metal", "--version"])
            .map(|v| format!("metal-xcrun:{v}"));
        let backend = toolchain_id.as_ref().map(|_| MetalBackend::Xcrun);
        Self {
            backend,
            toolchain_id,
        }
    }

    #[cfg(test)]
    pub(crate) const fn unavailable() -> Self {
        Self {
            backend: None,
            toolchain_id: None,
        }
    }
}

impl TargetChecker for MetalChecker {
    fn capabilities(&self) -> Vec<TargetCapability> {
        self.toolchain_id
            .as_deref()
            .map_or_else(Vec::new, |id| vec![capability("metal", id)])
    }

    fn check(&self, request: &TargetJobRequest) -> TargetJobResponse {
        if request.target != "metal" {
            return error_response(
                &request.job_id,
                "check",
                format!("unexpected target `{}` for MetalChecker", request.target),
                0,
            );
        }
        let Some(ref backend) = self.backend else {
            return error_response(&request.job_id, "probe", "metal unavailable", 0);
        };
        #[cfg(target_os = "macos")]
        {
            check_metal_macos(backend, request)
        }
        #[cfg(not(target_os = "macos"))]
        {
            drop(backend);
            error_response(&request.job_id, "probe", "metal unavailable", 0)
        }
    }
}

#[cfg(target_os = "macos")]
fn check_metal_macos(backend: &MetalBackend, req: &TargetJobRequest) -> TargetJobResponse {
    match backend {
        MetalBackend::Xcrun => run_check_cmd(
            req,
            "metal",
            [
                "xcrun",
                "-sdk",
                "macosx",
                "metal",
                "-x",
                "metal",
                "-fsyntax-only",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
        ),
        MetalBackend::InProcess(dev) => {
            let started = Instant::now();
            let dl = (req.timeout_ms > 0)
                .then(|| started.checked_add(Duration::from_millis(req.timeout_ms)))
                .flatten();
            let mut checked = 0usize;
            for file in &req.files {
                let rel = match safe_rel_path(&file.path) {
                    Ok(p) => p,
                    Err(e) => return error_response(&req.job_id, "check", e, elapsed_ms(started)),
                };
                if rel.extension().and_then(|s| s.to_str()) != Some("metal") {
                    continue;
                }
                if dl.is_some_and(|d| Instant::now() >= d) {
                    return timeout_response(&req.job_id, req.timeout_ms, elapsed_ms(started));
                }
                let src = match std::str::from_utf8(file.content.as_bytes()) {
                    Ok(s) => s,
                    Err(e) => {
                        return error_response(
                            &req.job_id,
                            "check",
                            format!("{}: invalid UTF-8 MSL: {e}", rel.display()),
                            elapsed_ms(started),
                        );
                    }
                };
                checked += 1;
                if let Err(err) = metal_inproc::compile_msl(dev, src) {
                    return error_response(
                        &req.job_id,
                        "check",
                        format!("{}: {err}", rel.display()),
                        elapsed_ms(started),
                    );
                }
            }
            if checked == 0 {
                return error_response(
                    &req.job_id,
                    "check",
                    "no .metal files in request",
                    elapsed_ms(started),
                );
            }
            ok_response(&req.job_id, "check", elapsed_ms(started))
        }
    }
}
