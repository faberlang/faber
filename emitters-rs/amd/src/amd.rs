//! Build-time AMDGPU LLVM IR to HSACO (AMD loadable code object) compilation.
//!
//! Caller-supplied AMDGPU LLVM IR text is
//! compiled by the discovered `clang` to a relocatable object (`-c`), then linked by the LLVM
//! `ld.lld` into the final shared ELF that the HIP runtime loads. The CUDA path hands PTX to
//! the driver, which finishes compilation at load time; AMD has no such JIT, so the whole
//! compilation to machine code happens here.
//!
//! Target identity: `-mcpu=<target>` is passed verbatim (for example `gfx942`). `xnack` and
//! `sramecc` are deliberately left unspecified, which LLVM records as the "any" setting, so one
//! image loads whether the device runs with those modes on or off. Code object version 5 is
//! pinned (`ROCm` 5.x and 6.x load it; the compiler default may be newer than a given runtime).
//!
//! Temporary files live in a fresh directory beneath the process temp dir; exactly the files
//! this module creates, and then the directory, are removed on success and on failure. Nothing
//! is printed. Child processes have no deadline.
//!
//! **Device libraries.** AMD lane math calls `ROCm`'s `ocml`/`ockl` device libraries
//! (`__ocml_*`, `__ockl_*`), the AMD counterpart of NVIDIA libdevice. IR that references
//! neither needs nothing. IR that does gets the library bitcode linked into the
//! compile through clang's `-mlink-builtin-bitcode`, as the CUDA path links libdevice; the
//! lookup order, the control-library settings, and the failure text are documented on
//! [`resolve_amd_device_libs`].

use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::llvm_host::LlvmHostToolchain;

/// AMDGPU code object ABI version pinned for produced images.
const AMDGPU_CODE_OBJECT_VERSION: u32 = 5;

/// Diagnostic label for a caller-supplied device-library directory.
const AMD_DEVICE_LIBS_EXPLICIT_SOURCE: &str = "the device.amd_device_libs manifest key";
/// Directory, beneath a `ROCm` root, holding the device-library bitcode.
const AMD_DEVICE_LIBS_RELATIVE_PATH: &str = "amdgcn/bitcode";
/// The conventional `ROCm` install root.
const AMD_DEFAULT_ROCM_ROOT: &str = "/opt/rocm";
/// The code object ABI the `oclc_abi_version_*` control library must agree with: ABI 500 is
/// code object v5, the version [`AMDGPU_CODE_OBJECT_VERSION`] pins.
const AMD_ABI_VERSION_LIBRARY: &str = "oclc_abi_version_500.bc";

/// Name of the LLVM linker used for the final code-object link.
const LLD_TOOL: &str = "ld.lld";

/// Clang arguments that compile AMDGPU LLVM IR on stdin to a relocatable object at `object`.
///
/// No `-mxnack`/`-msramecc` spelling is passed, leaving both features in the "any" mode.
fn amdgpu_compile_args(target: &str, object: &Path) -> Vec<OsString> {
    let mut args: Vec<OsString> = [
        "--target=amdgcn-amd-amdhsa".to_owned(),
        format!("-mcpu={target}"),
        format!("-mcode-object-version={AMDGPU_CODE_OBJECT_VERSION}"),
        "-nogpulib".to_owned(),
        "-O2".to_owned(),
        "-x".to_owned(),
        "ir".to_owned(),
        "-c".to_owned(),
        "-o".to_owned(),
    ]
    .into_iter()
    .map(OsString::from)
    .collect();
    args.push(object.as_os_str().to_owned());
    args.push(OsString::from("-"));
    args
}

/// `ld.lld` arguments that link one relocatable AMDGPU object into a shared code object.
///
/// `--no-undefined` turns an unresolved device symbol into a build error instead of an image
/// the runtime would refuse to load.
fn amdgpu_link_args(object: &Path, output: &Path) -> Vec<OsString> {
    vec![
        OsString::from("-shared"),
        OsString::from("--no-undefined"),
        object.as_os_str().to_owned(),
        OsString::from("-o"),
        output.as_os_str().to_owned(),
    ]
}

fn find_tool(tool: &str, path: Option<&OsStr>) -> Option<PathBuf> {
    std::env::split_paths(path?)
        .map(|directory| directory.join(tool))
        .find(|candidate| candidate.is_file())
}

/// Locate `ld.lld`: beside `clang` first, then on `search_path`.
///
/// # Errors
///
/// Names the tool and states that it is the LLVM `lld` linker when neither place has it.
fn discover_lld(clang: &Path, search_path: Option<&OsStr>) -> Result<PathBuf, String> {
    let beside = clang
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map(|parent| parent.join(LLD_TOOL))
        .filter(|candidate| candidate.is_file());
    beside
        .or_else(|| find_tool(LLD_TOOL, search_path))
        .ok_or_else(|| {
            format!(
                "`{LLD_TOOL}` (the LLVM `lld` linker) was not found beside {} or on PATH; \
                 AMD GPU code objects need it to link (Homebrew: `brew install lld`)",
                clang.display()
            )
        })
}

/// Run `command` to completion with `stdin_text` on stdin, mapping failure to a string.
fn run_tool(mut command: Command, stdin_text: Option<&str>, what: &str) -> Result<(), String> {
    command
        .stdin(if stdin_text.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command
        .spawn()
        .map_err(|error| format!("spawn {what}: {error}"))?;
    if let Some(text) = stdin_text {
        let write_result = child
            .stdin
            .take()
            .ok_or_else(|| format!("{what} stdin was not piped"))
            .and_then(|mut stdin| {
                stdin
                    .write_all(text.as_bytes())
                    .map_err(|error| format!("write {what} stdin: {error}"))
            });
        if let Err(error) = write_result {
            // Do not leave a child behind if it stops accepting input early.
            drop(child.kill());
            drop(child.wait());
            return Err(error);
        }
    }
    let output = child
        .wait_with_output()
        .map_err(|error| format!("wait for {what}: {error}"))?;
    if output.status.success() {
        Ok(())
    } else {
        Err(format!(
            "{what} failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        ))
    }
}

/// Compile AMDGPU LLVM IR text to a relocatable object file at `object` with `clang`.
fn compile_amdgpu_to_object(
    clang: &Path,
    ir_text: &str,
    target: &str,
    object: &Path,
    device_libs: &[PathBuf],
) -> Result<(), String> {
    let mut command = Command::new(clang);
    command.args(amdgpu_compile_args(target, object));
    command.args(device_library_args(device_libs));
    run_tool(command, Some(ir_text), "AMDGPU object compilation")
}

/// Resolve the compiler from the discovered toolchain's clang, else bare
/// `clang` on `PATH`.
fn discovered_clang() -> PathBuf {
    LlvmHostToolchain::discover()
        .map_or_else(|_| PathBuf::from("clang"), |toolchain| toolchain.clang)
}

/// Whether the IR calls into the `ROCm` device libraries, by the `@__ocml_` / `@__ockl_` text
/// prefix.
///
/// A declaration or comment containing the prefix also triggers the lookup; this is not an IR
/// parser or a reachability analysis.
fn amd_needs_device_libs(ir_text: &str) -> bool {
    ir_text.contains("@__ocml_") || ir_text.contains("@__ockl_")
}

/// The device-library bitcode files a compile for `target` links, in link order.
///
/// `ocml.bc` and `ockl.bc` carry the math and low-level routines. The `oclc_*` files are not
/// code: each defines one `__oclc_*` constant that the first two read, and so each one is a
/// compile-time setting. The settings chosen are the strict-IEEE ones the default numeric
/// tier needs (math within about 1e-6 of the host result):
///
/// - `finite_only_off`, `unsafe_math_off`: no assumption that values are finite and no
///   unsafe rewrites, so `NaN` and infinity behave as on the host.
/// - `daz_opt_off`: f32 denormals are kept, not flushed to zero.
/// - `correctly_rounded_sqrt_on`: `sqrt` is correctly rounded, not the fast approximation.
/// - `wavefrontsize64_on` for a `gfx9xx` target (CDNA, 64 lanes), `_off` otherwise (RDNA runs
///   32 lanes by default). The emitter supports only `gfx942` today; the rule is stated so a
///   second target does not silently inherit a wrong wave width.
/// - `isa_version_<n>` for the target, and `abi_version_500` for code object v5.
///
/// The faster `fast_math` or `daz` variants belong to the `relaxed` and `unsafe` kernel tiers
/// and are deliberately not selected here.
///
/// # Errors
///
/// Names `target` when it is not a `gfx` spelling.
pub(crate) fn amd_device_library_names(target: &str) -> Result<Vec<String>, String> {
    let isa = target
        .strip_prefix("gfx")
        .filter(|isa| !isa.is_empty())
        .ok_or_else(|| {
            format!("AMD device libraries need a `gfx` target such as gfx942; got `{target}`")
        })?;
    let wave64 = isa.starts_with('9');
    Ok([
        "ocml.bc".to_owned(),
        "ockl.bc".to_owned(),
        "oclc_daz_opt_off.bc".to_owned(),
        "oclc_unsafe_math_off.bc".to_owned(),
        "oclc_finite_only_off.bc".to_owned(),
        "oclc_correctly_rounded_sqrt_on.bc".to_owned(),
        if wave64 {
            "oclc_wavefrontsize64_on.bc".to_owned()
        } else {
            "oclc_wavefrontsize64_off.bc".to_owned()
        },
        format!("oclc_isa_version_{isa}.bc"),
        AMD_ABI_VERSION_LIBRARY.to_owned(),
    ]
    .into())
}

/// Clang arguments that link each bitcode file into the compile as built-in bitcode.
///
/// `-mlink-builtin-bitcode` links only the definitions the module needs and internalizes
/// them, which is how libdevice is linked on the CUDA path.
fn device_library_args(libs: &[PathBuf]) -> Vec<OsString> {
    let mut args = Vec::new();
    for lib in libs {
        args.push(OsString::from("-Xclang"));
        args.push(OsString::from("-mlink-builtin-bitcode"));
        args.push(OsString::from("-Xclang"));
        args.push(lib.as_os_str().to_owned());
    }
    args
}

/// Locate the `ROCm` device-library bitcode a compile of `ir_text` for `target` needs.
///
/// An empty list means the IR references neither `__ocml_` nor `__ockl_`, even when a
/// directory was supplied. Otherwise exactly one directory is selected, by this order:
///
/// 1. `explicit_dir`: the `[device] amd_device_libs` manifest key, a directory holding
///    `ocml.bc` and the rest.
/// 2. `rocm_path`: the `ROCM_PATH` variable, `ROCm`'s own install-location variable (as CUDA
///    reads `CUDA_HOME`), with `amdgcn/bitcode` beneath it.
/// 3. `/opt/rocm/amdgcn/bitcode`, the conventional install.
///
/// The first configured source is authoritative: if it is set but incomplete, that is an
/// error and the lookup does not fall through to a lower one. Only `amdgcn/bitcode` is
/// searched under a `ROCm` root; no other layout is assumed.
///
/// # Errors
///
/// Names the setting that selected the directory, the directory, every missing file, and the
/// other ways to supply the directory.
fn resolve_amd_device_libs(
    ir_text: &str,
    target: &str,
    explicit_dir: Option<OsString>,
    rocm_path: Option<OsString>,
) -> Result<Vec<PathBuf>, String> {
    if !amd_needs_device_libs(ir_text) {
        return Ok(Vec::new());
    }
    let names = amd_device_library_names(target)?;
    let (dir, source) = if let Some(dir) = explicit_dir {
        (PathBuf::from(dir), AMD_DEVICE_LIBS_EXPLICIT_SOURCE)
    } else if let Some(root) = rocm_path {
        (
            PathBuf::from(root).join(AMD_DEVICE_LIBS_RELATIVE_PATH),
            "ROCM_PATH",
        )
    } else {
        (
            PathBuf::from(AMD_DEFAULT_ROCM_ROOT).join(AMD_DEVICE_LIBS_RELATIVE_PATH),
            "the standard ROCm installation",
        )
    };
    let missing: Vec<&str> = names
        .iter()
        .map(String::as_str)
        .filter(|name| !dir.join(name).is_file())
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "AMD GPU math requires the ROCm device libraries; {source} resolved to directory {} \
             which is missing {}. Set device.amd_device_libs in faber.toml to the directory \
             holding ocml.bc, or ROCM_PATH to a ROCm install, or install ROCm at {AMD_DEFAULT_ROCM_ROOT}.",
            dir.display(),
            missing.join(", ")
        ));
    }
    Ok(names.iter().map(|name| dir.join(name)).collect())
}

/// Compile caller-supplied AMDGPU LLVM IR text to an HSACO code object and return its bytes.
///
/// `target` is passed verbatim as `-mcpu={target}` (for example `gfx942`); the caller supplies
/// compatible IR and a GPU architecture accepted by the discovered clang. No architecture
/// validation or device execution happens here. Two external steps run: clang compiles to a
/// relocatable object, then `ld.lld -shared` links it into the loadable ELF.
///
/// Toolchain discovery consults `LLVM_HOME`, then `llvm-config`, then `PATH`; failing that,
/// bare `clang` on `PATH` is used. `ld.lld` is looked up beside the chosen clang, then on
/// `PATH`, before any file is created. Processes have no deadline.
///
/// IR that references `__ocml_` or `__ockl_` is compiled with the `ROCm` device libraries
/// linked in: `amd_device_libs` (a directory), else `ROCM_PATH`, else `/opt/rocm`; see
/// [`resolve_amd_device_libs`]. IR with no such reference loads nothing, even when a directory
/// is supplied.
///
/// # Errors
///
/// Returns a string for missing or incomplete device libraries, a missing `ld.lld`,
/// temp-directory or file I/O failure, process spawn failure, or a nonzero exit of either tool
/// (including its stderr).
pub fn compile_amdgpu_to_code_object(
    ir_text: &str,
    target: &str,
    amd_device_libs: Option<&Path>,
) -> Result<Vec<u8>, String> {
    let device_libs = resolve_amd_device_libs(
        ir_text,
        target,
        amd_device_libs.map(|dir| dir.as_os_str().to_owned()),
        std::env::var_os("ROCM_PATH"),
    )?;
    let clang = discovered_clang();
    let lld = discover_lld(&clang, std::env::var_os("PATH").as_deref())?;
    let dir = tempfile::Builder::new()
        .prefix("faber-amdgpu-")
        .tempdir()
        .map_err(|error| format!("create AMDGPU temp directory: {error}"))?;
    let object = dir.path().join("kernel.o");
    let code_object = dir.path().join("kernel.hsaco");
    let result = (|| {
        compile_amdgpu_to_object(&clang, ir_text, target, &object, &device_libs)?;
        let mut command = Command::new(&lld);
        command.args(amdgpu_link_args(&object, &code_object));
        run_tool(command, None, "AMDGPU code object link (ld.lld)")?;
        fs::read(&code_object).map_err(|error| format!("read AMDGPU code object: {error}"))
    })();
    // Remove exactly what this call created, then the (now empty) directory.
    drop(fs::remove_file(&object));
    drop(fs::remove_file(&code_object));
    drop(dir);
    result
}

#[cfg(test)]
#[path = "amd_test.rs"]
mod tests;
