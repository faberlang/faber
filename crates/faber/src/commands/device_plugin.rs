#![cfg_attr(feature = "device-runtime", allow(dead_code))]
//! External plugin discovery helpers for `faber`.
//!
//! Resolves installed `faber-device-*` and `faber-emit-*` executables across standard search
//! directories without linking any backend runtime crates. Directory precedence is deterministic:
//!
//! 1. `<home>/.faber/development-links` (explicit local development overrides)
//! 2. Running toolchain's own `<canon_exe_dir>/../{devices,emitters}` (and sibling `<canon_exe_dir>`
//!    for device runtimes, matching both `~/.faber/toolchains/<version>/` and Homebrew Cellar layouts)
//! 3. `<home>/.faber/current/{devices,emitters}` (active managed toolchain; also supports `target/` builds)
//! 4. `<home>/.faber/{devices,emitters}` (legacy flat fallback during migration)
//! 5. Entries from `PATH`
//!
//! Lookup accepts only executable regular files and validates plugin target/backend names before
//! joining paths.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Filename prefix shared by external device runtime executables.
const DEVICE_PLUGIN_PREFIX: &str = "faber-device-";

/// Filename prefix shared by external emitter executables.
const EMITTER_PLUGIN_PREFIX: &str = "faber-emit-";

/// Fallback plugin name when no backend-specific `faber-device-<backend>` binary is installed.
const DEVICE_RUNTIME_FALLBACK: &str = "runtime";

/// Raw CLI arguments passed to the current `faber` invocation (excluding `argv[0]`).
pub(crate) fn raw_cli_args() -> Vec<OsString> {
    super::invocation_args().into_iter().skip(1).collect()
}

/// Map a CLI `--device` choice to its backend plugin suffix (`None` for interpreter).
pub(crate) fn backend_name_for(choice: faber_cli::package::DeviceChoice) -> Option<&'static str> {
    match choice {
        faber_cli::package::DeviceChoice::Metal => Some("metal"),
        faber_cli::package::DeviceChoice::Cuda => Some("cuda"),
        faber_cli::package::DeviceChoice::Amd => Some("amd"),
        faber_cli::package::DeviceChoice::Cpu => Some("cpu"),
        faber_cli::package::DeviceChoice::Interpreter => None,
    }
}

/// Map a resolved `DeviceSelection` (CLI or manifest) to its backend plugin suffix.
#[cfg(feature = "run")]
pub(crate) fn backend_name_for_selection(
    selection: radix::program::mir::DeviceSelection,
) -> Option<&'static str> {
    match selection {
        radix::program::mir::DeviceSelection::Metal => Some("metal"),
        radix::program::mir::DeviceSelection::Cuda => Some("cuda"),
        radix::program::mir::DeviceSelection::Amd => Some("amd"),
        radix::program::mir::DeviceSelection::Cpu => Some("cpu"),
        radix::program::mir::DeviceSelection::Auto
        | radix::program::mir::DeviceSelection::Interpreter => None,
    }
}

/// Append `candidate` to `dirs` if not already present.
fn push_unique(dirs: &mut Vec<PathBuf>, candidate: PathBuf) {
    if !dirs.iter().any(|existing| existing == &candidate) {
        dirs.push(candidate);
    }
}

/// Build device-plugin search directories in precedence order from explicit inputs.
///
/// Order:
/// 1. `<home>/.faber/development-links`
/// 2. `<canon_exe_dir>/../devices` and `<canon_exe_dir>` (running toolchain / Homebrew Cellar / `target/`)
/// 3. `<home>/.faber/current/devices`
/// 4. `<home>/.faber/devices` (legacy fallback)
/// 5. Entries from `PATH`
pub(crate) fn device_plugin_dirs_from(
    home: Option<&Path>,
    exe_dir: Option<&Path>,
    path_env: Option<&OsStr>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(home) = home {
        push_unique(&mut dirs, home.join(".faber/development-links"));
    }
    if let Some(exe_dir) = exe_dir {
        if let Some(parent) = exe_dir.parent() {
            push_unique(&mut dirs, parent.join("devices"));
        }
        push_unique(&mut dirs, exe_dir.to_path_buf());
    }
    if let Some(home) = home {
        push_unique(&mut dirs, home.join(".faber/current/devices"));
        push_unique(&mut dirs, home.join(".faber/devices"));
    }
    if let Some(path_env) = path_env {
        for entry in std::env::split_paths(path_env) {
            push_unique(&mut dirs, entry);
        }
    }
    dirs
}

/// Resolve ambient device-plugin search directories from home (`HOME` / Windows `USERPROFILE`),
/// canonicalized `current_exe`, and `PATH`.
pub(crate) fn device_plugin_dirs() -> Vec<PathBuf> {
    let home = faber_cli::library::user_home_dir();
    let exe_dir = std::env::current_exe().ok().and_then(|exe| {
        let resolved = std::fs::canonicalize(&exe).unwrap_or(exe);
        resolved.parent().map(Path::to_path_buf)
    });
    let path_env = std::env::var_os("PATH");
    device_plugin_dirs_from(home.as_deref(), exe_dir.as_deref(), path_env.as_deref())
}

/// Build emitter-plugin search directories in precedence order from explicit inputs.
///
/// Shares the exact precedence of [`faber_emitter_protocol::search_dirs_from`].
pub(crate) fn emitter_plugin_dirs_from(
    home: Option<&Path>,
    path_env: Option<&OsStr>,
) -> Vec<PathBuf> {
    faber_emitter_protocol::search_dirs_from(home, None, None, path_env)
}

/// Resolve ambient emitter-plugin search directories from home (`HOME` / Windows `USERPROFILE`),
/// canonicalized `current_exe`, `FABER_TOOLCHAIN_DIR`, and `PATH`.
pub(crate) fn emitter_plugin_dirs() -> Vec<PathBuf> {
    faber_emitter_protocol::search_dirs()
}

/// Return whether `path` is an executable regular file.
pub(crate) fn is_executable(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        path.is_file()
            && path
                .metadata()
                .is_ok_and(|meta| meta.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        path.is_file()
    }
}

/// Accept only safe ASCII plugin target/backend identifiers.
fn is_valid_plugin_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '-' || ch == '_')
}

/// Locate an executable named `file` across `dirs`, honoring directory precedence.
fn find_executable_in(dirs: &[PathBuf], file: &str) -> Option<PathBuf> {
    for dir in dirs {
        #[cfg(windows)]
        {
            let candidate = dir.join(format!("{file}.exe"));
            if is_executable(&candidate) {
                return Some(candidate);
            }
        }
        let candidate = dir.join(file);
        if is_executable(&candidate) {
            return Some(candidate);
        }
    }
    None
}

/// Locate an exact `faber-device-<name>` executable in `dirs` without falling back.
pub(crate) fn find_exact_device_plugin_in(dirs: &[PathBuf], name: &str) -> Option<PathBuf> {
    if !is_valid_plugin_name(name) {
        return None;
    }
    find_executable_in(dirs, &format!("{DEVICE_PLUGIN_PREFIX}{name}"))
}

/// Locate a device runtime plugin in `dirs`, preferring `faber-device-<backend>` when a backend
/// is named and falling back to `faber-device-runtime`.
pub(crate) fn find_device_plugin_in(dirs: &[PathBuf], backend: Option<&str>) -> Option<PathBuf> {
    if let Some(backend) = backend
        && let Some(found) = find_exact_device_plugin_in(dirs, backend)
    {
        return Some(found);
    }
    find_exact_device_plugin_in(dirs, DEVICE_RUNTIME_FALLBACK)
}

/// Locate a device runtime plugin using ambient `HOME`, sibling executable directory, and `PATH`.
pub(crate) fn find_device_plugin(backend: Option<&str>) -> Option<PathBuf> {
    find_device_plugin_in(&device_plugin_dirs(), backend)
}

/// Actionable installation guidance when no device runtime plugin is available for `backend`.
pub(crate) fn missing_device_plugin_message(backend: Option<&str>) -> String {
    match backend {
        Some(backend) => format!(
            "device backend `{backend}` requires a device runtime plugin (`{DEVICE_PLUGIN_PREFIX}{backend}` or `{DEVICE_PLUGIN_PREFIX}{DEVICE_RUNTIME_FALLBACK}` in ~/.faber/devices, beside `faber`, or on PATH); install with `faber library install @faberlang/faber-device-runtime`"
        ),
        None => format!(
            "device execution requires a device runtime plugin (`{DEVICE_PLUGIN_PREFIX}{DEVICE_RUNTIME_FALLBACK}` in ~/.faber/devices, beside `faber`, or on PATH); install with `faber library install @faberlang/faber-device-runtime`"
        ),
    }
}

/// Determine the toolchain root directory to propagate via `FABER_TOOLCHAIN_DIR` when forwarding
/// to `plugin` (preferring `plugin`'s own `<tc>/devices/` parent if it has an `emitters/` sibling,
/// else the running `faber` executable's toolchain root).
fn toolchain_root_for_device_invocation(plugin: &Path) -> Option<PathBuf> {
    if let Some(plugin_dir) = plugin.parent()
        && plugin_dir.file_name().and_then(OsStr::to_str) == Some("devices")
        && let Some(tc_root) = plugin_dir.parent()
        && tc_root.join("emitters").is_dir()
    {
        return Some(tc_root.to_path_buf());
    }
    let exe = std::env::current_exe().ok()?;
    faber_cli::package::toolchain::toolchain_root_from_exe(&exe)
}

/// Forward `raw_args` verbatim to a device runtime plugin discovered in `dirs`, returning its
/// exit code or an actionable error message if absent or unexecutable.
pub(crate) fn forward_device_plugin_in(
    dirs: &[PathBuf],
    backend: Option<&str>,
    raw_args: &[OsString],
) -> Result<i32, String> {
    let Some(plugin) = find_device_plugin_in(dirs, backend) else {
        return Err(missing_device_plugin_message(backend));
    };
    let mut command = Command::new(&plugin);
    command.args(raw_args);
    // Propagate the owning toolchain root so a device runtime binary stored under
    // `~/.faber/store/packages/` resolves GPU emitters from the invoking toolchain.
    if std::env::var_os(faber_emitter_protocol::TOOLCHAIN_DIR_ENV).is_none()
        && let Some(tc_root) = toolchain_root_for_device_invocation(&plugin)
    {
        command.env(faber_emitter_protocol::TOOLCHAIN_DIR_ENV, tc_root);
    }
    let status = command.status().map_err(|err| {
        format!(
            "failed to execute device plugin `{}`: {err}",
            plugin.display()
        )
    })?;
    if let Some(code) = status.code() {
        return Ok(code);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = status.signal() {
            return Ok(128 + signal);
        }
    }
    Ok(1)
}

/// Forward `raw_args` verbatim to the resolved external device runtime plugin, inheriting stdio
/// and terminating with its exact exit code, or failing closed with `UNAVAILABLE` if absent.
pub(crate) fn forward_to_device_plugin(backend: Option<&str>, raw_args: &[OsString]) -> ! {
    match forward_device_plugin_in(&device_plugin_dirs(), backend, raw_args) {
        Ok(code) => std::process::exit(code),
        Err(message) => {
            eprintln!("error: {message}");
            faber_cli::exit_status::exit_unavailable();
        }
    }
}

/// Locate a `faber-emit-<target>` executable in `dirs`.
pub(crate) fn find_emitter_plugin_in(dirs: &[PathBuf], target: &str) -> Option<PathBuf> {
    if !is_valid_plugin_name(target) {
        return None;
    }
    find_executable_in(dirs, &format!("{EMITTER_PLUGIN_PREFIX}{target}"))
}

/// Discover every executable matching `<prefix><name>` across `dirs`, deduplicated by name.
fn discover_prefixed_plugins_in(dirs: &[PathBuf], prefix: &str) -> Vec<(String, PathBuf)> {
    let mut found = BTreeMap::new();
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !is_executable(&path) {
                continue;
            }
            let Some(file) = path.file_name().and_then(OsStr::to_str) else {
                continue;
            };
            let Some(raw_name) = file.strip_prefix(prefix) else {
                continue;
            };
            #[cfg(windows)]
            let name = raw_name
                .get(..raw_name.len().saturating_sub(4))
                .filter(|_| {
                    raw_name
                        .get(raw_name.len().saturating_sub(4)..)
                        .is_some_and(|suffix| suffix.eq_ignore_ascii_case(".exe"))
                })
                .unwrap_or(raw_name);
            #[cfg(not(windows))]
            let name = raw_name;
            if !is_valid_plugin_name(name) || found.contains_key(name) {
                continue;
            }
            // Re-resolve through `find_executable_in` so directory and Windows `.exe` precedence
            // stay deterministic regardless of `read_dir` iteration order.
            let Some(selected) = find_executable_in(dirs, &format!("{prefix}{name}")) else {
                continue;
            };
            found.insert(name.to_owned(), selected);
        }
    }
    found.into_iter().collect()
}

/// Discover every `faber-emit-*` executable in `dirs`, sorted by target name.
pub(crate) fn discover_emitter_plugins_in(dirs: &[PathBuf]) -> Vec<(String, PathBuf)> {
    discover_prefixed_plugins_in(dirs, EMITTER_PLUGIN_PREFIX)
}

/// Discover every `faber-device-*` executable in `dirs`, sorted by backend/plugin name.
pub(crate) fn discover_device_plugins_in(dirs: &[PathBuf]) -> Vec<(String, PathBuf)> {
    discover_prefixed_plugins_in(dirs, DEVICE_PLUGIN_PREFIX)
}
