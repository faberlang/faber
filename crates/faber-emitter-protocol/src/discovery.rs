//! External emitter plugin discovery (`faber-emit-*`).
//!
//! Directory precedence is deterministic and aligns versioned toolchains under
//! `~/.faber/toolchains/<version>/`, Homebrew's versioned Cellar layout, local
//! Cargo development builds, and legacy flat `~/.faber/emitters/` installs:
//!
//! 1. `<home>/.faber/development-links` (explicit local development overrides)
//! 2. Running toolchain's `emitters/` (`$FABER_TOOLCHAIN_DIR/emitters` when set,
//!    and `<canon_exe_dir>/../emitters`)
//! 3. `<home>/.faber/current/emitters` (active managed toolchain; also lets
//!    `target/debug/faber` resolve installed plugins)
//! 4. `<home>/.faber/emitters` (legacy flat fallback during migration)
//! 5. Entries from `PATH`

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

// Executable startup selects the mode. Cargo can unify features across
// binaries, so a crate feature cannot identify the invoking CLI.
static FIRST_PARTY: OnceLock<&'static [&'static str]> = OnceLock::new();

/// Limit first-party providers to the named linked emitters. An empty list
/// selects bare development mode. Unrestricted clients keep normal discovery.
pub fn restrict_first_party_targets(linked: &'static [&'static str]) {
    assert!(
        FIRST_PARTY.set(linked).is_ok(),
        "discovery already configured"
    );
}

fn first_party(name: &str) -> bool {
    matches!(
        canonical_external_target(&name.to_ascii_lowercase()),
        "aarch64"
            | "amd"
            | "basic"
            | "blood"
            | "c"
            | "cobol"
            | "cuda"
            | "evm"
            | "fortran"
            | "go"
            | "haskell"
            | "isa"
            | "llvm"
            | "metal"
            | "odin"
            | "pascal"
            | "python"
            | "rust"
            | "sexp"
            | "stablehlo"
            | "swift"
            | "ts"
            | "wasm"
            | "wasm32"
            | "wgsl"
            | "x86_64"
    )
}

/// Whether a linked provider can participate in lookup and listing.
#[must_use]
pub fn allows_linked_target(name: &str) -> bool {
    FIRST_PARTY.get().is_none_or(|allowed| {
        !first_party(name) || allowed.contains(&canonical_external_target(name))
    })
}

/// Bare developers may explicitly select a directory of fixture emitters.
/// Never infer this directory from a managed toolchain, HOME or PATH.
#[must_use]
fn bare_plugin_dir() -> Option<PathBuf> {
    if !FIRST_PARTY.get()?.is_empty() {
        return None;
    }
    std::env::var_os("FABER_BARE_PLUGIN_DIR")
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
}

/// Environment variable set when `faber` forwards to a device runtime plugin so
/// the plugin resolves GPU emitters from the invoking `faber` binary's toolchain.
pub const TOOLCHAIN_DIR_ENV: &str = "FABER_TOOLCHAIN_DIR";

/// Append `candidate` to `dirs` if not already present.
fn push_unique(dirs: &mut Vec<PathBuf>, candidate: PathBuf) {
    if !dirs.iter().any(|existing| existing == &candidate) {
        dirs.push(candidate);
    }
}

/// Resolve the parent directory above `exe`'s directory, following symlinks when possible.
#[must_use]
pub fn canonical_exe_parent_root(exe: &Path) -> Option<PathBuf> {
    let resolved = std::fs::canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
    let exe_dir = resolved.parent()?;
    exe_dir.parent().map(Path::to_path_buf)
}

/// Build emitter search directories in precedence order from explicit inputs.
///
/// Order:
/// 1. `<home>/.faber/development-links`
/// 2. `<toolchain_dir>/emitters` (when `FABER_TOOLCHAIN_DIR` is set) and `<canon_exe_dir>/../emitters`
/// 3. `<home>/.faber/current/emitters`
/// 4. `<home>/.faber/emitters` (legacy fallback)
/// 5. Entries from `PATH`
#[must_use]
pub fn search_dirs_from(
    home: Option<&Path>,
    exe: Option<&Path>,
    toolchain_dir: Option<&Path>,
    path_env: Option<&OsStr>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(home) = home {
        push_unique(&mut dirs, home.join(".faber").join("development-links"));
    }
    if let Some(toolchain_dir) = toolchain_dir.filter(|dir| !dir.as_os_str().is_empty()) {
        push_unique(&mut dirs, toolchain_dir.join("emitters"));
    }
    if let Some(exe) = exe
        && let Some(root) = canonical_exe_parent_root(exe)
    {
        push_unique(&mut dirs, root.join("emitters"));
    }
    if let Some(home) = home {
        push_unique(
            &mut dirs,
            home.join(".faber").join("current").join("emitters"),
        );
        push_unique(&mut dirs, home.join(".faber").join("emitters"));
    }
    if let Some(path) = path_env {
        for entry in std::env::split_paths(path) {
            push_unique(&mut dirs, entry);
        }
    }
    dirs
}

/// Emitter search directories in precedence order.
///
/// Lookup and listing share this list so a plugin found for `--target` is also the plugin listed
/// by `faber targets` and `faber doctor`.
#[must_use]
pub fn search_dirs() -> Vec<PathBuf> {
    let home = std::env::var_os("HOME").filter(|value| !value.is_empty());
    #[cfg(windows)]
    let home = home.or_else(|| std::env::var_os("USERPROFILE").filter(|value| !value.is_empty()));
    let home = home.map(PathBuf::from);
    let exe = std::env::current_exe().ok();
    let toolchain_dir = std::env::var_os(TOOLCHAIN_DIR_ENV)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    let path_env = std::env::var_os("PATH");
    let mut dirs = search_dirs_from(
        home.as_deref(),
        exe.as_deref(),
        toolchain_dir.as_deref(),
        path_env.as_deref(),
    );
    if let Some(dir) = bare_plugin_dir() {
        dirs.insert(0, dir);
    }
    dirs
}

/// Executable file check without following platform-specific extension rules beyond `PATH`.
#[must_use]
pub fn is_executable(path: &Path) -> bool {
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

/// Map CLI aliases to the canonical descriptor and executable name.
#[must_use]
pub fn canonical_external_target(name: &str) -> &str {
    match name {
        word if ["stablehlo", "tpu", "xla"]
            .iter()
            .any(|alias| word.eq_ignore_ascii_case(alias)) =>
        {
            "stablehlo"
        }
        word if ["sexp", "racket", "lisp", "rkt"]
            .iter()
            .any(|alias| word.eq_ignore_ascii_case(alias)) =>
        {
            "sexp"
        }
        "wgsl-text" => "wgsl",
        "wasm-text" | "wat" => "wasm",
        "typescript" => "ts",
        other => other,
    }
}

/// Return whether `name` is a valid ASCII plugin target identifier.
#[must_use]
pub fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// Virtual path prefix representing an emitter library linked directly into this binary.
const IN_PROCESS_PREFIX: &str = "in-process://faber-emit-";

/// Construct the virtual discovery path for an in-process emitter target.
#[must_use]
pub fn in_process_path(target: &str) -> PathBuf {
    PathBuf::from(format!("{IN_PROCESS_PREFIX}{target}"))
}

/// Return the registered in-process emitter when `path` is an [`in_process_path`].
#[must_use]
pub fn in_process_emitter(path: &Path) -> Option<&'static dyn faber_emitter_api::InProcessEmitter> {
    let target = path.to_str()?.strip_prefix(IN_PROCESS_PREFIX)?;
    faber_emitter_api::get(target)
}

/// Return the local development-links override directory (`<home>/.faber/development-links`), if available.
#[must_use]
pub fn development_links_dir() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").filter(|value| !value.is_empty());
    #[cfg(windows)]
    let home = home.or_else(|| std::env::var_os("USERPROFILE").filter(|value| !value.is_empty()));
    home.map(|h| PathBuf::from(h).join(".faber").join("development-links"))
}

/// Locate `faber-emit-<name>` for a target spelling.
///
/// Bare and bootstrap binaries restrict first-party discovery at startup.
/// For unrestricted targets, precedence is:
/// 1. `<home>/.faber/development-links` (explicit local dev override always wins)
/// 2. In-process registered emitter library (`faber_emitter_api::get`)
/// 3. Active toolchain `emitters/`, `~/.faber/current/emitters`, `~/.faber/emitters`, and `PATH`
pub fn discover(name: &str) -> Result<PathBuf, String> {
    let canonical = canonical_external_target(name);
    if !valid_name(canonical) {
        return Err(format!("invalid external target name `{canonical}`"));
    }
    if FIRST_PARTY.get().is_some() && first_party(canonical) {
        if allows_linked_target(canonical) && faber_emitter_api::get(canonical).is_some() {
            return Ok(in_process_path(canonical));
        }
        if let Some(dir) = bare_plugin_dir() {
            return discover_in(canonical, &[dir]);
        }
        return Err(format!(
            "unknown target `{name}`: unavailable in this compiler variant"
        ));
    }
    if let Some(dev_dir) = development_links_dir()
        && let Ok(override_path) = discover_in(canonical, &[dev_dir])
    {
        return Ok(override_path);
    }
    if faber_emitter_api::get(canonical).is_some() {
        return Ok(in_process_path(canonical));
    }
    discover_in(canonical, &search_dirs())
}

/// Locate `faber-emit-<name>` across explicit search directories in precedence order.
pub fn discover_in(name: &str, dirs: &[PathBuf]) -> Result<PathBuf, String> {
    let name = canonical_external_target(name);
    if !valid_name(name) {
        return Err(format!("invalid external target name `{name}`"));
    }
    let explicit = bare_plugin_dir();
    let restricted = FIRST_PARTY.get().is_some() && first_party(name);
    let file = format!("faber-emit-{name}");
    for dir in dirs {
        if restricted && explicit.as_ref() != Some(dir) {
            continue;
        }
        // Windows installations normally include the executable suffix; keep directory
        // precedence even when both suffixed and unsuffixed files are present.
        #[cfg(windows)]
        {
            let candidate = dir.join(format!("{file}.exe"));
            if is_executable(&candidate) {
                return Ok(candidate);
            }
        }
        let candidate = dir.join(&file);
        if is_executable(&candidate) {
            return Ok(candidate);
        }
    }
    Err(format!(
        "unknown target `{name}`: no executable `{file}` in active toolchain, ~/.faber/emitters, or PATH; try installing it with `faber library install @faberlang/{file}`"
    ))
}

/// One discovered plugin binary and the target name it serves.
pub struct Discovered {
    pub name: String,
    pub path: PathBuf,
}

#[cfg(test)]
#[path = "discovery_test.rs"]
mod tests;
