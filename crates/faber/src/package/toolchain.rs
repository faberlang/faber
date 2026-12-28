//! Versioned toolchain directories, shared package store, and atomic `current` activation.
//!
//! Managed installations under `~/.faber/` isolate each installed compiler version or rolling
//! build inside its own toolchain directory while sharing immutable package artifacts in a common
//! store:
//!
//! ```text
//! ~/.faber/
//!   toolchains/
//!     1.38.0/
//!       bin/
//!         faber
//!         fsh -> faber
//!       devices/
//!         faber-device-runtime -> <store>/faber-device-runtime-1.38.0/faber-device-runtime
//!       emitters/
//!         faber-emit-metal -> <store>/faber-emit-metal-1.38.0/faber-emit-metal
//!       libraries/
//!         @faberlang/gradus -> <store>/@faberlang/gradus-0.5.0
//!     edge-<sha256-12>/
//!       bin/faber
//!       devices/...
//!       emitters/...
//!     danger-zone-<sha256-12>/
//!       bin/faber
//!       devices/...
//!       emitters/...
//!   current -> toolchains/1.38.0
//!   bin/
//!     faber -> faber-full -> ../current/bin/faber
//!     fsh -> ../current/bin/fsh
//!     faber-edge -> ../toolchains/edge-<sha256-12>/bin/faber
//!     faber-danger-zone -> ../toolchains/danger-zone-<sha256-12>/bin/faber
//!   store/
//!     packages/
//!   development-links/
//! ```
//!
//! Activating a toolchain flips `~/.faber/current` in one atomic symlink rename after the target
//! toolchain directory and its plugins are staged. Removing a toolchain removes its directory and
//! prunes any unreferenced entries in `store/packages/`.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path, PathBuf};

use semver::Version;

/// Executable filename suffix for the host OS (`".exe"` on Windows, `""` on Unix).
const EXE_SUFFIX: &str = std::env::consts::EXE_SUFFIX;

/// Number of lowercase hex characters used in rolling toolchain directory names.
pub const ROLLING_HASH_LEN: usize = 12;

/// Unique identifier for one versioned toolchain directory under `<prefix>/toolchains/<id>`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum ToolchainId {
    /// Corpus-verified rolling build (`toolchains/edge-<sha256-12>`).
    Edge(String),
    /// Unverified hourly rolling build (`toolchains/danger-zone-<sha256-12>`).
    DangerZone(String),
    /// Immutable semver release (`toolchains/<semver>`).
    Release(Version),
}

impl ToolchainId {
    /// Directory basename under `<prefix>/toolchains/`.
    #[must_use]
    pub fn dir_name(&self) -> String {
        match self {
            Self::Edge(hash) => format!("edge-{hash}"),
            Self::DangerZone(hash) => format!("danger-zone-{hash}"),
            Self::Release(version) => version.to_string(),
        }
    }

    /// Parse a directory basename under `<prefix>/toolchains/`.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        if let Some(hash) = name.strip_prefix("edge-")
            && is_valid_rolling_hash(hash)
        {
            return Some(Self::Edge(hash.to_owned()));
        }
        if let Some(hash) = name.strip_prefix("danger-zone-")
            && is_valid_rolling_hash(hash)
        {
            return Some(Self::DangerZone(hash.to_owned()));
        }
        Version::parse(name).ok().map(Self::Release)
    }

    /// Build a rolling toolchain ID from channel label (`"edge"` or `"danger-zone"`) and full or
    /// 12-character hex SHA-256 digest.
    #[must_use]
    pub fn from_rolling_sha(channel_label: &str, binary_sha256: &str) -> Option<Self> {
        let end = binary_sha256
            .char_indices()
            .nth(ROLLING_HASH_LEN)
            .map_or(binary_sha256.len(), |(idx, _)| idx);
        let hash = binary_sha256[..end].to_ascii_lowercase();
        if !is_valid_rolling_hash(&hash) {
            return None;
        }
        match channel_label {
            "edge" => Some(Self::Edge(hash)),
            "danger-zone" => Some(Self::DangerZone(hash)),
            _ => None,
        }
    }

    /// Return `(channel_label, hash)` when this toolchain belongs to a rolling channel.
    #[must_use]
    pub fn rolling_parts(&self) -> Option<(&'static str, &str)> {
        match self {
            Self::Edge(hash) => Some(("edge", hash.as_str())),
            Self::DangerZone(hash) => Some(("danger-zone", hash.as_str())),
            Self::Release(_) => None,
        }
    }
}

/// Return whether `hash` is exactly 12 lowercase hexadecimal ASCII characters.
#[must_use]
pub fn is_valid_rolling_hash(hash: &str) -> bool {
    hash.len() == ROLLING_HASH_LEN
        && hash
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Directory holding all versioned toolchains (`<prefix>/toolchains`).
#[must_use]
pub fn toolchains_dir(prefix: &Path) -> PathBuf {
    prefix.join("toolchains")
}

/// Root directory for one versioned toolchain (`<prefix>/toolchains/<id>`).
#[must_use]
pub fn toolchain_dir(prefix: &Path, id: &ToolchainId) -> PathBuf {
    toolchains_dir(prefix).join(id.dir_name())
}

/// Binary directory inside a versioned toolchain (`<toolchain>/bin`).
#[must_use]
pub fn toolchain_bin_dir(tc_dir: &Path) -> PathBuf {
    tc_dir.join("bin")
}

/// Compiler executable inside a versioned toolchain (`<toolchain>/bin/faber[.exe]`).
#[must_use]
pub fn toolchain_faber_path(tc_dir: &Path) -> PathBuf {
    toolchain_bin_dir(tc_dir).join(format!("faber{EXE_SUFFIX}"))
}

/// Shell executable inside a versioned toolchain (`<toolchain>/bin/fsh[.exe]`).
#[must_use]
pub fn toolchain_fsh_path(tc_dir: &Path) -> PathBuf {
    toolchain_bin_dir(tc_dir).join(format!("fsh{EXE_SUFFIX}"))
}

/// Device plugin directory inside a versioned toolchain (`<toolchain>/devices`).
#[must_use]
pub fn toolchain_devices_dir(tc_dir: &Path) -> PathBuf {
    tc_dir.join("devices")
}

/// Emitter plugin directory inside a versioned toolchain (`<toolchain>/emitters`).
#[must_use]
pub fn toolchain_emitters_dir(tc_dir: &Path) -> PathBuf {
    tc_dir.join("emitters")
}

/// Library directory inside a versioned toolchain (`<toolchain>/libraries`).
#[must_use]
pub fn toolchain_libraries_dir(tc_dir: &Path) -> PathBuf {
    tc_dir.join("libraries")
}

/// Atomic active-toolchain symlink path (`<prefix>/current`).
#[must_use]
pub fn current_link_path(prefix: &Path) -> PathBuf {
    prefix.join("current")
}

/// Windows fallback marker recording the active toolchain (`<prefix>/.faber-current`).
#[must_use]
pub fn current_marker_path(prefix: &Path) -> PathBuf {
    prefix.join(".faber-current")
}

/// Shared immutable package store (`<prefix>/store/packages`).
#[must_use]
pub fn store_packages_dir(prefix: &Path) -> PathBuf {
    prefix.join("store").join("packages")
}

/// Store directory for one versioned emitter (`<prefix>/store/packages/faber-emit-<target>-<version>`).
#[must_use]
pub fn store_emitter_dir(prefix: &Path, target: &str, version: &str) -> PathBuf {
    store_packages_dir(prefix).join(format!("faber-emit-{target}-{version}"))
}

/// Stored emitter executable path (`.../faber-emit-<target>[.exe]`).
#[must_use]
pub fn store_emitter_binary(prefix: &Path, target: &str, version: &str) -> PathBuf {
    store_emitter_dir(prefix, target, version).join(format!("faber-emit-{target}{EXE_SUFFIX}"))
}

/// Store directory for one versioned device plugin (`<prefix>/store/packages/faber-device-<target>-<version>`).
#[must_use]
pub fn store_device_dir(prefix: &Path, target: &str, version: &str) -> PathBuf {
    store_packages_dir(prefix).join(format!("faber-device-{target}-{version}"))
}

/// Stored device plugin executable path (`.../faber-device-<target>[.exe]`).
#[must_use]
pub fn store_device_binary(prefix: &Path, target: &str, version: &str) -> PathBuf {
    store_device_dir(prefix, target, version).join(format!("faber-device-{target}{EXE_SUFFIX}"))
}

/// Store directory for one versioned scoped library (`<prefix>/store/packages/@<owner>/<package>-<version>`).
#[must_use]
pub fn store_library_dir(prefix: &Path, owner: &str, package: &str, version: &str) -> PathBuf {
    store_packages_dir(prefix)
        .join(format!("@{owner}"))
        .join(format!("{package}-{version}"))
}

/// Resolve the toolchain ID when `exe` canonicalizes to `<prefix>/toolchains/<id>/bin/faber[.exe]`.
#[must_use]
pub fn toolchain_id_from_exe(exe: &Path) -> Option<ToolchainId> {
    let resolved = fs::canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
    let bin_dir = resolved.parent()?;
    if bin_dir.file_name().and_then(|s| s.to_str()) != Some("bin") {
        return None;
    }
    let tc_dir = bin_dir.parent()?;
    let tc_parent = tc_dir.parent()?;
    if tc_parent.file_name().and_then(|s| s.to_str()) != Some("toolchains") {
        return None;
    }
    let id_name = tc_dir.file_name().and_then(|s| s.to_str())?;
    ToolchainId::parse(id_name)
}

/// Resolve the toolchain root directory for `exe` (either a managed `<prefix>/toolchains/<id>` or
/// a Homebrew-style `<cellar>/bin/faber` carrying sibling `devices/`, `emitters/`, or `libraries/`).
#[must_use]
pub fn toolchain_root_from_exe(exe: &Path) -> Option<PathBuf> {
    let resolved = fs::canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
    let bin_dir = resolved.parent()?;
    if bin_dir.file_name().and_then(|s| s.to_str()) != Some("bin") {
        return None;
    }
    let tc_dir = bin_dir.parent()?;
    let is_managed_tc = tc_dir
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        == Some("toolchains")
        && tc_dir
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(ToolchainId::parse)
            .is_some();
    if is_managed_tc
        || tc_dir.join("devices").is_dir()
        || tc_dir.join("emitters").is_dir()
        || tc_dir.join("libraries").is_dir()
    {
        return Some(tc_dir.to_path_buf());
    }
    None
}

/// Derive the managed install prefix (`~/.faber`) from a running executable path.
///
/// Recognizes both the versioned toolchain layout (`<prefix>/toolchains/<id>/bin/faber` and
/// `<prefix>/bin/faber -> faber-full -> ../current/bin/faber`) and the legacy flat layout (`<prefix>/bin/faber`
/// symlink or `.faber-active`).
#[must_use]
pub fn managed_prefix_from_exe(exe: &Path) -> Option<PathBuf> {
    let resolved = fs::canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
    if let Some(bin_dir) = resolved.parent()
        && bin_dir.file_name().and_then(|s| s.to_str()) == Some("bin")
        && let Some(tc_dir) = bin_dir.parent()
        && let Some(tcs_dir) = tc_dir.parent()
        && tcs_dir.file_name().and_then(|s| s.to_str()) == Some("toolchains")
        && tc_dir
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(ToolchainId::parse)
            .is_some()
        && let Some(prefix) = tcs_dir.parent()
    {
        return Some(prefix.to_path_buf());
    }
    let parent = exe.parent()?;
    let has_managed_bin_marker = fs::symlink_metadata(parent.join("faber"))
        .is_ok_and(|meta| meta.file_type().is_symlink())
        || parent.join(".faber-active").is_file();
    if has_managed_bin_marker && parent.file_name().and_then(|s| s.to_str()) == Some("bin") {
        return parent.parent().map(Path::to_path_buf);
    }
    None
}

/// Read the active toolchain ID recorded by `<prefix>/current` (Unix symlink) or
/// `<prefix>/.faber-current` (Windows fallback marker).
#[must_use]
pub fn active_toolchain_id(prefix: &Path) -> Option<ToolchainId> {
    if let Ok(target) = fs::read_link(current_link_path(prefix))
        && let Some(name) = target.file_name().and_then(|s| s.to_str())
        && let Some(id) = ToolchainId::parse(name)
    {
        return Some(id);
    }
    let raw = fs::read_to_string(current_marker_path(prefix)).ok()?;
    let trimmed = raw.trim();
    let name = Path::new(trimmed).file_name()?.to_str()?;
    ToolchainId::parse(name)
}

/// Resolve the target toolchain directory for `faber library` operations inside `home`.
///
/// Prefers the running executable's own toolchain when it belongs to `home/toolchains/<id>`,
/// otherwise falls back to `<home>/current`'s toolchain directory. Returns `None` when `home` uses
/// only the legacy flat layout.
#[must_use]
pub fn active_toolchain_dir(home: &Path, exe: Option<&Path>) -> Option<PathBuf> {
    let canon_home = fs::canonicalize(home).unwrap_or_else(|_| home.to_path_buf());
    if let Some(exe) = exe
        && let Some(id) = toolchain_id_from_exe(exe)
        && let Some(prefix) = managed_prefix_from_exe(exe)
    {
        let canon_prefix = fs::canonicalize(&prefix).unwrap_or(prefix);
        if canon_prefix == canon_home {
            let candidate = toolchain_dir(home, &id);
            if candidate.is_dir() {
                return Some(candidate);
            }
        }
    }
    let id = active_toolchain_id(home)?;
    let candidate = toolchain_dir(home, &id);
    candidate.is_dir().then_some(candidate)
}

/// List all valid versioned toolchains under `<prefix>/toolchains/` that contain `bin/faber[.exe]`.
#[must_use]
pub fn installed_toolchains(prefix: &Path) -> Vec<ToolchainId> {
    let mut ids = Vec::new();
    let Ok(entries) = fs::read_dir(toolchains_dir(prefix)) else {
        return ids;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(id) = ToolchainId::parse(name) else {
            continue;
        };
        if toolchain_faber_path(&entry.path()).is_file() {
            ids.push(id);
        }
    }
    ids.sort();
    ids
}

/// Read the active rolling toolchain hash targeted by `<prefix>/bin/faber-<channel_label>`.
#[must_use]
pub fn active_rolling_toolchain_hash(prefix: &Path, channel_label: &str) -> Option<String> {
    let bin_dir = prefix.join("bin");
    let slot_name = format!("faber-{channel_label}");
    if let Ok(target) = fs::read_link(bin_dir.join(&slot_name)) {
        // Expect `../toolchains/<channel>-<hash>/bin/faber` or legacy `faber-<channel>-<hash>`.
        for component in target.components() {
            if let Component::Normal(seg) = component
                && let Some(seg) = seg.to_str()
                && let Some(id) = ToolchainId::parse(seg)
                && let Some((label, hash)) = id.rolling_parts()
                && label == channel_label
            {
                return Some(hash.to_owned());
            }
        }
    }
    let marker = bin_dir.join(format!(".{slot_name}-toolchain"));
    let raw = fs::read_to_string(marker).ok()?;
    let trimmed = raw.trim();
    let id = ToolchainId::parse(trimmed)?;
    let (label, hash) = id.rolling_parts()?;
    (label == channel_label).then(|| hash.to_owned())
}

/// Atomically point a Unix symlink `<dir>/<link_name>` at `target` via staged rename.
#[cfg(unix)]
fn atomic_symlink(dir: &Path, link_name: &str, target: &str) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|err| format!("cannot create {}: {err}", dir.display()))?;
    let link_path = dir.join(link_name);
    let staged = dir.join(format!(".{link_name}.link.tmp.{}", std::process::id()));
    drop(fs::remove_file(&staged));
    std::os::unix::fs::symlink(target, &staged)
        .map_err(|err| format!("cannot stage symlink {}: {err}", link_path.display()))?;
    if let Err(err) = fs::rename(&staged, &link_path) {
        drop(fs::remove_file(&staged));
        return Err(format!(
            "cannot point {} at {target}: {err}",
            link_path.display()
        ));
    }
    Ok(())
}

/// Atomically replace a Windows executable slot by hard-linking or copying `source`.
#[cfg(windows)]
fn replace_windows_exe(source: &Path, dest: &Path) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .map_err(|err| format!("cannot create {}: {err}", parent.display()))?;
    }
    let staged = dest.with_extension("exe.tmp");
    let backup = dest.with_extension("exe.old");
    drop(fs::remove_file(&staged));
    drop(fs::remove_file(&backup));
    if fs::hard_link(source, &staged).is_err() {
        fs::copy(source, &staged).map_err(|err| {
            format!(
                "cannot stage {} from {}: {err}",
                dest.display(),
                source.display()
            )
        })?;
    }
    if dest.exists() {
        drop(fs::rename(dest, &backup));
    }
    if let Err(err) = fs::rename(&staged, dest) {
        drop(fs::remove_file(&staged));
        return Err(format!("cannot activate {}: {err}", dest.display()));
    }
    drop(fs::remove_file(&backup));
    Ok(())
}

/// Ensure `<toolchain>/bin/fsh` points at `faber` inside the toolchain directory.
///
/// # Errors
/// Returns an error if creating or updating the symlink/copy fails.
pub fn ensure_toolchain_fsh(tc_dir: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        let bin_dir = toolchain_bin_dir(tc_dir);
        atomic_symlink(&bin_dir, "fsh", "faber")
    }
    #[cfg(windows)]
    {
        let faber = toolchain_faber_path(tc_dir);
        if !faber.is_file() {
            return Ok(());
        }
        replace_windows_exe(&faber, &toolchain_fsh_path(tc_dir))
    }
    #[cfg(not(any(unix, windows)))]
    {
        drop(tc_dir);
        Ok(())
    }
}

/// Links created by versioned or legacy installs, excluding developer selections.
#[must_use]
pub fn managed_faber_link(target: &Path) -> bool {
    target == Path::new("faber-full")
        || target == Path::new("../current/bin/faber") // radix-self-contained: allow(relative symlink inside installed PREFIX)
        || target.to_str().and_then(|name| name.strip_prefix("faber-")).is_some_and(|suffix| {
            ToolchainId::parse(suffix).is_some() || matches!(suffix, "edge" | "danger-zone")
        })
}

/// Atomically point `<prefix>/current` at `toolchains/<id>` and ensure `<prefix>/bin/{faber,fsh}`
/// route through `faber-full` and `../current/bin/` (plus channel slots for rolling channels).
///
/// # Errors
/// Returns an error if staging or renaming any symlink/entrypoint fails.
pub fn activate_toolchain(prefix: &Path, id: &ToolchainId) -> Result<(), String> {
    let target_rel = format!("toolchains/{}", id.dir_name());
    #[cfg(unix)]
    {
        let bin_dir = prefix.join("bin");
        let full = bin_dir.join("faber-full");
        if fs::symlink_metadata(&full).is_ok()
            && fs::read_link(&full).ok().as_deref() != Some(Path::new("../current/bin/faber"))
        // radix-self-contained: allow(relative symlink inside installed PREFIX)
        {
            return Err(format!("refusing to overwrite {}", full.display()));
        }
        let active = bin_dir.join("faber");
        let existing = match fs::symlink_metadata(&active) {
            Ok(meta) if meta.file_type().is_symlink() => fs::read_link(&active).ok(),
            Ok(_) => return Err(format!("refusing to overwrite {}", active.display())),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
            Err(err) => return Err(format!("cannot inspect {}: {err}", active.display())),
        };
        let selected_variant = existing
            .as_deref()
            .is_some_and(|path| path == Path::new("faber-thin") || path == Path::new("faber-bare"));
        if let Some(path) = existing.as_deref()
            && !selected_variant
            && !managed_faber_link(path)
        {
            return Err(format!("refusing to overwrite {}", active.display()));
        }
        atomic_symlink(prefix, "current", &target_rel)?;
        atomic_symlink(&bin_dir, "faber-full", "../current/bin/faber")?; // radix-self-contained: allow(relative symlink inside installed PREFIX)
        if !selected_variant {
            atomic_symlink(&bin_dir, "faber", "faber-full")?;
        }
        let fsh_path = bin_dir.join("fsh");
        let update_fsh = match fs::symlink_metadata(&fsh_path) {
            Ok(meta) => meta.file_type().is_symlink(),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => true,
            Err(err) => {
                return Err(format!("cannot inspect {}: {err}", fsh_path.display()));
            }
        };
        if update_fsh {
            atomic_symlink(&bin_dir, "fsh", "../current/bin/fsh")?; // radix-self-contained: allow(relative symlink inside installed PREFIX)
        }
        if let Some((label, _)) = id.rolling_parts() {
            let slot_name = format!("faber-{label}");
            let rolling_target = format!("../toolchains/{}/bin/faber", id.dir_name()); // radix-self-contained: allow(relative symlink inside installed PREFIX)
            atomic_symlink(&bin_dir, &slot_name, &rolling_target)?;
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        let bin_dir = prefix.join("bin");
        let managed = bin_dir.join(".faber-active").is_file();
        let active = bin_dir.join("faber.exe");
        let full = bin_dir.join("faber-full.exe");
        if (active.exists() && !managed)
            || (full.exists() && !bin_dir.join(".faber-full-managed").is_file())
        {
            return Err("refusing to overwrite an unrelated faber executable".to_owned());
        }
        fs::create_dir_all(prefix)
            .map_err(|err| format!("cannot create {}: {err}", prefix.display()))?;
        fs::write(current_marker_path(prefix), format!("{target_rel}\n"))
            .map_err(|err| format!("cannot record active toolchain: {err}"))?;
        let tc_dir = toolchain_dir(prefix, id);
        let source_faber = toolchain_faber_path(&tc_dir);
        replace_windows_exe(&source_faber, &bin_dir.join("faber-full.exe"))?;
        fs::write(bin_dir.join(".faber-full-managed"), b"managed\n")
            .map_err(|err| format!("cannot record managed faber-full: {err}"))?;
        replace_windows_exe(&bin_dir.join("faber-full.exe"), &bin_dir.join("faber.exe"))?;
        replace_windows_exe(&source_faber, &bin_dir.join("fsh.exe"))?;
        fs::write(
            bin_dir.join(".faber-active"),
            format!("{}\n", id.dir_name()),
        )
        .map_err(|err| format!("cannot record active faber marker: {err}"))?;
        if let Some((label, _)) = id.rolling_parts() {
            let slot_name = format!("faber-{label}");
            replace_windows_exe(&source_faber, &bin_dir.join(format!("{slot_name}.exe")))?;
            fs::write(
                bin_dir.join(format!(".{slot_name}-toolchain")),
                format!("{}\n", id.dir_name()),
            )
            .map_err(|err| format!("cannot record active {slot_name} toolchain: {err}"))?;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        drop((prefix, target_rel));
        Err("versioned toolchains require a Unix or Windows filesystem".to_owned())
    }
}

/// Update only a rolling channel slot (`<prefix>/bin/faber-<channel>`) without changing `current`.
///
/// # Errors
/// Returns an error if updating the channel link fails.
pub fn point_rolling_channel_link(prefix: &Path, id: &ToolchainId) -> Result<(), String> {
    let Some((label, _)) = id.rolling_parts() else {
        return Ok(());
    };
    let bin_dir = prefix.join("bin");
    let slot_name = format!("faber-{label}");
    #[cfg(unix)]
    {
        let rolling_target = format!("../toolchains/{}/bin/faber", id.dir_name()); // radix-self-contained: allow(relative symlink inside installed PREFIX)
        atomic_symlink(&bin_dir, &slot_name, &rolling_target)
    }
    #[cfg(windows)]
    {
        let source_faber = toolchain_faber_path(&toolchain_dir(prefix, id));
        replace_windows_exe(&source_faber, &bin_dir.join(format!("{slot_name}.exe")))?;
        fs::write(
            bin_dir.join(format!(".{slot_name}-toolchain")),
            format!("{}\n", id.dir_name()),
        )
        .map_err(|err| format!("cannot record active {slot_name} toolchain: {err}"))
    }
    #[cfg(not(any(unix, windows)))]
    {
        drop((bin_dir, slot_name));
        Err("versioned toolchains require a Unix or Windows filesystem".to_owned())
    }
}

/// Relative symlink target from `<prefix>/toolchains/<id>/emitters/faber-emit-<target>` into
/// `<prefix>/store/packages/`.
#[must_use]
pub fn emitter_store_relative_target(target: &str, version: &str) -> String {
    format!(
        "../../../store/packages/faber-emit-{target}-{version}/faber-emit-{target}{EXE_SUFFIX}" // radix-self-contained: allow(relative symlink inside installed PREFIX)
    )
}

/// Relative symlink target from `<prefix>/toolchains/<id>/devices/faber-device-<target>` into
/// `<prefix>/store/packages/`.
#[must_use]
pub fn device_store_relative_target(target: &str, version: &str) -> String {
    format!(
        "../../../store/packages/faber-device-{target}-{version}/faber-device-{target}{EXE_SUFFIX}" // radix-self-contained: allow(relative symlink inside installed PREFIX)
    )
}

/// Relative symlink target from `<prefix>/toolchains/<id>/libraries/@<owner>/<package>` into
/// `<prefix>/store/packages/`.
#[must_use]
pub fn library_store_relative_target(owner: &str, package: &str, version: &str) -> String {
    format!(
        "../../../../store/packages/@{owner}/{package}-{version}" // radix-self-contained: allow(relative symlink inside installed PREFIX)
    )
}

/// Link a stored emitter binary into `<toolchain>/emitters/faber-emit-<target>[.exe]`.
///
/// # Errors
/// Returns an error if creating the directory or atomic link fails.
#[cfg_attr(unix, allow(unused_variables))]
pub fn link_emitter_in_toolchain(
    prefix: &Path,
    tc_dir: &Path,
    target: &str,
    version: &str,
) -> Result<PathBuf, String> {
    let dir = toolchain_emitters_dir(tc_dir);
    let link_name = format!("faber-emit-{target}{EXE_SUFFIX}");
    let rel = emitter_store_relative_target(target, version);
    #[cfg(unix)]
    {
        atomic_symlink(&dir, &link_name, &rel)?;
        Ok(dir.join(link_name))
    }
    #[cfg(windows)]
    {
        let source = store_emitter_binary(prefix, target, version);
        let dest = dir.join(&link_name);
        replace_windows_exe(&source, &dest)?;
        fs::write(dir.join(format!(".{link_name}.active")), format!("{rel}\n"))
            .map_err(|err| format!("cannot record active emitter link: {err}"))?;
        Ok(dest)
    }
    #[cfg(not(any(unix, windows)))]
    {
        drop((prefix, dir, link_name, rel));
        Err("versioned toolchains require a Unix or Windows filesystem".to_owned())
    }
}

/// Link a stored device runtime binary into `<toolchain>/devices/faber-device-<target>[.exe]`.
///
/// # Errors
/// Returns an error if creating the directory or atomic link fails.
#[cfg_attr(unix, allow(unused_variables))]
pub fn link_device_in_toolchain(
    prefix: &Path,
    tc_dir: &Path,
    target: &str,
    version: &str,
) -> Result<PathBuf, String> {
    let dir = toolchain_devices_dir(tc_dir);
    let link_name = format!("faber-device-{target}{EXE_SUFFIX}");
    let rel = device_store_relative_target(target, version);
    #[cfg(unix)]
    {
        atomic_symlink(&dir, &link_name, &rel)?;
        Ok(dir.join(link_name))
    }
    #[cfg(windows)]
    {
        let source = store_device_binary(prefix, target, version);
        let dest = dir.join(&link_name);
        replace_windows_exe(&source, &dest)?;
        fs::write(dir.join(format!(".{link_name}.active")), format!("{rel}\n"))
            .map_err(|err| format!("cannot record active device link: {err}"))?;
        Ok(dest)
    }
    #[cfg(not(any(unix, windows)))]
    {
        drop((prefix, dir, link_name, rel));
        Err("versioned toolchains require a Unix or Windows filesystem".to_owned())
    }
}

/// Link a stored library snapshot into `<toolchain>/libraries/@<owner>/<package>`.
///
/// # Errors
/// Returns an error if creating the directory or atomic link fails.
#[cfg_attr(unix, allow(unused_variables))]
pub fn link_library_in_toolchain(
    prefix: &Path,
    tc_dir: &Path,
    owner: &str,
    package: &str,
    version: &str,
) -> Result<PathBuf, String> {
    let owner_dir = toolchain_libraries_dir(tc_dir).join(format!("@{owner}"));
    let rel = library_store_relative_target(owner, package, version);
    #[cfg(unix)]
    {
        atomic_symlink(&owner_dir, package, &rel)?;
        Ok(owner_dir.join(package))
    }
    #[cfg(windows)]
    {
        let source = store_library_dir(prefix, owner, package, version);
        let dest = owner_dir.join(package);
        fs::create_dir_all(&owner_dir)
            .map_err(|err| format!("cannot create {}: {err}", owner_dir.display()))?;
        if dest.exists() {
            fs::remove_dir_all(&dest)
                .map_err(|err| format!("cannot replace {}: {err}", dest.display()))?;
        }
        copy_dir_recursive(&source, &dest)?;
        fs::write(
            owner_dir.join(format!(".{package}.active")),
            format!("{rel}\n"),
        )
        .map_err(|err| format!("cannot record active library link: {err}"))?;
        Ok(dest)
    }
    #[cfg(not(any(unix, windows)))]
    {
        drop((prefix, owner_dir, rel));
        Err("versioned toolchains require a Unix or Windows filesystem".to_owned())
    }
}

#[cfg(windows)]
fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|err| format!("cannot create {}: {err}", dst.display()))?;
    for entry in fs::read_dir(src).map_err(|err| format!("cannot read {}: {err}", src.display()))? {
        let entry = entry.map_err(|err| format!("cannot read {}: {err}", src.display()))?;
        let target = dst.join(entry.file_name());
        if entry
            .file_type()
            .map_err(|err| format!("cannot inspect {}: {err}", entry.path().display()))?
            .is_dir()
        {
            copy_dir_recursive(&entry.path(), &target)?;
        } else {
            fs::copy(entry.path(), &target)
                .map_err(|err| format!("cannot copy {}: {err}", target.display()))?;
        }
    }
    Ok(())
}

/// Extract the store package key (`faber-emit-<t>-<v>`, `faber-device-<t>-<v>`, or
/// `@<owner>/<pkg>-<v>`) from a relative symlink target pointing into `store/packages/`.
#[must_use]
pub fn parse_store_package_key(target: &Path) -> Option<String> {
    let components: Vec<&str> = target
        .components()
        .filter_map(|c| match c {
            Component::Normal(seg) => seg.to_str(),
            _ => None,
        })
        .collect();
    let idx = components
        .windows(2)
        .position(|pair| pair == ["store", "packages"])?;
    let rest = components.get(idx + 2..)?;
    match rest {
        [owner, pkg_ver, ..] if owner.starts_with('@') => Some(format!("{owner}/{pkg_ver}")),
        [pkg_ver, ..] => Some((*pkg_ver).to_owned()),
        [] => None,
    }
}

/// Return whether `target` is a managed relative symlink into `store/packages/`.
#[must_use]
pub fn is_managed_store_target(target: &Path, expected_prefix: &str) -> bool {
    parse_store_package_key(target).is_some_and(|key| {
        let leaf = key.rsplit('/').next().unwrap_or(&key);
        leaf.strip_prefix(expected_prefix)
            .is_some_and(|ver| Version::parse(ver).is_ok())
    })
}

/// Collect all store package keys currently referenced by any toolchain under `<prefix>/toolchains/`.
fn referenced_store_keys(prefix: &Path) -> BTreeSet<String> {
    let mut keys = BTreeSet::new();
    let Ok(tc_entries) = fs::read_dir(toolchains_dir(prefix)) else {
        return keys;
    };
    for tc_entry in tc_entries.flatten() {
        let tc_path = tc_entry.path();
        if !tc_path.is_dir() {
            continue;
        }
        for sub in ["emitters", "devices"] {
            collect_store_refs_in_dir(&tc_path.join(sub), &mut keys);
        }
        let libs_dir = tc_path.join("libraries");
        if let Ok(owners) = fs::read_dir(&libs_dir) {
            for owner in owners.flatten() {
                if owner.path().is_dir() {
                    collect_store_refs_in_dir(&owner.path(), &mut keys);
                }
            }
        }
    }
    keys
}

/// Collect store package keys from symlinks (and Windows `.active` markers) in `dir`.
fn collect_store_refs_in_dir(dir: &Path, keys: &mut BTreeSet<String>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if let Ok(target) = fs::read_link(&path) {
            if let Some(key) = parse_store_package_key(&target) {
                keys.insert(key);
            }
            continue;
        }
        if let Some(name) = path.file_name().and_then(|s| s.to_str())
            && name.starts_with('.')
            && name.ends_with(".active")
            && let Ok(raw) = fs::read_to_string(&path)
            && let Some(key) = parse_store_package_key(Path::new(raw.trim()))
        {
            keys.insert(key);
        }
    }
}

/// Remove unreferenced package directories from `<prefix>/store/packages/`.
///
/// Returns the sorted keys of removed store entries (e.g. `"faber-emit-rust-1.38.0"`,
/// `"@faberlang/gradus-0.5.0"`). Leaves referenced entries intact so remaining toolchains never
/// lose shared plugins.
///
/// # Errors
/// Returns an error if removing an unreferenced store directory fails.
pub fn prune_unreferenced_store_packages(prefix: &Path) -> Result<Vec<String>, String> {
    let store = store_packages_dir(prefix);
    let entries = match fs::read_dir(&store) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(format!("cannot read {}: {err}", store.display())),
    };
    let referenced = referenced_store_keys(prefix);
    let mut removed = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        if name.starts_with('@') && path.is_dir() {
            if let Ok(children) = fs::read_dir(&path) {
                for child in children.flatten() {
                    let child_path = child.path();
                    let child_name = child.file_name();
                    let Some(child_name) = child_name.to_str() else {
                        continue;
                    };
                    if child_name.starts_with('.') {
                        continue;
                    }
                    let key = format!("{name}/{child_name}");
                    if !referenced.contains(&key) {
                        remove_path_any(&child_path)?;
                        removed.push(key);
                    }
                }
            }
            drop(fs::remove_dir(&path));
            continue;
        }
        if !referenced.contains(name) {
            remove_path_any(&path)?;
            removed.push(name.to_owned());
        }
    }
    removed.sort();
    Ok(removed)
}

/// Remove a file, symlink, or directory tree cleanly.
fn remove_path_any(path: &Path) -> Result<(), String> {
    match fs::symlink_metadata(path) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(format!("cannot inspect {}: {err}", path.display())),
        Ok(meta) if meta.file_type().is_dir() => fs::remove_dir_all(path)
            .map_err(|err| format!("cannot remove {}: {err}", path.display())),
        Ok(_) => {
            fs::remove_file(path).map_err(|err| format!("cannot remove {}: {err}", path.display()))
        }
    }
}

#[cfg(test)]
#[path = "toolchain_test.rs"]
mod tests;
