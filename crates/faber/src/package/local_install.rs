#![cfg_attr(not(unix), allow(dead_code))]

//! Managed package snapshots: source libraries, and executable emitters and lifters.
//!
//! Executable roles are screened (every Norma leaf their source references must be approved),
//! built or verified against a fetched checksum, and capability-checked before activation. A
//! package may carry any combination of `[library]`, `[emitter]` and `[lifter]`; one receipt
//! and one stored snapshot serve every role, so update and removal act on the whole package.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[cfg(unix)]
use super::leaf_screen;

const MAX_BYTES: u64 = 128 * 1024 * 1024;
const MAX_ENTRIES: usize = 20_000;
const MAX_DEPTH: usize = 64;

/// Targets served by the compiler itself; an emitter package never replaces them.
pub const BUILTIN_TARGETS: [&str; 6] = ["clif", "clif-jit", "faber", "hir", "mir", "kir"];

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
}

/// How an executable role obtains its binary. Every declared entry is produced and checked
/// on its own, so a hybrid package provides each role from its own entry point.
pub enum Build {
    /// Compile the screened snapshot with this `faber` executable's clif build.
    Compile,
    /// Install a release asset fetched for `tag`; the receipt records the tag so an update
    /// fetches the same release instead of compiling.
    Prebuilt { tag: String },
    /// Run caller-supplied code over the screened snapshot and install what it returns.
    Injected(Box<dyn Fn(&Path, &str) -> Result<Vec<u8>, String>>),
}

#[derive(Debug, Serialize, Deserialize)]
struct Receipt {
    source: PathBuf,
    provider: String,
    name: String,
    version: String,
    sha256: String,
    installed_at: u64,
    /// Every role this package serves: `library`, `emitter`, `lifter`.
    #[serde(default)]
    roles: Vec<String>,
    /// Norma leaves found in the screened source, in sorted order.
    #[serde(default)]
    leaves: Vec<String>,
    /// Emitter target name, when the package serves one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    emitter: Option<String>,
    /// Lifter language name, when the package serves one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lifter: Option<String>,
    /// Release tag of a prebuilt installation; an update fetches that release again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prebuilt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    workspace: Option<WorkspaceSelection>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    github: Option<GithubOrigin>,
}

/// Installation policy supplied by the command line.
pub struct Options {
    /// Replace a managed installation of the same identity from the same source.
    pub force: bool,
    /// Norma leaves approved beyond `stdio` and `fs`.
    pub allow_leaves: Vec<String>,
    /// How executable roles are produced.
    pub build: Build,
    /// Emitter capabilities handshake; `None` runs the built-in protocol check.
    pub verify: Option<Box<dyn Fn(&Path, &str) -> Result<(), String>>>,
}

impl Options {
    fn compile(allow_leaves: Vec<String>) -> Self {
        Self {
            force: false,
            allow_leaves,
            build: Build::Compile,
            verify: None,
        }
    }
}

/// Minimal emitter handshake: `capabilities` must succeed and declare the expected target
/// and protocol version. The command layer tightens this with the full descriptor check.
#[cfg(unix)]
fn handshake(binary: &Path, target: &str) -> Result<(), String> {
    use std::process::{Command, Stdio};
    let output = Command::new(binary)
        .arg("capabilities")
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("cannot run `{} capabilities`: {e}", binary.display()))?;
    if !output.status.success() {
        return Err(format!(
            "`{} capabilities` failed ({})",
            binary.display(),
            output.status
        ));
    }
    let value: serde_json::Value = serde_json::from_slice(&output.stdout)
        .map_err(|_| format!("invalid capabilities JSON from `{}`", binary.display()))?;
    if value.get("target").and_then(|v| v.as_str()) != Some(target)
        || value.get("protocol_version").and_then(|v| v.as_u64()) != Some(1)
    {
        return Err(format!(
            "emitter `{}` does not declare target `{target}` at protocol version 1",
            binary.display()
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GithubOrigin {
    spec: super::github_install::GithubSpec,
    commit: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WorkspaceSelection {
    root: PathBuf,
    member: String,
}

// Bound local inputs as well as remote inputs: a package is untrusted metadata, not a
// request to copy an entire filesystem. Do not follow file symlinks, even if swapped in
// between directory enumeration and opening the file.
#[cfg(unix)]
fn copy_tree(source: &Path, dest: &Path) -> Result<(), String> {
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::OpenOptionsExt;
    fn copy_dir(
        source: &std::fs::File,
        dest: &Path,
        bytes: &mut u64,
        entries: &mut usize,
        depth: usize,
    ) -> Result<(), String> {
        if depth > MAX_DEPTH {
            return Err("package directory nesting exceeds limit".into());
        }
        std::fs::create_dir(dest).map_err(|e| e.to_string())?;
        let fd = unsafe { libc::dup(source.as_raw_fd()) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        let dir = unsafe { libc::fdopendir(fd) };
        if dir.is_null() {
            let error = std::io::Error::last_os_error();
            unsafe {
                libc::close(fd);
            }
            return Err(error.to_string());
        }
        struct Dir(*mut libc::DIR);
        impl Drop for Dir {
            fn drop(&mut self) {
                unsafe {
                    libc::closedir(self.0);
                }
            }
        }
        let dir = Dir(dir);
        loop {
            #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
            unsafe {
                *libc::__error() = 0;
            }
            #[cfg(any(target_os = "linux", target_os = "android"))]
            unsafe {
                *libc::__errno_location() = 0;
            }
            let entry = unsafe { libc::readdir(dir.0) };
            if entry.is_null() {
                let error = std::io::Error::last_os_error();
                if error.raw_os_error() != Some(0) {
                    return Err(error.to_string());
                }
                break;
            }
            let name = unsafe { std::ffi::CStr::from_ptr((*entry).d_name.as_ptr()) };
            if name.to_bytes() == b"." || name.to_bytes() == b".." {
                continue;
            }
            let name = std::ffi::OsStr::from_bytes(name.to_bytes());
            *entries += 1;
            if *entries > MAX_ENTRIES {
                return Err("package entry count exceeds limit".into());
            }
            let target = dest.join(name);
            let name = std::ffi::CString::new(name.as_bytes()).map_err(|e| e.to_string())?;
            // Resolve every child relative to the already opened parent, never a checked path.
            let fd = unsafe {
                libc::openat(
                    source.as_raw_fd(),
                    name.as_ptr(),
                    libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
                )
            };
            if fd < 0 {
                return Err(std::io::Error::last_os_error().to_string());
            }
            let mut file = unsafe { std::fs::File::from_raw_fd(fd) };
            let kind = file.metadata().map_err(|e| e.to_string())?;
            if kind.is_dir() {
                copy_dir(&file, &target, bytes, entries, depth + 1)?;
            } else if kind.is_file() {
                let metadata = file.metadata().map_err(|e| e.to_string())?;
                if !metadata.is_file() || metadata.len() > MAX_BYTES.saturating_sub(*bytes) {
                    return Err("package file is not regular or exceeds size limit".into());
                }
                let mut output = std::fs::File::create(target).map_err(|e| e.to_string())?;
                use std::io::Read;
                let copied =
                    std::io::copy(&mut file.by_ref().take(MAX_BYTES - *bytes + 1), &mut output)
                        .map_err(|e| e.to_string())?;
                if copied != metadata.len() || copied > MAX_BYTES - *bytes {
                    return Err("package file changed or exceeds size limit".into());
                }
                *bytes += copied;
            } else {
                return Err(format!("unsupported file in package: {}", target.display()));
            }
        }
        Ok(())
    }
    let mut directory = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
        .open("/")
        .map_err(|e| e.to_string())?;
    for component in source.components() {
        match component {
            std::path::Component::RootDir => {}
            std::path::Component::Normal(name) => {
                let name = std::ffi::CString::new(name.as_bytes()).map_err(|e| e.to_string())?;
                let fd = unsafe {
                    libc::openat(
                        directory.as_raw_fd(),
                        name.as_ptr(),
                        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                    )
                };
                if fd < 0 {
                    return Err(std::io::Error::last_os_error().to_string());
                }
                directory = unsafe { std::fs::File::from_raw_fd(fd) };
            }
            _ => return Err("invalid package path".into()),
        }
    }
    copy_dir(&directory, dest, &mut 0, &mut 0, 0)
}

/// Select an explicitly declared relative member from a workspace root.
/// Workspace-only manifests need not contain a `[package]` table.
pub fn workspace_member(root: &Path, member: &str) -> Result<PathBuf, String> {
    #[derive(Deserialize)]
    struct WorkspaceRoot {
        workspace: Option<radix::program::manifest::ManifestWorkspace>,
    }
    let path = Path::new(member);
    if member.is_empty()
        || !path
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
        || path.to_str() != Some(member)
        || member
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
    {
        return Err("invalid workspace member path".into());
    }
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    let manifest = root.join("faber.toml");
    // Open without following a substituted manifest symlink; cap the read even if it grows.
    use std::io::Read;
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC);
    }
    #[cfg(not(unix))]
    if !std::fs::symlink_metadata(&manifest)
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                "workspace is not declared".to_string()
            } else {
                e.to_string()
            }
        })?
        .file_type()
        .is_file()
    {
        return Err("workspace manifest must be a regular file".into());
    }
    let file = options.open(manifest).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            "workspace is not declared".to_string()
        } else {
            e.to_string()
        }
    })?;
    let meta = file.metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.len() > 1024 * 1024 {
        return Err("workspace manifest must be a regular file of at most 1 MiB".into());
    }
    let mut text = String::new();
    file.take(1024 * 1024 + 1)
        .read_to_string(&mut text)
        .map_err(|e| e.to_string())?;
    if text.len() > 1024 * 1024 {
        return Err("workspace manifest exceeds 1 MiB".into());
    }
    let parsed: WorkspaceRoot =
        toml::from_str(&text).map_err(|e| format!("invalid workspace manifest: {e}"))?;
    let workspace = parsed.workspace.ok_or("workspace is not declared")?;
    if !workspace.members.iter().any(|item| item == member) {
        return Err("workspace member is not declared".into());
    }
    let mut selected = root.clone();
    for component in path.components() {
        selected.push(component.as_os_str());
        let metadata = std::fs::symlink_metadata(&selected).map_err(|e| e.to_string())?;
        if !metadata.file_type().is_dir() {
            return Err("workspace member must contain only directories, not symlinks".into());
        }
    }
    // Keep the lexical path: resolving it again could follow a symlink substituted
    // after the checks. The snapshotter opens every component with O_NOFOLLOW.
    Ok(selected)
}

// Hash a length-framed, sorted tree so the receipt identifies the exact snapshot, not the
// mutable source directory. Symlinks and special files are never part of a snapshot.
fn snapshot_digest(root: &Path) -> Result<String, String> {
    fn hash_dir(
        root: &Path,
        relative: &Path,
        hash: &mut handroll::Sha256,
        entries_count: &mut usize,
        bytes: &mut u64,
        depth: usize,
    ) -> Result<(), String> {
        if depth > MAX_DEPTH {
            return Err("snapshot nesting exceeds limit".into());
        }
        let mut entries = Vec::new();
        for entry in std::fs::read_dir(root.join(relative)).map_err(|e| e.to_string())? {
            *entries_count += 1;
            if *entries_count > MAX_ENTRIES {
                return Err("snapshot entry count exceeds limit".into());
            }
            entries.push(entry.map_err(|e| e.to_string())?);
        }
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| "non-UTF-8 package path")?;
            let path = relative.join(name);
            let text = path.to_str().ok_or("non-UTF-8 package path")?;
            let kind = entry.file_type().map_err(|e| e.to_string())?;
            hash.update((text.len() as u64).to_be_bytes());
            hash.update(text.as_bytes());
            if kind.is_dir() {
                hash.update(b"d");
                hash_dir(root, &path, hash, entries_count, bytes, depth + 1)?;
            } else if kind.is_file() {
                hash.update(b"f");
                use std::io::Read;
                let mut file = std::fs::File::open(entry.path()).map_err(|e| e.to_string())?;
                let len = file.metadata().map_err(|e| e.to_string())?.len();
                if len > MAX_BYTES.saturating_sub(*bytes) {
                    return Err("snapshot size exceeds limit".into());
                }
                *bytes += len;
                hash.update(len.to_be_bytes());
                let mut buffer = [0u8; 16384];
                let mut total = 0u64;
                loop {
                    let n = file.read(&mut buffer).map_err(|e| e.to_string())?;
                    if n == 0 {
                        break;
                    }
                    total += n as u64;
                    if total > len {
                        return Err("snapshot changed during hashing".into());
                    }
                    hash.update(&buffer[..n]);
                }
                if total != len {
                    return Err("snapshot changed during hashing".into());
                }
            } else {
                return Err("unsupported file in snapshot".into());
            }
        }
        Ok(())
    }
    let mut hash = handroll::Sha256::new();
    hash_dir(root, Path::new(""), &mut hash, &mut 0, &mut 0, 0)?;
    Ok(hash.finalize_hex())
}

// Active links point only to snapshots created under library-packages. Never follow an
// arbitrary link when removing a package or deciding what may be replaced.
fn stored_dir(target: &Path, home: &Path) -> Option<PathBuf> {
    let parent = target.parent()?;
    let stored = if target.file_name() == Some(std::ffi::OsStr::new("source")) {
        parent.to_owned()
    } else if parent.file_name() == Some(std::ffi::OsStr::new("bin")) {
        parent.parent()?.to_owned()
    } else {
        return None;
    };
    (stored.parent() == Some(home.join("library-packages").as_path())
        && stored
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.starts_with("package-")))
    .then_some(stored)
}

// Resolve through the active registry, not the package name: an executable link is
// named for its role, and a package may have several such links to one snapshot.
fn active_receipts(home: &Path) -> std::collections::BTreeMap<PathBuf, Receipt> {
    let mut receipts = std::collections::BTreeMap::new();
    for dir in ["libraries", "emitters", "lifters"] {
        if let Ok(entries) = std::fs::read_dir(home.join(dir)) {
            for entry in entries.flatten() {
                if let Ok((receipt, stored)) = receipt_from_link(home, &entry.path()) {
                    receipts.entry(stored).or_insert(receipt);
                }
            }
        }
    }
    receipts
}

fn read_receipt(home: &Path, key: &str) -> Result<(Receipt, PathBuf), String> {
    if !valid_name(key) {
        return Err("invalid package name".into());
    }
    let mut matches = active_receipts(home)
        .into_iter()
        .filter(|(_, receipt)| receipt_key(receipt).as_deref() == Some(key));
    let (stored, receipt) = matches
        .next()
        .ok_or_else(|| format!("not a managed package: {key}"))?;
    if matches.next().is_some() {
        return Err(format!("ambiguous managed package: {key}"));
    }
    Ok((receipt, stored))
}

fn receipt_from_link(home: &Path, active: &Path) -> Result<(Receipt, PathBuf), String> {
    let target = std::fs::read_link(active).map_err(|e| e.to_string())?;
    let stored = stored_dir(&target, home).ok_or("invalid managed package link")?;
    if !std::fs::symlink_metadata(&stored).is_ok_and(|m| m.file_type().is_dir()) {
        return Err("invalid managed package link".into());
    }
    let text = std::fs::read_to_string(stored.join("receipt.toml")).map_err(|e| e.to_string())?;
    let receipt: Receipt = toml::from_str(&text).map_err(|e| format!("invalid receipt: {e}"))?;
    // The digest names the source snapshot and, for each executable role, its built binary.
    let digests_ok =
        |digest: &str| digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit());
    if receipt_key(&receipt).is_none()
        || !valid_name(&receipt.name)
        || [&receipt.emitter, &receipt.lifter]
            .into_iter()
            .flatten()
            .any(|name| !valid_name(name))
        || !receipt.source.is_absolute()
        || !receipt.sha256.split(':').all(digests_ok)
        || receipt.sha256.split(':').count() > 1 + executable_files(&receipt).len()
    {
        return Err("invalid library receipt".into());
    }
    if !links(home, &receipt)
        .iter()
        .any(|(link, relative)| link == active && stored.join(relative) == target)
    {
        return Err("invalid managed package link".into());
    }
    Ok((receipt, stored))
}

/// The registry key of a package: its provider when it serves a library, else its name.
fn receipt_key(receipt: &Receipt) -> Option<String> {
    let key = if receipt.provider.is_empty() {
        receipt.name.as_str()
    } else {
        receipt.provider.as_str()
    };
    valid_name(key).then(|| key.to_owned())
}

/// Executable files a package activates: `faber-emit-<target>` and `faber-lift-<language>`.
fn executable_files(receipt: &Receipt) -> Vec<(String, String)> {
    [
        receipt
            .emitter
            .as_ref()
            .map(|t| ("emitters", format!("faber-emit-{t}"))),
        receipt
            .lifter
            .as_ref()
            .map(|l| ("lifters", format!("faber-lift-{l}"))),
    ]
    .into_iter()
    .flatten()
    .map(|(dir, file)| (dir.to_owned(), file))
    .collect()
}

/// One listed installation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Listed {
    pub key: String,
    pub name: String,
    pub version: String,
    pub source: PathBuf,
    pub roles: Vec<String>,
    pub leaves: Vec<String>,
    pub installed_at: u64,
    pub path: PathBuf,
    /// Emitter target name, when the package serves one.
    pub emitter: Option<String>,
    /// Lifter language name, when the package serves one.
    pub lifter: Option<String>,
}

pub fn list(home: &Path) -> Result<Vec<Listed>, String> {
    let mut result = Vec::new();
    for receipt in active_receipts(home).into_values() {
        let Some(key) = receipt_key(&receipt) else {
            continue;
        };
        let source = match &receipt.github {
            Some(origin) => PathBuf::from(format!(
                "github:{}/{}{}@{}#{}",
                origin.spec.owner,
                origin.spec.repo,
                origin
                    .spec
                    .member
                    .as_ref()
                    .map(|m| format!("/{m}"))
                    .unwrap_or_default(),
                origin.spec.reference.as_deref().unwrap_or("HEAD"),
                origin.commit
            )),
            None => receipt.source.clone(),
        };
        let path = match executable_files(&receipt).first() {
            Some((dir, file)) if receipt.provider.is_empty() => home.join(dir).join(file),
            _ => home.join("libraries").join(&key),
        };
        result.push(Listed {
            key,
            name: receipt.name,
            version: receipt.version,
            source,
            roles: receipt.roles,
            leaves: receipt.leaves,
            installed_at: receipt.installed_at,
            path,
            emitter: receipt.emitter,
            lifter: receipt.lifter,
        });
    }
    result.sort_by(|a, b| a.key.cmp(&b.key));
    Ok(result)
}

fn validate(root: &Path) -> Result<Receipt, String> {
    let path = root.join("faber.toml");
    let metadata =
        std::fs::symlink_metadata(&path).map_err(|e| format!("cannot inspect manifest: {e}"))?;
    if !metadata.file_type().is_file() || metadata.len() > 1024 * 1024 {
        return Err("manifest must be a regular file of at most 1 MiB".into());
    }
    let manifest =
        super::read_manifest(&path).map_err(|e| format!("invalid package manifest: {e:?}"))?;
    super::validate_manifest(&manifest, &path)
        .map_err(|e| format!("invalid package manifest: {e:?}"))?;
    let mut roles = Vec::new();
    let mut provider = String::new();
    if let Some(library) = &manifest.library {
        if library.provider == "norma" {
            return Err("cannot shadow embedded norma".into());
        }
        if !valid_name(&library.provider) {
            return Err("invalid library provider".into());
        }
        if !manifest.paths.templates.is_empty() {
            return Err("library path templates are not supported for snapshots".into());
        }
        radix::program::discovery::discover_package(root)
            .map_err(|e| format!("invalid package layout: {e:?}"))?;
        if !root.join(&manifest.paths.source).is_dir() {
            return Err("library source directory does not exist".into());
        }
        roles.push("library".to_owned());
        provider = library.provider.clone();
    }
    let mut emitter = None;
    let mut lifter = None;
    if let Some(plugin) = &manifest.emitter {
        if !valid_name(&plugin.target) || matches!(plugin.target.as_str(), "norma" | "faber") {
            return Err(format!("invalid emitter target `{}`", plugin.target));
        }
        if BUILTIN_TARGETS.contains(&plugin.target.as_str()) {
            return Err(format!("cannot shadow built-in target `{}`", plugin.target));
        }
        check_entry(root, &plugin.entry)?;
        roles.push("emitter".to_owned());
        emitter = Some(plugin.target.clone());
    }
    if let Some(plugin) = &manifest.lifter {
        if !valid_name(&plugin.language) || matches!(plugin.language.as_str(), "norma" | "faber") {
            return Err(format!(
                "cannot shadow embedded norma with lifter `{}`",
                plugin.language
            ));
        }
        check_entry(root, &plugin.entry)?;
        roles.push("lifter".to_owned());
        lifter = Some(plugin.language.clone());
    }
    if roles.is_empty() {
        return Err("package declares no [library], [emitter] or [lifter] role".into());
    }
    if !valid_name(&manifest.package.name) {
        return Err("invalid package name".into());
    }
    Ok(Receipt {
        source: root.to_owned(),
        provider,
        name: manifest.package.name,
        version: manifest.package.version,
        sha256: String::new(),
        installed_at: 0,
        roles,
        leaves: Vec::new(),
        emitter,
        lifter,
        prebuilt: None,
        workspace: None,
        github: None,
    })
}

/// Executable roles of a package with their declared entries:
/// `(faber-emit-<target> | faber-lift-<language>, entry)`, in manifest order.
fn executable_entries(root: &Path) -> Result<Vec<(String, String)>, String> {
    let manifest = super::read_manifest(&root.join("faber.toml"))
        .map_err(|e| format!("invalid package manifest: {e:?}"))?;
    Ok([
        manifest
            .emitter
            .as_ref()
            .map(|e| (format!("faber-emit-{}", e.target), e.entry.clone())),
        manifest
            .lifter
            .as_ref()
            .map(|l| (format!("faber-lift-{}", l.language), l.entry.clone())),
    ]
    .into_iter()
    .flatten()
    .collect())
}

// The plugin entry is a `.fab` source file inside the snapshot, never an escaped path.
fn check_entry(root: &Path, entry: &str) -> Result<(), String> {
    let path = Path::new(entry);
    if entry.is_empty()
        || !path
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
        || !entry.ends_with(".fab")
    {
        return Err(format!("invalid plugin entry `{entry}`"));
    }
    let full = root.join(path);
    let meta = std::fs::symlink_metadata(&full)
        .map_err(|_| format!("plugin entry `{entry}` is missing"))?;
    if !meta.file_type().is_file() {
        return Err(format!("plugin entry `{entry}` must be a regular file"));
    }
    Ok(())
}

#[cfg(unix)]
fn stage(
    home: &Path,
    source: &Path,
    workspace: Option<WorkspaceSelection>,
    github: Option<GithubOrigin>,
    options: &Options,
    mut fetch_release: impl FnMut(
        &super::github_install::GithubSpec,
        &str,
        &str,
    ) -> Result<Vec<u8>, String>,
) -> Result<(Receipt, PathBuf), String> {
    use std::os::unix::fs::PermissionsExt;
    // Member selection already returned an absolute path beneath the workspace. Do not
    // canonicalize it again: a concurrently substituted symlink could redirect the copy.
    let source = if workspace.is_some() {
        source.to_owned()
    } else {
        source
            .canonicalize()
            .map_err(|e| format!("cannot resolve package: {e}"))?
    };
    let mut receipt = validate(&source)?;
    let packages = home.join("library-packages");
    std::fs::create_dir_all(&packages).map_err(|e| e.to_string())?;
    let real_packages = packages.canonicalize().map_err(|e| e.to_string())?;
    if real_packages.starts_with(&source) {
        return Err("package cannot contain the installation directory".into());
    }
    let staging = tempfile::Builder::new()
        .prefix("package-")
        .tempdir_in(&packages)
        .map_err(|e| e.to_string())?;
    let snapshot = staging.path().join("source");
    copy_tree(&source, &snapshot)?;
    let copied = validate(&snapshot)?;
    if copied.provider != receipt.provider
        || copied.name != receipt.name
        || copied.version != receipt.version
        || copied.roles != receipt.roles
    {
        return Err("package changed during installation".into());
    }
    if receipt.roles.iter().any(|r| r == "library") {
        radix::program::analyze::analyze_package(
            &super::product_locale_base().with_bodyless_functions(),
            &snapshot,
            &super::faber_analysis_seams(),
        )
        .map_err(|diagnostics| format!("library source validation failed: {diagnostics:?}"))?;
    }
    // Screening applies to executable roles only: a library runs inside the compiler, so its
    // Norma imports are not an installer decision. It precedes compilation: nothing is built
    // until every leaf is approved.
    let executables = executable_entries(&snapshot)?;
    if !executables.is_empty() {
        receipt.leaves = leaf_screen::screen(&snapshot, &options.allow_leaves)?;
    }
    receipt.sha256 = snapshot_digest(&snapshot)?;
    receipt.prebuilt = match &options.build {
        Build::Prebuilt { tag } => Some(tag.clone()),
        _ => None,
    };
    let mut digests = Vec::new();
    if !executables.is_empty() {
        std::fs::create_dir(staging.path().join("bin")).map_err(|e| e.to_string())?;
        // Each declared entry is produced and verified on its own.
        for (file, entry) in &executables {
            let binary = match &options.build {
                Build::Compile => super::github_install::compile(&snapshot, entry)?,
                Build::Prebuilt { tag } => {
                    let spec = &github
                        .as_ref()
                        .ok_or("prebuilt packages require a GitHub source")?
                        .spec;
                    fetch_release(spec, tag, &super::github_install::asset_name(file))?
                }
                Build::Injected(fetch) => fetch(&snapshot, entry)?,
            };
            if binary.is_empty() || binary.len() as u64 > MAX_BYTES {
                return Err("built plugin is empty or exceeds size limit".into());
            }
            digests.push(super::github_install::sha256_hex(&binary));
            let path = staging.path().join("bin").join(file);
            std::fs::write(&path, &binary).map_err(|e| e.to_string())?;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
                .map_err(|e| e.to_string())?;
            // Verify the capabilities handshake against the staged emitter before activation.
            if let Some(target) = file
                .strip_prefix("faber-emit-")
                .filter(|t| receipt.emitter.as_deref() == Some(*t))
            {
                let outcome = match options.verify.as_ref() {
                    Some(verify) => verify(&path, target),
                    None => handshake(&path, target),
                };
                outcome.map_err(|e| format!("emitter capabilities handshake failed: {e}"))?;
            }
        }
        receipt.sha256 = format!("{}:{}", receipt.sha256, digests.join(":"));
    }
    receipt.workspace = workspace;
    receipt.github = github;
    receipt.installed_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_secs();
    let text = toml::to_string(&receipt).map_err(|e| e.to_string())?;
    std::fs::write(staging.path().join("receipt.toml"), text).map_err(|e| e.to_string())?;
    Ok((receipt, staging.keep()))
}

#[cfg(unix)]
fn cleanup(path: &Path) {
    if let Err(error) = std::fs::remove_dir_all(path) {
        eprintln!(
            "warning: cannot remove unused snapshot {}: {error}",
            path.display()
        );
    }
}

// All library mutations share one advisory lock, held across staging and activation.
#[cfg(unix)]
pub(super) fn mutation_lock(home: &Path) -> Result<std::fs::File, String> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::create_dir_all(home).map_err(|e| e.to_string())?;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(home.join(".library-lock"))
        .map_err(|e| e.to_string())?;
    if !file.metadata().map_err(|e| e.to_string())?.is_file() {
        return Err("library lock must be a regular file".into());
    }
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) } != 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    Ok(file)
}

#[cfg(not(unix))]
pub(super) fn mutation_lock(home: &Path) -> Result<std::fs::File, String> {
    std::fs::create_dir_all(home).map_err(|e| e.to_string())?;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(home.join(".library-lock"))
        .map_err(|e| e.to_string())?;
    if !file.metadata().map_err(|e| e.to_string())?.is_file() {
        return Err("library lock must be a regular file".into());
    }
    file.lock().map_err(|e| e.to_string())?;
    Ok(file)
}

/// Links a package activates: the library provider and every executable file, each with
/// its target relative to the stored snapshot.
fn links(home: &Path, receipt: &Receipt) -> Vec<(PathBuf, String)> {
    let mut links = Vec::new();
    if !receipt.provider.is_empty() {
        links.push((
            home.join("libraries").join(&receipt.provider),
            "source".to_owned(),
        ));
    }
    for (dir, file) in executable_files(receipt) {
        links.push((home.join(dir).join(&file), format!("bin/{file}")));
    }
    links
}

#[cfg(unix)]
fn install_selected(
    home: &Path,
    source: &Path,
    workspace: Option<WorkspaceSelection>,
    github: Option<GithubOrigin>,
    options: &Options,
    fetch_release: impl FnMut(&super::github_install::GithubSpec, &str, &str) -> Result<Vec<u8>, String>,
) -> Result<(), String> {
    if !home.is_absolute() {
        return Err("library home must be absolute".into());
    }
    let _lock = mutation_lock(home)?;
    let receipt = validate(source)?;
    let key = receipt_key(&receipt).ok_or("invalid package name")?;
    let installed = list(home)?;
    let same_identity = |other: &Listed| other.key == key && other.name == receipt.name;
    for other in &installed {
        let collides = other.name == receipt.name
            || other.key == receipt.name
            || other.key == receipt.provider
            || executable_files(&receipt).iter().any(|(_, file)| {
                other.key
                    == file
                        .trim_start_matches("faber-emit-")
                        .trim_start_matches("faber-lift-")
            })
            || (!receipt.provider.is_empty() && other.key == receipt.provider);
        if !collides {
            continue;
        }
        // `--force` alone authorizes replacing a managed installation from another source.
        if !(options.force && same_identity(other)) {
            return Err(format!("package name is already installed: {}", other.key));
        }
    }
    let previous = if options.force {
        match read_receipt(home, &key) {
            Ok((old, dir)) if old.name == receipt.name => Some((old, dir)),
            Ok(_) => return Err("installed package identity differs".into()),
            Err(_) => None,
        }
    } else {
        None
    };
    let old_links: Vec<(PathBuf, PathBuf)> = previous
        .as_ref()
        .map(|(old, dir)| {
            links(home, old)
                .into_iter()
                .map(|(active, relative)| (active, dir.join(relative)))
                .collect()
        })
        .unwrap_or_default();
    // Unmanaged files and development links at any destination are never replaced: only a
    // link this installation itself manages may be swapped.
    for (active, _) in links(home, &receipt) {
        let managed = old_links.iter().any(|(a, _)| a == &active);
        match std::fs::symlink_metadata(&active) {
            Ok(_) if !managed => {
                return Err(format!(
                    "package destination already exists: {}",
                    active.display()
                ));
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.to_string()),
        }
    }
    for dir in ["libraries", "emitters", "lifters"] {
        std::fs::create_dir_all(home.join(dir)).map_err(|e| e.to_string())?;
    }
    let (copied, stored) = stage(home, source, workspace, github, options, fetch_release)?;
    if copied.provider != receipt.provider || copied.name != receipt.name {
        cleanup(&stored);
        return Err("package changed during installation".into());
    }
    // Activate every link, tracking what was created or swapped so a failure leaves the
    // prior installation active and removes anything partial.
    let mut created = Vec::new();
    let mut swapped = Vec::new();
    let mut result = Ok(());
    for (active, relative) in links(home, &copied) {
        let target = stored.join(relative);
        let outcome = match old_links.iter().find(|(a, _)| a == &active) {
            Some((_, old_target)) => {
                if std::fs::read_link(&active).ok() != Some(old_target.clone()) {
                    Err("active package changed during replacement".to_string())
                } else {
                    swap_link(&active, &target)
                        .map(|()| swapped.push((active.clone(), old_target.clone())))
                }
            }
            None => std::os::unix::fs::symlink(&target, &active)
                .map(|()| created.push(active.clone()))
                .map_err(|e| e.to_string()),
        };
        if let Err(error) = outcome {
            result = Err(error);
            break;
        }
    }
    if result.is_err() {
        for active in &created {
            if let Err(error) = std::fs::remove_file(active) {
                eprintln!(
                    "warning: cannot remove partial installation {}: {error}",
                    active.display()
                );
            }
        }
        for (active, old_target) in &swapped {
            if let Err(restore) = swap_link(active, old_target) {
                eprintln!(
                    "warning: cannot restore previous installation {}: {restore}",
                    active.display()
                );
            }
        }
        cleanup(&stored);
    } else if let Some((_, old_dir)) = previous {
        cleanup(&old_dir);
    }
    result
}

// Replace a managed symlink atomically: the new link is created beside it and renamed over.
#[cfg(unix)]
fn swap_link(active: &Path, target: &Path) -> Result<(), String> {
    use std::os::unix::fs::symlink;
    let temp = tempfile::Builder::new()
        .prefix(".replace-")
        .tempdir_in(active.parent().ok_or("invalid link path")?)
        .map_err(|e| e.to_string())?;
    let link = temp.path().join("active");
    symlink(target, &link).map_err(|e| e.to_string())?;
    // POSIX rename atomically replaces the symlink itself, not its target.
    std::fs::rename(&link, active).map_err(|e| e.to_string())
}

#[cfg(unix)]
pub fn update(home: &Path, key: &str) -> Result<(), String> {
    update_with(home, key, Options::compile(Vec::new()))
}

/// Update a managed package, re-screening its source with the approved leaves.
///
/// # Errors
/// Returns an error on fetch, screening, build, or activation failure, preserving the active snapshot.
#[cfg(unix)]
pub fn update_with(home: &Path, key: &str, options: Options) -> Result<(), String> {
    update_using_downloader(
        home,
        key,
        super::github_install::download,
        super::github_install::release_asset,
        options,
    )
}

/// Update a managed package, re-screening its source with the approved leaves.
///
/// # Errors
/// Returns an error on fetch, screening, build, or activation failure, preserving the active snapshot.
#[cfg(unix)]
fn update_using_downloader(
    home: &Path,
    key: &str,
    download_github: impl FnOnce(
        &super::github_install::GithubSpec,
    ) -> Result<(tempfile::TempDir, PathBuf, String), String>,
    fetch_release: impl FnMut(&super::github_install::GithubSpec, &str, &str) -> Result<Vec<u8>, String>,
    options: Options,
) -> Result<(), String> {
    use std::os::unix::fs::symlink;
    let _lock = mutation_lock(home)?;
    let (old, old_dir) = read_receipt(home, key)?;
    let mut download = None;
    let mut github = old.github.clone();
    let source = if let Some(origin) = &mut github {
        let (temp, source, commit) = download_github(&origin.spec)?;
        origin.commit = commit;
        download = Some(temp);
        source
    } else {
        match &old.workspace {
            Some(selection) => {
                let selected = workspace_member(&selection.root, &selection.member)?;
                if selected != old.source {
                    return Err("workspace member location changed".into());
                }
                selected
            }
            None => old.source.clone(),
        }
    };
    // Approved leaves recorded by the original installation carry over to updates, as does
    // the caller's capabilities verifier: an updated emitter meets the same descriptor check.
    let mut options = Options {
        force: true,
        allow_leaves: options
            .allow_leaves
            .iter()
            .chain(
                old.leaves
                    .iter()
                    .filter(|l| !leaf_screen::DEFAULT_ALLOWED.contains(&l.as_str())),
            )
            .cloned()
            .collect(),
        // Update a prebuilt installation from the original release, never by compiling.
        build: match old.prebuilt {
            Some(ref tag) => Build::Prebuilt { tag: tag.clone() },
            None => options.build,
        },
        verify: options.verify,
    };
    options.allow_leaves.sort();
    options.allow_leaves.dedup();
    let (new, stored) = stage(
        home,
        &source,
        old.workspace.clone(),
        github,
        &options,
        fetch_release,
    )?;
    drop(download);
    if new.provider != old.provider || new.name != old.name {
        cleanup(&stored);
        return Err("updated package identity changed".into());
    }
    // Swap the links the package already serves, add the roles it gained (an existing
    // destination is refused, never replaced), then drop the roles it lost. Every change is
    // recorded so a failure restores the prior installation before the snapshot is discarded.
    let active_links = links(home, &old);
    let new_links = links(home, &new);
    let mut swapped = Vec::new();
    let mut created = Vec::new();
    let mut removed = Vec::new();
    let result = (|| {
        for (active, relative) in &active_links {
            // Create a temporary symlink in the same directory, then atomically replace it.
            let temp = tempfile::Builder::new()
                .prefix(".update-")
                .tempdir_in(active.parent().ok_or("invalid link path")?)
                .map_err(|e| e.to_string())?;
            let link = temp.path().join("active");
            symlink(stored.join(relative), &link).map_err(|e| e.to_string())?;
            let old_target = old_dir.join(relative);
            if std::fs::read_link(active).ok() != Some(old_target.clone()) {
                return Err("active package changed during update".to_string());
            }
            std::fs::rename(&link, active).map_err(|e| e.to_string())?;
            swapped.push((active.clone(), old_target));
        }
        for (active, relative) in &new_links {
            if !active_links.iter().any(|(a, _)| a == active) {
                symlink(stored.join(relative), active).map_err(|e| e.to_string())?;
                created.push(active.clone());
            }
        }
        for (active, relative) in &active_links {
            if !new_links.iter().any(|(a, _)| a == active) {
                std::fs::remove_file(active).map_err(|e| e.to_string())?;
                removed.push((active.clone(), old_dir.join(relative)));
            }
        }
        Ok::<_, String>(())
    })();
    if result.is_ok() {
        cleanup(&old_dir);
        return result;
    }
    for (active, old_target) in removed {
        if let Err(error) = symlink(old_target, &active) {
            eprintln!(
                "warning: cannot restore previous installation {}: {error}",
                active.display()
            );
        }
    }
    for active in created {
        if let Err(error) = std::fs::remove_file(&active) {
            eprintln!(
                "warning: cannot remove partial update {}: {error}",
                active.display()
            );
        }
    }
    for (active, old_target) in swapped {
        if let Err(error) = swap_link(&active, &old_target) {
            eprintln!(
                "warning: cannot restore previous installation {}: {error}",
                active.display()
            );
        }
    }
    cleanup(&stored);
    result
}

/// Update a managed package using an injected GitHub request transport.
///
/// # Errors
/// Returns an error on fetch, validation, or activation failure, preserving the active snapshot.
#[cfg(unix)]
pub fn update_github_using(
    home: &Path,
    key: &str,
    mut request: impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<(), String> {
    let request = std::cell::RefCell::new(&mut request);
    let request = &request;
    update_using_downloader(
        home,
        key,
        move |spec| super::github_install::download_using(spec, &mut *request.borrow_mut()),
        |_, _, _| Err("prebuilt package update needs a release asset transport".into()),
        Options::compile(Vec::new()),
    )
}

/// Update a managed package using injected GitHub transports: `request` serves API metadata
/// and source archives, `asset` serves release asset bodies.
///
/// # Errors
/// Returns an error on fetch, validation, or activation failure, preserving the active snapshot.
#[cfg(unix)]
pub fn update_github_using_release(
    home: &Path,
    key: &str,
    mut request: impl FnMut(&str) -> Result<Vec<u8>, String>,
    mut asset: impl FnMut(&str) -> Result<Vec<u8>, String>,
    options: Options,
) -> Result<(), String> {
    let request = std::cell::RefCell::new(&mut request);
    let request = &request;
    update_using_downloader(
        home,
        key,
        move |spec| super::github_install::download_using(spec, &mut *request.borrow_mut()),
        move |spec, tag, file| {
            super::github_install::release_asset_using(
                spec,
                tag,
                file,
                &mut *request.borrow_mut(),
                &mut asset,
            )
        },
        options,
    )
}

#[cfg(unix)]
pub fn remove(home: &Path, key: &str) -> Result<(), String> {
    let _lock = mutation_lock(home)?;
    let (receipt, stored) = read_receipt(home, key)?;
    let active = links(home, &receipt);
    // Validate every link before removing any of them: a hybrid package leaves as a whole.
    for (path, relative) in &active {
        if std::fs::read_link(path).ok() != Some(stored.join(relative)) {
            return Err("active package changed during removal".into());
        }
    }
    for (path, _) in &active {
        std::fs::remove_file(path).map_err(|e| e.to_string())?;
    }
    std::fs::remove_dir_all(stored).map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(unix)]
pub fn install(home: &Path, source: &Path) -> Result<(), String> {
    install_with(home, source, Options::compile(Vec::new()))
}

/// Install a local package directory with the supplied policy.
///
/// # Errors
/// Returns an error when validation, screening, building, or activation fails.
#[cfg(unix)]
pub fn install_with(home: &Path, source: &Path, options: Options) -> Result<(), String> {
    install_selected(
        home,
        source,
        None,
        None,
        &options,
        super::github_install::release_asset,
    )
}

/// Install a declared workspace member and retain the member selection for updates.
#[cfg(unix)]
pub fn install_workspace(home: &Path, root: &Path, member: &str) -> Result<(), String> {
    install_workspace_with(home, root, member, Options::compile(Vec::new()))
}

/// Install a declared workspace member with the supplied policy.
///
/// # Errors
/// Returns an error when validation, screening, building, or activation fails.
#[cfg(unix)]
pub fn install_workspace_with(
    home: &Path,
    root: &Path,
    member: &str,
    options: Options,
) -> Result<(), String> {
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    let selected = workspace_member(&root, member)?;
    install_selected(
        home,
        &selected,
        Some(WorkspaceSelection {
            root,
            member: member.to_owned(),
        }),
        None,
        &options,
        super::github_install::release_asset,
    )
}

/// Install a GitHub package pinned to a resolved commit.
///
/// # Errors
/// Returns an error when fetching, validating, or activating the package fails.
#[cfg(unix)]
pub fn install_github(home: &Path, spec: &super::github_install::GithubSpec) -> Result<(), String> {
    install_github_with_force(home, spec, false)
}

/// Install a GitHub package, optionally replacing the same managed identity.
///
/// # Errors
/// Returns an error when fetching, validating, or activating the package fails.
#[cfg(unix)]
pub fn install_github_with_force(
    home: &Path,
    spec: &super::github_install::GithubSpec,
    force: bool,
) -> Result<(), String> {
    let (_temp, source, commit) = super::github_install::download(spec)?;
    install_selected(
        home,
        &source,
        None,
        Some(GithubOrigin {
            spec: spec.clone(),
            commit,
        }),
        &Options {
            force,
            allow_leaves: Vec::new(),
            build: Build::Compile,
            verify: None,
        },
        super::github_install::release_asset,
    )
}

/// Install a GitHub package with an injected transport and policy.
///
/// # Errors
/// Returns an error when fetching, validating, or activating the package fails.
#[cfg(unix)]
pub fn install_github_using_with(
    home: &Path,
    spec: &super::github_install::GithubSpec,
    options: Options,
    request: impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<(), String> {
    install_github_using_release(
        home,
        spec,
        options,
        request,
        super::github_install::request_asset,
    )
}

/// Install using injected GitHub API and release-asset transports.
///
/// # Errors
/// Returns an error when fetching, validating, or activating the package fails.
#[cfg(unix)]
pub fn install_github_using_release(
    home: &Path,
    spec: &super::github_install::GithubSpec,
    options: Options,
    mut request: impl FnMut(&str) -> Result<Vec<u8>, String>,
    mut asset: impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<(), String> {
    let (_temp, source, commit) = super::github_install::download_using(spec, &mut request)?;
    install_selected(
        home,
        &source,
        None,
        Some(GithubOrigin {
            spec: spec.clone(),
            commit,
        }),
        &options,
        |spec, tag, file| {
            super::github_install::release_asset_using(spec, tag, file, &mut request, &mut asset)
        },
    )
}

/// Install using an injected GitHub request transport.
///
/// # Errors
/// Returns an error when fetching, validating, or activating the package fails.
#[cfg(unix)]
pub fn install_github_using(
    home: &Path,
    spec: &super::github_install::GithubSpec,
    request: impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<(), String> {
    install_github_using_with(home, spec, Options::compile(Vec::new()), request)
}

/// Install a GitHub package with an injected transport and optional replacement.
///
/// # Errors
/// Returns an error when fetching, validating, or activating the package fails.
#[cfg(unix)]
pub fn install_github_using_force(
    home: &Path,
    spec: &super::github_install::GithubSpec,
    force: bool,
    request: impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<(), String> {
    install_github_using_with(
        home,
        spec,
        Options {
            force,
            allow_leaves: Vec::new(),
            build: Build::Compile,
            verify: None,
        },
        request,
    )
}

#[cfg(not(unix))]
pub fn install_github(
    _home: &Path,
    _spec: &super::github_install::GithubSpec,
) -> Result<(), String> {
    Err("GitHub library installation is only supported on Unix".into())
}

#[cfg(not(unix))]
pub fn install_github_with_force(
    _home: &Path,
    _spec: &super::github_install::GithubSpec,
    _force: bool,
) -> Result<(), String> {
    Err("GitHub library installation is only supported on Unix".into())
}

#[cfg(not(unix))]
pub fn install_github_using_with(
    _home: &Path,
    _spec: &super::github_install::GithubSpec,
    _options: Options,
    _request: impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<(), String> {
    Err("GitHub library installation is only supported on Unix".into())
}
#[cfg(not(unix))]
pub fn install(_home: &Path, _source: &Path) -> Result<(), String> {
    Err("local library installation is only supported on Unix".into())
}
#[cfg(not(unix))]
pub fn install_with(_home: &Path, _source: &Path, _options: Options) -> Result<(), String> {
    Err("local library installation is only supported on Unix".into())
}
#[cfg(not(unix))]
pub fn install_workspace(_home: &Path, _root: &Path, _member: &str) -> Result<(), String> {
    Err("local library installation is only supported on Unix".into())
}
#[cfg(not(unix))]
pub fn install_workspace_with(
    _home: &Path,
    _root: &Path,
    _member: &str,
    _options: Options,
) -> Result<(), String> {
    Err("local library installation is only supported on Unix".into())
}
#[cfg(not(unix))]
pub fn update(_home: &Path, _key: &str) -> Result<(), String> {
    Err("local library installation is only supported on Unix".into())
}
#[cfg(not(unix))]
pub fn update_with(_home: &Path, _key: &str, _options: Options) -> Result<(), String> {
    Err("local library installation is only supported on Unix".into())
}
#[cfg(not(unix))]
pub fn remove(_home: &Path, _key: &str) -> Result<(), String> {
    Err("local library installation is only supported on Unix".into())
}
