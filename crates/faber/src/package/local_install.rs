//! Local source-library snapshots. Executable roles are deliberately rejected here: they need
//! effect screening and a verified build before they can be activated.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

const MAX_BYTES: u64 = 128 * 1024 * 1024;
const MAX_ENTRIES: usize = 20_000;
const MAX_DEPTH: usize = 64;

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
}

#[derive(Debug, Serialize, Deserialize)]
struct Receipt {
    source: PathBuf,
    provider: String,
    name: String,
    version: String,
    sha256: String,
    installed_at: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    workspace: Option<WorkspaceSelection>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    github: Option<GithubOrigin>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GithubOrigin {
    spec: super::github_install::GithubSpec,
    commit: String,
}

#[derive(Debug, Serialize, Deserialize)]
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
    if manifest.emitter.is_some() || manifest.lifter.is_some() {
        return Err("executable package roles are not yet supported by source installation".into());
    }
    if !manifest.paths.templates.is_empty() {
        return Err("library path templates are not supported for snapshots".into());
    }
    radix::program::discovery::discover_package(root)
        .map_err(|e| format!("invalid package layout: {e:?}"))?;
    if !root.join(&manifest.paths.source).is_dir() {
        return Err("library source directory does not exist".into());
    }
    let library = manifest
        .library
        .ok_or("package does not declare [library]")?;
    if library.provider == "norma" {
        return Err("cannot shadow embedded norma".into());
    }
    if !valid_name(&library.provider) {
        return Err("invalid library provider".into());
    }
    Ok(Receipt {
        source: root.to_owned(),
        provider: library.provider,
        name: manifest.package.name,
        version: manifest.package.version,
        sha256: String::new(),
        installed_at: 0,
        workspace: None,
        github: None,
    })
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
fn read_receipt(home: &Path, provider: &str) -> Result<(Receipt, PathBuf), String> {
    if !valid_name(provider) {
        return Err("invalid library provider".into());
    }
    let active = home.join("libraries").join(provider);
    let target = std::fs::read_link(&active).map_err(|e| format!("not a managed library: {e}"))?;
    let stored = target.parent().ok_or("invalid library link")?;
    if target.file_name() != Some(std::ffi::OsStr::new("source"))
        || stored.parent() != Some(home.join("library-packages").as_path())
        || !stored
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.starts_with("package-"))
        || !std::fs::symlink_metadata(stored).is_ok_and(|m| m.file_type().is_dir())
    {
        return Err("invalid managed library link".into());
    }
    let text = std::fs::read_to_string(stored.join("receipt.toml")).map_err(|e| e.to_string())?;
    let receipt: Receipt = toml::from_str(&text).map_err(|e| format!("invalid receipt: {e}"))?;
    if receipt.provider != provider
        || !receipt.source.is_absolute()
        || receipt.sha256.len() != 64
        || !receipt.sha256.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err("invalid library receipt".into());
    }
    Ok((receipt, stored.to_owned()))
}

pub fn list(home: &Path) -> Result<Vec<(String, String, String, PathBuf)>, String> {
    let entries = match std::fs::read_dir(home.join("libraries")) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e.to_string()),
    };
    let mut result = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let Some(provider) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if let Ok((receipt, _)) = read_receipt(home, &provider) {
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
                None => receipt.source,
            };
            result.push((provider, receipt.name, receipt.version, source));
        }
    }
    result.sort();
    Ok(result)
}

#[cfg(unix)]
fn stage(
    home: &Path,
    source: &Path,
    workspace: Option<WorkspaceSelection>,
    github: Option<GithubOrigin>,
) -> Result<(Receipt, PathBuf), String> {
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
    {
        return Err("package changed during installation".into());
    }
    radix::program::analyze::analyze_package(
        &super::product_locale_base().with_bodyless_functions(),
        &snapshot,
        &super::faber_analysis_seams(),
    )
    .map_err(|diagnostics| format!("library source validation failed: {diagnostics:?}"))?;
    receipt.workspace = workspace;
    receipt.github = github;
    receipt.sha256 = snapshot_digest(&snapshot)?;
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
fn mutation_lock(home: &Path) -> Result<std::fs::File, String> {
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

#[cfg(unix)]
pub fn install(home: &Path, source: &Path) -> Result<(), String> {
    install_selected(home, source, None, None, false)
}

/// Install a declared workspace library and retain the member selection for updates.
#[cfg(unix)]
pub fn install_workspace(home: &Path, root: &Path, member: &str) -> Result<(), String> {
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
        false,
    )
}

/// Install a GitHub source library pinned to a resolved commit.
///
/// # Errors
/// Returns an error when fetching, validating, or activating the package fails.
#[cfg(unix)]
pub fn install_github(home: &Path, spec: &super::github_install::GithubSpec) -> Result<(), String> {
    install_github_with_force(home, spec, false)
}

/// Install a GitHub library, optionally replacing the same managed identity.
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
        force,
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
    install_github_using_force(home, spec, false, request)
}

/// Install a GitHub library with an injected transport and optional replacement.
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
    let (_temp, source, commit) = super::github_install::download_using(spec, request)?;
    install_selected(
        home,
        &source,
        None,
        Some(GithubOrigin {
            spec: spec.clone(),
            commit,
        }),
        force,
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

#[cfg(unix)]
fn install_selected(
    home: &Path,
    source: &Path,
    workspace: Option<WorkspaceSelection>,
    github: Option<GithubOrigin>,
    force: bool,
) -> Result<(), String> {
    use std::os::unix::fs::symlink;
    if !home.is_absolute() {
        return Err("library home must be absolute".into());
    }
    let _lock = mutation_lock(home)?;
    let receipt = validate(source)?;
    if list(home)?.iter().any(|(provider, name, _, _)| {
        !(force && provider == &receipt.provider && name == &receipt.name)
            && (name == &receipt.name || provider == &receipt.name || name == &receipt.provider)
    }) {
        return Err("package name is already installed".into());
    }
    let libraries = home.join("libraries");
    std::fs::create_dir_all(&libraries).map_err(|e| e.to_string())?;
    let active = libraries.join(&receipt.provider);
    let previous = match std::fs::symlink_metadata(&active) {
        Ok(_) if force => {
            let (old, dir) = read_receipt(home, &receipt.provider)?;
            if old.name != receipt.name {
                return Err("installed package identity differs".into());
            }
            Some(dir)
        }
        Ok(_) => {
            return Err(format!(
                "library destination already exists: {}",
                active.display()
            ));
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e.to_string()),
    };
    let (copied, stored) = stage(home, source, workspace, github)?;
    if copied.provider != receipt.provider
        || copied.name != receipt.name
        || copied.version != receipt.version
    {
        cleanup(&stored);
        return Err("package changed during installation".into());
    }
    let activation = (|| -> Result<(), String> {
        if let Some(old_dir) = &previous {
            let temp = tempfile::Builder::new()
                .prefix(".replace-")
                .tempdir_in(&libraries)
                .map_err(|e| e.to_string())?;
            let link = temp.path().join("active");
            symlink(stored.join("source"), &link).map_err(|e| e.to_string())?;
            if std::fs::read_link(&active).map_err(|e| e.to_string())? != old_dir.join("source") {
                return Err("active library changed during replacement".into());
            }
            // POSIX rename atomically replaces the symlink itself, not its target.
            std::fs::rename(link, &active).map_err(|e| e.to_string())?;
        } else {
            symlink(stored.join("source"), &active).map_err(|e| e.to_string())?;
        }
        Ok(())
    })();
    if activation.is_err() {
        cleanup(&stored);
    } else if let Some(old_dir) = previous {
        cleanup(&old_dir);
    }
    activation
}

#[cfg(unix)]
pub fn update(home: &Path, provider: &str) -> Result<(), String> {
    update_using_downloader(home, provider, super::github_install::download)
}

/// Update a managed library using an injected GitHub request transport.
///
/// # Errors
/// Returns an error on fetch, validation, or activation failure, preserving the active snapshot.
#[cfg(unix)]
pub fn update_github_using(
    home: &Path,
    provider: &str,
    request: impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<(), String> {
    update_using_downloader(home, provider, |spec| {
        super::github_install::download_using(spec, request)
    })
}

#[cfg(unix)]
fn update_using_downloader(
    home: &Path,
    provider: &str,
    download_github: impl FnOnce(
        &super::github_install::GithubSpec,
    ) -> Result<(tempfile::TempDir, PathBuf, String), String>,
) -> Result<(), String> {
    use std::os::unix::fs::symlink;
    let _lock = mutation_lock(home)?;
    let (old, old_dir) = read_receipt(home, provider)?;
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
    let (new, stored) = stage(home, &source, old.workspace, github)?;
    drop(download);
    let result = (|| {
        if new.provider != old.provider || new.name != old.name {
            return Err("updated package identity changed".into());
        }
        // Create a temporary symlink in the same directory, then atomically replace the active one.
        let temp = tempfile::Builder::new()
            .prefix(".update-")
            .tempdir_in(home.join("libraries"))
            .map_err(|e| e.to_string())?;
        let link = temp.path().join("active");
        symlink(stored.join("source"), &link).map_err(|e| e.to_string())?;
        let active = home.join("libraries").join(provider);
        if std::fs::read_link(&active).map_err(|e| e.to_string())? != old_dir.join("source") {
            return Err("active library changed during update".into());
        }
        std::fs::rename(link, active).map_err(|e| e.to_string())?;
        Ok(())
    })();
    if result.is_ok() {
        cleanup(&old_dir);
    } else {
        cleanup(&stored);
    }
    result
}

#[cfg(unix)]
pub fn remove(home: &Path, provider: &str) -> Result<(), String> {
    let _lock = mutation_lock(home)?;
    let (_, stored) = read_receipt(home, provider)?;
    let active = home.join("libraries").join(provider);
    if std::fs::read_link(&active).map_err(|e| e.to_string())? != stored.join("source") {
        return Err("active library changed during removal".into());
    }
    std::fs::remove_file(active).map_err(|e| e.to_string())?;
    std::fs::remove_dir_all(stored).map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(not(unix))]
pub fn install(_home: &Path, _source: &Path) -> Result<(), String> {
    Err("local library installation is only supported on Unix".into())
}
#[cfg(not(unix))]
pub fn install_workspace(_home: &Path, _root: &Path, _member: &str) -> Result<(), String> {
    Err("local library installation is only supported on Unix".into())
}
#[cfg(not(unix))]
pub fn update(_home: &Path, _provider: &str) -> Result<(), String> {
    Err("local library installation is only supported on Unix".into())
}
#[cfg(not(unix))]
pub fn remove(_home: &Path, _provider: &str) -> Result<(), String> {
    Err("local library installation is only supported on Unix".into())
}
