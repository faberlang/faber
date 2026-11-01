//! Zip-archive package inputs for `faber run`.
//!
//! `faber run <archive.zip>` treats a zip file as a package input: the
//! archive is extracted into a fresh directory under `std::env::temp_dir()`
//! and the package root found inside it is handed to the ordinary package
//! run machinery as a filesystem path. Extraction is all that lives here;
//! the runner, device sessions, and diagnostic rendering live in `super::run`,
//! which calls [`extract_package_archive`] and holds the returned handle for
//! as long as the extracted tree is needed.
//!
//! Extraction is fail-closed on unsafe archives: an entry that is a symlink,
//! that escapes the extraction root (absolute path, `..`, a Windows prefix,
//! or a backslash separator), or whose name is empty is refused with a
//! diagnostic before anything is written for it. All other failures (the
//! temp directory, opening the archive, creating files, copying bytes) are
//! ordinary I/O diagnostics; the caller renders them and picks the exit
//! status.
//!
//! [`ExtractedArchivePackage`] owns the extracted tree: dropping it removes
//! the directory (best effort), so a handle must outlive every use of its
//! package path. Diagnostics produced while running the extracted package
//! name temp paths that stop resolving once the tree is gone, so callers
//! pass them through [`ExtractedArchivePackage::remap_diagnostics`] first.

use radix::module::diagnostics::Diagnostic;
use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Result of an archive step. Failures are single diagnostics the caller
/// renders and maps to an exit status; no partial-extraction state is ever
/// handed back on error.
type ArchiveResult<T> = Result<T, Box<Diagnostic>>;

/// An extracted archive package: the zip path, the private extraction root
/// under the temp directory, and the package input path inside that root.
///
/// Construction through [`extract_package_archive`] is the only way in, and
/// it removes the tree itself on failure, so a handle never refers to a root
/// that is already gone; `Drop` removes it afterwards.
pub(super) struct ExtractedArchivePackage {
    archive: PathBuf,
    root: PathBuf,
    package_input: PathBuf,
}

impl ExtractedArchivePackage {
    /// The package input path to compile: a path [`select_package_root`]
    /// proved carries `faber.toml`, `main.fab`, or is the archive's single
    /// top-level directory. Valid only while this handle is alive.
    pub(super) fn package_input(&self) -> &Path {
        &self.package_input
    }

    /// Rewrite diagnostics that name files under the extraction root to
    /// `archive.zip!/member` spellings, in place.
    ///
    /// Only files inside the root are rewritten; a diagnostic about anything
    /// else (a configured library file, say) keeps its real path. Call this
    /// just before printing: the temp root disappears when the handle drops,
    /// and its paths would then mislead a reader.
    pub(super) fn remap_diagnostics(&self, diagnostics: &mut [Diagnostic]) {
        for diagnostic in diagnostics {
            let file = Path::new(&diagnostic.file);
            let Ok(member) = file.strip_prefix(&self.root) else {
                continue;
            };
            diagnostic.file = format!("{}!/{}", self.archive.display(), member.display());
        }
    }
}

impl Drop for ExtractedArchivePackage {
    // Owning the tree makes cleanup automatic on every exit path, including
    // panics and early returns in the caller; there is no `close` to forget.
    fn drop(&mut self) {
        remove_dir_all_best_effort(&self.root);
    }
}

/// Whether `path` is an archive input for `faber run`: a regular file whose
/// extension is `zip`. This is an extension test only; the zip reader, not
/// this predicate, validates the content.
pub(super) fn is_zip_archive(path: &Path) -> bool {
    path.is_file() && path.extension().and_then(|ext| ext.to_str()) == Some("zip")
}

/// Extract `archive` into a fresh temp directory and locate the package
/// root inside it.
///
/// # Errors
///
/// A diagnostic when the temp directory cannot be created, the archive
/// cannot be opened or an entry cannot be read, an entry is unsafe (a
/// symlink or an escaping path), an entry cannot be written, or no package
/// root can be identified. On any error the temp directory is removed before
/// the error is returned — the handle is never built — so a failed run
/// leaves nothing behind.
pub(super) fn extract_package_archive(archive: &Path) -> ArchiveResult<ExtractedArchivePackage> {
    let archive = archive.to_path_buf();
    let temp_root = create_temp_root(&archive)?;
    let extraction = extract_zip(&archive, &temp_root).and_then(|()| {
        select_package_root(&archive, &temp_root).map(|package_input| ExtractedArchivePackage {
            archive: archive.clone(),
            root: temp_root.clone(),
            package_input,
        })
    });

    // On failure the handle — whose `Drop` would clean up — was never
    // built, so the tree is removed here instead.
    if extraction.is_err() {
        remove_dir_all_best_effort(&temp_root);
    }
    extraction
}

/// Remove an extraction tree, tolerating an absent directory. A removal
/// failure is a stderr warning only: cleanup must never mask the result the
/// caller is about to report or a diagnostic it is about to print.
fn remove_dir_all_best_effort(path: &Path) {
    if let Err(err) = fs::remove_dir_all(path)
        && err.kind() != io::ErrorKind::NotFound
    {
        eprintln!(
            "warning: could not remove archive extraction directory `{}`: {err}",
            path.display()
        );
    }
}

/// Create a unique extraction directory under the temp directory, named
/// `faber-archive-<pid>-<archive-stem>-<nanos>`.
///
/// `AlreadyExists` retries with an attempt suffix (up to 16 tries); any
/// other creation error is reported as a write diagnostic against the
/// candidate path, and exhausting the retries is a package diagnostic.
fn create_temp_root(archive: &Path) -> ArchiveResult<PathBuf> {
    // A clock reading before the epoch yields 0; the pid and the retry
    // suffix below still keep the name distinct between runs.
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or_default();
    let stem = archive
        .file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or("archive");
    let base = std::env::temp_dir().join(format!(
        "faber-archive-{}-{}-{nanos}",
        std::process::id(),
        sanitize_temp_label(stem)
    ));

    for attempt in 0..16 {
        // Attempt 0 uses the name as built; later attempts append a number.
        // The stem is sanitized to contain no dot, so `with_extension`
        // appends a fresh suffix instead of replacing part of the name.
        let candidate = if attempt == 0 {
            base.clone()
        } else {
            base.with_extension(attempt.to_string())
        };
        match fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
            Err(err) => {
                return Err(Box::new(faber_cli::exit_status::write_diagnostic_error(
                    &candidate, &err,
                )));
            }
        }
    }

    Err(Box::new(
        faber_cli::package_diagnostic_error(
            "could not create a unique archive extraction directory",
        )
        .with_file(archive.display().to_string()),
    ))
}

/// Reduce an archive stem to `[A-Za-z0-9_-]` so it is safe as a directory
/// name component. An all-symbol stem falls back to `archive`, and the
/// result never contains a dot (which `with_extension` would treat as an
/// extension boundary).
fn sanitize_temp_label(label: &str) -> String {
    let sanitized = label
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '-'
            }
        })
        .collect::<String>();
    let trimmed = sanitized.trim_matches('-');
    if trimmed.is_empty() {
        "archive".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Extract every entry of `archive` under `temp_root`, creating parent
/// directories as needed.
///
/// Entries are written in archive order; the per-entry safety refusals
/// (symlink entries, escaping names) happen here before anything is created
/// on disk for that entry.
fn extract_zip(archive: &Path, temp_root: &Path) -> ArchiveResult<()> {
    let file =
        fs::File::open(archive).map_err(|err| Box::new(Diagnostic::io_error(archive, &err)))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|err| {
        Box::new(
            faber_cli::package_diagnostic_error(format!("cannot read zip archive: {err}"))
                .with_file(archive.display().to_string()),
        )
    })?;

    for index in 0..zip.len() {
        let mut entry = zip.by_index(index).map_err(|err| {
            Box::new(
                faber_cli::package_diagnostic_error(format!(
                    "cannot read zip archive entry {index}: {err}"
                ))
                .with_file(archive.display().to_string()),
            )
        })?;
        let entry_name = entry.name().to_owned();
        // A symlinked entry would make the extracted tree point outside
        // itself; refuse it rather than materialize or silently skip it.
        if is_zip_symlink(&entry) {
            return Err(unsafe_entry_diagnostic(archive, &entry_name));
        }
        let relative = safe_archive_path(&entry_name)
            .map_err(|()| unsafe_entry_diagnostic(archive, &entry_name))?;
        let output = temp_root.join(relative);
        // Directory entries are honored but not relied on: some archivers
        // omit them, so file entries create their own parents below.
        if entry.is_dir() {
            fs::create_dir_all(&output).map_err(|err| {
                Box::new(faber_cli::exit_status::write_diagnostic_error(
                    &output, &err,
                ))
            })?;
            continue;
        }
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent).map_err(|err| {
                Box::new(faber_cli::exit_status::write_diagnostic_error(parent, &err))
            })?;
        }
        let mut out = fs::File::create(&output).map_err(|err| {
            Box::new(faber_cli::exit_status::write_diagnostic_error(
                &output, &err,
            ))
        })?;
        io::copy(&mut entry, &mut out).map_err(|err| {
            Box::new(faber_cli::exit_status::write_diagnostic_error(
                &output, &err,
            ))
        })?;
    }

    Ok(())
}

/// Whether a zip entry declares itself a symlink through its Unix mode
/// bits (`S_IFLNK` in the file-type nibble). Entries without a stored mode
/// are never symlinks by this test.
fn is_zip_symlink(entry: &zip::read::ZipFile<'_>) -> bool {
    entry
        .unix_mode()
        .is_some_and(|mode| (mode & 0o170_000) == 0o120_000)
}

/// Normalize one entry name to a path that stays inside the extraction root.
///
/// `.` components are dropped. `..`, a leading root, and any Windows prefix
/// are refused, as is any backslash (a separator some zip writers emit for
/// Windows targets; keeping it as data would create surprising file names).
/// The empty result (an all-`.` name, for instance) is refused too. `Err(())`
/// carries no payload so the unsafe name never flows into a path operation.
fn safe_archive_path(name: &str) -> Result<PathBuf, ()> {
    if name.trim().is_empty() || name.contains('\\') {
        return Err(());
    }
    let path = Path::new(name);
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => out.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return Err(()),
        }
    }
    if out.as_os_str().is_empty() {
        Err(())
    } else {
        Ok(out)
    }
}

/// The refusal diagnostic for an unsafe entry, naming the archive and the
/// offending entry name.
fn unsafe_entry_diagnostic(archive: &Path, entry: &str) -> Box<Diagnostic> {
    Box::new(
        faber_cli::package_diagnostic_error(format!("unsafe archive entry `{entry}`"))
            .with_file(archive.display().to_string()),
    )
}

/// Locate the package input path inside the extracted tree.
///
/// The root itself wins when it carries `faber.toml` or `main.fab` (the
/// legacy package entry). Otherwise exactly one top-level directory must
/// exist — the common single-folder zip layout — and that directory is the
/// root. Zero or several top-level directories without a root manifest are
/// refused: guessing among them could silently run the wrong package.
fn select_package_root(archive: &Path, temp_root: &Path) -> ArchiveResult<PathBuf> {
    if temp_root.join("faber.toml").is_file() || temp_root.join("main.fab").is_file() {
        return Ok(temp_root.to_path_buf());
    }

    let top_dirs = top_level_dirs(temp_root)?;
    if let [dir] = top_dirs.as_slice() {
        return Ok(temp_root.join(dir));
    }

    Err(Box::new(
        faber_cli::package_diagnostic_error(
            "archive package root must contain `faber.toml`, `main.fab`, or one top-level package directory",
        )
        .with_file(archive.display().to_string()),
    ))
}

/// Sorted top-level directory names of `temp_root`. The `BTreeSet` keeps
/// both the ordering and the "exactly one" check independent of filesystem
/// readdir order. Reading the directory is an ordinary I/O diagnostic on
/// failure.
fn top_level_dirs(temp_root: &Path) -> ArchiveResult<Vec<PathBuf>> {
    let mut dirs = BTreeSet::new();
    for entry in
        fs::read_dir(temp_root).map_err(|err| Box::new(Diagnostic::io_error(temp_root, &err)))?
    {
        let entry = entry.map_err(|err| Box::new(Diagnostic::io_error(temp_root, &err)))?;
        if entry
            .file_type()
            .map_err(|err| Box::new(Diagnostic::io_error(&entry.path(), &err)))?
            .is_dir()
        {
            dirs.insert(PathBuf::from(entry.file_name()));
        }
    }
    Ok(dirs.into_iter().collect())
}
