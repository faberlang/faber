//! Zip extraction and package-root selection for `faber run`.
//!
//! A caller-supplied archive path becomes an owned temporary tree and a candidate package input
//! path. This module does not analyze source or validate the selected package: `commands/run.rs`
//! passes the path into ordinary package configuration and execution while retaining the guard.
//! There are no HIR/MIR arenas or compiler side tables at this boundary.
//!
//! Entries are processed in archive order. Declared Unix symlinks, backslashes, empty normalized
//! paths, parent traversal, roots, and host-recognized path prefixes are refused before writing
//! that entry. Earlier entries can already exist when a later entry fails; cleanup is best-effort,
//! not an atomic extraction or a resource-limit policy. Files are copied without restoring archive
//! permissions or timestamps, and repeated file names can overwrite earlier contents.
//!
//! Extraction and root-selection failures return a boxed diagnostic for the caller to render and
//! classify. The guard removes its tree on drop; failed construction also attempts removal.
//! Cleanup failure only warns on stderr. Process exit bypasses drop, so terminating callers must
//! dispose of a live guard themselves. Before cleanup, diagnostics can be remapped from temp
//! paths to `archive.zip!/member` labels; this does not preserve the extracted source files.

// Only the interpreter route extracts archives; the JIT refuses them by name.
#![cfg_attr(not(feature = "interpreter"), allow(dead_code))]

use radix::module::diagnostics::Diagnostic;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Result of an archive step. Failures are single diagnostics the caller
/// renders and maps to an exit status; no partial-extraction state is ever
/// handed back on error.
type ArchiveResult<T> = Result<T, Box<Diagnostic>>;

/// Own an extraction tree and its selected package input until compilation and execution finish.
///
/// Only `extract_package_archive` constructs this guard. Successful construction proves extraction
/// and root selection completed, not that the candidate contains a valid package. The paths are
/// lexical identities, not canonicalized paths; callers must not remove or replace the tree while
/// using the package input. Drop attempts recursive removal without changing the run result.
pub(super) struct ExtractedArchivePackage {
    /// Caller-supplied archive spelling, retained for diagnostic labels.
    archive: PathBuf,
    /// Fresh temporary directory owned by this guard, including any outer package folder.
    root: PathBuf,
    /// Root selected inside `root`; may be `root` itself or its single top-level directory.
    package_input: PathBuf,
}

impl ExtractedArchivePackage {
    /// Borrow the selected input while keeping its extraction guard alive.
    ///
    /// Root selection prefers a directory containing `faber.toml` or `main.fab`, but the
    /// single-top-level-directory fallback need contain neither. Package discovery must still
    /// validate this candidate. No filesystem access is performed by this accessor.
    pub(super) fn package_input(&self) -> &Path {
        &self.package_input
    }

    /// Rewrite diagnostics that name files under the extraction root to
    /// `archive.zip!/member` spellings, in place.
    ///
    /// Only files inside the root are rewritten; a diagnostic about anything
    /// else (a configured library file, say) keeps its real path. Call this
    /// just before printing: the temp root disappears when the handle drops,
    /// and its paths would then mislead a reader. Only the primary `file` label is changed;
    /// spans, messages, and any related locations are left untouched. Prefix matching is lexical,
    /// so a differently spelled path to the same file is not guaranteed to match.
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
    // Normal return and unwinding release the tree without a separate close operation.
    // Process termination does not run destructors; callers must drop the guard before exiting.
    fn drop(&mut self) {
        remove_dir_all_best_effort(&self.root);
    }
}

/// Whether `path` is a regular file with the exact Unicode extension `zip`.
///
/// Matching is case-sensitive and filesystem metadata errors act as `false`. This is an extension
/// test only: the ZIP reader, not this predicate, validates content and readability.
pub(super) fn is_zip_archive(path: &Path) -> bool {
    path.is_file() && path.extension().and_then(|ext| ext.to_str()) == Some("zip")
}

/// Extract `archive` into a fresh temp directory and locate the package
/// root inside it.
///
/// On failure after directory creation, removal is attempted before returning the diagnostic.
/// Cleanup errors warn on stderr and can leave temporary files behind. No child process is run.
///
/// # Errors
///
/// Returns a diagnostic when directory creation, archive decoding, entry validation, file writing,
/// or root selection fails. No partial-extraction guard escapes on error. Unsafe entries and ZIP
/// decoding failures use package diagnostics; filesystem failures retain read/write classification.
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
    // A clock reading before the epoch yields 0. Exclusive create_dir, not the timestamp,
    // establishes freshness; collisions are retried rather than reusing an existing directory.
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
/// name component. A normalized empty or hyphen-only stem falls back to `archive`, and the
/// result never contains a dot (which `with_extension` would treat as an extension boundary).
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
/// on disk for that entry. The caller supplies a fresh, owned directory: lexical path checks
/// are not protection against another process replacing directories during extraction. The ZIP
/// reader and copy errors propagate; this loop imposes no decompressed-byte or entry-count limit.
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
/// `.` components are dropped. `..`, a leading root, and any prefix recognized by the host's
/// `Path` implementation are refused, as is any backslash (a separator some ZIP writers use).
/// Windows drive spellings are not recognized as prefixes on Unix hosts. Whitespace-only names
/// and empty normalized paths are refused too; whitespace inside other names is retained.
/// `Err(())` leaves diagnostic construction to the caller, before joining any output path.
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
/// root. That fallback is not checked for a manifest or entry, and loose top-level files do not
/// count toward the directory total. Zero or several top-level directories without a root marker
/// are refused: guessing among them could silently run the wrong package. Directory enumeration
/// failures retain their I/O diagnostic; an ambiguous layout produces a package diagnostic.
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

/// Top-level directory names of `temp_root`. Directory entry names are unique, and callers only
/// care whether there is exactly one, so filesystem enumeration order is immaterial. Reading the
/// directory is an ordinary I/O diagnostic on failure.
fn top_level_dirs(temp_root: &Path) -> ArchiveResult<Vec<PathBuf>> {
    let mut dirs = Vec::new();
    for entry in
        fs::read_dir(temp_root).map_err(|err| Box::new(Diagnostic::io_error(temp_root, &err)))?
    {
        let entry = entry.map_err(|err| Box::new(Diagnostic::io_error(temp_root, &err)))?;
        if entry
            .file_type()
            .map_err(|err| Box::new(Diagnostic::io_error(&entry.path(), &err)))?
            .is_dir()
        {
            dirs.push(PathBuf::from(entry.file_name()));
        }
    }
    Ok(dirs)
}
